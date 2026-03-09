from __future__ import annotations

import json
import importlib.util
from importlib import metadata
import mimetypes
import subprocess
import sys
import threading
import uuid
import webbrowser
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from html import escape
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import shutil
from typing import Dict, Optional
from urllib.parse import parse_qs, urlparse

from ..config.settings import load_settings, load_settings_payload, save_settings
from ..data.data_store import DataStore
from .pipeline import SoloQuantApp


@dataclass
class WebTask:
    task_id: str
    action: str
    title: str
    params: Dict[str, object] = field(default_factory=dict)
    status: str = "queued"
    progress: float = 0.0
    logs: list[str] = field(default_factory=list)
    details: list[dict] = field(default_factory=list)
    result: Dict[str, object] = field(default_factory=dict)
    error: str = ""
    pause_requested: bool = False
    cancel_requested: bool = False
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    updated_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class WebController:
    def __init__(self, settings_path: str | Path):
        self.settings_path = Path(settings_path)
        self._lock = threading.Lock()
        self.tasks: Dict[str, WebTask] = {}

    def load_payload(self) -> Dict[str, object]:
        return load_settings_payload(self.settings_path)

    def load_settings(self):
        return load_settings(self.settings_path)

    def save_from_form(self, form: Dict[str, str]) -> None:
        payload = self.load_payload()
        payload["mode"] = form.get("mode", payload.get("mode", "paper"))
        payload["exchanges"] = self._csv(form.get("exchanges", ""))
        payload["symbols"] = self._csv(form.get("symbols", ""))
        payload["timeframes"] = self._csv(form.get("timeframes", ""))
        payload["lookback_days"] = int(form.get("lookback_days", 90) or 90)
        payload.setdefault("label", {})
        payload["label"]["horizon_bars"] = int(form.get("label_horizon_bars", 3) or 3)
        payload["label"]["classification_threshold"] = float(form.get("label_threshold", 0.001) or 0.001)
        payload.setdefault("backtest", {})
        payload["backtest"]["initial_equity"] = float(form.get("initial_equity", 100000) or 100000)
        payload["backtest"]["commission_bps"] = float(form.get("commission_bps", 5) or 5)
        payload["backtest"]["slippage_bps"] = float(form.get("slippage_bps", 3) or 3)
        payload.setdefault("risk", {})
        payload["risk"]["max_position_weight"] = float(form.get("max_position_weight", 0.01) or 0.01)
        payload["risk"]["max_daily_drawdown_pct"] = float(form.get("max_daily_drawdown_pct", 0.02) or 0.02)
        payload.setdefault("exchange_credentials", {})
        payload["exchange_credentials"].setdefault("binance", {})
        payload["exchange_credentials"]["binance"]["api_key"] = form.get("binance_api_key", "")
        payload["exchange_credentials"]["binance"]["api_secret"] = form.get("binance_api_secret", "")
        payload["exchange_credentials"]["binance"]["password"] = form.get("binance_password", "")
        payload["exchange_credentials"].setdefault("okx", {})
        payload["exchange_credentials"]["okx"]["api_key"] = form.get("okx_api_key", "")
        payload["exchange_credentials"]["okx"]["api_secret"] = form.get("okx_api_secret", "")
        payload["exchange_credentials"]["okx"]["password"] = form.get("okx_password", "")
        save_settings(self.settings_path, payload)

    def create_task(self, action: str, params: Optional[Dict[str, object]] = None) -> str:
        title_map = {
            "install-deps": "安装运行依赖",
            "fetch-data": "抓取市场数据",
            "run-research": "运行研究流程",
            "run-backtest": "运行回测流程",
            "delete-data": "删除已抓取数据",
        }
        task = WebTask(task_id=uuid.uuid4().hex[:10], action=action, title=title_map.get(action, action), params=params or {})
        with self._lock:
            self.tasks[task.task_id] = task
        thread = threading.Thread(target=self._run_task, args=(task.task_id,), daemon=True)
        thread.start()
        return task.task_id

    def get_task(self, task_id: str) -> Optional[WebTask]:
        with self._lock:
            return self.tasks.get(task_id)

    def task_payload(self, task_id: str) -> Dict[str, object]:
        task = self.get_task(task_id)
        if task is None:
            return {"found": False}
        return {
            "found": True,
            "task_id": task.task_id,
            "action": task.action,
            "title": task.title,
            "status": task.status,
            "progress": task.progress,
            "logs": task.logs[-80:],
            "details": task.details[-40:],
            "result": self._json_safe(task.result),
            "error": task.error,
            "params": self._json_safe(task.params),
            "updated_at": task.updated_at,
        }

    def list_recent_tasks(self) -> list[WebTask]:
        with self._lock:
            return sorted(self.tasks.values(), key=lambda item: item.updated_at, reverse=True)[:10]

    def control_task(self, task_id: str, action: str) -> None:
        with self._lock:
            task = self.tasks.get(task_id)
            if task is None:
                return
            if action == "pause" and task.status == "running":
                task.pause_requested = True
                task.status = "pausing"
            elif action == "resume" and task.status == "paused":
                task.pause_requested = False
                task.status = "running"
            elif action == "cancel" and task.status in {"queued", "running", "paused", "pausing"}:
                task.cancel_requested = True
            elif action == "delete":
                del self.tasks[task_id]
                return
            task.updated_at = datetime.now(timezone.utc).isoformat()

    def dependency_status(self) -> Dict[str, object]:
        packages = ["ccxt", "duckdb", "pyarrow", "numpy", "sklearn", "xgboost", "pandas", "yaml"]
        installed = {}
        distribution_names = {
            "sklearn": "scikit-learn",
            "yaml": "PyYAML",
        }
        for package in packages:
            if importlib.util.find_spec(package) is None:
                installed[package] = None
                continue
            try:
                installed[package] = metadata.version(distribution_names.get(package, package))
            except metadata.PackageNotFoundError:
                installed[package] = "ok"
        return {
            "python_executable": sys.executable,
            "packages": installed,
            "install_command": f"{sys.executable} -m pip install ccxt duckdb pyarrow numpy scikit-learn xgboost pandas pyyaml apscheduler structlog",
        }

    def _run_task(self, task_id: str) -> None:
        task = self.get_task(task_id)
        if task is None:
            return
        if not self._update_task(task_id, status="running", progress=0.01, log="任务已启动"):
            return
        try:
            settings = self.load_settings()
            app = SoloQuantApp(settings)
            if task.action == "install-deps":
                result = self._install_runtime_dependencies(task_id)
            elif task.action == "delete-data":
                result = app.delete_market_data(
                    exchanges=list(task.params.get("exchanges", settings.exchanges)),
                    symbols=list(task.params.get("symbols", settings.symbols)),
                    timeframes=list(task.params.get("timeframes", settings.timeframes)),
                    progress_callback=lambda message, progress=0.0, detail=None: self._progress(task_id, message, progress, detail),
                    start_time=str(task.params.get("start_time", "")) or None,
                    end_time=str(task.params.get("end_time", "")) or None,
                )
            elif task.action == "fetch-data":
                result = app.refresh_market_data(
                    progress_callback=lambda message, progress=0.0, detail=None: self._progress(task_id, message, progress, detail),
                    overrides=task.params,
                )
            else:
                result = app.run_research_cycle(
                    progress_callback=lambda message, progress=0.0, detail=None: self._progress(task_id, message, progress, detail),
                    overrides=task.params,
                )
            current = self.get_task(task_id)
            if current is None:
                return
            if current.cancel_requested:
                self._update_task(task_id, status="cancelled", progress=current.progress, result=self._json_safe(result), log="任务已取消")
            else:
                self._update_task(task_id, status="completed", progress=1.0, result=self._json_safe(result), log="任务执行完成")
        except Exception as exc:  # pragma: no cover
            if str(exc) in {"任务不存在", "任务已被用户取消"}:
                current = self.get_task(task_id)
                if current is not None and current.cancel_requested:
                    self._update_task(task_id, status="cancelled", progress=current.progress, log="任务已取消")
                return
            message = f"{exc.__class__.__name__}: {exc}"
            if "ccxt is not installed" in message:
                message += (
                    f"\n当前解释器：{sys.executable}"
                    f"\n请先安装运行时依赖，例如：{sys.executable} -m pip install ccxt duckdb pyarrow numpy scikit-learn xgboost pandas pyyaml apscheduler structlog"
                )
            self._update_task(task_id, status="failed", error=message, progress=1.0, log="任务执行失败")

    def _progress(self, task_id: str, message: str, progress: float, detail: Optional[dict]) -> None:
        while True:
            task = self.get_task(task_id)
            if task is None:
                raise RuntimeError("任务不存在")
            if task.cancel_requested:
                raise RuntimeError("任务已被用户取消")
            if task.pause_requested:
                self._update_task(task_id, status="paused", log="任务已暂停")
                threading.Event().wait(0.2)
                continue
            if task.status == "paused":
                self._update_task(task_id, status="running")
            break
        self._update_task(task_id, progress=progress, log=message, detail=detail)

    def _update_task(
        self,
        task_id: str,
        *,
        status: Optional[str] = None,
        progress: Optional[float] = None,
        result: Optional[Dict[str, object]] = None,
        error: Optional[str] = None,
        log: Optional[str] = None,
        detail: Optional[dict] = None,
    ) -> bool:
        with self._lock:
            task = self.tasks.get(task_id)
            if task is None:
                return False
            if status is not None:
                task.status = status
            if progress is not None:
                task.progress = max(0.0, min(1.0, progress))
            if result is not None:
                task.result = result
            if error is not None:
                task.error = error
            if log:
                task.logs.append(log)
            if detail is not None:
                task.details.append(detail)
            task.updated_at = datetime.now(timezone.utc).isoformat()
            return True

    def list_reports(self) -> list[Path]:
        settings = self.load_settings()
        reports_dir = Path(settings.storage.reports_dir) / "reports"
        if not reports_dir.exists():
            return []
        return sorted(
            reports_dir.glob("*.html"),
            key=lambda path: (path.stat().st_mtime, path.name),
            reverse=True,
        )[:20]

    def delete_report(self, name: str) -> bool:
        settings = self.load_settings()
        safe_name = Path(name).name
        report_path = Path(settings.storage.reports_dir) / "reports" / safe_name
        if not report_path.exists() or not report_path.is_file():
            return False
        report_path.unlink()
        markdown_path = report_path.with_suffix(".md")
        if markdown_path.exists() and markdown_path.is_file():
            markdown_path.unlink()
        assets_dir = report_path.parent / f"{report_path.stem}_assets"
        if assets_dir.exists() and assets_dir.is_dir():
            shutil.rmtree(assets_dir)
        return True

    def render_dashboard(self) -> str:
        payload = self.load_payload()
        settings = self.load_settings()
        reports = self.list_reports()
        tasks = self.list_recent_tasks()
        dependency = self.dependency_status()
        binance = payload.get("exchange_credentials", {}).get("binance", {})
        okx = payload.get("exchange_credentials", {}).get("okx", {})
        task_cards = "".join(
            f"<li><a href='/tasks/{task.task_id}'>{escape(task.title)}</a> · {escape(task.status)} · {task.progress * 100:.0f}%</li>"
            for task in tasks
        ) or "<li>暂无任务记录。</li>"
        report_links = "".join(
            f"<li><a href='/reports/{escape(report.name)}' target='_blank'>{escape(report.name)}</a></li>"
            for report in reports
        ) or "<li>暂无 HTML 报告。</li>"
        package_rows = "".join(
            f"<li>{escape(name)}：{'已安装 ' + escape(str(version)) if version else '未安装'}</li>"
            for name, version in dependency["packages"].items()
        )

        return f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>量化交易控制台</title>
  <style>
    :root {{
      --bg: #f4efe4;
      --ink: #1b1d22;
      --panel: rgba(255,255,255,0.86);
      --line: rgba(27,29,34,0.12);
      --accent: #c24f2a;
      --accent-2: #115e59;
      --muted: #5f6368;
      --shadow: 0 18px 40px rgba(27,29,34,0.08);
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0; color: var(--ink);
      font-family: "PingFang SC","Hiragino Sans GB","Microsoft YaHei","Helvetica Neue",Helvetica,sans-serif;
      background:
        radial-gradient(circle at top left, rgba(194,79,42,0.18), transparent 26%),
        radial-gradient(circle at bottom right, rgba(17,94,89,0.18), transparent 24%),
        var(--bg);
    }}
    .shell {{ max-width: 1320px; margin: 0 auto; padding: 32px 20px 60px; }}
    .hero {{ display: grid; gap: 12px; margin-bottom: 24px; }}
    .eyebrow {{ font-size: 12px; letter-spacing: .18em; text-transform: uppercase; color: var(--accent); }}
    h1 {{ margin: 0; font-size: clamp(30px, 5vw, 60px); line-height: .95; font-weight: 800; max-width: 10ch; }}
    .lead {{ max-width: 64ch; color: var(--muted); font-size: 16px; line-height: 1.65; }}
    .grid {{ display: grid; grid-template-columns: 1.45fr 1fr; gap: 18px; }}
    .stack {{ display: grid; gap: 18px; }}
    .panel {{ background: var(--panel); border: 1px solid var(--line); border-radius: 18px; box-shadow: var(--shadow); padding: 18px; }}
    .panel h2 {{ margin: 0 0 12px; font-size: 18px; }}
    .meta {{ display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 10px; margin-bottom: 10px; }}
    .tile {{ background: rgba(255,255,255,0.76); border: 1px solid var(--line); border-radius: 14px; padding: 12px; }}
    .tile strong {{ display: block; font-size: 12px; color: var(--muted); text-transform: uppercase; letter-spacing: .08em; margin-bottom: 8px; }}
    .tile span {{ font-size: 16px; font-weight: 700; }}
    form {{ display: grid; gap: 12px; }}
    .field-grid {{ display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 12px; }}
    label {{ display: grid; gap: 6px; font-size: 13px; color: var(--muted); }}
    input, textarea, select {{ width: 100%; border: 1px solid var(--line); border-radius: 12px; padding: 11px 12px; background: rgba(255,255,255,0.9); color: var(--ink); font: inherit; }}
    textarea {{ min-height: 84px; resize: vertical; }}
    .actions {{ display: flex; gap: 10px; flex-wrap: wrap; }}
    button {{ appearance: none; border: none; border-radius: 999px; padding: 12px 18px; font: inherit; font-weight: 700; cursor: pointer; color: white; background: linear-gradient(135deg, var(--accent), #8d2f17); }}
    button.secondary {{ background: linear-gradient(135deg, var(--accent-2), #0f3f3d); }}
    ul {{ margin: 0; padding-left: 18px; }}
    a {{ color: var(--accent-2); text-decoration: none; }}
    @media (max-width: 980px) {{ .grid,.field-grid,.meta {{ grid-template-columns: 1fr; }} h1{{max-width:none;}} }}
  </style>
</head>
<body>
  <div class="shell">
    <section class="hero">
      <div class="eyebrow">Solo Quant Ultimate Blueprint</div>
      <h1>在浏览器里配置、运行和查看量化流程。</h1>
      <div class="lead">你可以直接在本地网页里填写 Binance / OKX 密钥、修改交易对和风控参数，然后发起抓数、研究和回测。每个任务都会跳转到独立详情页，展示进度、过程日志、结果摘要和报告链接。</div>
    </section>
    <div class="grid">
      <div class="stack">
        <section class="panel">
          <h2>工作区配置</h2>
          <div class="meta">
            <div class="tile"><strong>模式</strong><span>{escape(str(settings.mode))}</span></div>
            <div class="tile"><strong>配置文件</strong><span>{escape(str(self.settings_path))}</span></div>
            <div class="tile"><strong>报告目录</strong><span>{escape(str(Path(settings.storage.reports_dir) / "reports"))}</span></div>
          </div>
          <form method="post" action="/save-settings">
            <div class="field-grid">
              <label>运行模式
                <select name="mode">{self._mode_options(str(payload.get("mode", "paper")))}</select>
              </label>
              <label>回看天数
                <input name="lookback_days" value="{escape(str(payload.get("lookback_days", 90)))}">
              </label>
              <label>交易所（逗号分隔）
                <input name="exchanges" value="{escape(', '.join(payload.get('exchanges', [])))}">
              </label>
              <label>K线周期（逗号分隔）
                <input name="timeframes" value="{escape(', '.join(payload.get('timeframes', [])))}">
              </label>
            </div>
            <label>交易对（逗号分隔）
              <textarea name="symbols">{escape(', '.join(payload.get('symbols', [])))}</textarea>
            </label>
            <div class="field-grid">
              <label>预测 horizon bars
                <input name="label_horizon_bars" value="{escape(str(payload.get('label', {}).get('horizon_bars', 3)))}">
              </label>
              <label>标签阈值
                <input name="label_threshold" value="{escape(str(payload.get('label', {}).get('classification_threshold', 0.001)))}">
              </label>
              <label>初始资金
                <input name="initial_equity" value="{escape(str(payload.get('backtest', {}).get('initial_equity', 100000.0)))}">
              </label>
              <label>手续费 bps
                <input name="commission_bps" value="{escape(str(payload.get('backtest', {}).get('commission_bps', 5.0)))}">
              </label>
              <label>滑点 bps
                <input name="slippage_bps" value="{escape(str(payload.get('backtest', {}).get('slippage_bps', 3.0)))}">
              </label>
              <label>单标的最大仓位
                <input name="max_position_weight" value="{escape(str(payload.get('risk', {}).get('max_position_weight', 0.01)))}">
              </label>
              <label>日最大回撤
                <input name="max_daily_drawdown_pct" value="{escape(str(payload.get('risk', {}).get('max_daily_drawdown_pct', 0.02)))}">
              </label>
            </div>
            <div class="field-grid">
              <label>Binance API Key
                <input name="binance_api_key" value="{escape(str(binance.get('api_key', '')))}">
              </label>
              <label>Binance API Secret
                <input name="binance_api_secret" value="{escape(str(binance.get('api_secret', '')))}">
              </label>
              <label>Binance Password
                <input name="binance_password" value="{escape(str(binance.get('password', '')))}">
              </label>
              <label>OKX API Key
                <input name="okx_api_key" value="{escape(str(okx.get('api_key', '')))}">
              </label>
              <label>OKX API Secret
                <input name="okx_api_secret" value="{escape(str(okx.get('api_secret', '')))}">
              </label>
              <label>OKX Password
                <input name="okx_password" value="{escape(str(okx.get('password', '')))}">
              </label>
            </div>
            <div class="actions"><button type="submit">保存配置</button></div>
          </form>
        </section>
        <section class="panel">
          <h2>运行任务</h2>
          <div class="actions">
            <form method="post" action="/start/install-deps"><button class="secondary" type="submit">安装运行依赖</button></form>
            <form method="get" action="/configure/fetch-data"><button type="submit">抓取数据</button></form>
            <form method="get" action="/configure/run-research"><button class="secondary" type="submit">运行研究</button></form>
            <form method="get" action="/configure/run-backtest"><button type="submit">运行回测</button></form>
            <form method="get" action="/configure/delete-data"><button class="secondary" type="submit">删除已抓取数据</button></form>
          </div>
        </section>
      </div>
      <div class="stack">
        <section class="panel">
          <h2>运行环境</h2>
          <p><strong>Python：</strong>{escape(str(dependency["python_executable"]))}</p>
          <ul>{package_rows}</ul>
          <p><strong>安装命令：</strong></p>
          <p style="word-break:break-all;">{escape(str(dependency["install_command"]))}</p>
        </section>
        <section class="panel">
          <h2>最近任务</h2>
          <ul>{task_cards}</ul>
        </section>
        <section class="panel">
          <h2>最近报告</h2>
          <div class="actions" style="margin-bottom:10px;">
            <form method="get" action="/reports"><button class="secondary" type="submit">查看全部报告</button></form>
          </div>
          <ul>{report_links}</ul>
        </section>
      </div>
    </div>
  </div>
</body>
</html>"""

    def render_config_page(self, action: str) -> str:
        settings = self.load_settings()
        default_start, default_end = self._default_time_range(action, settings)
        start_value = self._datetime_local_value(default_start)
        end_value = self._datetime_local_value(default_end)
        title_map = {
            "fetch-data": "配置抓取数据任务",
            "run-research": "配置研究任务",
            "run-backtest": "配置回测任务",
            "delete-data": "配置数据删除任务",
        }
        title = title_map.get(action, action)
        action_label = {
            "fetch-data": "开始抓取数据",
            "run-research": "开始运行研究",
            "run-backtest": "开始运行回测",
            "delete-data": "开始删除数据",
        }.get(action, "开始执行")
        sections = []
        market_fields = """
<label>交易所（逗号分隔）<input name="exchanges" value="{exchanges}"></label>
<label>交易对（逗号分隔）<input name="symbols" value="{symbols}"></label>
<label>K线周期（逗号分隔）<input name="timeframes" value="{timeframes}"></label>
""".format(
            exchanges=escape(", ".join(settings.exchanges)),
            symbols=escape(", ".join(settings.symbols)),
            timeframes=escape(", ".join(settings.timeframes)),
        )
        if action in {"fetch-data", "run-research", "run-backtest", "delete-data"}:
            sections.append(market_fields)
        if action == "fetch-data":
            sections.append(
                f"<label>回看天数<input name='lookback_days' value='{escape(str(settings.lookback_days))}'></label>"
                f"<label>开始时间（可选）<input type='datetime-local' name='start_time' value='{escape(start_value)}'></label>"
                f"<label>结束时间（可选）<input type='datetime-local' name='end_time' value='{escape(end_value)}'></label>"
            )
        if action in {"run-research", "run-backtest"}:
            sections.append(
                f"<label>开始时间（可选）<input type='datetime-local' name='start_time' value='{escape(start_value)}'></label>"
                f"<label>结束时间（可选）<input type='datetime-local' name='end_time' value='{escape(end_value)}'></label>"
            )
            sections.append(
                f"<label>标签 horizon bars<input name='label_horizon_bars' value='{escape(str(settings.label.horizon_bars))}'></label>"
                f"<label>标签阈值<input name='label_threshold' value='{escape(str(settings.label.classification_threshold))}'></label>"
            )
        if action == "delete-data":
            sections.append(
                f"<label>开始时间（可选）<input type='datetime-local' name='start_time' value='{escape(start_value)}'></label>"
                f"<label>结束时间（可选）<input type='datetime-local' name='end_time' value='{escape(end_value)}'></label>"
            )
        if action == "run-backtest":
            sections.append(
                f"<label>初始资金<input name='initial_equity' value='{escape(str(settings.backtest.initial_equity))}'></label>"
                f"<label>手续费 bps<input name='commission_bps' value='{escape(str(settings.backtest.commission_bps))}'></label>"
                f"<label>滑点 bps<input name='slippage_bps' value='{escape(str(settings.backtest.slippage_bps))}'></label>"
                f"<label>信号延迟 bars<input name='delay_bars' value='{escape(str(settings.backtest.delay_bars))}'></label>"
                f"<label>单标的最大仓位<input name='max_position_weight' value='{escape(str(settings.risk.max_position_weight))}'></label>"
                f"<label>日最大回撤<input name='max_daily_drawdown_pct' value='{escape(str(settings.risk.max_daily_drawdown_pct))}'></label>"
            )
        section_html = "".join(f"<div class='grid'>{section}</div>" for section in sections)
        tips = {
            "fetch-data": "默认按当前配置的市场范围抓取；重复数据不会重复写入。你也可以直接改开始/结束时间覆盖默认回看范围。",
            "run-research": "研究流程会基于现有数据做特征、Alpha 和候选策略评估。开始/结束时间默认取当前市场已抓取数据范围。",
            "run-backtest": "回测会生成交互式 HTML 报告，包含 K 线、订单和权益曲线。开始/结束时间默认取当前市场已抓取数据范围。",
            "delete-data": "删除操作按交易所/交易对/周期执行，仅删除你选中的数据范围；如果填写开始/结束时间，将只删除该时间段内的数据。",
        }.get(action, "")
        return f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{escape(title)}</title>
<style>
body{{margin:0;background:#f4efe4;font-family:"PingFang SC","Microsoft YaHei",sans-serif;color:#1b1d22;}}
.shell{{max-width:1100px;margin:0 auto;padding:28px 18px 42px;}}
.panel{{background:#fffdf8;border:1px solid #e6dccf;border-radius:18px;padding:18px;box-shadow:0 14px 28px rgba(27,29,34,.06);}}
.grid{{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:14px;}}
label{{display:grid;gap:6px;font-size:13px;color:#5f6368;}}
input,textarea{{width:100%;border:1px solid #e6dccf;border-radius:12px;padding:11px 12px;font:inherit;background:#fff;}}
textarea{{min-height:86px;resize:vertical;}}
.actions{{display:flex;gap:10px;flex-wrap:wrap;margin-top:14px;}}
button{{border:none;border-radius:999px;padding:12px 18px;background:#c24f2a;color:#fff;font:inherit;font-weight:700;cursor:pointer;}}
a{{color:#115e59;text-decoration:none;}} .tip{{color:#5f6368;font-size:14px;line-height:1.6;margin-bottom:14px;}}
@media(max-width:900px){{.grid{{grid-template-columns:1fr;}}}}
</style></head><body><div class="shell"><p><a href="/">返回首页</a></p><div class="panel"><h1>{escape(title)}</h1>
<p class="tip">{escape(tips)}</p>
<form method="post" action="/start/{escape(action)}">
{section_html}
<div class="actions"><button type="submit">{escape(action_label)}</button></div>
</form></div></div></body></html>"""

    def render_task_page(self, task_id: str) -> str:
        task = self.get_task(task_id)
        if task is None:
            return "<html><body><h1>任务不存在</h1></body></html>"
        progress_percent = task.progress * 100
        logs_html = "".join(f"<li>{escape(log)}</li>" for log in task.logs) or "<li>暂无日志。</li>"
        details_html = self._render_task_details(task)
        result_json = escape(json.dumps(task.result, indent=2, ensure_ascii=False)) if task.result else "暂无结果。"
        error_html = f"<div class='error'><pre>{escape(task.error)}</pre></div>" if task.error else ""
        controls = self._task_controls(task)
        return f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{escape(task.title)}</title>
  <style>
    :root {{ --bg:#f4efe4; --panel:#fffdf8; --ink:#1b1d22; --muted:#5f6368; --line:#e6dccf; --accent:#c24f2a; --accent2:#115e59; }}
    body {{ margin:0; background:linear-gradient(180deg,#f4efe4,#fbf8f3); color:var(--ink); font-family:"PingFang SC","Microsoft YaHei","Helvetica Neue",sans-serif; }}
    .shell {{ max-width: 1320px; margin:0 auto; padding:28px 18px 48px; }}
    .grid {{ display:grid; grid-template-columns:1fr 1fr; gap:16px; }}
    .panel {{ border:1px solid var(--line); border-radius:18px; background:var(--panel); padding:16px; box-shadow:0 14px 28px rgba(27,29,34,.06); }}
    .full {{ grid-column:1 / -1; }}
    .bar {{ height:14px; border-radius:999px; background:#eadfcf; overflow:hidden; }}
    .bar > div {{ height:100%; background:linear-gradient(135deg,var(--accent2),#0d3b39); width:{progress_percent:.1f}%; }}
    pre {{ white-space:pre-wrap; word-break:break-word; font-size:12px; line-height:1.5; }}
    table {{ width:100%; border-collapse:collapse; font-size:13px; }}
    th,td {{ text-align:left; padding:8px; border-bottom:1px solid var(--line); vertical-align:top; }}
    ul {{ margin:0; padding-left:18px; }}
    a {{ color:var(--accent2); text-decoration:none; }}
    .muted {{ color:var(--muted); }}
    .error {{ border:1px solid rgba(194,79,42,.2); background:rgba(194,79,42,.08); border-radius:14px; padding:12px; }}
    @media (max-width:980px) {{ .grid {{ grid-template-columns:1fr; }} .full {{ grid-column:auto; }} }}
  </style>
</head>
<body>
  <div class="shell">
    <p><a href='/'>返回首页</a></p>
    <h1>{escape(task.title)}</h1>
    <p id="task-meta" class="muted">任务 ID：{escape(task.task_id)} · 状态：{escape(task.status)} · 更新时间：{escape(task.updated_at)}</p>
    <div id="task-controls">{controls}</div>
    <div class="bar"><div id="task-progress-bar" style="width:{progress_percent:.1f}%"></div></div>
    <p id="task-progress-text" class="muted">当前进度：{progress_percent:.1f}%</p>
    <div id="task-error">{error_html}</div>
    <div class="grid">
      <section class="panel">
        <h2>执行日志</h2>
        <ul id="task-logs">{logs_html}</ul>
      </section>
      <section class="panel">
        <h2>结果摘要</h2>
        <pre id="task-result">{result_json}</pre>
      </section>
      <section class="panel">
        <h2>任务参数</h2>
        <pre id="task-params">{escape(json.dumps(task.params, indent=2, ensure_ascii=False)) if task.params else "使用系统默认参数。"}</pre>
      </section>
      <section class="panel full" id="task-details-section">
        <h2>过程详情</h2>
        <div id="task-details">{details_html}</div>
      </section>
    </div>
    <script>
      const taskId = {json.dumps(task.task_id)};
      function esc(v) {{
        return String(v).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;');
      }}
      function renderControls(status) {{
        const parts = [];
        if (status === 'running' || status === 'pausing') parts.push(`<form method="post" action="/tasks/${{taskId}}/pause"><button type="submit">暂停</button></form>`);
        if (status === 'paused') parts.push(`<form method="post" action="/tasks/${{taskId}}/resume"><button type="submit">继续</button></form>`);
        if (['queued','running','paused','pausing'].includes(status)) parts.push(`<form method="post" action="/tasks/${{taskId}}/cancel"><button type="submit">取消</button></form>`);
        parts.push(`<form method="post" action="/tasks/${{taskId}}/delete"><button type="submit">删除记录</button></form>`);
        return parts.join('');
      }}
      async function refreshTask() {{
        const response = await fetch(`/api/tasks/${{taskId}}`);
        const data = await response.json();
        if (!data.found) return;
        document.getElementById('task-meta').textContent = `任务 ID：${{data.task_id}} · 状态：${{data.status}} · 更新时间：${{data.updated_at}}`;
        document.getElementById('task-controls').innerHTML = renderControls(data.status);
        const pct = (Number(data.progress || 0) * 100).toFixed(1);
        document.getElementById('task-progress-bar').style.width = `${{pct}}%`;
        document.getElementById('task-progress-text').textContent = `当前进度：${{pct}}%`;
        document.getElementById('task-logs').innerHTML = (data.logs || []).map((log) => `<li>${{esc(log)}}</li>`).join('') || '<li>暂无日志。</li>';
        document.getElementById('task-result').textContent = data.result && Object.keys(data.result).length ? JSON.stringify(data.result, null, 2) : '暂无结果。';
        document.getElementById('task-params').textContent = data.params && Object.keys(data.params).length ? JSON.stringify(data.params, null, 2) : '使用系统默认参数。';
        document.getElementById('task-error').innerHTML = data.error ? `<div class="error"><pre>${{esc(data.error)}}</pre></div>` : '';
        if (!['completed','failed','cancelled'].includes(data.status)) {{
          window.setTimeout(refreshTask, 1200);
        }}
      }}
      window.setTimeout(refreshTask, 1200);
    </script>
  </div>
</body>
</html>"""

    def render_reports_page(self) -> str:
        reports = self.list_reports()
        rows = []
        for report in reports:
            report_ts = datetime.fromtimestamp(report.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S")
            rows.append(
                "<tr>"
                f"<td>{escape(report.name)}</td>"
                f"<td>{escape(report_ts)}</td>"
                f"<td>{escape(self._human_size(report.stat().st_size))}</td>"
                "<td>"
                f"<a href='/reports/{escape(report.name)}' target='_blank'>打开</a>"
                f" · <form method='post' action='/reports/{escape(report.name)}/delete' style='display:inline;'>"
                "<button type='submit' style='padding:6px 12px;border-radius:999px;background:#8d2f17;color:#fff;border:none;cursor:pointer;'>删除</button>"
                "</form>"
                "</td>"
                "</tr>"
            )
        rows_html = "".join(rows) or "<tr><td colspan='4'>暂无报告。</td></tr>"
        return f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>报告列表</title>
<style>
body{{margin:0;background:#f4efe4;font-family:"PingFang SC","Microsoft YaHei",sans-serif;color:#1b1d22;}}
.shell{{max-width:1180px;margin:0 auto;padding:28px 18px 42px;}}
.panel{{background:#fffdf8;border:1px solid #e6dccf;border-radius:18px;padding:18px;box-shadow:0 14px 28px rgba(27,29,34,.06);}}
table{{width:100%;border-collapse:collapse;font-size:14px;}}
th,td{{text-align:left;padding:10px 8px;border-bottom:1px solid #e6dccf;vertical-align:top;}}
a{{color:#115e59;text-decoration:none;}}
</style></head>
<body><div class="shell"><p><a href="/">返回首页</a></p><div class="panel"><h1>报告列表</h1>
<table><thead><tr><th>报告文件</th><th>生成时间</th><th>大小</th><th>操作</th></tr></thead><tbody>{rows_html}</tbody></table>
</div></div></body></html>"""

    def _render_task_details(self, task: WebTask) -> str:
        if not task.details and not task.result:
            return "<p>暂无详细信息。</p>"
        if task.action == "fetch-data":
            cards = []
            for item in task.details:
                if "fetched_bars" not in item:
                    continue
                sample_rows = "".join(
                    "<tr>"
                    f"<td>{escape(str(sample.get('open_time', '')))}</td>"
                    f"<td>{escape(format(float(sample.get('open', 0.0)), '.6f'))}</td>"
                    f"<td>{escape(format(float(sample.get('high', 0.0)), '.6f'))}</td>"
                    f"<td>{escape(format(float(sample.get('low', 0.0)), '.6f'))}</td>"
                    f"<td>{escape(format(float(sample.get('close', 0.0)), '.6f'))}</td>"
                    f"<td>{escape(format(float(sample.get('volume', 0.0)), '.6f'))}</td>"
                    f"<td>{'是' if sample.get('is_closed') else '否'}</td>"
                    "</tr>"
                    for sample in item.get("latest_samples", [])
                ) or "<tr><td colspan='7'>暂无 K 线样本。</td></tr>"
                cards.append(
                    "<section style='border:1px solid #e6dccf;border-radius:14px;padding:14px;margin-bottom:12px;background:#fff;'>"
                    f"<h3 style='margin:0 0 8px;'>{escape(str(item.get('exchange', '')))} / {escape(str(item.get('symbol', '')))} / {escape(str(item.get('timeframe', '')))}</h3>"
                    f"<p>抓取条数：{escape(str(item.get('fetched_bars', '')))} · 写入条数：{escape(str(item.get('written_rows', '')))} · 最新时间：{escape(str(item.get('latest_open_time', '')))}</p>"
                    "<table><thead><tr><th>开盘时间</th><th>Open</th><th>High</th><th>Low</th><th>Close</th><th>Volume</th><th>已收盘</th></tr></thead>"
                    f"<tbody>{sample_rows}</tbody></table>"
                    "</section>"
                )
            return "".join(cards) or "<p>暂无抓数明细。</p>"

        cards = []
        embedded_report_name = None
        for item in task.details:
            if "reports" not in item:
                continue
            if embedded_report_name is None and item.get("reports"):
                embedded_report_name = item["reports"][0]["report_name"]
            report_links = "".join(
                f"<li><a href='/reports/{escape(report['report_name'])}' target='_blank'>{escape(report['strategy_id'])}</a></li>"
                for report in item.get("reports", [])
            ) or "<li>暂无报告。</li>"
            cards.append(
                "<section style='border:1px solid #e6dccf;border-radius:14px;padding:14px;margin-bottom:12px;background:#fff;'>"
                f"<h3 style='margin:0 0 8px;'>{escape(item.get('exchange', ''))} / {escape(item.get('symbol', ''))} / {escape(item.get('timeframe', ''))}</h3>"
                f"<p>样本条数：{escape(str(item.get('bars', '')))}</p>"
                f"<p>Top Alpha：{escape(', '.join(item.get('top_alpha_features', [])))}</p>"
                f"<p>保留特征：{escape(', '.join(item.get('retained_features', [])[:8]))}</p>"
                f"<ul>{report_links}</ul>"
                "</section>"
            )
        embedded = ""
        if task.action == "run-backtest" and embedded_report_name is not None:
            embedded = (
                "<section style='border:1px solid #e6dccf;border-radius:14px;padding:14px;margin-bottom:12px;background:#fff;'>"
                "<h3 style='margin:0 0 8px;'>K 线跟踪图表</h3>"
                f"<p><a href='/reports/{escape(embedded_report_name)}' target='_blank'>新窗口打开完整回测报告</a></p>"
                f"<iframe src='/reports/{escape(embedded_report_name)}' style='width:100%;height:780px;border:1px solid #e6dccf;border-radius:12px;background:#fff;'></iframe>"
                "</section>"
            )
        return embedded + "".join(cards) or "<p>暂无研究/回测细节。</p>"

    def _task_controls(self, task: WebTask) -> str:
        actions = []
        report_name = self._primary_report_name(task)
        if task.action == "run-backtest" and task.status == "completed" and report_name:
            actions.append(
                f"<form method='get' action='/reports/{report_name}' target='_blank'><button type='submit'>打开回测报告</button></form>"
            )
            actions.append(
                f"<form method='get' action='/reports'><button type='submit'>查看报告列表</button></form>"
            )
        if task.status in {"running", "pausing"}:
            actions.append(f"<form method='post' action='/tasks/{task.task_id}/pause'><button type='submit'>暂停</button></form>")
        if task.status == "paused":
            actions.append(f"<form method='post' action='/tasks/{task.task_id}/resume'><button type='submit'>继续</button></form>")
        if task.status in {"queued", "running", "paused", "pausing"}:
            actions.append(f"<form method='post' action='/tasks/{task.task_id}/cancel'><button type='submit'>取消</button></form>")
        actions.append(f"<form method='post' action='/tasks/{task.task_id}/delete'><button type='submit'>删除记录</button></form>")
        return f"<div style='display:flex;gap:10px;flex-wrap:wrap;margin:12px 0;'>{''.join(actions)}</div>"

    def _install_runtime_dependencies(self, task_id: str) -> Dict[str, object]:
        command = [
            sys.executable,
            "-m",
            "pip",
            "install",
            "ccxt",
            "duckdb",
            "pyarrow",
            "numpy",
            "scikit-learn",
            "xgboost",
            "pandas",
            "pyyaml",
            "apscheduler",
            "structlog",
        ]
        self._progress(task_id, f"开始安装依赖：{' '.join(command)}", 0.05, {"command": command})
        result = subprocess.run(command, capture_output=True, text=True)
        if result.stdout:
            for line in result.stdout.splitlines()[-25:]:
                self._progress(task_id, line, 0.7, None)
        if result.stderr:
            for line in result.stderr.splitlines()[-25:]:
                self._progress(task_id, line, 0.85, None)
        if result.returncode != 0:
            raise RuntimeError(f"依赖安装失败，退出码 {result.returncode}")
        return {
            "command": command,
            "returncode": result.returncode,
            "message": "依赖安装完成，请重新执行抓取数据或研究任务。",
            "python_executable": sys.executable,
        }

    def report_bytes(self, name: str) -> tuple[bytes, str] | None:
        settings = self.load_settings()
        safe_name = Path(name).name
        report_path = Path(settings.storage.reports_dir) / "reports" / safe_name
        if not report_path.exists() or not report_path.is_file():
            return None
        content_type, _ = mimetypes.guess_type(str(report_path))
        return report_path.read_bytes(), content_type or "application/octet-stream"

    def _mode_options(self, selected: str) -> str:
        modes = [("paper", "paper"), ("research", "research"), ("backtest", "backtest")]
        html = []
        for mode, label in modes:
            choice = " selected" if mode == selected else ""
            html.append(f"<option value='{mode}'{choice}>{label}</option>")
        return "".join(html)

    def _csv(self, value: str) -> list[str]:
        return [item.strip() for item in value.split(",") if item.strip()]

    def _primary_report_name(self, task: WebTask) -> Optional[str]:
        for item in task.details:
            reports = item.get("reports")
            if reports:
                return str(reports[0].get("report_name"))
        result_candidates = task.result.get("ranked_candidates") if isinstance(task.result, dict) else None
        if isinstance(result_candidates, list):
            for candidate in result_candidates:
                metadata = candidate.get("metadata", {}) if isinstance(candidate, dict) else {}
                report_name = metadata.get("report_name")
                if report_name:
                    return str(report_name)
        return None

    def _human_size(self, size: int) -> str:
        if size < 1024:
            return f"{size} B"
        if size < 1024 * 1024:
            return f"{size / 1024:.1f} KB"
        return f"{size / (1024 * 1024):.1f} MB"

    def _default_time_range(self, action: str, settings) -> tuple[Optional[datetime], Optional[datetime]]:
        if action == "fetch-data":
            end = datetime.now(timezone.utc).replace(second=0, microsecond=0)
            start = end - timedelta(days=settings.lookback_days)
            return start, end
        if not settings.exchanges or not settings.symbols or not settings.timeframes:
            return None, None
        data_store = DataStore(settings.storage.data_dir)
        start, end = data_store.time_bounds(settings.exchanges[0], settings.symbols[0], settings.timeframes[0])
        return start, end

    def _datetime_local_value(self, value: Optional[datetime]) -> str:
        if value is None:
            return ""
        if value.tzinfo is None:
            return value.strftime("%Y-%m-%dT%H:%M")
        local_value = value.astimezone().replace(second=0, microsecond=0)
        return local_value.strftime("%Y-%m-%dT%H:%M")

    def parse_task_params(self, form: Dict[str, str]) -> Dict[str, object]:
        params: Dict[str, object] = {}
        if form.get("exchanges"):
            params["exchanges"] = self._csv(form["exchanges"])
        if form.get("symbols"):
            params["symbols"] = self._csv(form["symbols"])
        if form.get("timeframes"):
            params["timeframes"] = self._csv(form["timeframes"])
        for dt_field in ("start_time", "end_time"):
            if form.get(dt_field):
                params[dt_field] = form[dt_field]
        for int_field in ("lookback_days", "label_horizon_bars", "delay_bars"):
            if form.get(int_field):
                params[int_field] = int(form[int_field])
        for float_field in ("label_threshold", "initial_equity", "commission_bps", "slippage_bps", "max_position_weight", "max_daily_drawdown_pct"):
            if form.get(float_field):
                params[float_field] = float(form[float_field])
        return params

    def _json_safe(self, value):
        if isinstance(value, dict):
            return {key: self._json_safe(item) for key, item in value.items()}
        if isinstance(value, list):
            return [self._json_safe(item) for item in value]
        if hasattr(value, "__dict__"):
            return self._json_safe(value.__dict__)
        return value


class QuantWebHandler(BaseHTTPRequestHandler):
    controller: WebController

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        if parsed.path == "/":
            self._send_html(self.controller.render_dashboard())
            return
        if parsed.path == "/reports":
            self._send_html(self.controller.render_reports_page())
            return
        if parsed.path.startswith("/api/tasks/"):
            task_id = parsed.path.split("/api/tasks/", 1)[1]
            self._send_json(self.controller.task_payload(task_id))
            return
        if parsed.path.startswith("/configure/"):
            action = parsed.path.split("/configure/", 1)[1]
            self._send_html(self.controller.render_config_page(action))
            return
        if parsed.path.startswith("/tasks/"):
            task_id = parsed.path.split("/tasks/", 1)[1]
            self._send_html(self.controller.render_task_page(task_id))
            return
        if parsed.path.startswith("/reports/"):
            name = parsed.path.split("/reports/", 1)[1]
            payload = self.controller.report_bytes(name)
            if payload is None:
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            content, content_type = payload
            if content_type.startswith("text/html"):
                content_type = "text/html; charset=utf-8"
            elif content_type.startswith("text/markdown") or content_type.startswith("text/plain"):
                content_type = f"{content_type}; charset=utf-8"
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self._write_payload(content)
            return
        self.send_error(HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length).decode("utf-8")
        form = {key: values[-1] for key, values in parse_qs(raw, keep_blank_values=True).items()}

        if self.path == "/save-settings":
            self.controller.save_from_form(form)
            self._redirect("/")
            return
        if self.path.startswith("/reports/") and self.path.endswith("/delete"):
            name = self.path.split("/reports/", 1)[1].rsplit("/delete", 1)[0]
            self.controller.delete_report(name)
            self._redirect("/reports")
            return
        if self.path.startswith("/tasks/"):
            parts = self.path.strip("/").split("/")
            if len(parts) == 3:
                _, task_id, action = parts
                self.controller.control_task(task_id, action)
                self._redirect("/")
                return
        if self.path.startswith("/start/"):
            action = self.path.rsplit("/", 1)[-1]
            params = self.controller.parse_task_params(form)
            task_id = self.controller.create_task(action, params=params)
            self._redirect(f"/tasks/{task_id}")
            return
        self.send_error(HTTPStatus.NOT_FOUND)

    def log_message(self, format: str, *args) -> None:  # noqa: A003
        return

    def _redirect(self, location: str) -> None:
        self.send_response(HTTPStatus.SEE_OTHER)
        self.send_header("Location", location)
        self.end_headers()

    def _send_html(self, body: str) -> None:
        payload = body.encode("utf-8")
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self._write_payload(payload)

    def _send_json(self, payload_obj: dict) -> None:
        payload = json.dumps(payload_obj, ensure_ascii=False).encode("utf-8")
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self._write_payload(payload)

    def _write_payload(self, payload: bytes) -> None:
        try:
            self.wfile.write(payload)
        except (BrokenPipeError, ConnectionResetError):
            return


class QuantWebServer:
    def __init__(self, settings_path: str | Path, host: str = "127.0.0.1", port: int = 8765):
        self.controller = WebController(settings_path)
        self.host = host
        self.port = port
        handler = type("BoundQuantWebHandler", (QuantWebHandler,), {"controller": self.controller})
        self.httpd = ThreadingHTTPServer((host, port), handler)

    @property
    def url(self) -> str:
        host, port = self.httpd.server_address
        return f"http://{host}:{port}/"

    def serve(self, open_browser: bool = False) -> None:
        if open_browser:
            try:
                webbrowser.open_new_tab(self.url)
            except Exception:
                pass
        try:
            self.httpd.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            self.httpd.server_close()

    def shutdown(self) -> None:
        self.httpd.shutdown()
