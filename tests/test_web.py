from __future__ import annotations

import time

from quant_ai_trader.app.web import QuantWebHandler, WebController
from quant_ai_trader.config.settings import save_settings
from quant_ai_trader.data.data_store import DataStore


def test_web_controller_can_save_settings_and_render(tmp_path):
    settings_path = tmp_path / "settings.yaml"
    save_settings(
        settings_path,
        {
            "mode": "paper",
            "exchanges": ["binance"],
            "symbols": ["BTC/USDT"],
            "timeframes": ["5m"],
            "lookback_days": 30,
            "label": {"horizon_bars": 3, "classification_threshold": 0.001},
            "backtest": {"initial_equity": 100000.0, "commission_bps": 5.0, "slippage_bps": 3.0},
            "risk": {"max_position_weight": 0.01, "max_daily_drawdown_pct": 0.02},
            "exchange_credentials": {"binance": {"api_key": "", "api_secret": "", "password": ""}},
        },
    )
    controller = WebController(settings_path)
    controller.save_from_form(
        {
            "mode": "paper",
            "exchanges": "binance, okx",
            "symbols": "BTC/USDT, ETH/USDT",
            "timeframes": "5m, 15m",
            "lookback_days": "90",
            "label_horizon_bars": "5",
            "label_threshold": "0.002",
            "initial_equity": "200000",
            "commission_bps": "4",
            "slippage_bps": "2",
            "max_position_weight": "0.02",
            "max_daily_drawdown_pct": "0.03",
            "binance_api_key": "demo",
            "binance_api_secret": "secret",
            "binance_password": "",
            "okx_api_key": "",
            "okx_api_secret": "",
            "okx_password": "",
        }
    )
    html = controller.render_dashboard()
    payload = controller.load_payload()
    assert "量化交易控制台" in html
    assert payload["lookback_days"] == 90
    assert payload["exchange_credentials"]["binance"]["api_key"] == "demo"


def test_web_controller_lists_and_serves_reports(tmp_path):
    settings_path = tmp_path / "settings.yaml"
    reports_dir = tmp_path / "storage" / "reports" / "reports"
    reports_dir.mkdir(parents=True)
    report_path = reports_dir / "demo_report.html"
    report_path.write_text("<html><body>demo</body></html>", encoding="utf-8")
    save_settings(
        settings_path,
        {
            "mode": "paper",
            "exchanges": ["binance"],
            "symbols": ["BTC/USDT"],
            "timeframes": ["5m"],
            "lookback_days": 30,
            "storage": {"reports_dir": str(tmp_path / "storage" / "reports")},
        },
    )
    controller = WebController(settings_path)
    reports = controller.list_reports()
    served = controller.report_bytes("demo_report.html")
    assert reports[0].name == "demo_report.html"
    assert served is not None
    assert b"demo" in served[0]


def test_reports_are_sorted_by_newest_first(tmp_path):
    settings_path = tmp_path / "settings.yaml"
    reports_dir = tmp_path / "storage" / "reports" / "reports"
    reports_dir.mkdir(parents=True)
    older = reports_dir / "older.html"
    newer = reports_dir / "newer.html"
    older.write_text("<html>older</html>", encoding="utf-8")
    newer.write_text("<html>newer</html>", encoding="utf-8")
    older.touch()
    time.sleep(0.01)
    newer.touch()
    save_settings(
        settings_path,
        {
            "mode": "paper",
            "exchanges": ["binance"],
            "symbols": ["BTC/USDT"],
            "timeframes": ["5m"],
            "lookback_days": 30,
            "storage": {"reports_dir": str(tmp_path / "storage" / "reports")},
        },
    )
    controller = WebController(settings_path)
    reports = controller.list_reports()
    assert [report.name for report in reports[:2]] == ["newer.html", "older.html"]


def test_web_controller_creates_task_page(tmp_path):
    settings_path = tmp_path / "settings.yaml"
    save_settings(
        settings_path,
        {
            "mode": "paper",
            "exchanges": ["binance"],
            "symbols": ["BTC/USDT"],
            "timeframes": ["5m"],
            "lookback_days": 30,
        },
    )
    controller = WebController(settings_path)
    task_id = controller.create_task("run-research")
    for _ in range(50):
        task = controller.get_task(task_id)
        if task and task.status in {"completed", "failed"}:
            break
        time.sleep(0.05)
    html = controller.render_task_page(task_id)
    assert "运行研究流程" in html
    assert "执行日志" in html
    assert "/api/tasks/" in html


def test_fetch_task_page_renders_latest_bar_samples(tmp_path):
    settings_path = tmp_path / "settings.yaml"
    save_settings(
        settings_path,
        {
            "mode": "paper",
            "exchanges": ["binance"],
            "symbols": ["BTC/USDT"],
            "timeframes": ["5m"],
            "lookback_days": 30,
        },
    )
    controller = WebController(settings_path)
    task_id = controller.create_task("fetch-data")
    task = controller.get_task(task_id)
    assert task is not None
    controller._update_task(
        task_id,
        status="completed",
        progress=1.0,
        detail={
            "exchange": "binance",
            "symbol": "BTC/USDT",
            "timeframe": "5m",
            "fetched_bars": 100,
            "written_rows": 100,
            "latest_open_time": "2024-01-01T00:00:00+00:00",
            "latest_samples": [
                {
                    "open_time": "2024-01-01T00:00:00+00:00",
                    "open": 100.0,
                    "high": 101.0,
                    "low": 99.5,
                    "close": 100.8,
                    "volume": 1234.5,
                    "is_closed": True,
                }
            ],
        },
    )
    html = controller.render_task_page(task_id)
    assert "暂无 K 线样本" not in html
    assert "开盘时间" in html
    assert "100.800000" in html


def test_backtest_task_page_embeds_report_iframe(tmp_path):
    settings_path = tmp_path / "settings.yaml"
    reports_dir = tmp_path / "storage" / "reports" / "reports"
    reports_dir.mkdir(parents=True)
    (reports_dir / "demo_report.html").write_text("<html><body>report</body></html>", encoding="utf-8")
    save_settings(
        settings_path,
        {
            "mode": "paper",
            "exchanges": ["binance"],
            "symbols": ["BTC/USDT"],
            "timeframes": ["5m"],
            "lookback_days": 30,
            "storage": {"reports_dir": str(tmp_path / "storage" / "reports")},
        },
    )
    controller = WebController(settings_path)
    task_id = controller.create_task("run-backtest")
    controller._update_task(
        task_id,
        status="completed",
        progress=1.0,
        detail={
            "exchange": "binance",
            "symbol": "BTC/USDT",
            "timeframe": "5m",
            "reports": [{"strategy_id": "demo", "report_name": "demo_report.html", "metrics": {}}],
        },
    )
    html = controller.render_task_page(task_id)
    assert "K 线跟踪图表" in html
    assert "iframe" in html
    assert "demo_report.html" in html
    assert "打开回测报告" in html
    assert "查看报告列表" in html


def test_task_payload_returns_serializable_state(tmp_path):
    settings_path = tmp_path / "settings.yaml"
    save_settings(
        settings_path,
        {
            "mode": "paper",
            "exchanges": ["binance"],
            "symbols": ["BTC/USDT"],
            "timeframes": ["5m"],
            "lookback_days": 30,
        },
    )
    controller = WebController(settings_path)
    task_id = controller.create_task("fetch-data", params={"lookback_days": 7, "symbols": ["BTC/USDT"]})
    controller._update_task(task_id, status="running", progress=0.5, log="halfway", result={"written": 10})
    payload = controller.task_payload(task_id)
    assert payload["found"] is True
    assert payload["task_id"] == task_id
    assert payload["params"]["lookback_days"] == 7
    assert payload["result"]["written"] == 10


def test_config_page_shows_action_specific_fields(tmp_path):
    settings_path = tmp_path / "settings.yaml"
    save_settings(
        settings_path,
        {
            "mode": "paper",
            "exchanges": ["binance"],
            "symbols": ["BTC/USDT"],
            "timeframes": ["5m"],
            "lookback_days": 30,
            "label": {"horizon_bars": 3, "classification_threshold": 0.001},
            "backtest": {"initial_equity": 100000.0, "commission_bps": 5.0, "slippage_bps": 3.0, "delay_bars": 1},
            "risk": {"max_position_weight": 0.01, "max_daily_drawdown_pct": 0.02},
        },
    )
    controller = WebController(settings_path)
    fetch_html = controller.render_config_page("fetch-data")
    research_html = controller.render_config_page("run-research")
    backtest_html = controller.render_config_page("run-backtest")
    delete_html = controller.render_config_page("delete-data")

    assert "回看天数" in fetch_html
    assert "初始资金" not in fetch_html
    assert "标签 horizon bars" in research_html
    assert "初始资金" not in research_html
    assert "初始资金" in backtest_html
    assert "手续费 bps" in backtest_html
    assert "标签 horizon bars" not in delete_html
    assert "开始时间（可选）" in fetch_html
    assert "开始时间（可选）" in research_html
    assert "开始时间（可选）" in backtest_html
    assert "开始时间（可选）" in delete_html


def test_config_page_prefills_data_time_range_for_research_and_backtest(tmp_path, sample_bars):
    settings_path = tmp_path / "settings.yaml"
    storage_root = tmp_path / "storage"
    save_settings(
        settings_path,
        {
            "mode": "paper",
            "exchanges": ["binance"],
            "symbols": ["BTC/USDT"],
            "timeframes": ["5m"],
            "lookback_days": 30,
            "storage": {
                "root_dir": str(storage_root),
                "data_dir": str(storage_root / "lake"),
                "metadata_dir": str(storage_root / "metadata"),
                "reports_dir": str(storage_root / "reports"),
            },
        },
    )
    store = DataStore(storage_root / "lake")
    store.write_bars(sample_bars[:24])

    controller = WebController(settings_path)
    research_html = controller.render_config_page("run-research")
    backtest_html = controller.render_config_page("run-backtest")
    expected_start = sample_bars[0].open_time.astimezone().replace(second=0, microsecond=0).strftime("%Y-%m-%dT%H:%M")
    expected_end = sample_bars[23].open_time.astimezone().replace(second=0, microsecond=0).strftime("%Y-%m-%dT%H:%M")

    assert f"value='{expected_start}'" in research_html
    assert f"value='{expected_end}'" in research_html
    assert f"value='{expected_start}'" in backtest_html
    assert f"value='{expected_end}'" in backtest_html


def test_parse_task_params_includes_time_range(tmp_path):
    settings_path = tmp_path / "settings.yaml"
    save_settings(
        settings_path,
        {
            "mode": "paper",
            "exchanges": ["binance"],
            "symbols": ["BTC/USDT"],
            "timeframes": ["5m"],
            "lookback_days": 30,
        },
    )
    controller = WebController(settings_path)
    params = controller.parse_task_params(
        {
            "exchanges": "binance",
            "symbols": "BTC/USDT",
            "timeframes": "5m",
            "start_time": "2024-01-01T00:00",
            "end_time": "2024-01-02T00:00",
            "lookback_days": "7",
        }
    )

    assert params["start_time"] == "2024-01-01T00:00"
    assert params["end_time"] == "2024-01-02T00:00"
    assert params["lookback_days"] == 7


def test_reports_page_lists_and_deletes_reports(tmp_path):
    settings_path = tmp_path / "settings.yaml"
    reports_root = tmp_path / "storage" / "reports"
    reports_dir = reports_root / "reports"
    reports_dir.mkdir(parents=True)
    report_path = reports_dir / "demo_report.html"
    report_path.write_text("<html><body>demo</body></html>", encoding="utf-8")
    report_path.with_suffix(".md").write_text("# demo", encoding="utf-8")
    save_settings(
        settings_path,
        {
            "mode": "paper",
            "exchanges": ["binance"],
            "symbols": ["BTC/USDT"],
            "timeframes": ["5m"],
            "lookback_days": 30,
            "storage": {"reports_dir": str(reports_root)},
        },
    )
    controller = WebController(settings_path)
    html = controller.render_reports_page()
    assert "报告列表" in html
    assert "demo_report.html" in html
    assert "删除" in html

    deleted = controller.delete_report("demo_report.html")
    assert deleted is True
    assert not report_path.exists()
    assert not report_path.with_suffix(".md").exists()


def test_update_task_returns_false_after_task_deleted(tmp_path):
    settings_path = tmp_path / "settings.yaml"
    save_settings(
        settings_path,
        {
            "mode": "paper",
            "exchanges": ["binance"],
            "symbols": ["BTC/USDT"],
            "timeframes": ["5m"],
            "lookback_days": 30,
        },
    )
    controller = WebController(settings_path)
    task_id = controller.create_task("fetch-data")
    controller.control_task(task_id, "delete")
    updated = controller._update_task(task_id, status="failed", error="should_ignore")
    assert updated is False


def test_handler_write_payload_ignores_broken_pipe():
    class BrokenWriter:
        def write(self, payload):
            raise BrokenPipeError("client disconnected")

    handler = object.__new__(QuantWebHandler)
    handler.wfile = BrokenWriter()
    handler._write_payload(b"demo")
