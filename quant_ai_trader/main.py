from __future__ import annotations

import argparse
import json
import subprocess
import sys
import warnings
from pathlib import Path

try:
    from urllib3.exceptions import NotOpenSSLWarning  # type: ignore
except Exception:  # pragma: no cover
    NotOpenSSLWarning = None

if NotOpenSSLWarning is not None:
    warnings.filterwarnings("ignore", category=NotOpenSSLWarning)

from .app.pipeline import SoloQuantApp
from .app.scheduler import AppScheduler
from .app.web import QuantWebServer
from .config.settings import Settings, load_settings


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Solo quant blueprint CLI")
    parser.add_argument("--settings", default="config/settings.yaml", help="Path to settings file")
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("doctor", help="Show environment and scheduler configuration")
    subparsers.add_parser("sample-config", help="Print the loaded configuration as JSON")
    subparsers.add_parser("install-deps", help="Install runtime dependencies into the current Python interpreter")
    subparsers.add_parser("fetch-data", help="Fetch market data via CCXT and store it")
    subparsers.add_parser("run-research", help="Run one research/evolution cycle")
    subparsers.add_parser("run-backtest", help="Run a research cycle and print top candidate metrics")
    subparsers.add_parser("run-scheduler", help="Describe and start the scheduler")
    web_parser = subparsers.add_parser("web", help="Start the local web control panel")
    web_parser.add_argument("--host", default="127.0.0.1")
    web_parser.add_argument("--port", default=8765, type=int)
    web_parser.add_argument("--no-browser", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    settings = load_settings(args.settings)

    if args.command == "doctor":
        scheduler = AppScheduler(settings)
        payload = {
            "mode": settings.mode,
            "exchanges": settings.exchanges,
            "symbols": settings.symbols,
            "timeframes": settings.timeframes,
            "jobs": scheduler.describe_jobs(),
        }
        print(json.dumps(payload, indent=2, default=str))
        return 0

    if args.command == "sample-config":
        print(json.dumps(settings.__dict__, indent=2, default=lambda value: value.__dict__))
        return 0

    if args.command == "install-deps":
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
        print(json.dumps({"message": "Installing runtime dependencies", "command": command}, indent=2))
        completed = subprocess.run(command)
        return completed.returncode

    app = SoloQuantApp(settings=settings)

    if args.command == "web":
        server = QuantWebServer(args.settings, host=args.host, port=args.port)
        payload = {
            "url": server.url,
            "settings": args.settings,
            "message": "Web 控制台已启动。请保持当前终端不要退出，然后在浏览器打开该地址；启动 Web 本身不会自动抓取数据，需在页面点击“抓取数据”。",
        }
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        server.serve(open_browser=not args.no_browser)
        return 0

    if args.command == "run-scheduler":
        scheduler = AppScheduler(settings)
        payload = {"jobs": scheduler.describe_jobs(), "status": scheduler.start()}
        print(json.dumps(payload, indent=2))
        return 0

    if args.command == "fetch-data":
        summary = app.refresh_market_data()
        print(json.dumps(summary, indent=2, default=str))
        return 0

    result = app.run_research_cycle()
    if args.command == "run-research":
        payload = {
            "candidate_count": result["candidate_count"],
            "promotion": result["promotion"].__dict__,
            "report_dir": settings.storage.reports_dir,
        }
        print(json.dumps(payload, indent=2, default=str))
        return 0

    ranked_candidates = result["ranked_candidates"]
    if ranked_candidates:
        top_report = ranked_candidates[0]
        print(
            json.dumps(
                {
                    "strategy_id": top_report.strategy_id,
                    "metrics": top_report.metrics,
                    "report_dir": settings.storage.reports_dir,
                },
                indent=2,
            )
        )
    else:
        print(json.dumps({"strategy_id": None, "metrics": {}, "report_dir": settings.storage.reports_dir}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
