from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

from ..backtest.reporting import BacktestReportRenderer
from ..domain import StrategyEvaluationReport
from ..utils import ensure_directory, utc_now, write_jsonl


class PerformanceTracker:
    def __init__(self, root_dir: str | Path):
        self.root_dir = ensure_directory(Path(root_dir))
        self.snapshots_dir = ensure_directory(self.root_dir / "snapshots")
        self.reports_dir = ensure_directory(self.root_dir / "reports")
        self.renderer = BacktestReportRenderer(self.reports_dir)

    def record(self, report: StrategyEvaluationReport) -> Path:
        payload = {
            "captured_at": utc_now().isoformat(),
            "strategy_id": report.strategy_id,
            "model_version": report.model_version,
            "metrics": report.metrics,
            "metadata": report.metadata,
        }
        target = self.snapshots_dir / "performance.jsonl"
        existing = []
        if target.exists():
            from ..utils import read_jsonl

            existing = read_jsonl(target)
        existing.append(payload)
        write_jsonl(target, existing)
        return target

    def generate_daily_report(self, report: StrategyEvaluationReport) -> Tuple[Path, Path]:
        return self.renderer.render(report)
