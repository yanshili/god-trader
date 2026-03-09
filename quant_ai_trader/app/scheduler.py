from __future__ import annotations

from typing import Dict, List

from ..config.settings import Settings


class AppScheduler:
    def __init__(self, settings: Settings):
        self.settings = settings

    def describe_jobs(self) -> List[Dict[str, object]]:
        return [
            {"name": "data_poll", "every_minutes": self.settings.schedule.data_poll_minutes},
            {"name": "daily_retrain", "hour_utc": self.settings.schedule.retrain_hour_utc},
            {"name": "weekly_alpha_refresh", "weekday_utc": self.settings.schedule.alpha_weekday_utc},
        ]

    def start(self) -> str:
        try:
            from apscheduler.schedulers.background import BackgroundScheduler  # type: ignore
        except ModuleNotFoundError:
            return "apscheduler_not_installed"
        scheduler = BackgroundScheduler(timezone="UTC")
        scheduler.start()
        return "scheduler_started"
