from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import datetime, timedelta, timezone
from typing import Iterable, List

import os

from ..config.settings import ExchangeCredential
from ..domain import MarketBar
from ..utils import timeframe_seconds, utc_now


class DataSource(ABC):
    @abstractmethod
    def fetch_ohlcv(
        self,
        exchange: str,
        symbol: str,
        timeframe: str,
        start: datetime,
        end: datetime,
    ) -> List[MarketBar]:
        raise NotImplementedError


class CCXTDataSource(DataSource):
    def __init__(self, credentials: Optional[dict] = None):
        self.credentials = credentials or {}

    def fetch_ohlcv(
        self,
        exchange: str,
        symbol: str,
        timeframe: str,
        start: datetime,
        end: datetime,
    ) -> List[MarketBar]:
        try:
            import ccxt  # type: ignore
        except ModuleNotFoundError as exc:
            raise RuntimeError("ccxt is not installed") from exc

        credential = self._resolve_credentials(exchange)
        exchange_cls = getattr(ccxt, exchange)
        client = exchange_cls(
            {
                "apiKey": credential.api_key,
                "secret": credential.api_secret,
                "password": credential.password or None,
                "enableRateLimit": credential.enable_rate_limit,
            }
        )
        since = int(start.timestamp() * 1000)
        all_bars: List[MarketBar] = []
        step_ms = timeframe_seconds(timeframe) * 1000
        cursor = since
        while cursor < int(end.timestamp() * 1000):
            rows = client.fetch_ohlcv(symbol, timeframe=timeframe, since=cursor, limit=1000)
            if not rows:
                break
            for item in rows:
                open_time = datetime.fromtimestamp(item[0] / 1000, tz=timezone.utc)
                close_time = open_time + timedelta(seconds=timeframe_seconds(timeframe))
                all_bars.append(
                    MarketBar(
                        exchange=exchange,
                        symbol=symbol,
                        timeframe=timeframe,
                        open_time=open_time,
                        close_time=close_time,
                        open=float(item[1]),
                        high=float(item[2]),
                        low=float(item[3]),
                        close=float(item[4]),
                        volume=float(item[5]),
                        source_ts=utc_now(),
                        ingest_ts=utc_now(),
                        is_closed=close_time <= utc_now(),
                    )
                )
            cursor = rows[-1][0] + step_ms
        deduped = {(bar.exchange, bar.symbol, bar.timeframe, bar.open_time): bar for bar in all_bars}
        return sorted(deduped.values(), key=lambda bar: bar.open_time)

    def _resolve_credentials(self, exchange: str) -> ExchangeCredential:
        config = self.credentials.get(exchange) if isinstance(self.credentials, dict) else None
        if isinstance(config, ExchangeCredential):
            return config
        if isinstance(config, dict):
            return ExchangeCredential(**config)
        prefix = exchange.upper()
        return ExchangeCredential(
            api_key=os.getenv(f"{prefix}_API_KEY", ""),
            api_secret=os.getenv(f"{prefix}_API_SECRET", ""),
            password=os.getenv(f"{prefix}_PASSWORD", ""),
            enable_rate_limit=True,
        )


class InMemoryDataSource(DataSource):
    def __init__(self, bars: Iterable[MarketBar]):
        self._bars = list(bars)

    def fetch_ohlcv(
        self,
        exchange: str,
        symbol: str,
        timeframe: str,
        start: datetime,
        end: datetime,
    ) -> List[MarketBar]:
        return [
            bar
            for bar in self._bars
            if bar.exchange == exchange
            and bar.symbol == symbol
            and bar.timeframe == timeframe
            and start <= bar.open_time < end
        ]
