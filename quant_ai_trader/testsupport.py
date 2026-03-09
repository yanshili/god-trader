from __future__ import annotations

from datetime import datetime, timedelta, timezone

from .domain import MarketBar


def make_single_bar(
    exchange: str = "binance",
    symbol: str = "BTC/USDT",
    timeframe: str = "5m",
    price: float = 100.0,
) -> MarketBar:
    open_time = datetime(2024, 1, 1, tzinfo=timezone.utc)
    return MarketBar(
        exchange=exchange,
        symbol=symbol,
        timeframe=timeframe,
        open_time=open_time,
        close_time=open_time + timedelta(minutes=5),
        open=price,
        high=price * 1.01,
        low=price * 0.99,
        close=price * 1.005,
        volume=1000.0,
        source_ts=open_time,
        ingest_ts=open_time,
        is_closed=True,
    )
