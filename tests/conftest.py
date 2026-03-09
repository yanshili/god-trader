from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Dict, List, Tuple

import pytest

from quant_ai_trader.config.settings import Settings
from quant_ai_trader.domain import MarketBar


def make_bars(
    exchange: str = "binance",
    symbol: str = "BTC/USDT",
    timeframe: str = "5m",
    count: int = 180,
    start: datetime | None = None,
) -> List[MarketBar]:
    start = start or datetime(2024, 1, 1, tzinfo=timezone.utc)
    bars: List[MarketBar] = []
    price = 100.0
    step = timedelta(minutes=5 if timeframe.endswith("m") else 60)
    for index in range(count):
        regime = 1 if (index // 15) % 2 == 0 else -1
        drift = 0.0012 * regime + (0.0004 if index % 7 in (1, 2, 3) else -0.0002)
        open_price = price
        close_price = price * (1 + drift)
        high_price = max(open_price, close_price) * (1 + 0.0015)
        low_price = min(open_price, close_price) * (1 - 0.001)
        volume = 1000 + (index % 12) * 25 + (40 if regime > 0 else -20)
        open_time = start + step * index
        close_time = open_time + step
        bars.append(
            MarketBar(
                exchange=exchange,
                symbol=symbol,
                timeframe=timeframe,
                open_time=open_time,
                close_time=close_time,
                open=open_price,
                high=high_price,
                low=low_price,
                close=close_price,
                volume=volume,
                source_ts=open_time,
                ingest_ts=open_time,
                is_closed=True,
            )
        )
        price = close_price
    return bars


@pytest.fixture
def sample_bars() -> List[MarketBar]:
    return make_bars()


@pytest.fixture
def multi_market_bars() -> Dict[Tuple[str, str, str], List[MarketBar]]:
    return {
        ("binance", "BTC/USDT", "5m"): make_bars("binance", "BTC/USDT", "5m", 180),
        ("okx", "ETH/USDT", "5m"): make_bars("okx", "ETH/USDT", "5m", 180),
    }


@pytest.fixture
def test_settings(tmp_path) -> Settings:
    settings = Settings()
    settings.storage.root_dir = str(tmp_path / "storage")
    settings.storage.data_dir = str(tmp_path / "storage" / "lake")
    settings.storage.metadata_dir = str(tmp_path / "storage" / "metadata")
    settings.storage.reports_dir = str(tmp_path / "storage" / "reports")
    settings.exchanges = ["binance", "okx"]
    settings.symbols = ["BTC/USDT", "ETH/USDT"]
    settings.timeframes = ["5m"]
    return settings
