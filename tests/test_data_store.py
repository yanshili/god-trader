from __future__ import annotations

from datetime import timedelta

from quant_ai_trader.data.data_store import DataStore


def test_data_store_is_idempotent_and_detects_gaps(sample_bars, tmp_path):
    store = DataStore(tmp_path / "lake")
    first_write = store.write_bars(sample_bars)
    second_write = store.write_bars(sample_bars)
    assert first_write == len(sample_bars)
    assert second_write == len(sample_bars)

    loaded = store.read_bars("binance", "BTC/USDT", "5m")
    assert len(loaded) == len(sample_bars)

    gapped = sample_bars[:20] + sample_bars[21:]
    gaps = store.detect_gaps(gapped, "5m")
    assert len(gaps) == 1
    assert gaps[0].expected_open_time == sample_bars[20].open_time

    latest = store.latest_open_time("binance", "BTC/USDT", "5m")
    assert latest == sample_bars[-1].open_time

    latest_bars = store.latest_bars("binance", "BTC/USDT", "5m", limit=3)
    assert len(latest_bars) == 3
    assert latest_bars[-1].open_time == sample_bars[-1].open_time


def test_data_store_can_delete_partial_time_range(sample_bars, tmp_path):
    store = DataStore(tmp_path / "lake")
    store.write_bars(sample_bars)

    start = sample_bars[10].open_time
    end = sample_bars[20].open_time
    summary = store.delete_market_data("binance", "BTC/USDT", "5m", start=start, end=end)

    remaining = store.read_bars("binance", "BTC/USDT", "5m")
    assert summary["deleted_rows"] == 10
    assert summary["remaining_rows"] == len(sample_bars) - 10
    assert len(remaining) == len(sample_bars) - 10
    assert all(not (start <= bar.open_time < end) for bar in remaining)
