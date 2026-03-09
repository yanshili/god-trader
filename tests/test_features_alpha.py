from __future__ import annotations

from quant_ai_trader.alpha.alpha_miner import AlphaMiner
from quant_ai_trader.config.settings import LabelSpec
from quant_ai_trader.features.feature_generator import FeaturePipeline


def test_feature_pipeline_generates_large_factor_set_and_no_future_leak(sample_bars):
    pipeline = FeaturePipeline()
    frame = pipeline.run(sample_bars, label_spec=LabelSpec(horizon_bars=3, classification_threshold=0.0))
    assert len(frame.feature_columns) >= 100
    assert "future_direction_3" in frame.label_columns
    assert frame.rows[0]["return_2"] is None
    original_feature = frame.rows[10]["return_5"]

    mutated = list(sample_bars)
    future_bar = mutated[60]
    mutated[60] = future_bar.__class__(
        exchange=future_bar.exchange,
        symbol=future_bar.symbol,
        timeframe=future_bar.timeframe,
        open_time=future_bar.open_time,
        close_time=future_bar.close_time,
        open=future_bar.open,
        high=future_bar.high,
        low=future_bar.low,
        close=future_bar.close * 5,
        volume=future_bar.volume,
        source_ts=future_bar.source_ts,
        ingest_ts=future_bar.ingest_ts,
        is_closed=future_bar.is_closed,
    )
    mutated_frame = pipeline.run(mutated, label_spec=LabelSpec(horizon_bars=3, classification_threshold=0.0))
    assert mutated_frame.rows[10]["return_5"] == original_feature


def test_alpha_miner_retains_strong_uncorrelated_features(sample_bars):
    pipeline = FeaturePipeline()
    frame = pipeline.run(sample_bars, label_spec=LabelSpec(horizon_bars=3, classification_threshold=0.0))
    for row in frame.rows:
        future_label = row.get("future_direction_3")
        row["oracle_signal"] = None if future_label is None else float(future_label)
        row["oracle_signal_copy"] = row["oracle_signal"]
    frame.feature_columns.extend(["oracle_signal", "oracle_signal_copy"])

    miner = AlphaMiner(min_abs_ic=0.03, correlation_threshold=0.8)
    results = miner.rank(frame, "future_direction_3")
    top = results[0]
    copy_result = next(item for item in results if item.feature_name == "oracle_signal_copy")
    assert top.feature_name == "oracle_signal"
    assert top.retained is True
    assert copy_result.retained is False
    assert copy_result.rejection_reason == "correlation_clustered"
