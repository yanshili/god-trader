from __future__ import annotations

from datetime import timezone
import sys
import types

from quant_ai_trader.backtest.backtester import BacktestConfig, Backtester, StrategyConfig
from quant_ai_trader.config.settings import LabelSpec
from quant_ai_trader.features.feature_generator import FeaturePipeline
from quant_ai_trader.models.model_trainer import DatasetSplitter, ModelLab
from quant_ai_trader.risk.risk_manager import RiskLimits


def test_dataset_splitter_preserves_time_order_and_trains(sample_bars):
    pipeline = FeaturePipeline()
    frame = pipeline.run(sample_bars, label_spec=LabelSpec(horizon_bars=3, classification_threshold=0.0))
    splitter = DatasetSplitter()
    bundle = splitter.split(frame, "future_direction_3")
    assert bundle.train_rows[-1]["ts"] <= bundle.validation_rows[0]["ts"]
    assert bundle.validation_rows[-1]["ts"] <= bundle.test_rows[0]["ts"]

    lab = ModelLab(splitter)
    artifact = lab.train(bundle, bundle.validation_rows, {"name": "logistic_regression", "feature_names": frame.feature_columns[:15]})
    probability = artifact.predict_proba_row(bundle.test_rows[0])
    assert artifact.version.startswith("logistic_regression-")
    assert 0.0 <= probability <= 1.0


def test_backtester_applies_costs_and_produces_metrics(sample_bars):
    pipeline = FeaturePipeline()
    frame = pipeline.run(sample_bars, label_spec=LabelSpec(horizon_bars=3, classification_threshold=0.0))
    lab = ModelLab()
    bundle = lab.splitter.split(frame, "future_direction_3")
    artifact = lab.train(bundle, bundle.validation_rows, {"name": "xgboost", "feature_names": frame.feature_columns[:20]})

    report = Backtester().run(
        StrategyConfig(
            strategy_id="test-strategy",
            exchange="binance",
            symbol="BTC/USDT",
            timeframe="5m",
            bars=sample_bars,
            feature_frame=frame,
            model_artifact=artifact,
            backtest_config=BacktestConfig(
                initial_equity=100000.0,
                commission_bps=5.0,
                slippage_bps=3.0,
                volatility_slippage_multiplier=0.1,
                delay_bars=1,
                min_trade_unit=0.0001,
            ),
            risk_limits=RiskLimits(),
        )
    )
    assert report.metrics["trades"] >= 0
    assert len(report.equity_curve) > 2
    assert "max_drawdown" in report.metrics


def test_backtester_handles_naive_bar_times_with_aware_date_range(sample_bars):
    naive_bars = []
    for bar in sample_bars:
        naive_bars.append(
            bar.__class__(
                exchange=bar.exchange,
                symbol=bar.symbol,
                timeframe=bar.timeframe,
                open_time=bar.open_time.replace(tzinfo=None),
                close_time=bar.close_time.replace(tzinfo=None),
                open=bar.open,
                high=bar.high,
                low=bar.low,
                close=bar.close,
                volume=bar.volume,
                source_ts=bar.source_ts.replace(tzinfo=None),
                ingest_ts=bar.ingest_ts.replace(tzinfo=None),
                is_closed=bar.is_closed,
            )
        )
    pipeline = FeaturePipeline()
    frame = pipeline.run(sample_bars, label_spec=LabelSpec(horizon_bars=3, classification_threshold=0.0))
    lab = ModelLab()
    bundle = lab.splitter.split(frame, "future_direction_3")
    artifact = lab.train(bundle, bundle.validation_rows, {"name": "random_forest", "feature_names": frame.feature_columns[:20]})
    report = Backtester().run(
        StrategyConfig(
            strategy_id="naive-time-test",
            exchange="binance",
            symbol="BTC/USDT",
            timeframe="5m",
            bars=naive_bars,
            feature_frame=frame,
            model_artifact=artifact,
            backtest_config=BacktestConfig(
                initial_equity=100000.0,
                commission_bps=5.0,
                slippage_bps=3.0,
                volatility_slippage_multiplier=0.1,
                delay_bars=1,
                min_trade_unit=0.0001,
            ),
            risk_limits=RiskLimits(),
        ),
        date_range=(sample_bars[10].open_time.astimezone(timezone.utc), sample_bars[40].open_time.astimezone(timezone.utc)),
    )
    assert len(report.equity_curve) > 2


def test_xgboost_failure_falls_back_to_random_forest(sample_bars, monkeypatch):
    pipeline = FeaturePipeline()
    frame = pipeline.run(sample_bars, label_spec=LabelSpec(horizon_bars=3, classification_threshold=0.0))
    lab = ModelLab()
    bundle = lab.splitter.split(frame, "future_direction_3")

    class BrokenXGBClassifier:
        def __init__(self, *args, **kwargs):
            pass

        def fit(self, *args, **kwargs):
            raise RuntimeError("libomp missing")

    broken_module = types.SimpleNamespace(XGBClassifier=BrokenXGBClassifier)
    monkeypatch.setitem(sys.modules, "xgboost", broken_module)

    artifact = lab.train(bundle, bundle.validation_rows, {"name": "xgboost", "feature_names": frame.feature_columns[:20]})
    probability = artifact.predict_proba_row(bundle.test_rows[0])
    assert artifact.metadata["effective_model_name"] == "random_forest"
    assert "libomp missing" in artifact.metadata["fallback_reason"]
    assert 0.0 <= probability <= 1.0


def test_logistic_regression_training_handles_extreme_feature_values(sample_bars):
    pipeline = FeaturePipeline()
    frame = pipeline.run(sample_bars, label_spec=LabelSpec(horizon_bars=3, classification_threshold=0.0))
    for index, row in enumerate(frame.rows):
        if row.get("future_direction_3") is None:
            continue
        row["extreme_feature"] = 1e12 if index % 2 == 0 else -1e12
        row["tiny_feature"] = 1e-12 if index % 3 == 0 else -1e-12
    frame.feature_columns.extend(["extreme_feature", "tiny_feature"])

    lab = ModelLab()
    bundle = lab.splitter.split(frame, "future_direction_3")
    artifact = lab.train(bundle, bundle.validation_rows, {"name": "logistic_regression", "feature_names": ["extreme_feature", "tiny_feature"]})
    probability = artifact.predict_proba_row(bundle.test_rows[0])
    assert artifact.metadata["normalized_features"] is True
    assert 0.0 <= probability <= 1.0
