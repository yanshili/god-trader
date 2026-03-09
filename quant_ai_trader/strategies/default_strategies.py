from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Tuple

from ..domain import ModelArtifact
from ..utils import clamp, utc_now


@dataclass(frozen=True)
class RuleStrategySpec:
    name: str
    logic_summary: str
    signal_fn: Callable[[dict], Tuple[int, float]]


def _trend_follow_signal(row: dict) -> Tuple[int, float]:
    price_to_sma = row.get("price_to_sma_20")
    slope = row.get("sma_slope_20")
    if price_to_sma is None or slope is None:
        return 0, 0.0
    if price_to_sma > 1.01 and slope > 0:
        return 1, min((price_to_sma - 1.0) + slope, 1.0)
    if price_to_sma < 0.99 and slope < 0:
        return -1, min((1.0 - price_to_sma) + abs(slope), 1.0)
    return 0, 0.0


def _mean_reversion_signal(row: dict) -> Tuple[int, float]:
    zscore = row.get("zscore_20")
    if zscore is None:
        return 0, 0.0
    if zscore <= -1.0:
        return 1, min(abs(zscore) / 2, 1.0)
    if zscore >= 1.0:
        return -1, min(abs(zscore) / 2, 1.0)
    return 0, 0.0


def _breakout_signal(row: dict) -> Tuple[int, float]:
    breakout = row.get("breakout_20")
    breakdown = row.get("breakdown_20")
    if breakout is None or breakdown is None:
        return 0, 0.0
    if breakout > 1.01:
        return 1, min(breakout - 1.0, 1.0)
    if breakdown < 0.99:
        return -1, min(1.0 - breakdown, 1.0)
    return 0, 0.0


def default_rule_strategies() -> List[RuleStrategySpec]:
    return [
        RuleStrategySpec(
            name="trend_follow",
            logic_summary="Long when price is above SMA(20) with positive slope; short when below SMA(20) with negative slope.",
            signal_fn=_trend_follow_signal,
        ),
        RuleStrategySpec(
            name="mean_reversion",
            logic_summary="Long when Z-score(20) <= -1; short when Z-score(20) >= 1.",
            signal_fn=_mean_reversion_signal,
        ),
        RuleStrategySpec(
            name="breakout",
            logic_summary="Long when price breaks above 20-bar high; short when price breaks below 20-bar low.",
            signal_fn=_breakout_signal,
        ),
    ]


def artifact_from_rule(strategy_id: str, spec: RuleStrategySpec, feature_names: List[str]) -> ModelArtifact:
    def predictor(row: dict) -> float:
        side, strength = spec.signal_fn(row)
        strength = clamp(strength, 0.0, 1.0)
        if side > 0:
            return 0.5 + 0.45 * strength
        if side < 0:
            return 0.5 - 0.45 * strength
        return 0.5

    return ModelArtifact(
        model_name=f"rule_{spec.name}",
        version=strategy_id,
        feature_names=feature_names,
        weights={},
        bias=0.0,
        train_start=utc_now(),
        train_end=utc_now(),
        validation_metrics={},
        metadata={"logic_summary": spec.logic_summary, "model_type": "rule"},
        predictor=predictor,
    )
