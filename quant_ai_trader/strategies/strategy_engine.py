from __future__ import annotations

from typing import List

from ..domain import FeatureFrame, ModelArtifact, SignalEvent
from ..utils import clamp


class StrategyEngine:
    def __init__(
        self,
        probability_up_threshold: float = 0.55,
        probability_down_threshold: float = 0.45,
        default_weight: float = 0.01,
        holding_bars: int = 3,
    ):
        self.probability_up_threshold = probability_up_threshold
        self.probability_down_threshold = probability_down_threshold
        self.default_weight = default_weight
        self.holding_bars = holding_bars

    def generate(self, model_artifact: ModelArtifact, feature_frame: FeatureFrame) -> List[SignalEvent]:
        signals: List[SignalEvent] = []
        for row in feature_frame.rows:
            probability_up = model_artifact.predict_proba_row(row)
            score = probability_up - 0.5
            if probability_up >= self.probability_up_threshold:
                side = 1
            elif probability_up <= self.probability_down_threshold:
                side = -1
            else:
                side = 0
            target_weight = 0.0
            if side != 0:
                conviction = clamp(abs(score) * 4, 0.25, 1.0)
                target_weight = side * self.default_weight * conviction
            signals.append(
                SignalEvent(
                    ts=row["ts"],
                    strategy_id=model_artifact.version,
                    exchange=row["exchange"],
                    symbol=row["symbol"],
                    timeframe=row["timeframe"],
                    score=score,
                    probability_up=probability_up,
                    target_side=side,
                    target_weight=target_weight,
                    holding_bars=self.holding_bars,
                )
            )
        return signals
