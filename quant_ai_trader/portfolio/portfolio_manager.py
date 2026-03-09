from __future__ import annotations

from typing import Dict, List, Tuple

from ..domain import PositionSnapshot, SignalEvent, TargetAllocation
from ..utils import normalize_weights


class PortfolioEngine:
    def __init__(self, weighting_method: str = "sharpe"):
        self.weighting_method = weighting_method

    def rebalance(
        self,
        signals: List[SignalEvent],
        positions: List[PositionSnapshot],
        equity: float,
    ) -> List[TargetAllocation]:
        del equity  # reserved for more advanced sizing
        latest_signals: Dict[Tuple[str, str, str], SignalEvent] = {}
        for signal in signals:
            latest_signals[(signal.strategy_id, signal.exchange, signal.symbol)] = signal

        raw_weights: Dict[str, float] = {}
        for key, signal in latest_signals.items():
            weight_key = "|".join(key)
            if signal.target_side == 0:
                raw_weights[weight_key] = 0.0
                continue
            if self.weighting_method == "equal":
                raw_weights[weight_key] = 1.0 if signal.target_side > 0 else -1.0
            elif self.weighting_method == "risk_parity":
                volatility_hint = max(abs(signal.score), 0.01)
                raw_weights[weight_key] = signal.target_side * (1 / volatility_hint)
            else:
                raw_weights[weight_key] = signal.target_weight

        normalized = normalize_weights(raw_weights)
        allocations: List[TargetAllocation] = []
        for key, signal in latest_signals.items():
            weight_key = "|".join(key)
            signed_weight = normalized.get(weight_key, 0.0)
            if self.weighting_method == "sharpe":
                signed_weight = signal.target_weight if signal.target_side != 0 else 0.0
            allocations.append(
                TargetAllocation(
                    strategy_id=signal.strategy_id,
                    exchange=signal.exchange,
                    symbol=signal.symbol,
                    timeframe=signal.timeframe,
                    target_weight=signed_weight,
                    rationale=f"{self.weighting_method}_weighting",
                )
            )
        return allocations
