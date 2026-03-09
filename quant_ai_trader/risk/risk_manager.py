from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Optional

from ..domain import PositionSnapshot, RiskDecision, TargetAllocation
from ..utils import clamp


@dataclass
class RiskLimits:
    max_position_weight: float = 0.01
    max_total_leverage: float = 1.0
    stop_loss_pct: float = 0.003
    max_daily_drawdown_pct: float = 0.02


class RiskManager:
    def check(
        self,
        targets: List[TargetAllocation],
        positions: List[PositionSnapshot],
        limits: RiskLimits,
        daily_drawdown_pct: float = 0.0,
        current_prices: Optional[dict] = None,
    ) -> RiskDecision:
        reasons: List[str] = []
        approved_targets: List[TargetAllocation] = []

        if daily_drawdown_pct >= limits.max_daily_drawdown_pct:
            return RiskDecision(approved_targets=[], halted=True, reasons=["max_daily_drawdown_triggered"])

        current_prices = current_prices or {}
        stop_symbols = set()
        for position in positions:
            current_price = current_prices.get(position.symbol, position.market_price)
            if position.average_price == 0 or position.quantity == 0:
                continue
            move = (current_price - position.average_price) / position.average_price
            if position.quantity < 0:
                move *= -1
            if move <= -limits.stop_loss_pct:
                stop_symbols.add(position.symbol)
                reasons.append(f"stop_loss:{position.symbol}")

        gross = 0.0
        for target in targets:
            target_weight = clamp(target.target_weight, -limits.max_position_weight, limits.max_position_weight)
            if target.symbol in stop_symbols:
                target_weight = 0.0
            approved_targets.append(
                TargetAllocation(
                    strategy_id=target.strategy_id,
                    exchange=target.exchange,
                    symbol=target.symbol,
                    timeframe=target.timeframe,
                    target_weight=target_weight,
                    rationale=target.rationale,
                )
            )
            gross += abs(target_weight)

        if gross > limits.max_total_leverage and gross > 0:
            scale = limits.max_total_leverage / gross
            reasons.append("leverage_scaled")
            approved_targets = [
                TargetAllocation(
                    strategy_id=target.strategy_id,
                    exchange=target.exchange,
                    symbol=target.symbol,
                    timeframe=target.timeframe,
                    target_weight=target.target_weight * scale,
                    rationale=target.rationale,
                )
                for target in approved_targets
            ]

        return RiskDecision(approved_targets=approved_targets, halted=False, reasons=reasons)
