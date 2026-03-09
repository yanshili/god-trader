from __future__ import annotations

from typing import Dict, List, Tuple

from ..domain import OrderIntent, PositionSnapshot, TargetAllocation


class OrderManager:
    def create_order_intents(
        self,
        targets: List[TargetAllocation],
        positions: List[PositionSnapshot],
        prices: Dict[Tuple[str, str, str], float],
        equity: float,
        min_trade_unit: float,
    ) -> List[OrderIntent]:
        position_map = {(position.exchange, position.symbol, position.timeframe): position for position in positions}
        intents: List[OrderIntent] = []
        for target in targets:
            key = (target.exchange, target.symbol, target.timeframe)
            price = prices.get(key)
            if price in (None, 0):
                continue
            position = position_map.get(key)
            current_quantity = position.quantity if position else 0.0
            target_notional = equity * target.target_weight
            target_quantity = target_notional / price
            delta_quantity = target_quantity - current_quantity
            delta_quantity = round(delta_quantity / min_trade_unit) * min_trade_unit
            if abs(delta_quantity) < min_trade_unit:
                continue
            intents.append(
                OrderIntent(
                    strategy_id=target.strategy_id,
                    exchange=target.exchange,
                    symbol=target.symbol,
                    timeframe=target.timeframe,
                    side="buy" if delta_quantity > 0 else "sell",
                    quantity=abs(delta_quantity),
                    price_hint=price,
                    target_weight=target.target_weight,
                )
            )
        return intents
