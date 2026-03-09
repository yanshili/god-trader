from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Tuple

from ..domain import MarketBar, OrderIntent, PositionSnapshot, SimulatedFill


@dataclass
class ExecutionEngine:
    commission_bps: float = 5.0
    slippage_bps: float = 3.0
    volatility_slippage_multiplier: float = 0.1

    def simulate(self, decisions: List[OrderIntent], market_bars: Iterable[MarketBar]) -> List[SimulatedFill]:
        bars = list(market_bars)
        fills: List[SimulatedFill] = []
        bar_map: Dict[Tuple[str, str, str], MarketBar] = {
            (bar.exchange, bar.symbol, bar.timeframe): bar for bar in bars
        }
        for decision in decisions:
            bar = bar_map.get((decision.exchange, decision.symbol, decision.timeframe))
            if bar is None:
                continue
            volatility = ((bar.high - bar.low) / bar.open) if bar.open else 0.0
            slippage_rate = (self.slippage_bps / 10000) + (volatility * self.volatility_slippage_multiplier)
            direction = 1 if decision.side == "buy" else -1
            price = bar.open * (1 + direction * slippage_rate)
            commission = price * decision.quantity * (self.commission_bps / 10000)
            fills.append(
                SimulatedFill(
                    strategy_id=decision.strategy_id,
                    exchange=decision.exchange,
                    symbol=decision.symbol,
                    timeframe=decision.timeframe,
                    ts=bar.open_time,
                    side=decision.side,
                    quantity=decision.quantity,
                    price=price,
                    commission=commission,
                    slippage=abs(price - bar.open) * decision.quantity,
                )
            )
        return fills


class PaperTrader:
    def __init__(self, starting_cash: float):
        self.cash = starting_cash
        self.positions: Dict[Tuple[str, str, str], PositionSnapshot] = {}

    def apply_fills(self, fills: List[SimulatedFill], latest_prices: Dict[Tuple[str, str, str], float]) -> List[PositionSnapshot]:
        for fill in fills:
            key = (fill.exchange, fill.symbol, fill.timeframe)
            signed_quantity = fill.quantity if fill.side == "buy" else -fill.quantity
            position = self.positions.get(
                key,
                PositionSnapshot(
                    exchange=fill.exchange,
                    symbol=fill.symbol,
                    timeframe=fill.timeframe,
                    quantity=0.0,
                    average_price=0.0,
                    market_price=fill.price,
                ),
            )
            if position.quantity == 0 or (position.quantity > 0) == (signed_quantity > 0):
                total_quantity = position.quantity + signed_quantity
                if total_quantity != 0:
                    position.average_price = (
                        (position.quantity * position.average_price) + (signed_quantity * fill.price)
                    ) / total_quantity
                position.quantity = total_quantity
            else:
                closed_quantity = min(abs(position.quantity), abs(signed_quantity))
                pnl_per_unit = fill.price - position.average_price
                if position.quantity < 0:
                    pnl_per_unit *= -1
                position.realized_pnl += pnl_per_unit * closed_quantity
                position.quantity += signed_quantity
                if position.quantity == 0:
                    position.average_price = 0.0
            cash_flow = fill.price * fill.quantity
            self.cash += -cash_flow if fill.side == "buy" else cash_flow
            self.cash -= fill.commission
            position.market_price = latest_prices.get(key, fill.price)
            position.unrealized_pnl = (position.market_price - position.average_price) * position.quantity
            self.positions[key] = position
        for key, position in self.positions.items():
            position.market_price = latest_prices.get(key, position.market_price)
            position.unrealized_pnl = (position.market_price - position.average_price) * position.quantity
        return list(self.positions.values())
