from __future__ import annotations

from datetime import datetime, timezone

from quant_ai_trader.domain import PositionSnapshot, TargetAllocation
from quant_ai_trader.execution.order_manager import OrderManager
from quant_ai_trader.execution.trader import ExecutionEngine, PaperTrader
from quant_ai_trader.risk.risk_manager import RiskLimits, RiskManager
from quant_ai_trader.testsupport import make_single_bar


def test_risk_manager_clips_positions_and_halts_on_drawdown():
    manager = RiskManager()
    decision = manager.check(
        [
            TargetAllocation("s1", "binance", "BTC/USDT", "5m", 0.05, "test"),
            TargetAllocation("s2", "binance", "ETH/USDT", "5m", -0.03, "test"),
        ],
        positions=[],
        limits=RiskLimits(max_position_weight=0.01, max_total_leverage=0.015),
        daily_drawdown_pct=0.0,
    )
    assert sum(abs(item.target_weight) for item in decision.approved_targets) <= 0.015 + 1e-9

    halted = manager.check([], positions=[], limits=RiskLimits(), daily_drawdown_pct=0.03)
    assert halted.halted is True


def test_order_manager_execution_and_paper_trader_flow():
    order_manager = OrderManager()
    targets = [TargetAllocation("s1", "binance", "BTC/USDT", "5m", 0.01, "test")]
    intents = order_manager.create_order_intents(
        targets,
        positions=[],
        prices={("binance", "BTC/USDT", "5m"): 100.0},
        equity=100000.0,
        min_trade_unit=0.001,
    )
    assert len(intents) == 1
    bar = make_single_bar(price=100.0)
    fills = ExecutionEngine().simulate(intents, [bar])
    trader = PaperTrader(100000.0)
    positions = trader.apply_fills(fills, {("binance", "BTC/USDT", "5m"): 101.0})
    assert positions[0].quantity > 0
    assert positions[0].unrealized_pnl != 0
