from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Dict, List, Optional, Tuple

from ..domain import FeatureFrame, MarketBar, ModelArtifact, PositionSnapshot, StrategyEvaluationReport
from ..execution.order_manager import OrderManager
from ..execution.trader import ExecutionEngine, PaperTrader
from ..portfolio.portfolio_manager import PortfolioEngine
from ..risk.risk_manager import RiskLimits, RiskManager
from ..strategies.strategy_engine import StrategyEngine
from ..utils import calmar_ratio, ensure_utc_datetime, max_drawdown, profit_factor, sharpe_ratio, turnover_from_weights, win_rate


@dataclass
class BacktestConfig:
    initial_equity: float
    commission_bps: float
    slippage_bps: float
    volatility_slippage_multiplier: float
    delay_bars: int
    min_trade_unit: float


@dataclass
class StrategyConfig:
    strategy_id: str
    exchange: str
    symbol: str
    timeframe: str
    bars: List[MarketBar]
    feature_frame: FeatureFrame
    model_artifact: ModelArtifact
    backtest_config: BacktestConfig
    risk_limits: RiskLimits


class Backtester:
    def __init__(
        self,
        strategy_engine: Optional[StrategyEngine] = None,
        portfolio_engine: Optional[PortfolioEngine] = None,
        risk_manager: Optional[RiskManager] = None,
        order_manager: Optional[OrderManager] = None,
    ):
        self.strategy_engine = strategy_engine or StrategyEngine()
        self.portfolio_engine = portfolio_engine or PortfolioEngine()
        self.risk_manager = risk_manager or RiskManager()
        self.order_manager = order_manager or OrderManager()

    def run(self, strategy_config: StrategyConfig, date_range: Optional[Tuple[datetime, datetime]] = None) -> StrategyEvaluationReport:
        bars = sorted(
            [
                MarketBar(
                    exchange=bar.exchange,
                    symbol=bar.symbol,
                    timeframe=bar.timeframe,
                    open_time=ensure_utc_datetime(bar.open_time),
                    close_time=ensure_utc_datetime(bar.close_time),
                    open=bar.open,
                    high=bar.high,
                    low=bar.low,
                    close=bar.close,
                    volume=bar.volume,
                    source_ts=ensure_utc_datetime(bar.source_ts),
                    ingest_ts=ensure_utc_datetime(bar.ingest_ts),
                    is_closed=bar.is_closed,
                )
                for bar in strategy_config.bars
            ],
            key=lambda bar: bar.open_time,
        )
        if date_range is not None:
            start, end = ensure_utc_datetime(date_range[0]), ensure_utc_datetime(date_range[1])
            bars = [bar for bar in bars if start <= bar.open_time < end]
        if len(bars) < 3:
            return StrategyEvaluationReport(
                strategy_id=strategy_config.strategy_id,
                model_version=strategy_config.model_artifact.version,
                metrics={"sharpe": 0.0, "max_drawdown": 0.0, "trades": 0.0},
                equity_curve=[strategy_config.backtest_config.initial_equity],
                period_returns=[],
                target_weights=[],
                trades=[],
            )

        feature_rows = [
            row
            for row in strategy_config.feature_frame.rows
            if row["symbol"] == strategy_config.symbol
            and row["exchange"] == strategy_config.exchange
            and row["timeframe"] == strategy_config.timeframe
        ]
        signal_events = self.strategy_engine.generate(strategy_config.model_artifact, FeatureFrame(
            rows=feature_rows,
            feature_columns=strategy_config.feature_frame.feature_columns,
            label_columns=strategy_config.feature_frame.label_columns,
            metadata=strategy_config.feature_frame.metadata,
        ))
        signal_map = {signal.ts: signal for signal in signal_events}

        execution_engine = ExecutionEngine(
            commission_bps=strategy_config.backtest_config.commission_bps,
            slippage_bps=strategy_config.backtest_config.slippage_bps,
            volatility_slippage_multiplier=strategy_config.backtest_config.volatility_slippage_multiplier,
        )
        paper_trader = PaperTrader(strategy_config.backtest_config.initial_equity)

        equity_curve = [strategy_config.backtest_config.initial_equity]
        target_weights = [0.0]
        period_returns: List[float] = []
        trades: List[dict] = []
        equity_points: List[dict] = [{"ts": bars[0].open_time.isoformat(), "equity": strategy_config.backtest_config.initial_equity}]
        positions: List[PositionSnapshot] = []
        halted_for_day = False
        current_day = bars[0].open_time.date()
        daily_start_equity = equity_curve[0]

        for index in range(len(bars) - strategy_config.backtest_config.delay_bars):
            bar = bars[index]
            execution_bar = bars[index + strategy_config.backtest_config.delay_bars]
            if bar.open_time.date() != current_day:
                current_day = bar.open_time.date()
                halted_for_day = False
                daily_start_equity = equity_curve[-1]

            current_prices = {(bar.exchange, bar.symbol, bar.timeframe): bar.close}
            daily_drawdown = 0.0
            if daily_start_equity > 0:
                daily_drawdown = max(0.0, (daily_start_equity - equity_curve[-1]) / daily_start_equity)

            signal = signal_map.get(bar.close_time)
            if signal is None or halted_for_day:
                target_allocations = []
            else:
                target_allocations = self.portfolio_engine.rebalance([signal], positions, equity_curve[-1])

            risk_decision = self.risk_manager.check(
                target_allocations,
                positions,
                strategy_config.risk_limits,
                daily_drawdown_pct=daily_drawdown,
                current_prices={bar.symbol: bar.close},
            )
            if risk_decision.halted:
                halted_for_day = True
                risk_targets = []
            else:
                risk_targets = risk_decision.approved_targets

            prices = {(execution_bar.exchange, execution_bar.symbol, execution_bar.timeframe): execution_bar.open}
            intents = self.order_manager.create_order_intents(
                risk_targets,
                positions,
                prices=prices,
                equity=equity_curve[-1],
                min_trade_unit=strategy_config.backtest_config.min_trade_unit,
            )
            fills = execution_engine.simulate(intents, [execution_bar])
            positions = paper_trader.apply_fills(fills, latest_prices={(execution_bar.exchange, execution_bar.symbol, execution_bar.timeframe): execution_bar.close})

            marked_equity = paper_trader.cash + sum(position.quantity * execution_bar.close for position in positions)
            equity_curve.append(marked_equity)
            equity_points.append({"ts": execution_bar.open_time.isoformat(), "equity": marked_equity})
            previous_equity = equity_curve[-2]
            period_return = ((marked_equity - previous_equity) / previous_equity) if previous_equity else 0.0
            period_returns.append(period_return)
            target_weights.append(risk_targets[0].target_weight if risk_targets else 0.0)

            if fills:
                fill_prices = [fill.price for fill in fills]
                trades.append(
                    {
                        "ts": execution_bar.open_time.isoformat(),
                        "fills": len(fills),
                        "quantity": sum(fill.quantity for fill in fills),
                        "commission": sum(fill.commission for fill in fills),
                        "side": fills[-1].side,
                        "equity": marked_equity,
                        "price": sum(fill_prices) / len(fill_prices),
                        "open": execution_bar.open,
                        "high": execution_bar.high,
                        "low": execution_bar.low,
                        "close": execution_bar.close,
                    }
                )

            if daily_start_equity > 0 and (daily_start_equity - marked_equity) / daily_start_equity >= strategy_config.risk_limits.max_daily_drawdown_pct:
                halted_for_day = True

        metrics = {
            "sharpe": sharpe_ratio(period_returns),
            "calmar": calmar_ratio(period_returns, equity_curve),
            "max_drawdown": max_drawdown(equity_curve),
            "trades": float(len(trades)),
            "turnover": turnover_from_weights(target_weights),
            "win_rate": win_rate(period_returns),
            "profit_factor": profit_factor(period_returns),
            "net_return": (equity_curve[-1] / equity_curve[0] - 1) if equity_curve[0] else 0.0,
        }
        return StrategyEvaluationReport(
            strategy_id=strategy_config.strategy_id,
            model_version=strategy_config.model_artifact.version,
            metrics=metrics,
            equity_curve=equity_curve,
            period_returns=period_returns,
            target_weights=target_weights,
            trades=trades,
            metadata={
                "symbol": strategy_config.symbol,
                "exchange": strategy_config.exchange,
                "timeframe": strategy_config.timeframe,
                "bars_data": [
                    {
                        "ts": bar.open_time.isoformat(),
                        "open": bar.open,
                        "high": bar.high,
                        "low": bar.low,
                        "close": bar.close,
                        "volume": bar.volume,
                    }
                    for bar in bars[-240:]
                ],
                "equity_points": equity_points[-240:],
            },
        )
