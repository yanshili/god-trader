from __future__ import annotations

from datetime import datetime, timedelta
from typing import Dict, Iterable, List, Optional, Tuple

from ..alpha.alpha_miner import AlphaMiner
from ..backtest.backtester import BacktestConfig, Backtester, StrategyConfig
from ..config.settings import Settings
from ..data.data_store import DataStore
from ..data.downloader import CCXTDataSource, DataSource
from ..domain import MarketBar, PromotionDecision, StrategyEvaluationReport
from ..evolution.strategy_evolution import EvolutionService
from ..features.feature_generator import FeaturePipeline
from ..models.model_trainer import DatasetSplitter, ModelLab
from ..monitoring.performance_tracker import PerformanceTracker
from ..risk.risk_manager import RiskLimits
from ..strategies.default_strategies import artifact_from_rule, default_rule_strategies
from ..utils import ensure_utc_datetime, utc_now


class SoloQuantApp:
    def __init__(self, settings: Settings, data_source: Optional[DataSource] = None):
        self.settings = settings
        if data_source is None:
            self.data_source = CCXTDataSource(
                credentials={
                    exchange: settings.credential_for(exchange)
                    for exchange in settings.exchanges
                }
            )
        else:
            self.data_source = data_source
        self.data_store = DataStore(settings.storage.data_dir)
        self.feature_pipeline = FeaturePipeline()
        self.alpha_miner = AlphaMiner()
        self.model_lab = ModelLab(DatasetSplitter())
        self.backtester = Backtester()
        self.evolution_service = EvolutionService(
            promotion_buffer=settings.evolution.promotion_buffer,
            minimum_sharpe=settings.evolution.minimum_sharpe,
            maximum_drawdown=settings.evolution.maximum_drawdown,
            minimum_trades=settings.evolution.minimum_trades,
            minimum_profit_factor=settings.evolution.minimum_profit_factor,
        )
        self.performance_tracker = PerformanceTracker(settings.storage.reports_dir)

    def refresh_market_data(self, progress_callback=None, overrides: Optional[Dict[str, object]] = None) -> Dict[str, object]:
        if self.data_source is None:
            return {"written": 0, "markets": [], "message": "no_data_source"}
        overrides = overrides or {}
        written = 0
        end = utc_now()
        lookback_days = int(overrides.get("lookback_days", self.settings.lookback_days))
        start = end - timedelta(days=lookback_days)
        start_override = overrides.get("start_time")
        end_override = overrides.get("end_time")
        if start_override:
            start = self._parse_dt(str(start_override))
        if end_override:
            end = self._parse_dt(str(end_override))
        exchanges = list(overrides.get("exchanges", self.settings.exchanges))
        symbols = list(overrides.get("symbols", self.settings.symbols))
        timeframes = list(overrides.get("timeframes", self.settings.timeframes))
        total_jobs = max(len(exchanges) * len(symbols) * len(timeframes), 1)
        job_index = 0
        markets = []
        for exchange in exchanges:
            for symbol in symbols:
                for timeframe in timeframes:
                    job_index += 1
                    if progress_callback:
                        progress_callback(
                            f"开始抓取 {exchange} {symbol} {timeframe}",
                            progress=job_index / total_jobs,
                        )
                    bars = self.data_source.fetch_ohlcv(exchange, symbol, timeframe, start, end)
                    market_written = self.data_store.write_bars(bars)
                    written += market_written
                    latest = self.data_store.latest_open_time(exchange, symbol, timeframe)
                    latest_samples = [
                        {
                            "open_time": sample.open_time.isoformat(),
                            "open": sample.open,
                            "high": sample.high,
                            "low": sample.low,
                            "close": sample.close,
                            "volume": sample.volume,
                            "is_closed": sample.is_closed,
                        }
                        for sample in self.data_store.latest_bars(exchange, symbol, timeframe, limit=5)
                    ]
                    market_summary = {
                        "exchange": exchange,
                        "symbol": symbol,
                        "timeframe": timeframe,
                        "fetched_bars": len(bars),
                        "written_rows": market_written,
                        "latest_open_time": latest.isoformat() if latest else None,
                        "latest_samples": latest_samples,
                    }
                    markets.append(market_summary)
                    if progress_callback:
                        progress_callback(
                            f"完成 {exchange} {symbol} {timeframe}，抓取 {len(bars)} 条，写入 {market_written} 条",
                            progress=job_index / total_jobs,
                            detail=market_summary,
                        )
        return {"written": written, "markets": markets, "message": "ok", "overrides": overrides, "start_time": start.isoformat(), "end_time": end.isoformat()}

    def delete_market_data(
        self,
        exchanges: List[str],
        symbols: List[str],
        timeframes: List[str],
        progress_callback=None,
        start_time: Optional[str] = None,
        end_time: Optional[str] = None,
    ) -> Dict[str, object]:
        start = self._parse_optional_dt(start_time)
        end = self._parse_optional_dt(end_time)
        details = []
        total_jobs = max(len(exchanges) * len(symbols) * len(timeframes), 1)
        job_index = 0
        for exchange in exchanges:
            for symbol in symbols:
                for timeframe in timeframes:
                    job_index += 1
                    summary = self.data_store.delete_market_data(exchange, symbol, timeframe, start=start, end=end)
                    details.append(summary)
                    if progress_callback:
                        progress_callback(
                            f"删除数据 {exchange} {symbol} {timeframe}",
                            progress=job_index / total_jobs,
                            detail=summary,
                        )
        return {
            "deleted": details,
            "count": len(details),
            "start_time": start.isoformat() if start else None,
            "end_time": end.isoformat() if end else None,
        }

    def run_research_cycle(
        self,
        bars_by_market: Optional[Dict[Tuple[str, str, str], List[MarketBar]]] = None,
        incumbent: Optional[StrategyEvaluationReport] = None,
        progress_callback=None,
        overrides: Optional[Dict[str, object]] = None,
    ) -> Dict[str, object]:
        overrides = overrides or {}
        exchanges = list(overrides.get("exchanges", self.settings.exchanges))
        symbols = list(overrides.get("symbols", self.settings.symbols))
        timeframes = list(overrides.get("timeframes", self.settings.timeframes))
        start_time = self._parse_optional_dt(overrides.get("start_time"))
        end_time = self._parse_optional_dt(overrides.get("end_time"))
        if bars_by_market is None:
            bars_by_market = {}
            for exchange in exchanges:
                for symbol in symbols:
                    for timeframe in timeframes:
                        bars_by_market[(exchange, symbol, timeframe)] = self.data_store.read_bars(exchange, symbol, timeframe, start=start_time, end=end_time)

        candidates: List[StrategyEvaluationReport] = []
        alpha_results: Dict[str, object] = {}
        market_details: List[dict] = []
        total_markets = max(len(bars_by_market), 1)
        market_index = 0
        for (exchange, symbol, timeframe), bars in bars_by_market.items():
            market_index += 1
            if progress_callback:
                progress_callback(
                    f"开始研究 {exchange} {symbol} {timeframe}",
                    progress=(market_index - 1) / total_markets,
                    detail={"exchange": exchange, "symbol": symbol, "timeframe": timeframe, "bars": len(bars)},
                )
            if len(bars) < 60:
                if progress_callback:
                    progress_callback(
                        f"跳过 {exchange} {symbol} {timeframe}，样本不足",
                        progress=market_index / total_markets,
                    )
                continue
            effective_label = type(self.settings.label)(
                horizon_bars=int(overrides.get("label_horizon_bars", self.settings.label.horizon_bars)),
                classification_threshold=float(overrides.get("label_threshold", self.settings.label.classification_threshold)),
            )
            feature_frame = self.feature_pipeline.run(bars, self.settings.feature_set, effective_label)
            label_name = f"future_direction_{effective_label.horizon_bars}"
            alpha_rankings = self.alpha_miner.rank(feature_frame, label_name)
            alpha_results[f"{exchange}:{symbol}:{timeframe}"] = alpha_rankings[:10]
            retained_features = [item.feature_name for item in alpha_rankings if item.retained][:20]
            if not retained_features:
                retained_features = feature_frame.feature_columns[:20]
            training_frame = feature_frame.slice(0, len(feature_frame.rows))
            training_frame.feature_columns = retained_features
            artifacts = self.model_lab.train_all(training_frame, label_name, self.settings.models.enabled_models)
            for rule_spec in default_rule_strategies():
                rule_id = f"{exchange}-{symbol}-{timeframe}-rule-{rule_spec.name}"
                rule_artifact = artifact_from_rule(rule_id, rule_spec, retained_features)
                rule_artifact.train_start = training_frame.rows[0]["ts"]
                rule_artifact.train_end = training_frame.rows[-1]["ts"]
                artifacts.append(rule_artifact)
            reports_for_market = []
            for artifact in artifacts:
                if progress_callback:
                    progress_callback(
                        f"回测候选策略 {artifact.model_name} @ {exchange} {symbol} {timeframe}",
                        progress=(market_index - 0.5) / total_markets,
                        detail={"model_name": artifact.model_name, "exchange": exchange, "symbol": symbol, "timeframe": timeframe},
                    )
                artifact.metadata["ic_stability"] = (
                    sum(item.stability for item in alpha_rankings if item.retained) / max(sum(1 for item in alpha_rankings if item.retained), 1)
                )
                report = self.backtester.run(
                    StrategyConfig(
                        strategy_id=f"{exchange}-{symbol}-{timeframe}-{artifact.model_name}",
                        exchange=exchange,
                        symbol=symbol,
                        timeframe=timeframe,
                        bars=bars,
                        feature_frame=feature_frame,
                        model_artifact=artifact,
                        backtest_config=BacktestConfig(
                            initial_equity=float(overrides.get("initial_equity", self.settings.backtest.initial_equity)),
                            commission_bps=float(overrides.get("commission_bps", self.settings.backtest.commission_bps)),
                            slippage_bps=float(overrides.get("slippage_bps", self.settings.backtest.slippage_bps)),
                            volatility_slippage_multiplier=self.settings.backtest.volatility_slippage_multiplier,
                            delay_bars=int(overrides.get("delay_bars", self.settings.backtest.delay_bars)),
                            min_trade_unit=self.settings.backtest.min_trade_unit,
                        ),
                        risk_limits=RiskLimits(
                            max_position_weight=float(overrides.get("max_position_weight", self.settings.risk.max_position_weight)),
                            max_total_leverage=self.settings.risk.max_total_leverage,
                            stop_loss_pct=self.settings.risk.stop_loss_pct,
                            max_daily_drawdown_pct=float(overrides.get("max_daily_drawdown_pct", self.settings.risk.max_daily_drawdown_pct)),
                        ),
                    ),
                    date_range=(start_time, end_time) if start_time and end_time else None,
                )
                report.metadata["ic_stability"] = artifact.metadata.get("ic_stability", 0.0)
                report.metadata["logic_summary"] = artifact.metadata.get(
                    "logic_summary",
                    f"ML model using top features ({', '.join(artifact.feature_names[:6])}).",
                )
                report.metadata["feature_names"] = list(artifact.feature_names)
                self.performance_tracker.record(report)
                _, html_path = self.performance_tracker.generate_daily_report(report)
                reports_for_market.append(
                    {
                        "strategy_id": report.strategy_id,
                        "report_name": html_path.name,
                        "metrics": report.metrics,
                    }
                )
                candidates.append(report)
            market_summary = {
                "exchange": exchange,
                "symbol": symbol,
                "timeframe": timeframe,
                "bars": len(bars),
                "top_alpha_features": [item.feature_name for item in alpha_rankings[:5]],
                "retained_features": retained_features,
                "reports": reports_for_market,
            }
            market_details.append(market_summary)
            if progress_callback:
                progress_callback(
                    f"完成研究 {exchange} {symbol} {timeframe}",
                    progress=market_index / total_markets,
                    detail=market_summary,
                )

        promotion = self.evolution_service.promote(candidates, incumbent)
        ranked_candidates = sorted(candidates, key=self.evolution_service.composite_score, reverse=True)
        return {
            "candidate_count": len(candidates),
            "ranked_candidates": ranked_candidates,
            "promotion": promotion,
            "alpha_results": alpha_results,
            "market_details": market_details,
            "overrides": overrides,
        }

    def _parse_optional_dt(self, value) -> Optional[datetime]:
        if not value:
            return None
        return self._parse_dt(str(value))

    def _parse_dt(self, value: str) -> datetime:
        normalized = value.strip()
        if normalized.endswith("Z"):
            normalized = normalized[:-1] + "+00:00"
        parsed = datetime.fromisoformat(normalized)
        if parsed.tzinfo is None:
            parsed = parsed.astimezone()
        return ensure_utc_datetime(parsed)
