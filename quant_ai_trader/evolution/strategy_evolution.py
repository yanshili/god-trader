from __future__ import annotations

from typing import List, Optional

from ..domain import PromotionDecision, StrategyEvaluationReport


class EvolutionService:
    def __init__(
        self,
        promotion_buffer: float = 0.10,
        minimum_sharpe: float = 1.0,
        maximum_drawdown: float = 0.12,
        minimum_trades: int = 50,
        minimum_profit_factor: float = 1.1,
    ):
        self.promotion_buffer = promotion_buffer
        self.minimum_sharpe = minimum_sharpe
        self.maximum_drawdown = maximum_drawdown
        self.minimum_trades = minimum_trades
        self.minimum_profit_factor = minimum_profit_factor

    def composite_score(self, report: StrategyEvaluationReport) -> float:
        metrics = report.metrics
        ic_stability = float(report.metadata.get("ic_stability", 0.0))
        return (
            0.35 * metrics.get("sharpe", 0.0)
            + 0.25 * metrics.get("calmar", 0.0)
            + 0.20 * ic_stability
            + 0.20 * (metrics.get("net_return", 0.0) - 0.1 * metrics.get("turnover", 0.0))
        )

    def promote(
        self,
        candidates: List[StrategyEvaluationReport],
        incumbent: Optional[StrategyEvaluationReport],
    ) -> PromotionDecision:
        if not candidates:
            return PromotionDecision(False, None, 0.0, 0.0, ["no_candidates"])
        scored_candidates = sorted(candidates, key=self.composite_score, reverse=True)
        best_candidate = scored_candidates[0]
        reasons: List[str] = []

        if best_candidate.metrics.get("sharpe", 0.0) < self.minimum_sharpe:
            reasons.append("candidate_sharpe_below_threshold")
        if best_candidate.metrics.get("max_drawdown", 0.0) > self.maximum_drawdown:
            reasons.append("candidate_drawdown_above_threshold")
        if best_candidate.metrics.get("trades", 0.0) < self.minimum_trades:
            reasons.append("candidate_trades_below_threshold")
        if best_candidate.metrics.get("profit_factor", 0.0) < self.minimum_profit_factor:
            reasons.append("candidate_profit_factor_below_threshold")

        candidate_score = self.composite_score(best_candidate)
        incumbent_score = self.composite_score(incumbent) if incumbent else 0.0
        improvement = candidate_score - incumbent_score
        threshold = incumbent_score * self.promotion_buffer if incumbent_score > 0 else 0.0

        if reasons:
            return PromotionDecision(False, None, candidate_score, incumbent_score, reasons)
        if incumbent and improvement < threshold:
            return PromotionDecision(
                False,
                None,
                candidate_score,
                incumbent_score,
                ["improvement_below_promotion_buffer"],
            )
        return PromotionDecision(
            True,
            best_candidate.strategy_id,
            candidate_score,
            incumbent_score,
            ["promote_best_candidate"],
        )
