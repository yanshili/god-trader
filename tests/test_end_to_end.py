from __future__ import annotations

from quant_ai_trader.app.pipeline import SoloQuantApp


def test_end_to_end_research_cycle(test_settings, multi_market_bars):
    app = SoloQuantApp(test_settings)
    result = app.run_research_cycle(bars_by_market=multi_market_bars)
    assert result["candidate_count"] > 0
    assert result["ranked_candidates"]
    assert result["promotion"].candidate_score >= 0.0
