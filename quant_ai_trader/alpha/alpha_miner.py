from __future__ import annotations

from typing import Dict, List, Optional

from ..domain import AlphaResult, FeatureFrame
from ..utils import chunks, correlation, rank_correlation


class AlphaMiner:
    def __init__(self, min_abs_ic: float = 0.03, correlation_threshold: float = 0.85):
        self.min_abs_ic = min_abs_ic
        self.correlation_threshold = correlation_threshold

    def rank(self, feature_frame: FeatureFrame, label_col: str) -> List[AlphaResult]:
        raw_results: List[AlphaResult] = []
        feature_series: Dict[str, List[float]] = {}

        for feature_name in feature_frame.feature_columns:
            pairs = feature_frame.non_null_pairs(feature_name, label_col)
            coverage = len(pairs) / len(feature_frame.rows) if feature_frame.rows else 0.0
            if len(pairs) < 8:
                raw_results.append(
                    AlphaResult(
                        feature_name=feature_name,
                        ic=0.0,
                        rank_ic=0.0,
                        sample_coverage=coverage,
                        stability=0.0,
                        retained=False,
                        cluster_id="insufficient",
                        rejection_reason="insufficient_samples",
                    )
                )
                continue

            xs = [pair[0] for pair in pairs]
            ys = [pair[1] for pair in pairs]
            feature_series[feature_name] = xs
            ic = correlation(xs, ys) or 0.0
            rank_ic = rank_correlation(xs, ys) or 0.0
            stability = self._stability(xs, ys, ic)
            raw_results.append(
                AlphaResult(
                    feature_name=feature_name,
                    ic=ic,
                    rank_ic=rank_ic,
                    sample_coverage=coverage,
                    stability=stability,
                    retained=False,
                    cluster_id="unassigned",
                )
            )

        ordered = sorted(raw_results, key=lambda item: (abs(item.ic), abs(item.rank_ic)), reverse=True)
        selected: Dict[str, List[float]] = {}
        final_results: List[AlphaResult] = []

        for result in ordered:
            retained = True
            cluster_id = result.feature_name
            rejection_reason = None

            if abs(result.ic) < self.min_abs_ic:
                retained = False
                cluster_id = "weak_ic"
                rejection_reason = "weak_ic"
            elif result.stability < 1.0:
                retained = False
                cluster_id = "unstable"
                rejection_reason = "rolling_direction_mismatch"
            else:
                current_series = feature_series.get(result.feature_name, [])
                for selected_name, selected_series in selected.items():
                    feature_corr = correlation(current_series, selected_series)
                    if feature_corr is not None and abs(feature_corr) >= self.correlation_threshold:
                        retained = False
                        cluster_id = selected_name
                        rejection_reason = "correlation_clustered"
                        break

            if retained:
                selected[result.feature_name] = feature_series.get(result.feature_name, [])

            final_results.append(
                AlphaResult(
                    feature_name=result.feature_name,
                    ic=result.ic,
                    rank_ic=result.rank_ic,
                    sample_coverage=result.sample_coverage,
                    stability=result.stability,
                    retained=retained,
                    cluster_id=cluster_id,
                    rejection_reason=rejection_reason,
                )
            )
        return final_results

    def _stability(self, xs: List[float], ys: List[float], overall_ic: float) -> float:
        if len(xs) < 9:
            return 0.0
        sign = 1 if overall_ic > 0 else -1 if overall_ic < 0 else 0
        if sign == 0:
            return 0.0
        chunk_size = max(len(xs) // 3, 1)
        windows = chunks(list(zip(xs, ys)), chunk_size)[:3]
        matches = 0
        for window in windows:
            if len(window) < 3:
                continue
            wx = [pair[0] for pair in window]
            wy = [pair[1] for pair in window]
            ic = correlation(wx, wy) or 0.0
            if ic == 0:
                continue
            if (1 if ic > 0 else -1) == sign:
                matches += 1
        return matches / 3
