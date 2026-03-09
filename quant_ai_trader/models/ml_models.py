from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

from ..utils import clamp, covariance, safe_mean


@dataclass
class FallbackModel:
    model_name: str
    weights: Dict[str, float]
    bias: float


class MLModelFactory:
    @staticmethod
    def fit(model_name: str, rows: List[dict], feature_names: List[str], label_name: str) -> FallbackModel:
        labels = [row[label_name] for row in rows if row.get(label_name) is not None]
        label_mean = safe_mean(labels) if labels else 0.5
        bias = 0.0 if label_mean is None else (label_mean - 0.5) * 2

        weights: Dict[str, float] = {}
        for feature_name in feature_names:
            xs = []
            ys = []
            for row in rows:
                feature_value = row.get(feature_name)
                label_value = row.get(label_name)
                if feature_value is None or label_value is None:
                    continue
                xs.append(float(feature_value))
                ys.append(float(label_value))
            if len(xs) < 8:
                continue
            cov = covariance(xs, ys) or 0.0
            if model_name == "logistic_regression":
                weights[feature_name] = cov
            elif model_name == "random_forest":
                weights[feature_name] = clamp(cov * 1.5, -3.0, 3.0)
            else:
                weights[feature_name] = clamp(cov * 2.0, -5.0, 5.0)

        if not weights:
            weights = {feature_name: 0.0 for feature_name in feature_names[:5]}
        scale = max(sum(abs(weight) for weight in weights.values()), 1.0)
        normalized = {name: weight / scale for name, weight in weights.items()}
        return FallbackModel(model_name=model_name, weights=normalized, bias=bias)
