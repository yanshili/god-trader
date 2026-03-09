from __future__ import annotations

from dataclasses import dataclass
from typing import List


@dataclass(frozen=True)
class FactorSpec:
    name: str
    category: str
    window: int


class FactorLibrary:
    WINDOWS = [2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 30, 45]
    CATEGORIES = [
        "return",
        "log_return",
        "volatility",
        "upside_volatility",
        "downside_volatility",
        "volume_ratio",
        "volume_volatility",
        "price_to_sma",
        "price_to_ema",
        "sma_slope",
        "price_position",
        "breakout",
        "breakdown",
        "body_mean",
        "wick_imbalance",
        "zscore",
    ]

    @classmethod
    def default_specs(cls) -> List[FactorSpec]:
        specs: List[FactorSpec] = []
        for category in cls.CATEGORIES:
            for window in cls.WINDOWS:
                specs.append(FactorSpec(name=f"{category}_{window}", category=category, window=window))
        return specs
