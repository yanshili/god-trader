from __future__ import annotations

import math
from typing import Dict, List, Optional

from ..config.settings import LabelSpec
from ..domain import FeatureFrame, MarketBar
from ..utils import ema, moving_average, pct_change, safe_std, zscore
from .factor_library import FactorLibrary, FactorSpec


class FeaturePipeline:
    def __init__(self, factor_specs: Optional[List[FactorSpec]] = None):
        self.factor_specs = factor_specs or FactorLibrary.default_specs()

    def run(
        self,
        bars: List[MarketBar],
        feature_set: Optional[str] = None,
        label_spec: Optional[LabelSpec] = None,
    ) -> FeatureFrame:
        ordered = sorted(bars, key=lambda bar: bar.open_time)
        rows: List[Dict[str, object]] = []
        feature_columns = [spec.name for spec in self.factor_specs]
        label_columns: List[str] = []

        closes = [bar.close for bar in ordered]
        highs = [bar.high for bar in ordered]
        lows = [bar.low for bar in ordered]
        opens = [bar.open for bar in ordered]
        volumes = [bar.volume for bar in ordered]
        returns = [None]
        for index in range(1, len(closes)):
            returns.append(pct_change(closes[index], closes[index - 1]))

        for index, bar in enumerate(ordered):
            row: Dict[str, object] = {
                "ts": bar.close_time,
                "open_time": bar.open_time,
                "close_time": bar.close_time,
                "exchange": bar.exchange,
                "symbol": bar.symbol,
                "timeframe": bar.timeframe,
                "open": bar.open,
                "high": bar.high,
                "low": bar.low,
                "close": bar.close,
                "volume": bar.volume,
                "bar_return": returns[index],
                "high_low_ratio": (bar.high / bar.low) if bar.low else None,
                "candle_body": pct_change(bar.close, bar.open),
            }

            for spec in self.factor_specs:
                row[spec.name] = self._compute_feature(
                    spec,
                    index=index,
                    opens=opens,
                    highs=highs,
                    lows=lows,
                    closes=closes,
                    volumes=volumes,
                    returns=returns,
                )
            rows.append(row)

        if label_spec is not None:
            label_columns = self._apply_labels(rows, label_spec)

        return FeatureFrame(
            rows=rows,
            feature_columns=feature_columns,
            label_columns=label_columns,
            metadata={
                "feature_set": feature_set or "default",
                "feature_count": len(feature_columns),
                "row_count": len(rows),
            },
        )

    def _compute_feature(
        self,
        spec: FactorSpec,
        index: int,
        opens: List[float],
        highs: List[float],
        lows: List[float],
        closes: List[float],
        volumes: List[float],
        returns: List[Optional[float]],
    ) -> Optional[float]:
        start = index - spec.window + 1
        if start < 0:
            return None

        close_window = closes[start : index + 1]
        open_window = opens[start : index + 1]
        high_window = highs[start : index + 1]
        low_window = lows[start : index + 1]
        volume_window = volumes[start : index + 1]
        return_window = [value for value in returns[start : index + 1] if value is not None]
        latest_close = closes[index]
        latest_open = opens[index]
        latest_high = highs[index]
        latest_low = lows[index]
        latest_volume = volumes[index]

        if spec.category == "return":
            return pct_change(latest_close, closes[start])
        if spec.category == "log_return":
            if closes[start] <= 0 or latest_close <= 0:
                return None
            return math.log(latest_close / closes[start])
        if spec.category == "volatility":
            return safe_std(return_window)
        if spec.category == "upside_volatility":
            return safe_std([value for value in return_window if value > 0])
        if spec.category == "downside_volatility":
            return safe_std([abs(value) for value in return_window if value < 0])
        if spec.category == "volume_ratio":
            avg_volume = moving_average(volume_window)
            if avg_volume in (None, 0):
                return None
            return latest_volume / avg_volume
        if spec.category == "volume_volatility":
            return safe_std(volume_window)
        if spec.category == "price_to_sma":
            avg_close = moving_average(close_window)
            if avg_close in (None, 0):
                return None
            return latest_close / avg_close
        if spec.category == "price_to_ema":
            avg_close = ema(close_window)
            if avg_close in (None, 0):
                return None
            return latest_close / avg_close
        if spec.category == "sma_slope":
            current_avg = moving_average(close_window)
            previous_start = start - spec.window
            if previous_start < 0 or current_avg is None:
                return None
            previous_avg = moving_average(closes[previous_start : start])
            if previous_avg in (None, 0):
                return None
            return (current_avg - previous_avg) / previous_avg
        if spec.category == "price_position":
            low_value = min(low_window)
            high_value = max(high_window)
            span = high_value - low_value
            if span == 0:
                return None
            return (latest_close - low_value) / span
        if spec.category == "breakout":
            max_high = max(high_window)
            if max_high == 0:
                return None
            return latest_close / max_high
        if spec.category == "breakdown":
            min_low = min(low_window)
            if min_low == 0:
                return None
            return latest_close / min_low
        if spec.category == "body_mean":
            bodies = []
            for open_price, close_price in zip(open_window, close_window):
                body = pct_change(close_price, open_price)
                if body is not None:
                    bodies.append(body)
            return moving_average(bodies)
        if spec.category == "wick_imbalance":
            upper = latest_high - max(latest_open, latest_close)
            lower = min(latest_open, latest_close) - latest_low
            total = upper + lower
            if total == 0:
                return None
            return (upper - lower) / total
        return zscore(close_window, latest_close)

    def _apply_labels(self, rows: List[Dict[str, object]], label_spec: LabelSpec) -> List[str]:
        horizon = label_spec.horizon_bars
        threshold = label_spec.classification_threshold
        label_columns = [
            f"future_return_{horizon}",
            f"future_direction_{horizon}",
            f"future_volatility_{horizon}",
        ]
        for index, row in enumerate(rows):
            if index + horizon >= len(rows):
                for label_column in label_columns:
                    row[label_column] = None
                continue
            future_close = rows[index + horizon]["close"]
            current_close = row["close"]
            future_return = pct_change(float(future_close), float(current_close))
            future_window_returns = []
            for future_index in range(index + 1, index + horizon + 1):
                bar_return = rows[future_index].get("bar_return")
                if bar_return is not None:
                    future_window_returns.append(float(bar_return))
            row[f"future_return_{horizon}"] = future_return
            if future_return is None:
                row[f"future_direction_{horizon}"] = None
            elif future_return >= threshold:
                row[f"future_direction_{horizon}"] = 1
            elif future_return <= -threshold:
                row[f"future_direction_{horizon}"] = 0
            else:
                row[f"future_direction_{horizon}"] = None
            row[f"future_volatility_{horizon}"] = safe_std(future_window_returns)
        return label_columns
