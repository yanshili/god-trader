from __future__ import annotations

import json
import math
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, TypeVar

T = TypeVar("T")

TIMEFRAME_TO_SECONDS = {
    "1m": 60,
    "3m": 180,
    "5m": 300,
    "15m": 900,
    "30m": 1800,
    "1h": 3600,
    "4h": 14400,
    "1d": 86400,
}


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def ensure_utc_datetime(value: datetime, naive_tz=timezone.utc) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=naive_tz).astimezone(timezone.utc)
    return value.astimezone(timezone.utc)


def ensure_directory(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def chunks(values: Sequence[T], size: int) -> List[Sequence[T]]:
    return [values[index : index + size] for index in range(0, len(values), size)]


def safe_mean(values: Iterable[Optional[float]]) -> Optional[float]:
    filtered = [value for value in values if value is not None]
    if not filtered:
        return None
    return mean(filtered)


def safe_variance(values: Sequence[float]) -> Optional[float]:
    if len(values) < 2:
        return None
    avg = sum(values) / len(values)
    return sum((value - avg) ** 2 for value in values) / (len(values) - 1)


def safe_std(values: Sequence[float]) -> Optional[float]:
    variance = safe_variance(values)
    if variance is None:
        return None
    return math.sqrt(variance)


def safe_sum(values: Iterable[Optional[float]]) -> float:
    return sum(value for value in values if value is not None)


def pct_change(current: float, previous: float) -> Optional[float]:
    if previous == 0:
        return None
    return (current - previous) / previous


def moving_average(values: Sequence[float]) -> Optional[float]:
    if not values:
        return None
    return sum(values) / len(values)


def ema(values: Sequence[float]) -> Optional[float]:
    if not values:
        return None
    alpha = 2 / (len(values) + 1)
    result = values[0]
    for value in values[1:]:
        result = alpha * value + (1 - alpha) * result
    return result


def min_max(values: Sequence[float]) -> Tuple[Optional[float], Optional[float]]:
    if not values:
        return None, None
    return min(values), max(values)


def zscore(values: Sequence[float], value: float) -> Optional[float]:
    stdev = safe_std(values)
    avg = moving_average(values)
    if avg is None or stdev in (None, 0):
        return None
    return (value - avg) / stdev


def covariance(xs: Sequence[float], ys: Sequence[float]) -> Optional[float]:
    if len(xs) != len(ys) or len(xs) < 2:
        return None
    mean_x = sum(xs) / len(xs)
    mean_y = sum(ys) / len(ys)
    return sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys)) / (len(xs) - 1)


def correlation(xs: Sequence[float], ys: Sequence[float]) -> Optional[float]:
    cov = covariance(xs, ys)
    std_x = safe_std(list(xs))
    std_y = safe_std(list(ys))
    if cov is None or std_x in (None, 0) or std_y in (None, 0):
        return None
    return cov / (std_x * std_y)


def rank(values: Sequence[float]) -> List[float]:
    if not values:
        return []
    indexed = sorted(enumerate(values), key=lambda item: item[1])
    ranks = [0.0] * len(values)
    cursor = 0
    while cursor < len(indexed):
        start = cursor
        current = indexed[cursor][1]
        while cursor < len(indexed) and indexed[cursor][1] == current:
            cursor += 1
        avg_rank = (start + cursor - 1) / 2 + 1
        for position in range(start, cursor):
            original_index = indexed[position][0]
            ranks[original_index] = avg_rank
    return ranks


def rank_correlation(xs: Sequence[float], ys: Sequence[float]) -> Optional[float]:
    return correlation(rank(xs), rank(ys))


def sigmoid(value: float) -> float:
    if value >= 0:
        exponent = math.exp(-value)
        return 1 / (1 + exponent)
    exponent = math.exp(value)
    return exponent / (1 + exponent)


def clamp(value: float, lower: float, upper: float) -> float:
    return max(lower, min(upper, value))


def normalize_weights(raw_weights: Dict[str, float], cap: Optional[float] = None) -> Dict[str, float]:
    total = sum(abs(weight) for weight in raw_weights.values())
    if total == 0:
        return {key: 0.0 for key in raw_weights}
    normalized = {key: weight / total for key, weight in raw_weights.items()}
    if cap is None:
        return normalized
    return {key: clamp(weight, -cap, cap) for key, weight in normalized.items()}


def max_drawdown(equity_curve: Sequence[float]) -> float:
    if not equity_curve:
        return 0.0
    peak = equity_curve[0]
    worst = 0.0
    for value in equity_curve:
        peak = max(peak, value)
        if peak > 0:
            worst = min(worst, (value - peak) / peak)
    return abs(worst)


def sharpe_ratio(returns: Sequence[float], periods_per_year: int = 365) -> float:
    if len(returns) < 2:
        return 0.0
    avg = sum(returns) / len(returns)
    stdev = safe_std(list(returns))
    if stdev in (None, 0):
        return 0.0
    return math.sqrt(periods_per_year) * avg / stdev


def calmar_ratio(returns: Sequence[float], equity_curve: Sequence[float]) -> float:
    if not returns or not equity_curve:
        return 0.0
    avg = sum(returns) / len(returns)
    drawdown = max_drawdown(equity_curve)
    if drawdown == 0:
        return 0.0
    return avg / drawdown


def profit_factor(returns: Sequence[float]) -> float:
    gross_profit = sum(value for value in returns if value > 0)
    gross_loss = abs(sum(value for value in returns if value < 0))
    if gross_loss == 0:
        return gross_profit if gross_profit > 0 else 0.0
    return gross_profit / gross_loss


def win_rate(returns: Sequence[float]) -> float:
    if not returns:
        return 0.0
    wins = sum(1 for value in returns if value > 0)
    return wins / len(returns)


def turnover_from_weights(weights: Sequence[float]) -> float:
    if len(weights) < 2:
        return 0.0
    return sum(abs(current - previous) for previous, current in zip(weights[:-1], weights[1:]))


def group_by(items: Iterable[T], key_fn) -> Dict[str, List[T]]:
    grouped: Dict[str, List[T]] = defaultdict(list)
    for item in items:
        grouped[key_fn(item)].append(item)
    return grouped


def read_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: Path, payload: dict) -> None:
    ensure_directory(path.parent)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True, default=str)


def read_jsonl(path: Path) -> List[dict]:
    if not path.exists():
        return []
    records: List[dict] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def write_jsonl(path: Path, records: Iterable[dict]) -> None:
    ensure_directory(path.parent)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, sort_keys=True, default=str))
            handle.write("\n")


def timeframe_seconds(timeframe: str) -> int:
    if timeframe not in TIMEFRAME_TO_SECONDS:
        raise ValueError(f"Unsupported timeframe: {timeframe}")
    return TIMEFRAME_TO_SECONDS[timeframe]
