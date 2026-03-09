from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Callable, Dict, List, Optional

from .utils import sigmoid


@dataclass(frozen=True)
class MarketBar:
    exchange: str
    symbol: str
    timeframe: str
    open_time: datetime
    close_time: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float
    source_ts: datetime
    ingest_ts: datetime
    is_closed: bool = True

    def to_record(self) -> dict:
        return {
            "exchange": self.exchange,
            "symbol": self.symbol,
            "timeframe": self.timeframe,
            "open_time": self.open_time.isoformat(),
            "close_time": self.close_time.isoformat(),
            "open": self.open,
            "high": self.high,
            "low": self.low,
            "close": self.close,
            "volume": self.volume,
            "source_ts": self.source_ts.isoformat(),
            "ingest_ts": self.ingest_ts.isoformat(),
            "is_closed": self.is_closed,
        }


@dataclass(frozen=True)
class GapRecord:
    exchange: str
    symbol: str
    timeframe: str
    expected_open_time: datetime
    previous_open_time: datetime


@dataclass
class FeatureFrame:
    rows: List[dict]
    feature_columns: List[str]
    label_columns: List[str]
    metadata: Dict[str, object] = field(default_factory=dict)

    def column(self, column_name: str) -> List[object]:
        return [row.get(column_name) for row in self.rows]

    def non_null_pairs(self, feature_name: str, label_name: str) -> List[tuple]:
        pairs = []
        for row in self.rows:
            left = row.get(feature_name)
            right = row.get(label_name)
            if left is None or right is None:
                continue
            pairs.append((left, right))
        return pairs

    def slice(self, start: int, end: int) -> "FeatureFrame":
        return FeatureFrame(
            rows=self.rows[start:end],
            feature_columns=list(self.feature_columns),
            label_columns=list(self.label_columns),
            metadata=dict(self.metadata),
        )

    def latest_rows(self, count: int = 1) -> List[dict]:
        return self.rows[-count:] if count > 0 else []


@dataclass
class AlphaResult:
    feature_name: str
    ic: float
    rank_ic: float
    sample_coverage: float
    stability: float
    retained: bool
    cluster_id: str
    rejection_reason: Optional[str] = None


@dataclass
class ModelArtifact:
    model_name: str
    version: str
    feature_names: List[str]
    weights: Dict[str, float]
    bias: float
    train_start: datetime
    train_end: datetime
    validation_metrics: Dict[str, float]
    metadata: Dict[str, object] = field(default_factory=dict)
    predictor: Optional[Callable[[dict], float]] = field(default=None, repr=False, compare=False)

    def predict_proba_row(self, row: dict) -> float:
        if self.predictor is not None:
            return float(self.predictor(row))
        score = self.bias
        for feature_name, weight in self.weights.items():
            value = row.get(feature_name)
            if value is None:
                continue
            score += weight * value
        return sigmoid(score)


@dataclass(frozen=True)
class SignalEvent:
    ts: datetime
    strategy_id: str
    exchange: str
    symbol: str
    timeframe: str
    score: float
    probability_up: float
    target_side: int
    target_weight: float
    holding_bars: int


@dataclass(frozen=True)
class TargetAllocation:
    strategy_id: str
    exchange: str
    symbol: str
    timeframe: str
    target_weight: float
    rationale: str


@dataclass
class RiskDecision:
    approved_targets: List[TargetAllocation]
    halted: bool
    reasons: List[str]


@dataclass(frozen=True)
class OrderIntent:
    strategy_id: str
    exchange: str
    symbol: str
    timeframe: str
    side: str
    quantity: float
    price_hint: float
    target_weight: float


@dataclass(frozen=True)
class SimulatedFill:
    strategy_id: str
    exchange: str
    symbol: str
    timeframe: str
    ts: datetime
    side: str
    quantity: float
    price: float
    commission: float
    slippage: float


@dataclass
class PositionSnapshot:
    exchange: str
    symbol: str
    timeframe: str
    quantity: float
    average_price: float
    market_price: float
    realized_pnl: float = 0.0
    unrealized_pnl: float = 0.0

    @property
    def notional(self) -> float:
        return self.quantity * self.market_price


@dataclass
class StrategyEvaluationReport:
    strategy_id: str
    model_version: str
    metrics: Dict[str, float]
    equity_curve: List[float]
    period_returns: List[float]
    target_weights: List[float]
    trades: List[dict]
    metadata: Dict[str, object] = field(default_factory=dict)


@dataclass
class PromotionDecision:
    should_promote: bool
    chosen_strategy_id: Optional[str]
    candidate_score: float
    incumbent_score: float
    reasons: List[str]
