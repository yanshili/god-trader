from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional


@dataclass
class LabelSpec:
    horizon_bars: int = 3
    classification_threshold: float = 0.001


@dataclass
class ModelConfig:
    enabled_models: List[str] = field(default_factory=lambda: ["logistic_regression", "random_forest", "xgboost"])
    probability_up_threshold: float = 0.55
    probability_down_threshold: float = 0.45


@dataclass
class BacktestConfig:
    initial_equity: float = 100000.0
    commission_bps: float = 5.0
    slippage_bps: float = 3.0
    volatility_slippage_multiplier: float = 0.1
    delay_bars: int = 1
    min_trade_unit: float = 0.0001


@dataclass
class RiskConfig:
    max_position_weight: float = 0.01
    max_total_leverage: float = 1.0
    stop_loss_pct: float = 0.003
    max_daily_drawdown_pct: float = 0.02


@dataclass
class EvolutionConfig:
    promotion_buffer: float = 0.10
    minimum_sharpe: float = 1.0
    maximum_drawdown: float = 0.12
    minimum_trades: int = 50
    minimum_profit_factor: float = 1.1


@dataclass
class ScheduleConfig:
    data_poll_minutes: int = 1
    retrain_hour_utc: int = 0
    alpha_weekday_utc: int = 0


@dataclass
class StorageConfig:
    root_dir: str = "storage"
    data_dir: str = "storage/lake"
    metadata_dir: str = "storage/metadata"
    reports_dir: str = "storage/reports"


@dataclass
class ExchangeCredential:
    api_key: str = ""
    api_secret: str = ""
    password: str = ""
    enable_rate_limit: bool = True


@dataclass
class Settings:
    exchanges: List[str] = field(default_factory=lambda: ["binance", "okx"])
    symbols: List[str] = field(default_factory=lambda: ["BTC/USDT", "ETH/USDT"])
    timeframes: List[str] = field(default_factory=lambda: ["1m", "5m", "15m"])
    mode: str = "paper"
    lookback_days: int = 90
    feature_set: str = "default"
    label: LabelSpec = field(default_factory=LabelSpec)
    models: ModelConfig = field(default_factory=ModelConfig)
    backtest: BacktestConfig = field(default_factory=BacktestConfig)
    risk: RiskConfig = field(default_factory=RiskConfig)
    evolution: EvolutionConfig = field(default_factory=EvolutionConfig)
    schedule: ScheduleConfig = field(default_factory=ScheduleConfig)
    storage: StorageConfig = field(default_factory=StorageConfig)
    exchange_credentials: Dict[str, ExchangeCredential] = field(default_factory=dict)

    @classmethod
    def from_mapping(cls, payload: Dict[str, object]) -> "Settings":
        credentials_payload = payload.get("exchange_credentials", {}) or {}
        credentials = {
            name: ExchangeCredential(**value)
            for name, value in credentials_payload.items()
            if isinstance(value, dict)
        }
        return cls(
            exchanges=list(payload.get("exchanges", ["binance", "okx"])),
            symbols=list(payload.get("symbols", ["BTC/USDT", "ETH/USDT"])),
            timeframes=list(payload.get("timeframes", ["1m", "5m", "15m"])),
            mode=str(payload.get("mode", "paper")),
            lookback_days=int(payload.get("lookback_days", 90)),
            feature_set=str(payload.get("feature_set", "default")),
            label=LabelSpec(**payload.get("label", {})),
            models=ModelConfig(**payload.get("models", {})),
            backtest=BacktestConfig(**payload.get("backtest", {})),
            risk=RiskConfig(**payload.get("risk", {})),
            evolution=EvolutionConfig(**payload.get("evolution", {})),
            schedule=ScheduleConfig(**payload.get("schedule", {})),
            storage=StorageConfig(**payload.get("storage", {})),
            exchange_credentials=credentials,
        )

    def credential_for(self, exchange: str) -> ExchangeCredential:
        return self.exchange_credentials.get(exchange, ExchangeCredential())


def load_settings(path: str | Path) -> Settings:
    settings_path = Path(path)
    payload = load_settings_payload(settings_path)
    return Settings.from_mapping(payload or {})


def load_settings_payload(path: str | Path) -> Dict[str, object]:
    settings_path = Path(path)
    with settings_path.open("r", encoding="utf-8") as handle:
        content = handle.read()
    try:
        payload = json.loads(content)
    except json.JSONDecodeError:
        try:
            import yaml  # type: ignore
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                "PyYAML is required for non-JSON settings files. "
                "Keep config/settings.yaml JSON-compatible or install PyYAML."
            ) from exc
        payload = yaml.safe_load(content)
    return payload or {}


def save_settings(path: str | Path, payload: Dict[str, object]) -> Path:
    settings_path = Path(path)
    settings_path.parent.mkdir(parents=True, exist_ok=True)
    with settings_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
    return settings_path
