from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import math
import warnings
from typing import Dict, List, Tuple

from ..domain import FeatureFrame, ModelArtifact
from ..utils import sigmoid
from .ml_models import MLModelFactory


@dataclass
class DatasetBundle:
    train_rows: List[dict]
    validation_rows: List[dict]
    test_rows: List[dict]
    paper_rows: List[dict]
    label_name: str
    feature_names: List[str]


class DatasetSplitter:
    def split(
        self,
        feature_frame: FeatureFrame,
        label_name: str,
        ratios: Tuple[float, float, float, float] = (0.5, 0.2, 0.2, 0.1),
    ) -> DatasetBundle:
        valid_rows = [row for row in feature_frame.rows if row.get(label_name) is not None]
        size = len(valid_rows)
        train_end = int(size * ratios[0])
        validation_end = train_end + int(size * ratios[1])
        test_end = validation_end + int(size * ratios[2])
        return DatasetBundle(
            train_rows=valid_rows[:train_end],
            validation_rows=valid_rows[train_end:validation_end],
            test_rows=valid_rows[validation_end:test_end],
            paper_rows=valid_rows[test_end:],
            label_name=label_name,
            feature_names=list(feature_frame.feature_columns),
        )


class ModelLab:
    def __init__(self, splitter: DatasetSplitter | None = None):
        self.splitter = splitter or DatasetSplitter()

    def train(self, train_set: DatasetBundle, valid_set: List[dict], model_spec: Dict[str, object]) -> ModelArtifact:
        model_name = str(model_spec.get("name", "logistic_regression"))
        selected_features = list(model_spec.get("feature_names", train_set.feature_names))
        real_artifact = self._train_real_model(model_name, train_set.train_rows, selected_features, train_set.label_name, valid_set)
        if real_artifact is not None:
            return real_artifact
        model = MLModelFactory.fit(model_name, train_set.train_rows, selected_features, train_set.label_name)
        metrics = self._evaluate(model.weights, model.bias, valid_set, selected_features, train_set.label_name)
        train_start = train_set.train_rows[0]["ts"] if train_set.train_rows else datetime.utcnow()
        train_end = train_set.train_rows[-1]["ts"] if train_set.train_rows else datetime.utcnow()
        version = f"{model_name}-{train_end.strftime('%Y%m%d%H%M%S')}"
        return ModelArtifact(
            model_name=model_name,
            version=version,
            feature_names=selected_features,
            weights=model.weights,
            bias=model.bias,
            train_start=train_start,
            train_end=train_end,
            validation_metrics=metrics,
            metadata={"label_name": train_set.label_name},
        )

    def train_all(self, feature_frame: FeatureFrame, label_name: str, model_names: List[str]) -> List[ModelArtifact]:
        bundle = self.splitter.split(feature_frame, label_name)
        artifacts = []
        for model_name in model_names:
            artifacts.append(
                self.train(
                    train_set=bundle,
                    valid_set=bundle.validation_rows,
                    model_spec={"name": model_name, "feature_names": bundle.feature_names},
                )
            )
        return artifacts

    def _evaluate(
        self,
        weights: Dict[str, float],
        bias: float,
        rows: List[dict],
        feature_names: List[str],
        label_name: str,
    ) -> Dict[str, float]:
        if not rows:
            return {"accuracy": 0.0}
        correct = 0
        scores = []
        for row in rows:
            score = bias
            for feature_name in feature_names:
                value = row.get(feature_name)
                if value is None:
                    continue
                score += weights.get(feature_name, 0.0) * float(value)
            probability = sigmoid(score)
            prediction = 1 if probability >= 0.5 else 0
            if prediction == row.get(label_name):
                correct += 1
            scores.append(abs(probability - 0.5))
        return {
            "accuracy": correct / len(rows),
            "confidence": sum(scores) / len(scores) if scores else 0.0,
        }

    def _train_real_model(
        self,
        model_name: str,
        rows: List[dict],
        feature_names: List[str],
        label_name: str,
        valid_rows: List[dict],
    ) -> ModelArtifact | None:
        try:
            import numpy as np  # type: ignore
        except ModuleNotFoundError:
            return None
        try:
            from sklearn.linear_model import LogisticRegression  # type: ignore
            from sklearn.ensemble import RandomForestClassifier  # type: ignore
        except ModuleNotFoundError:
            return None
        try:
            import xgboost  # type: ignore
        except Exception:
            xgboost = None

        if not rows:
            return None

        means = self._feature_means(rows, feature_names)
        scales = self._feature_scales(rows, feature_names, means)
        train_x, train_y = self._matrix(rows, feature_names, label_name, means, scales)
        valid_x, valid_y = self._matrix(valid_rows, feature_names, label_name, means, scales)
        if train_x.size == 0:
            return None

        fallback_reason = None
        effective_model_name = model_name
        already_fitted = False
        if model_name == "random_forest":
            model = RandomForestClassifier(n_estimators=200, max_depth=6, random_state=7)
        elif model_name == "xgboost" and xgboost is not None:
            try:
                model = xgboost.XGBClassifier(
                    n_estimators=200,
                    max_depth=6,
                    learning_rate=0.05,
                    subsample=0.9,
                    colsample_bytree=0.9,
                    eval_metric="logloss",
                    random_state=7,
                )
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    model.fit(train_x, train_y)
                already_fitted = True
            except Exception as exc:
                fallback_reason = str(exc)
                effective_model_name = "random_forest"
                model = RandomForestClassifier(n_estimators=200, max_depth=6, random_state=7)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    model.fit(train_x, train_y)
                already_fitted = True
        else:
            model = LogisticRegression(max_iter=200, solver="liblinear", C=0.1, random_state=7)

        if not already_fitted:
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    model.fit(train_x, train_y)
            except Exception as exc:
                fallback_reason = str(exc)
                effective_model_name = "random_forest"
                model = RandomForestClassifier(n_estimators=200, max_depth=6, random_state=7)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    model.fit(train_x, train_y)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            metrics = self._evaluate_real(model, valid_x, valid_y)
        train_start = rows[0]["ts"] if rows else datetime.utcnow()
        train_end = rows[-1]["ts"] if rows else datetime.utcnow()
        version = f"{model_name}-{train_end.strftime('%Y%m%d%H%M%S')}"

        def predictor(row: dict) -> float:
            vector = [self._normalize_value(row.get(name), means.get(name, 0.0), scales.get(name, 1.0)) for name in feature_names]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                probabilities = model.predict_proba(np.array([vector]))[0]
            return float(probabilities[1])

        return ModelArtifact(
            model_name=model_name,
            version=version,
            feature_names=feature_names,
            weights={},
            bias=0.0,
            train_start=train_start,
            train_end=train_end,
            validation_metrics=metrics,
            metadata={
                "label_name": label_name,
                "model_type": "sklearn",
                "effective_model_name": effective_model_name,
                "fallback_reason": fallback_reason,
                "normalized_features": True,
            },
            predictor=predictor,
        )

    def _feature_means(self, rows: List[dict], feature_names: List[str]) -> Dict[str, float]:
        sums = {name: 0.0 for name in feature_names}
        counts = {name: 0 for name in feature_names}
        for row in rows:
            for name in feature_names:
                value = row.get(name)
                if value is None:
                    continue
                sums[name] += float(value)
                counts[name] += 1
        return {name: (sums[name] / counts[name]) if counts[name] else 0.0 for name in feature_names}

    def _matrix(
        self,
        rows: List[dict],
        feature_names: List[str],
        label_name: str,
        means: Dict[str, float],
        scales: Dict[str, float],
    ):
        import numpy as np  # type: ignore

        features = []
        labels = []
        for row in rows:
            label_value = row.get(label_name)
            if label_value is None:
                continue
            vector = []
            for name in feature_names:
                vector.append(self._normalize_value(row.get(name), means.get(name, 0.0), scales.get(name, 1.0)))
            features.append(vector)
            labels.append(int(label_value))
        if not features:
            return np.array([]), np.array([])
        return np.array(features), np.array(labels)

    def _feature_scales(self, rows: List[dict], feature_names: List[str], means: Dict[str, float]) -> Dict[str, float]:
        variances = {name: 0.0 for name in feature_names}
        counts = {name: 0 for name in feature_names}
        for row in rows:
            for name in feature_names:
                value = self._coerce_numeric(row.get(name), means.get(name, 0.0))
                delta = value - means.get(name, 0.0)
                variances[name] += delta * delta
                counts[name] += 1
        scales = {}
        for name in feature_names:
            if counts[name] < 2:
                scales[name] = 1.0
                continue
            scale = math.sqrt(variances[name] / max(counts[name] - 1, 1))
            if not math.isfinite(scale) or scale == 0:
                scale = 1.0
            scales[name] = scale
        return scales

    def _normalize_value(self, value, mean: float, scale: float) -> float:
        numeric = self._coerce_numeric(value, mean)
        normalized = (numeric - mean) / scale if scale else 0.0
        if not math.isfinite(normalized):
            normalized = 0.0
        if normalized > 8.0:
            return 8.0
        if normalized < -8.0:
            return -8.0
        return normalized

    def _coerce_numeric(self, value, fallback: float) -> float:
        if value is None:
            return fallback
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            return fallback
        if not math.isfinite(numeric):
            return fallback
        if numeric > 1e9:
            return 1e9
        if numeric < -1e9:
            return -1e9
        return numeric

    def _evaluate_real(self, model, valid_x, valid_y) -> Dict[str, float]:
        if getattr(valid_x, "size", 0) == 0:
            return {"accuracy": 0.0}
        probabilities = model.predict_proba(valid_x)[:, 1]
        predictions = (probabilities >= 0.5).astype(int)
        accuracy = float((predictions == valid_y).mean())
        confidence = float(abs(probabilities - 0.5).mean())
        return {"accuracy": accuracy, "confidence": confidence}
