"""Treino, persistência e carga verificada do baseline (regressão logística congelada)."""

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from credit_risk.data.loader import ID_COLUMN, TARGET, file_sha256
from credit_risk.data.preprocessing import (
    CATEGORICAL_FEATURES,
    EXCLUDED_FEATURES,
    NUMERIC_FEATURES,
    build_preprocessor,
    model_input,
)
from credit_risk.modeling.evaluate import compute_metrics
from credit_risk.validation.contracts import CATEGORICAL_DOMAINS, TRAINING, assert_valid

THRESHOLD = 0.5
MODEL_FILE = "baseline.joblib"
METADATA_FILE = "metadata.json"


class ModelIntegrityError(RuntimeError):
    """Arquivo do modelo não corresponde ao SHA-256 registrado nos metadados."""


@dataclass(frozen=True)
class TrainingResult:
    pipeline: Pipeline
    metrics: dict[str, dict[str, Any]]


def build_pipeline(seed: int) -> Pipeline:
    return Pipeline(
        [
            ("preprocess", build_preprocessor()),
            ("model", LogisticRegression(max_iter=1_000, random_state=seed)),
        ]
    )


def predict_scores(pipeline: Pipeline, df: pd.DataFrame) -> Any:
    return pipeline.predict_proba(model_input(df))[:, 1]


def train_baseline(
    train_df: pd.DataFrame, evaluation_df: pd.DataFrame, seed: int
) -> TrainingResult:
    """Valida ambos os conjuntos antes de qualquer ajuste; fit somente no treino."""
    assert_valid(train_df, TRAINING)
    assert_valid(evaluation_df, TRAINING)
    pipeline = build_pipeline(seed)
    pipeline.fit(model_input(train_df), train_df[TARGET])
    metrics = {
        name: compute_metrics(df[TARGET], predict_scores(pipeline, df), THRESHOLD)
        for name, df in (("train", train_df), ("evaluation", evaluation_df))
    }
    return TrainingResult(pipeline=pipeline, metrics=metrics)


def build_metadata(
    result: TrainingResult, model_sha256: str, data_files: dict[str, Path], seed: int
) -> dict[str, Any]:
    return {
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "model_file": MODEL_FILE,
        "model_sha256": model_sha256,
        "seed": seed,
        "threshold": THRESHOLD,
        "estimator": "LogisticRegression",
        "params": result.pipeline.named_steps["model"].get_params(),
        "features": {
            "categorical": CATEGORICAL_FEATURES,
            "categories": {col: CATEGORICAL_DOMAINS[col] for col in CATEGORICAL_FEATURES},
            "numeric": NUMERIC_FEATURES,
            "excluded": [ID_COLUMN, *EXCLUDED_FEATURES],
        },
        "data": {
            name: {"path": str(path), "sha256": file_sha256(path)}
            for name, path in data_files.items()
        },
        "versions": {pkg: version(pkg) for pkg in ("scikit-learn", "pandas", "numpy", "joblib")},
        "metrics": result.metrics,
    }


def save_model(
    result: TrainingResult, output_dir: Path, data_files: dict[str, Path], seed: int
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / MODEL_FILE
    joblib.dump(result.pipeline, model_path)
    metadata = build_metadata(result, file_sha256(model_path), data_files, seed)
    (output_dir / METADATA_FILE).write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False, default=str) + "\n", "utf-8"
    )
    return metadata


def load_model(model_dir: Path) -> Pipeline:
    """Carrega o pipeline apenas se o SHA-256 confere com metadata.json (artefato local)."""
    metadata = json.loads((model_dir / METADATA_FILE).read_text(encoding="utf-8"))
    model_path = model_dir / metadata["model_file"]
    if file_sha256(model_path) != metadata["model_sha256"]:
        raise ModelIntegrityError(f"SHA-256 do modelo não confere: {model_path}")
    return joblib.load(model_path)
