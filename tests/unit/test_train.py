import json
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

from credit_risk.data.loader import TARGET
from credit_risk.modeling import train as train_module
from credit_risk.modeling.train import (
    METADATA_FILE,
    MODEL_FILE,
    ModelIntegrityError,
    ModelLoadError,
    load_model,
    predict_scores,
    save_model,
    train_baseline,
)
from credit_risk.validation.contracts import ContractViolationError
from tests.synthetic import synthetic_valid_frame


def _learnable(n: int, seed: int) -> pd.DataFrame:
    """Alvo determinado pelo status de pagamento, para o modelo ter sinal."""
    df = synthetic_valid_frame(n=n, seed=seed)
    df[TARGET] = (df["PAY_0"] == 2).astype("int64")
    return df


@pytest.fixture
def frames() -> tuple[pd.DataFrame, pd.DataFrame]:
    return _learnable(300, seed=0), _learnable(100, seed=1)


def _data_files(tmp_path: Path) -> dict[str, Path]:
    files = {}
    for name in ("train", "evaluation"):
        files[name] = tmp_path / f"{name}.csv"
        files[name].write_text("synthetic", encoding="utf-8")
    return files


def test_train_fits_and_reports_metrics(frames: tuple[pd.DataFrame, pd.DataFrame]) -> None:
    result = train_baseline(*frames, seed=42)
    assert set(result.metrics) == {"train", "evaluation"}
    assert result.metrics["evaluation"]["rows"] == 100
    assert result.metrics["evaluation"]["roc_auc"] > 0.9


@pytest.mark.parametrize("bad_set", ["train", "evaluation"])
def test_contract_violation_blocks_training_before_fit(
    frames: tuple[pd.DataFrame, pd.DataFrame], bad_set: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    spy = MagicMock()
    monkeypatch.setattr(train_module, "build_pipeline", spy)
    train_df, evaluation_df = frames
    target = train_df if bad_set == "train" else evaluation_df
    target.loc[0, "EDUCATION"] = 7
    with pytest.raises(ContractViolationError):
        train_baseline(train_df, evaluation_df, seed=42)
    spy.assert_not_called()


def test_training_is_reproducible(frames: tuple[pd.DataFrame, pd.DataFrame]) -> None:
    first = train_baseline(*frames, seed=42)
    second = train_baseline(*frames, seed=42)
    # Diferenças de ordem 1e-16 entre execuções vêm de BLAS (ponto flutuante), não do modelo.
    np.testing.assert_allclose(
        first.pipeline.named_steps["model"].coef_,
        second.pipeline.named_steps["model"].coef_,
        rtol=1e-12,
        atol=1e-12,
    )
    assert first.metrics == second.metrics


def test_excluded_features_do_not_change_scores(
    frames: tuple[pd.DataFrame, pd.DataFrame],
) -> None:
    train_df, evaluation_df = frames
    pipeline = train_baseline(train_df, evaluation_df, seed=42).pipeline
    changed = evaluation_df.assign(SEX=1, MARRIAGE=3, AGE=80)
    np.testing.assert_array_equal(
        predict_scores(pipeline, evaluation_df), predict_scores(pipeline, changed)
    )


def test_save_and_load_round_trip(
    frames: tuple[pd.DataFrame, pd.DataFrame], tmp_path: Path
) -> None:
    result = train_baseline(*frames, seed=42)
    metadata = save_model(result, tmp_path / "model", _data_files(tmp_path), seed=42)
    stored = json.loads((tmp_path / "model" / METADATA_FILE).read_text(encoding="utf-8"))
    assert stored["model_sha256"] == metadata["model_sha256"]
    assert stored["threshold"] == 0.5
    assert stored["features"]["excluded"] == ["ID", "SEX", "MARRIAGE", "AGE"]
    assert stored["metrics"] == result.metrics
    assert set(stored["data"]) == {"train", "evaluation"}
    loaded = load_model(tmp_path / "model")
    np.testing.assert_array_equal(
        predict_scores(loaded, frames[1]), predict_scores(result.pipeline, frames[1])
    )


def test_load_rejects_tampered_model(
    frames: tuple[pd.DataFrame, pd.DataFrame], tmp_path: Path
) -> None:
    result = train_baseline(*frames, seed=42)
    save_model(result, tmp_path / "model", _data_files(tmp_path), seed=42)
    with (tmp_path / "model" / MODEL_FILE).open("ab") as fh:
        fh.write(b"tampered")
    with pytest.raises(ModelIntegrityError):
        load_model(tmp_path / "model")


def test_load_requires_metadata(tmp_path: Path) -> None:
    with pytest.raises(ModelLoadError, match="não encontrados"):
        load_model(tmp_path)


@pytest.mark.parametrize(
    ("content", "message"),
    [("{not json", "ilegíveis"), ('{"model_file": "baseline.joblib"}', "incompletos")],
    ids=["json_invalido", "chaves_ausentes"],
)
def test_load_rejects_bad_metadata(tmp_path: Path, content: str, message: str) -> None:
    (tmp_path / METADATA_FILE).write_text(content, encoding="utf-8")
    with pytest.raises(ModelLoadError, match=message):
        load_model(tmp_path)


def test_hash_is_checked_before_deserialization(
    frames: tuple[pd.DataFrame, pd.DataFrame], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result = train_baseline(*frames, seed=42)
    save_model(result, tmp_path / "model", _data_files(tmp_path), seed=42)
    with (tmp_path / "model" / MODEL_FILE).open("ab") as fh:
        fh.write(b"tampered")
    joblib_load = MagicMock()
    monkeypatch.setattr(train_module.joblib, "load", joblib_load)
    with pytest.raises(ModelIntegrityError):
        load_model(tmp_path / "model")
    joblib_load.assert_not_called()


def test_scores_are_positive_class_probability(
    frames: tuple[pd.DataFrame, pd.DataFrame],
) -> None:
    pipeline = train_baseline(*frames, seed=42).pipeline
    assert list(pipeline.classes_) == [0, 1]
    proba = pipeline.predict_proba(frames[1][pipeline.feature_names_in_])
    np.testing.assert_array_equal(predict_scores(pipeline, frames[1]), proba[:, 1])
