import json
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

from credit_risk.data.loader import ID_COLUMN, TARGET
from credit_risk.modeling import predict as predict_module
from credit_risk.modeling.predict import PREDICTION_COLUMNS, run_inference, write_predictions
from credit_risk.modeling.train import (
    METADATA_FILE,
    MODEL_FILE,
    ModelIntegrityError,
    save_model,
    train_baseline,
)
from credit_risk.validation.contracts import ContractViolationError
from tests.synthetic import synthetic_valid_frame


def _learnable(n: int, seed: int) -> pd.DataFrame:
    df = synthetic_valid_frame(n=n, seed=seed)
    df[TARGET] = (df["PAY_0"] == 2).astype("int64")
    return df


@pytest.fixture
def model_dir(tmp_path: Path) -> Path:
    result = train_baseline(_learnable(300, 0), _learnable(100, 1), seed=42)
    data_files = {}
    for name in ("train", "evaluation"):
        data_files[name] = tmp_path / f"{name}.csv"
        data_files[name].write_text("synthetic", encoding="utf-8")
    save_model(result, tmp_path / "model", data_files, seed=42)
    return tmp_path / "model"


@pytest.fixture
def spies(monkeypatch: pytest.MonkeyPatch) -> tuple[MagicMock, MagicMock]:
    load_spy = MagicMock(wraps=predict_module.load_model)
    score_spy = MagicMock(wraps=predict_module.predict_scores)
    monkeypatch.setattr(predict_module, "load_model", load_spy)
    monkeypatch.setattr(predict_module, "predict_scores", score_spy)
    return load_spy, score_spy


INVALID_BATCHES = {
    "coluna_extra": lambda df: df.assign(SCORE_EXTERNO=0),
    "dominio": lambda df: df.assign(EDUCATION=7),
    "nulo": lambda df: df.assign(PAY_AMT1=np.nan),
    "vazio": lambda df: df.iloc[0:0],
}


@pytest.mark.parametrize("mutate", INVALID_BATCHES.values(), ids=INVALID_BATCHES.keys())
def test_invalid_batch_never_loads_or_calls_model(
    model_dir: Path, spies: tuple[MagicMock, MagicMock], mutate: object
) -> None:
    load_spy, score_spy = spies
    with pytest.raises(ContractViolationError):
        run_inference(mutate(synthetic_valid_frame(seed=2)), model_dir)  # type: ignore[operator]
    load_spy.assert_not_called()
    score_spy.assert_not_called()


def test_valid_batch_loads_and_calls_model(
    model_dir: Path, spies: tuple[MagicMock, MagicMock]
) -> None:
    load_spy, score_spy = spies
    batch = synthetic_valid_frame(seed=2)
    predictions = run_inference(batch, model_dir)
    load_spy.assert_called_once_with(model_dir)
    score_spy.assert_called_once()
    assert list(predictions.columns) == PREDICTION_COLUMNS
    assert predictions[ID_COLUMN].tolist() == batch[ID_COLUMN].tolist()
    assert predictions["score"].between(0, 1).all()


def test_only_known_target_is_dropped(model_dir: Path) -> None:
    with_target = synthetic_valid_frame(seed=2)
    without_target = with_target.drop(columns=[TARGET])
    pd.testing.assert_frame_equal(
        run_inference(with_target, model_dir), run_inference(without_target, model_dir)
    )
    with pytest.raises(ContractViolationError):
        run_inference(with_target.assign(EXTRA=1), model_dir)


@pytest.mark.parametrize("threshold", [0.0, 1.01])
def test_threshold_comes_from_metadata(model_dir: Path, threshold: float) -> None:
    metadata_path = model_dir / METADATA_FILE
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["threshold"] = threshold
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    predictions = run_inference(synthetic_valid_frame(seed=2), model_dir)
    assert predictions["prediction"].tolist() == [int(threshold == 0.0)] * len(predictions)


def test_tampered_model_is_not_used(model_dir: Path, spies: tuple[MagicMock, MagicMock]) -> None:
    with (model_dir / MODEL_FILE).open("ab") as fh:
        fh.write(b"tampered")
    with pytest.raises(ModelIntegrityError):
        run_inference(synthetic_valid_frame(seed=2), model_dir)
    spies[1].assert_not_called()


def test_blocked_inference_logs_are_aggregated(
    model_dir: Path, caplog: pytest.LogCaptureFixture
) -> None:
    batch = synthetic_valid_frame(seed=2)
    batch[ID_COLUMN] = batch[ID_COLUMN] + 987_000
    batch.loc[1, ID_COLUMN] = batch.loc[0, ID_COLUMN]
    batch.loc[0, "LIMIT_BAL"] = -123_456
    with caplog.at_level("INFO"), pytest.raises(ContractViolationError):
        run_inference(batch, model_dir)
    assert "inferencia=bloqueada motivo=contrato linhas=50 violacoes=2" in caplog.text
    assert "987001" not in caplog.text
    assert "123456" not in caplog.text
    assert "SchemaError" not in caplog.text


def test_write_predictions_replaces_atomically(tmp_path: Path) -> None:
    path = tmp_path / "out" / "batch_predictions.csv"
    frame = pd.DataFrame({ID_COLUMN: [1], "score": [0.2], "prediction": [0]})
    write_predictions(frame, path)
    assert pd.read_csv(path).equals(frame)
    assert not path.with_name(f"{path.name}.tmp").exists()
