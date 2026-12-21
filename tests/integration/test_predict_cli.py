import json
from pathlib import Path

import pandas as pd
import pytest

from credit_risk import main as cli
from credit_risk.data.loader import ID_COLUMN, TARGET
from credit_risk.data.prepare import PARTITION_PATHS, prepare_datasets
from credit_risk.modeling.predict import PREDICTION_COLUMNS
from credit_risk.modeling.train import MODEL_FILE, save_model, train_baseline
from credit_risk.simulation.invalid_batch import build_invalid_batch, manifest_path
from tests.synthetic import synthetic_valid_frame

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_PATH = PROJECT_ROOT / "data" / "raw" / "default of credit card clients.xls"
SENTINEL = "conteudo-preexistente\n"


@pytest.fixture
def workspace(tmp_path: Path) -> dict[str, Path]:
    """Modelo sintético, lote válido e lote inválido em diretório temporário."""
    train_df = synthetic_valid_frame(n=300, seed=0)
    train_df[TARGET] = (train_df["PAY_0"] == 2).astype("int64")
    files = {name: tmp_path / f"{name}.csv" for name in ("train", "evaluation")}
    train_df.to_csv(files["train"], index=False)
    synthetic_valid_frame(seed=1).to_csv(files["evaluation"], index=False)
    result = train_baseline(train_df, synthetic_valid_frame(seed=1), seed=42)
    save_model(result, tmp_path / "model", files, seed=42)

    valid = tmp_path / "valid.csv"
    synthetic_valid_frame(n=300, seed=2).to_csv(valid, index=False)
    invalid = tmp_path / "invalid.csv"
    build_invalid_batch(synthetic_valid_frame(n=300, seed=3), seed=42)[0].to_csv(
        invalid, index=False
    )
    return {"model": tmp_path / "model", "valid": valid, "invalid": invalid, "root": tmp_path}


def _predict(batch: Path, model_dir: Path, output: Path) -> int:
    return cli.main(
        ["predict", "--input", str(batch), "--model-dir", str(model_dir), "--output", str(output)]
    )


def test_predict_valid_batch_exit_0(workspace: dict[str, Path]) -> None:
    output = workspace["root"] / "pred" / "valid_predictions.csv"
    assert _predict(workspace["valid"], workspace["model"], output) == cli.EXIT_OK
    predictions = pd.read_csv(output)
    assert list(predictions.columns) == PREDICTION_COLUMNS
    assert len(predictions) == 300


@pytest.mark.parametrize("preexisting", [False, True], ids=["sem_arquivo", "com_arquivo"])
def test_predict_invalid_batch_exit_3_leaves_output_untouched(
    workspace: dict[str, Path], preexisting: bool, capsys: pytest.CaptureFixture
) -> None:
    output = workspace["root"] / "pred" / "invalid_predictions.csv"
    if preexisting:
        output.parent.mkdir(parents=True)
        output.write_text(SENTINEL, encoding="utf-8")
    code = _predict(workspace["invalid"], workspace["model"], output)
    err = capsys.readouterr().err
    assert code == cli.EXIT_CONTRACT_VIOLATION
    assert "Inferência bloqueada pelo contrato" in err
    assert "regra=unique coluna=ID falhas=4" in err
    if preexisting:
        assert output.read_text(encoding="utf-8") == SENTINEL
    else:
        assert not output.exists()


def test_predict_missing_input_exit_2(workspace: dict[str, Path]) -> None:
    output = workspace["root"] / "pred" / "x.csv"
    assert _predict(workspace["root"] / "nao_existe.csv", workspace["model"], output) == 2
    assert not output.exists()


@pytest.mark.parametrize("failure", ["adulterado", "sem_modelo"])
def test_predict_model_failure_exit_4_leaves_output_untouched(
    workspace: dict[str, Path], failure: str
) -> None:
    model_dir = workspace["model"]
    if failure == "adulterado":
        with (model_dir / MODEL_FILE).open("ab") as fh:
            fh.write(b"tampered")
    else:
        model_dir = workspace["root"] / "modelo_inexistente"
    output = workspace["root"] / "pred" / "valid_predictions.csv"
    output.parent.mkdir(parents=True)
    output.write_text(SENTINEL, encoding="utf-8")
    assert _predict(workspace["valid"], model_dir, output) == cli.EXIT_MODEL_ERROR
    assert output.read_text(encoding="utf-8") == SENTINEL


def test_make_invalid_cli_writes_batch_and_manifest(tmp_path: Path) -> None:
    source = tmp_path / "production.csv"
    synthetic_valid_frame(n=300).to_csv(source, index=False)
    output = tmp_path / "invalid.csv"
    code = cli.main(["make-invalid", "--input", str(source), "--output", str(output)])
    assert code == cli.EXIT_OK
    manifest = json.loads(manifest_path(output).read_text(encoding="utf-8"))
    assert manifest["seed"] == 42
    assert manifest["rows"] == len(pd.read_csv(output)) == 200
    assert manifest["injected"]["ID duplicado (pares)"] == 2


def test_make_invalid_rejects_invalid_source(tmp_path: Path) -> None:
    source = tmp_path / "production.csv"
    synthetic_valid_frame(n=300).assign(EDUCATION=9).to_csv(source, index=False)
    output = tmp_path / "invalid.csv"
    code = cli.main(["make-invalid", "--input", str(source), "--output", str(output)])
    assert code == cli.EXIT_CONTRACT_VIOLATION
    assert not output.exists()


@pytest.mark.skipif(not RAW_PATH.is_file(), reason="dataset bruto ausente em data/raw")
def test_end_to_end_on_real_dataset(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    prepare_datasets(RAW_PATH, data_dir, seed=42)
    model_dir = tmp_path / "model"
    assert cli.main(["train", "--data-dir", str(data_dir), "--output-dir", str(model_dir)]) == 0
    production = data_dir / PARTITION_PATHS["production"]
    invalid = tmp_path / "invalid.csv"
    assert cli.main(["make-invalid", "--input", str(production), "--output", str(invalid)]) == 0

    blocked = tmp_path / "pred" / "invalid_predictions.csv"
    assert _predict(invalid, model_dir, blocked) == cli.EXIT_CONTRACT_VIOLATION
    assert not blocked.exists()

    accepted = tmp_path / "pred" / "production_predictions.csv"
    assert _predict(production, model_dir, accepted) == cli.EXIT_OK
    predictions = pd.read_csv(accepted)
    assert len(predictions) == 6_001
    assert predictions[ID_COLUMN].is_unique
