import json
from pathlib import Path

import pandas as pd
import pytest

from credit_risk import main as cli
from credit_risk.data.loader import TARGET
from credit_risk.data.prepare import PARTITION_PATHS, prepare_datasets
from credit_risk.modeling.train import METADATA_FILE, MODEL_FILE, load_model
from tests.synthetic import synthetic_valid_frame

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_PATH = PROJECT_ROOT / "data" / "raw" / "default of credit card clients.xls"


def _write_partitions(data_dir: Path, evaluation: pd.DataFrame | None = None) -> None:
    frames = {
        "train": synthetic_valid_frame(n=200, seed=0),
        "evaluation": evaluation if evaluation is not None else synthetic_valid_frame(seed=1),
    }
    for name, df in frames.items():
        path = data_dir / PARTITION_PATHS[name]
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False)


def _run(data_dir: Path, output_dir: Path) -> int:
    return cli.main(["train", "--data-dir", str(data_dir), "--output-dir", str(output_dir)])


def test_train_cli_writes_model_and_metadata(tmp_path: Path) -> None:
    _write_partitions(tmp_path / "data")
    assert _run(tmp_path / "data", tmp_path / "model") == cli.EXIT_OK
    assert (tmp_path / "model" / MODEL_FILE).is_file()
    metadata = json.loads((tmp_path / "model" / METADATA_FILE).read_text(encoding="utf-8"))
    assert metadata["seed"] == 42
    load_model(tmp_path / "model")


def test_train_cli_missing_data_exit_2(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    assert _run(tmp_path / "data", tmp_path / "model") == cli.EXIT_INPUT_ERROR
    assert "Erro de entrada" in capsys.readouterr().err
    assert not (tmp_path / "model").exists()


def test_train_cli_contract_violation_exit_3_without_artifacts(
    tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    invalid = synthetic_valid_frame(seed=1).drop(columns=[TARGET])
    _write_partitions(tmp_path / "data", evaluation=invalid)
    assert _run(tmp_path / "data", tmp_path / "model") == cli.EXIT_CONTRACT_VIOLATION
    assert "regra=missing_column coluna=default" in capsys.readouterr().err
    assert not (tmp_path / "model").exists()


@pytest.mark.skipif(not RAW_PATH.is_file(), reason="dataset bruto ausente em data/raw")
def test_train_cli_on_real_dataset(tmp_path: Path) -> None:
    prepare_datasets(RAW_PATH, tmp_path / "data", seed=42)
    assert _run(tmp_path / "data", tmp_path / "model") == cli.EXIT_OK
    metadata = json.loads((tmp_path / "model" / METADATA_FILE).read_text(encoding="utf-8"))
    evaluation = metadata["metrics"]["evaluation"]
    assert evaluation["rows"] == 6_003
    assert evaluation["roc_auc"] == pytest.approx(0.7587, abs=1e-4)
    assert evaluation["average_precision"] == pytest.approx(0.5219, abs=1e-4)
    assert evaluation["confusion_matrix"] == {"tn": 4444, "fp": 232, "fn": 853, "tp": 474}
