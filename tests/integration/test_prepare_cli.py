import json
from pathlib import Path

import pandas as pd
import pytest

from credit_risk import main as cli
from credit_risk.data import prepare
from credit_risk.data.loader import ID_COLUMN, RawSchemaError
from credit_risk.data.prepare import MANIFEST_NAME, PARTITION_PATHS
from tests.synthetic import synthetic_raw_frame

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_PATH = PROJECT_ROOT / "data" / "raw" / "default of credit card clients.xls"


def _run(source: Path, output_dir: Path) -> int:
    return cli.main(["prepare", "--input", str(source), "--output-dir", str(output_dir)])


def test_prepare_missing_input_returns_exit_2(
    tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    code = _run(tmp_path / "absent.xls", tmp_path / "data")
    assert code == cli.EXIT_INPUT_ERROR
    assert "Erro de entrada" in capsys.readouterr().err
    assert not (tmp_path / "data").exists()


def test_prepare_schema_error_writes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _raise(_: Path) -> pd.DataFrame:
        raise RawSchemaError("Colunas ausentes: ['AGE']")

    monkeypatch.setattr(prepare, "read_raw_credit", _raise)
    assert _run(Path("any.xls"), tmp_path / "data") == cli.EXIT_INPUT_ERROR
    assert not (tmp_path / "data").exists()


def test_prepare_writes_partitions_and_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "raw.xls"
    source.write_bytes(b"synthetic")
    monkeypatch.setattr(prepare, "read_raw_credit", lambda _: synthetic_raw_frame())
    output_dir = tmp_path / "data"
    assert _run(source, output_dir) == cli.EXIT_OK
    manifest = json.loads((output_dir / MANIFEST_NAME).read_text(encoding="utf-8"))
    assert manifest["seed"] == 42
    assert all((output_dir / path).is_file() for path in PARTITION_PATHS.values())


@pytest.mark.skipif(not RAW_PATH.is_file(), reason="dataset bruto ausente em data/raw")
def test_prepare_on_real_dataset(tmp_path: Path) -> None:
    output_dir = tmp_path / "data"
    assert _run(RAW_PATH, output_dir) == cli.EXIT_OK
    manifest = json.loads((output_dir / MANIFEST_NAME).read_text(encoding="utf-8"))
    rows = {name: info["rows"] for name, info in manifest["partitions"].items()}
    assert rows == {"train": 17_996, "evaluation": 6_003, "production": 6_001}
    ids = [set(pd.read_csv(output_dir / path)[ID_COLUMN]) for path in PARTITION_PATHS.values()]
    assert sum(len(s) for s in ids) == len(set.union(*ids)) == 30_000
