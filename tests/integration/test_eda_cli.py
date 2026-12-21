import json
from pathlib import Path

import pandas as pd
import pytest

from credit_risk import main as cli
from credit_risk.data.loader import FEATURE_COLUMNS, ID_COLUMN, TARGET, RawSchemaError

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_PATH = PROJECT_ROOT / "data" / "raw" / "default of credit card clients.xls"


def _synthetic_frame() -> pd.DataFrame:
    rows = [[i, *([1] * len(FEATURE_COLUMNS)), i % 2] for i in range(1, 5)]
    return pd.DataFrame(rows, columns=[ID_COLUMN, *FEATURE_COLUMNS, TARGET])


def test_eda_missing_input_returns_exit_2(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    output = tmp_path / "eda.json"
    code = cli.main(["eda", "--input", str(tmp_path / "absent.xls"), "--output", str(output)])
    assert code == cli.EXIT_INPUT_ERROR
    assert "Erro de entrada" in capsys.readouterr().err
    assert not output.exists()


def test_eda_schema_error_returns_exit_2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    def _raise(_: Path) -> pd.DataFrame:
        raise RawSchemaError("Colunas ausentes: ['LIMIT_BAL']")

    monkeypatch.setattr(cli, "read_raw_credit", _raise)
    output = tmp_path / "eda.json"
    code = cli.main(["eda", "--input", "any.xls", "--output", str(output)])
    assert code == cli.EXIT_INPUT_ERROR
    assert "LIMIT_BAL" in capsys.readouterr().err
    assert not output.exists()


def test_eda_writes_json_summary(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = tmp_path / "raw.xls"
    source.write_bytes(b"synthetic")
    monkeypatch.setattr(cli, "read_raw_credit", lambda _: _synthetic_frame())
    output = tmp_path / "nested" / "eda.json"
    code = cli.main(["eda", "--input", str(source), "--output", str(output)])
    assert code == cli.EXIT_OK
    summary = json.loads(output.read_text(encoding="utf-8"))
    assert summary["quality"]["rows"] == 4
    assert summary["target"]["counts"] == {"0": 2, "1": 2}


@pytest.mark.skipif(not RAW_PATH.is_file(), reason="dataset bruto ausente em data/raw")
def test_eda_on_real_dataset(tmp_path: Path) -> None:
    output = tmp_path / "eda.json"
    code = cli.main(["eda", "--input", str(RAW_PATH), "--output", str(output)])
    assert code == cli.EXIT_OK
    summary = json.loads(output.read_text(encoding="utf-8"))
    assert summary["quality"]["rows"] == 30_000
    assert summary["quality"]["duplicate_ids"] == 0
    assert summary["target"]["counts"] == {"0": 23_364, "1": 6_636}
