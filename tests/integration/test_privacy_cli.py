import json
import re
from pathlib import Path

import pandas as pd
import pytest

from credit_risk import main as cli
from credit_risk.data.loader import ID_COLUMN
from tests.synthetic import synthetic_valid_frame

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_PATH = PROJECT_ROOT / "data" / "raw" / "default of credit card clients.xls"
requires_raw = pytest.mark.skipif(
    not RAW_PATH.is_file(), reason="dataset bruto ausente em data/raw"
)
ID_OFFSET = 9_870_000
LIMIT_OFFSET = 7_770_000  # valores individuais distintivos, fáceis de detectar se vazarem


def _run(input_path: Path, output: Path) -> int:
    return cli.main(["privacy-risk", "--input", str(input_path), "--output", str(output)])


def _whole_numbers(text: str) -> set[float]:
    return {float(n) for n in re.findall(r"(?<![\d.])\d+(?:\.\d+)?(?![\d.])", text)}


@pytest.fixture
def batch(tmp_path: Path) -> Path:
    df = synthetic_valid_frame(n=600, seed=5)
    df[ID_COLUMN] += ID_OFFSET
    df["LIMIT_BAL"] = LIMIT_OFFSET + df.index  # cada registro com um valor único
    path = tmp_path / "batch.csv"
    df.to_csv(path, index=False)
    return path


def test_cli_writes_aggregate_report(batch: Path, tmp_path: Path, capsys) -> None:
    output = tmp_path / "out" / "reidentification.json"
    assert _run(batch, output) == cli.EXIT_OK
    out = capsys.readouterr().out
    assert "Não comprova anonimização" in out
    report = json.loads(output.read_text("utf-8"))
    assert set(report) == {"input", "input_sha256", "age_bands", "quasi_identifiers",
                           "results", "note"}  # fmt: skip
    assert report["input"] == "batch.csv"  # só o nome, sem caminho local
    assert report["results"]["Q2"]["unique_records_pct"] == 100.0  # LIMIT_BAL único por registro
    assert "probabilidades de reidentificação" in report["note"]


def test_report_and_output_expose_no_individual_values(batch: Path, tmp_path: Path, capsys) -> None:
    output = tmp_path / "reidentification.json"
    assert _run(batch, output) == cli.EXIT_OK
    df = pd.read_csv(batch)
    individual = set(df[ID_COLUMN].astype(float)) | set(df["LIMIT_BAL"].astype(float))
    for text in (output.read_text("utf-8"), capsys.readouterr().out):
        assert not _whole_numbers(text) & individual


def test_leak_detector_finds_whole_numbers_only() -> None:
    assert _whole_numbers('{"k": 9870001}') == {9870001.0}
    assert 9870001.0 not in _whole_numbers("42.98700012")


def test_missing_input_exit_2(tmp_path: Path, capsys) -> None:
    output = tmp_path / "r.json"
    assert _run(tmp_path / "nada.csv", output) == cli.EXIT_INPUT_ERROR
    assert "arquivo não encontrado" in capsys.readouterr().err
    assert not output.exists()


def test_missing_columns_exit_2(tmp_path: Path, capsys) -> None:
    path = tmp_path / "parcial.csv"
    synthetic_valid_frame(n=20).drop(columns=["MARRIAGE"]).to_csv(path, index=False)
    assert _run(path, tmp_path / "r.json") == cli.EXIT_INPUT_ERROR
    assert "colunas ausentes: MARRIAGE" in capsys.readouterr().err


def test_empty_csv_exit_2(tmp_path: Path, capsys) -> None:
    path = tmp_path / "vazio.csv"
    path.write_text("", "utf-8")
    assert _run(path, tmp_path / "r.json") == cli.EXIT_INPUT_ERROR
    assert "ilegível" in capsys.readouterr().err


# Dataset bruto completo (30.000 registros); valores em docs/governance.md.
REAL = {
    "Q1": (975, 0.85, 2.97, 4.80),
    "Q2": (10_517, 17.10, 50.12, 75.17),
    "Q3": (150, 0.08, 0.32, 0.77),
}


@requires_raw
def test_real_dataset_uniqueness(tmp_path: Path) -> None:
    output = tmp_path / "r.json"
    assert _run(RAW_PATH, output) == cli.EXIT_OK
    results = json.loads(output.read_text("utf-8"))["results"]
    for name, (classes, unique, lt5, lt10) in REAL.items():
        r = results[name]
        assert r["records"] == 30_000
        assert (r["classes"], r["unique_records_pct"], r["records_in_classes_lt5_pct"],
                r["records_in_classes_lt10_pct"]) == (classes, unique, lt5, lt10)  # fmt: skip
