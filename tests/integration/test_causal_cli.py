import json
import re
from pathlib import Path

import pandas as pd
import pytest

from credit_risk import main as cli
from credit_risk.data.loader import ID_COLUMN, PAY_AMT_COLUMNS, TARGET, file_sha256
from credit_risk.data.prepare import PARTITION_PATHS, prepare_datasets
from credit_risk.governance.causal import REPORT_FILE
from credit_risk.modeling.train import save_model, train_baseline
from tests.synthetic import synthetic_valid_frame

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_PATH = PROJECT_ROOT / "data" / "raw" / "default of credit card clients.xls"
requires_raw = pytest.mark.skipif(
    not RAW_PATH.is_file(), reason="dataset bruto ausente em data/raw"
)
ID_OFFSET = 9_870_000


def _learnable(n: int, seed: int) -> pd.DataFrame:
    df = synthetic_valid_frame(n=n, seed=seed)
    df[TARGET] = (df["PAY_0"] == 2).astype("int64")
    return df


def _whole_numbers(text: str) -> set[float]:
    return {float(n) for n in re.findall(r"(?<![\d.])\d+(?:\.\d+)?(?![\d.])", text)}


@pytest.fixture
def ws(tmp_path: Path) -> dict[str, Path]:
    population = tmp_path / "production.csv"
    frame = _learnable(600, 2)
    frame[ID_COLUMN] += ID_OFFSET
    frame.to_csv(population, index=False, lineterminator="\n")
    files = {"train": tmp_path / "train.csv", "evaluation": tmp_path / "evaluation.csv"}
    _learnable(1_500, 0).to_csv(files["train"], index=False)
    _learnable(400, 1).to_csv(files["evaluation"], index=False)
    save_model(train_baseline(_learnable(1_500, 0), _learnable(400, 1), seed=42),
               tmp_path / "model", files, seed=42)  # fmt: skip
    return {"input": population, "model": tmp_path / "model", "output": tmp_path / "out"}


def _run(ws: dict[str, Path]) -> int:
    return cli.main(["causal", "--input", str(ws["input"]), "--model-dir", str(ws["model"]),
                     "--output-dir", str(ws["output"]), "--bootstrap", "40"])  # fmt: skip


def test_causal_cli_writes_report_with_frozen_model(ws: dict[str, Path], capsys) -> None:
    model_hash = file_sha256(ws["model"] / "baseline.joblib")
    input_hash = file_sha256(ws["input"])
    assert _run(ws) == cli.EXIT_OK
    assert "não sobre a inadimplência real" in capsys.readouterr().out
    report = json.loads((ws["output"] / REPORT_FILE).read_text("utf-8"))
    metadata = json.loads((ws["model"] / "metadata.json").read_text("utf-8"))
    assert report["model_sha256"] == model_hash == file_sha256(ws["model"] / "baseline.joblib")
    assert file_sha256(ws["input"]) == input_hash  # a população não é alterada
    assert report["threshold"] == metadata["threshold"] and report["rows"] == 600
    by_name = {c["condition"]: c for c in report["conditions"]}
    assert by_name["placebo"]["mean_score_diff"] == 0.0
    assert by_name["controle_negativo"]["mean_score_diff"] == 0.0
    assert by_name["principal"]["columns"] == PAY_AMT_COLUMNS


def test_report_and_output_expose_no_ids(ws: dict[str, Path], capsys) -> None:
    assert _run(ws) == cli.EXIT_OK
    ids = set(pd.read_csv(ws["input"])[ID_COLUMN].astype(float))
    for text in ((ws["output"] / REPORT_FILE).read_text("utf-8"), capsys.readouterr().out):
        assert not _whole_numbers(text) & ids


def test_missing_input_exit_2(ws: dict[str, Path], capsys) -> None:
    ws["input"].unlink()
    assert _run(ws) == cli.EXIT_INPUT_ERROR
    assert "Erro de entrada" in capsys.readouterr().err
    assert not ws["output"].exists()


def test_contract_violation_exit_3(ws: dict[str, Path], capsys) -> None:
    frame = pd.read_csv(ws["input"])
    frame.loc[0, "PAY_AMT1"] = None
    frame.to_csv(ws["input"], index=False)
    assert _run(ws) == cli.EXIT_CONTRACT_VIOLATION
    assert "bloqueado pelo contrato" in capsys.readouterr().err
    assert not ws["output"].exists()


def test_tampered_model_exit_4(ws: dict[str, Path], capsys) -> None:
    model = ws["model"] / "baseline.joblib"
    model.write_bytes(model.read_bytes() + b"x")
    assert _run(ws) == cli.EXIT_MODEL_ERROR
    assert "SHA-256" in capsys.readouterr().err


# Holdout de produção real (6.001 linhas, seed 42, 1.000 reamostragens); docs/causal-analysis.md.
REAL = {  # fixados após a primeira execução, sem alterar o desenho
    "principal": (0.004667, 0.004524, 0.004796, 0.001, 6, 0),
    "sensibilidade_0.10": (0.001514, 0.001468, 0.001554, 0.0005, 3, 0),
    "sensibilidade_0.50": (0.008008, 0.007761, 0.008234, 0.001666, 10, 0),
}


@requires_raw
def test_causal_on_real_production(tmp_path: Path) -> None:
    data = tmp_path / "data"
    prepare_datasets(RAW_PATH, data, seed=42)
    files = {name: data / PARTITION_PATHS[name] for name in ("train", "evaluation")}
    result = train_baseline(pd.read_csv(files["train"]), pd.read_csv(files["evaluation"]), 42)
    save_model(result, tmp_path / "model", files, seed=42)
    out = tmp_path / "out"
    assert cli.main(["causal", "--input", str(data / PARTITION_PATHS["production"]),
                     "--model-dir", str(tmp_path / "model"),
                     "--output-dir", str(out)]) == cli.EXIT_OK  # fmt: skip
    report = json.loads((out / REPORT_FILE).read_text("utf-8"))
    assert report["rows"] == 6001
    by_name = {c["condition"]: c for c in report["conditions"]}
    for name in ("placebo", "controle_negativo"):
        assert by_name[name]["mean_score_diff"] == 0.0 and by_name[name]["ppr_diff"] == 0.0
    for name, expected in REAL.items():
        c = by_name[name]
        keys = ("mean_score_diff", "mean_score_diff_ci_low", "mean_score_diff_ci_high",
                "ppr_diff", "flips_to_positive", "flips_to_negative")  # fmt: skip
        assert tuple(c[k] for k in keys) == expected
