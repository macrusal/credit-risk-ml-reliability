import json
import re
from pathlib import Path

import pandas as pd
import pytest

from credit_risk import main as cli
from credit_risk.data.loader import ID_COLUMN, TARGET, file_sha256
from credit_risk.data.prepare import PARTITION_PATHS, prepare_datasets
from credit_risk.governance.fairness import GROUPS_FILE, REPORT_FILE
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
    data = tmp_path / "data"
    evaluation = data / PARTITION_PATHS["evaluation"]
    evaluation.parent.mkdir(parents=True)
    frame = _learnable(800, 1)
    frame[ID_COLUMN] += ID_OFFSET
    frame.to_csv(evaluation, index=False, lineterminator="\n")
    train = tmp_path / "train.csv"
    _learnable(1_500, 0).to_csv(train, index=False)
    save_model(train_baseline(_learnable(1_500, 0), frame, seed=42), tmp_path / "model",
               {"train": train, "evaluation": evaluation}, seed=42)  # fmt: skip
    return {"data": data, "evaluation": evaluation, "model": tmp_path / "model",
            "output": tmp_path / "out"}  # fmt: skip


def _run(ws: dict[str, Path], *extra: str) -> int:
    return cli.main(["fairness", "--data-dir", str(ws["data"]), "--model-dir", str(ws["model"]),
                     "--output-dir", str(ws["output"]), "--bootstrap", "40", *extra])  # fmt: skip


def test_fairness_cli_writes_reports_with_frozen_model(ws: dict[str, Path], capsys) -> None:
    model_hash = file_sha256(ws["model"] / "baseline.joblib")
    metadata = json.loads((ws["model"] / "metadata.json").read_text("utf-8"))
    assert _run(ws) == cli.EXIT_OK
    assert "não provam discriminação" in capsys.readouterr().out
    report = json.loads((ws["output"] / REPORT_FILE).read_text("utf-8"))
    assert report["config"]["threshold"] == metadata["threshold"]
    assert report["model_sha256"] == model_hash == file_sha256(ws["model"] / "baseline.joblib")
    assert report["input"] == "evaluation.csv" and report["rows"] == 800
    table = pd.read_csv(ws["output"] / GROUPS_FILE)
    assert set(table["attribute"]) == {"SEX", "AGE_BAND", "MARRIAGE", "EDUCATION"}
    assert (table.loc[table["suppressed"], "n"] == "<100").all()
    reported = table[~table["suppressed"]]
    assert reported[["default_rate", "ppr"]].notna().all().all()


def test_outputs_expose_no_ids(ws: dict[str, Path], capsys) -> None:
    assert _run(ws) == cli.EXIT_OK
    ids = set(pd.read_csv(ws["evaluation"])[ID_COLUMN].astype(float))
    texts = [(ws["output"] / name).read_text("utf-8") for name in (REPORT_FILE, GROUPS_FILE)]
    for text in [*texts, capsys.readouterr().out]:
        assert not _whole_numbers(text) & ids


def test_missing_partition_exit_2(ws: dict[str, Path], capsys) -> None:
    ws["evaluation"].unlink()
    assert _run(ws) == cli.EXIT_INPUT_ERROR
    assert "Erro de entrada" in capsys.readouterr().err
    assert not ws["output"].exists()


def test_contract_violation_exit_3(ws: dict[str, Path], capsys) -> None:
    frame = pd.read_csv(ws["evaluation"])
    frame.loc[0, "EDUCATION"] = 7
    frame.to_csv(ws["evaluation"], index=False)
    assert _run(ws) == cli.EXIT_CONTRACT_VIOLATION
    assert "bloqueada pelo contrato" in capsys.readouterr().err
    assert not ws["output"].exists()


def test_tampered_model_exit_4(ws: dict[str, Path], capsys) -> None:
    model = ws["model"] / "baseline.joblib"
    model.write_bytes(model.read_bytes() + b"x")
    assert _run(ws) == cli.EXIT_MODEL_ERROR
    assert "SHA-256" in capsys.readouterr().err
    assert not ws["output"].exists()


# Partição de avaliação real (6.003 linhas, seed 42, 1.000 reamostragens); docs/governance.md.
REAL_GROUPS = {  # (atributo, grupo): (n, ppr, tpr, fpr, roc_auc)
    ("SEX", "1"): (2331, 0.1266, 0.3755, 0.0504, 0.7753),
    ("AGE_BAND", "50+"): (555, 0.1297, 0.3556, 0.0571, 0.7243),
    ("EDUCATION", "3"): (1003, 0.1575, 0.3976, 0.0761, 0.7207),
}
REAL_DISPARITY = {  # (atributo, métrica): (maior, menor, diferença, IC baixo, IC alto)
    ("SEX", "ppr"): ("1", "2", 0.0146, -0.0022, 0.0313),
    ("EDUCATION", "ppr"): ("3", "1", 0.0821, 0.0575, 0.1037),
}


@requires_raw
def test_fairness_on_real_evaluation(tmp_path: Path) -> None:
    data = tmp_path / "data"
    prepare_datasets(RAW_PATH, data, seed=42)
    files = {name: data / PARTITION_PATHS[name] for name in ("train", "evaluation")}
    result = train_baseline(pd.read_csv(files["train"]), pd.read_csv(files["evaluation"]), 42)
    save_model(result, tmp_path / "model", files, seed=42)
    out = tmp_path / "out"
    assert cli.main(["fairness", "--data-dir", str(data), "--model-dir", str(tmp_path / "model"),
                     "--output-dir", str(out)]) == cli.EXIT_OK  # fmt: skip
    report = json.loads((out / REPORT_FILE).read_text("utf-8"))
    assert report["overall"]["roc_auc"] == 0.7587  # mesma ROC-AUC da avaliação congelada
    groups = {(g["attribute"], g["group"]): g for g in report["groups"]}
    for key, expected in REAL_GROUPS.items():
        g = groups[key]
        assert (g["n"], g["ppr"], g["tpr"], g["fpr"], g["roc_auc"]) == expected
    assert report["suppressed"]["EDUCATION"] == {"groups": 4, "records": 96}
    assert report["suppressed"]["MARRIAGE"] == {"groups": 2, "records": 86}
    disparities = {(d["attribute"], d["metric"]): d for d in report["disparities"]}
    for key, expected in REAL_DISPARITY.items():
        d = disparities[key]
        assert (d["high_group"], d["low_group"], d["difference"], d["difference_ci_low"],
                d["difference_ci_high"]) == expected  # fmt: skip
