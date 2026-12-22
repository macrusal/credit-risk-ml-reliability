"""Cadeia da Etapa 2 com dados sintéticos: simulate all -> monitor -> report -> sensitivity."""

import json
from pathlib import Path

import pandas as pd
import pytest

from credit_risk import main as cli
from credit_risk.data.loader import TARGET, file_sha256
from credit_risk.data.prepare import MANIFEST_NAME, PARTITION_PATHS, prepare_datasets
from credit_risk.modeling.train import MODEL_FILE, save_model, train_baseline
from credit_risk.monitoring.evidently_report import SUMMARY_FILE as EVIDENTLY_SUMMARY
from credit_risk.monitoring.sensitivity import CONFIG_FILE, RUNS_FILE
from credit_risk.monitoring.sensitivity import SUMMARY_FILE as SENSITIVITY_SUMMARY
from credit_risk.simulation.scenarios import SCENARIOS, scenario_paths
from tests.synthetic import synthetic_valid_frame

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_PATH = PROJECT_ROOT / "data" / "raw" / "default of credit card clients.xls"
requires_raw = pytest.mark.skipif(
    not RAW_PATH.is_file(), reason="dataset bruto ausente em data/raw"
)


def _learnable(n: int, seed: int) -> pd.DataFrame:
    df = synthetic_valid_frame(n=n, seed=seed)
    df[TARGET] = (df["PAY_0"] == 2).astype("int64")
    return df


@pytest.fixture
def ws(tmp_path: Path) -> dict[str, Path]:
    """Raiz de dados sintética com partições, manifesto da separação e modelo treinado."""
    root = tmp_path / "data"
    frames = {"train": _learnable(1_500, 0), "evaluation": _learnable(400, 1)}
    frames["production"] = _learnable(1_200, 2)
    for name, frame in frames.items():
        path = root / PARTITION_PATHS[name]
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(path, index=False, lineterminator="\n")
    production = root / PARTITION_PATHS["production"]
    (root / MANIFEST_NAME).write_text(
        json.dumps({"partitions": {"production": {"sha256": file_sha256(production)}}}), "utf-8"
    )
    files = {name: root / PARTITION_PATHS[name] for name in ("train", "evaluation")}
    result = train_baseline(frames["train"], frames["evaluation"], seed=42)
    save_model(result, tmp_path / "model", files, seed=42)
    return {
        "root": root,
        "production": production,
        "reference": files["train"],
        "model": tmp_path / "model",
        "simulation": tmp_path / "simulation",
        "reports": tmp_path / "reports",
    }


def _simulate_all(ws: dict[str, Path], rows: int = 500) -> int:
    return cli.main(
        ["simulate", "--scenario", "all", "--seed", "42", "--rows", str(rows),
         "--input", str(ws["production"]), "--split-manifest", str(ws["root"] / MANIFEST_NAME),
         "--output-dir", str(ws["simulation"])]
    )  # fmt: skip


def _sensitivity(ws: dict[str, Path], seeds: int = 3) -> int:
    return cli.main(
        ["sensitivity", "--seeds", str(seeds), "--rows", "500",
         "--input", str(ws["production"]), "--split-manifest", str(ws["root"] / MANIFEST_NAME),
         "--reference", str(ws["reference"]), "--model-dir", str(ws["model"]),
         "--output-dir", str(ws["reports"] / "sensitivity")]
    )  # fmt: skip


def test_etapa2_chain_exit_codes_and_outputs(ws: dict[str, Path]) -> None:
    assert _simulate_all(ws) == cli.EXIT_OK
    for scenario in SCENARIOS:
        assert all(path.is_file() for path in scenario_paths(ws["simulation"], scenario))
    common = ["--reference", str(ws["reference"]), "--simulation-dir", str(ws["simulation"]),
              "--output-dir", str(ws["reports"])]  # fmt: skip
    assert cli.main(["monitor", "--model-dir", str(ws["model"]), *common]) == cli.EXIT_OK
    assert cli.main(["report", *common]) == cli.EXIT_OK
    assert _sensitivity(ws) == cli.EXIT_OK
    summary = json.loads((ws["reports"] / "summary.json").read_text("utf-8"))
    assert [row["scenario"] for row in summary] == list(SCENARIOS)
    assert len(pd.read_csv(ws["reports"] / EVIDENTLY_SUMMARY)) == len(SCENARIOS)
    runs = pd.read_csv(ws["reports"] / "sensitivity" / RUNS_FILE)
    assert len(runs) == 3 * len(SCENARIOS)


def test_sensitivity_is_byte_reproducible(ws: dict[str, Path]) -> None:
    files = [
        ws["reports"] / "sensitivity" / name
        for name in (RUNS_FILE, SENSITIVITY_SUMMARY, CONFIG_FILE)
    ]
    assert _sensitivity(ws) == cli.EXIT_OK
    first = [file_sha256(path) for path in files]
    assert _sensitivity(ws) == cli.EXIT_OK
    assert [file_sha256(path) for path in files] == first


def test_sensitivity_rejects_other_source_exit_2(ws: dict[str, Path]) -> None:
    ws["production"] = ws["reference"]  # treino no lugar da produção registrada
    assert _sensitivity(ws) == cli.EXIT_INPUT_ERROR
    assert not (ws["reports"] / "sensitivity").exists()


def test_sensitivity_rejects_zero_seeds_exit_2(ws: dict[str, Path]) -> None:
    assert _sensitivity(ws, seeds=0) == cli.EXIT_INPUT_ERROR
    assert not (ws["reports"] / "sensitivity").exists()


def test_sensitivity_tampered_model_exit_4(ws: dict[str, Path]) -> None:
    model_file = ws["model"] / MODEL_FILE
    model_file.write_bytes(model_file.read_bytes() + b"x")
    assert _sensitivity(ws) == cli.EXIT_MODEL_ERROR
    assert not (ws["reports"] / "sensitivity").exists()


# Resumo real com seeds 1..20 e parâmetros congelados (docs/drift.md).
REAL_SENSITIVITY = {
    "control": (0.0, 0.0, 0.0, 0.0),
    "data_drift_light": (0.0, 0.0, 0.0, 0.0),
    "data_drift_strong": (1.0, 1.0, 1.0, 0.0),
    "concept_drift": (0.0, 0.0, 0.0, 0.25),
}


@requires_raw
def test_sensitivity_on_real_data(tmp_path: Path) -> None:
    root = tmp_path / "data"
    prepare_datasets(RAW_PATH, root, seed=42)
    files = {name: root / PARTITION_PATHS[name] for name in ("train", "evaluation")}
    result = train_baseline(pd.read_csv(files["train"]), pd.read_csv(files["evaluation"]), 42)
    save_model(result, tmp_path / "model", files, seed=42)
    output = tmp_path / "sensitivity"
    code = cli.main(
        ["sensitivity", "--input", str(root / PARTITION_PATHS["production"]),
         "--split-manifest", str(root / MANIFEST_NAME), "--reference", str(files["train"]),
         "--model-dir", str(tmp_path / "model"), "--output-dir", str(output)]
    )  # fmt: skip
    assert code == cli.EXIT_OK
    summary = pd.read_csv(output / SENSITIVITY_SUMMARY).set_index("scenario")
    columns = ["any_drift_rate", "LIMIT_BAL_detection_rate", "PAY_AMT1_detection_rate",
               "roc_auc_drop_rate"]  # fmt: skip
    for scenario, expected in REAL_SENSITIVITY.items():
        assert tuple(summary.loc[scenario, columns]) == expected
