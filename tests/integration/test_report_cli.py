import json
from pathlib import Path

import pandas as pd
import pytest

from credit_risk import main as cli
from credit_risk.data.loader import file_sha256
from credit_risk.data.prepare import PARTITION_PATHS, prepare_datasets
from credit_risk.monitoring.evidently_report import HTML_FILE, SUMMARY_FILE
from credit_risk.simulation.scenarios import (
    CONTROL,
    DATA_DRIFT_STRONG,
    SCENARIOS,
    scenario_paths,
    write_scenario,
)
from tests.synthetic import synthetic_valid_frame

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_PATH = PROJECT_ROOT / "data" / "raw" / "default of credit card clients.xls"
requires_raw = pytest.mark.skipif(
    not RAW_PATH.is_file(), reason="dataset bruto ausente em data/raw"
)


def _workspace(tmp_path: Path, raw: bool = False) -> dict[str, Path]:
    root = tmp_path / "data"
    if raw:
        prepare_datasets(RAW_PATH, root, seed=42)
        reference = root / PARTITION_PATHS["train"]
        production = root / PARTITION_PATHS["production"]
        source, rows = pd.read_csv(production), 3_000
    else:
        reference = tmp_path / "train.csv"
        synthetic_valid_frame(n=1_500, seed=0).to_csv(reference, index=False)
        production = root / PARTITION_PATHS["production"]
        production.parent.mkdir(parents=True)
        source, rows = synthetic_valid_frame(n=1_200, seed=2), 500
        source.to_csv(production, index=False, lineterminator="\n")
        manifest = {"partitions": {"production": {"sha256": file_sha256(production)}}}
        (root / "split_manifest.json").write_text(json.dumps(manifest), "utf-8")
    simulation = tmp_path / "simulation"
    for scenario in SCENARIOS:
        write_scenario(
            production, source, simulation, root / "split_manifest.json", 42, rows, scenario
        )
    return {"reference": reference, "simulation": simulation, "output": tmp_path / "reports"}


def _report(ws: dict[str, Path], *extra: str) -> int:
    return cli.main(
        [
            "report",
            "--reference",
            str(ws["reference"]),
            "--simulation-dir",
            str(ws["simulation"]),
            "--output-dir",
            str(ws["output"]),
            *extra,
        ]
    )


def test_report_cli_exit_0(tmp_path: Path, capsys) -> None:
    ws = _workspace(tmp_path)
    assert _report(ws, "--scenarios", CONTROL, DATA_DRIFT_STRONG) == cli.EXIT_OK
    assert "Evidently PSI >= 0.1" in capsys.readouterr().out
    for scenario in (CONTROL, DATA_DRIFT_STRONG):
        assert (ws["output"] / scenario / HTML_FILE).is_file()
    summary = pd.read_csv(ws["output"] / SUMMARY_FILE)
    assert summary["scenario"].tolist() == [CONTROL, DATA_DRIFT_STRONG]


def test_report_cli_tampered_batch_exit_2(tmp_path: Path) -> None:
    ws = _workspace(tmp_path)
    csv_path = scenario_paths(ws["simulation"], CONTROL)[0]
    csv_path.write_text(csv_path.read_text("utf-8") + "\n", "utf-8")
    assert _report(ws) == cli.EXIT_INPUT_ERROR
    assert not ws["output"].exists()


def test_report_cli_missing_reference_exit_2(tmp_path: Path) -> None:
    ws = _workspace(tmp_path)
    ws["reference"].unlink()
    assert _report(ws) == cli.EXIT_INPUT_ERROR
    assert not ws["output"].exists()


def test_report_cli_invalid_batch_exit_3(tmp_path: Path) -> None:
    ws = _workspace(tmp_path)
    csv_path, manifest_file = scenario_paths(ws["simulation"], DATA_DRIFT_STRONG)
    batch = pd.read_csv(csv_path)
    batch.loc[0, "LIMIT_BAL"] = -1
    batch.to_csv(csv_path, index=False)
    manifest = json.loads(manifest_file.read_text("utf-8"))
    manifest["output"]["sha256"] = file_sha256(csv_path)
    manifest_file.write_text(json.dumps(manifest), "utf-8")
    assert _report(ws) == cli.EXIT_CONTRACT_VIOLATION
    assert not ws["output"].exists()


# Features com PSI do Evidently >= 0,10 nos lotes reais (seed 42); ver docs/drift.md.
REAL_EVIDENTLY_DRIFT = {
    "control": "",
    "data_drift_light": "",
    "data_drift_strong": "LIMIT_BAL",
    "concept_drift": "",
}


@requires_raw
def test_report_on_real_scenarios(tmp_path: Path) -> None:
    ws = _workspace(tmp_path, raw=True)
    assert _report(ws) == cli.EXIT_OK
    summary = pd.read_csv(ws["output"] / SUMMARY_FILE, keep_default_na=False)
    assert dict(zip(summary["scenario"], summary["drift_features"], strict=True)) == (
        REAL_EVIDENTLY_DRIFT
    )
