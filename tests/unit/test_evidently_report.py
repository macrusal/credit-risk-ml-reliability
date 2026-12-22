import json
import os
import re
import sys
from pathlib import Path

import pandas as pd
import pytest

from credit_risk.data.loader import TARGET, file_sha256
from credit_risk.monitoring.evidently_report import (
    FEATURES,
    HTML_FILE,
    JSON_FILE,
    SUMMARY_FILE,
    TABLE_FILE,
    THRESHOLD,
    build_report,
    drift_rows,
    drifted_share,
    report_scenarios,
)
from credit_risk.monitoring.scenario_report import MonitoringInputError
from credit_risk.simulation.scenarios import CONTROL, scenario_paths
from credit_risk.validation.contracts import ContractViolationError
from tests.synthetic import synthetic_valid_frame


@pytest.fixture(scope="module")
def reference() -> pd.DataFrame:
    return synthetic_valid_frame(n=2_000, seed=1)


@pytest.fixture(scope="module")
def shifted() -> pd.DataFrame:
    batch = synthetic_valid_frame(n=600, seed=2)
    batch["LIMIT_BAL"] = batch["LIMIT_BAL"] // 4 + 10_000
    return batch


def test_drift_rows_cover_all_features_with_psi_threshold(
    reference: pd.DataFrame, shifted: pd.DataFrame
) -> None:
    table = drift_rows(build_report(reference, shifted).dict())
    assert table["feature"].tolist() == FEATURES
    assert (table["method"] == "psi").all()
    assert (table["threshold"] == THRESHOLD).all()
    assert table["drift"].tolist() == (table["value"] >= table["threshold"]).tolist()


def test_shifted_feature_is_flagged(reference: pd.DataFrame, shifted: pd.DataFrame) -> None:
    data = build_report(reference, shifted).dict()
    table = drift_rows(data)
    assert table.loc[table["drift"], "feature"].tolist() == ["LIMIT_BAL"]
    assert drifted_share(data) == {"count": 1, "share": round(1 / len(FEATURES), 4)}


def test_same_distribution_is_not_flagged(reference: pd.DataFrame) -> None:
    table = drift_rows(build_report(reference, synthetic_valid_frame(n=600, seed=3)).dict())
    assert not table["drift"].any()


def test_snapshot_json_is_deterministic(reference: pd.DataFrame, shifted: pd.DataFrame) -> None:
    first = json.dumps(build_report(reference, shifted).dict(), sort_keys=True)
    assert json.dumps(build_report(reference, shifted).dict(), sort_keys=True) == first


def test_telemetry_is_disabled_and_not_loaded(
    reference: pd.DataFrame, shifted: pd.DataFrame
) -> None:
    build_report(reference, shifted).dict()
    assert os.environ.get("DO_NOT_TRACK") == "1"
    assert "evidently.telemetry" not in sys.modules


@pytest.fixture
def workspace(tmp_path: Path, reference: pd.DataFrame, shifted: pd.DataFrame) -> dict[str, Path]:
    reference_path = tmp_path / "train.csv"
    reference.to_csv(reference_path, index=False, lineterminator="\n")
    simulation = tmp_path / "simulation"
    simulation.mkdir()
    csv_path, manifest_file = scenario_paths(simulation, CONTROL)
    shifted.to_csv(csv_path, index=False, lineterminator="\n")
    manifest = {"period": "M1", "output": {"sha256": file_sha256(csv_path)}}
    manifest_file.write_text(json.dumps(manifest), "utf-8")
    return {"reference": reference_path, "simulation": simulation, "output": tmp_path / "out"}


def _run(ws: dict[str, Path]) -> list[dict]:
    return report_scenarios([CONTROL], ws["reference"], ws["simulation"], ws["output"])


def test_report_writes_html_json_and_tables(workspace: dict[str, Path]) -> None:
    summary = _run(workspace)
    assert summary[0]["drift_features"] == "LIMIT_BAL"
    scenario_dir = workspace["output"] / CONTROL
    html = (scenario_dir / HTML_FILE).read_text("utf-8")
    assert all(feature in html for feature in FEATURES)
    assert not re.search(r"<script[^>]+src=", html)
    assert json.loads((scenario_dir / JSON_FILE).read_text("utf-8"))["metrics"]
    assert len(pd.read_csv(scenario_dir / TABLE_FILE)) == len(FEATURES)
    assert (workspace["output"] / SUMMARY_FILE).is_file()
    assert not list(workspace["output"].rglob("*.tmp"))


def test_report_structured_outputs_are_byte_reproducible(workspace: dict[str, Path]) -> None:
    _run(workspace)
    paths = [
        workspace["output"] / CONTROL / JSON_FILE,
        workspace["output"] / CONTROL / TABLE_FILE,
        workspace["output"] / SUMMARY_FILE,
    ]
    first = [file_sha256(path) for path in paths]
    _run(workspace)
    assert [file_sha256(path) for path in paths] == first


def test_report_rejects_tampered_batch(workspace: dict[str, Path]) -> None:
    csv_path = scenario_paths(workspace["simulation"], CONTROL)[0]
    csv_path.write_text(csv_path.read_text("utf-8") + "\n", "utf-8")
    with pytest.raises(MonitoringInputError):
        _run(workspace)
    assert not workspace["output"].exists()


def test_report_rejects_invalid_batch(workspace: dict[str, Path]) -> None:
    csv_path, manifest_file = scenario_paths(workspace["simulation"], CONTROL)
    batch = pd.read_csv(csv_path)
    batch.loc[0, "PAY_0"] = 42
    assert TARGET in batch.columns
    batch.to_csv(csv_path, index=False)
    manifest_file.write_text(json.dumps({"output": {"sha256": file_sha256(csv_path)}}), "utf-8")
    with pytest.raises(ContractViolationError):
        _run(workspace)
    assert not workspace["output"].exists()
