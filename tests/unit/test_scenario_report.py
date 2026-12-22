import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from credit_risk.data.loader import TARGET, file_sha256
from credit_risk.monitoring.scenario_report import (
    MonitoringInputError,
    load_scenario,
    segment_metrics,
)
from credit_risk.simulation.scenarios import CONTROL, SEGMENT_RULE, scenario_paths
from tests.synthetic import synthetic_valid_frame


def _segment_frame() -> pd.DataFrame:
    df = synthetic_valid_frame(n=4, seed=0)
    df["LIMIT_BAL"] = 10_000
    df["BILL_AMT1"] = [9_000, 9_000, 1_000, 9_000]
    df["PAY_0"] = [0, -1, 0, 2]  # segmento: linhas 0 e 1
    df[TARGET] = [1, 0, 1, 1]
    return df


def test_segment_metrics_use_only_segment_rows() -> None:
    result = segment_metrics(_segment_frame(), np.array([0.8, 0.2, 0.9, 0.9]), threshold=0.5)
    assert result == {
        "rule": SEGMENT_RULE,
        "rows": 2,
        "mean_score": 0.5,
        "default_rate": 0.5,
        "predicted_default_rate": 0.5,
        "precision": 1.0,
        "recall": 1.0,
    }


def test_segment_metrics_empty_segment() -> None:
    df = _segment_frame()
    df["PAY_0"] = 2
    assert segment_metrics(df, np.full(4, 0.5), threshold=0.5) == {"rule": SEGMENT_RULE, "rows": 0}


def _write_scenario_files(directory: Path) -> Path:
    directory.mkdir(parents=True)
    csv_path, manifest_file = scenario_paths(directory, CONTROL)
    synthetic_valid_frame(n=20, seed=0).to_csv(csv_path, index=False)
    manifest_file.write_text(json.dumps({"output": {"sha256": file_sha256(csv_path)}}), "utf-8")
    return csv_path


def test_load_scenario_accepts_registered_batch(tmp_path: Path) -> None:
    _write_scenario_files(tmp_path / "sim")
    batch, manifest = load_scenario(tmp_path / "sim", CONTROL)
    assert len(batch) == 20
    assert "output" in manifest


def test_load_scenario_rejects_tampered_batch(tmp_path: Path) -> None:
    csv_path = _write_scenario_files(tmp_path / "sim")
    csv_path.write_text(csv_path.read_text("utf-8") + "\n", "utf-8")
    with pytest.raises(MonitoringInputError, match="diferente do registrado"):
        load_scenario(tmp_path / "sim", CONTROL)


@pytest.mark.parametrize("broken", ["sem_manifesto", "manifesto_ilegivel", "sem_lote"])
def test_load_scenario_rejects_missing_files(tmp_path: Path, broken: str) -> None:
    csv_path = _write_scenario_files(tmp_path / "sim")
    manifest_file = scenario_paths(tmp_path / "sim", CONTROL)[1]
    if broken == "sem_manifesto":
        manifest_file.unlink()
    elif broken == "manifesto_ilegivel":
        manifest_file.write_text("{", "utf-8")
    else:
        csv_path.unlink()
    with pytest.raises(MonitoringInputError):
        load_scenario(tmp_path / "sim", CONTROL)
