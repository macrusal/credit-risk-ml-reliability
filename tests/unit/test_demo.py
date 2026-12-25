from pathlib import Path

import pytest

from credit_risk.monitoring.demo import (
    DEMO_BATCHES,
    INVALID,
    backend_row,
    batch_paths,
    check_inputs,
    new_demo_id,
)
from credit_risk.monitoring.scenario_report import MonitoringInputError


def test_demo_batches_cover_normal_degraded_and_invalid() -> None:
    expected = {b.role: (b.expected_pipeline_status, b.expected_exit) for b in DEMO_BATCHES}
    assert expected == {
        "normal": ("succeeded", 0), "baixa_intensidade": ("succeeded", 0),
        "data_drift": ("succeeded", 0), "concept_drift": ("succeeded", 0),
        "invalido": ("rejected", 3),
    }  # fmt: skip


def test_batch_paths_and_missing_inputs(tmp_path: Path) -> None:
    paths = batch_paths(tmp_path / "sim", tmp_path / "invalid.csv")
    assert paths["invalido"] == tmp_path / "invalid.csv"
    assert paths["normal"] == tmp_path / "sim" / "control.csv"
    with pytest.raises(MonitoringInputError, match="ausentes"):
        check_inputs(paths)


def test_row_without_run_never_matches() -> None:
    batch = next(b for b in DEMO_BATCHES if b.scenario == INVALID)
    row = backend_row(None, batch, None, 3)  # type: ignore[arg-type]
    assert row["matches_expected"] is False and row["mlflow_status"] is None


def test_demo_id_format() -> None:
    assert new_demo_id().startswith("demo-") and new_demo_id().endswith("Z")
