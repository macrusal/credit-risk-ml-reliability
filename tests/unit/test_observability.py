import json
import logging
from pathlib import Path

import pytest

from credit_risk.monitoring.observability import (
    FAILED,
    LOG_FIELDS,
    SUCCEEDED,
    JsonlHandler,
    _context,
    _Pipeline,
    _set_context,
    batch_identity,
    default_manifest,
)


class _NullTracker:
    def __init__(self) -> None:
        self.calls: list[tuple[dict, dict]] = []

    def log(self, metrics: dict | None = None, tags: dict | None = None) -> None:
        self.calls.append((metrics or {}, tags or {}))


@pytest.fixture
def jsonl(tmp_path: Path):
    path = tmp_path / "logs" / "pipeline.jsonl"
    handler = JsonlHandler(path)
    log = logging.getLogger("credit_risk.test_observability")
    log.addHandler(handler)
    log.setLevel(logging.INFO)
    token = _context.set(None)
    yield log, path
    _context.reset(token)
    log.removeHandler(handler)


def _lines(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text("utf-8").splitlines()]


def test_jsonl_keeps_only_allowed_fields_and_context(jsonl) -> None:
    log, path = jsonl
    _set_context(batch_id="lote-abc", run_id="r1", stage="validation")
    log.info("evento", extra={"fields": {"rows_in": 10, "ID": 123456, "LIMIT_BAL": 50_000}})
    (line,) = _lines(path)
    assert set(line) == {
        "ts",
        "level",
        "logger",
        "message",
        "batch_id",
        "run_id",
        "stage",
        "rows_in",
    }
    assert (line["batch_id"], line["run_id"], line["stage"], line["rows_in"]) == (
        "lote-abc",
        "r1",
        "validation",
        10,
    )
    assert "123456" not in path.read_text("utf-8")


def test_log_fields_have_no_dataset_columns() -> None:
    assert not {"ID", "LIMIT_BAL", "SEX", "AGE", "MARRIAGE", "EDUCATION"} & set(LOG_FIELDS)


def test_batch_identity_is_content_derived(tmp_path: Path) -> None:
    path = tmp_path / "lote.csv"
    path.write_text("a\n1\n", "utf-8")
    first = batch_identity(path)
    assert first == batch_identity(path)
    assert first[0].startswith("lote-") and len(first[0]) == len("lote-") + 12
    path.write_text("a\n2\n", "utf-8")
    assert batch_identity(path)[0] != first[0]
    assert batch_identity(tmp_path / "x.csv") == ("x-ausente", None)


def test_default_manifest_follows_project_convention() -> None:
    assert default_manifest(Path("data/simulation/control.csv")) == Path(
        "data/simulation/control_manifest.json"
    )


def test_stage_records_success_and_failure_with_duration(jsonl) -> None:
    tracker = _NullTracker()
    pipeline = _Pipeline(tracker)
    with pipeline.stage("ingestion") as record:
        record.metrics["rows_in"] = 5
    with pytest.raises(ValueError), pipeline.stage("validation"):
        raise ValueError("falha")
    ingestion, validation = pipeline.stages["ingestion"], pipeline.stages["validation"]
    assert ingestion.status == SUCCEEDED and ingestion.duration_seconds >= 0
    assert (validation.status, validation.error_class) == (FAILED, "ValueError")
    assert tracker.calls[0][0]["rows_in"] == 5
    assert "ingestion_duration_seconds" in tracker.calls[0][0]
    assert tracker.calls[1][1] == {"stage_validation_status": FAILED}
    assert pipeline.stages["inference"].status == "not_run"


def test_skipped_stage_has_reason_and_no_metrics(jsonl) -> None:
    tracker = _NullTracker()
    pipeline = _Pipeline(tracker)
    pipeline.skip("performance", "sem rótulos")
    assert pipeline.stages["performance"].reason == "sem rótulos"
    assert tracker.calls == [({}, {"stage_performance_status": "skipped"})]
