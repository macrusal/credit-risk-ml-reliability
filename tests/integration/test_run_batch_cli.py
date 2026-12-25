import json
import socket
from pathlib import Path

import pandas as pd
import pytest
from mlflow.tracking import MlflowClient

from credit_risk import main as cli
from credit_risk.data.loader import ID_COLUMN, TARGET, file_sha256
from credit_risk.data.prepare import MANIFEST_NAME, PARTITION_PATHS, prepare_datasets
from credit_risk.modeling.train import MODEL_FILE, save_model, train_baseline
from credit_risk.monitoring import observability, tracking
from credit_risk.simulation.invalid_batch import write_invalid_batch
from credit_risk.simulation.scenarios import CONTROL, SCENARIOS, scenario_paths, write_scenario
from tests.synthetic import synthetic_valid_frame

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_PATH = PROJECT_ROOT / "data" / "raw" / "default of credit card clients.xls"
requires_raw = pytest.mark.skipif(
    not RAW_PATH.is_file(), reason="dataset bruto ausente em data/raw"
)
ID_OFFSET = 9_870_000  # IDs de 7 dígitos: não cabem nas 6 casas decimais das durações
STAGE_METRICS = {
    "ingestion": {"rows_in", "columns_in"},
    "validation": {"rows_validated", "rows_rejected", "violated_rules", "violation_count"},
    "inference": {"rows_scored"},
    "drift": {"rows_reference", "features_evaluated"},
    "performance": {"rows_labeled"},
}
BASE_KEYS = {"ts", "level", "logger", "message", "batch_id", "run_id", "stage"}


def _learnable(n: int, seed: int) -> pd.DataFrame:
    df = synthetic_valid_frame(n=n, seed=seed)
    df[TARGET] = (df["PAY_0"] == 2).astype("int64")
    return df


def _metrics_for(*stages: str) -> set[str]:
    keys = {"total_duration_seconds"}
    for stage in stages:
        keys |= STAGE_METRICS[stage] | {f"{stage}_duration_seconds"}
    return keys


@pytest.fixture
def ws(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Path]:
    for name in tracking.URI_ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(tracking, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(cli, "PROJECT_ROOT", tmp_path)
    monkeypatch.chdir(tmp_path)
    root = tmp_path / "data"
    production = root / PARTITION_PATHS["production"]
    production.parent.mkdir(parents=True)
    source = _learnable(1_200, 2)
    source[ID_COLUMN] += ID_OFFSET
    source.to_csv(production, index=False, lineterminator="\n")
    manifest = {"partitions": {"production": {"sha256": file_sha256(production)}}}
    (root / MANIFEST_NAME).write_text(json.dumps(manifest), "utf-8")
    simulation = root / "simulation"
    write_scenario(production, source, simulation, root / MANIFEST_NAME, 42, 500, CONTROL)
    reference = root / PARTITION_PATHS["train"]
    reference.parent.mkdir(parents=True)
    _learnable(1_500, 0).to_csv(reference, index=False, lineterminator="\n")
    files = {"train": reference, "evaluation": tmp_path / "evaluation.csv"}
    _learnable(400, 1).to_csv(files["evaluation"], index=False)
    result = train_baseline(_learnable(1_500, 0), _learnable(400, 1), seed=42)
    save_model(result, tmp_path / "model", files, seed=42)
    return {"root": tmp_path, "simulation": simulation, "production": production,
            "reference": reference, "model": tmp_path / "model",
            "log": tmp_path / "logs" / "pipeline.jsonl"}  # fmt: skip


def _run(ws: dict[str, Path], *source: str) -> int:
    return cli.main(
        ["run-batch", *(source or ("--scenario", CONTROL)),
         "--simulation-dir", str(ws["simulation"]), "--reference", str(ws["reference"]),
         "--model-dir", str(ws["model"])]
    )  # fmt: skip


def _client(ws: dict[str, Path]) -> MlflowClient:
    return tracking.client(tracking.resolve_tracking(ws["root"]))


def _runs(ws: dict[str, Path]) -> list:
    mlflow = _client(ws)
    experiment = mlflow.get_experiment_by_name(tracking.EXPERIMENT)
    return mlflow.search_runs([experiment.experiment_id], order_by=["attributes.start_time ASC"])


def _lines(ws: dict[str, Path]) -> list[dict]:
    return [json.loads(line) for line in ws["log"].read_text("utf-8").splitlines()]


def _stage_tags(run) -> dict[str, str]:
    return {s: run.data.tags[f"stage_{s}_status"] for s in observability.STAGES}


def test_valid_batch_exit_0_with_all_stages_correlated(ws: dict[str, Path]) -> None:
    assert _run(ws) == cli.EXIT_OK
    (run,) = _runs(ws)
    assert run.info.status == "FINISHED"
    assert set(_stage_tags(run).values()) == {"succeeded"}
    assert set(run.data.metrics) == _metrics_for(*observability.STAGES)
    assert run.data.metrics["rows_in"] == run.data.metrics["rows_scored"] == 500
    tags = run.data.tags
    assert (tags["pipeline_status"], tags["failure_stage"], tags["kind"]) == (
        "succeeded",
        "",
        "batch",
    )
    assert (tags["scenario"], tags["period"], tags["label_source"]) == (CONTROL, "M1", "observado")
    csv_path = scenario_paths(ws["simulation"], CONTROL)[0]
    assert tags["batch_id"] == f"{CONTROL}-{file_sha256(csv_path)[:12]}"
    lines = _lines(ws)
    assert {(line["batch_id"], line["run_id"]) for line in lines} == {
        (tags["batch_id"], run.info.run_id)
    }
    events = [line.get("event") for line in lines if line.get("event")]
    assert events[0] == "run_started" and events[-1] == "run_finished"
    assert events.count("stage_finished") == len(observability.STAGES)


def test_logs_and_tags_have_no_ids_or_unlisted_fields(ws: dict[str, Path]) -> None:
    assert _run(ws) == cli.EXIT_OK
    text = ws["log"].read_text("utf-8")
    ids = pd.read_csv(scenario_paths(ws["simulation"], CONTROL)[0])[ID_COLUMN]
    assert not [value for value in ids.astype(str) if value in text]
    for line in _lines(ws):
        assert set(line) <= BASE_KEYS | set(observability.LOG_FIELDS)
    (run,) = _runs(ws)
    assert not [value for value in ids.astype(str) if value in json.dumps(run.data.tags)]


def test_same_batch_keeps_batch_id_with_new_run_id(ws: dict[str, Path]) -> None:
    assert _run(ws) == _run(ws) == cli.EXIT_OK
    first, second = _runs(ws)
    assert first.data.tags["batch_id"] == second.data.tags["batch_id"]
    assert first.info.run_id != second.info.run_id


def test_batch_without_labels_skips_performance(ws: dict[str, Path]) -> None:
    unlabeled = ws["root"] / "unlabeled.csv"
    pd.read_csv(ws["production"]).drop(columns=[TARGET]).head(300).to_csv(unlabeled, index=False)
    manifest = {"output": {"sha256": file_sha256(unlabeled)}}
    (ws["root"] / "unlabeled_manifest.json").write_text(json.dumps(manifest), "utf-8")
    assert _run(ws, "--input", str(unlabeled)) == cli.EXIT_OK
    (run,) = _runs(ws)
    assert run.data.tags["stage_performance_status"] == "skipped"
    assert set(run.data.metrics) == _metrics_for("ingestion", "validation", "inference", "drift")
    (skipped,) = [line for line in _lines(ws) if line.get("stage") == "performance"]
    assert skipped["reason"] == observability.NO_LABELS


def test_invalid_batch_exit_3_rejected_without_later_metrics(ws: dict[str, Path]) -> None:
    invalid = ws["root"] / "invalid.csv"
    write_invalid_batch(ws["production"], pd.read_csv(ws["production"]), invalid, seed=42)
    assert _run(ws, "--input", str(invalid)) == cli.EXIT_CONTRACT_VIOLATION
    (run,) = _runs(ws)
    assert run.info.status == "FAILED"
    tags = run.data.tags
    assert (tags["pipeline_status"], tags["failure_stage"], tags["error_class"]) == (
        "rejected", "validation", "ContractViolationError",
    )  # fmt: skip
    assert _stage_tags(run) == {"ingestion": "succeeded", "validation": "failed",
                                "inference": "not_run", "drift": "not_run",
                                "performance": "not_run"}  # fmt: skip
    assert set(run.data.metrics) == _metrics_for("ingestion", "validation")
    assert run.data.metrics["rows_rejected"] == run.data.metrics["rows_in"] == 200
    assert run.data.metrics["violated_rules"] > 0


def test_tampered_batch_exit_2_at_ingestion(ws: dict[str, Path]) -> None:
    csv_path = scenario_paths(ws["simulation"], CONTROL)[0]
    csv_path.write_text(csv_path.read_text("utf-8") + "\n", "utf-8")
    assert _run(ws) == cli.EXIT_INPUT_ERROR
    (run,) = _runs(ws)
    assert (run.info.status, run.data.tags["failure_stage"]) == ("FAILED", "ingestion")
    assert set(run.data.metrics) == {"ingestion_duration_seconds", "total_duration_seconds"}


def test_missing_manifest_exit_2_at_ingestion(ws: dict[str, Path]) -> None:
    scenario_paths(ws["simulation"], CONTROL)[1].unlink()
    assert _run(ws) == cli.EXIT_INPUT_ERROR
    (run,) = _runs(ws)
    assert run.data.tags["error_class"] == "MonitoringInputError"


def test_tampered_model_exit_4_at_inference(ws: dict[str, Path]) -> None:
    model_file = ws["model"] / MODEL_FILE
    model_file.write_bytes(model_file.read_bytes() + b"x")
    assert _run(ws) == cli.EXIT_MODEL_ERROR
    (run,) = _runs(ws)
    assert run.data.tags["failure_stage"] == "inference"
    assert _stage_tags(run)["drift"] == "not_run"
    assert set(run.data.metrics) == _metrics_for("ingestion", "validation") | {
        "inference_duration_seconds"
    }


def test_missing_reference_exit_2_at_drift(ws: dict[str, Path]) -> None:
    ws["reference"].unlink()
    assert _run(ws) == cli.EXIT_INPUT_ERROR
    (run,) = _runs(ws)
    assert run.data.tags["failure_stage"] == "drift"
    assert "rows_scored" in run.data.metrics and "rows_labeled" not in run.data.metrics


def test_unexpected_error_closes_run_as_failed(
    ws: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(*args: object) -> None:
        raise RuntimeError("erro inesperado")

    monkeypatch.setattr(observability, "drift_table", broken)
    with pytest.raises(RuntimeError):
        _run(ws)
    (run,) = _runs(ws)
    assert (run.info.status, run.data.tags["pipeline_status"]) == ("FAILED", "failed")
    assert run.data.tags["error_class"] == "RuntimeError"


def test_tracking_failure_exit_5_and_logged(
    ws: dict[str, Path], monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    def broken(*args: object, **kwargs: object) -> None:
        raise OSError("backend indisponível")

    monkeypatch.setattr(MlflowClient, "log_batch", broken)
    assert _run(ws) == observability.EXIT_TRACKING
    assert "sem tracking completo" in capsys.readouterr().err
    lines = _lines(ws)
    failures = [line for line in lines if line["message"] == "tracking=falhou"]
    assert len(failures) == 1 and failures[0]["error_class"] == "OSError"
    assert lines[-1]["tracking_status"] == "failed" and lines[-1]["pipeline_status"] == "succeeded"
    assert sum(line.get("status") == "succeeded" for line in lines) == len(observability.STAGES)


def test_pipeline_exit_code_wins_over_tracking_failure(
    ws: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(MlflowClient, "log_batch", lambda *a, **k: (_ for _ in ()).throw(OSError()))
    ws["reference"].unlink()
    assert _run(ws) == cli.EXIT_INPUT_ERROR


def test_remote_tracking_uri_exit_2_before_pipeline(
    ws: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "https://tracking.example.com")
    assert _run(ws) == cli.EXIT_INPUT_ERROR
    assert not (ws["root"] / "mlruns").exists() and not ws["log"].exists()


def test_run_batch_opens_no_network_connection(
    ws: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    attempts: list[object] = []

    def blocked(self: socket.socket, address: object) -> None:
        attempts.append(address)
        raise OSError("rede bloqueada no teste")

    monkeypatch.setattr(socket.socket, "connect", blocked)
    monkeypatch.setattr(socket.socket, "connect_ex", blocked)
    assert _run(ws) == cli.EXIT_OK
    assert attempts == []


# Volumes reais por lote (seed 42); durações dependem da máquina e não são fixadas.
REAL_VOLUMES = {scenario: (3_000, 3_000, "FINISHED") for scenario in SCENARIOS}


@requires_raw
def test_run_batch_on_real_batches(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for name in tracking.URI_ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(tracking, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(cli, "PROJECT_ROOT", tmp_path)
    monkeypatch.chdir(tmp_path)
    root = tmp_path / "data"
    prepare_datasets(RAW_PATH, root, seed=42)
    files = {name: root / PARTITION_PATHS[name] for name in ("train", "evaluation")}
    result = train_baseline(pd.read_csv(files["train"]), pd.read_csv(files["evaluation"]), 42)
    save_model(result, tmp_path / "model", files, seed=42)
    production = root / PARTITION_PATHS["production"]
    source = pd.read_csv(production)
    common = ["--reference", str(files["train"]), "--model-dir", str(tmp_path / "model"),
              "--simulation-dir", str(root / "simulation")]  # fmt: skip
    for scenario in SCENARIOS:
        write_scenario(production, source, root / "simulation", root / MANIFEST_NAME, 42, 3_000,
                       scenario)  # fmt: skip
        assert cli.main(["run-batch", "--scenario", scenario, *common]) == cli.EXIT_OK
    invalid = root / "production" / "invalid.csv"
    write_invalid_batch(production, source, invalid, seed=42)
    code = cli.main(["run-batch", "--input", str(invalid), *common])
    assert code == cli.EXIT_CONTRACT_VIOLATION
    mlflow = tracking.client(tracking.resolve_tracking(tmp_path))
    experiment = mlflow.get_experiment_by_name(tracking.EXPERIMENT)
    runs = {r.data.tags["batch_name"]: r for r in mlflow.search_runs([experiment.experiment_id])}
    for scenario, (rows_in, rows_scored, status) in REAL_VOLUMES.items():
        run = runs[scenario]
        assert (run.data.metrics["rows_in"], run.data.metrics["rows_scored"]) == (
            rows_in,
            rows_scored,
        )
        assert run.info.status == status
    rejected = runs["invalid"]
    assert rejected.info.status == "FAILED"
    assert {k: rejected.data.metrics[k] for k in ("rows_in", "rows_rejected", "violated_rules",
                                                  "violation_count")} == {
        "rows_in": 200, "rows_rejected": 200, "violated_rules": 6, "violation_count": 25,
    }  # fmt: skip
    assert runs["concept_drift"].data.tags["label_source"] == "sintético"
