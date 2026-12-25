import json
import re
import socket
from pathlib import Path

import pandas as pd
import pytest
from mlflow.tracking import MlflowClient

from credit_risk import main as cli
from credit_risk.data.loader import ID_COLUMN, TARGET, file_sha256
from credit_risk.data.prepare import MANIFEST_NAME, PARTITION_PATHS, prepare_datasets
from credit_risk.modeling.train import MODEL_FILE, save_model, train_baseline
from credit_risk.monitoring import health, observability, tracking
from credit_risk.monitoring.evidently_report import FEATURES
from credit_risk.simulation.invalid_batch import write_invalid_batch
from credit_risk.simulation.scenarios import CONTROL, SCENARIOS, scenario_paths, write_scenario
from tests.synthetic import synthetic_valid_frame

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_PATH = PROJECT_ROOT / "data" / "raw" / "default of credit card clients.xls"
requires_raw = pytest.mark.skipif(
    not RAW_PATH.is_file(), reason="dataset bruto ausente em data/raw"
)
ID_OFFSET = 9_870_000  # IDs de 7 dígitos: não cabem nas 6 casas decimais das durações
OPERATIONAL = {
    "ingestion": {"rows_in", "columns_in"},
    "validation": {"rows_validated", "rows_rejected", "violated_rules", "violation_count"},
    "inference": {"rows_scored", "predicted_default_rate", "mean_score"},
    "drift": {"rows_reference", "features_evaluated", "features_with_drift",
              "features_ks_reject", "max_psi"}
    | {f"{kind}_{feature}" for kind in ("psi", "drift") for feature in FEATURES},
    "performance": {"rows_labeled", "roc_auc", "average_precision", "precision", "recall", "f1",
                    "default_rate", "delta_roc_auc", "roc_auc_drop_indicator"},
    "report": {"artifacts_logged"},
}  # fmt: skip
ALWAYS = {
    "total_duration_seconds", "cpu_seconds", "max_rss_mb", "health_artifacts_writable",
    "health_disk_free_gb", "health_backend_latency_seconds", "alerts_info", "alerts_warning",
    "alerts_critical", "alert_max_level", "report_duration_seconds", "artifacts_logged",
}  # fmt: skip
BASE_ARTIFACTS = {"run_summary.json", "alerts.json", "logs/pipeline.jsonl"}
BASE_KEYS = {"ts", "level", "logger", "message", "batch_id", "run_id", "stage"}


def _leaked_ids(ids: pd.Series, *texts: str) -> set[float]:
    """IDs que aparecem como número completo (não como trecho de um decimal longo)."""
    numbers = {float(n) for text in texts for n in re.findall(r"\d+(?:\.\d+)?", text)}
    return numbers & set(ids.astype(float))


def test_leak_detector_finds_whole_ids_only() -> None:
    ids = pd.Series([9_870_001, 9_870_002])
    assert _leaked_ids(ids, '{"x": [1, 9870001, 3]}', "9870002.0") == {9_870_001.0, 9_870_002.0}
    assert _leaked_ids(ids, "42684.98700012345, 19870001") == set()


def _learnable(n: int, seed: int) -> pd.DataFrame:
    df = synthetic_valid_frame(n=n, seed=seed)
    df[TARGET] = (df["PAY_0"] == 2).astype("int64")
    return df


def _metrics_for(*stages: str) -> set[str]:
    keys = set(ALWAYS)
    for stage in stages:
        keys |= OPERATIONAL[stage] | {f"{stage}_duration_seconds"}
    return keys


def _workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, production_rows: int = 1_200,
               batch_rows: int = 500) -> dict[str, Path]:  # fmt: skip
    for name in tracking.URI_ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(tracking, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(cli, "PROJECT_ROOT", tmp_path)
    monkeypatch.chdir(tmp_path)
    root = tmp_path / "data"
    production = root / PARTITION_PATHS["production"]
    production.parent.mkdir(parents=True)
    source = _learnable(production_rows, 2)
    source[ID_COLUMN] += ID_OFFSET
    source.to_csv(production, index=False, lineterminator="\n")
    manifest = {"partitions": {"production": {"sha256": file_sha256(production)}}}
    (root / MANIFEST_NAME).write_text(json.dumps(manifest), "utf-8")
    simulation = root / "simulation"
    write_scenario(production, source, simulation, root / MANIFEST_NAME, 42, batch_rows, CONTROL)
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


@pytest.fixture
def ws(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Path]:
    return _workspace(tmp_path, monkeypatch)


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
    if experiment is None:
        return []
    return mlflow.search_runs([experiment.experiment_id], order_by=["attributes.start_time ASC"])


def _lines(ws: dict[str, Path]) -> list[dict]:
    return [json.loads(line) for line in ws["log"].read_text("utf-8").splitlines()]


def _stage_tags(run) -> dict[str, str]:
    return {s: run.data.tags[f"stage_{s}_status"] for s in observability.STAGES}


def _artifacts(ws: dict[str, Path], run) -> set[str]:
    mlflow, found, pending = _client(ws), set(), [None]
    while pending:
        for item in mlflow.list_artifacts(run.info.run_id, pending.pop()):
            (pending.append if item.is_dir else found.add)(item.path)
    return found


def _artifact_text(ws: dict[str, Path], run, name: str) -> str:
    destination = ws["root"] / "downloads" / run.info.run_id
    destination.mkdir(parents=True, exist_ok=True)
    path = _client(ws).download_artifacts(run.info.run_id, name, str(destination))
    return Path(path).read_text("utf-8")


def _alerts(ws: dict[str, Path], run) -> dict:
    return json.loads(_artifact_text(ws, run, "alerts.json"))


def _write_batch(ws: dict[str, Path], name: str, frame: pd.DataFrame) -> Path:
    path = ws["root"] / f"{name}.csv"
    frame.to_csv(path, index=False, lineterminator="\n")
    manifest = {"output": {"sha256": file_sha256(path)}}
    (ws["root"] / f"{name}_manifest.json").write_text(json.dumps(manifest), "utf-8")
    return path


def test_valid_batch_exit_0_with_metrics_alerts_and_artifacts(ws: dict[str, Path]) -> None:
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
    assert (tags["observability_status"], tags["performance_status"]) == ("complete", "available")
    assert tags["evidently_html"] == "skipped"  # 500 linhas < 3.000: HTML não gerado
    csv_path = scenario_paths(ws["simulation"], CONTROL)[0]
    assert tags["batch_id"] == f"{CONTROL}-{file_sha256(csv_path)[:12]}"
    assert _artifacts(ws, run) == BASE_ARTIFACTS | {
        "manifest.json", "validation_report.json", "performance/metrics.json",
        "drift/drift_stats.csv", "evidently/snapshot.json",
    }  # fmt: skip
    assert run.data.metrics["artifacts_logged"] == 8
    lines = _lines(ws)
    assert {(line["batch_id"], line["run_id"]) for line in lines} == {
        (tags["batch_id"], run.info.run_id)
    }
    events = [line.get("event") for line in lines if line.get("event")]
    assert events[0] == "run_started" and events[-1] == "run_finished"
    assert events.count("stage_finished") == len(observability.STAGES)
    assert lines[-1]["observability_status"] == "complete"
    attached = _artifact_text(ws, run, "logs/pipeline.jsonl").splitlines()
    assert {json.loads(line)["run_id"] for line in attached} == {run.info.run_id}


def test_alert_counters_match_alerts_artifact(ws: dict[str, Path]) -> None:
    assert _run(ws) == cli.EXIT_OK
    (run,) = _runs(ws)
    payload = _alerts(ws, run)
    for severity in ("info", "warning", "critical"):
        expected = sum(a["severity"] == severity.upper() for a in payload["alerts"])
        assert run.data.metrics[f"alerts_{severity}"] == payload[f"alerts_{severity}"] == expected
    assert run.data.tags["alert_max_severity"] == payload["max_severity"]


def test_strong_shift_raises_critical_drift_but_exit_0(ws: dict[str, Path]) -> None:
    shifted = pd.read_csv(ws["production"]).head(600)
    shifted["LIMIT_BAL"] = shifted["LIMIT_BAL"] // 4 + 10_000
    assert _run(ws, "--input", str(_write_batch(ws, "shifted", shifted))) == cli.EXIT_OK
    (run,) = _runs(ws)
    drift = [a for a in _alerts(ws, run)["alerts"] if a["signal"] == "data_drift"]
    assert {(a["feature"], a["severity"]) for a in drift} >= {("LIMIT_BAL", "CRITICAL")}
    assert run.data.metrics["drift_LIMIT_BAL"] == 1 and run.data.metrics["psi_LIMIT_BAL"] >= 0.25
    assert run.data.tags["alert_max_severity"] == "CRITICAL"
    assert run.info.status == "FINISHED"


def test_logs_tags_and_artifacts_have_no_ids_or_unlisted_fields(ws: dict[str, Path]) -> None:
    assert _run(ws) == cli.EXIT_OK
    (run,) = _runs(ws)
    ids = pd.read_csv(scenario_paths(ws["simulation"], CONTROL)[0])[ID_COLUMN]
    texts = [ws["log"].read_text("utf-8"), json.dumps(run.data.tags)]
    texts += [_artifact_text(ws, run, name) for name in _artifacts(ws, run)]
    assert _leaked_ids(ids, *texts) == set()
    for line in _lines(ws):
        assert set(line) <= BASE_KEYS | set(observability.LOG_FIELDS)


def test_same_batch_keeps_batch_id_with_new_run_id(ws: dict[str, Path]) -> None:
    assert _run(ws) == _run(ws) == cli.EXIT_OK
    first, second = _runs(ws)
    assert first.data.tags["batch_id"] == second.data.tags["batch_id"]
    assert first.info.run_id != second.info.run_id


def test_batch_without_labels_has_explicit_unavailable_performance(ws: dict[str, Path]) -> None:
    unlabeled = pd.read_csv(ws["production"]).drop(columns=[TARGET]).head(300)
    assert _run(ws, "--input", str(_write_batch(ws, "unlabeled", unlabeled))) == cli.EXIT_OK
    (run,) = _runs(ws)
    assert run.data.tags["stage_performance_status"] == "skipped"
    assert run.data.tags["performance_status"] == "unavailable"
    expected = _metrics_for("ingestion", "validation", "inference", "drift", "report")
    assert set(run.data.metrics) == expected
    assert "performance/metrics.json" not in _artifacts(ws, run)
    signals = {a["signal"]: a["severity"] for a in _alerts(ws, run)["alerts"]}
    assert signals["labels_unavailable"] == "INFO"
    (skipped,) = [line for line in _lines(ws) if line.get("event") == "stage_finished"
                  and line.get("stage") == "performance"]  # fmt: skip
    assert skipped["reason"] == observability.NO_LABELS


def test_single_class_labels_do_not_produce_undefined_metrics(ws: dict[str, Path]) -> None:
    batch = pd.read_csv(ws["production"]).head(300)
    batch[TARGET] = 0
    assert _run(ws, "--input", str(_write_batch(ws, "one_class", batch))) == cli.EXIT_OK
    (run,) = _runs(ws)
    missing = set(run.data.tags["performance_unavailable"].split(","))
    assert {"roc_auc", "average_precision", "recall", "delta_roc_auc"} <= missing
    assert not missing & set(run.data.metrics)
    assert run.data.tags["performance_status"] == "partial"
    assert run.data.metrics["default_rate"] == 0
    payload = json.loads(_artifact_text(ws, run, "performance/metrics.json"))
    assert set(payload["unavailable"]) == missing
    signals = [a["signal"] for a in _alerts(ws, run)["alerts"]]
    assert "metrics_not_computable" in signals and "roc_auc_drop" not in signals


def test_invalid_batch_exit_3_critical_without_later_metrics(ws: dict[str, Path]) -> None:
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
                                "performance": "not_run", "report": "succeeded"}  # fmt: skip
    assert set(run.data.metrics) == _metrics_for("ingestion", "validation", "report")
    assert run.data.metrics["rows_rejected"] == run.data.metrics["rows_in"] == 200
    assert _artifacts(ws, run) == BASE_ARTIFACTS | {"manifest.json", "validation_report.json"}
    (alert,) = _alerts(ws, run)["alerts"]
    assert (alert["severity"], alert["signal"]) == ("CRITICAL", "contract_violation")
    assert tags["observability_status"] == "complete"


def test_tampered_batch_exit_2_without_validation_report(ws: dict[str, Path]) -> None:
    csv_path = scenario_paths(ws["simulation"], CONTROL)[0]
    csv_path.write_text(csv_path.read_text("utf-8") + "\n", "utf-8")
    assert _run(ws) == cli.EXIT_INPUT_ERROR
    (run,) = _runs(ws)
    assert (run.info.status, run.data.tags["failure_stage"]) == ("FAILED", "ingestion")
    assert set(run.data.metrics) == _metrics_for("report") | {"ingestion_duration_seconds"}
    assert _artifacts(ws, run) == BASE_ARTIFACTS | {"manifest.json"}  # manifesto foi lido
    (alert,) = _alerts(ws, run)["alerts"]
    assert (alert["severity"], alert["signal"]) == ("CRITICAL", "pipeline_failure")


def test_missing_manifest_exit_2_with_only_base_artifacts(ws: dict[str, Path]) -> None:
    scenario_paths(ws["simulation"], CONTROL)[1].unlink()
    assert _run(ws) == cli.EXIT_INPUT_ERROR
    (run,) = _runs(ws)
    assert run.data.tags["error_class"] == "MonitoringInputError"
    assert _artifacts(ws, run) == BASE_ARTIFACTS


def test_tampered_model_exit_4_at_inference(ws: dict[str, Path]) -> None:
    model_file = ws["model"] / MODEL_FILE
    model_file.write_bytes(model_file.read_bytes() + b"x")
    assert _run(ws) == cli.EXIT_MODEL_ERROR
    (run,) = _runs(ws)
    assert run.data.tags["failure_stage"] == "inference"
    assert _stage_tags(run)["drift"] == "not_run"
    assert set(run.data.metrics) == _metrics_for("ingestion", "validation", "report") | {
        "inference_duration_seconds"
    }
    assert "evidently/snapshot.json" not in _artifacts(ws, run)


def test_missing_reference_exit_2_at_drift(ws: dict[str, Path]) -> None:
    ws["reference"].unlink()
    assert _run(ws) == cli.EXIT_INPUT_ERROR
    (run,) = _runs(ws)
    assert run.data.tags["failure_stage"] == "drift"
    assert "rows_scored" in run.data.metrics and "rows_labeled" not in run.data.metrics
    assert "drift/drift_stats.csv" not in _artifacts(ws, run)


def test_unexpected_error_closes_run_failed_without_leaking_message(
    ws: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(*args: object) -> None:
        raise RuntimeError("segredo-9870001")

    monkeypatch.setattr(observability, "drift_table", broken)
    with pytest.raises(RuntimeError):
        _run(ws)
    (run,) = _runs(ws)
    assert (run.info.status, run.data.tags["pipeline_status"]) == ("FAILED", "failed")
    assert run.data.tags["error_class"] == "RuntimeError"
    texts = [ws["log"].read_text("utf-8"), json.dumps(run.data.tags)]
    texts += [_artifact_text(ws, run, name) for name in _artifacts(ws, run)]
    assert not [text for text in texts if "segredo" in text]


def test_tracking_failure_exit_5_and_partial(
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
    last = lines[-1]
    assert (last["tracking_status"], last["pipeline_status"], last["observability_status"]) == (
        "failed", "succeeded", "partial",
    )  # fmt: skip
    stages = {
        line["stage"]: line["status"] for line in lines if line.get("event") == "stage_finished"
    }
    assert stages.pop("report") == "skipped" and set(stages.values()) == {"succeeded"}
    (run,) = _runs(ws)
    assert "observability_status" not in run.data.tags


def test_artifact_failure_is_not_reported_as_complete(
    ws: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(*args: object, **kwargs: object) -> None:
        raise OSError("armazenamento indisponível")

    monkeypatch.setattr(MlflowClient, "log_text", broken)
    assert _run(ws) == observability.EXIT_TRACKING
    (run,) = _runs(ws)
    assert "observability_status" not in run.data.tags
    assert _lines(ws)[-1]["observability_status"] == "partial"


def test_backend_unavailable_logs_critical_only_in_jsonl(
    ws: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(*args: object) -> None:
        raise OSError("backend indisponível")

    monkeypatch.setattr(health, "backend_latency", broken)
    assert _run(ws) == observability.EXIT_TRACKING
    assert _runs(ws) == []  # nada presumido no MLflow
    lines = _lines(ws)
    alerts = {line["signal"]: line["severity"] for line in lines if line.get("event") == "alert"}
    assert alerts["backend_unavailable"] == "CRITICAL"
    assert lines[-1]["pipeline_status"] == "succeeded"  # falha de tracking não é falha do modelo
    assert {line["run_id"] for line in lines} == {None}


def test_low_disk_and_unwritable_storage_alert_without_changing_exit(
    ws: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(health, "disk_free_gb", lambda path: 0.5)
    monkeypatch.setattr(health, "artifacts_writable", lambda path: False)
    assert _run(ws) == cli.EXIT_OK
    (run,) = _runs(ws)
    signals = {a["signal"]: a["severity"] for a in _alerts(ws, run)["alerts"]}
    assert (signals["low_disk"], signals["artifacts_not_writable"]) == ("WARNING", "CRITICAL")
    metrics = run.data.metrics
    assert (metrics["health_disk_free_gb"], metrics["health_artifacts_writable"]) == (0.5, 0)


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


def test_evidently_html_attached_for_large_batch_without_ids(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = _workspace(tmp_path, monkeypatch, production_rows=3_600, batch_rows=3_000)
    assert _run(ws) == cli.EXIT_OK
    (run,) = _runs(ws)
    assert run.data.tags["evidently_html"] == "logged"
    html = _artifact_text(ws, run, "evidently/report.html")
    snapshot = _artifact_text(ws, run, "evidently/snapshot.json")
    ids = pd.read_csv(scenario_paths(ws["simulation"], CONTROL)[0])[ID_COLUMN]
    assert _leaked_ids(ids, html, snapshot) == set()
    assert all(feature in html for feature in FEATURES)


# Alertas reais por lote (seed 42), com os limiares congelados da Etapa 2 (docs/drift.md).
REAL_ALERTS = {
    "control": ("NONE", 0, 0, 0, []),
    "data_drift_light": ("INFO", 0, 0, 13, []),
    "data_drift_strong": ("WARNING", 0, 2, 11, ["LIMIT_BAL", "PAY_AMT1"]),
    "concept_drift": ("WARNING", 0, 1, 0, []),
}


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
    assert cli.main(["run-batch", "--input", str(invalid), *common]) == cli.EXIT_CONTRACT_VIOLATION
    mlflow = tracking.client(tracking.resolve_tracking(tmp_path))
    experiment = mlflow.get_experiment_by_name(tracking.EXPERIMENT)
    runs = {r.data.tags["batch_name"]: r for r in mlflow.search_runs([experiment.experiment_id])}
    for scenario, (severity, critical, warning, info, drifted) in REAL_ALERTS.items():
        run = runs[scenario]
        metrics, tags = run.data.metrics, run.data.tags
        assert (metrics["rows_in"], metrics["rows_scored"], run.info.status) == (
            3_000, 3_000, "FINISHED",
        )  # fmt: skip
        assert tags["alert_max_severity"] == severity
        assert (metrics["alerts_critical"], metrics["alerts_warning"], metrics["alerts_info"]) == (
            critical, warning, info,
        )  # fmt: skip
        assert sorted(f for f in FEATURES if metrics[f"drift_{f}"] == 1) == drifted
        assert (tags["evidently_html"], tags["observability_status"]) == ("logged", "complete")
    concept = runs["concept_drift"].data
    assert (concept.metrics["roc_auc"], concept.metrics["roc_auc_drop_indicator"]) == (0.7027, 1)
    assert concept.tags["label_source"] == "sintético"
    rejected = runs["invalid"]
    assert (rejected.info.status, rejected.data.tags["alert_max_severity"]) == (
        "FAILED",
        "CRITICAL",
    )
    assert {k: rejected.data.metrics[k] for k in ("rows_in", "rows_rejected", "violated_rules",
                                                  "violation_count")} == {
        "rows_in": 200, "rows_rejected": 200, "violated_rules": 6, "violation_count": 25,
    }  # fmt: skip
