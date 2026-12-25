"""Execução instrumentada de um lote: etapas, métricas, alertas e artefatos no MLflow e em JSONL.

Uma execução do MLflow por lote, correlacionada ao JSONL por `batch_id` e `run_id` (3.2).
Métricas de resultado, alertas, saúde operacional e artefatos (3.3). Etapas que não rodaram
ficam `not_run`, sem métricas nem artefatos; métricas não calculáveis não são registradas.
"""

import contextvars
import json
import logging
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
from mlflow.entities import Metric, RunTag

from credit_risk.data.loader import TARGET, file_sha256
from credit_risk.modeling.evaluate import compute_metrics
from credit_risk.modeling.predict import run_inference
from credit_risk.modeling.train import ModelLoadError, read_model_metadata
from credit_risk.monitoring import alerts as alerting
from credit_risk.monitoring import health
from credit_risk.monitoring.drift import NUMERIC, drift_table
from credit_risk.monitoring.evidently_report import _html, build_report
from credit_risk.monitoring.scenario_report import SYNTHETIC_METRICS_NOTE, MonitoringInputError
from credit_risk.monitoring.tracking import (
    TrackingConfig,
    TrackingConfigError,
    artifact_path,
    client,
    ensure_experiment,
)
from credit_risk.simulation.scenarios import SYNTHETIC_LABELS
from credit_risk.validation.contracts import (
    INFERENCE,
    TRAINING,
    ContractViolationError,
    ValidationReport,
    assert_valid,
    validate_batch,
)

logger = logging.getLogger(__name__)

STAGES = ("ingestion", "validation", "inference", "drift", "performance", "report")
SUCCEEDED, FAILED, SKIPPED, NOT_RUN = "succeeded", "failed", "skipped", "not_run"
PIPELINE_SUCCEEDED, PIPELINE_REJECTED, PIPELINE_FAILED = "succeeded", "rejected", "failed"
TRACKING_OK, TRACKING_FAILED = "ok", "failed"
OBSERVABILITY_COMPLETE, OBSERVABILITY_PARTIAL = "complete", "partial"
NO_LABELS = "lote sem rótulos; métricas de desempenho indisponíveis"
NO_TRACKING = "tracking indisponível; artefatos não podem ser gravados"
EXIT_OK, EXIT_INPUT, EXIT_CONTRACT, EXIT_MODEL, EXIT_TRACKING = 0, 2, 3, 4, 5
# HTML do Evidently agrega média e desvio por 150 faixas de índice; abaixo de 20 registros por
# faixa a "média" se aproxima de valores individuais, então o HTML não é gerado (só o JSON).
EVIDENTLY_INDEX_BINS = 150
EVIDENTLY_MIN_ROWS_PER_BIN = 20
EVIDENTLY_MIN_ROWS = EVIDENTLY_INDEX_BINS * EVIDENTLY_MIN_ROWS_PER_BIN
PERFORMANCE_METRICS = ("roc_auc", "average_precision", "precision", "recall", "f1")
INPUT_ERRORS = (
    MonitoringInputError,
    FileNotFoundError,
    pd.errors.EmptyDataError,
    pd.errors.ParserError,
)
# Campos permitidos no JSONL: contagens, durações, status, alertas e identificadores do lote.
LOG_FIELDS = (
    "event", "status", "duration_seconds", "error_class", "reason", "pipeline_status",
    "failure_stage", "exit_code", "tracking_status", "observability_status", "rows_in",
    "columns_in", "rows_validated", "rows_rejected", "violated_rules", "violation_count",
    "rows_scored", "rows_reference", "features_evaluated", "rows_labeled", "artifacts_logged",
    "severity", "signal", "feature", "value", "threshold", "label_source", "alerts_info",
    "alerts_warning", "alerts_critical", "alert_max_level",
)  # fmt: skip

_context: contextvars.ContextVar[dict[str, str | None] | None] = contextvars.ContextVar(
    "batch_context", default=None
)


class JsonlHandler(logging.Handler):
    """Uma linha JSON por evento dos loggers `credit_risk`, com `batch_id`, `run_id` e etapa."""

    def __init__(self, path: Path) -> None:
        super().__init__(level=logging.INFO)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path

    def emit(self, record: logging.LogRecord) -> None:
        fields = getattr(record, "fields", {})
        line = {
            "ts": datetime.fromtimestamp(record.created, UTC).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            **{key: (_context.get() or {}).get(key) for key in ("batch_id", "run_id", "stage")},
            **{key: fields[key] for key in LOG_FIELDS if key in fields},
        }
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(line, ensure_ascii=False) + "\n")


def _set_context(**values: str | None) -> None:
    _context.set({**(_context.get() or {}), **values})


def _event(message: str, level: int = logging.INFO, **fields: Any) -> None:
    logger.log(level, message, extra={"fields": fields})


class RunTracker:
    """Execução MLflow do lote; uma falha do MLflow não interrompe o pipeline, mas é registrada.

    Depois da primeira falha nenhuma outra chamada é feita ao MLflow: não se presume que o
    backend voltou. Destino não local continua sendo erro de configuração (exit 2).
    """

    def __init__(self, config: TrackingConfig, batch_id: str, tags: dict[str, str]) -> None:
        self.status, self.run_id, self._client = TRACKING_OK, None, None
        self.backend_latency: float | None = None
        self.backend_available = False
        mlflow = client(config)
        try:
            self.backend_latency = health.backend_latency(mlflow)
            experiment = ensure_experiment(mlflow, config)
            run = mlflow.create_run(
                experiment.experiment_id, tags={"kind": "batch", **tags}, run_name=batch_id
            )
        except TrackingConfigError:
            raise
        except Exception as exc:  # noqa: BLE001 - qualquer falha do backend degrada o tracking
            self._fail(exc)
            return
        self.backend_available = True
        artifact_path(run.info.artifact_uri, config.artifacts)
        self._client, self.run_id = mlflow, run.info.run_id

    def _fail(self, exc: Exception) -> None:
        self.status, self._client = TRACKING_FAILED, None
        _event("tracking=falhou", logging.ERROR, tracking_status=TRACKING_FAILED,
               error_class=type(exc).__name__)  # fmt: skip

    def log(self, metrics: dict[str, float] | None = None, tags: dict[str, str] | None = None):
        if self._client is None:
            return
        stamp = int(time.time() * 1000)
        try:
            self._client.log_batch(
                self.run_id,
                metrics=[Metric(k, float(v), stamp, 0) for k, v in (metrics or {}).items()],
                tags=[RunTag(k, str(v)) for k, v in (tags or {}).items()],
            )
        except Exception as exc:  # noqa: BLE001
            self._fail(exc)

    def log_text(self, text: str, artifact_file: str) -> bool:
        if self._client is None:
            return False
        try:
            self._client.log_text(self.run_id, text, artifact_file)
        except Exception as exc:  # noqa: BLE001
            self._fail(exc)
            return False
        return True

    def finish(self, failed: bool) -> None:
        if self._client is None:
            return
        try:
            self._client.set_terminated(self.run_id, "FAILED" if failed else "FINISHED")
        except Exception as exc:  # noqa: BLE001
            self._fail(exc)

    @property
    def available(self) -> bool:
        return self._client is not None


@dataclass
class StageRecord:
    status: str = NOT_RUN
    duration_seconds: float | None = None
    metrics: dict[str, float] = field(default_factory=dict)
    error_class: str | None = None
    reason: str | None = None


@dataclass
class BatchOutcome:
    batch_id: str
    run_id: str | None
    pipeline_status: str
    failure_stage: str | None
    exit_code: int
    tracking_status: str
    stages: dict[str, StageRecord]
    results: dict[str, Any] = field(default_factory=dict)
    alerts: list[alerting.Alert] = field(default_factory=list)
    observability_status: str = OBSERVABILITY_PARTIAL
    artifacts: list[str] = field(default_factory=list)


def batch_identity(input_path: Path) -> tuple[str, str | None]:
    """`<nome>-<sha12>`: o mesmo conteúdo gera sempre o mesmo `batch_id`."""
    if not input_path.is_file():
        return f"{input_path.stem}-ausente", None
    sha = file_sha256(input_path)
    return f"{input_path.stem}-{sha[:12]}", sha


def default_manifest(input_path: Path) -> Path:
    return input_path.with_name(f"{input_path.stem}_manifest.json")


def _exit_code(exc: Exception) -> tuple[int, str] | None:
    """Código de saída e status do pipeline para erros conhecidos; `None` para inesperados."""
    if isinstance(exc, ContractViolationError):
        return EXIT_CONTRACT, PIPELINE_REJECTED
    if isinstance(exc, ModelLoadError):
        return EXIT_MODEL, PIPELINE_FAILED
    if isinstance(exc, INPUT_ERRORS):
        return EXIT_INPUT, PIPELINE_FAILED
    return None


class _Pipeline:
    def __init__(self, tracker: RunTracker) -> None:
        self.tracker = tracker
        self.stages = {name: StageRecord() for name in STAGES}

    @contextmanager
    def stage(self, name: str) -> Iterator[StageRecord]:
        record = self.stages[name]
        _set_context(stage=name)
        start = time.perf_counter()
        try:
            yield record
            record.status = SUCCEEDED
        except Exception as exc:
            record.status, record.error_class = FAILED, type(exc).__name__
            raise
        finally:
            record.duration_seconds = round(time.perf_counter() - start, 6)
            self._close(name, record)

    def skip(self, name: str, reason: str) -> None:
        record = self.stages[name]
        record.status, record.reason = SKIPPED, reason
        _set_context(stage=name)
        self._close(name, record)

    def _close(self, name: str, record: StageRecord) -> None:
        fields = {
            "status": record.status,
            "duration_seconds": record.duration_seconds,
            "error_class": record.error_class,
            "reason": record.reason,
            **record.metrics,
        }
        level = logging.WARNING if record.status == FAILED else logging.INFO
        _event(f"etapa={name} status={record.status}", level, event="stage_finished",
               **{k: v for k, v in fields.items() if v is not None})  # fmt: skip
        metrics = dict(record.metrics)
        if record.duration_seconds is not None:
            metrics[f"{name}_duration_seconds"] = record.duration_seconds
        self.tracker.log(metrics, {f"stage_{name}_status": record.status})


def drift_metrics(table: pd.DataFrame) -> dict[str, float]:
    """Indicadores de drift como métricas: contagens, maior PSI e PSI/decisão por feature."""
    numeric = table["type"] == NUMERIC
    metrics = {
        "features_with_drift": float(table["drift"].sum()),
        "features_ks_reject": float(table.loc[numeric, "ks_reject"].astype(bool).sum()),
        "max_psi": float(table["psi"].max()),
    }
    for row in table.to_dict("records"):
        metrics[f"psi_{row['feature']}"] = float(row["psi"])
        metrics[f"drift_{row['feature']}"] = float(bool(row["drift"]))
    return metrics


def performance_metrics(
    metrics: dict[str, Any], baseline: dict[str, Any]
) -> tuple[dict[str, float], list[str]]:
    """Métricas calculáveis e nomes das indefinidas; nenhuma indefinida vira zero.

    ROC-AUC e AP exigem as duas classes; precisão exige ao menos uma previsão positiva,
    recall ao menos um positivo observado, F1 ao menos um dos dois (2·TP + FP + FN > 0).
    """
    cm = metrics["confusion_matrix"]
    defined = {
        "roc_auc": metrics["roc_auc"] is not None,
        "average_precision": metrics["average_precision"] is not None,
        "precision": cm["tp"] + cm["fp"] > 0,
        "recall": cm["tp"] + cm["fn"] > 0,
        "f1": 2 * cm["tp"] + cm["fp"] + cm["fn"] > 0,
    }
    values = {name: float(metrics[name]) for name in PERFORMANCE_METRICS if defined[name]}
    values["default_rate"] = float(metrics["observed_default_rate"])
    if defined["roc_auc"] and baseline.get("roc_auc") is not None:
        delta = round(metrics["roc_auc"] - baseline["roc_auc"], 4)
        values["delta_roc_auc"] = delta
        values["roc_auc_drop_indicator"] = float(delta <= -alerting.ROC_AUC_DROP)
    unavailable = [name for name in PERFORMANCE_METRICS if not defined[name]]
    if "delta_roc_auc" not in values:
        unavailable += ["delta_roc_auc", "roc_auc_drop_indicator"]
    return values, unavailable


@dataclass
class _State:
    """O que cada etapa produziu de fato; só isso vira alerta ou artefato."""

    manifest: dict[str, Any] | None = None
    batch: pd.DataFrame | None = None
    report: ValidationReport | None = None
    reference: pd.DataFrame | None = None
    table: pd.DataFrame | None = None
    performance: dict[str, Any] | None = None
    alerts: list[alerting.Alert] = field(default_factory=list)


def _run_stages(
    pipeline: _Pipeline,
    state: _State,
    input_path: Path,
    manifest_path: Path,
    expected_sha: str | None,
    reference_path: Path,
    model_dir: Path,
) -> None:
    tracker = pipeline.tracker
    with pipeline.stage("ingestion") as record:
        try:
            manifest = json.loads(manifest_path.read_text("utf-8"))
            registered = manifest["output"]["sha256"]
        except FileNotFoundError as exc:
            raise MonitoringInputError("manifesto do lote não encontrado") from exc
        except (json.JSONDecodeError, KeyError, TypeError) as exc:
            raise MonitoringInputError("manifesto do lote ilegível") from exc
        state.manifest = manifest
        if expected_sha is None:
            raise MonitoringInputError("lote não encontrado")
        if expected_sha != registered:
            raise MonitoringInputError("lote diferente do registrado no manifesto")
        batch = pd.read_csv(input_path)
        record.metrics.update(rows_in=len(batch), columns_in=batch.shape[1])
    state.batch = batch
    features = batch.drop(columns=[TARGET]) if TARGET in batch.columns else batch
    with pipeline.stage("validation") as record:
        state.report = validate_batch(features, INFERENCE)
        report = state.report
        record.metrics.update(
            rows_validated=report.rows,
            rows_rejected=0 if report.valid else report.rows,  # o contrato rejeita o lote inteiro
            violated_rules=len(report.violations),
            violation_count=sum(v.count for v in report.violations),
        )
        if not report.valid:
            raise ContractViolationError(report)
    with pipeline.stage("inference") as record:
        metadata = read_model_metadata(model_dir)
        tracker.log(tags={"model_sha256": metadata["model_sha256"]})
        predictions = run_inference(features, model_dir)
        record.metrics["rows_scored"] = len(predictions)
        tracker.log(
            metrics={
                "predicted_default_rate": round(float(predictions["prediction"].mean()), 6),
                "mean_score": round(float(predictions["score"].mean()), 6),
            }
        )
    with pipeline.stage("drift") as record:
        if not reference_path.is_file():
            raise MonitoringInputError("referência de drift não encontrada")
        reference = pd.read_csv(reference_path)
        assert_valid(reference, TRAINING)
        table = drift_table(reference, batch)
        state.reference, state.table = reference, table
        record.metrics.update(rows_reference=len(reference), features_evaluated=len(table))
        tracker.log(metrics=drift_metrics(table))
        state.alerts += alerting.drift_alerts(table)
    label_source = manifest.get("label_source")
    if TARGET not in batch.columns:
        pipeline.skip("performance", NO_LABELS)
        tracker.log(tags={"performance_status": "unavailable", "performance_reason": NO_LABELS})
        state.alerts.append(alerting.unavailable_alert("labels_unavailable", NO_LABELS))
        return
    with pipeline.stage("performance") as record:
        computed = compute_metrics(
            batch[TARGET].to_numpy(), predictions["score"].to_numpy(), float(metadata["threshold"])
        )
        values, unavailable = performance_metrics(computed, metadata["metrics"]["evaluation"])
        record.metrics["rows_labeled"] = len(batch)
        status = "partial" if unavailable else "available"
        tags = {"performance_status": status, "label_source": label_source or "não informado"}
        if unavailable:
            tags["performance_unavailable"] = ",".join(unavailable)
        tracker.log(metrics=values, tags=tags)
        state.performance = {
            "metrics": computed,
            "logged": values,
            "unavailable": unavailable,
            "label_source": label_source,
        }
        if label_source == SYNTHETIC_LABELS:
            state.performance["metrics_note"] = SYNTHETIC_METRICS_NOTE
        if unavailable:
            state.alerts.append(alerting.unavailable_alert(
                "metrics_not_computable", "não calculáveis neste lote: " + ", ".join(unavailable)
            ))  # fmt: skip
        state.alerts += alerting.performance_alerts(values.get("delta_roc_auc"), label_source)


def _summary(
    batch_id: str, tracker: RunTracker, pipeline: _Pipeline, input_path: Path
) -> dict[str, Any]:
    stages = {}
    for name, record in pipeline.stages.items():
        if name == "report":
            continue
        entry = {"status": record.status, "duration_seconds": record.duration_seconds,
                 "metrics": record.metrics, "error_class": record.error_class,
                 "reason": record.reason}  # fmt: skip
        stages[name] = {k: v for k, v in entry.items() if v not in (None, {})}
    return {"batch_id": batch_id, "run_id": tracker.run_id, "batch_name": input_path.stem,
            "stages": stages, "note": "etapa report e encerramento não incluídos"}  # fmt: skip


def _json(data: Any) -> str:
    return json.dumps(data, indent=2, ensure_ascii=False, sort_keys=True, default=str) + "\n"


def _report_artifacts(
    state: _State, summary: dict[str, Any], log_file: Path, run_id: str | None
) -> tuple[dict[str, str], str | None]:
    """Artefatos só das etapas executadas; motivo quando o HTML do Evidently não é gerado."""
    artifacts = {
        "run_summary.json": _json(summary),
        "alerts.json": _json(
            {
                "max_severity": alerting.max_severity(state.alerts),
                **alerting.summarize(state.alerts),
                "alerts": [a.to_dict() for a in state.alerts],
            }
        ),  # fmt: skip
    }
    if state.manifest is not None:
        artifacts["manifest.json"] = _json(state.manifest)
    if state.report is not None:
        artifacts["validation_report.json"] = _json(state.report.to_dict())
    if state.performance is not None:
        artifacts["performance/metrics.json"] = _json(state.performance)
    html_reason = None
    if state.table is not None:
        artifacts["drift/drift_stats.csv"] = state.table.to_csv(index=False, lineterminator="\n")
        snapshot = build_report(state.reference, state.batch)
        artifacts["evidently/snapshot.json"] = _json(snapshot.dict())
        if len(state.batch) >= EVIDENTLY_MIN_ROWS:
            artifacts["evidently/report.html"] = _html(snapshot)
        else:
            html_reason = (
                f"lote com menos de {EVIDENTLY_MIN_ROWS} linhas: o HTML agregaria "
                f"menos de {EVIDENTLY_MIN_ROWS_PER_BIN} registros por faixa"
            )
    lines = [
        line
        for line in log_file.read_text("utf-8").splitlines()
        if run_id is not None and json.loads(line).get("run_id") == run_id
    ]
    artifacts["logs/pipeline.jsonl"] = "\n".join(lines) + "\n"
    return artifacts, html_reason


def _health(tracker: RunTracker, config: TrackingConfig) -> list[alerting.Alert]:
    writable = health.artifacts_writable(config.artifacts)
    free_gb = health.disk_free_gb(config.store if config.store.exists() else config.store.parent)
    metrics = {"health_artifacts_writable": float(writable), "health_disk_free_gb": free_gb}
    if tracker.backend_latency is not None:
        metrics["health_backend_latency_seconds"] = tracker.backend_latency
    tracker.log(metrics=metrics)
    found = alerting.artifacts_alert(writable) + alerting.disk_alert(free_gb)
    if not tracker.backend_available:
        found.append(alerting.Alert(alerting.CRITICAL, "backend_unavailable",
                                    "backend de tracking não respondeu"))  # fmt: skip
    return found


def _emit_alerts(found: list[alerting.Alert]) -> None:
    for alert in found:
        level = logging.WARNING if alert.severity != alerting.INFO else logging.INFO
        _event(f"alerta={alert.signal} severidade={alert.severity}", level, event="alert",
               **alert.to_dict())  # fmt: skip


def run_batch(
    input_path: Path,
    reference_path: Path,
    model_dir: Path,
    config: TrackingConfig,
    log_file: Path,
    manifest_path: Path | None = None,
    extra_tags: dict[str, str] | None = None,
) -> BatchOutcome:
    """Executa as etapas do lote; a falha de uma etapa encerra a execução como FAILED."""
    manifest_path = manifest_path or default_manifest(input_path)
    batch_id, sha = batch_identity(input_path)
    handler = JsonlHandler(log_file)
    package_logger = logging.getLogger("credit_risk")
    package_logger.addHandler(handler)
    previous_level = package_logger.level
    if package_logger.getEffectiveLevel() > logging.INFO:
        package_logger.setLevel(logging.INFO)
    token = _context.set({"batch_id": batch_id, "run_id": None, "stage": None})
    try:
        tags = {"batch_id": batch_id, "batch_name": input_path.stem, "batch_sha256": sha or ""}
        tags.update(extra_tags or {})  # por exemplo, `demo_id` e `demo_role` da demonstração
        start = time.perf_counter()
        tracker = RunTracker(config, batch_id, tags)
        _set_context(run_id=tracker.run_id)
        _event("execucao=iniciada", event="run_started", tracking_status=tracker.status)
        pipeline, state = _Pipeline(tracker), _State()
        state.alerts += _health(tracker, config)
        failure_stage, exit_code, status = None, EXIT_OK, PIPELINE_SUCCEEDED
        unexpected: Exception | None = None
        try:
            _run_stages(pipeline, state, input_path, manifest_path, sha, reference_path, model_dir)
        except Exception as exc:
            mapped = _exit_code(exc)
            unexpected = exc if mapped is None else None
            exit_code, status = mapped or (1, PIPELINE_FAILED)  # inesperado: relançado abaixo
            failure_stage = next(
                (n for n, r in pipeline.stages.items() if r.status == FAILED), None
            )
            record = pipeline.stages[failure_stage] if failure_stage else None
            if status == PIPELINE_REJECTED:
                metrics = record.metrics
                state.alerts.append(alerting.contract_alert(
                    int(metrics["violated_rules"]), int(metrics["violation_count"])))  # fmt: skip
            else:
                state.alerts.append(alerting.pipeline_failure_alert(
                    failure_stage or "desconhecida", type(exc).__name__))  # fmt: skip
        _set_context(stage=None)
        _emit_alerts(state.alerts)
        tracker.log(metrics=alerting.summarize(state.alerts),
                    tags={"alert_max_severity": alerting.max_severity(state.alerts)})  # fmt: skip
        artifacts: list[str] = []
        if not tracker.available:
            pipeline.skip("report", NO_TRACKING)
        else:
            with pipeline.stage("report") as record:
                summary = _summary(batch_id, tracker, pipeline, input_path)
                files, html_reason = _report_artifacts(state, summary, log_file, tracker.run_id)
                for name, text in files.items():
                    if tracker.log_text(text, name):
                        artifacts.append(name)
                record.metrics["artifacts_logged"] = len(artifacts)
                record.reason = html_reason
                if state.table is not None:
                    tracker.log(tags={"evidently_html": "skipped" if html_reason else "logged"})
        for name, record in pipeline.stages.items():
            if record.status == NOT_RUN:
                tracker.log(tags={f"stage_{name}_status": NOT_RUN})
        manifest_tags = _manifest_tags(state.manifest)
        tracker.log(
            metrics={"total_duration_seconds": round(time.perf_counter() - start, 6),
                     "cpu_seconds": health.cpu_seconds(), "max_rss_mb": health.max_rss_mb()},
            tags={"pipeline_status": status, "failure_stage": failure_stage or "",
                  "error_class": _error_class(pipeline), **manifest_tags},
        )  # fmt: skip
        tracker.finish(failed=status != PIPELINE_SUCCEEDED)
        # `complete` só depois de métricas, tags, artefatos e encerramento gravados sem falha.
        observability = OBSERVABILITY_PARTIAL
        if tracker.available:
            tracker.log(tags={"observability_status": OBSERVABILITY_COMPLETE})
            if tracker.available:
                observability = OBSERVABILITY_COMPLETE
        if exit_code == EXIT_OK and tracker.status == TRACKING_FAILED:
            exit_code = EXIT_TRACKING
        finished = {"event": "run_finished", "pipeline_status": status,
                    "failure_stage": failure_stage, "tracking_status": tracker.status,
                    "observability_status": observability}  # fmt: skip
        if unexpected is not None:  # execução já encerrada como FAILED; o erro segue visível
            _event("execucao=encerrada", logging.ERROR, **finished)
            raise unexpected
        _event("execucao=encerrada", exit_code=exit_code, **finished)
        return BatchOutcome(batch_id, tracker.run_id, status, failure_stage, exit_code,
                            tracker.status, pipeline.stages,
                            {"table": state.table, "performance": state.performance},
                            state.alerts, observability, artifacts)  # fmt: skip
    finally:
        _context.reset(token)
        package_logger.removeHandler(handler)
        package_logger.setLevel(previous_level)


def _error_class(pipeline: _Pipeline) -> str:
    return next((r.error_class for r in pipeline.stages.values() if r.error_class), "")


def _manifest_tags(manifest: dict[str, Any] | None) -> dict[str, str]:
    """Cenário, período e origem dos rótulos, quando o manifesto foi lido; nada é inventado."""
    if not isinstance(manifest, dict):
        return {}
    keys = ("scenario", "period", "label_source")
    return {key: str(manifest[key]) for key in keys if manifest.get(key) is not None}
