"""Execução instrumentada de um lote: etapas, duração, volume e status no MLflow e em JSONL.

Uma execução do MLflow por lote, correlacionada ao JSONL por `batch_id` e `run_id`. Etapas que
não rodaram ficam `not_run` e sem métricas; resultados de drift e desempenho entram na 3.3.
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
from credit_risk.monitoring.drift import drift_table
from credit_risk.monitoring.scenario_report import MonitoringInputError
from credit_risk.monitoring.tracking import (
    TrackingConfig,
    artifact_path,
    client,
    ensure_experiment,
)
from credit_risk.validation.contracts import (
    INFERENCE,
    TRAINING,
    ContractViolationError,
    assert_valid,
    validate_batch,
)

logger = logging.getLogger(__name__)

STAGES = ("ingestion", "validation", "inference", "drift", "performance")
SUCCEEDED, FAILED, SKIPPED, NOT_RUN = "succeeded", "failed", "skipped", "not_run"
PIPELINE_SUCCEEDED, PIPELINE_REJECTED, PIPELINE_FAILED = "succeeded", "rejected", "failed"
TRACKING_OK, TRACKING_FAILED = "ok", "failed"
NO_LABELS = "lote sem rótulos; métricas de desempenho indisponíveis"
EXIT_OK, EXIT_INPUT, EXIT_CONTRACT, EXIT_MODEL, EXIT_TRACKING = 0, 2, 3, 4, 5
INPUT_ERRORS = (
    MonitoringInputError,
    FileNotFoundError,
    pd.errors.EmptyDataError,
    pd.errors.ParserError,
)
# Campos permitidos no JSONL: só contagens, durações, status e identificadores do lote/execução.
LOG_FIELDS = (
    "event", "status", "duration_seconds", "error_class", "reason", "pipeline_status",
    "failure_stage", "exit_code", "tracking_status", "rows_in", "columns_in", "rows_validated",
    "rows_rejected", "violated_rules", "violation_count", "rows_scored", "rows_reference",
    "features_evaluated", "rows_labeled",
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
    """Execução MLflow do lote; uma falha do MLflow não interrompe o pipeline, mas é registrada."""

    def __init__(self, config: TrackingConfig, batch_id: str, tags: dict[str, str]) -> None:
        self.status, self.run_id, self._client = TRACKING_OK, None, None
        mlflow = client(config)
        experiment = ensure_experiment(mlflow, config)  # destino não local: erro de configuração
        try:
            run = mlflow.create_run(
                experiment.experiment_id, tags={"kind": "batch", **tags}, run_name=batch_id
            )
        except Exception as exc:  # noqa: BLE001 - qualquer falha do backend degrada o tracking
            self._fail(exc)
            return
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

    def finish(self, failed: bool) -> None:
        if self._client is None:
            return
        try:
            self._client.set_terminated(self.run_id, "FAILED" if failed else "FINISHED")
        except Exception as exc:  # noqa: BLE001
            self._fail(exc)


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
    results: dict[str, Any] = field(default_factory=dict)  # registrados como métricas na 3.3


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


def _run_stages(
    pipeline: _Pipeline,
    input_path: Path,
    manifest_path: Path,
    expected_sha: str | None,
    reference_path: Path,
    model_dir: Path,
) -> dict[str, Any]:
    results: dict[str, Any] = {}
    with pipeline.stage("ingestion") as record:
        try:
            manifest = json.loads(manifest_path.read_text("utf-8"))
            registered = manifest["output"]["sha256"]
        except FileNotFoundError as exc:
            raise MonitoringInputError("manifesto do lote não encontrado") from exc
        except (json.JSONDecodeError, KeyError, TypeError) as exc:
            raise MonitoringInputError("manifesto do lote ilegível") from exc
        if expected_sha is None:
            raise MonitoringInputError("lote não encontrado")
        if expected_sha != registered:
            raise MonitoringInputError("lote diferente do registrado no manifesto")
        batch = pd.read_csv(input_path)
        record.metrics.update(rows_in=len(batch), columns_in=batch.shape[1])
    features = batch.drop(columns=[TARGET]) if TARGET in batch.columns else batch
    with pipeline.stage("validation") as record:
        report = validate_batch(features, INFERENCE)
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
        pipeline.tracker.log(tags={"model_sha256": metadata["model_sha256"]})
        predictions = run_inference(features, model_dir)
        record.metrics["rows_scored"] = len(predictions)
    with pipeline.stage("drift") as record:
        if not reference_path.is_file():
            raise MonitoringInputError("referência de drift não encontrada")
        reference = pd.read_csv(reference_path)
        assert_valid(reference, TRAINING)
        results["drift_table"] = drift_table(reference, batch)
        record.metrics.update(
            rows_reference=len(reference), features_evaluated=len(results["drift_table"])
        )
    if TARGET not in batch.columns:
        pipeline.skip("performance", NO_LABELS)
        return results
    with pipeline.stage("performance") as record:
        threshold = float(metadata["threshold"])
        results["metrics"] = compute_metrics(
            batch[TARGET].to_numpy(), predictions["score"].to_numpy(), threshold
        )
        results["label_source"] = manifest.get("label_source")
        record.metrics["rows_labeled"] = len(batch)
    return results


def run_batch(
    input_path: Path,
    reference_path: Path,
    model_dir: Path,
    config: TrackingConfig,
    log_file: Path,
    manifest_path: Path | None = None,
) -> BatchOutcome:
    """Executa as 5 etapas do lote; a falha de uma etapa encerra a execução como FAILED."""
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
        tracker = RunTracker(config, batch_id, tags)
        _set_context(run_id=tracker.run_id)
        _event("execucao=iniciada", event="run_started", tracking_status=tracker.status)
        pipeline = _Pipeline(tracker)
        results: dict[str, Any] = {}
        failure_stage, exit_code, status = None, EXIT_OK, PIPELINE_SUCCEEDED
        unexpected: Exception | None = None
        start = time.perf_counter()
        try:
            results = _run_stages(
                pipeline, input_path, manifest_path, sha, reference_path, model_dir
            )
        except Exception as exc:
            mapped = _exit_code(exc)
            unexpected = exc if mapped is None else None
            exit_code, status = mapped or (1, PIPELINE_FAILED)  # inesperado: relançado abaixo
            failure_stage = next(
                (n for n, r in pipeline.stages.items() if r.status == FAILED), None
            )
        total = round(time.perf_counter() - start, 6)
        _set_context(stage=None)
        for name, record in pipeline.stages.items():
            if record.status == NOT_RUN:
                tracker.log(tags={f"stage_{name}_status": NOT_RUN})
        manifest_tags = _manifest_tags(manifest_path)
        tracker.log(
            metrics={"total_duration_seconds": total},
            tags={"pipeline_status": status, "failure_stage": failure_stage or "",
                  "error_class": _error_class(pipeline), **manifest_tags},
        )  # fmt: skip
        tracker.finish(failed=status != PIPELINE_SUCCEEDED)
        if exit_code == EXIT_OK and tracker.status == TRACKING_FAILED:
            exit_code = EXIT_TRACKING
        if unexpected is not None:  # execução já encerrada como FAILED; o erro segue visível
            _event("execucao=encerrada", logging.ERROR, event="run_finished",
                   pipeline_status=status, failure_stage=failure_stage,
                   tracking_status=tracker.status)  # fmt: skip
            raise unexpected
        _event("execucao=encerrada", event="run_finished", pipeline_status=status,
               failure_stage=failure_stage, exit_code=exit_code,
               tracking_status=tracker.status)  # fmt: skip
        return BatchOutcome(batch_id, tracker.run_id, status, failure_stage, exit_code,
                            tracker.status, pipeline.stages, results)  # fmt: skip
    finally:
        _context.reset(token)
        package_logger.removeHandler(handler)
        package_logger.setLevel(previous_level)


def _error_class(pipeline: _Pipeline) -> str:
    return next((r.error_class for r in pipeline.stages.values() if r.error_class), "")


def _manifest_tags(manifest_path: Path) -> dict[str, str]:
    """Período e origem dos rótulos, quando o manifesto é legível; nada é inventado se não for."""
    try:
        manifest = json.loads(manifest_path.read_text("utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    if not isinstance(manifest, dict):
        return {}
    keys = {"scenario": "scenario", "period": "period", "label_source": "label_source"}
    return {tag: str(manifest[key]) for tag, key in keys.items() if manifest.get(key) is not None}
