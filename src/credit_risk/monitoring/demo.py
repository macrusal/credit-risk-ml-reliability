"""Demonstração da observabilidade (tarefa 3.4): lotes normal, degradados e inválido.

Só orquestra o `run_batch` da 3.3 com os lotes existentes; nenhum limiar ou cenário muda.
O resumo é lido do backend do MLflow, não da memória, para provar que o registro existe.
"""

import json
import os
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from credit_risk.monitoring.evidently_report import FEATURES
from credit_risk.monitoring.observability import (
    EXIT_CONTRACT,
    EXIT_OK,
    OBSERVABILITY_COMPLETE,
    PIPELINE_REJECTED,
    PIPELINE_SUCCEEDED,
    default_manifest,
    run_batch,
)
from credit_risk.monitoring.scenario_report import MonitoringInputError
from credit_risk.monitoring.tracking import TrackingConfig, client
from credit_risk.simulation.scenarios import (
    CONCEPT_DRIFT,
    CONTROL,
    DATA_DRIFT_LIGHT,
    DATA_DRIFT_STRONG,
    scenario_paths,
)

SUMMARY_CSV = "demo_summary.csv"
SUMMARY_JSON = "demo_summary.json"
INVALID = "invalid"


@dataclass(frozen=True)
class DemoBatch:
    role: str
    scenario: str  # cenário simulado ou `invalid`
    expected_pipeline_status: str
    expected_exit: int


DEMO_BATCHES = (
    DemoBatch("normal", CONTROL, PIPELINE_SUCCEEDED, EXIT_OK),
    DemoBatch("baixa_intensidade", DATA_DRIFT_LIGHT, PIPELINE_SUCCEEDED, EXIT_OK),
    DemoBatch("data_drift", DATA_DRIFT_STRONG, PIPELINE_SUCCEEDED, EXIT_OK),
    DemoBatch("concept_drift", CONCEPT_DRIFT, PIPELINE_SUCCEEDED, EXIT_OK),
    DemoBatch("invalido", INVALID, PIPELINE_REJECTED, EXIT_CONTRACT),
)
COLUMNS = [
    "role", "batch_name", "batch_id", "run_id", "mlflow_status", "exit_code", "expected_exit",
    "pipeline_status", "expected_pipeline_status", "observability_status", "alert_max_severity",
    "alerts_critical", "alerts_warning", "alerts_info", "drift_features", "roc_auc",
    "delta_roc_auc", "label_source", "matches_expected",
]  # fmt: skip


def new_demo_id() -> str:
    return "demo-" + datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")


def batch_paths(simulation_dir: Path, invalid_path: Path) -> dict[str, Path]:
    return {
        batch.role: invalid_path
        if batch.scenario == INVALID
        else scenario_paths(simulation_dir, batch.scenario)[0]
        for batch in DEMO_BATCHES
    }


def check_inputs(paths: dict[str, Path]) -> None:
    """Todos os lotes e manifestos antes de começar: nenhuma demonstração parcial."""
    missing = [
        str(path)
        for csv_path in paths.values()
        for path in (csv_path, default_manifest(csv_path))
        if not path.is_file()
    ]
    if missing:
        raise MonitoringInputError("arquivos da demonstração ausentes: " + ", ".join(missing))


def _metric(metrics: dict[str, float], name: str) -> float | None:
    return metrics.get(name)


def backend_row(config: TrackingConfig, batch: DemoBatch, run_id: str | None,
                exit_code: int) -> dict[str, Any]:  # fmt: skip
    """Linha do resumo lida do MLflow; sem execução registrada, os campos ficam vazios."""
    row: dict[str, Any] = {"role": batch.role, "run_id": run_id, "exit_code": exit_code,
                           "expected_exit": batch.expected_exit,
                           "expected_pipeline_status": batch.expected_pipeline_status}  # fmt: skip
    if run_id is not None:
        run = client(config).get_run(run_id)
        tags, metrics = run.data.tags, run.data.metrics
        drifted = [f for f in FEATURES if metrics.get(f"drift_{f}") == 1]
        row.update(
            batch_name=tags.get("batch_name"),
            batch_id=tags.get("batch_id"),
            mlflow_status=run.info.status,
            pipeline_status=tags.get("pipeline_status"),
            observability_status=tags.get("observability_status", "partial"),
            alert_max_severity=tags.get("alert_max_severity"),
            alerts_critical=_metric(metrics, "alerts_critical"),
            alerts_warning=_metric(metrics, "alerts_warning"),
            alerts_info=_metric(metrics, "alerts_info"),
            drift_features=";".join(drifted),
            roc_auc=_metric(metrics, "roc_auc"),
            delta_roc_auc=_metric(metrics, "delta_roc_auc"),
            label_source=tags.get("label_source"),
        )
    row["matches_expected"] = (
        row.get("pipeline_status") == batch.expected_pipeline_status
        and exit_code == batch.expected_exit
        and row.get("observability_status") == OBSERVABILITY_COMPLETE
    )
    return {column: row.get(column) for column in COLUMNS}


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def run_demo(
    simulation_dir: Path,
    invalid_path: Path,
    reference_path: Path,
    model_dir: Path,
    config: TrackingConfig,
    log_file: Path,
    output_dir: Path,
    demo_id: str | None = None,
) -> tuple[str, list[dict[str, Any]]]:
    """Executa os 5 lotes com o mesmo `demo_id` e grava o resumo lido do backend."""
    paths = batch_paths(simulation_dir, invalid_path)
    check_inputs(paths)
    demo_id = demo_id or new_demo_id()
    rows = []
    for batch in DEMO_BATCHES:
        outcome = run_batch(
            paths[batch.role], reference_path, model_dir, config, log_file,
            extra_tags={"demo_id": demo_id, "demo_role": batch.role},
        )  # fmt: skip
        rows.append(backend_row(config, batch, outcome.run_id, outcome.exit_code))
    payload = {"demo_id": demo_id, "batches": rows}
    _atomic_write(
        output_dir / SUMMARY_JSON, json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    )
    _atomic_write(
        output_dir / SUMMARY_CSV,
        pd.DataFrame(rows, columns=COLUMNS)
        .assign(demo_id=demo_id)
        .to_csv(index=False, lineterminator="\n"),
    )
    return demo_id, rows
