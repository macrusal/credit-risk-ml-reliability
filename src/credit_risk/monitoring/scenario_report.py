"""Monitoramento dos cenários simulados com o modelo congelado (tarefa 2.4).

Para cada lote: testes de drift contra a referência, inferência (contrato antes do modelo),
métricas com os rótulos do lote e análise do segmento do choque de concept drift.
"""

import json
import logging
import os
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from credit_risk.data.loader import TARGET, file_sha256
from credit_risk.modeling.evaluate import compute_metrics
from credit_risk.modeling.predict import run_inference
from credit_risk.modeling.train import read_model_metadata
from credit_risk.monitoring.drift import detected_features, drift_table, parameters
from credit_risk.simulation.scenarios import (
    SEGMENT_RULE,
    SYNTHETIC_LABELS,
    concept_segment,
    scenario_paths,
)
from credit_risk.validation.contracts import TRAINING, assert_valid

logger = logging.getLogger(__name__)

COMPARED_METRICS = ["roc_auc", "average_precision", "precision", "recall", "f1"]
ROC_AUC_DROP = 0.05  # indicador sugerido pela arquitetura; alertas com níveis na etapa 3
SYNTHETIC_METRICS_NOTE = "rótulos sintéticos; não é desempenho real"
STATS_FILE = "drift_stats.csv"
METRICS_FILE = "metrics.json"


class MonitoringInputError(ValueError):
    """Lote, manifesto ou referência ausentes ou divergentes do registrado."""


def load_scenario(simulation_dir: Path, scenario: str) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Lê o lote somente se o SHA-256 do CSV confere com o manifesto do cenário."""
    csv_path, manifest_file = scenario_paths(simulation_dir, scenario)
    try:
        manifest = json.loads(manifest_file.read_text("utf-8"))
        expected = manifest["output"]["sha256"]
    except FileNotFoundError as exc:
        raise MonitoringInputError(f"Manifesto do cenário não encontrado: {manifest_file}") from exc
    except (json.JSONDecodeError, KeyError, TypeError) as exc:
        raise MonitoringInputError(f"Manifesto do cenário ilegível: {manifest_file}") from exc
    if not csv_path.is_file():
        raise MonitoringInputError(f"Lote do cenário não encontrado: {csv_path}")
    if file_sha256(csv_path) != expected:
        raise MonitoringInputError(f"Lote diferente do registrado no manifesto: {csv_path}")
    return pd.read_csv(csv_path), manifest


def segment_metrics(batch: pd.DataFrame, scores: np.ndarray, threshold: float) -> dict[str, Any]:
    """Score médio previsto contra a taxa de inadimplência do lote no segmento do choque."""
    mask = concept_segment(batch).to_numpy()
    if not mask.any():
        return {"rule": SEGMENT_RULE, "rows": 0}
    metrics = compute_metrics(batch[TARGET].to_numpy()[mask], scores[mask], threshold)
    return {
        "rule": SEGMENT_RULE,
        "rows": int(mask.sum()),
        "mean_score": round(float(scores[mask].mean()), 4),
        "default_rate": metrics["observed_default_rate"],
        "predicted_default_rate": metrics["predicted_default_rate"],
        "precision": metrics["precision"],
        "recall": metrics["recall"],
    }


def evaluate_scenario(
    scenario: str,
    batch: pd.DataFrame,
    manifest: dict[str, Any],
    reference: pd.DataFrame,
    model_dir: Path,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Tabela de drift e métricas do modelo congelado para um lote."""
    predictions = run_inference(batch, model_dir)  # contrato antes de carregar o modelo
    metadata = read_model_metadata(model_dir)
    threshold = float(metadata["threshold"])
    scores = predictions["score"].to_numpy()
    table = drift_table(reference, batch)
    metrics = compute_metrics(batch[TARGET].to_numpy(), scores, threshold)
    baseline = metadata["metrics"]["evaluation"]
    delta = {
        name: None
        if metrics[name] is None or baseline[name] is None
        else round(metrics[name] - baseline[name], 4)
        for name in COMPARED_METRICS
    }
    label_source = manifest.get("label_source")
    result = {
        "scenario": scenario,
        "period": manifest.get("period"),
        "label_source": label_source,
        "batch_sha256": manifest["output"]["sha256"],
        "metrics": metrics,
        "baseline_evaluation": {name: baseline[name] for name in COMPARED_METRICS},
        "delta_vs_baseline": delta,
        "roc_auc_drop_indicator": None
        if delta["roc_auc"] is None
        else delta["roc_auc"] <= -ROC_AUC_DROP,
        "segment": segment_metrics(batch, scores, threshold),
        "drift_features": detected_features(table),
    }
    if label_source == SYNTHETIC_LABELS:
        result["metrics_note"] = SYNTHETIC_METRICS_NOTE
    logger.info(
        "monitoramento=concluido cenario=%s features_drift=%d roc_auc=%s",
        scenario,
        len(result["drift_features"]),
        metrics["roc_auc"],
    )
    return table, result


def summary_row(result: dict[str, Any], table: pd.DataFrame) -> dict[str, Any]:
    metrics = result["metrics"]
    return {
        "scenario": result["scenario"],
        "period": result["period"],
        "label_source": result["label_source"],
        "rows": metrics["rows"],
        "features_with_drift": len(result["drift_features"]),
        "drift_features": ";".join(result["drift_features"]),
        "max_psi": float(table["psi"].max()),
        "roc_auc": metrics["roc_auc"],
        "delta_roc_auc": result["delta_vs_baseline"]["roc_auc"],
        "recall": metrics["recall"],
        "observed_default_rate": metrics["observed_default_rate"],
        "predicted_default_rate": metrics["predicted_default_rate"],
        "segment_mean_score": result["segment"].get("mean_score"),
        "segment_default_rate": result["segment"].get("default_rate"),
    }


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _json(data: Any) -> str:
    return json.dumps(data, indent=2, ensure_ascii=False) + "\n"


def monitor_scenarios(
    scenarios: list[str],
    reference_path: Path,
    simulation_dir: Path,
    model_dir: Path,
    output_dir: Path,
) -> list[dict[str, Any]]:
    """Calcula tudo antes de gravar: uma falha em qualquer cenário não deixa saída parcial."""
    if not reference_path.is_file():
        raise MonitoringInputError(f"Referência não encontrada: {reference_path}")
    reference = pd.read_csv(reference_path)
    assert_valid(reference, TRAINING)
    loaded = {scenario: load_scenario(simulation_dir, scenario) for scenario in scenarios}
    evaluated = {
        scenario: evaluate_scenario(scenario, batch, manifest, reference, model_dir)
        for scenario, (batch, manifest) in loaded.items()
    }
    metadata = read_model_metadata(model_dir)
    config = {
        "reference": {
            "path": str(reference_path),
            "rows": len(reference),
            "sha256": file_sha256(reference_path),
        },
        "model": {"sha256": metadata["model_sha256"], "threshold": metadata["threshold"]},
        "scenarios": {
            scenario: result["batch_sha256"] for scenario, (_, result) in evaluated.items()
        },
        "parameters": parameters(),
        "roc_auc_drop_indicator": f"delta ROC-AUC <= -{ROC_AUC_DROP} vs avaliação do baseline",
        "versions": {pkg: version(pkg) for pkg in ("scipy", "numpy", "pandas", "scikit-learn")},
    }
    summary = [summary_row(result, table) for table, result in evaluated.values()]
    for scenario, (table, result) in evaluated.items():
        _atomic_write(
            output_dir / scenario / STATS_FILE, table.to_csv(index=False, lineterminator="\n")
        )
        _atomic_write(output_dir / scenario / METRICS_FILE, _json(result))
    _atomic_write(output_dir / "summary.json", _json(summary))
    _atomic_write(
        output_dir / "summary.csv", pd.DataFrame(summary).to_csv(index=False, lineterminator="\n")
    )
    _atomic_write(output_dir / "config.json", _json(config))
    return summary
