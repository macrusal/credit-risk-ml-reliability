"""Sensibilidade dos resultados de drift à seed da simulação (tarefa 2.6).

Para cada seed, os lotes M1–M4 são gerados em memória com os mesmos mecanismos e parâmetros
congelados, a regra de drift da tarefa 2.4 é aplicada e o modelo congelado é avaliado.
Os resultados oficiais continuam sendo os da seed 42; esta análise só mede a variação.
"""

import json
import os
from importlib.metadata import version
from pathlib import Path
from typing import Any

import pandas as pd

from credit_risk.data.loader import TARGET, file_sha256
from credit_risk.modeling.evaluate import compute_metrics
from credit_risk.modeling.train import load_model, predict_scores, read_model_metadata
from credit_risk.monitoring.drift import detected_features, drift_table, parameters
from credit_risk.monitoring.scenario_report import ROC_AUC_DROP, MonitoringInputError
from credit_risk.simulation.scenarios import (
    DEFAULT_ROWS,
    DRIFT_FEATURES,
    OBSERVED_LABELS,
    SCENARIOS,
    SYNTHETIC_LABELS,
    ScenarioSpec,
    build_concept_batch,
    build_control_batch,
    build_drift_batch,
)
from credit_risk.validation.contracts import TRAINING, assert_valid

DEFAULT_SEEDS = 20  # seeds 1..N; a seed oficial 42 fica fora
RUNS_FILE = "runs.csv"
SUMMARY_FILE = "summary.csv"
CONFIG_FILE = "config.json"


def scenario_batch(
    spec: ScenarioSpec, source: pd.DataFrame, seed: int, n_rows: int
) -> pd.DataFrame:
    """Mesmo lote que `simulate` geraria com esta seed, sem gravar nada."""
    if spec.label_shock is not None:
        return build_concept_batch(source, seed, spec.label_shock, n_rows)[0]
    if spec.intensity is not None:
        return build_drift_batch(source, seed, spec.intensity, n_rows)
    return build_control_batch(source, seed, n_rows)


def run_seeds(
    source: pd.DataFrame, reference: pd.DataFrame, model_dir: Path, seeds: list[int], n_rows: int
) -> pd.DataFrame:
    """Uma linha por (seed, cenário) com features detectadas e métricas do modelo congelado."""
    metadata = read_model_metadata(model_dir)
    threshold = float(metadata["threshold"])
    baseline_auc = metadata["metrics"]["evaluation"]["roc_auc"]
    pipeline = load_model(model_dir)  # hash verificado uma vez; lotes validados pelos builders
    rows: list[dict[str, Any]] = []
    for seed in seeds:
        for scenario, spec in SCENARIOS.items():
            batch = scenario_batch(spec, source, seed, n_rows)
            table = drift_table(reference, batch)
            features = detected_features(table)
            scores = predict_scores(pipeline, batch.drop(columns=[TARGET]))
            metrics = compute_metrics(batch[TARGET].to_numpy(), scores, threshold)
            delta = round(metrics["roc_auc"] - baseline_auc, 4)
            rows.append(
                {
                    "seed": seed,
                    "scenario": scenario,
                    "period": spec.period,
                    "label_source": SYNTHETIC_LABELS
                    if spec.label_shock is not None
                    else OBSERVED_LABELS,
                    "features_with_drift": len(features),
                    "drift_features": ";".join(features),
                    **{f"{column}_drift": column in features for column in DRIFT_FEATURES},
                    "other_features_drift": len(set(features) - set(DRIFT_FEATURES)),
                    "max_psi": float(table["psi"].max()),
                    "roc_auc": metrics["roc_auc"],
                    "delta_roc_auc": delta,
                    "roc_auc_drop_indicator": delta <= -ROC_AUC_DROP,
                    "default_rate": metrics["observed_default_rate"],
                }
            )
    return pd.DataFrame(rows)


def summarize(runs: pd.DataFrame) -> pd.DataFrame:
    """Taxas por cenário sobre as seeds (frações de seeds, não probabilidades populacionais)."""
    summary = []
    for scenario, group in runs.groupby("scenario", sort=False):
        target_flags = group[[f"{c}_drift" for c in DRIFT_FEATURES]]
        summary.append(
            {
                "scenario": scenario,
                "period": group["period"].iloc[0],
                "label_source": group["label_source"].iloc[0],
                "seeds": len(group),
                "any_drift_rate": round(float((group["features_with_drift"] > 0).mean()), 4),
                **{
                    f"{c}_detection_rate": round(float(group[f"{c}_drift"].mean()), 4)
                    for c in DRIFT_FEATURES
                },
                "both_targets_rate": round(float(target_flags.all(axis=1).mean()), 4),
                "other_features_rate": round(float((group["other_features_drift"] > 0).mean()), 4),
                "roc_auc_drop_rate": round(float(group["roc_auc_drop_indicator"].mean()), 4),
                "roc_auc_min": float(group["roc_auc"].min()),
                "roc_auc_median": round(float(group["roc_auc"].median()), 4),
                "roc_auc_max": float(group["roc_auc"].max()),
            }
        )
    return pd.DataFrame(summary)


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def sensitivity_analysis(
    source_path: Path,
    reference_path: Path,
    model_dir: Path,
    output_dir: Path,
    n_seeds: int = DEFAULT_SEEDS,
    n_rows: int = DEFAULT_ROWS,
) -> pd.DataFrame:
    """Executa todas as seeds antes de gravar; `source_path` já deve estar verificado."""
    if n_seeds < 1:
        raise MonitoringInputError(f"Número de seeds deve ser positivo: {n_seeds}")
    if not reference_path.is_file():
        raise MonitoringInputError(f"Referência não encontrada: {reference_path}")
    reference = pd.read_csv(reference_path)
    assert_valid(reference, TRAINING)
    source = pd.read_csv(source_path)
    seeds = list(range(1, n_seeds + 1))
    runs = run_seeds(source, reference, model_dir, seeds, n_rows)
    summary = summarize(runs)
    metadata = read_model_metadata(model_dir)
    config = {
        "seeds": seeds,
        "rows": n_rows,
        "official_seed": 42,
        "note": "resultados oficiais com seed 42; esta análise mede a variação entre seeds "
        "com parâmetros congelados (k, p, segmento, limiares)",
        "scenarios": {
            name: {"period": spec.period, "k": spec.intensity, "p": spec.label_shock}
            for name, spec in SCENARIOS.items()
        },
        "source": {"path": str(source_path), "sha256": file_sha256(source_path)},
        "reference": {"path": str(reference_path), "sha256": file_sha256(reference_path)},
        "model": {"sha256": metadata["model_sha256"], "threshold": metadata["threshold"]},
        "parameters": parameters(),
        "versions": {pkg: version(pkg) for pkg in ("scipy", "numpy", "pandas", "scikit-learn")},
    }
    _atomic_write(output_dir / RUNS_FILE, runs.to_csv(index=False, lineterminator="\n"))
    _atomic_write(output_dir / SUMMARY_FILE, summary.to_csv(index=False, lineterminator="\n"))
    _atomic_write(output_dir / CONFIG_FILE, json.dumps(config, indent=2, ensure_ascii=False) + "\n")
    return summary
