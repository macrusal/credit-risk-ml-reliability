"""Lotes simulados a partir do holdout de produção (Etapa 2): controle (2.1) e data drift (2.2)."""

import json
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from credit_risk.data.loader import TARGET, file_sha256
from credit_risk.data.prepare import PARTITION_PATHS
from credit_risk.validation.contracts import INFERENCE, TRAINING, assert_valid

logger = logging.getLogger(__name__)

CONTROL = "control"
DATA_DRIFT_LIGHT = "data_drift_light"
DATA_DRIFT_STRONG = "data_drift_strong"
DEFAULT_ROWS = 3_000
CONTROL_METHOD = "amostra aleatória simples sem reposição; sem alteração de features ou rótulos"
# Data drift: reponderação de linhas inteiras pelas features-alvo (nunca pelo alvo).
DRIFT_FEATURES = ["LIMIT_BAL", "PAY_AMT1"]
DRIFT_METHOD = (
    "amostra ponderada sem reposição de linhas inteiras; sem alteração de features ou rótulos"
)
DRIFT_WEIGHTS = "w = exp(-k * r), r = média dos percentis (rank pct, empates pela média) de "
DESCRIPTIVE_NOTE = "estatística descritiva; não é teste de drift"


@dataclass(frozen=True)
class ScenarioSpec:
    period: str  # período simulado; não são coortes temporais reais
    intensity: float | None = None  # k da reponderação; None = controle sem reponderação


SCENARIOS = {
    CONTROL: ScenarioSpec("M1"),
    DATA_DRIFT_LIGHT: ScenarioSpec("M2", intensity=1.0),
    DATA_DRIFT_STRONG: ScenarioSpec("M3", intensity=3.0),
}
DRIFT_ASSESSMENT = "não avaliado (testes estatísticos na tarefa 2.4)"
SIMULATION_NOTE = (
    "Período simulado a partir do holdout de produção; não representa coorte temporal real."
)


class SimulationInputError(ValueError):
    """Origem, manifesto da separação ou destino inadequados para a simulação."""


def verify_production_source(source_path: Path, split_manifest: Path) -> dict[str, Any]:
    """Confere que a origem é a partição de produção registrada no manifesto da separação."""
    try:
        production = json.loads(split_manifest.read_text("utf-8"))["partitions"]["production"]
        expected = production["sha256"]
    except FileNotFoundError as exc:
        raise SimulationInputError(
            f"Manifesto da separação não encontrado: {split_manifest}"
        ) from exc
    except (json.JSONDecodeError, KeyError, TypeError) as exc:
        raise SimulationInputError(f"Manifesto da separação ilegível: {split_manifest}") from exc
    if not source_path.is_file():
        raise SimulationInputError(f"Origem não encontrada: {source_path}")
    if file_sha256(source_path) != expected:
        raise SimulationInputError(
            "Origem diferente da partição de produção registrada no manifesto da separação"
        )
    return production


def protected_dirs(split_manifest: Path) -> list[Path]:
    """Diretórios do bruto e das partições originais, que a simulação não pode alterar."""
    data_root = split_manifest.parent
    return [data_root / "raw", *(data_root / path.parent for path in PARTITION_PATHS.values())]


def check_output_dir(output_dir: Path, split_manifest: Path) -> None:
    target = output_dir.resolve()
    for protected in protected_dirs(split_manifest):
        if target.is_relative_to(protected.resolve()):
            raise SimulationInputError(f"Destino dentro de dados originais: {output_dir}")


def _check_source(source: pd.DataFrame, n_rows: int) -> None:
    assert_valid(source, TRAINING)  # a origem precisa ter rótulos observados válidos
    if len(source) < n_rows:
        raise SimulationInputError(f"Origem com {len(source)} linhas; são necessárias {n_rows}")


def _check_batch(batch: pd.DataFrame) -> pd.DataFrame:
    assert_valid(batch, TRAINING)
    assert_valid(batch.drop(columns=[TARGET]), INFERENCE)
    return batch


def build_control_batch(
    source: pd.DataFrame, seed: int, n_rows: int = DEFAULT_ROWS
) -> pd.DataFrame:
    """Amostra `n_rows` linhas inteiras da origem, sem reposição e sem alterar valores."""
    _check_source(source, n_rows)
    batch = source.sample(n=n_rows, replace=False, random_state=seed).reset_index(drop=True)
    return _check_batch(batch)


def drift_weights(features: pd.DataFrame, intensity: float) -> np.ndarray:
    """Probabilidades de seleção a partir só das features recebidas: exp(-k * percentil médio)."""
    if intensity <= 0:
        raise SimulationInputError(f"Intensidade deve ser positiva: {intensity}")
    score = features.rank(pct=True).mean(axis=1).to_numpy()
    weights = np.exp(-intensity * score)
    return weights / weights.sum()


def build_drift_batch(
    source: pd.DataFrame, seed: int, intensity: float, n_rows: int = DEFAULT_ROWS
) -> pd.DataFrame:
    """Amostra ponderada sem reposição que favorece valores baixos de DRIFT_FEATURES."""
    _check_source(source, n_rows)
    probabilities = drift_weights(source[DRIFT_FEATURES], intensity)
    rng = np.random.default_rng(seed)
    positions = rng.choice(len(source), size=n_rows, replace=False, p=probabilities)
    return _check_batch(source.iloc[positions].reset_index(drop=True))


def describe_shift(source: pd.DataFrame, batch: pd.DataFrame) -> dict[str, Any]:
    """Médias e medianas das features-alvo na origem e no lote (descritivo)."""
    stats = {
        column: {
            f"{name}_{stat}": round(float(getattr(frame[column], stat)()), 2)
            for name, frame in (("source", source), ("batch", batch))
            for stat in ("median", "mean")
        }
        for column in DRIFT_FEATURES
    }
    return {**stats, "note": DESCRIPTIVE_NOTE}


def scenario_paths(output_dir: Path, scenario: str) -> tuple[Path, Path]:
    return output_dir / f"{scenario}.csv", output_dir / f"{scenario}_manifest.json"


def _atomic_write(path: Path, text: str) -> None:
    tmp = path.with_name(f"{path.name}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _drift_fields(spec: ScenarioSpec, source: pd.DataFrame, batch: pd.DataFrame) -> dict:
    """Campos extras dos cenários de data drift (o manifesto do controle não muda)."""
    if spec.intensity is None:
        return {}
    return {
        "method": DRIFT_METHOD,
        "target_features": DRIFT_FEATURES,
        "intensity_k": spec.intensity,
        "weights": DRIFT_WEIGHTS + " e ".join(DRIFT_FEATURES) + " na origem; independe do alvo",
        "descriptive_shift": describe_shift(source, batch),
    }


def write_scenario(
    source_path: Path,
    source: pd.DataFrame,
    output_dir: Path,
    split_manifest: Path,
    seed: int,
    n_rows: int = DEFAULT_ROWS,
    scenario: str = CONTROL,
) -> dict[str, Any]:
    """Gera o lote do cenário e o manifesto (sem data de criação, para ser reproduzível)."""
    if scenario not in SCENARIOS:
        raise SimulationInputError(f"Cenário desconhecido: {scenario}")
    check_output_dir(output_dir, split_manifest)
    spec = SCENARIOS[scenario]
    if spec.intensity is None:
        batch = build_control_batch(source, seed, n_rows)
    else:
        batch = build_drift_batch(source, seed, spec.intensity, n_rows)
    csv_path, manifest_file = scenario_paths(output_dir, scenario)
    output_dir.mkdir(parents=True, exist_ok=True)
    _atomic_write(csv_path, batch.to_csv(index=False, lineterminator="\n"))
    defaults = int(batch[TARGET].sum())
    manifest = {
        "scenario": scenario,
        "period": spec.period,
        "simulated": True,
        "seed": seed,
        "rows": len(batch),
        "defaults": defaults,
        "default_rate": round(defaults / len(batch), 4),
        "method": CONTROL_METHOD,
        **_drift_fields(spec, source, batch),
        "source": {
            "path": str(source_path),
            "rows": len(source),
            "sha256": file_sha256(source_path),
        },
        "output": {"path": str(csv_path), "sha256": file_sha256(csv_path)},
        "contracts": {TRAINING: "válido", INFERENCE: "válido"},
        "drift_assessment": DRIFT_ASSESSMENT,
        "note": SIMULATION_NOTE,
    }
    _atomic_write(manifest_file, json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    logger.info(
        "simulacao=concluida cenario=%s periodo=%s linhas=%d",
        scenario,
        manifest["period"],
        len(batch),
    )
    return manifest
