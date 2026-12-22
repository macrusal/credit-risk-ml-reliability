"""Lotes simulados a partir do holdout de produção (Etapa 2). Tarefa 2.1: controle."""

import json
import logging
import os
from pathlib import Path
from typing import Any

import pandas as pd

from credit_risk.data.loader import TARGET, file_sha256
from credit_risk.data.prepare import PARTITION_PATHS
from credit_risk.validation.contracts import INFERENCE, TRAINING, assert_valid

logger = logging.getLogger(__name__)

CONTROL = "control"
# Cenário -> período simulado. Não são coortes temporais reais.
SCENARIOS = {CONTROL: "M1"}
DEFAULT_ROWS = 3_000
CONTROL_METHOD = "amostra aleatória simples sem reposição; sem alteração de features ou rótulos"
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


def build_control_batch(
    source: pd.DataFrame, seed: int, n_rows: int = DEFAULT_ROWS
) -> pd.DataFrame:
    """Amostra `n_rows` linhas inteiras da origem, sem reposição e sem alterar valores."""
    assert_valid(source, TRAINING)  # a origem precisa ter rótulos observados válidos
    if len(source) < n_rows:
        raise SimulationInputError(f"Origem com {len(source)} linhas; são necessárias {n_rows}")
    batch = source.sample(n=n_rows, replace=False, random_state=seed).reset_index(drop=True)
    assert_valid(batch, TRAINING)
    assert_valid(batch.drop(columns=[TARGET]), INFERENCE)
    return batch


def scenario_paths(output_dir: Path, scenario: str) -> tuple[Path, Path]:
    return output_dir / f"{scenario}.csv", output_dir / f"{scenario}_manifest.json"


def _atomic_write(path: Path, text: str) -> None:
    tmp = path.with_name(f"{path.name}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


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
    batch = build_control_batch(source, seed, n_rows)
    csv_path, manifest_file = scenario_paths(output_dir, scenario)
    output_dir.mkdir(parents=True, exist_ok=True)
    _atomic_write(csv_path, batch.to_csv(index=False, lineterminator="\n"))
    defaults = int(batch[TARGET].sum())
    manifest = {
        "scenario": scenario,
        "period": SCENARIOS[scenario],
        "simulated": True,
        "seed": seed,
        "rows": len(batch),
        "defaults": defaults,
        "default_rate": round(defaults / len(batch), 4),
        "method": CONTROL_METHOD,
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
