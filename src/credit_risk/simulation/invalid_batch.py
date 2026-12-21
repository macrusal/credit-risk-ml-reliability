"""Lote inválido reproduzível para demonstrar o bloqueio da inferência (tarefa 1.4)."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from credit_risk.data.loader import ID_COLUMN, file_sha256
from credit_risk.validation.contracts import INFERENCE, assert_valid

DEFAULT_ROWS = 200
UNEXPECTED_COLUMN = "SCORE_EXTERNO"
# Alterações injetadas (linhas/colunas modificadas), não ocorrências reportadas pelo Pandera:
# nulos também geram erro de tipo, e cada par de IDs duplicados envolve duas linhas.
INJECTIONS = {
    "EDUCATION=7": 5,
    "LIMIT_BAL=-1": 5,
    "PAY_AMT1=nulo": 5,
    "ID duplicado (pares)": 2,
    f"coluna extra {UNEXPECTED_COLUMN}": 1,
}


def build_invalid_batch(
    source: pd.DataFrame, seed: int, n_rows: int = DEFAULT_ROWS
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Amostra `n_rows` linhas da origem válida e injeta violações em linhas distintas."""
    assert_valid(source, INFERENCE)  # a origem precisa ser válida antes da injeção
    if len(source) < n_rows:
        raise ValueError(f"Origem com {len(source)} linhas; são necessárias {n_rows}")
    batch = source.sample(n=n_rows, random_state=seed).reset_index(drop=True)
    # Posições distintas: 5 + 5 + 5 linhas alteradas, 2 linhas recebem o ID de 2 "doadoras".
    order = np.random.default_rng(seed).permutation(n_rows)
    education, limit, nulls, duplicated, donors = np.split(order[:19], [5, 10, 15, 17])
    batch.loc[education, "EDUCATION"] = 7
    batch.loc[limit, "LIMIT_BAL"] = -1
    batch["PAY_AMT1"] = batch["PAY_AMT1"].astype("float64")
    batch.loc[nulls, "PAY_AMT1"] = np.nan
    batch.loc[duplicated, ID_COLUMN] = batch.loc[donors, ID_COLUMN].to_numpy()
    batch[UNEXPECTED_COLUMN] = 0
    return batch, dict(INJECTIONS)


def manifest_path(output: Path) -> Path:
    return output.with_name(f"{output.stem}_manifest.json")


def write_invalid_batch(
    source_path: Path, source: pd.DataFrame, output: Path, seed: int
) -> dict[str, Any]:
    batch, injected = build_invalid_batch(source, seed)
    output.parent.mkdir(parents=True, exist_ok=True)
    batch.to_csv(output, index=False, lineterminator="\n")
    manifest = {
        "seed": seed,
        "rows": len(batch),
        "source": {"path": str(source_path), "sha256": file_sha256(source_path)},
        "output": {"path": str(output), "sha256": file_sha256(output)},
        "injected": injected,
        "note": "Contagens de alterações injetadas; o relatório do contrato conta ocorrências.",
    }
    manifest_path(output).write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", "utf-8"
    )
    return manifest
