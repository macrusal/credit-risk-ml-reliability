"""Unicidade de registros por combinações de quase-identificadores (tarefa 4.1).

Mede o tamanho das classes de equivalência (registros com a mesma combinação de atributos).
A saída é só agregada: nenhum registro, ID ou valor de classe é exposto. Os indicadores não
comprovam anonimização nem são probabilidades de reidentificação.
"""

import json
import os
from pathlib import Path
from typing import Any

import pandas as pd

from credit_risk.data.loader import RawSchemaError, file_sha256, read_batch_csv, read_raw_credit

AGE_BAND = "AGE_BAND"
# Faixas fixadas antes de qualquer medição (Etapa 4, D2); reutilizadas na 4.3.
AGE_BINS = [0, 21, 30, 40, 50, float("inf")]
# "<21" só por segurança: o contrato exige idade positiva e o mínimo observado é 21.
AGE_LABELS = ["<21", "21-29", "30-39", "40-49", "50+"]
Q1 = ["SEX", "EDUCATION", "MARRIAGE", "AGE"]
QUASI_IDENTIFIERS = {
    "Q1": Q1,
    "Q2": [*Q1, "LIMIT_BAL"],
    "Q3": ["SEX", "EDUCATION", "MARRIAGE", AGE_BAND],  # Q1 com idade generalizada
}
SMALL_CLASS_LIMITS = (5, 10)
NOTE = (
    "Indicadores de unicidade sobre os dados disponíveis; não comprovam anonimização nem "
    "representam probabilidades de reidentificação."
)


class PrivacyInputError(ValueError):
    """Entrada ausente, ilegível ou sem as colunas dos quase-identificadores."""


def age_band(age: pd.Series) -> pd.Series:
    return pd.cut(age, bins=AGE_BINS, labels=AGE_LABELS, right=False).astype(str)


def read_input(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise PrivacyInputError(f"arquivo não encontrado: {path}")
    try:
        if path.suffix.lower() == ".xls":
            return read_raw_credit(path)
        return read_batch_csv(path)
    except RawSchemaError as exc:
        raise PrivacyInputError(f"layout do arquivo bruto divergente: {path}") from exc
    except (pd.errors.EmptyDataError, pd.errors.ParserError) as exc:
        raise PrivacyInputError(f"arquivo ilegível: {path} ({type(exc).__name__})") from exc


def class_stats(df: pd.DataFrame, columns: list[str]) -> dict[str, Any]:
    """Estatísticas agregadas das classes de equivalência de `columns`."""
    sizes = df.groupby(columns, dropna=False, observed=True).size()
    per_record = sizes.repeat(sizes.to_numpy())  # tamanho da classe de cada registro
    n = len(df)
    stats: dict[str, Any] = {
        "columns": columns,
        "records": n,
        "classes": int(len(sizes)),
        "k_min": int(sizes.min()),
        "k_median_per_record": float(per_record.median()),
        "unique_records": int((sizes == 1).sum()),
        "unique_records_pct": round(100 * float((sizes == 1).sum()) / n, 2),
    }
    for limit in SMALL_CLASS_LIMITS:
        stats[f"records_in_classes_lt{limit}_pct"] = round(
            100 * float(sizes[sizes < limit].sum()) / n, 2
        )
    return stats


def reidentification_risk(df: pd.DataFrame) -> dict[str, dict[str, Any]]:
    needed = sorted({c for cols in QUASI_IDENTIFIERS.values() for c in cols} - {AGE_BAND})
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise PrivacyInputError(f"colunas ausentes: {', '.join(missing)}")
    if df.empty:
        raise PrivacyInputError("entrada sem registros")
    data = df[needed].assign(**{AGE_BAND: age_band(df["AGE"])})  # cópia; a origem não muda
    return {name: class_stats(data, cols) for name, cols in QUASI_IDENTIFIERS.items()}


def write_report(path: Path, input_path: Path, results: dict[str, dict[str, Any]]) -> dict:
    payload = {
        "input": input_path.name,
        "input_sha256": file_sha256(input_path),
        "age_bands": AGE_LABELS[1:],
        "quasi_identifiers": QUASI_IDENTIFIERS,
        "results": results,
        "note": NOTE,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    return payload
