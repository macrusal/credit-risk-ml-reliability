"""EDA reproduzível: apenas estatísticas agregadas, nenhuma linha individual."""

from pathlib import Path
from typing import Any

import pandas as pd

from credit_risk.data.loader import (
    BILL_AMT_COLUMNS,
    ID_COLUMN,
    PAY_AMT_COLUMNS,
    PAY_STATUS_COLUMNS,
    TARGET,
    file_sha256,
)

# Codificação documentada no artigo/UCI (ver docs/dataset.md).
DOCUMENTED_CODES: dict[str, set[int]] = {
    "SEX": {1, 2},
    "EDUCATION": {1, 2, 3, 4},
    "MARRIAGE": {1, 2, 3},
    **{col: {-1, *range(1, 10)} for col in PAY_STATUS_COLUMNS},
}
NUMERIC_COLUMNS = ["LIMIT_BAL", "AGE", *BILL_AMT_COLUMNS, *PAY_AMT_COLUMNS]
PERCENTILES = [0.01, 0.25, 0.5, 0.75, 0.99]


def summarize_quality(df: pd.DataFrame) -> dict[str, Any]:
    """Esquema, nulos e duplicidades (com e sem ID; com e sem alvo)."""
    without_id = df.drop(columns=[ID_COLUMN])
    features_only = without_id.drop(columns=[TARGET])
    return {
        "rows": len(df),
        "columns": df.shape[1],
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "nulls": {col: int(n) for col, n in df.isna().sum().items()},
        "duplicate_ids": int(df[ID_COLUMN].duplicated().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "duplicate_rows_excluding_id": int(without_id.duplicated().sum()),
        "duplicate_features_excluding_id_and_target": int(features_only.duplicated().sum()),
    }


def summarize_target(df: pd.DataFrame) -> dict[str, Any]:
    counts = df[TARGET].value_counts().sort_index()
    return {
        "column": TARGET,
        "positive_class": 1,
        "counts": {str(k): int(v) for k, v in counts.items()},
        "default_rate": round(float(df[TARGET].mean()), 4),
    }


def summarize_categoricals(df: pd.DataFrame) -> dict[str, Any]:
    """Contagem e taxa de inadimplência por código; destaca códigos não documentados."""
    summary: dict[str, Any] = {}
    for col, documented in DOCUMENTED_CODES.items():
        grouped = df.groupby(col)[TARGET]
        counts = grouped.size().sort_index()
        rates = grouped.mean().sort_index()
        undocumented = {str(code): int(n) for code, n in counts.items() if code not in documented}
        summary[col] = {
            "counts": {str(code): int(n) for code, n in counts.items()},
            "default_rate": {str(code): round(float(r), 4) for code, r in rates.items()},
            "undocumented_codes": undocumented,
            "undocumented_total": sum(undocumented.values()),
        }
    return summary


def summarize_numerics(df: pd.DataFrame) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for col in NUMERIC_COLUMNS:
        series = df[col]
        quantiles = series.quantile(PERCENTILES)
        summary[col] = {
            "min": float(series.min()),
            **{f"p{round(q * 100)}": float(v) for q, v in quantiles.items()},
            "max": float(series.max()),
            "mean": round(float(series.mean()), 2),
            "std": round(float(series.std()), 2),
            "negatives": int((series < 0).sum()),
            "zeros": int((series == 0).sum()),
        }
    return summary


def run_eda(df: pd.DataFrame, source: Path) -> dict[str, Any]:
    return {
        "source": {
            "path": str(source),
            "sha256": file_sha256(source),
            "bytes": source.stat().st_size,
        },
        "quality": summarize_quality(df),
        "target": summarize_target(df),
        "categoricals": summarize_categoricals(df),
        "numerics": summarize_numerics(df),
    }


def format_summary(summary: dict[str, Any]) -> str:
    """Resumo curto para o terminal."""
    quality, target = summary["quality"], summary["target"]
    lines = [
        f"Fonte: {summary['source']['path']} (sha256 {summary['source']['sha256']})",
        f"Linhas x colunas: {quality['rows']} x {quality['columns']}",
        f"Nulos: {sum(quality['nulls'].values())}",
        f"IDs duplicados: {quality['duplicate_ids']}",
        f"Linhas duplicadas sem ID: {quality['duplicate_rows_excluding_id']}",
        f"Alvo {target['column']}: {target['counts']} (taxa {target['default_rate']:.2%})",
        "Códigos não documentados:",
    ]
    for col, info in summary["categoricals"].items():
        if info["undocumented_total"]:
            lines.append(f"  {col}: {info['undocumented_codes']}")
    return "\n".join(lines)
