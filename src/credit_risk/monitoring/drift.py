"""Testes de data drift por feature: PSI (todas) e KS com correção de Holm (numéricas).

Parâmetros fixados antes da execução (tarefa 2.4); ver docs/drift.md.
"""

from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from credit_risk.data.preprocessing import CATEGORICAL_FEATURES, NUMERIC_FEATURES
from credit_risk.validation.contracts import CATEGORICAL_DOMAINS

N_BINS = 10  # decis da referência
EPSILON = 1e-4  # substitui proporções zero antes do logaritmo, nos dois lados
PSI_MODERATE = 0.10
PSI_SIGNIFICANT = 0.25
ALPHA = 0.05  # KS bilateral, Holm sobre as numéricas de cada cenário
NUMERIC = "numérica"
CATEGORICAL = "categórica"


def numeric_edges(reference: pd.Series, n_bins: int = N_BINS) -> np.ndarray:
    """Limites internos pelos quantis da referência; limites repetidos são unidos."""
    return np.unique(np.quantile(reference.to_numpy(), np.linspace(0, 1, n_bins + 1)[1:-1]))


def _numeric_proportions(values: pd.Series, edges: np.ndarray) -> np.ndarray:
    # Faixas (e[i-1], e[i]] com extremos abertos: -inf e +inf.
    bins = np.searchsorted(edges, values.to_numpy(), side="left")
    return np.bincount(bins, minlength=len(edges) + 1) / len(values)


def psi(expected: np.ndarray, actual: np.ndarray, epsilon: float = EPSILON) -> float:
    """PSI = soma (a - e) * ln(a / e), com proporções zero trocadas por `epsilon`."""
    e = np.where(expected == 0, epsilon, expected)
    a = np.where(actual == 0, epsilon, actual)
    return float(np.sum((a - e) * np.log(a / e)))


def psi_numeric(reference: pd.Series, batch: pd.Series) -> tuple[float, int]:
    edges = numeric_edges(reference)
    expected = _numeric_proportions(reference, edges)
    actual = _numeric_proportions(batch, edges)
    return psi(expected, actual), len(edges) + 1


def psi_categorical(reference: pd.Series, batch: pd.Series, categories: list[int]) -> float:
    def proportions(values: pd.Series) -> np.ndarray:
        return values.value_counts(normalize=True).reindex(categories, fill_value=0).to_numpy()

    return psi(proportions(reference), proportions(batch))


def psi_level(value: float) -> str:
    if value >= PSI_SIGNIFICANT:
        return "significativo"
    if value >= PSI_MODERATE:
        return "moderado"
    return "estável"


def holm(pvalues: list[float]) -> list[float]:
    """P-valores ajustados por Holm-Bonferroni, na ordem original."""
    m = len(pvalues)
    order = np.argsort(pvalues, kind="stable")
    adjusted = np.empty(m)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvalues[index]))
        adjusted[index] = running
    return adjusted.tolist()


def is_drift(feature_type: str, psi_value: float, ks_reject: bool | None) -> bool:
    """Numérica: KS rejeita após Holm e PSI >= 0,10. Categórica: PSI >= 0,10."""
    if feature_type == NUMERIC:
        return bool(ks_reject) and psi_value >= PSI_MODERATE
    return psi_value >= PSI_MODERATE


def _sig(value: float) -> float:
    return float(f"{value:.6g}")


def drift_table(reference: pd.DataFrame, batch: pd.DataFrame) -> pd.DataFrame:
    """Uma linha por feature do modelo, comparando o lote com a referência."""
    rows: list[dict[str, Any]] = []
    raw_pvalues: list[float] = []
    for column in NUMERIC_FEATURES:
        value, n_bins = psi_numeric(reference[column], batch[column])
        ks = ks_2samp(reference[column].to_numpy(), batch[column].to_numpy())
        raw_pvalues.append(float(ks.pvalue))
        rows.append(
            {
                "feature": column,
                "type": NUMERIC,
                "bins": n_bins,
                "psi": round(value, 6),
                "ks_statistic": round(float(ks.statistic), 6),
                "ks_pvalue": _sig(float(ks.pvalue)),
            }
        )
    adjusted = holm(raw_pvalues)
    for row, p_holm in zip(rows, adjusted, strict=True):
        row["ks_pvalue_holm"] = _sig(p_holm)
        row["ks_reject"] = p_holm < ALPHA
    for column in CATEGORICAL_FEATURES:
        categories = CATEGORICAL_DOMAINS[column]
        value = psi_categorical(reference[column], batch[column], categories)
        rows.append(
            {
                "feature": column,
                "type": CATEGORICAL,
                "bins": len(categories),
                "psi": round(value, 6),
                "ks_statistic": None,
                "ks_pvalue": None,
                "ks_pvalue_holm": None,
                "ks_reject": None,
            }
        )
    for row in rows:
        row["psi_level"] = psi_level(row["psi"])
        row["drift"] = is_drift(row["type"], row["psi"], row["ks_reject"])
        row["n_reference"] = len(reference)
        row["n_batch"] = len(batch)
    columns = [
        "feature",
        "type",
        "bins",
        "psi",
        "psi_level",
        "ks_statistic",
        "ks_pvalue",
        "ks_pvalue_holm",
        "ks_reject",
        "drift",
        "n_reference",
        "n_batch",
    ]
    return pd.DataFrame(rows, columns=columns)


def detected_features(table: pd.DataFrame) -> list[str]:
    return table.loc[table["drift"], "feature"].tolist()


def parameters() -> dict[str, Any]:
    return {
        "features": {NUMERIC: NUMERIC_FEATURES, CATEGORICAL: CATEGORICAL_FEATURES},
        "psi": {
            "numeric_bins": f"{N_BINS} faixas pelos decis da referência, extremos abertos, "
            "limites repetidos unidos",
            "categorical_bins": "uma faixa por categoria do domínio do contrato",
            "epsilon": EPSILON,
            "formula": "PSI = soma (a - e) * ln(a / e); proporção zero -> epsilon",
            "levels": {
                "estável": f"< {PSI_MODERATE}",
                "moderado": f"[{PSI_MODERATE}, {PSI_SIGNIFICANT})",
                "significativo": f">= {PSI_SIGNIFICANT}",
            },
            "note": "faixas heurísticas de mercado, não regra universal",
        },
        "ks": {
            "test": "scipy.stats.ks_2samp, bilateral, só numéricas",
            "multiple_testing": "Holm-Bonferroni por cenário",
            "alpha": ALPHA,
        },
        "drift_rule": {
            NUMERIC: f"KS rejeita após Holm e PSI >= {PSI_MODERATE}",
            CATEGORICAL: f"PSI >= {PSI_MODERATE}",
        },
    }
