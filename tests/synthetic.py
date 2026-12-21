"""Gerador de dados sintéticos no layout padronizado do loader (sem dados reais)."""

import numpy as np
import pandas as pd

from credit_risk.data.loader import (
    BILL_AMT_COLUMNS,
    FEATURE_COLUMNS,
    ID_COLUMN,
    PAY_AMT_COLUMNS,
    PAY_STATUS_COLUMNS,
    TARGET,
)


def synthetic_valid_frame(n: int = 50, seed: int = 0) -> pd.DataFrame:
    """Lote int64 que respeita o contrato, só com códigos documentados."""
    rng = np.random.default_rng(seed)
    data: dict[str, np.ndarray] = {
        ID_COLUMN: np.arange(1, n + 1),
        "LIMIT_BAL": rng.integers(1, 50, n) * 10_000,
        "SEX": rng.choice([1, 2], n),
        "EDUCATION": rng.choice([1, 2, 3, 4], n),
        "MARRIAGE": rng.choice([1, 2, 3], n),
        "AGE": rng.integers(21, 70, n),
    }
    data |= {col: rng.choice([-1, 1, 2], n) for col in PAY_STATUS_COLUMNS}
    data |= {col: rng.integers(-1_000, 100_000, n) for col in BILL_AMT_COLUMNS}
    data |= {col: rng.integers(0, 50_000, n) for col in PAY_AMT_COLUMNS}
    data[TARGET] = rng.choice([0, 1], n)
    return pd.DataFrame(data).astype("int64")


def synthetic_raw_frame(
    seed: int = 0, n_unique: int = 1_000, n_duplicates: int = 20
) -> pd.DataFrame:
    """Linhas únicas (~25% positivas) + cópias das primeiras `n_duplicates` com outro ID."""
    rng = np.random.default_rng(seed)
    features = rng.integers(0, 10_000, size=(n_unique, len(FEATURE_COLUMNS)))
    df = pd.DataFrame(features, columns=FEATURE_COLUMNS)
    df[TARGET] = (rng.random(n_unique) < 0.25).astype(int)
    copies = df.head(n_duplicates).copy()
    df = pd.concat([df, copies], ignore_index=True)
    df.insert(0, ID_COLUMN, np.arange(1, len(df) + 1))
    return df
