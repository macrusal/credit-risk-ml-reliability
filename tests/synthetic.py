"""Gerador de dados sintéticos no layout padronizado do loader (sem dados reais)."""

import numpy as np
import pandas as pd

from credit_risk.data.loader import FEATURE_COLUMNS, ID_COLUMN, TARGET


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
