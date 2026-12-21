"""Seleção de features e pré-processamento do baseline (ver docs/model.md)."""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from credit_risk.data.loader import BILL_AMT_COLUMNS, PAY_AMT_COLUMNS, PAY_STATUS_COLUMNS
from credit_risk.validation.contracts import CATEGORICAL_DOMAINS

# Atributos demográficos fora do modelo (decisão de Marcelo); permanecem nos dados para
# auditoria por grupo. Excluí-los não garante ausência de viés (proxies).
EXCLUDED_FEATURES = ["SEX", "MARRIAGE", "AGE"]
CATEGORICAL_FEATURES = ["EDUCATION", *PAY_STATUS_COLUMNS]
NUMERIC_FEATURES = ["LIMIT_BAL", *BILL_AMT_COLUMNS, *PAY_AMT_COLUMNS]
MODEL_FEATURES = [*CATEGORICAL_FEATURES, *NUMERIC_FEATURES]


def build_preprocessor() -> ColumnTransformer:
    """One-hot com categorias fixas do contrato (códigos não documentados como categorias
    próprias, sem agrupamento nem ordem) e padronização das numéricas."""
    encoder = OneHotEncoder(
        categories=[CATEGORICAL_DOMAINS[col] for col in CATEGORICAL_FEATURES],
        handle_unknown="error",
        sparse_output=False,
    )
    return ColumnTransformer(
        [
            ("categorical", encoder, CATEGORICAL_FEATURES),
            ("numeric", StandardScaler(), NUMERIC_FEATURES),
        ],
        remainder="drop",
    )


def model_input(df: pd.DataFrame) -> pd.DataFrame:
    """Apenas as colunas usadas pelo modelo (sem ID, alvo e atributos excluídos)."""
    return df[MODEL_FEATURES]
