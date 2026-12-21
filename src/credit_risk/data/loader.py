"""Carga do dataset bruto UCI Default of Credit Card Clients (id 350)."""

import hashlib
from pathlib import Path

import pandas as pd

RAW_TARGET = "default payment next month"
TARGET = "default"
ID_COLUMN = "ID"

PAY_STATUS_COLUMNS = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
BILL_AMT_COLUMNS = [f"BILL_AMT{i}" for i in range(1, 7)]
PAY_AMT_COLUMNS = [f"PAY_AMT{i}" for i in range(1, 7)]
FEATURE_COLUMNS = [
    "LIMIT_BAL",
    "SEX",
    "EDUCATION",
    "MARRIAGE",
    "AGE",
    *PAY_STATUS_COLUMNS,
    *BILL_AMT_COLUMNS,
    *PAY_AMT_COLUMNS,
]
RAW_COLUMNS = [ID_COLUMN, *FEATURE_COLUMNS, RAW_TARGET]


class RawSchemaError(ValueError):
    """Colunas do arquivo bruto não correspondem ao layout esperado."""


def file_sha256(path: Path, chunk_size: int = 1 << 20) -> str:
    """Retorna o SHA-256 hexadecimal do arquivo, lido em blocos."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def validate_raw_columns(df: pd.DataFrame) -> None:
    """Exige exatamente as colunas do layout UCI, sem ausentes nem extras."""
    missing = [col for col in RAW_COLUMNS if col not in df.columns]
    unexpected = [col for col in df.columns if col not in RAW_COLUMNS]
    if missing or unexpected:
        raise RawSchemaError(f"Colunas ausentes: {missing}; colunas inesperadas: {unexpected}")


def standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Renomeia o alvo para um nome curto, sem espaços."""
    return df.rename(columns={RAW_TARGET: TARGET})


def read_batch_csv(path: Path) -> pd.DataFrame:
    """Lê um lote CSV sem conversão de tipos; tipos inesperados ficam para o contrato."""
    if not path.is_file():
        raise FileNotFoundError(f"Lote não encontrado: {path}")
    return pd.read_csv(path)


def read_raw_credit(path: Path) -> pd.DataFrame:
    """Lê o .xls original; a 1ª linha (X1..X23, Y) é descartada e a 2ª vira cabeçalho."""
    if not path.is_file():
        raise FileNotFoundError(f"Dataset bruto não encontrado: {path}")
    df = pd.read_excel(path, header=1, engine="xlrd")
    validate_raw_columns(df)
    return standardize_columns(df)
