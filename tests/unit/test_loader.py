import hashlib
from pathlib import Path

import pandas as pd
import pytest

from credit_risk.data.loader import (
    RAW_COLUMNS,
    RAW_TARGET,
    TARGET,
    RawSchemaError,
    file_sha256,
    read_raw_credit,
    standardize_columns,
    validate_raw_columns,
)


def _raw_frame() -> pd.DataFrame:
    return pd.DataFrame([[1] * len(RAW_COLUMNS)], columns=RAW_COLUMNS)


def test_file_sha256_matches_hashlib(tmp_path: Path) -> None:
    payload = b"synthetic" * 1000
    path = tmp_path / "sample.bin"
    path.write_bytes(payload)
    assert file_sha256(path, chunk_size=64) == hashlib.sha256(payload).hexdigest()


def test_validate_raw_columns_accepts_expected_layout() -> None:
    validate_raw_columns(_raw_frame())


def test_validate_raw_columns_rejects_missing_column() -> None:
    with pytest.raises(RawSchemaError, match="LIMIT_BAL"):
        validate_raw_columns(_raw_frame().drop(columns=["LIMIT_BAL"]))


def test_validate_raw_columns_rejects_unexpected_column() -> None:
    df = _raw_frame().assign(EXTRA=0)
    with pytest.raises(RawSchemaError, match="EXTRA"):
        validate_raw_columns(df)


def test_standardize_columns_renames_target() -> None:
    df = standardize_columns(_raw_frame())
    assert TARGET in df.columns
    assert RAW_TARGET not in df.columns


def test_read_raw_credit_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        read_raw_credit(tmp_path / "absent.xls")
