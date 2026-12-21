"""Verifica o arquivo bruto real; pulado quando data/raw não contém o dataset."""

from pathlib import Path

import pytest

from credit_risk.data.loader import FEATURE_COLUMNS, ID_COLUMN, TARGET, file_sha256, read_raw_credit

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_PATH = PROJECT_ROOT / "data" / "raw" / "default of credit card clients.xls"
EXPECTED_SHA256 = "30c6be3abd8dcfd3e6096c828bad8c2f011238620f5369220bd60cfc82700933"

pytestmark = pytest.mark.skipif(
    not RAW_PATH.is_file(), reason="dataset bruto ausente em data/raw (ver docs/dataset.md)"
)


def test_raw_file_hash_matches_registered() -> None:
    assert file_sha256(RAW_PATH) == EXPECTED_SHA256


def test_raw_dataset_layout_and_target() -> None:
    df = read_raw_credit(RAW_PATH)
    assert list(df.columns) == [ID_COLUMN, *FEATURE_COLUMNS, TARGET]
    assert df.shape == (30_000, 25)
    assert df[ID_COLUMN].is_unique
    assert not df.isna().any().any()
    assert set(df[TARGET].unique()) == {0, 1}
    assert df[TARGET].value_counts().to_dict() == {0: 23_364, 1: 6_636}
