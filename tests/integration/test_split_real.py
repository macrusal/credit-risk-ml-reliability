"""Separação no dataset real; pulado quando data/raw não contém o arquivo."""

from pathlib import Path

import pandas as pd
import pytest

from credit_risk.data.loader import read_raw_credit
from credit_risk.data.split import feature_group_ids, split_dataset, summarize_split

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_PATH = PROJECT_ROOT / "data" / "raw" / "default of credit card clients.xls"

pytestmark = pytest.mark.skipif(not RAW_PATH.is_file(), reason="dataset bruto ausente em data/raw")


@pytest.fixture(scope="module")
def raw() -> pd.DataFrame:
    return read_raw_credit(RAW_PATH)


def test_split_counts_seed_42(raw: pd.DataFrame) -> None:
    summary = summarize_split(split_dataset(raw, seed=42))
    counts = {name: (s["rows"], s["defaults"]) for name, s in summary.items()}
    assert counts == {
        "train": (17_996, 3_984),
        "evaluation": (6_003, 1_327),
        "production": (6_001, 1_325),
    }


def test_no_feature_group_crosses_partitions(raw: pd.DataFrame) -> None:
    groups = feature_group_ids(raw)
    partition_of = pd.Series(index=raw.index, dtype="object")
    for name, part in split_dataset(raw, seed=42).partitions().items():
        partition_of.loc[part.index] = name
    assert (partition_of.groupby(groups).nunique() == 1).all()
