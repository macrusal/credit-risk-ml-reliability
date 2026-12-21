import numpy as np
import pandas as pd
import pytest

from credit_risk.data.loader import FEATURE_COLUMNS, ID_COLUMN, TARGET
from credit_risk.data.split import (
    DataSplit,
    feature_group_ids,
    split_dataset,
    summarize_split,
)

N_UNIQUE = 1_000
N_DUPLICATES = 20


def _synthetic(seed: int = 0) -> pd.DataFrame:
    """1.000 linhas únicas (~25% positivas) + 20 cópias com outro ID."""
    rng = np.random.default_rng(seed)
    features = rng.integers(0, 10_000, size=(N_UNIQUE, len(FEATURE_COLUMNS)))
    df = pd.DataFrame(features, columns=FEATURE_COLUMNS)
    df[TARGET] = (rng.random(N_UNIQUE) < 0.25).astype(int)
    copies = df.head(N_DUPLICATES).copy()
    df = pd.concat([df, copies], ignore_index=True)
    df.insert(0, ID_COLUMN, np.arange(1, len(df) + 1))
    return df


def _ids(split: DataSplit) -> dict[str, set[int]]:
    return {name: set(part[ID_COLUMN]) for name, part in split.partitions().items()}


def test_feature_group_ids_ignore_id_and_target() -> None:
    df = _synthetic()
    df.loc[len(df) - 1, TARGET] = 1 - df.loc[len(df) - 1, TARGET]
    groups = feature_group_ids(df)
    assert groups.iloc[0] == groups.iloc[N_UNIQUE]
    assert groups.iloc[N_DUPLICATES - 1] == groups.iloc[len(df) - 1]
    assert groups.nunique() == N_UNIQUE


def test_split_is_deterministic_for_seed() -> None:
    df = _synthetic()
    assert _ids(split_dataset(df, seed=42)) == _ids(split_dataset(df, seed=42))
    assert _ids(split_dataset(df, seed=42)) != _ids(split_dataset(df, seed=7))


def test_partitions_are_disjoint_and_complete() -> None:
    df = _synthetic()
    ids = _ids(split_dataset(df))
    assert not ids["train"] & ids["evaluation"]
    assert not ids["train"] & ids["production"]
    assert not ids["evaluation"] & ids["production"]
    assert ids["train"] | ids["evaluation"] | ids["production"] == set(df[ID_COLUMN])


def test_proportions_and_stratification() -> None:
    df = _synthetic()
    summary = summarize_split(split_dataset(df))
    overall_rate = df[TARGET].mean()
    expected_share = {"train": 0.6, "evaluation": 0.2, "production": 0.2}
    for name, stats in summary.items():
        assert stats["share"] == pytest.approx(expected_share[name], abs=0.02)
        assert stats["default_rate"] == pytest.approx(overall_rate, abs=0.02)


def test_duplicate_groups_never_cross_partitions() -> None:
    df = _synthetic()
    groups = feature_group_ids(df)
    split = split_dataset(df)
    partition_of = pd.Series(index=df.index, dtype="object")
    for name, part in split.partitions().items():
        partition_of.loc[part.index] = name
    assert (partition_of.groupby(groups).nunique() == 1).all()
