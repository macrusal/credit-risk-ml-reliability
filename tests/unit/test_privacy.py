import pandas as pd
import pytest

from credit_risk.governance.privacy import (
    AGE_BAND,
    QUASI_IDENTIFIERS,
    PrivacyInputError,
    age_band,
    class_stats,
    reidentification_risk,
)
from tests.synthetic import synthetic_valid_frame

STAT_KEYS = {
    "columns", "records", "classes", "k_min", "k_median_per_record", "unique_records",
    "unique_records_pct", "records_in_classes_lt5_pct", "records_in_classes_lt10_pct",
}  # fmt: skip


def test_class_stats_with_known_class_sizes() -> None:
    # Classes de tamanho 1, 3 e 6 (10 registros).
    df = pd.DataFrame({"a": [1] + [2] * 3 + [3] * 6, "b": [0] * 10})
    stats = class_stats(df, ["a", "b"])
    assert set(stats) == STAT_KEYS
    assert (stats["records"], stats["classes"], stats["k_min"]) == (10, 3, 1)
    assert (stats["unique_records"], stats["unique_records_pct"]) == (1, 10.0)
    assert stats["records_in_classes_lt5_pct"] == 40.0  # 1 + 3 registros
    assert stats["records_in_classes_lt10_pct"] == 100.0
    assert stats["k_median_per_record"] == 6.0


def test_age_band_boundaries() -> None:
    ages = pd.Series([20, 21, 29, 30, 39, 40, 49, 50, 79])
    assert age_band(ages).tolist() == [
        "<21", "21-29", "21-29", "30-39", "30-39", "40-49", "40-49", "50+", "50+",
    ]  # fmt: skip


def test_generalized_age_never_increases_uniqueness() -> None:
    results = reidentification_risk(synthetic_valid_frame(n=2_000, seed=3))
    assert set(results) == set(QUASI_IDENTIFIERS)
    q1, q2, q3 = (results[name] for name in ("Q1", "Q2", "Q3"))
    assert q3["classes"] <= q1["classes"] <= q2["classes"]
    assert q3["unique_records_pct"] <= q1["unique_records_pct"] <= q2["unique_records_pct"]
    assert q3["columns"][-1] == AGE_BAND


def test_source_frame_is_not_modified() -> None:
    df = synthetic_valid_frame(n=100, seed=1)
    before = df.copy()
    reidentification_risk(df)
    pd.testing.assert_frame_equal(df, before)
    assert AGE_BAND not in df.columns


def test_missing_columns_and_empty_input_are_rejected() -> None:
    with pytest.raises(PrivacyInputError, match="colunas ausentes: AGE, SEX"):
        reidentification_risk(synthetic_valid_frame(n=10).drop(columns=["SEX", "AGE"]))
    with pytest.raises(PrivacyInputError, match="sem registros"):
        reidentification_risk(synthetic_valid_frame(n=10).iloc[0:0])
