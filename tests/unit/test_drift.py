import numpy as np
import pandas as pd
import pytest

from credit_risk.data.preprocessing import CATEGORICAL_FEATURES, NUMERIC_FEATURES
from credit_risk.monitoring.drift import (
    CATEGORICAL,
    EPSILON,
    NUMERIC,
    PSI_MODERATE,
    detected_features,
    drift_table,
    holm,
    is_drift,
    numeric_edges,
    psi,
    psi_categorical,
    psi_level,
    psi_numeric,
)
from tests.synthetic import synthetic_valid_frame


def _normal(n: int, loc: float, seed: int) -> pd.Series:
    return pd.Series(np.random.default_rng(seed).normal(loc, 1.0, n))


def test_psi_is_zero_for_identical_distributions() -> None:
    values = _normal(2_000, 0.0, 0)
    assert psi_numeric(values, values)[0] == pytest.approx(0.0)
    assert psi(np.array([0.2, 0.8]), np.array([0.2, 0.8])) == 0.0


def test_psi_grows_with_shift() -> None:
    reference = _normal(5_000, 0.0, 0)
    small = psi_numeric(reference, _normal(5_000, 0.2, 1))[0]
    large = psi_numeric(reference, _normal(5_000, 1.0, 2))[0]
    assert 0 < small < large
    assert large >= 0.25


def test_psi_is_symmetric_in_proportions() -> None:
    a, b = np.array([0.1, 0.3, 0.6]), np.array([0.3, 0.3, 0.4])
    assert psi(a, b) == pytest.approx(psi(b, a))


def test_psi_smooths_empty_bins_with_epsilon() -> None:
    value = psi(np.array([0.5, 0.5]), np.array([1.0, 0.0]))
    expected = (1.0 - 0.5) * np.log(1.0 / 0.5) + (EPSILON - 0.5) * np.log(EPSILON / 0.5)
    assert np.isfinite(value)
    assert value == pytest.approx(expected)


def test_numeric_edges_merge_repeated_quantiles() -> None:
    reference = pd.Series([0] * 60 + list(range(1, 41)))  # massa em zero, como PAY_AMT
    edges = numeric_edges(reference)
    assert len(edges) == len(np.unique(edges)) < 9
    assert edges[0] == 0


def test_values_outside_reference_fall_in_open_bins() -> None:
    reference = pd.Series(range(100))
    value, n_bins = psi_numeric(reference, pd.Series([-1_000, 1_000] * 50))
    assert n_bins == 10
    assert np.isfinite(value) and value > 0


def test_psi_categorical_ignores_categories_empty_on_both_sides() -> None:
    reference = pd.Series([1, 1, 2, 2])
    assert psi_categorical(reference, pd.Series([1, 2]), [0, 1, 2, 3]) == pytest.approx(0.0)
    assert psi_categorical(reference, pd.Series([1, 1, 1, 3]), [0, 1, 2, 3]) > 0


@pytest.mark.parametrize(
    ("value", "level"),
    [
        (0.0, "estável"),
        (0.0999, "estável"),
        (0.10, "moderado"),
        (0.2499, "moderado"),
        (0.25, "significativo"),
    ],
)
def test_psi_levels(value: float, level: str) -> None:
    assert psi_level(value) == level


def test_holm_matches_hand_computation() -> None:
    # Ordenados: 0.01*4=0.04, 0.02*3=0.06, 0.03*2=0.06 (monótono), 0.5*1=0.5.
    assert holm([0.03, 0.01, 0.5, 0.02]) == pytest.approx([0.06, 0.04, 0.5, 0.06])


def test_holm_is_capped_at_one() -> None:
    assert holm([0.6, 0.9]) == pytest.approx([1.0, 1.0])


@pytest.mark.parametrize(
    ("feature_type", "psi_value", "ks_reject", "expected"),
    [
        (NUMERIC, PSI_MODERATE, True, True),
        (NUMERIC, PSI_MODERATE - 1e-6, True, False),  # KS sozinho não basta
        (NUMERIC, 0.5, False, False),  # PSI sozinho não basta
        (CATEGORICAL, PSI_MODERATE, None, True),
        (CATEGORICAL, PSI_MODERATE - 1e-6, None, False),
    ],
)
def test_drift_rule(
    feature_type: str, psi_value: float, ks_reject: bool | None, expected: bool
) -> None:
    assert is_drift(feature_type, psi_value, ks_reject) is expected


@pytest.fixture
def reference() -> pd.DataFrame:
    return synthetic_valid_frame(n=3_000, seed=1)


def test_drift_table_same_distribution_has_no_drift(reference: pd.DataFrame) -> None:
    table = drift_table(reference, synthetic_valid_frame(n=1_000, seed=2))
    assert table["feature"].tolist() == [*NUMERIC_FEATURES, *CATEGORICAL_FEATURES]
    assert detected_features(table) == []
    assert (table["n_reference"] == 3_000).all() and (table["n_batch"] == 1_000).all()
    categorical = table[table["type"] == CATEGORICAL]
    assert categorical["ks_pvalue"].isna().all()


def test_drift_table_detects_shifted_features(reference: pd.DataFrame) -> None:
    batch = synthetic_valid_frame(n=1_000, seed=2)
    batch["LIMIT_BAL"] = batch["LIMIT_BAL"] // 4 + 10_000
    batch["PAY_0"] = 2
    table = drift_table(reference, batch).set_index("feature")
    assert detected_features(table.reset_index()) == ["LIMIT_BAL", "PAY_0"]
    assert table.loc["LIMIT_BAL", "ks_reject"]
    assert table.loc["LIMIT_BAL", "ks_pvalue_holm"] >= table.loc["LIMIT_BAL", "ks_pvalue"]


def test_drift_table_is_deterministic(reference: pd.DataFrame) -> None:
    batch = synthetic_valid_frame(n=1_000, seed=2)
    pd.testing.assert_frame_equal(drift_table(reference, batch), drift_table(reference, batch))
