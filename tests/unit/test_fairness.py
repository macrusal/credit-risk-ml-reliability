import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from credit_risk.data.loader import TARGET
from credit_risk.governance.fairness import INSUFFICIENT, SUPPRESSED, assess, auc, group_metrics

METADATA = {"features": {"categorical": ["EDUCATION"], "numeric": ["LIMIT_BAL"]}}


def test_auc_matches_sklearn_with_ties() -> None:
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 500)
    score = rng.integers(0, 20, 500) / 20  # muitos empates
    assert auc(y, score) == pytest.approx(roc_auc_score(y, score))


def test_group_metrics_by_hand() -> None:
    y = np.array([1, 1, 1, 0, 0, 0, 0, 0])
    score = np.array([0.9, 0.6, 0.2, 0.7, 0.3, 0.1, 0.1, 0.4])
    pred = (score >= 0.5).astype(int)  # tp=2, fn=1, fp=1, tn=4
    values, reasons = group_metrics(y, score, pred, min_denominator=1)
    assert reasons == {}
    assert values["default_rate"] == 3 / 8 and values["ppr"] == 3 / 8
    assert values["tpr"] == pytest.approx(2 / 3) and values["fnr"] == pytest.approx(1 / 3)
    assert values["fpr"] == pytest.approx(1 / 5)
    assert values["calibration_gap"] == pytest.approx(score.mean() - 3 / 8)
    assert values["roc_auc"] == pytest.approx(roc_auc_score(y, score))


def test_insufficient_denominators_are_empty_not_zero() -> None:
    y = np.array([1] * 5 + [0] * 95)
    score = np.linspace(0, 1, 100)
    values, reasons = group_metrics(y, score, (score >= 0.5).astype(int), min_denominator=30)
    assert values["tpr"] is values["fnr"] is values["roc_auc"] is None
    assert values["fpr"] is not None
    assert INSUFFICIENT in reasons["tpr"] and "positivos < 30" in reasons["tpr"]
    assert set(reasons) == {"tpr", "fnr", "roc_auc"}


def test_single_class_group_has_no_auc() -> None:
    y = np.zeros(200, dtype=int)
    values, reasons = group_metrics(y, np.linspace(0, 1, 200), np.zeros(200, dtype=int))
    assert values["roc_auc"] is None and values["tpr"] is None
    assert values["fpr"] == 0.0  # zero definido: há negativos suficientes


def _frame(seed: int = 0) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(seed)
    n = 699
    df = pd.DataFrame({
        "SEX": [1] * 400 + [2] * 299,
        "AGE": rng.integers(21, 70, n),
        "MARRIAGE": [1] * 600 + [2] * 99,  # 2 fica exatamente abaixo do limite
        "EDUCATION": [1] * 350 + [2] * 349,
        TARGET: rng.integers(0, 2, n),
    })  # fmt: skip
    return df, rng.random(n)


def test_assess_suppresses_below_100_and_compares_only_reported() -> None:
    df, score = _frame()
    result = assess(df, score, 0.5, METADATA, n_bootstrap=50)
    marriage = {g["group"]: g for g in result["groups"] if g["attribute"] == "MARRIAGE"}
    assert marriage["2"] == {"attribute": "MARRIAGE", "group": "2",
                             "model_uses_attribute": False, "n": SUPPRESSED,
                             "suppressed": True}  # fmt: skip
    assert marriage["1"]["n"] == 600 and not marriage["1"]["suppressed"]
    assert result["suppressed"]["MARRIAGE"] == {"groups": 1, "records": 99}
    for d in (d for d in result["disparities"] if d["attribute"] == "MARRIAGE"):
        assert d["groups_compared"] == 1 and d["difference"] is None and d["high_group"] is None
    sex = next(d for d in result["disparities"] if (d["attribute"], d["metric"]) == ("SEX", "ppr"))
    assert {sex["high_group"], sex["low_group"]} == {"1", "2"} and sex["difference"] >= 0
    assert sex["difference_ci_low"] <= sex["difference"] <= sex["difference_ci_high"]
    assert sex["difference_ci_valid"] == 50


def test_boundary_group_of_exactly_100_is_reported() -> None:
    df, score = _frame()
    df.loc[df.index[:1], "MARRIAGE"] = 2  # 2 passa a ter 100
    result = assess(df, score, 0.5, METADATA, n_bootstrap=10)
    group = next(g for g in result["groups"] if (g["attribute"], g["group"]) == ("MARRIAGE", "2"))
    assert group["n"] == 100 and not group["suppressed"]


def test_bootstrap_is_reproducible_and_seed_dependent() -> None:
    df, score = _frame()
    first = assess(df, score, 0.5, METADATA, n_bootstrap=30, seed=7)
    assert assess(df, score, 0.5, METADATA, n_bootstrap=30, seed=7) == first
    other = assess(df, score, 0.5, METADATA, n_bootstrap=30, seed=8)
    assert other["disparities"] != first["disparities"]


def test_model_usage_comes_from_metadata() -> None:
    df, score = _frame()
    uses = {g["attribute"]: g["model_uses_attribute"]
            for g in assess(df, score, 0.5, METADATA, n_bootstrap=5)["groups"]}  # fmt: skip
    assert uses == {"SEX": False, "AGE_BAND": False, "MARRIAGE": False, "EDUCATION": True}


def test_source_frame_is_not_modified() -> None:
    df, score = _frame()
    before = df.copy()
    assess(df, score, 0.5, METADATA, n_bootstrap=5)
    pd.testing.assert_frame_equal(df, before)
