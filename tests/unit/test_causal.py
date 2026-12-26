import numpy as np
import pandas as pd
import pytest

from credit_risk.data.loader import PAY_AMT_COLUMNS, TARGET
from credit_risk.governance.causal import intervene, paired_effect, run_experiment
from credit_risk.validation.contracts import INFERENCE, validate_batch
from tests.synthetic import synthetic_valid_frame


def _batch(n: int = 300, seed: int = 0) -> pd.DataFrame:
    return synthetic_valid_frame(n=n, seed=seed).drop(columns=[TARGET])


def _linear_score(frame: pd.DataFrame) -> np.ndarray:
    """Escore sintético que depende de PAY_AMT* e não de AGE."""
    paid = frame[PAY_AMT_COLUMNS].sum(axis=1).to_numpy(dtype=float)
    return 1 / (1 + np.exp((paid - np.median(paid)) / (paid.std() + 1)))


def test_intervention_changes_only_target_columns_with_rounding() -> None:
    df = pd.DataFrame({"PAY_AMT1": [0, 1, 3, 10, 1_001], "AGE": [30, 40, 50, 60, 70]})
    out = intervene(df, 0.30, ["PAY_AMT1"])
    assert out["PAY_AMT1"].tolist() == [0, 1, 2, 7, 701]  # rint(0,7)=1; rint(2,1)=2
    assert out["AGE"].tolist() == df["AGE"].tolist()
    assert df["PAY_AMT1"].tolist() == [0, 1, 3, 10, 1_001]  # origem intacta
    assert out["PAY_AMT1"].dtype == "int64"


def test_intervened_batch_stays_valid_and_non_negative() -> None:
    out = intervene(_batch(), 0.50, PAY_AMT_COLUMNS)
    assert validate_batch(out, INFERENCE).valid
    assert (out[PAY_AMT_COLUMNS] >= 0).all().all()


def test_delta_outside_range_is_rejected() -> None:
    with pytest.raises(ValueError, match="fora de"):
        intervene(_batch(10), 1.0, PAY_AMT_COLUMNS)


def test_paired_effect_counts_flips_consistently() -> None:
    before = np.array([0.2, 0.6, 0.4, 0.7, 0.1])
    after = np.array([0.6, 0.4, 0.45, 0.8, 0.1])
    effect = paired_effect(before, after, 0.5)
    assert (effect["flips_to_positive"], effect["flips_to_negative"]) == (1, 1)
    assert effect["ppr_diff"] == 0.0
    assert effect["mean_score_diff"] == pytest.approx((after - before).mean())
    flips = (effect["flips_to_positive"] - effect["flips_to_negative"]) / len(before)
    assert effect["ppr_diff"] == pytest.approx(flips)


def test_placebo_and_negative_control_are_exactly_zero() -> None:
    result = run_experiment(_batch(), _linear_score, 0.5, n_bootstrap=50)
    by_name = {c["condition"]: c for c in result["conditions"]}
    for name in ("placebo", "controle_negativo"):
        c = by_name[name]
        assert c["mean_score_diff"] == 0.0 and c["ppr_diff"] == 0.0
        assert c["flips_to_positive"] == c["flips_to_negative"] == 0
        assert c["mean_score_diff_ci_low"] == c["mean_score_diff_ci_high"] == 0.0
    assert by_name["controle_negativo"]["columns"] == ["AGE"]
    principal = by_name["principal"]
    assert principal["delta"] == 0.30 and principal["mean_score_diff"] > 0  # menos pago, mais risco
    low, high = principal["mean_score_diff_ci_low"], principal["mean_score_diff_ci_high"]
    assert low <= principal["mean_score_diff"] <= high


def test_conditions_are_preregistered_and_reproducible() -> None:
    first = run_experiment(_batch(), _linear_score, 0.5, n_bootstrap=30, seed=3)
    assert [c["condition"] for c in first["conditions"]] == [
        "placebo", "controle_negativo", "principal", "sensibilidade_0.10", "sensibilidade_0.50",
    ]  # fmt: skip
    assert run_experiment(_batch(), _linear_score, 0.5, n_bootstrap=30, seed=3) == first
