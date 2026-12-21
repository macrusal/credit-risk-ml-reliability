import numpy as np

from credit_risk.data.loader import ID_COLUMN, TARGET
from credit_risk.data.preprocessing import (
    CATEGORICAL_FEATURES,
    EXCLUDED_FEATURES,
    MODEL_FEATURES,
    NUMERIC_FEATURES,
    build_preprocessor,
    model_input,
)
from credit_risk.validation.contracts import CATEGORICAL_DOMAINS
from tests.synthetic import synthetic_valid_frame


def test_model_features_exclude_id_target_and_demographics() -> None:
    assert ID_COLUMN not in MODEL_FEATURES
    assert TARGET not in MODEL_FEATURES
    assert not set(EXCLUDED_FEATURES) & set(MODEL_FEATURES)
    assert set(EXCLUDED_FEATURES) == {"SEX", "MARRIAGE", "AGE"}
    assert "EDUCATION" in MODEL_FEATURES


def test_output_width_follows_contract_domains() -> None:
    df = synthetic_valid_frame()
    out = build_preprocessor().fit(model_input(df)).transform(model_input(df))
    expected = sum(len(CATEGORICAL_DOMAINS[c]) for c in CATEGORICAL_FEATURES)
    assert out.shape == (len(df), expected + len(NUMERIC_FEATURES))


def test_contract_codes_unseen_in_training_are_encoded() -> None:
    train = synthetic_valid_frame()  # só códigos documentados
    other = synthetic_valid_frame(n=4, seed=1)
    other.loc[0, "EDUCATION"] = 5
    other.loc[1, "PAY_0"] = -2
    other.loc[2, "PAY_6"] = 9
    preprocessor = build_preprocessor().fit(model_input(train))
    out = preprocessor.transform(model_input(other))
    assert out.shape[0] == 4
    assert np.isfinite(out).all()


def test_excluded_columns_do_not_affect_output() -> None:
    df = synthetic_valid_frame()
    preprocessor = build_preprocessor().fit(model_input(df))
    changed = df.assign(SEX=2, MARRIAGE=0, AGE=99)
    np.testing.assert_array_equal(
        preprocessor.transform(model_input(df)), preprocessor.transform(model_input(changed))
    )
