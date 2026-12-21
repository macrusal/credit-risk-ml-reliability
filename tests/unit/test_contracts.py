from collections.abc import Callable

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from credit_risk.data.loader import BILL_AMT_COLUMNS, ID_COLUMN, PAY_STATUS_COLUMNS, TARGET
from credit_risk.validation.contracts import (
    BATCH_SCOPE,
    INFERENCE,
    TRAINING,
    ContractViolationError,
    assert_valid,
    validate_batch,
)
from tests.synthetic import synthetic_valid_frame

Mutation = Callable[[pd.DataFrame], pd.DataFrame]


def _set(column: str, value: int) -> Mutation:
    def mutate(df: pd.DataFrame) -> pd.DataFrame:
        df.loc[0, column] = value
        return df

    return mutate


def _with_null(column: str) -> Mutation:
    def mutate(df: pd.DataFrame) -> pd.DataFrame:
        df[column] = df[column].astype("float64")
        df.loc[0, column] = np.nan
        return df

    return mutate


def _duplicate_id(df: pd.DataFrame) -> pd.DataFrame:
    df.loc[1, ID_COLUMN] = df.loc[0, ID_COLUMN]
    return df


INVALID_CASES: list[tuple[str, str, Mutation, str, str]] = [
    # (id, contrato, mutação, coluna esperada, regra esperada)
    (
        "coluna_ausente",
        TRAINING,
        lambda df: df.drop(columns=["LIMIT_BAL"]),
        "LIMIT_BAL",
        "missing_column",
    ),
    (
        "alvo_ausente_treino",
        TRAINING,
        lambda df: df.drop(columns=[TARGET]),
        TARGET,
        "missing_column",
    ),
    ("coluna_extra", TRAINING, lambda df: df.assign(EXTRA=0), "EXTRA", "unexpected_column"),
    ("tipo_float", TRAINING, lambda df: df.astype({"AGE": "float64"}), "AGE", "dtype"),
    ("tipo_texto_sem_coercao", TRAINING, lambda df: df.astype({"SEX": "str"}), "SEX", "dtype"),
    ("nulo", TRAINING, _with_null("AGE"), "AGE", "not_null"),
    ("lote_vazio", INFERENCE, lambda df: df.iloc[0:0], BATCH_SCOPE, "non_empty"),
    ("id_duplicado", TRAINING, _duplicate_id, ID_COLUMN, "unique"),
    ("limite_zero", TRAINING, _set("LIMIT_BAL", 0), "LIMIT_BAL", "positive"),
    ("limite_negativo", INFERENCE, _set("LIMIT_BAL", -1), "LIMIT_BAL", "positive"),
    ("idade_zero", TRAINING, _set("AGE", 0), "AGE", "positive"),
    ("sex_fora_dominio", TRAINING, _set("SEX", 3), "SEX", "domain"),
    ("education_fora_dominio", TRAINING, _set("EDUCATION", 7), "EDUCATION", "domain"),
    ("marriage_fora_dominio", TRAINING, _set("MARRIAGE", 4), "MARRIAGE", "domain"),
    ("pay_abaixo_dominio", TRAINING, _set("PAY_0", -3), "PAY_0", "domain"),
    ("pay_acima_dominio", INFERENCE, _set("PAY_6", 10), "PAY_6", "domain"),
    ("alvo_nao_binario_treino", TRAINING, _set(TARGET, 2), TARGET, "domain"),
    ("alvo_nao_binario_inferencia", INFERENCE, _set(TARGET, 2), TARGET, "domain"),
]

VALID_CASES: list[tuple[str, str, Mutation]] = [
    ("education_0", TRAINING, _set("EDUCATION", 0)),
    ("education_5", TRAINING, _set("EDUCATION", 5)),
    ("education_6", TRAINING, _set("EDUCATION", 6)),
    ("marriage_0", TRAINING, _set("MARRIAGE", 0)),
    *[
        (f"{col}_{code}", TRAINING, _set(col, code))
        for col in PAY_STATUS_COLUMNS
        for code in (-2, 0)
    ],
    ("pay_9_documentado", TRAINING, _set("PAY_0", 9)),
    *[(f"{col}_negativo", TRAINING, _set(col, -165_580)) for col in BILL_AMT_COLUMNS],
    ("limite_acima_da_eda", TRAINING, _set("LIMIT_BAL", 10_000_000)),
    ("idade_acima_da_eda", TRAINING, _set("AGE", 120)),
    ("idade_abaixo_da_eda", INFERENCE, _set("AGE", 18)),
    ("inferencia_sem_alvo", INFERENCE, lambda df: df.drop(columns=[TARGET])),
]


@pytest.mark.parametrize(
    ("contract", "mutate", "column", "rule"),
    [case[1:] for case in INVALID_CASES],
    ids=[case[0] for case in INVALID_CASES],
)
def test_hard_rule_rejects_batch(contract: str, mutate: Mutation, column: str, rule: str) -> None:
    report = validate_batch(mutate(synthetic_valid_frame()), contract)
    assert not report.valid
    assert (column, rule) in {(v.column, v.rule) for v in report.violations}


@pytest.mark.parametrize(
    ("contract", "mutate"),
    [case[1:] for case in VALID_CASES],
    ids=[case[0] for case in VALID_CASES],
)
def test_valid_batch_passes(contract: str, mutate: Mutation) -> None:
    report = validate_batch(mutate(synthetic_valid_frame()), contract)
    assert report.valid, report.summary()


@pytest.mark.parametrize("contract", [TRAINING, INFERENCE])
def test_baseline_synthetic_batch_is_valid(contract: str) -> None:
    assert validate_batch(synthetic_valid_frame(), contract).valid


def test_validation_does_not_modify_input() -> None:
    df = synthetic_valid_frame()
    df.loc[0, "EDUCATION"] = 7
    df = df.assign(EXTRA=0)
    snapshot = df.copy()
    validate_batch(df, TRAINING)
    assert_frame_equal(df, snapshot)


def test_violation_counts_are_aggregated() -> None:
    df = synthetic_valid_frame()
    df.loc[[0, 1, 2], "MARRIAGE"] = 9
    report = validate_batch(df, TRAINING)
    counts = {(v.column, v.rule): v.count for v in report.violations}
    assert counts == {("MARRIAGE", "domain"): 3}


def test_assert_valid_raises_with_report() -> None:
    df = _set("SEX", 3)(synthetic_valid_frame())
    with pytest.raises(ContractViolationError) as excinfo:
        assert_valid(df, TRAINING)
    assert not excinfo.value.report.valid
    assert assert_valid(synthetic_valid_frame(), TRAINING).valid


def test_report_and_logs_hide_values_and_ids(caplog: pytest.LogCaptureFixture) -> None:
    df = synthetic_valid_frame()
    df[ID_COLUMN] = df[ID_COLUMN] + 987_000
    df.loc[1, ID_COLUMN] = df.loc[0, ID_COLUMN]
    df.loc[0, "LIMIT_BAL"] = -123_456
    with caplog.at_level("WARNING"):
        report = validate_batch(df, TRAINING)
    exposed = f"{report.to_dict()} {report.summary()} {caplog.text}"
    assert "987001" not in exposed
    assert "123456" not in exposed
    assert "regra=positive coluna=LIMIT_BAL falhas=1" in caplog.text
