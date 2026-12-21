import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from credit_risk.data.loader import ID_COLUMN
from credit_risk.simulation.invalid_batch import (
    DEFAULT_ROWS,
    INJECTIONS,
    UNEXPECTED_COLUMN,
    build_invalid_batch,
)
from credit_risk.validation.contracts import INFERENCE, ContractViolationError, validate_batch
from tests.synthetic import synthetic_valid_frame

# Ocorrências reportadas pelo Pandera (diferem das alterações injetadas: cada nulo também
# gera erro de tipo, e 2 pares de IDs duplicados envolvem 4 linhas).
EXPECTED_REPORT = {
    ("EDUCATION", "domain"): 5,
    ("LIMIT_BAL", "positive"): 5,
    ("PAY_AMT1", "not_null"): 5,
    ("PAY_AMT1", "dtype"): 5,
    (ID_COLUMN, "unique"): 4,
    (UNEXPECTED_COLUMN, "unexpected_column"): 1,
}


@pytest.fixture
def source() -> pd.DataFrame:
    return synthetic_valid_frame(n=300)


def test_build_is_reproducible(source: pd.DataFrame) -> None:
    first, _ = build_invalid_batch(source, seed=42)
    second, _ = build_invalid_batch(source, seed=42)
    assert_frame_equal(first, second)
    other, _ = build_invalid_batch(source, seed=7)
    assert not first[ID_COLUMN].equals(other[ID_COLUMN])


def test_injected_changes_have_exact_counts(source: pd.DataFrame) -> None:
    batch, injected = build_invalid_batch(source, seed=42)
    assert injected == INJECTIONS
    assert len(batch) == DEFAULT_ROWS
    assert (batch["EDUCATION"] == 7).sum() == 5
    assert (batch["LIMIT_BAL"] == -1).sum() == 5
    assert batch["PAY_AMT1"].isna().sum() == 5
    assert batch[ID_COLUMN].duplicated(keep=False).sum() == 4
    assert UNEXPECTED_COLUMN in batch.columns


def test_changes_hit_distinct_rows(source: pd.DataFrame) -> None:
    batch, _ = build_invalid_batch(source, seed=42)
    original = source.sample(n=DEFAULT_ROWS, random_state=42).reset_index(drop=True)
    columns = list(original.columns)
    changed = (batch[columns] != original).any(axis=1)  # NaN != valor conta como alteração
    per_column = (batch[columns] != original).sum(axis=1)
    assert changed.sum() == 5 + 5 + 5 + 2
    assert (per_column[changed] == 1).all()


def test_contract_report_matches_expected_occurrences(source: pd.DataFrame) -> None:
    batch, _ = build_invalid_batch(source, seed=42)
    report = validate_batch(batch, INFERENCE)
    assert {(v.column, v.rule): v.count for v in report.violations} == EXPECTED_REPORT


def test_source_is_not_modified(source: pd.DataFrame) -> None:
    snapshot = source.copy()
    build_invalid_batch(source, seed=42)
    assert_frame_equal(source, snapshot)


def test_invalid_source_is_rejected_before_injection(source: pd.DataFrame) -> None:
    source.loc[0, "SEX"] = 3
    with pytest.raises(ContractViolationError):
        build_invalid_batch(source, seed=42)


def test_source_smaller_than_sample_is_rejected() -> None:
    with pytest.raises(ValueError, match="necessárias"):
        build_invalid_batch(synthetic_valid_frame(n=50), seed=42)
