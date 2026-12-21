from pathlib import Path

import pandas as pd

from credit_risk.data.eda import (
    NUMERIC_COLUMNS,
    run_eda,
    summarize_categoricals,
    summarize_numerics,
    summarize_quality,
    summarize_target,
)
from credit_risk.data.loader import (
    BILL_AMT_COLUMNS,
    FEATURE_COLUMNS,
    ID_COLUMN,
    PAY_AMT_COLUMNS,
    PAY_STATUS_COLUMNS,
    TARGET,
    file_sha256,
)


def _row(row_id: int, **overrides: int) -> dict[str, int]:
    row = {ID_COLUMN: row_id, "LIMIT_BAL": 50_000, "SEX": 1, "EDUCATION": 2, "MARRIAGE": 1}
    row |= {"AGE": 30, TARGET: 0}
    row |= {col: -1 for col in PAY_STATUS_COLUMNS}
    row |= {col: 1_000 for col in BILL_AMT_COLUMNS}
    row |= {col: 500 for col in PAY_AMT_COLUMNS}
    return row | overrides


def _frame(*rows: dict[str, int]) -> pd.DataFrame:
    return pd.DataFrame(list(rows), columns=[ID_COLUMN, *FEATURE_COLUMNS, TARGET])


def test_quality_counts_duplicates_with_and_without_id() -> None:
    df = _frame(_row(1), _row(2), _row(3, AGE=40), _row(4, AGE=40, **{TARGET: 1}))
    quality = summarize_quality(df)
    assert quality["rows"] == 4
    assert quality["duplicate_ids"] == 0
    assert quality["duplicate_rows"] == 0
    assert quality["duplicate_rows_excluding_id"] == 1
    assert quality["duplicate_features_excluding_id_and_target"] == 2


def test_quality_counts_nulls_per_column() -> None:
    df = _frame(_row(1), _row(2)).astype({"AGE": "float64"})
    df.loc[0, "AGE"] = None
    assert summarize_quality(df)["nulls"]["AGE"] == 1


def test_target_counts_and_rate() -> None:
    df = _frame(_row(1), _row(2), _row(3), _row(4, **{TARGET: 1}))
    target = summarize_target(df)
    assert target["counts"] == {"0": 3, "1": 1}
    assert target["default_rate"] == 0.25


def test_categoricals_flag_only_undocumented_codes() -> None:
    df = _frame(_row(1, EDUCATION=0), _row(2, EDUCATION=0), _row(3, PAY_0=-2), _row(4))
    summary = summarize_categoricals(df)
    assert summary["EDUCATION"]["undocumented_codes"] == {"0": 2}
    assert summary["PAY_0"]["undocumented_codes"] == {"-2": 1}
    assert summary["SEX"]["undocumented_total"] == 0
    assert summary["PAY_2"]["undocumented_total"] == 0


def test_categoricals_default_rate_per_code() -> None:
    df = _frame(_row(1, SEX=1, **{TARGET: 1}), _row(2, SEX=1), _row(3, SEX=2))
    rates = summarize_categoricals(df)["SEX"]["default_rate"]
    assert rates == {"1": 0.5, "2": 0.0}


def test_numerics_count_negatives_and_zeros() -> None:
    df = _frame(_row(1, BILL_AMT1=-10), _row(2, BILL_AMT1=0), _row(3))
    stats = summarize_numerics(df)
    assert set(stats) == set(NUMERIC_COLUMNS)
    assert stats["BILL_AMT1"]["negatives"] == 1
    assert stats["BILL_AMT1"]["zeros"] == 1
    assert stats["BILL_AMT1"]["min"] == -10.0


def test_run_eda_records_source_and_sections(tmp_path: Path) -> None:
    source = tmp_path / "raw.bin"
    source.write_bytes(b"synthetic")
    summary = run_eda(_frame(_row(1), _row(2)), source)
    assert set(summary) == {"source", "quality", "target", "categoricals", "numerics"}
    assert summary["source"]["sha256"] == file_sha256(source)
    assert summary["source"]["bytes"] == len(b"synthetic")
