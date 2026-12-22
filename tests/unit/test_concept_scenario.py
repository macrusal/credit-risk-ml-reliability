import json
from pathlib import Path

import pandas as pd
import pytest

from credit_risk.data.loader import ID_COLUMN, TARGET, file_sha256
from credit_risk.simulation.scenarios import (
    CONCEPT_DRIFT,
    CONTROL,
    DATA_DRIFT_LIGHT,
    DATA_DRIFT_STRONG,
    DRIFT_ASSESSMENT,
    OBSERVED_LABELS,
    SCENARIOS,
    SEGMENT_RULE,
    SYNTHETIC_LABELS,
    SimulationInputError,
    apply_concept_shock,
    build_concept_batch,
    build_control_batch,
    concept_segment,
    scenario_paths,
    write_scenario,
)
from credit_risk.validation.contracts import INFERENCE, TRAINING, validate_batch
from tests.synthetic import synthetic_valid_frame

N_SOURCE = 2_000
N_ROWS = 1_000
SEED = 42
P = SCENARIOS[CONCEPT_DRIFT].label_shock


@pytest.fixture
def source() -> pd.DataFrame:
    df = synthetic_valid_frame(n=N_SOURCE, seed=21)
    df[ID_COLUMN] += 70_000
    return df


@pytest.fixture
def control(source: pd.DataFrame) -> pd.DataFrame:
    return build_control_batch(source, SEED, n_rows=N_ROWS)


def test_concept_spec_is_fixed() -> None:
    spec = SCENARIOS[CONCEPT_DRIFT]
    assert (spec.period, spec.label_shock, spec.intensity) == ("M4", 0.3, None)


def test_segment_rule() -> None:
    frame = pd.DataFrame(
        {
            "LIMIT_BAL": [10_000, 10_000, 10_000, 10_000, 10_000],
            "BILL_AMT1": [8_000, 7_999, 9_000, 12_000, -500],
            "PAY_0": [0, 0, 1, -2, -1],
        }
    )
    assert concept_segment(frame).tolist() == [True, False, False, True, False]


def test_segment_depends_only_on_its_columns(control: pd.DataFrame) -> None:
    changed = control.copy()
    changed[TARGET] = 1 - changed[TARGET]
    changed["AGE"] = 30
    changed["PAY_AMT1"] = 0
    pd.testing.assert_series_equal(concept_segment(changed), concept_segment(control))


def test_concept_keeps_x_of_control(source: pd.DataFrame, control: pd.DataFrame) -> None:
    concept, _ = build_concept_batch(source, SEED, P, n_rows=N_ROWS)
    features = [c for c in control.columns if c != TARGET]
    pd.testing.assert_frame_equal(concept[features], control[features])


def test_labels_change_only_zero_to_one_inside_segment(
    source: pd.DataFrame, control: pd.DataFrame
) -> None:
    concept, stats = build_concept_batch(source, SEED, P, n_rows=N_ROWS)
    segment = concept_segment(control)
    changed = concept[TARGET] != control[TARGET]
    assert not changed[~segment].any()
    assert (control.loc[changed, TARGET] == 0).all()
    assert (concept.loc[changed, TARGET] == 1).all()
    assert stats["flipped_0_to_1"] == int(changed.sum()) > 0
    assert stats["segment_rows"] == int(segment.sum())
    assert stats["eligible_negatives"] == int((segment & (control[TARGET] == 0)).sum())
    assert stats["segment_default_rate_synthetic"] > stats["segment_default_rate_observed"]


def test_zero_shock_reproduces_control(control: pd.DataFrame) -> None:
    shocked, stats = apply_concept_shock(control, SEED, 0.0)
    pd.testing.assert_frame_equal(shocked, control)
    assert stats["flipped_0_to_1"] == 0


def test_full_shock_flips_every_eligible_negative(control: pd.DataFrame) -> None:
    shocked, stats = apply_concept_shock(control, SEED, 1.0)
    segment = concept_segment(control)
    assert (shocked.loc[segment, TARGET] == 1).all()
    assert stats["flipped_0_to_1"] == stats["eligible_negatives"]


@pytest.mark.parametrize("probability", [-0.1, 1.1])
def test_shock_probability_must_be_in_unit_interval(
    control: pd.DataFrame, probability: float
) -> None:
    with pytest.raises(SimulationInputError, match=r"\[0, 1\]"):
        apply_concept_shock(control, SEED, probability)


def test_concept_is_deterministic_and_valid(source: pd.DataFrame) -> None:
    first, _ = build_concept_batch(source, SEED, P, n_rows=N_ROWS)
    again, _ = build_concept_batch(source, SEED, P, n_rows=N_ROWS)
    pd.testing.assert_frame_equal(first, again)
    assert first[ID_COLUMN].is_unique
    assert validate_batch(first, TRAINING).valid
    assert validate_batch(first.drop(columns=[TARGET]), INFERENCE).valid


@pytest.fixture
def data_root(tmp_path: Path, source: pd.DataFrame) -> Path:
    root = tmp_path / "data"
    production = root / "production" / "production.csv"
    production.parent.mkdir(parents=True)
    source.to_csv(production, index=False, lineterminator="\n")
    manifest = {"partitions": {"production": {"sha256": file_sha256(production)}}}
    (root / "split_manifest.json").write_text(json.dumps(manifest), "utf-8")
    return root


def _write(data_root: Path, source: pd.DataFrame, output_dir: Path, scenario: str) -> dict:
    return write_scenario(
        data_root / "production" / "production.csv",
        source,
        output_dir,
        data_root / "split_manifest.json",
        seed=SEED,
        n_rows=N_ROWS,
        scenario=scenario,
    )


def test_concept_manifest(data_root: Path, source: pd.DataFrame, tmp_path: Path) -> None:
    output_dir = tmp_path / "simulation"
    manifest = _write(data_root, source, output_dir, CONCEPT_DRIFT)
    csv_path, manifest_file = scenario_paths(output_dir, CONCEPT_DRIFT)
    assert json.loads(manifest_file.read_text("utf-8")) == manifest
    assert manifest["period"] == "M4"
    assert manifest["simulated"] is True
    assert manifest["label_source"] == SYNTHETIC_LABELS
    assert manifest["segment"] == SEGMENT_RULE
    assert manifest["shock_probability"] == P
    assert "não são observações reais" in manifest["labels_note"]
    assert manifest["defaults"] == int(pd.read_csv(csv_path)[TARGET].sum())
    assert manifest["output"]["sha256"] == file_sha256(csv_path)
    assert manifest["drift_assessment"] == DRIFT_ASSESSMENT


@pytest.mark.parametrize("scenario", [CONTROL, DATA_DRIFT_LIGHT, DATA_DRIFT_STRONG])
def test_other_scenarios_declare_observed_labels(
    data_root: Path, source: pd.DataFrame, tmp_path: Path, scenario: str
) -> None:
    manifest = _write(data_root, source, tmp_path / "simulation", scenario)
    assert manifest["label_source"] == OBSERVED_LABELS
    assert "label_changes" not in manifest


def test_concept_write_is_byte_reproducible(
    data_root: Path, source: pd.DataFrame, tmp_path: Path
) -> None:
    output_dir = tmp_path / "simulation"
    _write(data_root, source, output_dir, CONCEPT_DRIFT)
    files = scenario_paths(output_dir, CONCEPT_DRIFT)
    first = [file_sha256(path) for path in files]
    _write(data_root, source, output_dir, CONCEPT_DRIFT)
    assert [file_sha256(path) for path in files] == first
