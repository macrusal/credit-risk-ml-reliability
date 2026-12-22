import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from credit_risk.data.loader import ID_COLUMN, TARGET, file_sha256
from credit_risk.simulation.scenarios import (
    CONTROL,
    DATA_DRIFT_LIGHT,
    DATA_DRIFT_STRONG,
    DESCRIPTIVE_NOTE,
    DRIFT_ASSESSMENT,
    DRIFT_FEATURES,
    SCENARIOS,
    SimulationInputError,
    build_control_batch,
    build_drift_batch,
    drift_weights,
    scenario_paths,
    write_scenario,
)
from credit_risk.validation.contracts import INFERENCE, TRAINING, validate_batch
from tests.synthetic import synthetic_valid_frame

N_SOURCE = 2_000
N_ROWS = 1_000
SEED = 42


@pytest.fixture
def source() -> pd.DataFrame:
    df = synthetic_valid_frame(n=N_SOURCE, seed=11)
    df[ID_COLUMN] += 50_000
    return df


def _score(batch: pd.DataFrame, source: pd.DataFrame) -> float:
    """Percentil médio das features-alvo do lote, medido na distribuição da origem."""
    ranks = source.set_index(ID_COLUMN)[DRIFT_FEATURES].rank(pct=True).mean(axis=1)
    return float(ranks.loc[batch[ID_COLUMN]].mean())


def test_intensities_are_fixed() -> None:
    assert SCENARIOS[DATA_DRIFT_LIGHT].intensity == 1.0
    assert SCENARIOS[DATA_DRIFT_STRONG].intensity == 3.0
    assert SCENARIOS[CONTROL].intensity is None
    assert [SCENARIOS[s].period for s in (CONTROL, DATA_DRIFT_LIGHT, DATA_DRIFT_STRONG)] == [
        "M1",
        "M2",
        "M3",
    ]


def test_weights_are_probabilities_decreasing_with_score(source: pd.DataFrame) -> None:
    features = source[DRIFT_FEATURES]
    weights = drift_weights(features, intensity=3.0)
    assert weights.shape == (N_SOURCE,)
    assert (weights > 0).all()
    assert weights.sum() == pytest.approx(1.0)
    order = np.argsort(features.rank(pct=True).mean(axis=1).to_numpy(), kind="stable")
    assert (np.diff(weights[order]) <= 1e-15).all()


@pytest.mark.parametrize("intensity", [0.0, -1.0])
def test_weights_reject_non_positive_intensity(source: pd.DataFrame, intensity: float) -> None:
    with pytest.raises(SimulationInputError, match="positiva"):
        drift_weights(source[DRIFT_FEATURES], intensity)


def test_selection_ignores_target_and_other_columns(source: pd.DataFrame) -> None:
    baseline = build_drift_batch(source, SEED, intensity=3.0, n_rows=N_ROWS)
    changed = source.copy()
    changed[TARGET] = 1 - changed[TARGET]
    changed["BILL_AMT1"] = changed["BILL_AMT1"][::-1].to_numpy()
    changed["AGE"] = 30
    other = build_drift_batch(changed, SEED, intensity=3.0, n_rows=N_ROWS)
    assert other[ID_COLUMN].tolist() == baseline[ID_COLUMN].tolist()


@pytest.mark.parametrize("scenario", [DATA_DRIFT_LIGHT, DATA_DRIFT_STRONG])
def test_drift_rows_are_identical_to_source_rows(source: pd.DataFrame, scenario: str) -> None:
    batch = build_drift_batch(source, SEED, SCENARIOS[scenario].intensity, n_rows=N_ROWS)
    assert len(batch) == N_ROWS
    assert batch[ID_COLUMN].is_unique
    assert set(batch[ID_COLUMN]) <= set(source[ID_COLUMN])
    expected = source.set_index(ID_COLUMN).loc[batch[ID_COLUMN]].reset_index()
    pd.testing.assert_frame_equal(batch, expected)  # features e rótulos preservados
    assert validate_batch(batch, TRAINING).valid
    assert validate_batch(batch.drop(columns=[TARGET]), INFERENCE).valid


def test_drift_is_deterministic(source: pd.DataFrame) -> None:
    first = build_drift_batch(source, SEED, intensity=1.0, n_rows=N_ROWS)
    again = build_drift_batch(source, SEED, intensity=1.0, n_rows=N_ROWS)
    pd.testing.assert_frame_equal(first, again)
    other = build_drift_batch(source, SEED + 1, intensity=1.0, n_rows=N_ROWS)
    assert set(first[ID_COLUMN]) != set(other[ID_COLUMN])


def test_descriptive_shift_for_this_fixture_and_seed(source: pd.DataFrame) -> None:
    """Deslocamento descritivo verificado para esta fixture e seed (não é garantia universal)."""
    control = build_control_batch(source, SEED, n_rows=N_ROWS)
    light = build_drift_batch(source, SEED, intensity=1.0, n_rows=N_ROWS)
    strong = build_drift_batch(source, SEED, intensity=3.0, n_rows=N_ROWS)
    scores = [_score(batch, source) for batch in (control, light, strong)]
    assert scores[0] > scores[1] > scores[2]
    for column in DRIFT_FEATURES:
        assert strong[column].mean() < light[column].mean() < source[column].mean()


def test_drift_rejects_source_smaller_than_batch(source: pd.DataFrame) -> None:
    with pytest.raises(SimulationInputError, match="são necessárias"):
        build_drift_batch(source, SEED, intensity=1.0, n_rows=N_SOURCE + 1)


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


@pytest.mark.parametrize("scenario", [DATA_DRIFT_LIGHT, DATA_DRIFT_STRONG])
def test_drift_manifest(
    data_root: Path, source: pd.DataFrame, tmp_path: Path, scenario: str
) -> None:
    output_dir = tmp_path / "simulation"
    manifest = _write(data_root, source, output_dir, scenario)
    csv_path, manifest_file = scenario_paths(output_dir, scenario)
    assert json.loads(manifest_file.read_text("utf-8")) == manifest
    assert manifest["period"] == SCENARIOS[scenario].period
    assert manifest["simulated"] is True
    assert manifest["intensity_k"] == SCENARIOS[scenario].intensity
    assert manifest["target_features"] == DRIFT_FEATURES
    assert "independe do alvo" in manifest["weights"]
    assert manifest["descriptive_shift"]["note"] == DESCRIPTIVE_NOTE
    assert set(manifest["descriptive_shift"]) == {*DRIFT_FEATURES, "note"}
    assert manifest["output"]["sha256"] == file_sha256(csv_path)
    assert manifest["drift_assessment"] == DRIFT_ASSESSMENT


def test_control_manifest_has_no_drift_fields(
    data_root: Path, source: pd.DataFrame, tmp_path: Path
) -> None:
    manifest = _write(data_root, source, tmp_path / "simulation", CONTROL)
    assert not {"intensity_k", "target_features", "weights", "descriptive_shift"} & set(manifest)


def test_drift_write_is_byte_reproducible(
    data_root: Path, source: pd.DataFrame, tmp_path: Path
) -> None:
    output_dir = tmp_path / "simulation"
    _write(data_root, source, output_dir, DATA_DRIFT_STRONG)
    files = scenario_paths(output_dir, DATA_DRIFT_STRONG)
    first = [file_sha256(path) for path in files]
    _write(data_root, source, output_dir, DATA_DRIFT_STRONG)
    assert [file_sha256(path) for path in files] == first
