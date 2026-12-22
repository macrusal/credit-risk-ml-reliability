from pathlib import Path

import pandas as pd
import pytest

from credit_risk.data.loader import TARGET
from credit_risk.modeling.train import save_model, train_baseline
from credit_risk.monitoring.sensitivity import run_seeds, scenario_batch, summarize
from credit_risk.simulation.scenarios import (
    CONCEPT_DRIFT,
    CONTROL,
    DATA_DRIFT_STRONG,
    SCENARIOS,
    build_concept_batch,
    build_control_batch,
    build_drift_batch,
)
from tests.synthetic import synthetic_valid_frame

N_ROWS = 400


def _learnable(n: int, seed: int) -> pd.DataFrame:
    df = synthetic_valid_frame(n=n, seed=seed)
    df[TARGET] = (df["PAY_0"] == 2).astype("int64")
    return df


@pytest.fixture(scope="module")
def source() -> pd.DataFrame:
    return _learnable(1_000, 5)


@pytest.fixture(scope="module")
def model_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("model")
    files = {name: root / f"{name}.csv" for name in ("train", "evaluation")}
    for path in files.values():
        path.write_text("synthetic", encoding="utf-8")
    save_model(
        train_baseline(_learnable(600, 0), _learnable(200, 1), seed=42), root / "m", files, 42
    )
    return root / "m"


def test_scenario_batch_matches_simulation_builders(source: pd.DataFrame) -> None:
    expected = {
        CONTROL: build_control_batch(source, 7, N_ROWS),
        DATA_DRIFT_STRONG: build_drift_batch(source, 7, 3.0, N_ROWS),
        CONCEPT_DRIFT: build_concept_batch(source, 7, 0.3, N_ROWS)[0],
    }
    for scenario, batch in expected.items():
        pd.testing.assert_frame_equal(scenario_batch(SCENARIOS[scenario], source, 7, N_ROWS), batch)


def test_run_seeds_covers_every_seed_and_scenario(source: pd.DataFrame, model_dir: Path) -> None:
    runs = run_seeds(source, _learnable(1_500, 9), model_dir, [1, 2], N_ROWS)
    assert len(runs) == 2 * len(SCENARIOS)
    assert runs.groupby("seed")["scenario"].apply(list).tolist() == [list(SCENARIOS)] * 2
    assert set(runs.loc[runs["scenario"] == CONCEPT_DRIFT, "label_source"]) == {"sintético"}
    assert set(runs.loc[runs["scenario"] != CONCEPT_DRIFT, "label_source"]) == {"observado"}


def test_concept_drift_has_same_x_drift_as_control_per_seed(
    source: pd.DataFrame, model_dir: Path
) -> None:
    runs = run_seeds(source, _learnable(1_500, 9), model_dir, [1, 2, 3], N_ROWS).set_index(
        ["seed", "scenario"]
    )
    for seed in (1, 2, 3):
        for column in ("drift_features", "max_psi"):
            assert runs.loc[(seed, CONCEPT_DRIFT), column] == runs.loc[(seed, CONTROL), column]


def test_run_seeds_is_deterministic(source: pd.DataFrame, model_dir: Path) -> None:
    reference = _learnable(1_500, 9)
    first = run_seeds(source, reference, model_dir, [1, 2], N_ROWS)
    pd.testing.assert_frame_equal(first, run_seeds(source, reference, model_dir, [1, 2], N_ROWS))


def test_summarize_rates() -> None:
    base = {"period": "M3", "label_source": "observado", "max_psi": 0.2, "default_rate": 0.25}
    runs = pd.DataFrame(
        [
            {
                **base,
                "seed": 1,
                "scenario": DATA_DRIFT_STRONG,
                "features_with_drift": 2,
                "LIMIT_BAL_drift": True,
                "PAY_AMT1_drift": True,
                "other_features_drift": 0,
                "roc_auc": 0.70,
                "roc_auc_drop_indicator": True,
            },
            {
                **base,
                "seed": 2,
                "scenario": DATA_DRIFT_STRONG,
                "features_with_drift": 2,
                "LIMIT_BAL_drift": True,
                "PAY_AMT1_drift": False,
                "other_features_drift": 1,
                "roc_auc": 0.76,
                "roc_auc_drop_indicator": False,
            },
            {
                **base,
                "seed": 3,
                "scenario": DATA_DRIFT_STRONG,
                "features_with_drift": 0,
                "LIMIT_BAL_drift": False,
                "PAY_AMT1_drift": False,
                "other_features_drift": 0,
                "roc_auc": 0.74,
                "roc_auc_drop_indicator": False,
            },
            {
                **base,
                "seed": 4,
                "scenario": DATA_DRIFT_STRONG,
                "features_with_drift": 1,
                "LIMIT_BAL_drift": True,
                "PAY_AMT1_drift": False,
                "other_features_drift": 0,
                "roc_auc": 0.72,
                "roc_auc_drop_indicator": False,
            },
        ]
    )
    row = summarize(runs).iloc[0].to_dict()
    assert row["seeds"] == 4
    assert row["any_drift_rate"] == 0.75
    assert row["LIMIT_BAL_detection_rate"] == 0.75
    assert row["PAY_AMT1_detection_rate"] == 0.25
    assert row["both_targets_rate"] == 0.25
    assert row["other_features_rate"] == 0.25
    assert row["roc_auc_drop_rate"] == 0.25
    assert (row["roc_auc_min"], row["roc_auc_median"], row["roc_auc_max"]) == (0.70, 0.73, 0.76)
