import json
from pathlib import Path

import pandas as pd
import pytest

from credit_risk import main as cli
from credit_risk.data.loader import ID_COLUMN, TARGET, file_sha256
from credit_risk.data.prepare import PARTITION_PATHS, prepare_datasets
from credit_risk.simulation.scenarios import (
    CONCEPT_DRIFT,
    CONTROL,
    DATA_DRIFT_LIGHT,
    DATA_DRIFT_STRONG,
    DEFAULT_ROWS,
    DRIFT_FEATURES,
    scenario_paths,
)
from tests.synthetic import synthetic_valid_frame

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_PATH = PROJECT_ROOT / "data" / "raw" / "default of credit card clients.xls"
requires_raw = pytest.mark.skipif(
    not RAW_PATH.is_file(), reason="dataset bruto ausente em data/raw"
)


def _simulate(
    data_root: Path,
    output_dir: Path,
    source: Path | None = None,
    rows: int = 300,
    scenario: str = CONTROL,
) -> int:
    source = source or data_root / PARTITION_PATHS["production"]
    return cli.main(
        [
            "simulate",
            "--scenario",
            scenario,
            "--input",
            str(source),
            "--split-manifest",
            str(data_root / "split_manifest.json"),
            "--output-dir",
            str(output_dir),
            "--rows",
            str(rows),
            "--seed",
            "42",
        ]
    )


@pytest.fixture
def synthetic_root(tmp_path: Path) -> Path:
    root = tmp_path / "data"
    production = root / PARTITION_PATHS["production"]
    production.parent.mkdir(parents=True)
    synthetic_valid_frame(n=600, seed=7).to_csv(production, index=False, lineterminator="\n")
    manifest = {"partitions": {"production": {"rows": 600, "sha256": file_sha256(production)}}}
    (root / "split_manifest.json").write_text(json.dumps(manifest), "utf-8")
    return root


def test_simulate_control_exit_0(synthetic_root: Path, tmp_path: Path, capsys) -> None:
    output_dir = tmp_path / "simulation"
    assert _simulate(synthetic_root, output_dir) == cli.EXIT_OK
    out = capsys.readouterr().out
    assert "período simulado M1" in out
    assert "não avaliado" in out
    csv_path, manifest_file = scenario_paths(output_dir, CONTROL)
    assert len(pd.read_csv(csv_path)) == 300
    assert manifest_file.is_file()


@pytest.mark.parametrize(
    ("scenario", "period"),
    [(DATA_DRIFT_LIGHT, "M2"), (DATA_DRIFT_STRONG, "M3"), (CONCEPT_DRIFT, "M4")],
)
def test_simulate_drift_exit_0(
    synthetic_root: Path, tmp_path: Path, capsys, scenario: str, period: str
) -> None:
    output_dir = tmp_path / "simulation"
    assert _simulate(synthetic_root, output_dir, scenario=scenario) == cli.EXIT_OK
    assert f"período simulado {period}" in capsys.readouterr().out
    csv_path, manifest_file = scenario_paths(output_dir, scenario)
    assert len(pd.read_csv(csv_path)) == 300
    assert json.loads(manifest_file.read_text("utf-8"))["scenario"] == scenario


def test_simulate_all_matches_individual_runs(synthetic_root: Path, tmp_path: Path) -> None:
    together, apart = tmp_path / "together", tmp_path / "apart"
    assert _simulate(synthetic_root, together, scenario="all") == cli.EXIT_OK
    for scenario in (CONTROL, DATA_DRIFT_LIGHT, DATA_DRIFT_STRONG, CONCEPT_DRIFT):
        assert _simulate(synthetic_root, apart, scenario=scenario) == cli.EXIT_OK
        assert file_sha256(scenario_paths(together, scenario)[0]) == file_sha256(
            scenario_paths(apart, scenario)[0]
        )


def test_simulate_all_invalid_source_writes_nothing(tmp_path: Path) -> None:
    root = tmp_path / "data"
    production = root / PARTITION_PATHS["production"]
    production.parent.mkdir(parents=True)
    invalid = synthetic_valid_frame(n=600, seed=7)
    invalid.loc[0, "EDUCATION"] = 7
    invalid.to_csv(production, index=False)
    manifest = {"partitions": {"production": {"sha256": file_sha256(production)}}}
    (root / "split_manifest.json").write_text(json.dumps(manifest), "utf-8")
    output_dir = tmp_path / "simulation"
    assert _simulate(root, output_dir, scenario="all") == cli.EXIT_CONTRACT_VIOLATION
    assert not output_dir.exists()


def test_simulate_other_source_exit_2_writes_nothing(synthetic_root: Path, tmp_path: Path) -> None:
    other = tmp_path / "other.csv"
    synthetic_valid_frame(n=600, seed=8).to_csv(other, index=False)
    output_dir = tmp_path / "simulation"
    assert _simulate(synthetic_root, output_dir, source=other) == cli.EXIT_INPUT_ERROR
    assert not output_dir.exists()


def test_simulate_protected_output_exit_2(synthetic_root: Path) -> None:
    output_dir = synthetic_root / "production" / "sim"
    assert _simulate(synthetic_root, output_dir) == cli.EXIT_INPUT_ERROR
    assert not output_dir.exists()


def test_simulate_too_many_rows_exit_2(synthetic_root: Path, tmp_path: Path) -> None:
    output_dir = tmp_path / "simulation"
    assert _simulate(synthetic_root, output_dir, rows=601) == cli.EXIT_INPUT_ERROR
    assert not output_dir.exists()


def test_simulate_invalid_source_exit_3(tmp_path: Path) -> None:
    root = tmp_path / "data"
    production = root / PARTITION_PATHS["production"]
    production.parent.mkdir(parents=True)
    invalid = synthetic_valid_frame(n=600, seed=7)
    invalid.loc[0, "LIMIT_BAL"] = -1
    invalid.to_csv(production, index=False)
    manifest = {"partitions": {"production": {"sha256": file_sha256(production)}}}
    (root / "split_manifest.json").write_text(json.dumps(manifest), "utf-8")
    output_dir = tmp_path / "simulation"
    assert _simulate(root, output_dir) == cli.EXIT_CONTRACT_VIOLATION
    assert not output_dir.exists()


@requires_raw
def test_simulate_control_on_real_production(tmp_path: Path) -> None:
    root = tmp_path / "data"
    prepare_datasets(RAW_PATH, root, seed=42)
    production = root / PARTITION_PATHS["production"]
    before = file_sha256(production)
    output_dir = tmp_path / "simulation"
    assert _simulate(root, output_dir, rows=DEFAULT_ROWS) == cli.EXIT_OK

    csv_path, manifest_file = scenario_paths(output_dir, CONTROL)
    batch = pd.read_csv(csv_path)
    manifest = json.loads(manifest_file.read_text("utf-8"))
    assert len(batch) == manifest["rows"] == DEFAULT_ROWS
    assert manifest["source"]["rows"] == 6_001
    assert file_sha256(production) == before

    ids = set(batch[ID_COLUMN])
    assert len(ids) == DEFAULT_ROWS
    assert ids <= set(pd.read_csv(production)[ID_COLUMN])
    for name in ("train", "evaluation"):
        assert ids.isdisjoint(pd.read_csv(root / PARTITION_PATHS[name])[ID_COLUMN])


# SHA-256 dos lotes reais com seed 42 (docs/drift.md); o controle é o mesmo da tarefa 2.1.
REAL_BATCH_SHA256 = {
    CONTROL: "a5a84be7557213f551294783a7437db8cd7f861034751bcfa5e6c07d5b0062c8",
    DATA_DRIFT_LIGHT: "f4dcd7ddb27440552fafecb7a2dc5cd2711ec3718eba8aeaccb4abec03e594ba",
    DATA_DRIFT_STRONG: "08e1981f57b86e7f260ccedc633415936a397eaa4c00abc8a322e567979f4e48",
    CONCEPT_DRIFT: "6c645e35c9c873e1fda92d732fb70f38071fb09d1627b361d623d1a80a2924e3",
}


@requires_raw
def test_simulate_all_scenarios_on_real_production(tmp_path: Path) -> None:
    root = tmp_path / "data"
    prepare_datasets(RAW_PATH, root, seed=42)
    production = pd.read_csv(root / PARTITION_PATHS["production"])
    seen = set().union(
        *(pd.read_csv(root / PARTITION_PATHS[name])[ID_COLUMN] for name in ("train", "evaluation"))
    )
    output_dir = tmp_path / "simulation"
    batches = {}
    for scenario, expected in REAL_BATCH_SHA256.items():
        assert _simulate(root, output_dir, rows=DEFAULT_ROWS, scenario=scenario) == cli.EXIT_OK
        csv_path, _ = scenario_paths(output_dir, scenario)
        assert file_sha256(csv_path) == expected
        batches[scenario] = batch = pd.read_csv(csv_path)
        assert batch[ID_COLUMN].is_unique
        assert set(batch[ID_COLUMN]).isdisjoint(seen)

    # Deslocamento descritivo verificado para seed 42 nestes dados (não é teste de drift).
    for column in DRIFT_FEATURES:
        medians = [batches[s][column].median() for s in (DATA_DRIFT_LIGHT, DATA_DRIFT_STRONG)]
        assert medians[1] < medians[0] < production[column].median()

    # Concept drift: mesma X e IDs do controle; só rótulos 0 -> 1 mudam.
    control, concept = batches[CONTROL], batches[CONCEPT_DRIFT]
    features = [c for c in control.columns if c != TARGET]
    pd.testing.assert_frame_equal(concept[features], control[features])
    changed = concept[TARGET] != control[TARGET]
    assert (control.loc[changed, TARGET] == 0).all()
    manifest = json.loads(scenario_paths(output_dir, CONCEPT_DRIFT)[1].read_text("utf-8"))
    assert manifest["label_changes"]["flipped_0_to_1"] == int(changed.sum()) == 171
