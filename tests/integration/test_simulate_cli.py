import json
from pathlib import Path

import pandas as pd
import pytest

from credit_risk import main as cli
from credit_risk.data.loader import ID_COLUMN, file_sha256
from credit_risk.data.prepare import PARTITION_PATHS, prepare_datasets
from credit_risk.simulation.scenarios import CONTROL, DEFAULT_ROWS, scenario_paths
from tests.synthetic import synthetic_valid_frame

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_PATH = PROJECT_ROOT / "data" / "raw" / "default of credit card clients.xls"
requires_raw = pytest.mark.skipif(
    not RAW_PATH.is_file(), reason="dataset bruto ausente em data/raw"
)


def _simulate(
    data_root: Path, output_dir: Path, source: Path | None = None, rows: int = 300
) -> int:
    source = source or data_root / PARTITION_PATHS["production"]
    return cli.main(
        [
            "simulate",
            "--scenario",
            CONTROL,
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
