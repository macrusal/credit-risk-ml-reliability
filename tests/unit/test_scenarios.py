import json
from pathlib import Path

import pandas as pd
import pytest

from credit_risk.data.loader import ID_COLUMN, TARGET, file_sha256
from credit_risk.simulation.scenarios import (
    CONTROL,
    DRIFT_ASSESSMENT,
    SimulationInputError,
    build_control_batch,
    scenario_paths,
    verify_production_source,
    write_scenario,
)
from credit_risk.validation.contracts import (
    INFERENCE,
    TRAINING,
    ContractViolationError,
    validate_batch,
)
from tests.synthetic import synthetic_valid_frame

N_SOURCE = 600
N_ROWS = 300


@pytest.fixture
def source() -> pd.DataFrame:
    df = synthetic_valid_frame(n=N_SOURCE, seed=7)
    df[ID_COLUMN] += 10_000  # IDs distintos de outros lotes sintéticos
    return df


@pytest.fixture
def data_root(tmp_path: Path, source: pd.DataFrame) -> Path:
    """Raiz `data/` sintética: produção gravada e manifesto da separação com o hash dela."""
    root = tmp_path / "data"
    production = root / "production" / "production.csv"
    production.parent.mkdir(parents=True)
    source.to_csv(production, index=False, lineterminator="\n")
    manifest = {"partitions": {"production": {"rows": N_SOURCE, "sha256": file_sha256(production)}}}
    (root / "split_manifest.json").write_text(json.dumps(manifest), "utf-8")
    return root


def _write(data_root: Path, source: pd.DataFrame, output_dir: Path, seed: int = 42) -> dict:
    return write_scenario(
        data_root / "production" / "production.csv",
        source,
        output_dir,
        data_root / "split_manifest.json",
        seed=seed,
        n_rows=N_ROWS,
    )


def test_control_rows_are_identical_to_source_rows(source: pd.DataFrame) -> None:
    batch = build_control_batch(source, seed=42, n_rows=N_ROWS)
    assert len(batch) == N_ROWS
    assert list(batch.columns) == list(source.columns)
    assert batch[ID_COLUMN].is_unique
    expected = source.set_index(ID_COLUMN).loc[batch[ID_COLUMN]].reset_index()
    pd.testing.assert_frame_equal(batch, expected)  # nenhuma feature ou rótulo alterado


def test_control_ids_come_only_from_source(source: pd.DataFrame) -> None:
    batch = build_control_batch(source, seed=42, n_rows=N_ROWS)
    assert set(batch[ID_COLUMN]) <= set(source[ID_COLUMN])
    reference = synthetic_valid_frame(n=N_SOURCE, seed=8)  # IDs 1..600, fora da origem
    assert set(batch[ID_COLUMN]).isdisjoint(reference[ID_COLUMN])


def test_control_passes_training_and_inference_contracts(source: pd.DataFrame) -> None:
    batch = build_control_batch(source, seed=42, n_rows=N_ROWS)
    assert validate_batch(batch, TRAINING).valid
    assert validate_batch(batch.drop(columns=[TARGET]), INFERENCE).valid


def test_control_is_deterministic(source: pd.DataFrame) -> None:
    first = build_control_batch(source, seed=42, n_rows=N_ROWS)
    pd.testing.assert_frame_equal(first, build_control_batch(source, seed=42, n_rows=N_ROWS))
    other = build_control_batch(source, seed=43, n_rows=N_ROWS)
    assert set(first[ID_COLUMN]) != set(other[ID_COLUMN])


def test_control_rejects_source_smaller_than_batch(source: pd.DataFrame) -> None:
    with pytest.raises(SimulationInputError, match="são necessárias"):
        build_control_batch(source, seed=42, n_rows=N_SOURCE + 1)


def test_control_rejects_invalid_source(source: pd.DataFrame) -> None:
    source.loc[0, "EDUCATION"] = 7
    with pytest.raises(ContractViolationError):
        build_control_batch(source, seed=42, n_rows=N_ROWS)


def test_source_without_target_is_rejected(source: pd.DataFrame) -> None:
    with pytest.raises(ContractViolationError):
        build_control_batch(source.drop(columns=[TARGET]), seed=42, n_rows=N_ROWS)


def test_write_scenario_manifest(data_root: Path, source: pd.DataFrame, tmp_path: Path) -> None:
    output_dir = tmp_path / "simulation"
    manifest = _write(data_root, source, output_dir)
    csv_path, manifest_file = scenario_paths(output_dir, CONTROL)
    assert json.loads(manifest_file.read_text("utf-8")) == manifest
    assert manifest["scenario"] == CONTROL
    assert manifest["period"] == "M1"
    assert manifest["simulated"] is True
    assert manifest["seed"] == 42
    assert manifest["rows"] == N_ROWS
    assert manifest["source"]["rows"] == N_SOURCE
    assert manifest["source"]["sha256"] == file_sha256(data_root / "production" / "production.csv")
    assert manifest["output"]["sha256"] == file_sha256(csv_path)
    assert manifest["contracts"] == {TRAINING: "válido", INFERENCE: "válido"}
    assert manifest["drift_assessment"] == DRIFT_ASSESSMENT
    assert "não representa coorte temporal real" in manifest["note"]
    assert not list(output_dir.glob("*.tmp"))


def test_write_scenario_is_byte_reproducible(
    data_root: Path, source: pd.DataFrame, tmp_path: Path
) -> None:
    output_dir = tmp_path / "simulation"
    _write(data_root, source, output_dir)
    files = scenario_paths(output_dir, CONTROL)
    first = [file_sha256(path) for path in files]
    _write(data_root, source, output_dir)
    assert [file_sha256(path) for path in files] == first


def test_write_scenario_preserves_source(
    data_root: Path, source: pd.DataFrame, tmp_path: Path
) -> None:
    production = data_root / "production" / "production.csv"
    before = file_sha256(production)
    _write(data_root, source, tmp_path / "simulation")
    assert file_sha256(production) == before


@pytest.mark.parametrize("protected", ["raw", "reference", "evaluation", "production"])
def test_write_scenario_refuses_original_data_dirs(
    data_root: Path, source: pd.DataFrame, protected: str
) -> None:
    output_dir = data_root / protected / "simulation"
    with pytest.raises(SimulationInputError, match="dados originais"):
        _write(data_root, source, output_dir)
    assert not output_dir.exists()


def test_write_scenario_rejects_unknown_scenario(
    data_root: Path, source: pd.DataFrame, tmp_path: Path
) -> None:
    with pytest.raises(SimulationInputError, match="Cenário desconhecido"):
        write_scenario(
            data_root / "production" / "production.csv",
            source,
            tmp_path / "simulation",
            data_root / "split_manifest.json",
            seed=42,
            scenario="data_drift",
        )


def test_verify_source_accepts_registered_production(data_root: Path) -> None:
    production = verify_production_source(
        data_root / "production" / "production.csv", data_root / "split_manifest.json"
    )
    assert production["rows"] == N_SOURCE


def test_verify_source_rejects_other_file(data_root: Path, tmp_path: Path) -> None:
    other = tmp_path / "other.csv"
    synthetic_valid_frame(n=N_SOURCE, seed=9).to_csv(other, index=False)
    with pytest.raises(SimulationInputError, match="diferente da partição de produção"):
        verify_production_source(other, data_root / "split_manifest.json")


@pytest.mark.parametrize(
    "content", [None, "{", '{"partitions": {}}'], ids=["ausente", "json", "chave"]
)
def test_verify_source_rejects_bad_split_manifest(data_root: Path, content: str | None) -> None:
    manifest = data_root / "split_manifest.json"
    if content is None:
        manifest.unlink()
    else:
        manifest.write_text(content, "utf-8")
    with pytest.raises(SimulationInputError, match="Manifesto da separação"):
        verify_production_source(data_root / "production" / "production.csv", manifest)
