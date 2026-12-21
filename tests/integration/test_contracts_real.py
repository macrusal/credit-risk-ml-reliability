"""Contratos no dataset real; pulado quando data/raw não contém o arquivo."""

from pathlib import Path

import pytest

from credit_risk.data.loader import TARGET, read_batch_csv, read_raw_credit
from credit_risk.data.prepare import PARTITION_PATHS, prepare_datasets
from credit_risk.validation.contracts import INFERENCE, TRAINING, validate_batch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_PATH = PROJECT_ROOT / "data" / "raw" / "default of credit card clients.xls"

pytestmark = pytest.mark.skipif(not RAW_PATH.is_file(), reason="dataset bruto ausente em data/raw")


@pytest.fixture(scope="module")
def prepared_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    output_dir = tmp_path_factory.mktemp("data")
    prepare_datasets(RAW_PATH, output_dir, seed=42)
    return output_dir


def test_raw_dataset_satisfies_training_contract() -> None:
    report = validate_batch(read_raw_credit(RAW_PATH), TRAINING)
    assert report.valid, report.summary()
    assert report.rows == 30_000


@pytest.mark.parametrize("partition", sorted(PARTITION_PATHS))
def test_partition_csv_satisfies_training_contract(prepared_dir: Path, partition: str) -> None:
    df = read_batch_csv(prepared_dir / PARTITION_PATHS[partition])
    report = validate_batch(df, TRAINING)
    assert report.valid, report.summary()


def test_production_without_target_satisfies_inference_contract(prepared_dir: Path) -> None:
    df = read_batch_csv(prepared_dir / PARTITION_PATHS["production"]).drop(columns=[TARGET])
    report = validate_batch(df, INFERENCE)
    assert report.valid, report.summary()
    assert report.rows == 6_001
