from pathlib import Path

import pandas as pd
from pandas.testing import assert_frame_equal

from credit_risk.data.loader import ID_COLUMN, file_sha256
from credit_risk.data.prepare import PARTITION_PATHS, build_manifest, write_partitions
from credit_risk.data.split import split_dataset
from tests.synthetic import synthetic_raw_frame


def _write(output_dir: Path) -> tuple[pd.DataFrame, dict[str, Path]]:
    df = synthetic_raw_frame()
    split = split_dataset(df, seed=42)
    return df, write_partitions(split, output_dir)


def test_write_partitions_creates_expected_files(tmp_path: Path) -> None:
    _, paths = _write(tmp_path)
    assert {name: path.relative_to(tmp_path) for name, path in paths.items()} == PARTITION_PATHS
    assert all(path.is_file() for path in paths.values())


def test_partitions_reload_identically_and_cover_all_rows(tmp_path: Path) -> None:
    df = synthetic_raw_frame()
    split = split_dataset(df, seed=42)
    paths = write_partitions(split, tmp_path)
    ids: list[int] = []
    for name, part in split.partitions().items():
        reloaded = pd.read_csv(paths[name])
        assert_frame_equal(reloaded, part.reset_index(drop=True))
        ids.extend(reloaded[ID_COLUMN])
    assert len(ids) == len(set(ids)) == len(df)


def test_rewrite_with_same_seed_is_byte_identical(tmp_path: Path) -> None:
    _, first = _write(tmp_path / "a")
    _, second = _write(tmp_path / "b")
    for name in first:
        assert file_sha256(first[name]) == file_sha256(second[name])


def test_manifest_records_seed_hashes_and_counts(tmp_path: Path) -> None:
    source = tmp_path / "raw.xls"
    source.write_bytes(b"synthetic")
    df = synthetic_raw_frame()
    split = split_dataset(df, seed=42)
    paths = write_partitions(split, tmp_path / "data")
    manifest = build_manifest(split, paths, source, seed=42)
    assert manifest["seed"] == 42
    assert manifest["source"]["sha256"] == file_sha256(source)
    assert sum(p["rows"] for p in manifest["partitions"].values()) == len(df)
    for name, info in manifest["partitions"].items():
        assert info["sha256"] == file_sha256(paths[name])
    assert set(manifest["versions"]) == {"pandas", "numpy", "scikit-learn"}
