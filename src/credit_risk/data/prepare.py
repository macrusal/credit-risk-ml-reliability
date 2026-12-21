"""Persistência das partições treino/referência, avaliação e produção, com manifesto."""

import json
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from typing import Any

from credit_risk.data.loader import file_sha256, read_raw_credit
from credit_risk.data.split import DEFAULT_SEED, DataSplit, split_dataset, summarize_split

PARTITION_PATHS = {
    "train": Path("reference") / "train.csv",
    "evaluation": Path("evaluation") / "evaluation.csv",
    "production": Path("production") / "production.csv",
}
MANIFEST_NAME = "split_manifest.json"


def write_partitions(split: DataSplit, output_dir: Path) -> dict[str, Path]:
    """Grava cada partição em CSV (sem índice, quebra de linha LF) e devolve os caminhos."""
    paths: dict[str, Path] = {}
    for name, part in split.partitions().items():
        path = output_dir / PARTITION_PATHS[name]
        path.parent.mkdir(parents=True, exist_ok=True)
        part.to_csv(path, index=False, lineterminator="\n")
        paths[name] = path
    return paths


def build_manifest(
    split: DataSplit, paths: dict[str, Path], source: Path, seed: int
) -> dict[str, Any]:
    summary = summarize_split(split)
    return {
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "seed": seed,
        "source": {"path": str(source), "sha256": file_sha256(source)},
        "partitions": {
            name: {**summary[name], "path": str(path), "sha256": file_sha256(path)}
            for name, path in paths.items()
        },
        "versions": {pkg: version(pkg) for pkg in ("pandas", "numpy", "scikit-learn")},
    }


def prepare_datasets(source: Path, output_dir: Path, seed: int = DEFAULT_SEED) -> dict[str, Any]:
    """Lê o bruto, separa, grava as partições e o manifesto em `output_dir`."""
    split = split_dataset(read_raw_credit(source), seed=seed)
    paths = write_partitions(split, output_dir)
    manifest = build_manifest(split, paths, source, seed)
    manifest_path = output_dir / MANIFEST_NAME
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", "utf-8")
    return manifest
