import json
from pathlib import Path

import pandas as pd
import pytest

from credit_risk import main as cli
from credit_risk.data.loader import TARGET, file_sha256
from credit_risk.data.prepare import PARTITION_PATHS, prepare_datasets
from credit_risk.modeling.train import MODEL_FILE, save_model, train_baseline
from credit_risk.monitoring.scenario_report import METRICS_FILE, STATS_FILE, SYNTHETIC_METRICS_NOTE
from credit_risk.simulation.scenarios import (
    CONCEPT_DRIFT,
    CONTROL,
    DATA_DRIFT_STRONG,
    SCENARIOS,
    scenario_paths,
    write_scenario,
)
from tests.synthetic import synthetic_valid_frame

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_PATH = PROJECT_ROOT / "data" / "raw" / "default of credit card clients.xls"
requires_raw = pytest.mark.skipif(
    not RAW_PATH.is_file(), reason="dataset bruto ausente em data/raw"
)


def _learnable(n: int, seed: int) -> pd.DataFrame:
    df = synthetic_valid_frame(n=n, seed=seed)
    df[TARGET] = (df["PAY_0"] == 2).astype("int64")
    return df


@pytest.fixture
def workspace(tmp_path: Path) -> dict[str, Path]:
    """Referência, modelo sintético e os quatro cenários gerados de uma produção sintética."""
    reference = tmp_path / "train.csv"
    train_df = _learnable(1_000, 0)
    train_df.to_csv(reference, index=False, lineterminator="\n")
    evaluation = tmp_path / "evaluation.csv"
    _learnable(300, 1).to_csv(evaluation, index=False)
    result = train_baseline(train_df, _learnable(300, 1), seed=42)
    save_model(result, tmp_path / "model", {"train": reference, "evaluation": evaluation}, seed=42)

    root = tmp_path / "data"
    production = root / PARTITION_PATHS["production"]
    production.parent.mkdir(parents=True)
    source = _learnable(1_200, 2)
    source.to_csv(production, index=False, lineterminator="\n")
    split_manifest = root / "split_manifest.json"
    split_manifest.write_text(
        json.dumps({"partitions": {"production": {"sha256": file_sha256(production)}}}), "utf-8"
    )
    simulation = tmp_path / "simulation"
    for scenario in SCENARIOS:
        write_scenario(
            production, source, simulation, split_manifest, 42, n_rows=500, scenario=scenario
        )
    return {
        "reference": reference,
        "model": tmp_path / "model",
        "simulation": simulation,
        "output": tmp_path / "reports",
    }


def _monitor(ws: dict[str, Path], *extra: str) -> int:
    return cli.main(
        [
            "monitor",
            "--reference",
            str(ws["reference"]),
            "--simulation-dir",
            str(ws["simulation"]),
            "--model-dir",
            str(ws["model"]),
            "--output-dir",
            str(ws["output"]),
            *extra,
        ]
    )


def _outputs(output: Path) -> list[Path]:
    return sorted(path for path in output.rglob("*") if path.is_file())


def test_monitor_writes_stats_metrics_and_summary(workspace: dict[str, Path], capsys) -> None:
    assert _monitor(workspace) == cli.EXIT_OK
    assert "concept_drift (M4, rótulos sintético)" in capsys.readouterr().out
    output = workspace["output"]
    for scenario in SCENARIOS:
        assert (output / scenario / STATS_FILE).is_file()
        assert (output / scenario / METRICS_FILE).is_file()
    summary = json.loads((output / "summary.json").read_text("utf-8"))
    assert [row["scenario"] for row in summary] == list(SCENARIOS)
    config = json.loads((output / "config.json").read_text("utf-8"))
    assert config["parameters"]["ks"]["alpha"] == 0.05
    assert config["scenarios"][CONTROL] == file_sha256(
        scenario_paths(workspace["simulation"], CONTROL)[0]
    )
    assert not list(output.rglob("*.tmp"))


def test_monitor_is_byte_reproducible(workspace: dict[str, Path]) -> None:
    assert _monitor(workspace) == cli.EXIT_OK
    first = {path: file_sha256(path) for path in _outputs(workspace["output"])}
    assert _monitor(workspace) == cli.EXIT_OK
    assert {path: file_sha256(path) for path in _outputs(workspace["output"])} == first


def test_concept_drift_has_same_x_and_scores_as_control(workspace: dict[str, Path]) -> None:
    assert _monitor(workspace) == cli.EXIT_OK
    output = workspace["output"]
    stats = {s: pd.read_csv(output / s / STATS_FILE) for s in (CONTROL, CONCEPT_DRIFT)}
    pd.testing.assert_frame_equal(stats[CONTROL], stats[CONCEPT_DRIFT])
    metrics = {
        s: json.loads((output / s / METRICS_FILE).read_text("utf-8"))
        for s in (CONTROL, CONCEPT_DRIFT)
    }
    assert (
        metrics[CONTROL]["segment"]["mean_score"] == metrics[CONCEPT_DRIFT]["segment"]["mean_score"]
    )
    assert (
        metrics[CONTROL]["metrics"]["predicted_default_rate"]
        == (metrics[CONCEPT_DRIFT]["metrics"]["predicted_default_rate"])
    )
    assert metrics[CONCEPT_DRIFT]["label_source"] == "sintético"
    assert metrics[CONCEPT_DRIFT]["metrics_note"] == SYNTHETIC_METRICS_NOTE
    assert "metrics_note" not in metrics[CONTROL]


def test_monitor_subset_of_scenarios(workspace: dict[str, Path]) -> None:
    assert _monitor(workspace, "--scenarios", DATA_DRIFT_STRONG) == cli.EXIT_OK
    summary = json.loads((workspace["output"] / "summary.json").read_text("utf-8"))
    assert [row["scenario"] for row in summary] == [DATA_DRIFT_STRONG]


def test_monitor_tampered_batch_exit_2_writes_nothing(workspace: dict[str, Path]) -> None:
    csv_path = scenario_paths(workspace["simulation"], DATA_DRIFT_STRONG)[0]
    csv_path.write_text(csv_path.read_text("utf-8") + "\n", "utf-8")
    assert _monitor(workspace) == cli.EXIT_INPUT_ERROR
    assert not workspace["output"].exists()


def test_monitor_missing_reference_exit_2(workspace: dict[str, Path]) -> None:
    workspace["reference"].unlink()
    assert _monitor(workspace) == cli.EXIT_INPUT_ERROR
    assert not workspace["output"].exists()


def test_monitor_invalid_batch_exit_3_writes_nothing(workspace: dict[str, Path]) -> None:
    csv_path, manifest_file = scenario_paths(workspace["simulation"], CONTROL)
    batch = pd.read_csv(csv_path)
    batch.loc[0, "EDUCATION"] = 7
    batch.to_csv(csv_path, index=False)
    manifest = json.loads(manifest_file.read_text("utf-8"))
    manifest["output"]["sha256"] = file_sha256(csv_path)  # hash coerente, conteúdo inválido
    manifest_file.write_text(json.dumps(manifest), "utf-8")
    assert _monitor(workspace) == cli.EXIT_CONTRACT_VIOLATION
    assert not workspace["output"].exists()


def test_monitor_tampered_model_exit_4_writes_nothing(workspace: dict[str, Path]) -> None:
    model_file = workspace["model"] / MODEL_FILE
    model_file.write_bytes(model_file.read_bytes() + b"x")
    assert _monitor(workspace) == cli.EXIT_MODEL_ERROR
    assert not workspace["output"].exists()


# Resultados reais com seed 42 e parâmetros pré-definidos (docs/drift.md).
REAL_RESULTS = {
    "control": ([], 0.761),
    "data_drift_light": ([], 0.7714),
    "data_drift_strong": (["LIMIT_BAL", "PAY_AMT1"], 0.7694),
    "concept_drift": ([], 0.7027),
}


@requires_raw
def test_monitor_on_real_scenarios(tmp_path: Path) -> None:
    root = tmp_path / "data"
    prepare_datasets(RAW_PATH, root, seed=42)
    production = root / PARTITION_PATHS["production"]
    source = pd.read_csv(production)
    simulation = tmp_path / "simulation"
    for scenario in SCENARIOS:
        write_scenario(
            production, source, simulation, root / "split_manifest.json", 42, scenario=scenario
        )
    reference = root / PARTITION_PATHS["train"]
    model_dir = tmp_path / "model"
    files = {name: root / PARTITION_PATHS[name] for name in ("train", "evaluation")}
    result = train_baseline(pd.read_csv(files["train"]), pd.read_csv(files["evaluation"]), seed=42)
    save_model(result, model_dir, files, seed=42)
    output = tmp_path / "reports"
    ws = {"reference": reference, "simulation": simulation, "model": model_dir, "output": output}
    assert _monitor(ws) == cli.EXIT_OK

    summary = {
        row["scenario"]: row for row in json.loads((output / "summary.json").read_text("utf-8"))
    }
    for scenario, (features, roc_auc) in REAL_RESULTS.items():
        assert summary[scenario]["drift_features"] == ";".join(features)
        assert summary[scenario]["roc_auc"] == roc_auc
