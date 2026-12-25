import json
import os
import re
from pathlib import Path

import pandas as pd
import pytest

from credit_risk import main as cli
from credit_risk.data.loader import ID_COLUMN, TARGET, file_sha256
from credit_risk.data.prepare import MANIFEST_NAME, PARTITION_PATHS, prepare_datasets
from credit_risk.modeling.train import save_model, train_baseline
from credit_risk.monitoring import tracking
from credit_risk.monitoring.demo import DEMO_BATCHES, SUMMARY_CSV, SUMMARY_JSON
from credit_risk.simulation.invalid_batch import write_invalid_batch
from credit_risk.simulation.scenarios import CONTROL, SCENARIOS, scenario_paths, write_scenario
from tests.synthetic import synthetic_valid_frame
from tests.ui_server import UI_SMOKE_ENV, get, loopback_ui, post_json

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_PATH = PROJECT_ROOT / "data" / "raw" / "default of credit card clients.xls"
requires_raw = pytest.mark.skipif(
    not RAW_PATH.is_file(), reason="dataset bruto ausente em data/raw"
)
ID_OFFSET = 9_870_000


def _learnable(n: int, seed: int) -> pd.DataFrame:
    df = synthetic_valid_frame(n=n, seed=seed)
    df[TARGET] = (df["PAY_0"] == 2).astype("int64")
    return df


def _isolate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for name in tracking.URI_ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(tracking, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(cli, "PROJECT_ROOT", tmp_path)
    monkeypatch.chdir(tmp_path)


@pytest.fixture
def ws(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Path]:
    _isolate(tmp_path, monkeypatch)
    root = tmp_path / "data"
    production = root / PARTITION_PATHS["production"]
    production.parent.mkdir(parents=True)
    source = _learnable(1_200, 2)
    source[ID_COLUMN] += ID_OFFSET
    source.to_csv(production, index=False, lineterminator="\n")
    manifest = {"partitions": {"production": {"sha256": file_sha256(production)}}}
    (root / MANIFEST_NAME).write_text(json.dumps(manifest), "utf-8")
    for scenario in SCENARIOS:
        write_scenario(production, source, root / "simulation", root / MANIFEST_NAME, 42, 500,
                       scenario)  # fmt: skip
    invalid = root / "production" / "invalid.csv"
    write_invalid_batch(production, source, invalid, seed=42)
    reference = root / PARTITION_PATHS["train"]
    reference.parent.mkdir(parents=True)
    _learnable(1_500, 0).to_csv(reference, index=False, lineterminator="\n")
    files = {"train": reference, "evaluation": tmp_path / "evaluation.csv"}
    _learnable(400, 1).to_csv(files["evaluation"], index=False)
    save_model(train_baseline(_learnable(1_500, 0), _learnable(400, 1), seed=42),
               tmp_path / "model", files, seed=42)  # fmt: skip
    return {"root": tmp_path, "simulation": root / "simulation", "invalid": invalid,
            "reference": reference, "model": tmp_path / "model",
            "output": tmp_path / "reports" / "observability"}  # fmt: skip


def _demo(ws: dict[str, Path]) -> int:
    return cli.main(
        ["demo", "--simulation-dir", str(ws["simulation"]), "--invalid", str(ws["invalid"]),
         "--reference", str(ws["reference"]), "--model-dir", str(ws["model"]),
         "--output-dir", str(ws["output"])]
    )  # fmt: skip


def _summary(ws: dict[str, Path]) -> dict:
    return json.loads((ws["output"] / SUMMARY_JSON).read_text("utf-8"))


def _runs(ws: dict[str, Path], demo_id: str) -> list:
    mlflow = tracking.client(tracking.resolve_tracking(ws["root"]))
    experiment = mlflow.get_experiment_by_name(tracking.EXPERIMENT)
    return mlflow.search_runs([experiment.experiment_id], f"tags.demo_id = '{demo_id}'")


def test_demo_exit_0_with_five_runs_read_from_backend(ws: dict[str, Path], capsys) -> None:
    assert _demo(ws) == cli.EXIT_OK
    out = capsys.readouterr().out
    summary = _summary(ws)
    demo_id, rows = summary["demo_id"], summary["batches"]
    assert f"tags.demo_id = '{demo_id}'" in out
    assert [row["role"] for row in rows] == [batch.role for batch in DEMO_BATCHES]
    assert all(row["matches_expected"] for row in rows)
    runs = {run.data.tags["demo_role"]: run for run in _runs(ws, demo_id)}
    assert set(runs) == {batch.role for batch in DEMO_BATCHES}
    for row in rows:
        run = runs[row["role"]]
        assert (row["run_id"], row["mlflow_status"]) == (run.info.run_id, run.info.status)
        assert row["alert_max_severity"] == run.data.tags["alert_max_severity"]
        assert row["alerts_info"] == run.data.metrics["alerts_info"]
    invalid = rows[-1]
    assert (invalid["mlflow_status"], invalid["exit_code"], invalid["alert_max_severity"]) == (
        "FAILED", cli.EXIT_CONTRACT_VIOLATION, "CRITICAL",
    )  # fmt: skip
    assert invalid["roc_auc"] is None and invalid["drift_features"] == ""
    concept = next(row for row in rows if row["role"] == "concept_drift")
    assert concept["label_source"] == "sintético"
    table = pd.read_csv(ws["output"] / SUMMARY_CSV)
    assert len(table) == len(DEMO_BATCHES) and set(table["demo_id"]) == {demo_id}


def test_demo_divergence_exit_1(ws: dict[str, Path], capsys) -> None:
    csv_path = scenario_paths(ws["simulation"], CONTROL)[0]
    csv_path.write_text(csv_path.read_text("utf-8") + "\n", "utf-8")  # normal passa a falhar
    assert _demo(ws) == 1
    assert "divergente do esperado: normal" in capsys.readouterr().err
    rows = {row["role"]: row for row in _summary(ws)["batches"]}
    assert (rows["normal"]["matches_expected"], rows["normal"]["exit_code"]) == (False, 2)
    assert all(row["matches_expected"] for role, row in rows.items() if role != "normal")


def test_demo_missing_input_exit_2_before_any_run(ws: dict[str, Path], capsys) -> None:
    scenario_paths(ws["simulation"], CONTROL)[1].unlink()
    assert _demo(ws) == cli.EXIT_INPUT_ERROR
    assert "arquivos da demonstração ausentes" in capsys.readouterr().err
    assert not (ws["root"] / "mlruns").exists() and not ws["output"].exists()


def test_demo_summary_has_no_ids(ws: dict[str, Path]) -> None:
    assert _demo(ws) == cli.EXIT_OK
    ids = set(pd.read_csv(ws["invalid"])[ID_COLUMN].astype(float))
    for name in (SUMMARY_JSON, SUMMARY_CSV):
        text = (ws["output"] / name).read_text("utf-8")
        assert not {float(n) for n in re.findall(r"\d+(?:\.\d+)?", text)} & ids


@pytest.mark.skipif(
    os.environ.get(UI_SMOKE_ENV) != "1",
    reason=f"sobe o MLflow UI em 127.0.0.1; defina {UI_SMOKE_ENV}=1 para executar",
)
def test_ui_serves_demo_runs_on_loopback(ws: dict[str, Path]) -> None:
    assert _demo(ws) == cli.EXIT_OK
    demo_id = _summary(ws)["demo_id"]
    config = tracking.resolve_tracking(ws["root"])
    with loopback_ui(config, ws["root"]) as base:
        _, body = get(f"{base}/api/2.0/mlflow/experiments/get-by-name?experiment_name="
                      f"{tracking.EXPERIMENT}")  # fmt: skip
        experiment_id = json.loads(body)["experiment"]["experiment_id"]
        found = post_json(f"{base}/api/2.0/mlflow/runs/search",
                          {"experiment_ids": [experiment_id],
                           "filter": f"tags.demo_id = '{demo_id}'"})["runs"]  # fmt: skip
    tags = [{t["key"]: t["value"] for t in run["data"]["tags"]} for run in found]
    assert sorted(t["demo_role"] for t in tags) == sorted(batch.role for batch in DEMO_BATCHES)
    by_role = {t["demo_role"]: t for t in tags}
    assert by_role["invalido"]["alert_max_severity"] == "CRITICAL"
    assert by_role["normal"]["pipeline_status"] == "succeeded"


# Demonstração com os lotes reais (seed 42); mesmos valores da 3.3 (docs/observability.md).
REAL_DEMO = {
    "normal": ("FINISHED", 0, "NONE", "", 0.7610),
    "baixa_intensidade": ("FINISHED", 0, "INFO", "", 0.7714),
    "data_drift": ("FINISHED", 0, "WARNING", "LIMIT_BAL;PAY_AMT1", 0.7694),
    "concept_drift": ("FINISHED", 0, "WARNING", "", 0.7027),
    "invalido": ("FAILED", 3, "CRITICAL", "", None),
}


@requires_raw
def test_demo_on_real_batches(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _isolate(tmp_path, monkeypatch)
    root = tmp_path / "data"
    prepare_datasets(RAW_PATH, root, seed=42)
    files = {name: root / PARTITION_PATHS[name] for name in ("train", "evaluation")}
    result = train_baseline(pd.read_csv(files["train"]), pd.read_csv(files["evaluation"]), 42)
    save_model(result, tmp_path / "model", files, seed=42)
    production = root / PARTITION_PATHS["production"]
    source = pd.read_csv(production)
    for scenario in SCENARIOS:
        write_scenario(production, source, root / "simulation", root / MANIFEST_NAME, 42, 3_000,
                       scenario)  # fmt: skip
    invalid = root / "production" / "invalid.csv"
    write_invalid_batch(production, source, invalid, seed=42)
    ws = {"simulation": root / "simulation", "invalid": invalid, "reference": files["train"],
          "model": tmp_path / "model", "output": tmp_path / "out"}  # fmt: skip
    assert _demo(ws) == cli.EXIT_OK
    for row in _summary(ws)["batches"]:
        status, exit_code, severity, drifted, roc_auc = REAL_DEMO[row["role"]]
        assert (row["mlflow_status"], row["exit_code"], row["alert_max_severity"]) == (
            status, exit_code, severity,
        )  # fmt: skip
        assert (row["drift_features"], row["roc_auc"]) == (drifted, roc_auc)
        assert row["observability_status"] == "complete" and row["matches_expected"]
