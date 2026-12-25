import json
import os
from pathlib import Path

import pytest

from credit_risk import main as cli
from credit_risk.monitoring import tracking
from tests.ui_server import UI_SMOKE_ENV, get, loopback_ui


@pytest.fixture
def root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    for name in tracking.URI_ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(tracking, "PROJECT_ROOT", tmp_path)
    monkeypatch.chdir(tmp_path)
    return tmp_path


def test_tracking_check_exit_0_and_reuses_experiment(root: Path, capsys) -> None:
    assert cli.main(["tracking-check"]) == cli.EXIT_OK
    first = capsys.readouterr().out
    assert f"sqlite:///{root.resolve() / 'mlruns' / 'mlflow.db'}" in first
    assert "FINISHED" in first and "smoke/tracking_check.json" in first
    assert cli.main(["tracking-check"]) == cli.EXIT_OK
    config = tracking.resolve_tracking(root)
    mlflow = tracking.client(config)
    (experiment,) = mlflow.search_experiments(filter_string=f"name = '{tracking.EXPERIMENT}'")
    assert len(mlflow.search_runs([experiment.experiment_id])) == 2


@pytest.mark.parametrize("uri", ["https://tracking.example.com", "databricks"])
def test_tracking_check_remote_uri_exit_2(
    root: Path, monkeypatch: pytest.MonkeyPatch, capsys, uri: str
) -> None:
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    assert cli.main(["tracking-check"]) == cli.EXIT_INPUT_ERROR
    assert "Tracking recusado" in capsys.readouterr().err
    assert not (root / "mlruns").exists()


@pytest.mark.skipif(
    os.environ.get(UI_SMOKE_ENV) != "1",
    reason=f"sobe o MLflow UI em 127.0.0.1; defina {UI_SMOKE_ENV}=1 para executar",
)
def test_mlflow_ui_health_on_loopback(root: Path) -> None:
    config = tracking.resolve_tracking(root)
    tracking.smoke_run(config)
    with loopback_ui(config, root) as base:
        assert get(f"{base}/health") == (200, "OK")
        status, ui_config = get(f"{base}/ajax-api/3.0/mlflow/ui-telemetry")
        assert (status, json.loads(ui_config)["disable_ui_telemetry"]) == (200, True)
