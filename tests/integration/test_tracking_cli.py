import json
import os
import signal
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import pytest

from credit_risk import main as cli
from credit_risk.monitoring import tracking

UI_SMOKE_ENV = "CREDIT_RISK_UI_SMOKE"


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


LOOPBACK = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # sem proxy do ambiente


def _get(url: str) -> tuple[int, str]:
    with LOOPBACK.open(url, timeout=2) as response:
        return response.status, response.read().decode()


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@pytest.mark.skipif(
    os.environ.get(UI_SMOKE_ENV) != "1",
    reason=f"sobe o MLflow UI em 127.0.0.1; defina {UI_SMOKE_ENV}=1 para executar",
)
def test_mlflow_ui_health_on_loopback(root: Path) -> None:
    config = tracking.resolve_tracking(root)
    tracking.smoke_run(config)
    port = _free_port()
    env = {**os.environ, "MLFLOW_DISABLE_TELEMETRY": "true", "DO_NOT_TRACK": "1"}
    command = [sys.executable, "-m", "mlflow", "ui", "--backend-store-uri", config.tracking_uri,
               "--default-artifact-root", str(config.artifacts),
               "--host", "127.0.0.1", "--port", str(port)]  # fmt: skip
    server = subprocess.Popen(  # grupo próprio: encerra só o que o teste iniciou
        command, env=env, cwd=root, start_new_session=True,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )  # fmt: skip
    try:
        body, deadline = None, time.monotonic() + 90
        while body is None and time.monotonic() < deadline:
            try:
                body = _get(f"http://127.0.0.1:{port}/health")
            except OSError:
                assert server.poll() is None, "MLflow UI terminou antes de responder"
                time.sleep(0.5)
        assert body == (200, "OK")
        status, ui_config = _get(f"http://127.0.0.1:{port}/ajax-api/3.0/mlflow/ui-telemetry")
        assert (status, json.loads(ui_config)["disable_ui_telemetry"]) == (200, True)
    finally:
        os.killpg(server.pid, signal.SIGTERM)
        server.wait(timeout=30)
