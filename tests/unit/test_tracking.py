import json
import os
import socket
import subprocess
import sys
from pathlib import Path

import pytest

from credit_risk.monitoring.tracking import (
    EXPERIMENT,
    SMOKE_ARTIFACT,
    TrackingConfigError,
    artifact_path,
    client,
    ensure_experiment,
    resolve_tracking,
    smoke_artifacts,
    smoke_run,
    sqlite_path,
)


@pytest.fixture
def root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    for name in ("MLFLOW_TRACKING_URI", "MLFLOW_REGISTRY_URI"):
        monkeypatch.delenv(name, raising=False)
    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.chdir(project)
    return project


def test_config_points_inside_project_store(root: Path) -> None:
    config = resolve_tracking(root)
    store = root.resolve() / "mlruns"
    assert config.tracking_uri == f"sqlite:///{store / 'mlflow.db'}"
    assert config.artifacts == store / "artifacts"


def test_sqlite_inside_store_is_accepted(root: Path) -> None:
    store = resolve_tracking(root).store
    assert sqlite_path(f"sqlite:///{store / 'mlflow.db'}", store) == store / "mlflow.db"
    assert sqlite_path("sqlite:///mlruns/mlflow.db", store) == store / "mlflow.db"


@pytest.mark.parametrize(
    "uri",
    [
        "http://127.0.0.1:5000",
        "https://tracking.example.com",
        "databricks",
        "databricks://perfil",
        "file:///tmp/mlruns",
        "mlruns",
        "postgresql://usuario@host/db",
        "sqlite:////tmp/fora/mlflow.db",
        "sqlite:///mlruns/../fora.db",
        "sqlite:///../mlruns/mlflow.db",
    ],
)
def test_non_local_or_escaping_uri_is_rejected(root: Path, uri: str) -> None:
    with pytest.raises(TrackingConfigError):
        sqlite_path(uri, resolve_tracking(root).store)


@pytest.mark.parametrize("name", ["MLFLOW_TRACKING_URI", "MLFLOW_REGISTRY_URI"])
@pytest.mark.parametrize("uri", ["https://tracking.example.com", "sqlite:////tmp/fora.db"])
def test_environment_uri_outside_project_is_rejected(
    root: Path, monkeypatch: pytest.MonkeyPatch, name: str, uri: str
) -> None:
    monkeypatch.setenv(name, uri)
    with pytest.raises(TrackingConfigError):
        resolve_tracking(root)
    assert not (root / "mlruns").exists()


def test_environment_uri_inside_store_is_accepted(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "sqlite:///mlruns/mlflow.db")
    assert resolve_tracking(root).store == root.resolve() / "mlruns"


def test_store_symlink_escaping_project_is_rejected(root: Path, tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    (root / "mlruns").symlink_to(outside, target_is_directory=True)
    with pytest.raises(TrackingConfigError, match="fora de"):
        resolve_tracking(root)


def test_artifacts_symlink_escaping_store_is_rejected(root: Path, tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    (root / "mlruns").mkdir()
    (root / "mlruns" / "artifacts").symlink_to(outside, target_is_directory=True)
    with pytest.raises(TrackingConfigError, match="destino de artefatos"):
        resolve_tracking(root)


@pytest.mark.parametrize(
    "location",
    ["s3://bucket/mlruns", "https://host/artifacts", "mlflow-artifacts:/1", "file://host/x"],
)
def test_remote_artifact_location_is_rejected(root: Path, location: str) -> None:
    with pytest.raises(TrackingConfigError, match="não local"):
        artifact_path(location, resolve_tracking(root).artifacts)


def test_artifact_location_outside_store_is_rejected(root: Path, tmp_path: Path) -> None:
    artifacts = resolve_tracking(root).artifacts
    for location in ((tmp_path / "x").as_uri(), str(artifacts / ".." / ".." / "x")):
        with pytest.raises(TrackingConfigError, match="fora de"):
            artifact_path(location, artifacts)


def test_smoke_run_is_logged_and_read_back(root: Path) -> None:
    config = resolve_tracking(root)
    run = smoke_run(config)
    assert run.info.status == "FINISHED"
    assert run.data.tags["kind"] == "smoke"
    assert run.data.params == {"backend": "sqlite"}
    assert run.data.metrics == {"smoke_value": 1.0}
    assert smoke_artifacts(config, run) == [SMOKE_ARTIFACT]
    assert artifact_path(run.info.artifact_uri, config.artifacts).is_dir()
    assert (root / "mlruns" / "mlflow.db").is_file()


def test_experiment_is_reused(root: Path) -> None:
    config = resolve_tracking(root)
    first, second = smoke_run(config), smoke_run(config)
    assert first.info.experiment_id == second.info.experiment_id
    experiments = client(config).search_experiments(filter_string=f"name = '{EXPERIMENT}'")
    assert len(experiments) == 1


def test_existing_experiment_with_external_artifacts_is_rejected(
    root: Path, tmp_path: Path
) -> None:
    config = resolve_tracking(root)
    mlflow = client(config)
    experiment_id = mlflow.create_experiment(EXPERIMENT, (tmp_path / "fora").as_uri())
    with pytest.raises(TrackingConfigError, match="fora de"):
        ensure_experiment(mlflow, config)
    with pytest.raises(TrackingConfigError):
        smoke_run(config)
    assert mlflow.search_runs([experiment_id]) == []


def test_smoke_run_opens_no_network_connection(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    attempts: list[object] = []

    def blocked(self: socket.socket, address: object) -> None:
        attempts.append(address)
        raise OSError("rede bloqueada no teste")

    monkeypatch.setattr(socket.socket, "connect", blocked)
    monkeypatch.setattr(socket.socket, "connect_ex", blocked)
    assert smoke_run(resolve_tracking(root)).info.status == "FINISHED"
    assert attempts == []


# Fora do pytest e de CI, o MLflow só desliga a telemetria pelas variáveis definidas no pacote;
# por isso o subprocesso remove os sinais de teste/CI que já a desligariam sozinhos.
TELEMETRY_PROBE = """
import json, socket, sys
attempts = []
def blocked(self, address):
    attempts.append(str(address))
    raise OSError("rede bloqueada")
socket.socket.connect = blocked
socket.socket.connect_ex = blocked
socket.getaddrinfo = lambda *a, **k: blocked(None, a[:2])
from pathlib import Path
from credit_risk.monitoring.tracking import resolve_tracking, smoke_run
from mlflow.telemetry.client import get_telemetry_client
from mlflow.telemetry.utils import _IS_IN_CI_ENV_OR_TESTING, is_telemetry_disabled
status = smoke_run(resolve_tracking(Path(sys.argv[1]))).info.status
print(json.dumps({"ci_or_testing": _IS_IN_CI_ENV_OR_TESTING, "disabled": is_telemetry_disabled(),
                  "client": get_telemetry_client() is not None, "status": status,
                  "attempts": attempts}))
"""
CI_SIGNALS = ("PYTEST_CURRENT_TEST", "CI", "GITHUB_ACTIONS", "DO_NOT_TRACK",
              "MLFLOW_DISABLE_TELEMETRY", "MLFLOW_TRACKING_URI", "MLFLOW_REGISTRY_URI")  # fmt: skip


def test_telemetry_disabled_by_package_outside_test_environment(tmp_path: Path) -> None:
    env = {key: value for key, value in os.environ.items() if key not in CI_SIGNALS}
    result = subprocess.run(
        [sys.executable, "-c", TELEMETRY_PROBE, str(tmp_path)],
        capture_output=True, text=True, env=env, cwd=tmp_path, timeout=120, check=True,
    )  # fmt: skip
    probe = json.loads(result.stdout.strip().splitlines()[-1])
    assert probe == {
        "ci_or_testing": False,
        "disabled": True,
        "client": False,
        "status": "FINISHED",
        "attempts": [],
    }
