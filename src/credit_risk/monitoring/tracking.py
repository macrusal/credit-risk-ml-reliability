"""Tracking MLflow exclusivamente local: SQLite e artefatos dentro de `mlruns/` do projeto."""

import os
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import unquote, urlparse

from mlflow.entities import Experiment, Run
from mlflow.tracking import MlflowClient

PROJECT_ROOT = Path(__file__).resolve().parents[3]
STORE_DIR = "mlruns"
DB_FILE = "mlflow.db"
ARTIFACTS_DIR = "artifacts"
EXPERIMENT = "credit-risk-ml-reliability"
SQLITE_PREFIX = "sqlite:///"
URI_ENV_VARS = ("MLFLOW_TRACKING_URI", "MLFLOW_REGISTRY_URI")
SMOKE_ARTIFACT = "smoke/tracking_check.json"


class TrackingConfigError(ValueError):
    """Destino de tracking ou de artefatos fora do armazenamento local permitido."""


@dataclass(frozen=True)
class TrackingConfig:
    store: Path
    tracking_uri: str
    artifacts: Path


def _inside(path: Path, base: Path, what: str) -> Path:
    """Caminho resolvido (sem `..` nem links) contido em `base`, ou erro."""
    resolved = path.resolve()
    if not resolved.is_relative_to(base):
        raise TrackingConfigError(f"{what} fora de {base}: {resolved}")
    return resolved


def sqlite_path(uri: str, store: Path) -> Path:
    """Arquivo SQLite de um URI `sqlite:///`, obrigatoriamente dentro de `store`."""
    if not uri.startswith(SQLITE_PREFIX):
        scheme = urlparse(uri).scheme or "caminho sem esquema"
        raise TrackingConfigError(
            f"só é aceito backend SQLite local ({SQLITE_PREFIX}); recebido: {scheme}"
        )
    raw = Path(unquote(uri[len(SQLITE_PREFIX) :]))
    return _inside(raw if raw.is_absolute() else Path.cwd() / raw, store, "banco do tracking")


def artifact_path(location: str, artifacts: Path) -> Path:
    """Diretório local de um destino de artefatos, obrigatoriamente dentro de `artifacts`."""
    parsed = urlparse(location)
    if parsed.scheme not in ("", "file") or parsed.netloc:
        raise TrackingConfigError(
            f"destino de artefatos não local: {parsed.scheme}://{parsed.netloc}"
        )
    return _inside(Path(unquote(parsed.path)), artifacts, "destino de artefatos")


def resolve_tracking(root: Path | None = None) -> TrackingConfig:
    """Configuração local validada; recusa URIs de ambiente que apontem para fora do projeto."""
    base = (root or PROJECT_ROOT).resolve()
    store = base / STORE_DIR
    artifacts = store / ARTIFACTS_DIR
    db = _inside(store / DB_FILE, store, "banco do tracking")
    for name in URI_ENV_VARS:
        if os.environ.get(name):
            sqlite_path(os.environ[name], store)  # exige destino local, mesmo se definido fora
    _inside(artifacts, store, "destino de artefatos")
    return TrackingConfig(store=store, tracking_uri=f"{SQLITE_PREFIX}{db}", artifacts=artifacts)


def client(config: TrackingConfig) -> MlflowClient:
    config.artifacts.mkdir(parents=True, exist_ok=True)
    _inside(config.artifacts, config.store, "destino de artefatos")  # links criados antes
    return MlflowClient(tracking_uri=config.tracking_uri, registry_uri=config.tracking_uri)


def ensure_experiment(mlflow: MlflowClient, config: TrackingConfig) -> Experiment:
    """Cria o experimento com artefatos em `mlruns/artifacts/` ou valida o existente."""
    experiment = mlflow.get_experiment_by_name(EXPERIMENT)
    if experiment is None:
        location = (config.artifacts / EXPERIMENT).as_uri()
        experiment = mlflow.get_experiment(mlflow.create_experiment(EXPERIMENT, location))
    artifact_path(experiment.artifact_location, config.artifacts)
    return experiment


def smoke_run(config: TrackingConfig) -> Run:
    """Execução de verificação com tag, parâmetro, métrica e artefato JSON, relida do backend."""
    mlflow = client(config)
    experiment = ensure_experiment(mlflow, config)
    run = mlflow.create_run(
        experiment.experiment_id, tags={"kind": "smoke"}, run_name="tracking-check"
    )
    run_id = run.info.run_id
    try:
        artifact_path(run.info.artifact_uri, config.artifacts)
        mlflow.log_param(run_id, "backend", "sqlite")
        mlflow.log_metric(run_id, "smoke_value", 1.0)
        mlflow.log_dict(run_id, {"check": "tracking local", "status": "ok"}, SMOKE_ARTIFACT)
    except Exception:
        mlflow.set_terminated(run_id, "FAILED")
        raise
    mlflow.set_terminated(run_id, "FINISHED")
    return mlflow.get_run(run_id)


def smoke_artifacts(config: TrackingConfig, run: Run) -> list[str]:
    """Artefatos da execução, listados pelo backend (não pelo sistema de arquivos)."""
    mlflow = client(config)
    folders = [item.path for item in mlflow.list_artifacts(run.info.run_id) if item.is_dir]
    return sorted(
        item.path for folder in folders for item in mlflow.list_artifacts(run.info.run_id, folder)
    )
