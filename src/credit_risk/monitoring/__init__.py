"""Monitoramento de drift e desempenho dos lotes simulados."""

import os

# Telemetria do Evidently e do MLflow desligada antes de qualquer import dos pacotes: o MLflow
# cria o cliente de telemetria no próprio `import mlflow` (ver docs/observability.md).
os.environ["DO_NOT_TRACK"] = "1"
os.environ["MLFLOW_DISABLE_TELEMETRY"] = "true"
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")  # só silencia uma dica no log local
