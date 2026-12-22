"""Monitoramento de drift e desempenho dos lotes simulados."""

import os

# Telemetria do Evidently desligada antes de qualquer import do pacote (ver docs/drift.md).
os.environ.setdefault("DO_NOT_TRACK", "1")
