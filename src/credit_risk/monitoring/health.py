"""Saúde operacional local: backend, armazenamento, disco, CPU e memória do processo.

Medidas do processo e da máquina local; não indicam disponibilidade de um ambiente de produção.
"""

import resource
import shutil
import sys
import tempfile
import time
from pathlib import Path

from mlflow.tracking import MlflowClient

BYTES_PER_GB = 1e9  # GB decimal, como `df -H`
BYTES_PER_MB = 2**20


def backend_latency(mlflow: MlflowClient) -> float:
    """Segundos de uma consulta mínima ao backend; erro se o backend não responde."""
    start = time.perf_counter()
    mlflow.search_experiments(max_results=1)
    return round(time.perf_counter() - start, 6)


def artifacts_writable(directory: Path) -> bool:
    """Grava e remove um arquivo temporário vazio no destino de artefatos."""
    try:
        directory.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=directory, prefix=".health-"):
            return True
    except OSError:
        return False


def disk_free_gb(path: Path) -> float:
    return round(shutil.disk_usage(path).free / BYTES_PER_GB, 3)


def cpu_seconds() -> float:
    """Tempo de CPU do processo (usuário + sistema) desde o início, em segundos."""
    return round(time.process_time(), 6)


def max_rss_mb() -> float:
    """Pico de memória residente do processo em MiB (`ru_maxrss`: bytes no macOS, KiB no Linux)."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_bytes = peak if sys.platform == "darwin" else peak * 1024
    return round(peak_bytes / BYTES_PER_MB, 3)
