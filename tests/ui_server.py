"""MLflow UI temporário em 127.0.0.1 para testes opcionais (`CREDIT_RISK_UI_SMOKE=1`)."""

import json
import os
import signal
import socket
import subprocess
import sys
import time
import urllib.request
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from credit_risk.monitoring.tracking import TrackingConfig

UI_SMOKE_ENV = "CREDIT_RISK_UI_SMOKE"
LOOPBACK = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # sem proxy do ambiente


def get(url: str) -> tuple[int, str]:
    with LOOPBACK.open(url, timeout=2) as response:
        return response.status, response.read().decode()


def post_json(url: str, payload: dict) -> dict:
    request = urllib.request.Request(
        url, json.dumps(payload).encode(), {"Content-Type": "application/json"}
    )
    with LOOPBACK.open(request, timeout=10) as response:
        return json.loads(response.read().decode())


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@contextmanager
def loopback_ui(config: TrackingConfig, cwd: Path) -> Iterator[str]:
    """Sobe o UI num grupo de processos próprio e encerra só o que foi iniciado aqui."""
    port = _free_port()
    env = {**os.environ, "MLFLOW_DISABLE_TELEMETRY": "true", "DO_NOT_TRACK": "1"}
    command = [sys.executable, "-m", "mlflow", "ui", "--backend-store-uri", config.tracking_uri,
               "--default-artifact-root", str(config.artifacts),
               "--host", "127.0.0.1", "--port", str(port)]  # fmt: skip
    server = subprocess.Popen(
        command, env=env, cwd=cwd, start_new_session=True,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )  # fmt: skip
    base = f"http://127.0.0.1:{port}"
    try:
        deadline = time.monotonic() + 90
        while True:
            try:
                if get(f"{base}/health") == (200, "OK"):
                    break
            except OSError:
                pass
            assert server.poll() is None, "MLflow UI terminou antes de responder"
            assert time.monotonic() < deadline, "MLflow UI não respondeu em 90 s"
            time.sleep(0.5)
        yield base
    finally:
        os.killpg(server.pid, signal.SIGTERM)
        server.wait(timeout=30)
