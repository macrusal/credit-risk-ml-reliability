import os
import sys
from pathlib import Path

import pytest

from credit_risk.monitoring import health
from credit_risk.monitoring.tracking import client, resolve_tracking


def test_artifacts_writable_leaves_no_file(tmp_path: Path) -> None:
    target = tmp_path / "artifacts"
    assert health.artifacts_writable(target)
    assert list(target.iterdir()) == []


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignora permissões de escrita")
def test_artifacts_not_writable(tmp_path: Path) -> None:
    target = tmp_path / "readonly"
    target.mkdir()
    target.chmod(0o500)
    try:
        assert not health.artifacts_writable(target)
    finally:
        target.chmod(0o700)


def test_disk_and_resources_are_positive(tmp_path: Path) -> None:
    assert health.disk_free_gb(tmp_path) > 0
    assert health.cpu_seconds() > 0
    assert 1 < health.max_rss_mb() < 100_000  # MiB plausíveis: unidade normalizada


def test_max_rss_unit_by_platform(monkeypatch: pytest.MonkeyPatch) -> None:
    class Usage:
        ru_maxrss = 2 * 1024 * 1024

    monkeypatch.setattr(health.resource, "getrusage", lambda who: Usage())
    monkeypatch.setattr(sys, "platform", "darwin")
    assert health.max_rss_mb() == 2.0  # bytes no macOS
    monkeypatch.setattr(sys, "platform", "linux")
    assert health.max_rss_mb() == 2048.0  # KiB no Linux


def test_backend_latency_on_local_sqlite(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("MLFLOW_TRACKING_URI", "MLFLOW_REGISTRY_URI"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.chdir(tmp_path)
    assert health.backend_latency(client(resolve_tracking(tmp_path))) >= 0
