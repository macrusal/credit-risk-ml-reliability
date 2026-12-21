"""Salvaguardas do workflow de CI, verificadas como texto (sem dependências extras)."""

import re
from pathlib import Path

import pytest

WORKFLOW = Path(__file__).resolve().parents[2] / ".github" / "workflows" / "ci.yml"
SHA_PIN = re.compile(r"^\s*(?:-\s+)?uses:\s+[\w.-]+/[\w.-]+@[0-9a-f]{40}\s+#\s+v\d+\.\d+\.\d+\s*$")


@pytest.fixture(scope="module")
def workflow() -> str:
    return WORKFLOW.read_text(encoding="utf-8")


def test_every_action_is_pinned_by_sha_with_version_comment(workflow: str) -> None:
    uses_lines = [line for line in workflow.splitlines() if "uses:" in line]
    assert uses_lines, "nenhuma action encontrada"
    unpinned = [line.strip() for line in uses_lines if not SHA_PIN.match(line)]
    assert not unpinned, f"actions sem SHA de 40 caracteres + comentário de versão: {unpinned}"


def test_permissions_are_read_only(workflow: str) -> None:
    assert re.search(r"^permissions:\n  contents: read\n\n", workflow, re.MULTILINE)
    assert "write" not in workflow


def test_triggers_cover_dev_and_main(workflow: str) -> None:
    assert re.search(r"pull_request:\n    branches: \[dev, main\]", workflow)
    assert re.search(r"push:\n    branches: \[dev, main\]", workflow)


@pytest.mark.parametrize(
    "step",
    [
        "uv lock --check",
        "uv sync --locked",
        "uv run --frozen ruff check .",
        "uv run --frozen ruff format --check src tests",
        "uv run --frozen pytest -rs",
        'python-version: "3.12"',
        "persist-credentials: false",
    ],
)
def test_quality_gate_steps_present(workflow: str, step: str) -> None:
    assert step in workflow


@pytest.mark.parametrize(
    "forbidden",
    ["upload-artifact", "secrets.", "deploy", "curl ", "wget ", "ucimlrepo", "pip install"],
)
def test_no_publication_secrets_or_downloads(workflow: str, forbidden: str) -> None:
    code = "\n".join(line.split("#", 1)[0] for line in workflow.splitlines())
    assert forbidden not in code.lower()
