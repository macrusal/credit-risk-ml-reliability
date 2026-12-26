"""As evidências citadas em docs/governance.md precisam existir no repositório."""

import ast
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
GOVERNANCE = ROOT / "docs" / "governance.md"
REFERENCE = re.compile(r"`(tests/[\w/]+\.py)::(\w+)`")
# Padrões que o documento declara como proteção por padrão.
PROTECTED = ["/data/**", "/artifacts/", "/mlruns/", "/logs/", "/reports/"]


def defined_functions(path: Path) -> set[str]:
    tree = ast.parse(path.read_text("utf-8"))
    return {node.name for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)}


REFERENCES = sorted(set(REFERENCE.findall(GOVERNANCE.read_text("utf-8"))))


def test_governance_cites_evidence() -> None:
    assert len(REFERENCES) >= 10


@pytest.mark.parametrize(("path", "name"), REFERENCES)
def test_cited_test_exists(path: str, name: str) -> None:
    file = ROOT / path
    assert file.is_file(), f"arquivo de teste citado não existe: {path}"
    assert name in defined_functions(file), f"teste citado não existe: {path}::{name}"


def test_gitignore_protects_generated_and_personal_data() -> None:
    lines = {line.strip() for line in (ROOT / ".gitignore").read_text("utf-8").splitlines()}
    assert set(PROTECTED) <= lines


def test_reference_pattern_flags_missing_test(tmp_path: Path) -> None:
    file = tmp_path / "test_x.py"
    file.write_text("def test_present():\n    pass\n", "utf-8")
    assert "test_present" in defined_functions(file)
    assert "test_absent" not in defined_functions(file)
    assert REFERENCE.findall("`tests/unit/test_x.py::test_absent`") == [
        ("tests/unit/test_x.py", "test_absent")
    ]
