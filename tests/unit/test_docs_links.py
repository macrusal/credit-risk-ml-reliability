"""Links relativos da documentação versionada apontam para arquivos e seções existentes.

Links externos (http, https, mailto) não são verificados: o teste não acessa a rede.
"""

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
LINK = re.compile(r"(?<!!)\[[^\]]*\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")
FENCE = re.compile(r"^```.*?^```", re.MULTILINE | re.DOTALL)
HEADING = re.compile(r"^#{1,6}\s+(.+?)\s*#*$", re.MULTILINE)
EXTERNAL = ("http://", "https://", "mailto:")


def _ignored_docs() -> set[str]:
    lines = (ROOT / ".gitignore").read_text("utf-8").splitlines()
    return {line.strip().lstrip("/") for line in lines if line.strip().startswith("/docs/")}


def versioned_docs() -> list[Path]:
    ignored = _ignored_docs()
    docs = [p for p in sorted((ROOT / "docs").glob("*.md"))
            if p.relative_to(ROOT).as_posix() not in ignored]  # fmt: skip
    return [ROOT / "README.md", *docs, ROOT / "docs" / "evidence" / "README.md"]


def slug(heading: str) -> str:
    """Âncora no estilo do GitHub: minúsculas, sem pontuação, espaços viram hífens."""
    text = re.sub(r"`|\*\*|\*", "", heading.strip().lower())
    text = re.sub(r"[^\w\- ]", "", text)
    return text.replace(" ", "-")


def anchors(path: Path) -> set[str]:
    text = FENCE.sub("", path.read_text("utf-8"))
    return {slug(h) for h in HEADING.findall(text)}


def links(path: Path) -> list[str]:
    text = FENCE.sub("", path.read_text("utf-8"))
    return [t for t in LINK.findall(text) if not t.startswith(EXTERNAL)]


CASES = [(p.relative_to(ROOT).as_posix(), t) for p in versioned_docs() for t in links(p)]


def test_docs_have_relative_links() -> None:
    assert len(CASES) >= 10
    assert "docs/entrega.md" not in {doc for doc, _ in CASES}  # documento interno fora


def broken(source: Path, target: str) -> str | None:
    """Motivo da falha do link, ou `None` se o arquivo e a âncora existem."""
    file_part, _, anchor = target.partition("#")
    destination = (source.parent / file_part).resolve() if file_part else source
    if not destination.exists():
        return "destino inexistente"
    if anchor and destination.suffix == ".md" and anchor not in anchors(destination):
        return "âncora inexistente"
    return None


@pytest.mark.parametrize(("doc", "target"), CASES)
def test_relative_link_resolves(doc: str, target: str) -> None:
    reason = broken(ROOT / doc, target)
    assert reason is None, f"{doc}: {reason} em `{target}`"


def test_broken_links_are_detected(tmp_path: Path) -> None:
    doc = tmp_path / "a.md"
    doc.write_text(
        "# Título certo\n[x](b.md) [y](a.md#titulo-errado) [z](#título-certo)\n", "utf-8"
    )
    assert [broken(doc, t) for t in links(doc)] == [
        "destino inexistente", "âncora inexistente", None,
    ]  # fmt: skip


def test_slug_matches_github_style() -> None:
    assert slug("Demonstração (tarefa 3.4)") == "demonstração-tarefa-34"
    assert slug("9. Limpeza") == "9-limpeza"
    assert slug("Métricas, alertas e artefatos (tarefa 3.3)") == (
        "métricas-alertas-e-artefatos-tarefa-33"
    )
