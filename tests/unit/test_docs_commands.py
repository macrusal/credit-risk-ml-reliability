"""Comandos documentados precisam ser aceitos pela CLI (só leitura de argumentos, nada executa)."""

import re
import shlex
from pathlib import Path

import pytest

from credit_risk.main import build_parser

ROOT = Path(__file__).resolve().parents[2]
DOCS = [
    ROOT / "README.md",
    *(
        ROOT / "docs" / name
        for name in ("observability.md", "operations.md", "governance.md", "causal-analysis.md")
    ),
    ROOT / "docs" / "evidence" / "README.md",
]
SUBCOMMANDS = set(build_parser()._subparsers._group_actions[0].choices)  # noqa: SLF001
# Linha de tabela "| 3 | `simulate --scenario all --seed 42` | ..." dos fluxos completos.
TABLE_ROW = re.compile(r"^\|\s*\d+\s*\|\s*`([^`]+)`")


def _joined_lines(text: str) -> list[str]:
    """Junta continuações com barra invertida, como o shell."""
    return text.replace("\\\n", " ").splitlines()


def documented_commands(path: Path) -> list[str]:
    commands = []
    for line in _joined_lines(path.read_text("utf-8")):
        for match in re.finditer(r"credit_risk\.main\s+([^`|]+)", line):
            args = match.group(1).split(" # ")[0].strip()
            if args and not args.startswith(("<", "…")):
                commands.append(args)
        row = TABLE_ROW.match(line)
        if row and row.group(1).split()[0] in SUBCOMMANDS:
            commands.append(row.group(1))
    return commands


CASES = [
    (path.name, command) for path in DOCS if path.is_file() for command in documented_commands(path)
]


def test_docs_contain_commands() -> None:
    assert len(CASES) >= 20
    assert {shlex.split(command)[0] for _, command in CASES} >= {
        "run-batch",
        "demo",
        "tracking-check",
    }


@pytest.mark.parametrize(("doc", "command"), CASES)
def test_documented_command_is_accepted_by_cli(doc: str, command: str) -> None:
    args = shlex.split(command)
    assert args[0] in SUBCOMMANDS, f"{doc}: subcomando desconhecido em `{command}`"
    try:
        build_parser().parse_args(args)
    except SystemExit as exc:  # argparse encerra com 2 para opção inválida
        pytest.fail(f"{doc}: CLI recusou `{command}` (exit {exc.code})")


def test_extractor_flags_wrong_commands(tmp_path: Path) -> None:
    doc = tmp_path / "doc.md"
    doc.write_text(
        "uv run --offline python -m credit_risk.main run-batch --cenario control\n"
        "| 1 | `demo --output-dir x` | ok |\n",
        "utf-8",
    )
    wrong, right = documented_commands(doc)
    with pytest.raises(SystemExit):
        build_parser().parse_args(shlex.split(wrong))
    assert build_parser().parse_args(shlex.split(right)).command == "demo"
