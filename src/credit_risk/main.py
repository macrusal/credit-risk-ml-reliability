"""CLI do projeto: `python -m credit_risk.main <comando>`."""

import argparse
import json
import sys
from pathlib import Path

from credit_risk.data.eda import format_summary, run_eda
from credit_risk.data.loader import RawSchemaError, read_raw_credit

EXIT_OK = 0
EXIT_INPUT_ERROR = 2


def _cmd_eda(args: argparse.Namespace) -> int:
    try:
        df = read_raw_credit(args.input)
    except (FileNotFoundError, RawSchemaError) as exc:
        print(f"Erro de entrada: {exc}", file=sys.stderr)
        return EXIT_INPUT_ERROR
    summary = run_eda(df, args.input)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(format_summary(summary))
    print(f"Resumo salvo em {args.output}")
    return EXIT_OK


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="credit_risk")
    commands = parser.add_subparsers(dest="command", required=True)

    eda = commands.add_parser("eda", help="EDA agregada do dataset bruto")
    eda.add_argument("--input", type=Path, required=True, help="arquivo .xls bruto")
    eda.add_argument(
        "--output",
        type=Path,
        default=Path("reports/eda/eda_summary.json"),
        help="destino do resumo JSON",
    )
    eda.set_defaults(func=_cmd_eda)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
