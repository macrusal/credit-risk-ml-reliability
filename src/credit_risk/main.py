"""CLI do projeto: `python -m credit_risk.main <comando>`."""

import argparse
import json
import logging
import sys
from pathlib import Path

import pandas as pd

from credit_risk.data.eda import format_summary, run_eda
from credit_risk.data.loader import RawSchemaError, read_batch_csv, read_raw_credit
from credit_risk.data.prepare import MANIFEST_NAME, PARTITION_PATHS, prepare_datasets
from credit_risk.data.split import DEFAULT_SEED
from credit_risk.modeling.train import METADATA_FILE, save_model, train_baseline
from credit_risk.validation.contracts import (
    SCHEMAS,
    TRAINING,
    ContractViolationError,
    validate_batch,
)

EXIT_OK = 0
EXIT_INPUT_ERROR = 2
EXIT_CONTRACT_VIOLATION = 3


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


def _cmd_prepare(args: argparse.Namespace) -> int:
    try:
        manifest = prepare_datasets(args.input, args.output_dir, seed=args.seed)
    except (FileNotFoundError, RawSchemaError) as exc:
        print(f"Erro de entrada: {exc}", file=sys.stderr)
        return EXIT_INPUT_ERROR
    print(f"Seed: {manifest['seed']}")
    for name, info in manifest["partitions"].items():
        print(f"{name}: {info['rows']} linhas, taxa {info['default_rate']:.2%} -> {info['path']}")
    print(f"Manifesto salvo em {args.output_dir / MANIFEST_NAME}")
    return EXIT_OK


def _cmd_validate(args: argparse.Namespace) -> int:
    try:
        df = read_batch_csv(args.input)
    except (FileNotFoundError, pd.errors.EmptyDataError, pd.errors.ParserError) as exc:
        print(f"Erro de entrada: {exc}", file=sys.stderr)
        return EXIT_INPUT_ERROR
    report = validate_batch(df, args.contract)
    print(report.summary())
    return EXIT_OK if report.valid else EXIT_CONTRACT_VIOLATION


def _cmd_train(args: argparse.Namespace) -> int:
    data_files = {name: args.data_dir / PARTITION_PATHS[name] for name in ("train", "evaluation")}
    try:
        frames = {name: read_batch_csv(path) for name, path in data_files.items()}
    except (FileNotFoundError, pd.errors.EmptyDataError, pd.errors.ParserError) as exc:
        print(f"Erro de entrada: {exc}", file=sys.stderr)
        return EXIT_INPUT_ERROR
    try:
        result = train_baseline(frames["train"], frames["evaluation"], seed=args.seed)
    except ContractViolationError as exc:
        print(f"Treino bloqueado pelo contrato:\n{exc.report.summary()}", file=sys.stderr)
        return EXIT_CONTRACT_VIOLATION
    save_model(result, args.output_dir, data_files, seed=args.seed)
    for name, m in result.metrics.items():
        print(
            f"{name}: roc_auc={m['roc_auc']} average_precision={m['average_precision']} "
            f"precision={m['precision']} recall={m['recall']} f1={m['f1']} "
            f"(threshold {m['threshold']}, {m['rows']} linhas)"
        )
    print(f"Modelo e metadados salvos em {args.output_dir} ({METADATA_FILE})")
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

    prepare = commands.add_parser(
        "prepare", help="grava treino/referência, avaliação e produção + manifesto"
    )
    prepare.add_argument("--input", type=Path, required=True, help="arquivo .xls bruto")
    prepare.add_argument(
        "--output-dir", type=Path, default=Path("data"), help="diretório raiz das partições"
    )
    prepare.add_argument("--seed", type=int, default=DEFAULT_SEED, help="semente da separação")
    prepare.set_defaults(func=_cmd_prepare)

    validate = commands.add_parser(
        "validate", help="valida um lote CSV contra o contrato (exit 3 se inválido)"
    )
    validate.add_argument("--input", type=Path, required=True, help="lote CSV")
    validate.add_argument(
        "--contract", choices=sorted(SCHEMAS), default=TRAINING, help="contrato a aplicar"
    )
    validate.set_defaults(func=_cmd_validate)

    train = commands.add_parser("train", help="treina e persiste o baseline (exit 3 se inválido)")
    train.add_argument(
        "--data-dir", type=Path, default=Path("data"), help="raiz das partições gravadas"
    )
    train.add_argument(
        "--output-dir", type=Path, default=Path("artifacts/model"), help="destino do modelo"
    )
    train.add_argument("--seed", type=int, default=DEFAULT_SEED, help="semente do modelo")
    train.set_defaults(func=_cmd_train)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
    sys.exit(main())
