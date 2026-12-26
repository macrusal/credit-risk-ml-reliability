"""CLI do projeto: `python -m credit_risk.main <comando>`."""

import argparse
import json
import logging
import sys
from pathlib import Path

import pandas as pd

from credit_risk.data.eda import format_summary, run_eda
from credit_risk.data.loader import TARGET, RawSchemaError, read_batch_csv, read_raw_credit
from credit_risk.data.prepare import MANIFEST_NAME, PARTITION_PATHS, prepare_datasets
from credit_risk.data.split import DEFAULT_SEED
from credit_risk.governance.causal import run_experiment
from credit_risk.governance.causal import write_report as write_causal_report
from credit_risk.governance.fairness import N_BOOTSTRAP, assess, write_outputs
from credit_risk.governance.privacy import (
    PrivacyInputError,
    read_input,
    reidentification_risk,
)
from credit_risk.governance.privacy import write_report as write_privacy_report
from credit_risk.modeling.predict import default_output_path, run_inference, write_predictions
from credit_risk.modeling.train import (
    METADATA_FILE,
    ModelLoadError,
    load_model,
    predict_scores,
    read_model_metadata,
    save_model,
    train_baseline,
)
from credit_risk.monitoring.alerts import max_severity
from credit_risk.monitoring.alerts import summarize as alert_counts
from credit_risk.monitoring.demo import run_demo
from credit_risk.monitoring.evidently_report import report_scenarios
from credit_risk.monitoring.observability import (
    EXIT_TRACKING,
    PIPELINE_REJECTED,
    TRACKING_FAILED,
    run_batch,
)
from credit_risk.monitoring.scenario_report import MonitoringInputError, monitor_scenarios
from credit_risk.monitoring.sensitivity import DEFAULT_SEEDS, sensitivity_analysis
from credit_risk.monitoring.tracking import (
    PROJECT_ROOT,
    TrackingConfigError,
    resolve_tracking,
    smoke_artifacts,
    smoke_run,
)
from credit_risk.simulation.invalid_batch import manifest_path, write_invalid_batch
from credit_risk.simulation.scenarios import (
    DEFAULT_ROWS,
    SCENARIOS,
    SimulationInputError,
    scenario_paths,
    verify_production_source,
    write_scenario,
)
from credit_risk.validation.contracts import (
    INFERENCE,
    SCHEMAS,
    TRAINING,
    ContractViolationError,
    assert_valid,
    validate_batch,
)

ALL_SCENARIOS = "all"
EXIT_OK = 0
EXIT_INPUT_ERROR = 2
EXIT_CONTRACT_VIOLATION = 3
EXIT_MODEL_ERROR = 4
CSV_READ_ERRORS = (FileNotFoundError, pd.errors.EmptyDataError, pd.errors.ParserError)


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
    except CSV_READ_ERRORS as exc:
        print(f"Erro de entrada: {exc}", file=sys.stderr)
        return EXIT_INPUT_ERROR
    report = validate_batch(df, args.contract)
    print(report.summary())
    return EXIT_OK if report.valid else EXIT_CONTRACT_VIOLATION


def _cmd_train(args: argparse.Namespace) -> int:
    data_files = {name: args.data_dir / PARTITION_PATHS[name] for name in ("train", "evaluation")}
    try:
        frames = {name: read_batch_csv(path) for name, path in data_files.items()}
    except CSV_READ_ERRORS as exc:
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


def _cmd_make_invalid(args: argparse.Namespace) -> int:
    try:
        source = read_batch_csv(args.input)
    except CSV_READ_ERRORS as exc:
        print(f"Erro de entrada: {exc}", file=sys.stderr)
        return EXIT_INPUT_ERROR
    try:
        manifest = write_invalid_batch(args.input, source, args.output, seed=args.seed)
    except ContractViolationError as exc:
        print(f"Origem inválida; nada gerado:\n{exc.report.summary()}", file=sys.stderr)
        return EXIT_CONTRACT_VIOLATION
    except ValueError as exc:
        print(f"Erro de entrada: {exc}", file=sys.stderr)
        return EXIT_INPUT_ERROR
    print(f"Lote inválido: {manifest['rows']} linhas, seed {manifest['seed']} -> {args.output}")
    for change, count in manifest["injected"].items():
        print(f"  injetado: {change} x{count}")
    print(f"Manifesto salvo em {manifest_path(args.output)}")
    return EXIT_OK


def _cmd_predict(args: argparse.Namespace) -> int:
    output = args.output or default_output_path(args.input)
    try:
        df = read_batch_csv(args.input)
    except CSV_READ_ERRORS as exc:
        print(f"Erro de entrada: {exc}", file=sys.stderr)
        return EXIT_INPUT_ERROR
    try:
        predictions = run_inference(df, args.model_dir)
    except ContractViolationError as exc:
        print(f"Inferência bloqueada pelo contrato:\n{exc.report.summary()}", file=sys.stderr)
        return EXIT_CONTRACT_VIOLATION
    except ModelLoadError as exc:
        print(f"Erro no modelo: {exc}", file=sys.stderr)
        return EXIT_MODEL_ERROR
    write_predictions(predictions, output)
    print(
        f"Predições: {len(predictions)} linhas, taxa prevista "
        f"{predictions['prediction'].mean():.2%} -> {output}"
    )
    return EXIT_OK


def _cmd_simulate(args: argparse.Namespace) -> int:
    try:
        verify_production_source(args.input, args.split_manifest)
        source = read_batch_csv(args.input)
        scenarios = list(SCENARIOS) if args.scenario == ALL_SCENARIOS else [args.scenario]
        manifests = [
            write_scenario(
                args.input,
                source,
                args.output_dir,
                args.split_manifest,
                seed=args.seed,
                n_rows=args.rows,
                scenario=scenario,
            )
            for scenario in scenarios
        ]
    except (SimulationInputError, *CSV_READ_ERRORS) as exc:
        print(f"Erro de entrada: {exc}", file=sys.stderr)
        return EXIT_INPUT_ERROR
    except ContractViolationError as exc:
        print(f"Origem inválida; nada gerado:\n{exc.report.summary()}", file=sys.stderr)
        return EXIT_CONTRACT_VIOLATION
    for manifest in manifests:
        csv_path, manifest_file = scenario_paths(args.output_dir, manifest["scenario"])
        print(
            f"Cenário {manifest['scenario']} (período simulado {manifest['period']}): "
            f"{manifest['rows']} linhas, seed {manifest['seed']}, "
            f"taxa observada {manifest['default_rate']:.2%} -> {csv_path}"
        )
        print(f"Drift: {manifest['drift_assessment']}")
        print(f"Manifesto salvo em {manifest_file}")
    return EXIT_OK


def _cmd_monitor(args: argparse.Namespace) -> int:
    try:
        summary = monitor_scenarios(
            args.scenarios, args.reference, args.simulation_dir, args.model_dir, args.output_dir
        )
    except (MonitoringInputError, *CSV_READ_ERRORS) as exc:
        print(f"Erro de entrada: {exc}", file=sys.stderr)
        return EXIT_INPUT_ERROR
    except ContractViolationError as exc:
        print(f"Monitoramento bloqueado pelo contrato:\n{exc.report.summary()}", file=sys.stderr)
        return EXIT_CONTRACT_VIOLATION
    except ModelLoadError as exc:
        print(f"Erro no modelo: {exc}", file=sys.stderr)
        return EXIT_MODEL_ERROR
    for row in summary:
        drift = row["drift_features"] or "nenhuma"
        print(
            f"{row['scenario']} ({row['period']}, rótulos {row['label_source']}): "
            f"features com drift={row['features_with_drift']} [{drift}]; "
            f"roc_auc={row['roc_auc']} (delta {row['delta_roc_auc']}), recall={row['recall']}"
        )
    print(f"Estatísticas, métricas e resumo salvos em {args.output_dir}")
    return EXIT_OK


def _cmd_report(args: argparse.Namespace) -> int:
    try:
        summary = report_scenarios(
            args.scenarios, args.reference, args.simulation_dir, args.output_dir
        )
    except (MonitoringInputError, *CSV_READ_ERRORS) as exc:
        print(f"Erro de entrada: {exc}", file=sys.stderr)
        return EXIT_INPUT_ERROR
    except ContractViolationError as exc:
        print(f"Relatório bloqueado pelo contrato:\n{exc.report.summary()}", file=sys.stderr)
        return EXIT_CONTRACT_VIOLATION
    for row in summary:
        drift = row["drift_features"] or "nenhuma"
        print(
            f"{row['scenario']} ({row['period']}): Evidently PSI >= {row['threshold']} em "
            f"{row['features_with_drift']} features [{drift}]"
        )
    print(f"Relatórios HTML/JSON Evidently salvos em {args.output_dir}/<cenário>/")
    return EXIT_OK


def _cmd_sensitivity(args: argparse.Namespace) -> int:
    try:
        verify_production_source(args.input, args.split_manifest)
        summary = sensitivity_analysis(
            args.input, args.reference, args.model_dir, args.output_dir, args.seeds, args.rows
        )
    except (SimulationInputError, MonitoringInputError, *CSV_READ_ERRORS) as exc:
        print(f"Erro de entrada: {exc}", file=sys.stderr)
        return EXIT_INPUT_ERROR
    except ContractViolationError as exc:
        print(f"Análise bloqueada pelo contrato:\n{exc.report.summary()}", file=sys.stderr)
        return EXIT_CONTRACT_VIOLATION
    except ModelLoadError as exc:
        print(f"Erro no modelo: {exc}", file=sys.stderr)
        return EXIT_MODEL_ERROR
    for row in summary.to_dict("records"):
        print(
            f"{row['scenario']} ({row['seeds']} seeds): algum drift {row['any_drift_rate']:.0%}, "
            f"LIMIT_BAL {row['LIMIT_BAL_detection_rate']:.0%}, "
            f"PAY_AMT1 {row['PAY_AMT1_detection_rate']:.0%}, "
            f"queda ROC-AUC {row['roc_auc_drop_rate']:.0%}, "
            f"ROC-AUC [{row['roc_auc_min']}, {row['roc_auc_max']}]"
        )
    print(f"Execuções, resumo e configuração salvos em {args.output_dir}")
    return EXIT_OK


def _cmd_tracking_check(args: argparse.Namespace) -> int:
    try:
        config = resolve_tracking()
        run = smoke_run(config)
    except TrackingConfigError as exc:
        print(f"Tracking recusado: {exc}", file=sys.stderr)
        return EXIT_INPUT_ERROR
    print(f"Tracking local: {config.tracking_uri}")
    print(f"Artefatos: {config.artifacts}")
    print(f"Experimento {run.info.experiment_id}, run {run.info.run_id}: {run.info.status}")
    print(f"tags kind={run.data.tags.get('kind')}; params {run.data.params}; ", end="")
    print(f"métricas {run.data.metrics}; artefatos {smoke_artifacts(config, run)}")
    return EXIT_OK


def _cmd_run_batch(args: argparse.Namespace) -> int:
    input_path = args.input or scenario_paths(args.simulation_dir, args.scenario)[0]
    try:
        config = resolve_tracking()
    except TrackingConfigError as exc:
        print(f"Tracking recusado: {exc}", file=sys.stderr)
        return EXIT_INPUT_ERROR
    log_file = args.log_file or PROJECT_ROOT / "logs" / "pipeline.jsonl"
    try:
        outcome = run_batch(
            input_path, args.reference, args.model_dir, config, log_file, args.manifest
        )
    except TrackingConfigError as exc:  # destino de artefatos de experimento existente
        print(f"Tracking recusado: {exc}", file=sys.stderr)
        return EXIT_INPUT_ERROR
    for name, record in outcome.stages.items():
        duration = "" if record.duration_seconds is None else f" {record.duration_seconds:.3f}s"
        detail = (
            f" ({record.error_class or record.reason})"
            if record.error_class or record.reason
            else ""
        )
        print(f"  {name}: {record.status}{duration}{detail}")
    stage = f", etapa {outcome.failure_stage}" if outcome.failure_stage else ""
    print(f"Lote {outcome.batch_id}: {outcome.pipeline_status}{stage}; run {outcome.run_id}")
    counts = alert_counts(outcome.alerts)
    print(
        f"Alertas: máx {max_severity(outcome.alerts)} "
        f"(CRITICAL {counts['alerts_critical']:.0f}, WARNING {counts['alerts_warning']:.0f}, "
        f"INFO {counts['alerts_info']:.0f}); observabilidade {outcome.observability_status}; "
        f"{len(outcome.artifacts)} artefatos"
    )
    if outcome.pipeline_status == PIPELINE_REJECTED:
        print("Inferência bloqueada pelo contrato (relatório agregado no log).", file=sys.stderr)
    if outcome.tracking_status == TRACKING_FAILED:
        print(
            "Atenção: execução sem tracking completo no MLflow; ver o log JSONL.", file=sys.stderr
        )
    print(f"Log JSONL: {log_file}")
    return outcome.exit_code


def _cmd_demo(args: argparse.Namespace) -> int:
    try:
        config = resolve_tracking()
        demo_id, rows = run_demo(
            args.simulation_dir, args.invalid, args.reference, args.model_dir, config,
            args.log_file or PROJECT_ROOT / "logs" / "pipeline.jsonl", args.output_dir,
        )  # fmt: skip
    except TrackingConfigError as exc:
        print(f"Tracking recusado: {exc}", file=sys.stderr)
        return EXIT_INPUT_ERROR
    except MonitoringInputError as exc:
        print(f"Erro de entrada: {exc}", file=sys.stderr)
        return EXIT_INPUT_ERROR
    print(f"\nDemonstração {demo_id} (filtro no MLflow UI: tags.demo_id = '{demo_id}')")
    header = f"{'papel':18} {'lote':18} {'MLflow':8} {'exit':>4} {'alerta máx.':11} C/W/I  "
    print(header + f"{'drift':22} {'ROC-AUC (Δ)':18} {'observ.':8} confere")
    for row in rows:
        counts = "/".join(
            "—" if row[k] is None else f"{row[k]:.0f}"
            for k in ("alerts_critical", "alerts_warning", "alerts_info")
        )
        roc = (
            "—" if row["roc_auc"] is None else f"{row['roc_auc']:.4f} ({row['delta_roc_auc']:+.4f})"
        )
        print(
            f"{row['role']:18} {row['batch_name'] or '—':18} {row['mlflow_status'] or '—':8} "
            f"{row['exit_code']:>4} {row['alert_max_severity'] or '—':11} {counts:6} "
            f"{row['drift_features'] or '—':22} {roc:18} {row['observability_status'] or '—':8} "
            f"{'sim' if row['matches_expected'] else 'NÃO'}"
        )
    print(f"Resumo lido do backend em {args.output_dir}/")
    diverged = [row["role"] for row in rows if not row["matches_expected"]]
    if diverged:
        print(f"Resultado técnico divergente do esperado: {', '.join(diverged)}", file=sys.stderr)
        return 1
    return EXIT_OK


def _cmd_privacy_risk(args: argparse.Namespace) -> int:
    try:
        results = reidentification_risk(read_input(args.input))
    except PrivacyInputError as exc:
        print(f"Erro de entrada: {exc}", file=sys.stderr)
        return EXIT_INPUT_ERROR
    write_privacy_report(args.output, args.input, results)
    print(f"Unicidade por quase-identificadores ({args.input.name}, só agregados):")
    print(
        f"{'conj.':5} {'classes':>8} {'k mín.':>6} {'únicos %':>9} "
        f"{'k<5 %':>7} {'k<10 %':>7}  colunas"
    )
    for name, r in results.items():
        print(
            f"{name:5} {r['classes']:>8} {r['k_min']:>6} {r['unique_records_pct']:>9.2f} "
            f"{r['records_in_classes_lt5_pct']:>7.2f} {r['records_in_classes_lt10_pct']:>7.2f}  "
            + ", ".join(r["columns"])
        )
    print("Não comprova anonimização nem é probabilidade de reidentificação.")
    print(f"Resumo salvo em {args.output}")
    return EXIT_OK


def _fmt(value: float | None) -> str:
    return "—" if value is None else f"{value:.3f}"


def _cmd_fairness(args: argparse.Namespace) -> int:
    path = args.data_dir / PARTITION_PATHS["evaluation"]
    try:
        df = read_batch_csv(path)
    except CSV_READ_ERRORS as exc:
        print(f"Erro de entrada: {exc}", file=sys.stderr)
        return EXIT_INPUT_ERROR
    try:
        assert_valid(df, TRAINING)
        metadata = read_model_metadata(args.model_dir)
        pipeline = load_model(args.model_dir)
    except ContractViolationError as exc:
        print(f"Avaliação bloqueada pelo contrato:\n{exc.report.summary()}", file=sys.stderr)
        return EXIT_CONTRACT_VIOLATION
    except ModelLoadError as exc:
        print(f"Erro no modelo: {exc}", file=sys.stderr)
        return EXIT_MODEL_ERROR
    result = assess(df, predict_scores(pipeline, df), float(metadata["threshold"]), metadata,
                    n_bootstrap=args.bootstrap, seed=args.seed)  # fmt: skip
    write_outputs(result, args.output_dir, path, metadata)
    print(f"Métricas por grupo ({path.name}, {result['rows']} linhas, limiar congelado "
          f"{metadata['threshold']}, IC {result['config']['ci_level']:.0%} com "
          f"{args.bootstrap} reamostragens):")  # fmt: skip
    print(f"{'atributo':10} {'grupo':6} {'modelo':6} {'n':>5} {'inad.':>6} {'score':>6} "
          f"{'positivos':>9} {'TPR':>6} {'FPR':>6} {'ROC-AUC':>7}")  # fmt: skip
    for g in result["groups"]:
        uses = "usa" if g["model_uses_attribute"] else "não"
        if g["suppressed"]:
            print(f"{g['attribute']:10} {g['group']:6} {uses:6} {g['n']:>5}  suprimido")
            continue
        print(f"{g['attribute']:10} {g['group']:6} {uses:6} {g['n']:>5} "
              f"{_fmt(g['default_rate']):>6} {_fmt(g['mean_score']):>6} {_fmt(g['ppr']):>9} "
              f"{_fmt(g['tpr']):>6} {_fmt(g['fpr']):>6} {_fmt(g['roc_auc']):>7}")  # fmt: skip
    print("Disparidade (grupo de maior − grupo de menor valor pontual, par fixo no bootstrap):")
    for d in result["disparities"]:
        pair = f"{d['high_group']}−{d['low_group']}" if d["high_group"] else "—"
        print(f"  {d['attribute']:10} {d['metric']:4} {pair:12} diferença {_fmt(d['difference'])} "
              f"[{_fmt(d['difference_ci_low'])}, {_fmt(d['difference_ci_high'])}] "
              f"razão {_fmt(d['ratio'])}")  # fmt: skip
    print("Diferenças entre grupos não provam discriminação nem sua ausência.")
    print(f"Resultados salvos em {args.output_dir}/")
    return EXIT_OK


def _cmd_causal(args: argparse.Namespace) -> int:
    try:
        df = read_batch_csv(args.input)
    except CSV_READ_ERRORS as exc:
        print(f"Erro de entrada: {exc}", file=sys.stderr)
        return EXIT_INPUT_ERROR
    batch = df.drop(columns=[TARGET]) if TARGET in df.columns else df
    try:
        assert_valid(batch, INFERENCE)
        metadata = read_model_metadata(args.model_dir)
        pipeline = load_model(args.model_dir)
        result = run_experiment(batch, lambda frame: predict_scores(pipeline, frame),
                                float(metadata["threshold"]), n_bootstrap=args.bootstrap,
                                seed=args.seed)  # fmt: skip
    except ContractViolationError as exc:
        print(f"Experimento bloqueado pelo contrato:\n{exc.report.summary()}", file=sys.stderr)
        return EXIT_CONTRACT_VIOLATION
    except ModelLoadError as exc:
        print(f"Erro no modelo: {exc}", file=sys.stderr)
        return EXIT_MODEL_ERROR
    path = write_causal_report(result, args.output_dir, args.input, metadata["model_sha256"])
    print(f"Intervenção nas entradas do modelo congelado ({args.input.name}, {result['rows']} "
          f"linhas, limiar {metadata['threshold']}, IC 95% pareado com {args.bootstrap} "
          f"reamostragens):")  # fmt: skip
    for c in result["conditions"]:
        print(f"  {c['condition']:20} δ={c['delta']:.2f} {','.join(c['columns'])[:28]:28} "
              f"Δscore {c['mean_score_diff']:+.4f} [{c['mean_score_diff_ci_low']:+.4f}; "
              f"{c['mean_score_diff_ci_high']:+.4f}]  Δpositivos {c['ppr_diff']:+.4f} "
              f"[{c['ppr_diff_ci_low']:+.4f}; {c['ppr_diff_ci_high']:+.4f}]  "
              f"0→1 {c['flips_to_positive']}  1→0 {c['flips_to_negative']}")  # fmt: skip
    print("Efeito sobre a saída do modelo, não sobre a inadimplência real.")
    print(f"Resultado salvo em {path}")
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

    make_invalid = commands.add_parser(
        "make-invalid", help="gera lote inválido reproduzível a partir de um lote válido"
    )
    make_invalid.add_argument("--input", type=Path, required=True, help="lote CSV válido")
    make_invalid.add_argument(
        "--output",
        type=Path,
        default=Path("data/production/invalid.csv"),
        help="destino do lote inválido",
    )
    make_invalid.add_argument("--seed", type=int, default=DEFAULT_SEED, help="semente")
    make_invalid.set_defaults(func=_cmd_make_invalid)

    predict = commands.add_parser(
        "predict", help="valida o lote e prevê (exit 3 contrato, 4 modelo)"
    )
    predict.add_argument("--input", type=Path, required=True, help="lote CSV")
    predict.add_argument(
        "--model-dir", type=Path, default=Path("artifacts/model"), help="modelo e metadados"
    )
    predict.add_argument(
        "--output", type=Path, default=None, help="destino (padrão: data/predictions/)"
    )
    predict.set_defaults(func=_cmd_predict)

    simulate = commands.add_parser(
        "simulate", help="gera lote simulado a partir do holdout de produção + manifesto"
    )
    simulate.add_argument(
        "--scenario",
        choices=[*sorted(SCENARIOS), ALL_SCENARIOS],
        required=True,
        help=f"cenário ou '{ALL_SCENARIOS}' (M1–M4 em sequência)",
    )
    simulate.add_argument(
        "--input",
        type=Path,
        default=Path("data/production/production.csv"),
        help="holdout de produção (conferido pelo manifesto da separação)",
    )
    simulate.add_argument(
        "--split-manifest",
        type=Path,
        default=Path("data") / MANIFEST_NAME,
        help="manifesto da separação com o hash da produção",
    )
    simulate.add_argument(
        "--output-dir", type=Path, default=Path("data/simulation"), help="destino dos lotes"
    )
    simulate.add_argument("--rows", type=int, default=DEFAULT_ROWS, help="linhas por lote")
    simulate.add_argument("--seed", type=int, default=DEFAULT_SEED, help="semente")
    simulate.set_defaults(func=_cmd_simulate)

    monitor = commands.add_parser(
        "monitor", help="PSI/KS e métricas do modelo congelado por cenário simulado"
    )
    monitor.add_argument(
        "--scenarios",
        nargs="+",
        choices=list(SCENARIOS),
        default=list(SCENARIOS),
        help="cenários a monitorar (padrão: todos)",
    )
    monitor.add_argument(
        "--reference",
        type=Path,
        default=Path("data") / PARTITION_PATHS["train"],
        help="referência de drift (treino)",
    )
    monitor.add_argument(
        "--simulation-dir", type=Path, default=Path("data/simulation"), help="lotes simulados"
    )
    monitor.add_argument(
        "--model-dir", type=Path, default=Path("artifacts/model"), help="modelo e metadados"
    )
    monitor.add_argument(
        "--output-dir", type=Path, default=Path("reports/drift"), help="destino dos resultados"
    )
    monitor.set_defaults(func=_cmd_monitor)

    report = commands.add_parser(
        "report", help="relatórios Evidently (HTML e JSON) de data drift por cenário"
    )
    report.add_argument(
        "--scenarios",
        nargs="+",
        choices=list(SCENARIOS),
        default=list(SCENARIOS),
        help="cenários (padrão: todos)",
    )
    report.add_argument(
        "--reference",
        type=Path,
        default=Path("data") / PARTITION_PATHS["train"],
        help="referência de drift (treino)",
    )
    report.add_argument(
        "--simulation-dir", type=Path, default=Path("data/simulation"), help="lotes simulados"
    )
    report.add_argument(
        "--output-dir", type=Path, default=Path("reports/drift"), help="destino dos relatórios"
    )
    report.set_defaults(func=_cmd_report)

    sensitivity = commands.add_parser(
        "sensitivity", help="variação dos resultados de drift entre seeds (parâmetros congelados)"
    )
    sensitivity.add_argument(
        "--seeds", type=int, default=DEFAULT_SEEDS, help="usa as seeds 1..N (padrão: 20)"
    )
    sensitivity.add_argument(
        "--input",
        type=Path,
        default=Path("data/production/production.csv"),
        help="holdout de produção (conferido pelo manifesto da separação)",
    )
    sensitivity.add_argument(
        "--split-manifest",
        type=Path,
        default=Path("data") / MANIFEST_NAME,
        help="manifesto da separação com o hash da produção",
    )
    sensitivity.add_argument(
        "--reference",
        type=Path,
        default=Path("data") / PARTITION_PATHS["train"],
        help="referência de drift (treino)",
    )
    sensitivity.add_argument(
        "--model-dir", type=Path, default=Path("artifacts/model"), help="modelo e metadados"
    )
    sensitivity.add_argument("--rows", type=int, default=DEFAULT_ROWS, help="linhas por lote")
    sensitivity.add_argument(
        "--output-dir",
        type=Path,
        default=Path("reports/drift/sensitivity"),
        help="destino dos resultados",
    )
    sensitivity.set_defaults(func=_cmd_sensitivity)

    tracking_check = commands.add_parser(
        "tracking-check",
        help="verifica o tracking MLflow local (SQLite em mlruns/; exit 2 se destino não local)",
    )
    tracking_check.set_defaults(func=_cmd_tracking_check)

    run_batch_cmd = commands.add_parser(
        "run-batch",
        help="processa um lote com etapas instrumentadas no MLflow local e em JSONL "
        f"(exit 2 entrada, 3 contrato, 4 modelo, {EXIT_TRACKING} tracking incompleto)",
    )
    source = run_batch_cmd.add_mutually_exclusive_group(required=True)
    source.add_argument("--scenario", choices=sorted(SCENARIOS), help="lote simulado")
    source.add_argument("--input", type=Path, help="CSV do lote")
    run_batch_cmd.add_argument(
        "--manifest", type=Path, default=None, help="manifesto (padrão: <lote>_manifest.json)"
    )
    run_batch_cmd.add_argument(
        "--simulation-dir", type=Path, default=Path("data/simulation"), help="lotes simulados"
    )
    run_batch_cmd.add_argument(
        "--reference",
        type=Path,
        default=Path("data") / PARTITION_PATHS["train"],
        help="referência de drift (treino)",
    )
    run_batch_cmd.add_argument(
        "--model-dir", type=Path, default=Path("artifacts/model"), help="modelo e metadados"
    )
    run_batch_cmd.add_argument(
        "--log-file", type=Path, default=None, help="log JSONL (padrão: logs/pipeline.jsonl)"
    )
    run_batch_cmd.set_defaults(func=_cmd_run_batch)

    demo = commands.add_parser(
        "demo",
        help="demonstração: M1–M4 e lote inválido no MLflow local com o mesmo demo_id "
        "(exit 0 se cada lote tem o resultado técnico esperado, 1 se diverge, 2 entrada)",
    )
    demo.add_argument(
        "--simulation-dir", type=Path, default=Path("data/simulation"), help="lotes simulados"
    )
    demo.add_argument(
        "--invalid", type=Path, default=Path("data/production/invalid.csv"), help="lote inválido"
    )
    demo.add_argument(
        "--reference",
        type=Path,
        default=Path("data") / PARTITION_PATHS["train"],
        help="referência de drift (treino)",
    )
    demo.add_argument(
        "--model-dir", type=Path, default=Path("artifacts/model"), help="modelo e metadados"
    )
    demo.add_argument(
        "--log-file", type=Path, default=None, help="log JSONL (padrão: logs/pipeline.jsonl)"
    )
    demo.add_argument(
        "--output-dir",
        type=Path,
        default=Path("reports/observability"),
        help="destino do resumo da demonstração",
    )
    demo.set_defaults(func=_cmd_demo)

    privacy = commands.add_parser(
        "privacy-risk",
        help="unicidade de registros por quase-identificadores, só agregados (exit 2 entrada)",
    )
    privacy.add_argument(
        "--input",
        type=Path,
        default=Path("data/raw/default of credit card clients.xls"),
        help="dataset bruto (.xls) ou partição/lote CSV",
    )
    privacy.add_argument(
        "--output",
        type=Path,
        default=Path("reports/governance/reidentification.json"),
        help="destino do resumo agregado",
    )
    privacy.set_defaults(func=_cmd_privacy_risk)

    fairness = commands.add_parser(
        "fairness",
        help="métricas por grupo do modelo congelado na avaliação, só agregados "
        "(exit 2 entrada, 3 contrato, 4 modelo)",
    )
    fairness.add_argument(
        "--data-dir", type=Path, default=Path("data"), help="raiz das partições gravadas"
    )
    fairness.add_argument(
        "--model-dir", type=Path, default=Path("artifacts/model"), help="modelo e metadados"
    )
    fairness.add_argument(
        "--output-dir", type=Path, default=Path("reports/governance"), help="destino"
    )
    fairness.add_argument(
        "--bootstrap", type=int, default=N_BOOTSTRAP, help="reamostragens do bootstrap"
    )
    fairness.add_argument("--seed", type=int, default=42, help="seed do bootstrap")
    fairness.set_defaults(func=_cmd_fairness)

    causal = commands.add_parser(
        "causal",
        help="intervenção contrafactual em PAY_AMT* sobre o modelo congelado, só agregados "
        "(exit 2 entrada, 3 contrato, 4 modelo)",
    )
    causal.add_argument(
        "--input",
        type=Path,
        default=Path("data/production/production.csv"),
        help="população do experimento",
    )
    causal.add_argument(
        "--model-dir", type=Path, default=Path("artifacts/model"), help="modelo e metadados"
    )
    causal.add_argument(
        "--output-dir", type=Path, default=Path("reports/governance"), help="destino"
    )
    causal.add_argument(
        "--bootstrap", type=int, default=N_BOOTSTRAP, help="reamostragens do bootstrap pareado"
    )
    causal.add_argument("--seed", type=int, default=42, help="seed do bootstrap")
    causal.set_defaults(func=_cmd_causal)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
    sys.exit(main())
