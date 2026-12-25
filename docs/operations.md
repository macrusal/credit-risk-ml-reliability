# Guia operacional

Como operar e verificar o pipeline localmente. Só comandos testados (2026-12-25, macOS, Python 3.12.2, uv 0.12.13); o teste `tests/unit/test_docs_commands.py` confere que cada comando `credit_risk.main` deste guia é aceito pela CLI. Detalhes técnicos, catálogo de métricas e limitações em [observability.md](observability.md).

Tudo roda localmente: tracking em SQLite dentro do projeto, interface só em `127.0.0.1`, telemetria do MLflow e do Evidently desligada, nenhum serviço externo.

## 1. Preparação

Passo **online**, uma única vez, executado por quem opera (instala exatamente o `uv.lock`):

```bash
uv sync --locked --python 3.12
```

O dataset oficial (UCI 350) é obtido manualmente e colocado em `data/raw/` (ver [dataset.md](dataset.md)). Daí em diante, tudo offline:

```bash
uv run --offline python -m credit_risk.main prepare --input "data/raw/default of credit card clients.xls" --seed 42
uv run --offline python -m credit_risk.main train --data-dir data --output-dir artifacts/model --seed 42
uv run --offline python -m credit_risk.main simulate --scenario all --seed 42
uv run --offline python -m credit_risk.main make-invalid --input data/production/production.csv --output data/production/invalid.csv --seed 42
```

## 2. Verificar o tracking

```bash
uv run --offline python -m credit_risk.main tracking-check
```

Deve terminar com exit 0 e mostrar `sqlite:///<raiz>/mlruns/mlflow.db`, uma execução `FINISHED` e o artefato `smoke/tracking_check.json`. Exit 2 significa destino não local (por exemplo, `MLFLOW_TRACKING_URI` apontando para um servidor): remova a variável ou aponte para `sqlite:///mlruns/mlflow.db`.

## 3. Processar um lote

```bash
uv run --offline python -m credit_risk.main run-batch --scenario control
uv run --offline python -m credit_risk.main run-batch --input data/production/invalid.csv
```

Cada chamada abre uma execução no MLflow e grava eventos em `logs/pipeline.jsonl`. A saída mostra o status de cada etapa, o `batch_id`, o `run_id`, os alertas e o `observability_status`.

## 4. Demonstração completa

```bash
uv run --offline python -m credit_risk.main demo
```

Roda M1, M2, M3, M4 e o lote inválido com a mesma tag `demo_id` e imprime a tabela comparativa (lida do backend). Exit 0 quando cada lote tem o resultado técnico esperado.

## 5. Abrir a interface (somente loopback)

```bash
MLFLOW_DISABLE_TELEMETRY=true DO_NOT_TRACK=1 uv run --offline mlflow ui \
  --backend-store-uri sqlite:///mlruns/mlflow.db \
  --default-artifact-root ./mlruns/artifacts \
  --host 127.0.0.1 --port 5000
```

Abrir `http://127.0.0.1:5000`; encerrar com Ctrl+C. Não usar `--host 0.0.0.0` nem `--disable-security-middleware`.

## 6. Comparar execuções e verificar registros

| Objetivo | Na interface (experimento `credit-risk-ml-reliability`) |
|---|---|
| Uma demonstração | busca `tags.demo_id = '<id>'` |
| Um lote em todas as execuções | `tags.batch_name = 'data_drift_strong'` ou `tags.batch_id = '<batch_id>'` |
| Lotes rejeitados pelo contrato | `tags.pipeline_status = 'rejected'` |
| Falhas técnicas | `tags.pipeline_status = 'failed'` |
| Lotes com alerta grave | `tags.alert_max_severity = 'CRITICAL'` |
| Execuções de verificação | `tags.kind = 'smoke'` (lotes: `tags.kind = 'batch'`) |

Para comparar: em **Columns**, exibir `demo_role`, `pipeline_status`, `alert_max_severity`, `observability_status`, `alerts_*`, `features_with_drift`, `max_psi`, `roc_auc`, `delta_roc_auc`; selecionar as execuções e usar **Compare**. Artefatos de cada execução: `alerts.json`, `run_summary.json`, `validation_report.json`, `drift/drift_stats.csv`, `evidently/report.html`, `performance/metrics.json`, `logs/pipeline.jsonl`.

No terminal, o log local de uma execução:

```bash
grep '"run_id": "<run_id>"' logs/pipeline.jsonl
grep '"batch_id": "control-a5a84be75572"' logs/pipeline.jsonl
```

## 7. O que fazer em cada situação

### Por código de saída

| Exit | Significado | Comandos | Ação |
|---:|---|---|---|
| 0 | sucesso técnico (pode haver alertas de drift ou degradação) | todos | ler `alert_max_severity` e `alerts.json` |
| 1 | algum lote com resultado técnico diferente do esperado | `demo` | ver a linha `confere = NÃO` e o `run-batch` daquele lote |
| 2 | entrada ausente ou divergente do manifesto, referência ausente, destino de tracking não local | todos | conferir arquivos e manifestos; regenerar com `simulate`; ver `failure_stage` |
| 3 | lote fora do contrato; inferência bloqueada | `run-batch`, `predict`, `validate` | ver `validation_report.json` (regra, coluna, contagem); corrigir a origem |
| 4 | modelo ausente, ilegível ou com SHA-256 divergente | `run-batch`, `predict`, `train` | retreinar com `train` ou restaurar o artefato |
| 5 | pipeline concluído, mas o registro no MLflow ficou incompleto | `run-batch` | ver `tracking=falhou` no JSONL; checar `mlruns/mlflow.db` e espaço em disco; reprocessar o lote |

### Por alerta

| Sinal | Severidade | Ação recomendada |
|---|---|---|
| `contract_violation` | CRITICAL | corrigir a origem do lote; não há previsões |
| `pipeline_failure` | CRITICAL | ver `failure_stage` e `error_class`; corrigir e reexecutar |
| `backend_unavailable` | CRITICAL | só no JSONL; verificar o SQLite do tracking |
| `artifacts_not_writable` | CRITICAL | corrigir permissões de `mlruns/artifacts/` |
| `data_drift` | CRITICAL (PSI ≥ 0,25) ou WARNING | investigar a feature no `evidently/report.html`; avaliar retreino |
| `roc_auc_drop` | WARNING | confirmar com rótulos reais; com `label_source = sintético` não é desempenho real |
| `low_disk` | WARNING | liberar espaço (menos de 1 GB livre) |
| `ks_without_magnitude` | INFO | nenhuma: diferença estatística sem magnitude |
| `labels_unavailable`, `metrics_not_computable` | INFO | nenhuma: desempenho não é estimado nem inventado |

`observability_status` ausente na interface (ou `partial` no JSONL) significa que a execução **não** está completamente registrada: não use aquela execução como evidência; reprocesse o lote.

## 8. Saúde operacional local

Cada execução registra `health_backend_latency_seconds` (consulta ao SQLite), `health_artifacts_writable`, `health_disk_free_gb`, `cpu_seconds`, `max_rss_mb` e as durações por etapa. São medidas do processo e da máquina local, sem limiar exceto o de disco (1 GB); não indicam disponibilidade de um ambiente de produção.

## 9. Limpeza

Tudo abaixo é gerado e não versionado; pode ser apagado por quem opera quando quiser (o pipeline recria):

| Pasta | Conteúdo | Recriar com |
|---|---|---|
| `mlruns/` | banco e artefatos do MLflow | `tracking-check`, `run-batch`, `demo` |
| `logs/` | `pipeline.jsonl` (cresce sem rotação) | `run-batch`, `demo` |
| `reports/` | relatórios de drift, sensibilidade e demonstração | `monitor`, `report`, `sensitivity`, `demo` |
| `build/` | cópias de verificação | — |

Não apagar `data/raw/` (dataset obtido manualmente) nem `artifacts/model/` sem intenção de retreinar.

## 10. Quality Gate local

Os mesmos passos do CI, mais os testes opcionais da interface:

```bash
uv lock --offline --check
uv sync --offline --locked --dry-run
uv run --offline ruff check .
uv run --offline ruff format --check src tests
uv run --offline pytest -rs
CREDIT_RISK_UI_SMOKE=1 uv run --offline pytest tests/integration/test_tracking_cli.py tests/integration/test_demo_cli.py
```
