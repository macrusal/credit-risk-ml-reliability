# Observabilidade

Etapa 3. Este documento cresce a cada tarefa: configuração do tracking (3.1) e instrumentação do pipeline por lote (3.2). Resultados de drift e desempenho como métricas, alertas e artefatos ainda não existem (3.3).

## Tracking MLflow local (tarefa 3.1)

### Configuração

| Item | Valor |
|---|---|
| MLflow | 3.19.0 (fixado no `uv.lock`; nenhuma dependência nova) |
| Backend | SQLite em `mlruns/mlflow.db` |
| Artefatos | `mlruns/artifacts/<experimento>/<run_id>/artifacts/` |
| Experimento | `credit-risk-ml-reliability` |
| Versionamento | `mlruns/` está no `.gitignore`: banco e artefatos não são versionados |
| Código | `src/credit_risk/monitoring/tracking.py` |

Os caminhos são absolutos, calculados a partir da raiz do projeto, e não do diretório em que o comando roda. Não se usa o armazenamento em pasta (`./mlruns` sem banco), obsoleto no MLflow 3 e com aviso de descontinuação, nem o Model Registry; o modelo não é enviado ao tracking.

### Somente destino local

Antes de criar qualquer arquivo, `resolve_tracking` valida:

- **Backend:** só `sqlite:///`. `http`, `https`, `databricks`, `file:`, outros bancos e caminhos sem esquema são recusados.
- **Caminho do banco e dos artefatos:** resolvido com `Path.resolve()`, que elimina `..` e segue links simbólicos, e exigido dentro de `mlruns/` (artefatos, dentro de `mlruns/artifacts/`). Um `mlruns` ou `mlruns/artifacts` que seja link para fora do projeto é recusado.
- **Variáveis de ambiente:** se `MLFLOW_TRACKING_URI` ou `MLFLOW_REGISTRY_URI` estiverem definidas, passam pela mesma regra. Apontando para fora do projeto, o comando termina com **exit 2** e não cria nada. O cliente recebe os URIs explicitamente; o registro usa o mesmo SQLite local.
- **Destino de artefatos de experimentos existentes:** o `artifact_location` do experimento, criado agora ou já existente no banco, precisa ser local (`file:` sem host) e dentro de `mlruns/artifacts/`; o mesmo vale para o `artifact_uri` de cada execução antes de gravar artefatos. Um experimento existente com artefatos em outro lugar (ou em `s3://`, `https://`, `mlflow-artifacts:`) é recusado sem criar execuções.

### Telemetria desligada

O MLflow 3.19 tem telemetria de uso: busca configuração em `config.mlflow-telemetry.io` e envia eventos por HTTP. O cliente é criado **no próprio `import mlflow`**, e só fica desligado com `MLFLOW_DISABLE_TELEMETRY=true` ou `DO_NOT_TRACK=1` (ou quando o MLflow detecta pytest ou CI).

- `src/credit_risk/monitoring/__init__.py` define `MLFLOW_DISABLE_TELEMETRY=true` e `DO_NOT_TRACK=1` antes de qualquer import do MLflow ou do Evidently. Os valores são impostos (não `setdefault`), para que uma variável `DO_NOT_TRACK=0` no ambiente não religue a telemetria.
- A interface web consulta o servidor local (`/ajax-api/3.0/mlflow/ui-telemetry`); com a telemetria desligada no servidor, ela recebe `disable_ui_telemetry: true`.
- `MLFLOW_DISABLE_AGENT_HINT=1` só silencia uma dica informativa no log; não tem relação com rede.

Como o MLflow já desliga a telemetria sob pytest e CI, um teste comum não provaria nada. O teste `test_telemetry_disabled_by_package_outside_test_environment` roda um subprocesso **sem** as variáveis de teste e de CI (`PYTEST_CURRENT_TEST`, `CI`, `GITHUB_ACTIONS`) e sem as de telemetria, com `connect`, `connect_ex` e `getaddrinfo` bloqueados antes do import. Resultado: telemetria desligada, nenhum cliente criado, execução de teste `FINISHED` e nenhuma tentativa de conexão ou de resolução DNS.

Controle negativo (executado uma vez na tarefa 3.1, com a mesma rede bloqueada): importando o `mlflow` diretamente, sem passar pelo pacote, o resultado foi `is_telemetry_disabled() = False` e cliente de telemetria criado. A sonda, portanto, distingue os dois casos.

### Verificação

```bash
uv run --offline python -m credit_risk.main tracking-check
```

Cria o experimento (ou reaproveita o existente) e grava uma execução de verificação com a tag `kind=smoke`, um parâmetro, uma métrica e um JSON pequeno sem dados do dataset; depois relê tudo pelo `MlflowClient`. Saída real (2026-12-25):

```text
Tracking local: sqlite:////<raiz do projeto>/mlruns/mlflow.db
Artefatos: /<raiz do projeto>/mlruns/artifacts
Experimento 1, run <run_id>: FINISHED
tags kind=smoke; params {'backend': 'sqlite'}; métricas {'smoke_value': 1.0}; artefatos ['smoke/tracking_check.json']
```

Execuções repetidas criam novas execuções de verificação no mesmo experimento. Na primeira execução o MLflow cria as tabelas do banco (log `Creating initial MLflow database tables`).

### Interface web (somente loopback)

```bash
MLFLOW_DISABLE_TELEMETRY=true DO_NOT_TRACK=1 uv run --offline mlflow ui \
  --backend-store-uri sqlite:///mlruns/mlflow.db \
  --default-artifact-root ./mlruns/artifacts \
  --host 127.0.0.1 --port 5000
```

Abrir `http://127.0.0.1:5000`. As variáveis precisam estar no comando porque o `mlflow ui` não importa o pacote do projeto. `--host 127.0.0.1` é o padrão do MLflow, mas fica explícito; não usar `0.0.0.0` nem `--disable-security-middleware`. Encerrar com Ctrl+C.

Teste automatizado opcional: `CREDIT_RISK_UI_SMOKE=1 uv run --offline pytest tests/integration/test_tracking_cli.py` sobe o UI numa porta livre de `127.0.0.1`, num grupo de processos próprio, confere `/health` (`200 OK`) e a configuração de telemetria da interface (`disable_ui_telemetry: true`), ignorando proxies do ambiente, e encerra só os processos que iniciou. Fica pulado por padrão (inclusive no CI) porque sobe um servidor; executado na tarefa 3.1 em cerca de 20 s, aprovado.

### Limitações

- A proteção vale para o código do projeto. Quem rodar `mlflow` diretamente, sem as variáveis de telemetria, não está coberto por ela; por isso o comando do UI as inclui.
- O teste de rede bloqueia sockets em Python (`connect`, `connect_ex`, `getaddrinfo`); não substitui um firewall nem cobre extensões em C que abram conexões por conta própria.
- A interface web não foi verificada no navegador por mim: confirmar, com a aba Network das ferramentas do desenvolvedor, que só há requisições para `127.0.0.1`.
- SQLite local atende a um usuário e a execuções sequenciais; não é um servidor de tracking para equipe.

## Execução instrumentada por lote (tarefa 3.2)

```bash
uv run --offline python -m credit_risk.main run-batch --scenario control
uv run --offline python -m credit_risk.main run-batch --input data/production/invalid.csv
```

Cada chamada processa **um lote** em cinco etapas e abre **uma execução no MLflow** (experimento `credit-risk-ml-reliability`, tag `kind=batch`). O log JSONL vai para `logs/pipeline.jsonl` (não versionado; anexado a cada execução, sem rotação). `--manifest` muda o manifesto (padrão `<lote>_manifest.json`) e `--log-file`, o destino do log. Código: `src/credit_risk/monitoring/observability.py`.

### Etapas

| Etapa | O que faz | Métricas no MLflow (além de `<etapa>_duration_seconds`) |
|---|---|---|
| `ingestion` | confere o SHA-256 do CSV com o manifesto e lê o lote | `rows_in`, `columns_in` |
| `validation` | contrato de inferência (Pandera), relatório agregado | `rows_validated`, `rows_rejected`, `violated_rules`, `violation_count` |
| `inference` | modelo verificado por SHA-256; o pré-processamento faz parte do pipeline do sklearn | `rows_scored` |
| `drift` | regra congelada da tarefa 2.4 contra a referência de treino (validada pelo contrato de treino) | `rows_reference`, `features_evaluated` |
| `performance` | métricas com rótulos, quando o lote os tem | `rows_labeled`; sem rótulos fica `skipped` com o motivo "lote sem rótulos; métricas de desempenho indisponíveis" |

Mais `total_duration_seconds` (relógio da execução inteira). As durações são medidas com `time.perf_counter` na máquina local e variam entre execuções; não são reproduzíveis nem indicam desempenho de produção.

`rows_rejected` conta linhas do lote rejeitado: o contrato rejeita o lote inteiro, então vale `rows_in` quando há violação e 0 quando não há. `violation_count` conta ocorrências (células) por regra.

Nesta tarefa as etapas `drift` e `performance` rodam e são instrumentadas, mas os valores que produzem (features com drift, PSI, ROC-AUC) **ainda não são registrados** como métricas; isso é a tarefa 3.3.

### Correlação

- **`batch_id`** = `<nome do lote>-<12 primeiros caracteres do SHA-256 do CSV>`, por exemplo `control-a5a84be75572`. O mesmo conteúdo gera sempre o mesmo `batch_id`; cada execução tem um `run_id` novo.
- **Tags da execução:** `batch_id`, `batch_name`, `batch_sha256`, `model_sha256` (depois que o modelo é lido), `scenario`, `period` e `label_source` (quando o manifesto os tem; nada é preenchido se não tiver), `pipeline_status`, `failure_stage`, `error_class` e `stage_<etapa>_status` (`succeeded`, `failed`, `skipped`, `not_run`).
- **JSONL:** um handler ligado ao logger `credit_risk` durante a execução grava os eventos do orquestrador e os logs já existentes dos módulos (contrato, inferência). Cada linha tem `ts` (UTC), `level`, `logger`, `message`, `batch_id`, `run_id` e `stage`, mais campos de uma lista fixa (`LOG_FIELDS`): evento, status, duração, classe do erro, motivo, status do pipeline e do tracking, código de saída e as contagens da tabela acima. Qualquer outro campo é descartado.

### Status técnico e falhas

`pipeline_status` descreve o pipeline, não a severidade de alertas (que vem na 3.3):

| Situação | Exit | MLflow | `pipeline_status` | `failure_stage` | Métricas gravadas |
|---|---:|---|---|---|---|
| Lote processado | 0 | FINISHED | `succeeded` | — | todas as etapas executadas |
| Lote fora do contrato | 3 | FAILED | `rejected` | `validation` | ingestão e validação |
| Lote diferente do manifesto, manifesto ausente ou ilegível | 2 | FAILED | `failed` | `ingestion` | duração da ingestão |
| Modelo ausente ou adulterado | 4 | FAILED | `failed` | `inference` | ingestão, validação e duração da inferência |
| Referência de drift ausente | 2 | FAILED | `failed` | `drift` | até a inferência |
| Erro inesperado | relançado | FAILED | `failed` | etapa em que ocorreu | até a etapa anterior |

A etapa que falha fica `failed`, com a classe do erro; as seguintes ficam `not_run`, **sem métricas**. Mensagens de erro não são gravadas no JSONL nem nas tags, só a classe.

**Falha do tracking.** Destino não local é recusado antes de começar (exit 2, sem log nem banco). Se o MLflow falhar no meio, o pipeline termina, o JSONL registra `tracking=falhou` com a classe do erro e `tracking_status=failed`, nenhuma outra chamada ao MLflow é feita, e o comando avisa "execução sem tracking completo". O código de saída é **5** se o pipeline em si teve sucesso; se o pipeline falhou, prevalece o código dele (2, 3 ou 4). Nesse caso a execução pode ficar incompleta no MLflow (ou como `RUNNING`, se o encerramento também falhou); o JSONL é a fonte de verdade.

### Sem dados individuais

Logs e tags levam só contagens, durações, status, hashes de arquivos e nomes de regras e de colunas. Não aparecem IDs, valores de features nem mensagens brutas do Pandera (os logs do contrato usam o relatório agregado). O teste `test_logs_and_tags_have_no_ids_or_unlisted_fields` usa IDs de 7 dígitos e confere que nenhum aparece no JSONL nem nas tags, e que as chaves do JSONL vêm da lista fixa.

### Exemplo real (lote inválido, 2026-12-25)

```text
  ingestion: succeeded 0.005s
  validation: failed 0.081s (ContractViolationError)
  inference: not_run
  drift: not_run
  performance: not_run
Lote invalid-434c813cc709: rejected, etapa validation; run <run_id>
```

Métricas da execução: `rows_in` 200, `columns_in` 26, `rows_validated` 200, `rows_rejected` 200, `violated_rules` 6, `violation_count` 25, mais as durações; nenhuma métrica de inferência, drift ou desempenho. Os 4 cenários reais processam 3.000 linhas cada (`rows_in` = `rows_scored` = 3.000), fixado no teste com dados reais.

### Limitações (3.2)

- Num lote válido o contrato roda duas vezes: na etapa `validation` e de novo dentro de `run_inference`, que mantém a garantia de validar antes de carregar o modelo. Por isso a linha `contrato=inference status=valido` aparece duas vezes no JSONL (etapas `validation` e `inference`); a terceira linha de contrato, `contrato=training`, é a validação da referência na etapa `drift`.
- O JSONL cresce sem rotação; apagar `logs/` é seguro.
- Resultados de drift e desempenho, alertas, artefatos anexados e verificações de saúde ficam para a 3.3.
