# Observabilidade

Etapa 3. Este documento cresce a cada tarefa: configuração do tracking (3.1), instrumentação do pipeline por lote (3.2) e métricas de resultado, alertas, saúde operacional e artefatos (3.3), demonstração com lotes normal, degradados e inválido (3.4) e catálogo de métricas e limitações consolidadas (3.5). Operação passo a passo: [operations.md](operations.md).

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
- Os testes automatizados não cobrem o navegador: para confirmar que a interface só faz requisições para `127.0.0.1`, use a aba Network das ferramentas do desenvolvedor.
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

Na 3.2 as etapas `drift` e `performance` eram só instrumentadas; desde a 3.3 os valores que produzem também são métricas (ver abaixo).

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

## Métricas, alertas e artefatos (tarefa 3.3)

O `run-batch` ganha uma sexta etapa, `report`, que grava os artefatos e tem a duração medida como as demais. Ela roda **também depois de uma falha**, anexando só o que as etapas executadas produziram; se o tracking já falhou, fica `skipped` ("tracking indisponível"). Os alertas **não mudam o código de saída**: um lote com drift ou degradação termina com exit 0; os códigos de falha técnica (2, 3, 4) e a precedência do 5 continuam os da 3.2.

### Matriz de severidade

Critérios estatísticos congelados na Etapa 2, sem recalibração. Código: `src/credit_risk/monitoring/alerts.py`.

| Sinal (`signal`) | Severidade | Critério | Ação recomendada |
|---|---|---|---|
| `contract_violation` | CRITICAL | qualquer regra rígida do contrato violada (lote rejeitado) | corrigir a origem do lote; ver `validation_report.json` |
| `pipeline_failure` | CRITICAL | etapa `failed` por erro técnico (entrada, modelo, inesperado) | ver `failure_stage` e `error_class`; reexecutar |
| `data_drift` | CRITICAL | drift pela regra da 2.4 (KS+Holm e PSI ≥ 0,10) com PSI ≥ 0,25 | investigar a feature; avaliar retreino |
| `data_drift` | WARNING | drift pela regra da 2.4 com 0,10 ≤ PSI < 0,25 | acompanhar nos próximos lotes |
| `ks_without_magnitude` | INFO | KS rejeitado após Holm, mas PSI < 0,10 | nenhuma; diferença estatística sem magnitude |
| `roc_auc_drop` | WARNING | ROC-AUC ≤ avaliação − 0,05 (0,7587 − 0,05); **sem nível CRITICAL**, por não haver limiar congelado | confirmar com rótulos reais; ver `label_source` |
| `labels_unavailable` | INFO | lote sem rótulos | aguardar rótulos; desempenho não é estimado |
| `metrics_not_computable` | INFO | métrica indefinida neste lote (por exemplo, ROC-AUC com uma só classe) | nenhuma; valor não é registrado |
| `low_disk` | WARNING | espaço livre < 1 GB (**decisão operacional nova da 3.3**, não vem da Etapa 2) | liberar espaço |
| `artifacts_not_writable` | CRITICAL | `mlruns/artifacts/` não aceita gravação | corrigir permissões |
| `backend_unavailable` | CRITICAL | o SQLite do tracking não respondeu (só no JSONL) | verificar `mlruns/mlflow.db` |

PSI ≥ 0,10 sem rejeição do KS não é drift pela regra combinada e não gera alerta. Alertas de desempenho levam `label_source`; com rótulos sintéticos (M4) não são desempenho real. Cada alerta também vira uma linha `event=alert` no JSONL.

### Métricas no MLflow

| Grupo | Métricas | Unidade e observações |
|---|---|---|
| Alertas | `alerts_info`, `alerts_warning`, `alerts_critical`, `alert_max_level` (0 nenhum, 1 INFO, 2 WARNING, 3 CRITICAL); tag `alert_max_severity` | contagens |
| Inferência | `predicted_default_rate`, `mean_score` | fração e score médio do lote (agregados) |
| Drift | `features_with_drift`, `features_ks_reject`, `max_psi`, `psi_<feature>` e `drift_<feature>` (0/1) para as 20 features | PSI adimensional; mesma tabela da 2.4 |
| Desempenho (só com rótulos) | `roc_auc`, `average_precision`, `precision`, `recall`, `f1`, `default_rate`, `delta_roc_auc`, `roc_auc_drop_indicator` | `delta_roc_auc` contra a avaliação; tag `performance_status` (`available`, `partial`, `unavailable`) e `performance_unavailable` com os nomes omitidos |
| Saúde | `health_backend_latency_seconds`, `health_artifacts_writable` (0/1), `health_disk_free_gb` | segundos de uma consulta mínima ao SQLite; GB decimais (10⁹ bytes) livres no disco do projeto |
| Recursos | `cpu_seconds`, `max_rss_mb`, `total_duration_seconds`, `<etapa>_duration_seconds` | ver limitações abaixo |

**Métricas indefinidas não são registradas.** ROC-AUC e AP exigem as duas classes; precisão exige ao menos uma previsão positiva; recall, ao menos um positivo observado; F1, `2·TP + FP + FN > 0`. Nesses casos a função de métricas da Etapa 1 devolve `None` ou 0 por convenção; o tracking omite o valor, registra o nome em `performance_unavailable` e emite `metrics_not_computable`. Um zero definido (por exemplo, recall 0 com positivos presentes) é registrado normalmente.

### Artefatos por execução

| Artefato | Conteúdo | Quando |
|---|---|---|
| `run_summary.json` | etapas (exceto `report`), status, durações, contagens, `batch_id`, `run_id` | sempre que há tracking |
| `alerts.json` | contadores, severidade máxima e lista de alertas (sinal, critério, valor, limiar, feature) | sempre que há tracking |
| `logs/pipeline.jsonl` | linhas do JSONL desta execução (`run_id`), até a etapa `report` | sempre que há tracking |
| `manifest.json` | manifesto do lote | se o manifesto foi lido |
| `validation_report.json` | relatório agregado do contrato (regra, coluna, contagem) | se a validação rodou |
| `drift/drift_stats.csv` | tabela de drift da 2.4 | se `drift` rodou |
| `evidently/snapshot.json` | snapshot Evidently (valores e limites por feature) | se `drift` rodou |
| `evidently/report.html` | HTML Evidently (tag `evidently_html=logged`) | se `drift` rodou **e** o lote tem ≥ 3.000 linhas |
| `performance/metrics.json` | métricas calculadas, métricas omitidas, `label_source` e nota de rótulos sintéticos | se `performance` rodou |

### `observability_status`

A tag `observability_status=complete` é gravada **por último**, depois de métricas, tags, artefatos e do encerramento da execução terem sido persistidos sem erro. Qualquer falha do MLflow antes disso interrompe as chamadas, e a tag não existe; o JSONL registra `observability_status=partial` no evento `run_finished`. Se o backend não responde no início, nenhuma execução é criada (nada é presumido no MLflow), o alerta `backend_unavailable` fica só no JSONL e o `pipeline_status` continua descrevendo o pipeline: falha de tracking não é degradação do modelo.

### Privacidade dos artefatos

- JSONL, tags, `run_summary.json`, `alerts.json`, manifestos, relatórios de validação, tabelas de drift e métricas só têm contagens, estatísticas agregadas, nomes de regras e de colunas e hashes de arquivos. Mensagens de exceção não são gravadas, só a classe.
- **HTML do Evidently.** Além de histogramas, o HTML do Evidently 0.7.23 traz, para cada feature numérica, **média e desvio por 150 faixas de índice do lote** (`OPTIMAL_POINTS = 150` em `evidently/legacy/utils/visualizations.py`). Num lote de 3.000 linhas cada faixa agrega 20 registros; num lote com 150 linhas ou menos, a "média" de uma faixa seria o valor de um único registro. Por isso o HTML só é gerado com **pelo menos 20 registros por faixa (lote ≥ 3.000 linhas)**; abaixo disso fica `evidently_html=skipped`, com o motivo na etapa `report`, e só o snapshot JSON é anexado (sua maior lista tem 21 elementos: não há valores por registro). Os 4 cenários oficiais têm 3.000 linhas e anexam o HTML.
- Testes: IDs de 7 dígitos não aparecem como número completo em nenhum artefato, tag ou linha do JSONL (o detector compara números inteiros, não trechos de decimais longos, e é testado nos dois sentidos); a mensagem de um erro inesperado não aparece em lugar nenhum; o HTML de um lote sintético de 3.000 linhas não contém IDs.

### Resultados reais (seed 42, 2026-12-25)

| Lote | MLflow | Alerta máx. | CRITICAL / WARNING / INFO | Features com drift | `max_psi` | ROC-AUC (Δ) | Artefatos |
|---|---|---|---|---:|---:|---|---:|
| M1 controle | FINISHED | nenhum | 0 / 0 / 0 | 0 | 0,0102 | 0,7610 (+0,0023) | 9 |
| M2 leve | FINISHED | INFO | 0 / 0 / 13 | 0 | 0,0247 | 0,7714 (+0,0127) | 9 |
| M3 forte | FINISHED | WARNING | 0 / 2 / 11 | 2 (`LIMIT_BAL`, `PAY_AMT1`) | 0,1415 | 0,7694 (+0,0107) | 9 |
| M4 concept drift (rótulos sintéticos) | FINISHED | WARNING | 0 / 1 / 0 (`roc_auc_drop`) | 0 | 0,0102 | 0,7027 (−0,0560) | 9 |
| Lote inválido | FAILED | CRITICAL | 1 / 0 / 0 (`contract_violation`) | — | — | — | 5 |

Os quatro cenários têm 80 métricas e `observability_status=complete`; o inválido tem 20 métricas (nenhuma de inferência, drift ou desempenho) e os artefatos `run_summary.json`, `alerts.json`, `manifest.json`, `validation_report.json` e `logs/pipeline.jsonl`. O M4 aciona o WARNING com a seed 42, mas a 2.6 mostrou que o indicador dispara em só 5 de 20 seeds. Esses resultados estão fixados no teste com dados reais.

### Limitações (3.3)

- **Durações** (`*_duration_seconds`, `total_duration_seconds`): segundos de relógio (`time.perf_counter`) nesta máquina; variam entre execuções e não indicam latência de produção.
- **`cpu_seconds`**: tempo de CPU do processo (usuário + sistema, `time.process_time`) **desde o início do processo**, incluindo imports, e somado entre os núcleos usados pelas bibliotecas numéricas; por isso pode passar da duração (≈ 8 s de CPU para ≈ 2,8 s de execução nos cenários reais).
- **`max_rss_mb`**: pico de memória residente do processo inteiro em MiB (`ru_maxrss`, bytes no macOS e KiB no Linux, normalizados); inclui bibliotecas carregadas e não é a memória só do lote.
- **`health_disk_free_gb`**: GB decimais livres no volume do projeto no momento da verificação.
- **`health_backend_latency_seconds`**: uma consulta ao SQLite local; não mede um servidor.
- O limiar de 1 GB é uma decisão operacional nova, não calibrada.
- O HTML do Evidently fica fora de lotes menores que 3.000 linhas; o mínimo de 20 registros por faixa é uma proteção conservadora, não uma garantia formal de anonimização. Revise qualquer HTML antes de compartilhá-lo.
- O `logs/pipeline.jsonl` anexado termina na etapa `report`: o evento `run_finished` só existe no JSONL local.
- A etapa `report` roda o Evidently de novo sobre o lote (≈ 1,5 s nos cenários reais).

## Demonstração (tarefa 3.4)

```bash
uv run --offline python -m credit_risk.main demo
```

Executa, pelo mesmo caminho do `run-batch`, os cinco lotes já existentes, todos com a mesma tag `demo_id` (horário UTC do início) e a tag `demo_role`. Não apaga execuções antigas: filtrar por `demo_id` isola a demonstração.

| `demo_role` | Lote | Papel | Resultado técnico esperado |
|---|---|---|---|
| `normal` | `data/simulation/control.csv` (M1) | operação normal | `succeeded`, exit 0 |
| `baixa_intensidade` | `data_drift_light.csv` (M2) | mudança pequena, sem drift detectado | `succeeded`, exit 0 |
| `data_drift` | `data_drift_strong.csv` (M3) | data drift detectado | `succeeded`, exit 0 |
| `concept_drift` | `concept_drift.csv` (M4) | degradação de desempenho, rótulos sintéticos | `succeeded`, exit 0 |
| `invalido` | `data/production/invalid.csv` | bloqueio da inferência | `rejected`, exit 3 |

Pré-requisitos: os quatro lotes simulados (`simulate --scenario all --seed 42`), o lote inválido (`make-invalid`), o modelo e a referência de treino. Se algum lote ou manifesto faltar, o comando termina com **exit 2 antes de criar qualquer execução**, listando os arquivos ausentes.

O comando sai com **0** quando cada lote tem o resultado técnico esperado e `observability_status=complete`, e com **1** quando algum diverge (a linha aparece com `confere = NÃO`). Os alertas não entram nesse critério: um WARNING de drift no M3 é o comportamento esperado. O resumo é lido **do backend do MLflow** depois das execuções e gravado em `reports/observability/demo_summary.csv` e `demo_summary.json` (não versionados).

### Resultado real (2026-12-25)

```text
Demonstração demo-20261225T213303Z (filtro no MLflow UI: tags.demo_id = 'demo-20261225T213303Z')
papel              lote               MLflow   exit alerta máx. C/W/I  drift                  ROC-AUC (Δ)        observ.  confere
normal             control            FINISHED    0 NONE        0/0/0  —                      0.7610 (+0.0023)   complete sim
baixa_intensidade  data_drift_light   FINISHED    0 INFO        0/0/13 —                      0.7714 (+0.0127)   complete sim
data_drift         data_drift_strong  FINISHED    0 WARNING     0/2/11 LIMIT_BAL;PAY_AMT1     0.7694 (+0.0107)   complete sim
concept_drift      concept_drift      FINISHED    0 WARNING     0/1/0  —                      0.7027 (-0.0560)   complete sim
invalido           invalid            FAILED      3 CRITICAL    1/0/0  —                      —                  complete sim
```

Exit 0. Os valores são os da 3.3 e estão fixados no teste com dados reais (`test_demo_on_real_batches`). O ROC-AUC do M4 usa rótulos sintéticos; o WARNING dele dispara com a seed 42, mas só em 5 de 20 seeds (tarefa 2.6).

**Interface servindo os dados.** Com o `mlflow ui` em `127.0.0.1` sobre o `mlruns/` do projeto, a API REST local do próprio servidor (`/api/2.0/mlflow/runs/search` com `tags.demo_id = '<id>'`) devolveu as 5 execuções: 4 `FINISHED` com 80 métricas e 1 `FAILED` (inválido) com 20, todas com `observability_status=complete`; o processo foi encerrado em seguida. O teste opcional `test_ui_serves_demo_runs_on_loopback` faz o mesmo com dados sintéticos (`CREDIT_RISK_UI_SMOKE=1`). Isso prova que a interface serve os registros, **não substitui a verificação visual**.

### Roteiro de verificação visual

1. Abrir a interface (comando da seção "Interface web") e acessar `http://127.0.0.1:5000`.
2. Experimento `credit-risk-ml-reliability`; na busca, `tags.demo_id = '<id impresso pelo demo>'`.
3. Em **Columns**, exibir as tags `demo_role`, `pipeline_status`, `alert_max_severity`, `observability_status` e as métricas `alerts_critical`, `alerts_warning`, `alerts_info`, `features_with_drift`, `max_psi`, `roc_auc`, `delta_roc_auc`.
4. Conferir: o inválido aparece como `FAILED` com `CRITICAL` e sem métricas de drift ou desempenho; o M3 com `features_with_drift = 2`; o M4 com `delta_roc_auc = -0,056` e `label_source = sintético`.
5. Selecionar as 5 execuções e usar **Compare**: comparar `alerts_*`, `max_psi`, `psi_LIMIT_BAL`, `psi_PAY_AMT1` e `roc_auc`.
6. Abrir os artefatos: no M3, `evidently/report.html` e `alerts.json`; no inválido, `validation_report.json` e `alerts.json`; em qualquer uma, `logs/pipeline.jsonl` (mesmo `run_id` em todas as linhas).
7. Com a aba Network das ferramentas do desenvolvedor aberta, confirmar que só há requisições para `127.0.0.1`.

Capturas de tela são evidência complementar; a evidência reproduzível é o comando `demo`, o resumo lido do backend e os testes. **Verificação visual confirmada por Marcelo** em 2027-01-01 sobre a reprodução final (`demo-20270101T111343Z`): as capturas revisadas estão em [docs/evidence/](evidence/README.md#capturas-dos-dashboards).

### Limitações (3.4)

- A demonstração reaproveita lotes simulados; não representa coortes temporais reais.
- Cada execução do `demo` cria 5 novas execuções no `mlruns/`; o `demo_id` separa as demonstrações, mas o banco cresce.
- A verificação visual da interface foi feita por Marcelo (2027-01-01); é revisão humana, não teste automatizado.

## Catálogo de métricas e tags (tarefa 3.5)

Todas as métricas e tags que o `run-batch` grava por execução, conferidas contra o backend do fluxo do zero (80 métricas num lote com rótulos, 20 no lote inválido). Limiar "2.4" e "2.6" são os congelados na Etapa 2 ([drift.md](drift.md)), sem recalibração; "3.3" é decisão operacional nova. Uma métrica só existe se a etapa que a produz rodou.

### Métricas

| Métrica | Unidade | Significado | Limiar (origem) | Ação recomendada |
|---|---|---|---|---|
| `rows_in`, `columns_in` | linhas, colunas | tamanho do lote lido (ingestão) | — | conferir com o manifesto se inesperado |
| `rows_validated` | linhas | linhas submetidas ao contrato | — | — |
| `rows_rejected` | linhas | linhas do lote rejeitado (`rows_in` com violação, 0 sem) | > 0 bloqueia a inferência (contrato, Etapa 1) | ver `validation_report.json` |
| `violated_rules` | regras | regras rígidas violadas | > 0 → `contract_violation` CRITICAL | corrigir a origem |
| `violation_count` | ocorrências | células que violaram alguma regra | — | idem |
| `rows_scored` | linhas | linhas com previsão | — | deve igualar `rows_in` |
| `predicted_default_rate` | fração (0–1) | proporção prevista como inadimplente no limiar do modelo | — | comparar entre lotes |
| `mean_score` | probabilidade (0–1) | score médio do lote | — | comparar entre lotes |
| `rows_reference`, `features_evaluated` | linhas, features | referência de treino usada e features comparadas (20) | — | — |
| `psi_<feature>` | adimensional | PSI da feature contra o treino | 0,10 e 0,25 (2.4) | ver `max_psi` |
| `drift_<feature>` | 0/1 | 1 se a feature tem drift pela regra combinada | KS+Holm (α = 0,05) e PSI ≥ 0,10 (2.4) | investigar a feature no HTML |
| `features_with_drift` | features | soma de `drift_<feature>` | ≥ 1 → `data_drift` | idem |
| `features_ks_reject` | features | KS rejeitado após Holm, com ou sem magnitude | — (sem PSI → INFO) | nenhuma isoladamente |
| `max_psi` | adimensional | maior PSI entre as features | ≥ 0,25 CRITICAL; ≥ 0,10 WARNING se com drift (2.4) | idem |
| `rows_labeled` | linhas | linhas com rótulo usadas no desempenho | — | — |
| `roc_auc` | 0–1 | ROC-AUC no lote | — | ver `delta_roc_auc` |
| `average_precision` | 0–1 | área sob a curva precisão-recall | — | comparar entre lotes |
| `precision`, `recall`, `f1` | 0–1 | no limiar do modelo | — | comparar entre lotes |
| `default_rate` | fração (0–1) | inadimplência observada nos rótulos | — | contexto para precisão/recall |
| `delta_roc_auc` | pontos de ROC-AUC | `roc_auc` − 0,7587 (avaliação) | ≤ −0,05 → `roc_auc_drop` WARNING (2.4) | confirmar com rótulos reais |
| `roc_auc_drop_indicator` | 0/1 | 1 se `delta_roc_auc` ≤ −0,05 | idem; sensível à seed (2.6: 5/20) | idem |
| `alerts_info`, `alerts_warning`, `alerts_critical` | alertas | contagem por severidade | — | ler `alerts.json` |
| `alert_max_level` | 0–3 | 0 nenhum, 1 INFO, 2 WARNING, 3 CRITICAL | — | ver matriz da 3.3 |
| `health_backend_latency_seconds` | segundos | uma consulta mínima ao SQLite | — | se alto, checar o disco |
| `health_artifacts_writable` | 0/1 | `mlruns/artifacts/` aceita gravação | 0 → CRITICAL (3.3) | corrigir permissões |
| `health_disk_free_gb` | GB (10⁹ bytes) | espaço livre no volume do projeto | < 1 → WARNING (3.3) | liberar espaço |
| `cpu_seconds` | segundos de CPU | CPU do processo desde o início (soma dos núcleos) | — | só comparação relativa |
| `max_rss_mb` | MiB | pico de memória residente do processo | — | só comparação relativa |
| `<etapa>_duration_seconds` | segundos | relógio de cada etapa (`ingestion`, `validation`, `inference`, `drift`, `performance`, `report`) | — | identificar a etapa lenta |
| `total_duration_seconds` | segundos | relógio da execução inteira | — | — |
| `artifacts_logged` | arquivos | artefatos anexados pela etapa `report` | — | 9 com drift e HTML; 5 no inválido |

### Tags

| Tag | Valores | Significado |
|---|---|---|
| `kind` | `batch`, `smoke` | execução de lote ou de verificação (`tracking-check`) |
| `batch_id`, `batch_name`, `batch_sha256` | texto | identidade do lote (`<nome>-<sha12>`) |
| `scenario`, `period`, `label_source` | do manifesto | cenário, período simulado e origem dos rótulos (`sintético` no M4) |
| `model_sha256` | hash | modelo efetivamente usado |
| `pipeline_status` | `succeeded`, `rejected`, `failed` | status técnico do pipeline (não é severidade) |
| `failure_stage`, `error_class` | etapa, classe | onde e qual erro (só a classe, sem mensagem) |
| `stage_<etapa>_status` | `succeeded`, `failed`, `skipped`, `not_run` | status de cada etapa |
| `alert_max_severity` | `NONE`, `INFO`, `WARNING`, `CRITICAL` | maior severidade de alerta |
| `performance_status`, `performance_unavailable` | `available`, `partial`, `unavailable`; nomes | desempenho calculado ou omitido |
| `evidently_html` | `logged`, `skipped` | HTML anexado ou não (regra de 3.000 linhas) |
| `observability_status` | `complete` ou ausente | registro completo; ausente = incompleto (`partial` no JSONL) |
| `demo_id`, `demo_role` | texto | só nas execuções do `demo` |

## Limitações do monitoramento local (consolidadas)

- **Não é produção.** Processo único, sob demanda, numa máquina; sem agendamento, rotação de logs, retenção, autenticação nem alta disponibilidade. SQLite atende um usuário por vez.
- **Lotes simulados.** M1–M4 são derivados da partição de produção com mecanismos congelados na Etapa 2; não representam coortes temporais reais. O M4 usa rótulos sintéticos: o alerta de desempenho dele não mede desempenho real, e o indicador de ROC-AUC dispara só em 5 de 20 seeds (2.6).
- **Limiares.** Os de drift e ROC-AUC vêm da Etapa 2 e não foram recalibrados; `roc_auc_drop` não tem nível CRITICAL. O de disco (1 GB) é decisão operacional nova, não calibrada.
- **Recursos e durações** dependem da máquina, variam entre execuções e não indicam latência de produção (ver limitações da 3.3).
- **Telemetria.** Desligada pelo pacote (`DO_NOT_TRACK`, `MLFLOW_DISABLE_TELEMETRY`) e pelos comandos documentados da interface; isso não substitui controle de rede do sistema.
- **Privacidade.** Artefatos só com agregados; o HTML do Evidently só em lotes ≥ 3.000 linhas, proteção conservadora e não garantia formal. O HTML traz os extremos de cada feature numérica e histogramas com células pequenas ([docs/governance.md](governance.md#riscos-identificados-nos-artefatos-existentes)), por isso não é publicado. A interface mostra o caminho absoluto dos artefatos; revisar antes de compartilhar capturas.
- **Registro incompleto.** Se o MLflow falha no meio, a execução pode ficar parcial ou `RUNNING`; o JSONL local é a fonte de verdade e o comando sai com 5.
- **Verificação visual** da interface e legibilidade da tabela do Evidently: confirmadas por Marcelo (2027-01-01), por revisão humana; não são cobertas por teste automatizado.
