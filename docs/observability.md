# Observabilidade

Etapa 3. Este documento cresce a cada tarefa; por enquanto cobre só a configuração do tracking (tarefa 3.1). A instrumentação do pipeline, as métricas e os alertas ainda não existem.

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
