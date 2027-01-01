# credit-risk-ml-reliability

Tech Challenge FIAP MLET — Fase 4. Sustentação de um modelo de risco de crédito: bloquear ingestão inválida (contratos de dados), detectar data drift e concept drift, observar o pipeline (logs e MLflow local) e documentar governança (LGPD) e causalidade.

> **Estado:** Etapas 0 (fundação), 1 (baseline e contratos) e 2 (drift) implementadas; CI Quality Gate ativo. Etapa 2: 2.1 (lotes simulados e controle), 2.2 (data drift em duas features) 2.3 (concept drift com rótulos sintéticos) 2.4 (PSI/KS e métricas do modelo congelado), 2.5 (relatórios Evidently) e 2.6 (sensibilidade à seed e fechamento) implementadas. R2 — Detecção de Drift implementado, aguardando revisão. R1 — Validação de Dados implementado, aguardando revisão; nenhum critério marcado como verificado. Etapa 3 (observabilidade) implementada: tarefas 3.1 (tracking MLflow local), 3.2 (execução instrumentada por lote), 3.3 (métricas, alertas e artefatos), 3.4 (demonstração) e 3.5 (guia operacional e fechamento). R3 — Observabilidade e Logs implementado, aguardando revisão (verificação visual da interface pendente). Etapa 4 (governança e causalidade) implementada: tarefas 4.1 (inventário e risco de identificação), 4.2 (privacidade, base legal hipotética, retenção e acesso), 4.3 (disparidades por grupo), 4.4 (análise causal) e 4.5 (consolidação) implementadas. R4 — Governança implementado, aguardando revisão (paráfrases legais pendentes de revisão). Evidências consolidadas neste README e em `docs/`.

## Pré-requisitos

- Python 3.12 (`requires-python = ">=3.12,<3.13"`)
- [uv](https://docs.astral.sh/uv/)

## Setup

Passo **online** (uma única vez; instala exatamente as versões do `uv.lock`):

```bash
uv sync --locked --python 3.12
```

Passos **offline** (após o setup; validados em 2026-12-21, macOS x86_64):

```bash
uv run --offline pytest
uv run --offline ruff check .
uv lock --offline --check
uv sync --offline --locked --dry-run
```

Versões principais fixadas em `uv.lock` (143 pacotes): Python 3.12.2, pandas 2.3.3, numpy 2.5.5, scikit-learn 1.10.0, pandera 0.37.1, evidently 0.7.23, scipy 1.18.1, mlflow 3.19.0, xlrd 2.0.2, pytest 9.2.0, ruff 0.17.8.

> pandas está restrito a `<3`: evidently 0.7.23 importa uma API interna removida no pandas 3 (`ImportError: infer_dtype_from_object`).

Sem o dataset em `data/raw/` (ex.: clone novo), os testes que dependem do arquivo real são pulados com o motivo indicado e os demais passam. Validado na reprodução final (2027-01-01) em cópia limpa dos arquivos versionados, com ambiente recriado do `uv.lock`: 517 passed, 25 skipped (dataset ausente e testes opcionais da interface). Com o dataset: 540 passed, 2 skipped (testes opcionais da interface, que passam com `CREDIT_RISK_UI_SMOKE=1`). Os 10 warnings da suíte são avisos de depreciação de dependências (Evidently e Litestar), não do código do projeto.

## Reprodução final (Etapas 1 a 4)

Executada em 2027-01-01 numa cópia isolada só com os 97 arquivos versionados (`build/e2e-final/`), ambiente virtual novo criado offline do `uv.lock` e apenas o dataset bruto, sem reutilizar nenhum artefato gerado. Os 18 comandos terminaram com o código de saída esperado:

| # | Comando (`uv run --offline python -m credit_risk.main …`) | Exit |
|---|---|---:|
| 1 | `eda --input "data/raw/default of credit card clients.xls"` | 0 |
| 2 | `prepare --input "data/raw/default of credit card clients.xls" --seed 42` | 0 |
| 3 | `validate --input data/reference/train.csv --contract training` | 0 |
| 4 | `train --data-dir data --output-dir artifacts/model --seed 42` | 0 |
| 5 | `make-invalid --input data/production/production.csv --output data/production/invalid.csv --seed 42` | 0 |
| 6 | `predict --input data/production/invalid.csv --model-dir artifacts/model` | 3 (bloqueado, sem predições) |
| 7 | `predict --input data/production/production.csv --model-dir artifacts/model` | 0 |
| 8 | `simulate --scenario all --seed 42` | 0 |
| 9 | `monitor --output-dir reports/drift` | 0 |
| 10 | `report --output-dir reports/drift` | 0 |
| 11 | `sensitivity --seeds 20` | 0 |
| 12 | `tracking-check` | 0 |
| 13 | `run-batch --scenario control` | 0 |
| 14 | `run-batch --input data/production/invalid.csv` | 3 (rejeitado) |
| 15 | `demo` | 0 |
| 16 | `privacy-risk` | 0 |
| 17 | `fairness` | 0 |
| 18 | `causal` | 0 |

Comparação com os artefatos do repositório local (modelo, partições, lotes, predições e relatórios de EDA, drift, sensibilidade e governança, 49 arquivos):

- **43 idênticos byte a byte**, incluindo `baseline.joblib`, todas as partições e lotes, as predições e os relatórios de governança.
- **2 diferem só em `created_at`** (`artifacts/model/metadata.json` e `data/split_manifest.json`), o horário da execução.
- **4 HTML do Evidently idênticos após substituir os 42 identificadores aleatórios** que a biblioteca gera em cada relatório (mesmo tamanho, mesma ordem).
- **Resumo do `demo`** igual ao da tarefa 3.4 nos 90 campos comparados (exceto `run_id`).

Quality Gate na cópia: `uv lock --offline --check` e `uv sync --offline --locked --dry-run` sem alterações, `ruff check` e `ruff format --check` sem apontamentos, `pytest -rs` com 540 passed e 2 skipped; os testes da interface com `CREDIT_RISK_UI_SMOKE=1` passaram (10), sem processo do MLflow restante.

## Fluxo completo (Etapa 1)

Executado do zero em diretório isolado em 2026-12-21; os arquivos gerados tiveram os mesmos SHA-256 documentados em [docs/dataset.md](docs/dataset.md) e [docs/contracts.md](docs/contracts.md), e as mesmas métricas de [docs/model.md](docs/model.md).

| # | Comando (`uv run --offline python -m credit_risk.main …`) | Exit | Resultado |
|---|---|---:|---|
| 1 | `eda --input "data/raw/default of credit card clients.xls"` | 0 | resumo agregado em `reports/eda/` |
| 2 | `prepare --input "data/raw/default of credit card clients.xls" --seed 42` | 0 | 17.996 / 6.003 / 6.001 linhas + manifesto |
| 3 | `validate --input data/reference/train.csv --contract training` | 0 | VÁLIDO |
| 4 | `train --data-dir data --output-dir artifacts/model --seed 42` | 0 | avaliação ROC-AUC 0,7587 |
| 5 | `make-invalid --input data/production/production.csv --output data/production/invalid.csv --seed 42` | 0 | 200 linhas, 5 tipos de violação |
| 6 | `predict --input data/production/invalid.csv --model-dir artifacts/model` | **3** | inferência bloqueada, nenhuma predição gravada |
| 7 | `predict --input data/production/production.csv --model-dir artifacts/model` | 0 | 6.001 predições em `data/predictions/` |

## Fluxo completo (Etapa 2)

Executado do zero em diretório isolado em 2026-12-22, a partir do dataset bruto (`eda` não é necessário): o modelo e os 31 arquivos de lotes e relatórios (exceto HTML) ficaram idênticos byte a byte aos do repositório, e os 4 HTMLs, idênticos com os identificadores gerados pelo Evidently normalizados.

| # | Comando (`uv run --offline python -m credit_risk.main …`) | Exit | Resultado |
|---|---|---:|---|
| 1 | `prepare --input "data/raw/default of credit card clients.xls" --seed 42` | 0 | partições e manifesto |
| 2 | `train --data-dir data --output-dir artifacts/model --seed 42` | 0 | baseline congelado |
| 3 | `simulate --scenario all --seed 42` | 0 | lotes M1–M4 em `data/simulation/` |
| 4 | `monitor --output-dir reports/drift` | 0 | M3: drift em `LIMIT_BAL` e `PAY_AMT1`; M4: ROC-AUC 0,7027 sem drift em X |
| 5 | `report --output-dir reports/drift` | 0 | 4 HTMLs Evidently |
| 6 | `sensitivity --seeds 20` | 0 | M1 0/20 falsos alarmes; M3 20/20 detecções; M4 queda pareada em 20/20 |

Exit codes da CLI: 0 sucesso, 2 erro de entrada, 3 violação de contrato, 4 erro de integridade/metadados/carga do modelo.

## Fluxo completo (Etapa 3)

Executado do zero em 2026-12-25 numa cópia isolada do projeto (`build/e2e-etapa3/`, ambiente próprio criado offline do `uv.lock`, tracking em `mlruns/` da própria cópia), a partir do dataset bruto: modelo, lotes M1–M4 e lote inválido idênticos byte a byte aos do repositório, e a tabela do `demo` igual à da 3.4 em todos os 90 campos comparados (exceto `run_id`).

| # | Comando (`uv run --offline python -m credit_risk.main …`) | Exit | Resultado |
|---|---|---:|---|
| 1 | `prepare --input "data/raw/default of credit card clients.xls" --seed 42` | 0 | partições e manifesto |
| 2 | `train --data-dir data --output-dir artifacts/model --seed 42` | 0 | baseline congelado |
| 3 | `simulate --scenario all --seed 42` | 0 | lotes M1–M4 |
| 4 | `make-invalid --input data/production/production.csv --output data/production/invalid.csv --seed 42` | 0 | lote inválido |
| 5 | `tracking-check` | 0 | execução de verificação `FINISHED` |
| 6 | `run-batch --scenario control` | 0 | M1 `FINISHED`, sem alertas, `observability_status=complete` |
| 7 | `demo` | 0 | M1 NONE, M2 INFO, M3 WARNING (`LIMIT_BAL`, `PAY_AMT1`), M4 WARNING (−0,0560, sintético), inválido `FAILED` CRITICAL com exit 3; todos conferem |

Exit codes adicionais: 5 no `run-batch` (pipeline concluído, tracking incompleto) e 1 no `demo` (algum lote diverge do esperado).

## Fluxo completo (Etapa 4)

Executado do zero em 2026-12-26 numa cópia isolada do projeto (`build/e2e-etapa4/`, ambiente offline do `uv.lock`), a partir do dataset bruto: modelo, partições e os três relatórios de governança idênticos byte a byte aos do repositório.

| # | Comando (`uv run --offline python -m credit_risk.main …`) | Exit | Resultado |
|---|---|---:|---|
| 1 | `prepare --input "data/raw/default of credit card clients.xls" --seed 42` | 0 | partições e manifesto |
| 2 | `train --data-dir data --output-dir artifacts/model --seed 42` | 0 | baseline congelado |
| 3 | `privacy-risk` | 0 | unicidade Q1 0,85%, Q2 17,10%, Q3 0,08% |
| 4 | `fairness` | 0 | métricas por grupo com IC; `EDUCATION` com a maior disparidade |
| 5 | `causal` | 0 | placebo e controle negativo 0; Δ escore +0,0047 com δ = 0,30 |

## Integração contínua (Quality Gate)

Workflow `.github/workflows/ci.yml`, job **Quality Gate**, executado em Pull Requests para `dev` e `main` e em pushes nessas branches:

1. Checkout sem persistir credenciais; uv 0.12.13 e Python 3.12 via `astral-sh/setup-uv`.
2. `uv lock --check`: falha se o `uv.lock` estiver desatualizado, sem modificá-lo.
3. `uv sync --locked`: instala exatamente as versões do lockfile.
4. `ruff check .` e `ruff format --check src tests`.
5. `pytest -rs`: sem o dataset real, os testes que dependem dele são pulados e o motivo ("dataset bruto ausente em data/raw") aparece no log.

Permissões somente leitura (`contents: read`); actions fixadas por SHA de commit com comentário da versão; nenhum download de dados, segredo, upload de artefato, publicação de modelo ou deploy. Essas salvaguardas são verificadas por `tests/unit/test_ci_workflow.py`.

## Estrutura

```text
src/credit_risk/       código do pacote (data/: carga, EDA, separação, gravação; validation/: contratos; modeling/: treino, métricas e predição; simulation/: lote inválido e cenários simulados; monitoring/: testes de drift e métricas por cenário; main.py: CLI)
tests/unit/            testes unitários com dados sintéticos
tests/integration/     CLI e verificações no dataset real (pulados sem o arquivo)
.github/workflows/     CI (Quality Gate)
docs/                  documentação complementar (dataset.md, contracts.md, model.md, drift.md)
data/, artifacts/, reports/, logs/, mlruns/   saídas locais, fora do versionamento
```

## Dataset

UCI Default of Credit Card Clients (id 350), licença CC BY 4.0. Dados brutos não versionados: baixar em https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients e colocar o zip e o `.xls` extraído em `data/raw/`. Origem, SHA-256, medições e dicionário em [docs/dataset.md](docs/dataset.md).

Verificar o arquivo local (hash, 30.000 × 25, alvo binário):

```bash
uv run --offline pytest tests/integration/test_raw_dataset.py
```

EDA agregada (esquema, qualidade, alvo, códigos não documentados, numéricas). Exit code 0 em sucesso; 2 se o arquivo não existir ou o layout divergir:

```bash
uv run --offline python -m credit_risk.main eda --input "data/raw/default of credit card clients.xls"
```

Saída em `reports/eda/eda_summary.json` (não versionado). Principais achados em [docs/dataset.md](docs/dataset.md#resultados-da-eda-2026-12-21).

Separação treino/avaliação/produção 60/20/20, estratificada pelo alvo, `seed = 42`, sem dividir linhas com features repetidas entre partições (nenhuma linha removida). Contagens, regras contra vazamento e limites dos dados em [docs/dataset.md](docs/dataset.md#estratégia-de-separação-tarefa-06). Verificar:

```bash
uv run --offline pytest tests/integration/test_split_real.py
```

Gravar os conjuntos em `data/reference/`, `data/evaluation/` e `data/production/` (CSV, não versionados) com manifesto em `data/split_manifest.json`. Mesma seed gera arquivos idênticos; exit code 2 sem gravar nada em erro de entrada:

```bash
uv run --offline python -m credit_risk.main prepare --input "data/raw/default of credit card clients.xls" --seed 42
```

## Contratos de dados

Contratos Pandera `training` (alvo obrigatório) e `inference` (alvo opcional) com 12 regras rígidas: colunas obrigatórias e sem extras, tipo `int64` sem coerção, sem nulos, lote não vazio, `ID` único, `LIMIT_BAL` e `AGE` > 0 e domínios de `SEX`, `EDUCATION`, `MARRIAGE`, `PAY_*` e alvo. Códigos não documentados da EDA são preservados; não há limites derivados da faixa observada, para que dados válidos com drift passem. O lote é aceito ou rejeitado inteiro, com relatório agregado sem valores nem IDs. Detalhes e evidências em [docs/contracts.md](docs/contracts.md).

```bash
uv run --offline python -m credit_risk.main validate --input data/reference/train.csv --contract training
```

Exit code 0 = válido, 3 = violação de contrato, 2 = erro de entrada.

## Baseline

Regressão logística congelada (scikit-learn), com one-hot nas categorias fixas do contrato e padronização das numéricas. `SEX`, `MARRIAGE` e `AGE` ficam fora do modelo, mas permanecem nos dados para auditoria. Treino e avaliação passam pelo contrato antes do ajuste (exit 3 sem treinar se inválidos). Ajuste somente no treino; threshold 0,5. Ficha completa em [docs/model.md](docs/model.md).

```bash
uv run --offline python -m credit_risk.main train --data-dir data --output-dir artifacts/model --seed 42
```

Avaliação (6.003 linhas, seed 42): ROC-AUC 0,7587, average precision 0,5219, precision 0,6714, recall 0,3572, F1 0,4663. O modelo (`artifacts/model/`, não versionado) só é carregado se o SHA-256 conferir com os metadados.

## Bloqueio da inferência

Gerar o lote inválido de demonstração (200 linhas da produção, seed 42, 5 tipos de violação; manifesto ao lado) e tentar prever com ele (requer o modelo treinado acima):

```bash
uv run --offline python -m credit_risk.main make-invalid --input data/production/production.csv --output data/production/invalid.csv --seed 42
uv run --offline python -m credit_risk.main predict --input data/production/invalid.csv --model-dir artifacts/model
```

O `predict` valida o lote **antes** de carregar o modelo: o lote inválido termina com exit 3, relatório agregado e nenhum arquivo de predições (testes com mocks comprovam que o modelo não é carregado nem chamado). Com `data/production/production.csv` o resultado é exit 0 e `data/predictions/production_predictions.csv` (`ID`, `score`, `prediction`; não versionado). Detalhes em [docs/contracts.md](docs/contracts.md#bloqueio-da-inferência-tarefa-14).

## Simulação de lotes (Etapa 2)

Períodos simulados a partir do holdout de produção (não são coortes temporais reais), 3.000 linhas cada, seed 42 (requer `prepare` executado antes). M1–M3 não alteram nenhum valor de feature, `ID` ou rótulo; M4 mantém a X do controle e usa rótulos **sintéticos**:

| Cenário | Período | Construção | Rótulos |
|---|---|---|---|
| `control` | M1 | amostra aleatória simples sem reposição | observados |
| `data_drift_light` | M2 | amostra ponderada sem reposição, `w = exp(−1 · r)` | observados |
| `data_drift_strong` | M3 | amostra ponderada sem reposição, `w = exp(−3 · r)` | observados |
| `concept_drift` | M4 | X do M1; no segmento `BILL_AMT1/LIMIT_BAL ≥ 0,8` e `PAY_0 ≤ 0`, rótulo 0 → 1 com p = 0,3 | sintéticos |

`r` é o percentil médio de `LIMIT_BAL` e `PAY_AMT1` na produção; os pesos não usam o alvo. A simulação muda a composição da população, P(X), sem intervir diretamente em P(Y|X).

```bash
uv run --offline python -m credit_risk.main simulate --scenario control --seed 42 \
  --input data/production/production.csv --output-dir data/simulation
uv run --offline python -m credit_risk.main simulate --scenario data_drift_light --seed 42
uv run --offline python -m credit_risk.main simulate --scenario data_drift_strong --seed 42
uv run --offline python -m credit_risk.main simulate --scenario concept_drift --seed 42
```

Mediana de `LIMIT_BAL` / `PAY_AMT1` (descritivo, não é teste de drift): produção 140.000 / 2.031; M1 140.000 / 2.008; M2 120.000 / 1.989; M3 90.000 / 1.568. A taxa de inadimplência observada sobe com a mudança de composição (22,17% → 23,37% → 25,60%), o que não é, sozinho, evidência de concept drift. Features correlacionadas (`PAY_AMT2`, `BILL_AMT*`) também se deslocam, e há IDs em comum entre cenários (nenhum em treino ou avaliação).

No M4, 171 dos 487 negativos do segmento (582 linhas) viraram 1, levando a inadimplência do segmento de 16,32% para 45,70% e a total para 27,87%; fora do segmento nada muda. A taxa total parecida com a do M3 mostra que ela, sozinha, não separa data drift de concept drift. Os rótulos do M4 não são observações reais.

A entrada precisa ter o mesmo SHA-256 da produção registrada em `data/split_manifest.json` (senão exit 2, nada gravado); destinos dentro de `data/raw`, `reference`, `evaluation` ou `production` são recusados (exit 2); origem fora do contrato termina com exit 3. Saída em `data/simulation/<cenário>.csv` e `<cenário>_manifest.json` (não versionados), com contratos `training` e `inference` válidos; SHA-256 dos CSVs: controle `a5a84be7…62c8`, M2 `f4dcd7dd…94ba`, M3 `08e1981f…4e48`, M4 `6c645e35…24e3`. Os manifestos registram drift como "não avaliado" até os testes estatísticos (tarefa 2.4). Detalhes e limitações em [docs/drift.md](docs/drift.md).

## Drift e monitoramento

Testes de drift de cada cenário contra a referência de treino e métricas do modelo congelado (requer `train` e os quatro `simulate`):

```bash
uv run --offline python -m credit_risk.main monitor --output-dir reports/drift
```

Parâmetros fixados antes da execução: PSI com 10 faixas pelos decis da referência (categóricas: domínio do contrato) e ε = 1e-4; KS bilateral nas 13 numéricas com correção de Holm (α = 0,05). Uma feature numérica só conta como drift com KS significativo **e** PSI ≥ 0,10; categórica, com PSI ≥ 0,10.

| Cenário | Features com drift | ROC-AUC (Δ vs avaliação 0,7587) | Recall | Inadimplência no segmento do choque |
|---|---|---:|---:|---:|
| M1 controle | nenhuma | 0,7610 (+0,0023) | 0,3519 | 16,32% |
| M2 leve | nenhuma (KS rejeita nas 13, PSI < 0,03) | 0,7714 (+0,0127) | 0,3524 | 18,36% |
| M3 forte | `LIMIT_BAL` (PSI 0,117), `PAY_AMT1` (0,142) | 0,7694 (+0,0107) | 0,3724 | 17,35% |
| M4 concept drift (rótulos sintéticos) | nenhuma | **0,7027 (−0,0560)** | 0,2799 | 45,70% |

O M3 tem data drift nas duas features alteradas sem queda de desempenho; o M4 não tem drift em X, mas aciona o indicador de queda de ROC-AUC (≥ 0,05) com a seed 42, com o mesmo score médio do controle no segmento (0,14). Saídas em `reports/drift/` (não versionado): estatísticas por feature, métricas por cenário, resumo e configuração; reproduzidas do zero byte a byte. Exit 2 para lote divergente do manifesto ou referência ausente, 3 para lote fora do contrato, 4 para problema no modelo. Detalhes e limitações em [docs/drift.md](docs/drift.md#monitoramento-testes-de-drift-e-modelo-congelado-tarefa-24).

### Relatórios Evidently (HTML)

```bash
uv run --offline python -m credit_risk.main report --output-dir reports/drift
```

Um HTML autocontido por cenário (`reports/drift/<cenário>/evidently.html`), mais o snapshot JSON e a tabela por feature, comparando o lote com a referência de treino nas 20 features do modelo, com PSI e limite 0,10. O Evidently aponta `LIMIT_BAL` (PSI 0,111) no M3 e nada nos demais cenários. Ele **não** aponta `PAY_AMT1` (PSI 0,016 contra 0,142 na tarefa 2.4) porque, nas numéricas, usa faixas de largura igual, pouco sensíveis a distribuições muito assimétricas; a decisão de drift continua sendo a regra da tarefa 2.4. JSON e CSV são reproduzíveis byte a byte; o HTML varia só nos identificadores internos gerados pelo Evidently. Telemetria desligada (`DO_NOT_TRACK=1`) e verificada por teste. Detalhes em [docs/drift.md](docs/drift.md#relatórios-evidently-tarefa-25).

### Sensibilidade à seed

```bash
uv run --offline python -m credit_risk.main sensitivity --seeds 20
```

Os quatro cenários regenerados em memória com as seeds 1 a 20, com todos os parâmetros congelados. M1: nenhuma feature com drift em 20 seeds. M2: nenhuma detecção. M3: `LIMIT_BAL` e `PAY_AMT1` detectadas em 20 de 20, sem outras features. M4: nenhum drift em X; o ROC-AUC fica abaixo do M1 da mesma seed em todas as 20 (queda mediana de 0,051), mas o indicador fixo de 0,05 contra a avaliação só dispara em 5 de 20: **o resultado da seed 42 é mais favorável do que o típico**. Saídas em `reports/drift/sensitivity/`; detalhes e limitações consolidadas em [docs/drift.md](docs/drift.md#sensibilidade-à-seed-tarefa-26).

## Observabilidade com MLflow (Etapa 3)

Tracking **somente local**: SQLite em `mlruns/mlflow.db`, artefatos em `mlruns/artifacts/` (não versionados), telemetria do MLflow e do Evidently desligada pelo pacote. URIs fora do projeto, inclusive em `MLFLOW_TRACKING_URI`, são recusados com exit 2.

```bash
uv run --offline python -m credit_risk.main tracking-check
```

Grava e relê uma execução de verificação (tag `kind=smoke`, parâmetro, métrica e artefato JSON). Interface web só em loopback:

```bash
MLFLOW_DISABLE_TELEMETRY=true DO_NOT_TRACK=1 uv run --offline mlflow ui \
  --backend-store-uri sqlite:///mlruns/mlflow.db --default-artifact-root ./mlruns/artifacts \
  --host 127.0.0.1 --port 5000
```

Execução instrumentada de um lote (ingestão, validação, inferência, drift e desempenho), com uma execução no MLflow por lote e log JSONL em `logs/pipeline.jsonl`, correlacionados por `batch_id` e `run_id`:

```bash
uv run --offline python -m credit_risk.main run-batch --scenario control                # exit 0
uv run --offline python -m credit_risk.main run-batch --input data/production/invalid.csv # exit 3
```

Cada etapa registra duração, volume e status; na falha, a execução fica `FAILED` com a etapa e a classe do erro, e as etapas seguintes ficam sem métricas. Exit 2 entrada, 3 contrato, 4 modelo, 5 tracking incompleto.

Cada execução também registra alertas INFO/WARNING/CRITICAL (critérios congelados da Etapa 2), indicadores de drift por feature, métricas de desempenho só quando calculáveis, saúde operacional local (backend, armazenamento, disco, CPU, memória) e artefatos (resumo, alertas, validação, drift, Evidently HTML/JSON, log da execução). Os alertas não mudam o código de saída. Resultados reais (seed 42): M1 sem alertas; M2 INFO (13 KS sem magnitude); M3 WARNING (drift em `LIMIT_BAL` e `PAY_AMT1`); M4 WARNING (queda de ROC-AUC com rótulos sintéticos); lote inválido CRITICAL (exit 3). Matriz, métricas, artefatos, privacidade e limitações em [docs/observability.md](docs/observability.md#métricas-alertas-e-artefatos-tarefa-33). Demonstração com os lotes normal (M1), de baixa intensidade (M2), com data drift (M3), com concept drift (M4) e inválido, agrupados pela tag `demo_id` e com resumo lido do backend (exit 0 se cada lote tem o resultado técnico esperado):

```bash
uv run --offline python -m credit_risk.main demo
```

Roteiro de verificação visual na interface e resultado real em [docs/observability.md](docs/observability.md#demonstração-tarefa-34). Catálogo de todas as métricas e tags (unidade, significado, limiar e ação) e limitações consolidadas no mesmo documento.

**Guia operacional:** [docs/operations.md](docs/operations.md), com preparação, execução, interface, filtros para comparar execuções, ação por código de saída e por alerta, saúde local, limpeza e Quality Gate local. O teste `tests/unit/test_docs_commands.py` confere que todo comando `credit_risk.main` documentado no README, em `docs/observability.md` e em `docs/operations.md` é aceito pela CLI.

## Governança (LGPD) e causalidade

Fonte consolidada do R4; detalhes, evidências e limitações em [docs/governance.md](docs/governance.md) e [docs/causal-analysis.md](docs/causal-analysis.md). **Não é parecer jurídico nem afirmação de conformidade**: as medidas para o cenário hipotético são propostas de governança, sujeitas a revisão humana.

### Finalidade e contextos

- **Atividade acadêmica (este repositório):** dataset público UCI 350 (Taiwan, 2005, CC BY 4.0) usado para demonstrar validação, drift, observabilidade e governança. Não há decisão sobre pessoas. A origem estrangeira e a disponibilidade pública **não** são tratadas como anonimização nem como exclusão automática da LGPD.
- **Cenário hipotético de uma fintech brasileira:** o mesmo pipeline apoiando decisão de crédito, usado para discutir base legal, direitos, retenção e vieses.

Finalidade do tratamento: estimar o risco de inadimplência no mês seguinte e sustentar o modelo. Nenhum outro uso.

### Inventário, dados pessoais e minimização

| Colunas | Categoria | No modelo | Tratamento |
|---|---|---|---|
| `ID` | identificador | não | só controle de duplicidade e vínculo da previsão; nunca em logs, MLflow ou relatórios (testado) |
| `SEX`, `AGE`, `MARRIAGE` | atributos com risco de discriminação | **não** | mantidos nos dados só para auditoria por grupo |
| `EDUCATION` | atributo com risco de discriminação | **sim** | preditor; disparidade avaliada abaixo |
| `LIMIT_BAL`, `BILL_AMT*`, `PAY_AMT*`, `PAY_*` | financeiros e comportamentais | sim | preditores; só agregados nas saídas |
| `default` | alvo | alvo | treino, avaliação e desempenho |
| `score`, `prediction` | dado inferido | — | só em `data/predictions/`, junto com o `ID` |

Destinos com **dado individual**, todos locais e fora do Git: `data/raw/`, partições, lotes simulados e inválido, e arquivos de predição. Todo o resto (manifestos, modelo, `mlruns/`, `logs/`, `reports/`) é agregado. Risco de identificação medido, só com agregados:

```bash
uv run --offline python -m credit_risk.main privacy-risk
```

| Quase-identificadores | Registros únicos no dataset (30.000) | Num lote de 3.000 |
|---|---:|---:|
| Q1: `SEX`, `EDUCATION`, `MARRIAGE`, `AGE` | 0,85% | 5,53% |
| Q2: Q1 + `LIMIT_BAL` | **17,10%** | **62,57%** |
| Q3: Q1 com faixas de idade | 0,08% | 0,73% |

Os indicadores não comprovam anonimização nem são probabilidades de reidentificação; mostram que os dados **não** devem ser tratados como anonimizados. Risco registrado: a EDA da Etapa 1 publica mínimo, máximo e células pequenas (até 1 registro); preservada, com a regra de supressão adotada para as saídas novas.

### Base legal hipotética, direitos, retenção e acesso

Referências conferidas no texto oficial do [Planalto (LGPD)](https://www.planalto.gov.br/ccivil_03/_ato2015-2018/2018/lei/l13709.htm) e da [Lei 12.414/2011](https://www.planalto.gov.br/ccivil_03/_ato2011-2014/2011/lei/l12414.htm):

- **Base legal candidata (fintech hipotética):** proteção do crédito, LGPD art. 7º, X. Acadêmico: art. 4º, II, b, com os arts. 7º e 11 aplicáveis; o enquadramento não é decidido aqui.
- **Princípios (art. 6º):** cada um ligado a um controle e a um teste, inclusive **não discriminação** (IX); as lacunas ficam explícitas (sem explicação individual, sem canal do titular).
- **Dados sensíveis (art. 5º, II):** sexo, idade e estado civil não estão na lista, mas são tratados como atributos protegidos. **Lei 12.414, art. 7º-A:** veda sexo na nota de crédito, se o tratamento estiver no âmbito dessa lei; o modelo já exclui `SEX`.
- **Direitos e revisão (arts. 18 e 20):** o escore apoia, não decide sozinho; revisão humana com os dados, o `model_sha256` e o `batch_id`; critérios principais explicáveis pelo modelo linear.
- **Retenção e descarte (arts. 15 e 16):** por destino, com gatilhos de término e prazo definido pelo controlador conforme a obrigação aplicável. No contexto acadêmico, os dados locais são eliminados após a avaliação.
- **Acesso e segurança (arts. 37 e 46):** perfis propostos (ciência de dados, operação, auditoria de vieses com acesso exclusivo à cópia demográfica, encarregado); JSONL e MLflow como registro parcial das operações.

**Privacy by Design e by Default** (padrões efetivos e testados): nada de dados, modelos, tracking ou logs no Git; tracking só local, com URI remota recusada; telemetria desligada; atributos demográficos fora do modelo; lote inválido bloqueado antes do modelo; logs e artefatos só agregados; HTML do Evidently só em lotes de 3.000 linhas ou mais; grupos com menos de 100 registros suprimidos. As 15 referências a testes de [docs/governance.md](docs/governance.md) são conferidas por `tests/unit/test_governance_evidence.py`.

### Vieses

```bash
uv run --offline python -m credit_risk.main fairness
```

Modelo e limiar congelados na partição de avaliação (6.003 linhas); intervalos de 95% por bootstrap (1.000); grupos com menos de 100 registros suprimidos; métricas sem denominador suficiente ficam vazias.

| Atributo (no modelo?) | Comparação | Positivos previstos | FPR | Leitura |
|---|---|---|---|---|
| `SEX` (não) | 1 − 2 | +0,015 [−0,002; 0,031] | +0,001 [−0,011; 0,014] | sem disparidade detectada |
| `MARRIAGE` (não) | 1 − 2 | +0,011 [−0,006; 0,028] | 2 − 1: +0,004 [−0,008; 0,017] | sem disparidade detectada; calibração difere |
| `AGE` (não) | 21–29 − 30–39 | +0,045 [0,026; 0,064] | +0,026 [0,010; 0,040] | disparidade via proxies |
| `EDUCATION` (**sim**) | ensino médio − pós-graduação | +0,082 [0,058; 0,104] | +0,050 [0,029; 0,068] | maior disparidade |

Excluir um atributo **não elimina a disparidade** (`AGE`). Diferenças entre grupos não provam discriminação nem sua ausência. Mitigações documentadas e **não aplicadas**, cada uma com custo: revisão humana perto do limiar, monitoramento por grupo a cada lote, retirar `EDUCATION`, reponderação no treino e limiares por grupo (este último pode ser vedado).

### Análise causal

```bash
uv run --offline python -m credit_risk.main causal
```

- **Hipótese (DAG):** choque macroeconômico → renda e emprego → capacidade de pagamento → valores pagos, atrasos e faturas → inadimplência; demografia como confundidor. Renda, emprego e outras dívidas não existem no dataset, que é observacional e de um único período: **não identifica efeitos causais reais**.
- **Experimento:** intervenção contrafactual nas **entradas do modelo congelado**, nos mesmos 6.001 registros do holdout: `PAY_AMT*` × 0,7, com desenho pré-registrado, bootstrap pareado, placebo (δ = 0) e controle negativo (`AGE`).
- **Resultado:** placebo e controle negativo deram exatamente zero. O escore médio sobe 0,0047 [0,0045; 0,0048], e só 6 registros cruzam o limiar. O efeito é pequeno não por peso pequeno no modelo, mas porque os valores pagos são muito assimétricos: 30% a menos move pouco a entrada padronizada da maioria dos registros.
- **Limites:** mede a resposta do modelo, não efeito sobre a inadimplência real; um choque real também moveria atrasos e faturas.

### Pendências humanas

- Revisão das paráfrases legais em [docs/governance.md](docs/governance.md) contra o texto oficial.
- Decisão sobre mitigações de viés e sobre o enquadramento da atividade acadêmica.

## Vídeo STAR

PENDENTE (Marcelo).
