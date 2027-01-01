# credit-risk-ml-reliability

[![CI](https://github.com/macrusal/credit-risk-ml-reliability/actions/workflows/ci.yml/badge.svg)](https://github.com/macrusal/credit-risk-ml-reliability/actions/workflows/ci.yml)

Projeto desenvolvido para o **Tech Challenge — Fase 4 da Pós-Tech FIAP em Machine Learning Engineering**.

Sustentação de um modelo de risco de crédito em produção: **bloquear dados inválidos** antes da inferência, **detectar data drift e concept drift**, **observar o pipeline** com logs e MLflow local e **documentar a governança** (LGPD, vieses e causalidade) com evidências reproduzíveis.

> **Estado:** requisitos R1 a R4 implementados e aguardando revisão humana; R5 (vídeo) pendente. Nenhum requisito marcado como verificado. Detalhes na [matriz de atendimento](#-matriz-de-atendimento-à-rubrica).

## 👥 Autor

| Nome | RM |
| :--- | :---: |
| **Marcelo da Cruz Salvador** | **RM375166** |

## 📑 Sumário

- [Contexto e problema](#-contexto-e-problema)
- [Stack tecnológica](#-stack-tecnológica)
- [Arquitetura da solução](#-arquitetura-da-solução)
- [Resultados principais](#-resultados-principais)
- [Dataset e particionamento](#-dataset-e-particionamento)
- [R1 — Validação de dados e baseline](#-r1--validação-de-dados-e-baseline)
- [R2 — Detecção de drift](#-r2--detecção-de-drift)
- [R3 — Observabilidade e alertas](#-r3--observabilidade-e-alertas)
- [R4 — Governança, privacidade, vieses e causalidade](#-r4--governança-privacidade-vieses-e-causalidade)
- [Evidências e dashboards](#-evidências-e-dashboards)
- [Instalação e execução](#-instalação-e-execução)
- [Reprodutibilidade](#-reprodutibilidade)
- [Testes e integração contínua](#-testes-e-integração-contínua)
- [Matriz de atendimento à rubrica](#-matriz-de-atendimento-à-rubrica)
- [Limitações e decisões técnicas](#-limitações-e-decisões-técnicas)
- [Documentação complementar](#-documentação-complementar)
- [Estrutura do projeto](#-estrutura-do-projeto)
- [Vídeo de apresentação](#-vídeo-de-apresentação)
- [Referências](#-referências)

## 🎯 Contexto e problema

Um modelo de crédito pode degradar **sem nenhum erro aparente**: um lote com colunas trocadas ou códigos inválidos gera escores sem sentido, a população atendida muda (data drift) ou a relação entre o perfil e a inadimplência muda (concept drift). Sem controles, o problema só aparece quando as perdas já ocorreram.

> **Como sustentar um modelo de risco de crédito de forma confiável, bloqueando dados inválidos, detectando mudanças de distribuição e de comportamento, registrando cada execução e tratando os dados pessoais de forma responsável?**

**Objetivos:**

1. **R1:** validar cada lote por contrato e impedir que um lote inválido chegue ao modelo.
2. **R2:** detectar data drift e concept drift em lotes simulados, com controle sem drift e análise de sensibilidade.
3. **R3:** registrar ingestão, validação, inferência, drift e desempenho por lote, com alertas e saúde operacional.
4. **R4:** documentar finalidade, inventário, base legal hipotética, retenção, acesso, vieses por grupo e uma análise causal com limites explícitos.
5. **R5:** apresentar a solução em vídeo pelo método STAR.

O modelo em si não é o foco: é uma regressão logística **congelada**, usada como objeto de sustentação.

## 🧰 Stack tecnológica

| Camada | Ferramenta | Versão | Uso |
| :--- | :--- | :--- | :--- |
| Linguagem e ambiente | Python, uv | 3.12.2, 0.12.13 | ambiente reproduzível pelo `uv.lock`, execução offline |
| Dados | pandas, numpy, xlrd | 2.3.3, 2.5.5, 2.0.2 | carga do `.xls`, partições e lotes |
| Contratos | pandera | 0.37.1 | 12 regras rígidas por lote |
| Modelo | scikit-learn | 1.10.0 | regressão logística com pré-processamento |
| Estatística | scipy | 1.18.1 | KS, correção de Holm |
| Drift | evidently | 0.7.23 | relatórios `DataDriftPreset` |
| Observabilidade | mlflow | 3.19.0 | tracking local (SQLite) e interface em 127.0.0.1 |
| Qualidade | pytest, ruff | 9.2.0, 0.17.8 | testes, lint e formatação |
| CI | GitHub Actions | — | Quality Gate em PRs e pushes para `dev` e `main` |

Versões fixadas no `uv.lock` (143 pacotes). O pandas está restrito a `<3`: o evidently 0.7.23 importa uma API interna removida no pandas 3 (`ImportError: infer_dtype_from_object`). Tudo roda localmente: sem Docker, nuvem, serviços externos ou tracking remoto.

## 🧱 Arquitetura da solução

```mermaid
flowchart LR
    RAW[("Dataset UCI 350<br/>30.000 registros")] --> PREP["prepare<br/>60/20/20, seed 42"]
    PREP --> TRAIN["train<br/>modelo congelado<br/>SHA-256 verificado"]
    PREP --> SIM["simulate / make-invalid<br/>lotes M1–M4 e inválido"]
    SIM --> CONTRACT{"Contrato<br/>Pandera"}
    CONTRACT -- "inválido" --> BLOCK["exit 3<br/>modelo não é carregado"]
    CONTRACT -- "válido" --> INFER["Inferência"]
    TRAIN --> INFER
    INFER --> DRIFT["Drift<br/>PSI + KS/Holm, Evidently"]
    DRIFT --> ALERTS["Alertas<br/>INFO / WARNING / CRITICAL"]
    BLOCK --> OBS[("MLflow local<br/>+ logs JSONL")]
    ALERTS --> OBS
    PREP --> GOV["Governança<br/>privacy-risk, fairness, causal"]
    TRAIN --> GOV
    GOV --> REP["Relatórios agregados<br/>docs/evidence/"]
    DRIFT --> REP
```

- **Validação antes do modelo:** o lote é aceito ou rejeitado inteiro; a rejeição acontece antes de carregar o modelo (testado com mocks).
- **Modelo congelado:** o mesmo artefato, verificado por SHA-256, serve para todos os lotes e análises; nenhuma etapa retreina.
- **Execução instrumentada:** `run-batch` percorre ingestão, validação, inferência, drift e desempenho, com uma execução no MLflow por lote e log JSONL correlacionados por `batch_id` e `run_id`.
- **Saídas locais:** dados, modelo, `mlruns/`, `logs/` e `reports/` ficam fora do Git; só evidências agregadas e revisadas são publicadas.

Código organizado por responsabilidade em `src/credit_risk/` (ver [estrutura](#-estrutura-do-projeto)); comandos na CLI `python -m credit_risk.main`.

## 📊 Resultados principais

Resultados da [reprodução final](#-reprodutibilidade) (seed 42, modelo `818e85af9a21…`). Cada número vem de um comando versionado.

| Req. | Resultado | Comando |
| :--- | :--- | :--- |
| R1 | Baseline na avaliação (6.003 linhas): **ROC-AUC 0,7587**, average precision 0,5219, precision 0,6714, recall 0,3572, F1 0,4663 | `train` |
| R1 | Lote inválido (200 linhas, 5 tipos de violação): **exit 3**, modelo não carregado, nenhuma predição gravada | `predict` |
| R2 | M1 controle: **nenhuma feature com drift**; 0 falsos alarmes em 20 seeds | `monitor`, `sensitivity` |
| R2 | M3 data drift: **`LIMIT_BAL` (PSI 0,117) e `PAY_AMT1` (0,142)**, as duas features alteradas; detectadas em 20 de 20 seeds | `monitor`, `sensitivity` |
| R2 | M4 concept drift (rótulos sintéticos): sem drift em X, **ROC-AUC 0,7027 (−0,0560)**; o indicador fixo de queda dispara em só 5 de 20 seeds | `monitor`, `sensitivity` |
| R3 | 5 execuções agrupadas por `demo_id`: M1 sem alerta, M2 INFO, M3 WARNING, M4 WARNING, inválido `FAILED` e CRITICAL com exit 3; **todas conferem com o esperado** | `demo` |
| R4 | Registros únicos por `SEX`, `EDUCATION`, `MARRIAGE`, `AGE` e `LIMIT_BAL`: **17,10%** no dataset e 62,57% num lote de 3.000 → os dados **não** são tratados como anonimizados | `privacy-risk` |
| R4 | Maior disparidade em `EDUCATION` (usada pelo modelo): positivos previstos +0,082 [0,058; 0,104]; `AGE`, fora do modelo, também difere (+0,045 [0,026; 0,064]) | `fairness` |
| R4 | Placebo e controle negativo exatamente 0; com `PAY_AMT*` 30% menores, o escore médio do modelo sobe **+0,0047 [0,0045; 0,0048]** e 6 de 6.001 registros cruzam o limiar | `causal` |

## 🏦 Dataset e particionamento

[UCI Default of Credit Card Clients](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients) (id 350, licença CC BY 4.0): 30.000 clientes de cartão de crédito em Taiwan (abril a setembro de 2005), 23 features, `ID` e alvo binário de inadimplência no mês seguinte. Os dados brutos **não são versionados**: baixe o zip e coloque-o, com o `.xls` extraído, em `data/raw/`. Origem, SHA-256 e dicionário em [docs/dataset.md](docs/dataset.md); principais achados da EDA em [docs/dataset.md](docs/dataset.md#resultados-da-eda-2026-12-21).

| Partição | Linhas | Papel |
| :--- | ---: | :--- |
| `data/reference/train.csv` | 17.996 | treino e referência do drift |
| `data/evaluation/evaluation.csv` | 6.003 | avaliação do baseline e análise por grupo |
| `data/production/production.csv` | 6.001 | holdout de produção: origem dos lotes simulados e do experimento causal |

Separação 60/20/20 estratificada pelo alvo, `seed = 42`, sem dividir entre partições linhas com features repetidas (nenhuma linha removida); manifesto com SHA-256 em `data/split_manifest.json`. Regras contra vazamento em [docs/dataset.md](docs/dataset.md#estratégia-de-separação-tarefa-06).

## 🔒 R1 — Validação de dados e baseline

**Contratos Pandera** `training` (alvo obrigatório) e `inference` (alvo opcional), com 12 regras rígidas:
- colunas obrigatórias e sem extras;
- tipo `int64` sem coerção, sem nulos e lote não vazio;
- `ID` único;
- `LIMIT_BAL` e `AGE` > 0;
- domínios de `SEX`, `EDUCATION`, `MARRIAGE`, `PAY_*` e do alvo.

Os códigos não documentados encontrados na EDA são aceitos, e não há limites derivados da faixa observada, para que dados válidos com drift passem. O relatório de rejeição é agregado, sem valores nem IDs. Detalhes em [docs/contracts.md](docs/contracts.md).

**Baseline:** regressão logística (scikit-learn), one-hot nas categorias fixas do contrato, padronização das numéricas e threshold 0,5. `SEX`, `MARRIAGE` e `AGE` ficam fora do modelo, mas permanecem nos dados para auditoria. Treino e avaliação passam pelo contrato antes do ajuste (exit 3 sem treinar). O modelo só é carregado se o SHA-256 conferir com os metadados. Ficha em [docs/model.md](docs/model.md).

**Bloqueio da inferência:** o `predict` valida o lote **antes** de carregar o modelo. O lote inválido de demonstração (200 linhas da produção, 5 tipos de violação) termina com exit 3, relatório agregado e nenhum arquivo de predições; testes com mocks comprovam que o modelo não é carregado nem chamado. Com a produção, o resultado é exit 0 e `data/predictions/production_predictions.csv` (`ID`, `score`, `prediction`; não versionado). Detalhes em [docs/contracts.md](docs/contracts.md#bloqueio-da-inferência-tarefa-14).

## 🌊 R2 — Detecção de drift

**Lotes simulados** a partir do holdout de produção (não são coortes temporais reais), 3.000 linhas cada, seed 42:

| Cenário | Período | Construção | Rótulos |
| :--- | :---: | :--- | :--- |
| `control` | M1 | amostra aleatória simples sem reposição | observados |
| `data_drift_light` | M2 | amostra ponderada, `w = exp(−1 · r)` | observados |
| `data_drift_strong` | M3 | amostra ponderada, `w = exp(−3 · r)` | observados |
| `concept_drift` | M4 | X do M1; no segmento `BILL_AMT1/LIMIT_BAL ≥ 0,8` e `PAY_0 ≤ 0`, rótulo 0 → 1 com p = 0,3 | **sintéticos** |

`r` é o percentil médio de `LIMIT_BAL` e `PAY_AMT1` na produção; os pesos não usam o alvo. M1 a M3 não alteram nenhum valor: mudam a composição da população, P(X), sem intervir em P(Y|X). Medianas de `LIMIT_BAL` / `PAY_AMT1` (descritivo): produção 140.000 / 2.031; M1 140.000 / 2.008; M2 120.000 / 1.989; M3 90.000 / 1.568. A inadimplência observada sobe com a composição (22,17% → 23,37% → 25,60%), o que sozinho não é concept drift. No M4, a inadimplência do segmento vai de 16,32% para 45,70%. Construção, hashes dos lotes e limites em [docs/drift.md](docs/drift.md).

**Regra de drift, fixada antes da execução:** PSI com 10 faixas pelos decis da referência (categóricas: domínio do contrato) e ε = 1e-4; KS bilateral nas 13 numéricas com correção de Holm (α = 0,05). Uma numérica só conta como drift com KS significativo **e** PSI ≥ 0,10; categórica, com PSI ≥ 0,10.

| Cenário | Features com drift | ROC-AUC (Δ vs avaliação 0,7587) | Recall | Inadimplência no segmento do choque |
| :--- | :--- | ---: | ---: | ---: |
| M1 controle | nenhuma | 0,7610 (+0,0023) | 0,3519 | 16,32% |
| M2 leve | nenhuma (KS rejeita nas 13, PSI < 0,03) | 0,7714 (+0,0127) | 0,3524 | 18,36% |
| M3 forte | `LIMIT_BAL` (PSI 0,117), `PAY_AMT1` (0,142) | 0,7694 (+0,0107) | 0,3724 | 17,35% |
| M4 concept drift (rótulos sintéticos) | nenhuma | **0,7027 (−0,0560)** | 0,2799 | 45,70% |

O M3 tem data drift nas duas features alteradas sem queda de desempenho; o M4 não tem drift em X, mas aciona o indicador de queda de ROC-AUC (≥ 0,05), com o mesmo escore médio do controle no segmento (0,14). Detalhes em [docs/drift.md](docs/drift.md#monitoramento-testes-de-drift-e-modelo-congelado-tarefa-24).

**Evidently:** um relatório `DataDriftPreset` por cenário, com PSI e limite 0,10 nas 20 features do modelo. Aponta `LIMIT_BAL` (PSI 0,111) no M3 e nada nos demais. **Não** aponta `PAY_AMT1` (PSI 0,016 contra 0,142), porque usa faixas de largura igual, pouco sensíveis a distribuições muito assimétricas; a decisão de drift continua sendo a regra acima. Os HTML são gerados localmente e **não são publicados** (ver [Evidências](#-evidências-e-dashboards)). Telemetria desligada (`DO_NOT_TRACK=1`) e verificada por teste. Detalhes em [docs/drift.md](docs/drift.md#relatórios-evidently-tarefa-25).

<p align="center">
  <img src="docs/evidence/img/evidently-m3-drift.png" alt="Tabela-resumo de drift do Evidently no cenário M3 (data_drift_strong)" width="100%">
</p>
<p align="center"><sub><b>Evidently, M3 (<code>data_drift_strong</code>).</b> Tabela-resumo do relatório local: drift em 1 de 20 features (5%), só <code>LIMIT_BAL</code> (PSI 0,111026). A decisão do projeto é a regra combinada (KS com Holm <b>e</b> PSI ≥ 0,10 pelos decis da referência), que aponta também <code>PAY_AMT1</code>.</sub></p>

**Sensibilidade à seed (1 a 20):** M1 sem drift em nenhuma seed; M2 sem detecção; M3 com `LIMIT_BAL` e `PAY_AMT1` detectadas em 20 de 20, sem outras features; M4 com ROC-AUC abaixo do M1 da mesma seed em todas as 20 (queda mediana de 0,051), mas o indicador fixo de 0,05 só dispara em 5 de 20: **o resultado da seed 42 é mais favorável que o típico**. Detalhes em [docs/drift.md](docs/drift.md#sensibilidade-à-seed-tarefa-26).

## 🔭 R3 — Observabilidade e alertas

**Tracking somente local:** SQLite em `mlruns/mlflow.db` e artefatos em `mlruns/artifacts/` (não versionados). URIs fora do projeto, inclusive em `MLFLOW_TRACKING_URI`, são recusadas com exit 2, e a telemetria do MLflow e do Evidently é desligada pelo pacote.

Cada execução de `run-batch` registra:
- duração, volume e status de cada etapa; na falha, `FAILED` com a etapa e a classe do erro, e as etapas seguintes sem métricas;
- alertas INFO, WARNING e CRITICAL pelos critérios congelados do R2 (os alertas não mudam o código de saída);
- indicadores de drift por feature e métricas de desempenho só quando calculáveis;
- saúde operacional local (backend, armazenamento, disco, CPU, memória);
- artefatos: resumo, alertas, validação, drift, Evidently e o log da execução.

| Lote da demonstração | MLflow | Alerta máximo | Motivo | Exit |
| :--- | :--- | :--- | :--- | ---: |
| normal (M1) | `FINISHED` | nenhum | — | 0 |
| baixa intensidade (M2) | `FINISHED` | INFO | 13 KS significativos sem magnitude (PSI < 0,10) | 0 |
| data drift (M3) | `FINISHED` | WARNING | drift em `LIMIT_BAL` e `PAY_AMT1` | 0 |
| concept drift (M4) | `FINISHED` | WARNING | queda de ROC-AUC (−0,0560), rótulos sintéticos | 0 |
| inválido | `FAILED` | CRITICAL | violação de contrato; nenhuma métrica de inferência, drift ou desempenho | 3 |

O comando `demo` executa os cinco lotes, agrupa as execuções pela tag `demo_id`, lê o resumo de volta do backend e sai com 0 se cada lote tiver o resultado técnico esperado. Matriz de alertas, métricas e artefatos em [docs/observability.md](docs/observability.md#métricas-alertas-e-artefatos-tarefa-33); catálogo de métricas e tags (unidade, significado, limiar e ação), roteiro de verificação visual e limitações no mesmo documento. **Guia operacional** (interface, filtros para comparar execuções, ação por código de saída e por alerta, limpeza): [docs/operations.md](docs/operations.md).

**Interface do MLflow** (reprodução final, `demo-20270101T111343Z`, servida em `127.0.0.1`):

<p align="center">
  <img src="docs/evidence/img/mlflow-demo-runs.png" alt="Lista das 5 execuções da demonstração no MLflow, filtradas pela tag demo_id" width="100%">
</p>
<p align="center"><sub><b>Execuções da demonstração</b>, filtradas por <code>tags.demo_id</code>: 4 concluídas (<code>FINISHED</code>) e o lote inválido com a falha esperada (<code>FAILED</code>), bloqueado pelo contrato de dados.</sub></p>

<p align="center">
  <img src="docs/evidence/img/mlflow-runs-comparison.png" alt="Comparação das 5 execuções da demonstração no MLflow" width="100%">
</p>
<p align="center"><sub><b>Comparação dos 5 cenários</b> (Compare): <code>features_with_drift</code>, <code>roc_auc</code>, <code>delta_roc_auc</code>, <code>max_psi</code> e <code>alert_max_level</code>. O lote inválido não tem métricas de drift nem de desempenho: <b>valores ausentes não são zero</b>.</sub></p>

<details>
<summary><b>Métricas do M4 e alertas do M3</b></summary>
<br>
<p align="center">
  <img src="docs/evidence/img/mlflow-run-metrics.png" alt="Métricas da execução do cenário M4 (concept drift simulado) no MLflow" width="100%">
</p>
<p align="center"><sub><b>Métricas do M4, concept drift simulado</b> (rótulos sintéticos): <code>roc_auc</code> 0,7027, <code>delta_roc_auc</code> −0,0560 e <code>roc_auc_drop_indicator</code> = 1. A interface arredonda os valores exibidos; os valores de referência, com 4 casas, estão em <code>docs/evidence/</code>.</sub></p>
<p align="center">
  <img src="docs/evidence/img/mlflow-run-alerts.png" alt="Alertas da execução do cenário M3 (data drift forte) no MLflow" width="100%">
</p>
<p align="center"><sub><b>Alertas do M3, data drift forte:</b> <code>alerts_info</code> 11, <code>alerts_warning</code> 2, <code>alerts_critical</code> 0 e <code>alert_max_level</code> 2 (WARNING). Critérios congelados do R2; os alertas não mudam o código de saída.</sub></p>
<p align="center"><sub>As duas capturas são de cenários diferentes de propósito: o M4 mostra a queda de desempenho sem drift em X, e o M3, drift em X sem queda de desempenho.</sub></p>
</details>

## 📜 R4 — Governança, privacidade, vieses e causalidade

> **Não é parecer jurídico nem afirmação de conformidade.** As medidas para o cenário hipotético são propostas de governança, sujeitas a revisão humana. Detalhes em [docs/governance.md](docs/governance.md) e [docs/causal-analysis.md](docs/causal-analysis.md).

**Dois contextos.**
- **Atividade acadêmica (este repositório):** o dataset público (Taiwan, CC BY 4.0) é usado para demonstrar validação, drift, observabilidade e governança, sem nenhuma decisão sobre pessoas. A origem estrangeira e a disponibilidade pública **não** são tratadas como anonimização nem como exclusão automática da LGPD.
- **Fintech brasileira hipotética:** o mesmo pipeline apoiando decisão de crédito, usado para discutir base legal, direitos, retenção e vieses.

A finalidade do tratamento é estimar o risco de inadimplência no mês seguinte e sustentar o modelo, sem nenhum outro uso.

### Inventário e minimização

| Colunas | Categoria | No modelo | Tratamento |
| :--- | :--- | :---: | :--- |
| `ID` | identificador | não | só controle de duplicidade e vínculo da previsão; nunca em logs, MLflow ou relatórios (testado) |
| `SEX`, `AGE`, `MARRIAGE` | atributos com risco de discriminação | **não** | mantidos nos dados só para auditoria por grupo |
| `EDUCATION` | atributo com risco de discriminação | **sim** | preditor; disparidade avaliada abaixo |
| `LIMIT_BAL`, `BILL_AMT*`, `PAY_AMT*`, `PAY_*` | financeiros e comportamentais | sim | preditores; só agregados nas saídas |
| `default` | alvo | alvo | treino, avaliação e desempenho |
| `score`, `prediction` | dado inferido | — | só em `data/predictions/`, junto com o `ID` |

**Dado individual** fica só em destinos locais e fora do Git: `data/raw/`, partições, lotes simulados e inválido, e arquivos de predição. Manifestos, modelo, `mlruns/`, `logs/` e `reports/` são agregados. Duas ressalvas: a EDA da Etapa 1 grava mínimo, máximo e células pequenas (até 1 registro), e o HTML do Evidently também traz os extremos e células pequenas. Por isso os dois são **agregados com ressalvas** e não são publicados.

| Quase-identificadores (`privacy-risk`) | Registros únicos no dataset (30.000) | Num lote de 3.000 |
| :--- | ---: | ---: |
| Q1: `SEX`, `EDUCATION`, `MARRIAGE`, `AGE` | 0,85% | 5,53% |
| Q2: Q1 + `LIMIT_BAL` | **17,10%** | **62,57%** |
| Q3: Q1 com faixas de idade | 0,08% | 0,73% |

Os indicadores não comprovam anonimização nem são probabilidades de reidentificação; mostram que os dados **não** devem ser tratados como anonimizados.

### Base legal hipotética, direitos, retenção e acesso

Referências conferidas no texto oficial do [Planalto (LGPD)](https://www.planalto.gov.br/ccivil_03/_ato2015-2018/2018/lei/l13709.htm) e da [Lei 12.414/2011](https://www.planalto.gov.br/ccivil_03/_ato2011-2014/2011/lei/l12414.htm); as paráfrases completas estão em [docs/governance.md](docs/governance.md) e aguardam revisão humana.

| Tema | Dispositivo | Leitura no projeto |
| :--- | :--- | :--- |
| Base legal | LGPD art. 7º, X; art. 4º, II, b (com os arts. 7º e 11) | fintech hipotética: proteção do crédito como base candidata. Acadêmico: o enquadramento não é decidido aqui |
| Princípios | art. 6º | cada princípio ligado a um controle e a um teste, inclusive **não discriminação** (IX); lacunas explícitas (sem explicação individual, sem canal do titular) |
| Dados sensíveis | art. 5º, II; Lei 12.414, art. 7º-A | sexo, idade e estado civil não estão na lista do art. 5º, II, mas são tratados como atributos protegidos; o art. 7º-A veda sexo na nota de crédito, se o tratamento estiver no âmbito daquela lei; o modelo já exclui `SEX` |
| Direitos e revisão | arts. 18 e 20 | o escore apoia, não decide sozinho; revisão humana com os dados, o `model_sha256` e o `batch_id`; critérios explicáveis pelo modelo linear |
| Retenção e descarte | arts. 15 e 16 | por destino, com gatilhos de término e prazo definido pelo controlador; no contexto acadêmico, os dados locais são eliminados após a avaliação |
| Acesso e segurança | arts. 37 e 46 | perfis propostos (ciência de dados, operação, auditoria de vieses com acesso exclusivo à cópia demográfica, encarregado); JSONL e MLflow como registro parcial das operações |

**Privacy by Design e by Default** (padrões efetivos e testados):
- nada de dados, modelos, tracking ou logs no Git;
- tracking só local, com URI remota recusada, e telemetria desligada;
- atributos demográficos fora do modelo;
- lote inválido bloqueado antes do modelo;
- logs e artefatos só agregados;
- HTML do Evidently só em lotes de 3.000 linhas ou mais, o que não elimina extremos nem células pequenas;
- grupos com menos de 100 registros suprimidos.

As 15 referências a testes de [docs/governance.md](docs/governance.md) são conferidas por `tests/unit/test_governance_evidence.py`.

### Vieses por grupo

Modelo e limiar congelados na partição de avaliação (6.003 linhas); intervalos de 95% por bootstrap (1.000 reamostras); grupos com menos de 100 registros suprimidos; métricas sem denominador suficiente ficam vazias.

| Atributo (no modelo?) | Comparação | Positivos previstos | FPR | Leitura |
| :--- | :--- | :--- | :--- | :--- |
| `SEX` (não) | 1 − 2 | +0,015 [−0,002; 0,031] | +0,001 [−0,011; 0,014] | sem disparidade detectada |
| `MARRIAGE` (não) | 1 − 2 | +0,011 [−0,006; 0,028] | 2 − 1: +0,004 [−0,008; 0,017] | sem disparidade detectada; calibração difere |
| `AGE` (não) | 21–29 − 30–39 | +0,045 [0,026; 0,064] | +0,026 [0,010; 0,040] | disparidade via proxies |
| `EDUCATION` (**sim**) | ensino médio − pós-graduação | +0,082 [0,058; 0,104] | +0,050 [0,029; 0,068] | maior disparidade |

Excluir um atributo **não elimina a disparidade** (`AGE`). Diferenças entre grupos não provam discriminação nem sua ausência.

Mitigações documentadas e **não aplicadas** (o modelo congelado não é retreinado nem recalibrado), cada uma com seu custo:
- revisão humana perto do limiar;
- monitoramento por grupo a cada lote;
- retirar `EDUCATION`;
- reponderação no treino;
- limiares por grupo, que podem ser vedados.

### Análise causal

- **Hipótese (DAG):** choque macroeconômico → renda e emprego → capacidade de pagamento → valores pagos, atrasos e faturas → inadimplência; demografia como confundidor. Renda, emprego e outras dívidas não existem no dataset, que é observacional e de um único período: **não identifica efeitos causais reais**.
- **Experimento:** intervenção contrafactual nas **entradas do modelo congelado**, nos mesmos 6.001 registros do holdout: `PAY_AMT*` × 0,7, com desenho pré-registrado, bootstrap pareado, placebo (δ = 0) e controle negativo (`AGE`).
- **Resultado:** placebo e controle negativo deram exatamente zero. O escore médio sobe 0,0047 [0,0045; 0,0048], e só 6 registros cruzam o limiar. O efeito é pequeno não por peso pequeno no modelo, mas porque os valores pagos são muito assimétricos: 30% a menos move pouco a entrada padronizada da maioria dos registros.
- **Limites:** mede a resposta do modelo, não o efeito sobre a inadimplência real; um choque real também moveria atrasos e faturas.

## 📦 Evidências e dashboards

A pasta [docs/evidence/](docs/evidence/README.md) traz uma seleção revisada dos relatórios da reprodução final. Todos são agregados e têm a estrutura conferida por `tests/unit/test_evidence.py`. O [README das evidências](docs/evidence/README.md) explica a finalidade, a origem, o comando e as limitações de cada arquivo.

| Requisito | Arquivos | Capturas |
| :--- | :--- | :--- |
| R2 | resumo por cenário, estatísticas por feature, métricas do modelo, tabelas do Evidently (valores e limites) e sensibilidade em 20 seeds | [tabela de drift do Evidently no M3](#-r2--detecção-de-drift) |
| R3 | resumo das 5 execuções da demonstração (`demo_summary`) | [execuções, comparação, métricas e alertas no MLflow](#-r3--observabilidade-e-alertas) |
| R4 | risco de identificação, métricas por grupo e efeito causal | — |

**Capturas:** 5 imagens em `docs/evidence/img/`, revisadas e aprovadas pelo autor (sem caminhos, usuário do sistema, aba de artefatos, tooltips ou dados individuais visíveis). A mesma revisão registrou a legibilidade da tabela do Evidently e o funcionamento visual da interface do MLflow. São evidência complementar: a reproduzível são os comandos, os arquivos e os testes. Para abrir os dashboards localmente, use o guia em [docs/operations.md](docs/operations.md).

**Fora da publicação, por decisão de governança:** os HTML e snapshots do Evidently (extremos exatos e histogramas com células pequenas), a EDA, lotes, partições, predições, modelo, `mlruns/` e logs. Todos continuam sendo gerados localmente pelos comandos abaixo.

## 🚀 Instalação e execução

### Pré-requisitos

- Python 3.12 (`requires-python = ">=3.12,<3.13"`)
- [uv](https://docs.astral.sh/uv/)
- o dataset em `data/raw/` (ver [Dataset](#-dataset-e-particionamento))

### Setup

Passo **online**, uma única vez, que instala exatamente as versões do `uv.lock`:

```bash
uv sync --locked --python 3.12
```

Todos os demais comandos rodam **offline**:

```bash
uv run --offline pytest
uv run --offline ruff check .
uv lock --offline --check
uv sync --offline --locked --dry-run
```

### Fluxo completo

Executado do zero na [reprodução final](#-reprodutibilidade), nesta ordem, com os códigos de saída abaixo (`uv run --offline python -m credit_risk.main …`):

| # | Comando | Exit | Resultado |
|---|---|---:|---|
| 1 | `eda --input "data/raw/default of credit card clients.xls"` | 0 | resumo agregado em `reports/eda/` |
| 2 | `prepare --input "data/raw/default of credit card clients.xls" --seed 42` | 0 | 17.996 / 6.003 / 6.001 linhas e manifesto |
| 3 | `validate --input data/reference/train.csv --contract training` | 0 | VÁLIDO |
| 4 | `train --data-dir data --output-dir artifacts/model --seed 42` | 0 | baseline congelado, ROC-AUC 0,7587 na avaliação |
| 5 | `make-invalid --input data/production/production.csv --output data/production/invalid.csv --seed 42` | 0 | 200 linhas, 5 tipos de violação |
| 6 | `predict --input data/production/invalid.csv --model-dir artifacts/model` | **3** | bloqueado, nenhuma predição gravada |
| 7 | `predict --input data/production/production.csv --model-dir artifacts/model` | 0 | 6.001 predições em `data/predictions/` |
| 8 | `simulate --scenario all --seed 42` | 0 | lotes M1–M4 em `data/simulation/` |
| 9 | `monitor --output-dir reports/drift` | 0 | drift e métricas por cenário |
| 10 | `report --output-dir reports/drift` | 0 | 4 relatórios Evidently |
| 11 | `sensitivity --seeds 20` | 0 | M1 0/20 falsos alarmes; M3 20/20 detecções |
| 12 | `tracking-check` | 0 | execução de verificação `FINISHED` |
| 13 | `run-batch --scenario control` | 0 | M1 `FINISHED`, sem alertas |
| 14 | `run-batch --input data/production/invalid.csv` | **3** | rejeitado, `FAILED` e CRITICAL |
| 15 | `demo` | 0 | 5 lotes com o resultado esperado |
| 16 | `privacy-risk` | 0 | unicidade Q1 0,85%, Q2 17,10%, Q3 0,08% |
| 17 | `fairness` | 0 | métricas por grupo com IC |
| 18 | `causal` | 0 | placebo e controle negativo 0; Δ escore +0,0047 |

**Códigos de saída:** 0 sucesso, 1 no `demo` se algum lote divergir do esperado, 2 erro de entrada, 3 violação de contrato, 4 erro de integridade, metadados ou carga do modelo, 5 no `run-batch` se o pipeline terminar com tracking incompleto.

### Catálogo de comandos auxiliares

| Objetivo | Comando |
| :--- | :--- |
| Verificar o dataset local (hash, 30.000 × 25, alvo binário) | `uv run --offline pytest tests/integration/test_raw_dataset.py` |
| Verificar a separação no dataset real | `uv run --offline pytest tests/integration/test_split_real.py` |
| Gerar um único cenário, com origem e destino explícitos | `uv run --offline python -m credit_risk.main simulate --scenario control --seed 42 --input data/production/production.csv --output-dir data/simulation` |
| Executar um lote simulado instrumentado | `uv run --offline python -m credit_risk.main run-batch --scenario data_drift_strong` |
| Abrir a interface do MLflow (só em 127.0.0.1) | ver o bloco abaixo |
| Testes opcionais da interface (sobem o MLflow em 127.0.0.1) | `CREDIT_RISK_UI_SMOKE=1 uv run --offline pytest tests/integration/test_tracking_cli.py::test_mlflow_ui_health_on_loopback tests/integration/test_demo_cli.py::test_ui_serves_demo_runs_on_loopback` |
| Reproduzir o Quality Gate do CI | `uv lock --offline --check && uv run --offline ruff check . && uv run --offline ruff format --check src tests && uv run --offline pytest -rs` |

```bash
MLFLOW_DISABLE_TELEMETRY=true DO_NOT_TRACK=1 uv run --offline mlflow ui \
  --backend-store-uri sqlite:///mlruns/mlflow.db --default-artifact-root ./mlruns/artifacts \
  --host 127.0.0.1 --port 5000
```

Na interface, filtre as execuções da demonstração com `tags.demo_id = '<demo_id exibido pelo demo>'`. Roteiro visual em [docs/observability.md](docs/observability.md#demonstração-tarefa-34).

## 🔁 Reprodutibilidade

A reprodução final foi executada em 2027-01-01, numa cópia isolada só com os 97 arquivos versionados (`build/e2e-final/`), com ambiente virtual novo criado offline do `uv.lock` e apenas o dataset bruto, sem reutilizar nenhum artefato gerado. Os 18 comandos do [fluxo completo](#fluxo-completo) terminaram com o código de saída esperado.

Comparação com os artefatos do repositório local (modelo, partições, lotes, predições e relatórios de EDA, drift, sensibilidade e governança, 49 arquivos):

| Resultado | Arquivos |
| :--- | :--- |
| **idênticos byte a byte** | 43, incluindo `baseline.joblib`, todas as partições e lotes, as predições e os relatórios de governança |
| diferem só em `created_at` (horário da execução) | 2: `artifacts/model/metadata.json` e `data/split_manifest.json` |
| idênticos após substituir os 42 identificadores aleatórios que o Evidently gera em cada relatório | 4 HTML (mesmo tamanho, mesma ordem) |
| resumo do `demo` igual ao da tarefa 3.4 | 90 campos comparados (exceto `run_id`) |

Resultados dos testes por ambiente. Cada linha é uma execução separada, e as contagens não se somam entre linhas:

| Ambiente | Código | Resultado |
| :--- | :--- | :--- |
| Cópia da reprodução, **com o dataset** (`uv run --offline pytest -rs`) | reprodução final | **540 passed, 2 skipped**: os 2 pulados são os testes opcionais da interface |
| Os **2 testes opcionais da interface**, isolados, com `CREDIT_RISK_UI_SMOKE=1` | reprodução final | **2 passed**, sem processo do MLflow restante. Com os 540, a suíte tinha 542 testes, todos aprovados |
| Cópia limpa **sem o dataset** (como um clone novo) | reprodução final | **517 passed, 25 skipped**: 23 por dataset ausente em `data/raw` e os 2 da interface; não cria `mlruns/`, `logs/`, `reports/` nem `data/` |
| Repositório local, **com o dataset** | atual (com os testes de evidências e de documentação da auditoria final) | **680 passed, 2 skipped** (os mesmos 2 da interface) |
| Cópia limpa **sem o dataset** | atual | **657 passed, 25 skipped** |
| GitHub Actions | cada PR | ver [integração contínua](#-testes-e-integração-contínua); sem o dataset, os testes que dependem dele são pulados com o motivo no log |

Os warnings da suíte (10, ou 11 num ambiente recém-criado) são avisos de dependências, não do código do projeto: depreciações do Evidently (`numpy.core`) e do Litestar, e um `SyntaxWarning` do Evidently que só aparece na primeira compilação do módulo. Na mesma cópia, `uv lock --offline --check` e `uv sync --offline --locked --dry-run` não apontaram alterações, e `ruff check` e `ruff format --check` não tiveram apontamentos.

## 🧪 Testes e integração contínua

**Testes:** unitários com dados sintéticos em `tests/unit/` e de CLI e dataset real em `tests/integration/`. Os testes que dependem do arquivo real são pulados com o motivo indicado quando ele não existe. A documentação também é testada:
- todo comando `credit_risk.main` citado no README e nos documentos operacionais é aceito pela CLI (`tests/unit/test_docs_commands.py`);
- os links relativos e as âncoras resolvem (`tests/unit/test_docs_links.py`);
- as evidências de governança existem (`tests/unit/test_governance_evidence.py`);
- os arquivos publicados em `docs/evidence/` têm a estrutura esperada (`tests/unit/test_evidence.py`).

**CI:** o workflow [`.github/workflows/ci.yml`](.github/workflows/ci.yml), job **Quality Gate**, roda em Pull Requests e pushes para `dev` e `main`:

1. checkout sem persistir credenciais; uv 0.12.13 e Python 3.12 via `astral-sh/setup-uv`;
2. `uv lock --check`, que falha se o `uv.lock` estiver desatualizado, sem modificá-lo;
3. `uv sync --locked`;
4. `ruff check .` e `ruff format --check src tests`;
5. `pytest -rs`: sem o dataset real, os testes que dependem dele são pulados e o motivo ("dataset bruto ausente em data/raw") aparece no log.

O workflow tem permissões somente de leitura (`contents: read`) e actions fixadas por SHA de commit, com comentário da versão. Não faz download de dados, não usa segredos, não envia artefatos, não publica o modelo e não faz deploy. Essas salvaguardas são verificadas por `tests/unit/test_ci_workflow.py`.

**Execuções registradas** (conferidas pelo autor no GitHub; [aba Actions](https://github.com/macrusal/credit-risk-ml-reliability/actions)):

| Integração | Execução do CI | Resultado |
| :--- | :--- | :--- |
| Quality Gate inicial | PRs #3 e #4 | SUCCESS |
| [PR #7](https://github.com/macrusal/credit-risk-ml-reliability/pull/7) e merge na `dev` | CI #9, #10 | SUCCESS |
| [PR #8](https://github.com/macrusal/credit-risk-ml-reliability/pull/8) e merge na `main` | CI #11, #12 | SUCCESS |
| [PR #9](https://github.com/macrusal/credit-risk-ml-reliability/pull/9) e merge na `dev` | CI #13, #14 | SUCCESS |
| [PR #10](https://github.com/macrusal/credit-risk-ml-reliability/pull/10) e merge na `main` | CI #15, #16 | SUCCESS |

As contagens de testes do CI não estão registradas aqui; consulte os logs de cada execução.

## ✅ Matriz de atendimento à rubrica

| Req. | Peso | Implementação | Testes principais | Documentação | Evidência | Estado |
| :--- | ---: | :--- | :--- | :--- | :--- | :--- |
| R1 Validação de dados | 25% | `data/`, `validation/contracts.py`, `modeling/`; `prepare`, `validate`, `train`, `make-invalid`, `predict` | contratos (regras e casos inválidos), bloqueio com mocks, dataset real | [dataset](docs/dataset.md), [contratos](docs/contracts.md), [modelo](docs/model.md) | fluxo completo; exit 3 no lote inválido | implementado, aguardando revisão |
| R2 Detecção de drift | 25% | `simulation/`, `monitoring/drift.py`, `evidently_report.py`, `sensitivity.py`; `simulate`, `monitor`, `report`, `sensitivity` | cenários, PSI/KS, Evidently, seeds | [drift](docs/drift.md) | `docs/evidence/drift/`; captura do Evidently (M3) | implementado, aguardando revisão; legibilidade da tabela do Evidently confirmada pelo autor |
| R3 Observabilidade e logs | 20% | `monitoring/tracking.py`, `observability.py`, `alerts.py`, `health.py`, `demo.py`; `tracking-check`, `run-batch`, `demo` | tracking, alertas, logs sem IDs, interface (opcional) | [observabilidade](docs/observability.md), [operação](docs/operations.md) | `docs/evidence/observability/`; 4 capturas do MLflow | implementado, aguardando revisão; verificação visual da interface confirmada pelo autor |
| R4 Governança e causalidade | 15% | `governance/privacy.py`, `fairness.py`, `causal.py`; `privacy-risk`, `fairness`, `causal` | privacidade, fairness, causal, evidências de governança | [governança](docs/governance.md), [causalidade](docs/causal-analysis.md) | `docs/evidence/governance/` | implementado, aguardando revisão; paráfrases legais pendentes de revisão |
| R5 Vídeo STAR | 15% | — | — | [vídeo](#-vídeo-de-apresentação) | — | pendente |

Nenhum requisito está marcado como verificado: essa marcação depende da revisão do autor.

## 🚧 Limitações e decisões técnicas

**Decisões técnicas:**
- **Modelo simples e congelado:** a regressão logística é o objeto sustentado, não o foco. Um único artefato, verificado por SHA-256, serve a todos os lotes e análises.
- **Demografia fora do modelo:** `SEX`, `AGE` e `MARRIAGE` ficam de fora; `EDUCATION` é usada, e a disparidade correspondente é medida e documentada.
- **Validação antes da inferência:** o lote é rejeitado inteiro, antes de carregar o modelo.
- **Regra de drift combinada (KS com Holm e PSI ≥ 0,10):** com 3.000 × 17.996 linhas, o KS sozinho acusa diferenças pequenas demais para importar.
- **Tracking só local:** a telemetria é desligada e a URI remota é recusada.

**Limitações:**
- **Lotes simulados:** os períodos M1–M4 saem do holdout e não são coortes temporais; os rótulos do M4 são **sintéticos** e não representam desempenho real.
- **Uma seed oficial (42):** ela é mais favorável que o típico no M4; a sensibilidade em 20 seeds mostra a variação.
- **Evidently:** o PSI do Evidently usa faixas de largura igual e não detecta `PAY_AMT1` no M3. Os HTML não são reproduzíveis byte a byte (identificadores aleatórios) e não são publicados.
- **Observabilidade:** o ambiente do MLflow é local e de um único usuário; os alertas ficam registrados, sem canal de notificação.
- **Governança:** não é parecer jurídico; os indicadores de unicidade não comprovam anonimização; as diferenças entre grupos não provam discriminação; as mitigações estão documentadas, não aplicadas.
- **Causalidade:** o experimento mede a resposta do modelo congelado a uma intervenção nas entradas, não o efeito sobre a inadimplência real.

Limitações detalhadas por tema nos documentos da [documentação complementar](#-documentação-complementar).

## 📚 Documentação complementar

| Documento | Conteúdo | Quando consultar |
| :--- | :--- | :--- |
| [`docs/dataset.md`](docs/dataset.md) | origem, licença, SHA-256, dicionário, EDA e estratégia de separação | entender os dados e as partições |
| [`docs/contracts.md`](docs/contracts.md) | regras Pandera, casos inválidos e bloqueio da inferência | avaliar a validação de dados |
| [`docs/model.md`](docs/model.md) | ficha do baseline, pré-processamento e métricas | entender o modelo congelado |
| [`docs/drift.md`](docs/drift.md) | cenários simulados, regra de drift, Evidently, sensibilidade e limitações | reproduzir ou interpretar a detecção de drift |
| [`docs/observability.md`](docs/observability.md) | tracking local, instrumentação, catálogo de métricas e alertas, demonstração | entender o que cada execução registra |
| [`docs/operations.md`](docs/operations.md) | preparação, interface, filtros, ação por exit e por alerta, limpeza | operar o pipeline localmente |
| [`docs/governance.md`](docs/governance.md) | inventário, risco de identificação, base legal hipotética, controles, retenção, acesso e vieses | revisar a governança e a LGPD |
| [`docs/causal-analysis.md`](docs/causal-analysis.md) | pergunta, DAG, desenho pré-registrado, resultados e limitações | avaliar a análise causal |
| [`docs/evidence/README.md`](docs/evidence/README.md) | evidências agregadas publicadas, origem e política de publicação | avaliar sem executar o pipeline |

## 📁 Estrutura do projeto

```text
credit-risk-ml-reliability/
├── .github/workflows/ci.yml      # Quality Gate: lock, lint, formatação e testes
├── docs/                         # documentação complementar (tabela acima)
│   └── evidence/                 # evidências agregadas e revisadas
├── src/credit_risk/
│   ├── data/                     # carga, EDA, separação e gravação das partições
│   ├── validation/contracts.py   # contratos Pandera training e inference
│   ├── modeling/                 # treino, métricas, predição e verificação do modelo
│   ├── simulation/               # lote inválido e cenários de drift
│   ├── monitoring/               # drift, Evidently, sensibilidade, tracking, alertas, saúde e demo
│   ├── governance/               # risco de identificação, vieses por grupo e análise causal
│   └── main.py                   # CLI (python -m credit_risk.main)
├── tests/
│   ├── unit/                     # testes com dados sintéticos e testes da documentação
│   └── integration/              # CLI e verificações no dataset real (pulados sem o arquivo)
├── pyproject.toml                # dependências e ferramentas
└── uv.lock                       # versões resolvidas
```

Saídas locais, fora do Git: `data/`, `artifacts/`, `reports/`, `logs/` e `mlruns/`.

## 🎬 Vídeo de apresentação

**PENDENTE.** O vídeo (até 5 minutos, método STAR) será gravado pelo autor e o link adicionado aqui depois de testado.

## 📎 Referências

- *Default of Credit Card Clients* [dataset]. UCI Machine Learning Repository, id 350, licença CC BY 4.0: <https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients>
- Yeh, I-C.; Lien, C-H. (2009). *The comparisons of data mining techniques for the predictive accuracy of probability of default of credit card clients.* Expert Systems with Applications, 36(2), 2473–2480.
- Lei nº 13.709/2018 (LGPD): <https://www.planalto.gov.br/ccivil_03/_ato2015-2018/2018/lei/l13709.htm>
- Lei nº 12.414/2011 (Cadastro Positivo): <https://www.planalto.gov.br/ccivil_03/_ato2011-2014/2011/lei/l12414.htm>
- Ferramentas: [uv](https://docs.astral.sh/uv/), pandera, scikit-learn, scipy, evidently e mlflow, nas versões da [stack tecnológica](#-stack-tecnológica).
