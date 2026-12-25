# Governança de dados

Etapa 4. Este documento cresce a cada tarefa: inventário, propósito, minimização e risco de identificação (4.1). Privacidade, base legal hipotética, retenção e acesso (4.2), disparidades por grupo (4.3) e análise causal (4.4) vêm nas próximas tarefas.

## Contexto (4.1)

Há dois contextos, tratados separadamente:

- **Atividade acadêmica (este repositório).** Usa o dataset público UCI 350 (*Default of Credit Card Clients*, Taiwan, 2005, CC BY 4.0, ver [dataset.md](dataset.md)) para demonstrar validação, monitoramento e observabilidade de um modelo de crédito. Não há decisão sobre pessoas reais. A origem estrangeira e a disponibilização pública **não** tornam o dataset automaticamente anonimizado nem afastam, por si sós, a legislação de proteção de dados; o enquadramento é discutido na 4.2.
- **Cenário hipotético de uma fintech brasileira.** Usado para discutir governança como se o mesmo pipeline decidisse crédito no Brasil. As medidas descritas para esse cenário são **propostas de governança**, não afirmação de conformidade jurídica.

**Finalidade do tratamento no projeto:** estimar risco de inadimplência no mês seguinte e demonstrar a sustentação do modelo (contratos, drift, observabilidade). Nenhum outro uso é feito.

## Inventário por coluna

Conferido contra o código (`src/credit_risk/data/loader.py`, `validation/contracts.py`, `modeling/predict.py`, `monitoring/observability.py`) e contra `artifacts/model/metadata.json` (`features.excluded = [ID, SEX, MARRIAGE, AGE]`).

| Coluna | Categoria | Finalidade | No modelo | Aparece em registro individual | Aparece só agregada |
|---|---|---|---|---|---|
| `ID` | identificador da linha | controle de duplicidade no contrato; vínculo da previsão ao registro | **não** | dados brutos, partições, lotes, **arquivos de predição** | nunca em logs, tags, artefatos MLflow ou relatórios (testado) |
| `LIMIT_BAL` | financeiro (crédito concedido) | preditor | sim | dados brutos, partições, lotes | EDA, drift, Evidently, MLflow |
| `SEX` | atributo sensível para discriminação (demográfico) | auditoria por grupo (4.3) | **não** | dados brutos, partições, lotes | EDA; métricas por grupo (4.3) |
| `EDUCATION` | atributo sensível para discriminação (socioeconômico) | preditor; auditoria por grupo | **sim** | dados brutos, partições, lotes | EDA, drift, MLflow; 4.3 |
| `MARRIAGE` | atributo sensível para discriminação (estado civil) | auditoria por grupo | **não** | dados brutos, partições, lotes | EDA; 4.3 |
| `AGE` | atributo sensível para discriminação (demográfico) | auditoria por grupo | **não** | dados brutos, partições, lotes | EDA; 4.3 (faixas) |
| `PAY_0`, `PAY_2`..`PAY_6` | comportamental (situação de pagamento mensal) | preditores | sim | dados brutos, partições, lotes | EDA, drift, MLflow |
| `BILL_AMT1`..`BILL_AMT6` | financeiro (fatura mensal) | preditores | sim | dados brutos, partições, lotes | EDA, drift, MLflow |
| `PAY_AMT1`..`PAY_AMT6` | financeiro (valor pago mensal) | preditores | sim | dados brutos, partições, lotes | EDA, drift, MLflow |
| `default` | alvo (inadimplência no mês seguinte) | treino, avaliação e desempenho com rótulos | alvo | dados brutos, partições, lotes | métricas de desempenho, taxas |
| `score`, `prediction` | dado derivado (inferência sobre a pessoa) | resultado do modelo | — | **arquivos de predição**, junto com `ID` | `mean_score`, `predicted_default_rate` no MLflow |

`EDUCATION` é usada pelo modelo; `SEX`, `AGE` e `MARRIAGE` não. Excluir um atributo **não garante ausência de viés**: outras variáveis podem funcionar como proxy (avaliado na 4.3).

## Destinos de armazenamento

Conferidos contra todos os pontos de gravação do código. Nada abaixo é versionado (`.gitignore`: `/data/**`, `/artifacts/`, `/mlruns/`, `/logs/`, `/reports/`); tudo fica na máquina local de quem executa.

| Destino | Gerado por | Conteúdo | Nível |
|---|---|---|---|
| `data/raw/*.xls` | obtido manualmente | dataset original, 25 colunas | **individual** |
| `data/reference/`, `evaluation/`, `production/*.csv` | `prepare` | partições com todas as colunas, inclusive `ID` | **individual** |
| `data/simulation/*.csv` | `simulate` | lotes M1–M4 derivados da produção, com `ID` | **individual** |
| `data/production/invalid.csv` | `make-invalid` | lote inválido derivado da produção | **individual** |
| `data/predictions/*_predictions.csv` | `predict` | `ID`, `score`, `prediction` por registro | **individual (inferência vinculada ao ID)** |
| `data/split_manifest.json`, `*_manifest.json` | `prepare`, `simulate`, `make-invalid` | caminhos relativos, SHA-256, contagens, taxas, seeds, regras injetadas | agregado |
| `artifacts/model/baseline.joblib` | `train` | pipeline ajustado: coeficientes, médias/desvios do padronizador, categorias | agregado (parâmetros) |
| `artifacts/model/metadata.json` | `train` | features usadas e excluídas, hashes, métricas | agregado |
| `reports/eda/eda_summary.json` | `eda` | contagens por categoria, quantis, **mínimo e máximo** | agregado, com ressalvas (abaixo) |
| `reports/drift/` | `monitor`, `report`, `sensitivity` | PSI, KS, métricas, HTML Evidently de lotes de 3.000 linhas | agregado |
| `mlruns/` | `tracking-check`, `run-batch`, `demo` | métricas, tags e artefatos por execução | agregado (testado sem IDs) |
| `logs/pipeline.jsonl` | `run-batch`, `demo` | eventos com campos de lista fixa | agregado (testado sem IDs) |
| `reports/observability/` | `demo` | resumo da demonstração | agregado |
| `reports/governance/reidentification.json` | `privacy-risk` | indicadores de unicidade | agregado |

## Minimização

- **No modelo:** só 20 colunas preditoras; `ID`, `SEX`, `AGE` e `MARRIAGE` ficam de fora. `EDUCATION` é mantida por ser preditor; o risco de disparidade é avaliado na 4.3.
- **Nos logs e no tracking:** só contagens, durações, status, hashes de arquivos, nomes de regras e colunas e estatísticas agregadas; mensagens de exceção não são gravadas (Etapa 3, testado).
- **Atributos demográficos** são mantidos nos dados apenas para auditoria por grupo. No cenário hipotético, a proposta é guardá-los numa cópia separada, com acesso restrito e só para auditoria (4.2).
- **`ID`** é necessário para o contrato (duplicidade) e para vincular a previsão ao registro; não entra no modelo nem nas saídas agregadas.
- **Arquivos de predição** são o único derivado individual criado pelo projeto: no cenário hipotético, são dado pessoal inferido e exigem a mesma proteção dos dados de origem.

## Risco de identificação (medido)

```bash
uv run --offline python -m credit_risk.main privacy-risk
```

Mede quantos registros compartilham a mesma combinação de quase-identificadores (classe de equivalência). Combinações fixadas antes da medição:

- **Q1:** `SEX`, `EDUCATION`, `MARRIAGE`, `AGE`.
- **Q2:** Q1 mais `LIMIT_BAL`.
- **Q3:** Q1 com a idade generalizada nas faixas 21–29, 30–39, 40–49 e 50+ (as mesmas da 4.3), calculada numa cópia, sem alterar os dados.

Saída só agregada (número de classes, menor classe, percentuais), em `reports/governance/reidentification.json`; nenhum registro, `ID` ou valor de classe é exposto (testado com IDs e valores de 7 dígitos). Também aceita uma partição ou lote CSV (`--input`).

### Resultados reais (2026-12-25)

| Base | Registros | Conjunto | Classes | Registros únicos | Em classes < 5 | Em classes < 10 |
|---|---:|---|---:|---:|---:|---:|
| Dataset bruto | 30.000 | Q1 | 975 | 0,85% | 2,97% | 4,80% |
| | | Q2 | 10.517 | **17,10%** | 50,12% | 75,17% |
| | | Q3 | 150 | 0,08% | 0,32% | 0,77% |
| `evaluation.csv` | 6.003 | Q1 | 626 | 3,10% | 9,65% | 21,41% |
| | | Q2 | 4.018 | **48,66%** | 88,99% | 97,63% |
| | | Q3 | 117 | 0,53% | 1,65% | 3,25% |
| `control.csv` (M1) | 3.000 | Q1 | 508 | 5,53% | 19,03% | 42,07% |
| | | Q2 | 2.320 | **62,57%** | 95,23% | 100,00% |
| | | Q3 | 94 | 0,73% | 3,07% | 4,30% |

Em todas as bases a menor classe tem 1 registro. Leitura:

- Os quatro atributos demográficos sozinhos (Q1) já tornam únicos 0,85% dos registros do dataset; **acrescentar `LIMIT_BAL` (Q2) torna únicos 17%**, e metade dos registros fica em classes com menos de 5.
- **Bases menores são mais únicas:** no lote de 3.000 linhas, 63% dos registros são únicos em Q2. Um lote de produção é mais exposto que o dataset inteiro.
- **Generalizar a idade (Q3) reduz a unicidade** para menos de 1%, mas não a zero: combinações raras de categorias continuam isoladas.

**Os indicadores não comprovam anonimização nem representam probabilidades de reidentificação.** Eles medem unicidade dentro da base disponível; o risco real depende de quais dados externos um atacante teria para cruzar, o que não é avaliado aqui.

## Riscos identificados nos artefatos existentes

- **EDA (`reports/eda/eda_summary.json`, Etapa 1).** Grava mínimo e máximo de cada variável numérica, que são valores de registros individuais (os extremos), e contagens por categoria com células pequenas, como `EDUCATION=0` com 14 registros e `PAY_2=8` com **1 registro**. Parte dessas contagens também aparece em [dataset.md](dataset.md) (por exemplo, `EDUCATION` = 0 com 14 linhas e `PAY_6` = 8 com 2). Para um dataset público de pesquisa o impacto é baixo, mas no cenário hipotético seria divulgação de célula pequena. A Etapa 1 foi preservada; a regra proposta (supressão de células pequenas e quantis em vez de extremos) entra no plano de privacidade da 4.2.
- **Arquivos de predição** vinculam `score` e `prediction` ao `ID`, como descrito acima.
- **HTML do Evidently** agrega por faixas de índice; por isso só é anexado no MLflow para lotes com pelo menos 3.000 linhas (Etapa 3).

## Limitações (4.1)

- A unicidade é medida só com os atributos do dataset; não modela dados externos nem adversários.
- As combinações Q1 a Q3 são uma seleção fixada a priori, não uma busca exaustiva; combinações com `PAY_*` ou `BILL_AMT*` seriam ainda mais únicas.
- O inventário vale para o código desta versão; novos pontos de gravação precisam ser adicionados aqui.
