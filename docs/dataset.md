# Dataset — Default of Credit Card Clients (UCI id 350)

## Origem e licença

| Item | Valor |
|---|---|
| Fonte | UCI Machine Learning Repository — https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients |
| Licença | Creative Commons Attribution 4.0 International (CC BY 4.0), conforme página da UCI |
| Data de obtenção | 2026-12-21 (download manual por Marcelo) |
| Artigo de referência | Yeh, I-C.; Lien, C-H. (2009). *The comparisons of data mining techniques for the predictive accuracy of probability of default of credit card clients.* Expert Systems with Applications, 36(2), 2473–2480 |
| Contexto | Clientes de cartão de crédito em Taiwan, abril a setembro de 2005; valores em NT$ (novo dólar taiwanês) |

Atribuição exigida pela CC BY 4.0: citar a UCI e os autores acima em qualquer redistribuição. Os dados brutos **não** são versionados neste repositório (`.gitignore`); cada usuário obtém o arquivo na fonte oficial.

## Arquivos locais

| Arquivo (`data/raw/`) | Bytes | SHA-256 |
|---|---:|---|
| `default+of+credit+card+clients.zip` | 5.539.494 | `56c885f84457f6680f8438f02bfcdac9579323d8a94465ee5f26e32baa727602` |
| `default of credit card clients.xls` | 5.539.328 | `30c6be3abd8dcfd3e6096c828bad8c2f011238620f5369220bd60cfc82700933` |

O `.xls` é o único conteúdo do zip; o SHA-256 do membro do zip é idêntico ao do arquivo extraído. Formato Excel 97-2003, lido com `xlrd` 2.0.2 via `pandas.read_excel(header=1)`: a 1ª linha contém rótulos `X1..X23, Y` e a 2ª, os nomes das colunas.

## Medições (2026-12-21)

| Medida | Valor |
|---|---|
| Linhas × colunas | 30.000 × 25 |
| Tipos | todas `int64` |
| Nulos | 0 |
| `ID` | único, 1 a 30.000 |
| Alvo `default` (0 / 1) | 23.364 / 6.636 |
| Taxa de inadimplência | 22,12% |

Classe positiva: `1` = inadimplência no pagamento do mês seguinte. Reproduzir com `uv run --offline pytest tests/integration/test_raw_dataset.py`.

## Dicionário de variáveis (documentação do artigo/UCI)

| Coluna | Descrição | Codificação documentada |
|---|---|---|
| `ID` | Identificador da linha | Excluído do modelo; usar apenas para controle de duplicidade |
| `LIMIT_BAL` | Crédito concedido (individual + familiar suplementar), NT$ | numérico |
| `SEX` | Gênero | 1 = masculino, 2 = feminino |
| `EDUCATION` | Escolaridade | 1 = pós-graduação, 2 = universidade, 3 = ensino médio, 4 = outros |
| `MARRIAGE` | Estado civil | 1 = casado, 2 = solteiro, 3 = outros |
| `AGE` | Idade em anos | numérico |
| `PAY_0`, `PAY_2`..`PAY_6` | Status de pagamento de set/2005 (`PAY_0`) a abr/2005 (`PAY_6`) | −1 = pago em dia; 1..8 = atraso de 1..8 meses; 9 = 9 meses ou mais |
| `BILL_AMT1`..`BILL_AMT6` | Valor da fatura de set/2005 a abr/2005, NT$ | numérico (negativos possíveis) |
| `PAY_AMT1`..`PAY_AMT6` | Valor pago de set/2005 a abr/2005, NT$ | numérico |
| `default` | Inadimplência no mês seguinte (original: `default payment next month`) | 1 = sim, 0 = não |

Observações:
- Não há `PAY_1`: a sequência original pula de `PAY_0` para `PAY_2`. Mantidos os nomes originais.
- Valores fora da codificação documentada foram medidos na EDA (seção abaixo).

## Resultados da EDA (2026-12-21)

Reproduzir (saída agregada em `reports/eda/eda_summary.json`, não versionado):

```bash
uv run --offline python -m credit_risk.main eda --input "data/raw/default of credit card clients.xls"
```

### Qualidade

| Medida | Valor |
|---|---:|
| IDs duplicados | 0 |
| Linhas duplicadas (com ID) | 0 |
| Linhas duplicadas sem ID (features + alvo idênticos) | 35 |
| Linhas com features idênticas sem ID e sem alvo | 56 |

Há 56 linhas cujas features repetem as de outra linha; em 35 delas o alvo também coincide. Implicação para a tarefa 0.6: se cópias ficarem em partições diferentes, há sobreposição treino/avaliação. A decisão (manter, deduplicar ou agrupar no split) será documentada na 0.6.

### Códigos fora da codificação documentada

| Coluna | Código: contagem (taxa de inadimplência) |
|---|---|
| `EDUCATION` | 0: 14 (0,00%) · 5: 280 (6,43%) · 6: 51 (15,69%) |
| `MARRIAGE` | 0: 54 (9,26%) |
| `PAY_0` | −2: 2.759 (13,23%) · 0: 14.737 (12,81%) |
| `PAY_2` | −2: 3.782 · 0: 15.730 |
| `PAY_3` | −2: 4.085 · 0: 15.764 |
| `PAY_4` | −2: 4.348 · 0: 16.455 |
| `PAY_5` | −2: 4.546 · 0: 16.947 |
| `PAY_6` | −2: 4.895 · 0: 16.286 |

- Em `PAY_*`, os códigos −2 e 0 não constam da documentação, mas somam cerca de 58% (`PAY_0`) a 72% (`PAY_5`) das linhas por coluna; são parte estrutural dos dados, não ruído. Sua semântica não é documentada oficialmente; não assumir interpretação.
- O maior código observado em `PAY_*` é 8 (o código 9 documentado não ocorre).
- `EDUCATION` 0/5/6 e `MARRIAGE` 0 somam 345 e 54 linhas. Tratamento (por exemplo, agrupar em "outros") será decidido e documentado no contrato/pré-processamento (tarefas 1.2–1.3), sem descartar linhas silenciosamente.
- Grupos pequenos (ex.: `EDUCATION` = 0 com 14 linhas; `PAY_6` = 8 com 2 linhas) têm taxas instáveis; não interpretar.

### Categorias documentadas

| Coluna | Código: contagem (taxa de inadimplência) |
|---|---|
| `SEX` | 1: 11.888 (24,17%) · 2: 18.112 (20,78%) |
| `EDUCATION` | 1: 10.585 (19,23%) · 2: 14.030 (23,73%) · 3: 4.917 (25,16%) · 4: 123 (5,69%) |
| `MARRIAGE` | 1: 13.659 (23,47%) · 2: 15.964 (20,93%) · 3: 323 (26,01%) |
| `PAY_0` | −1: 5.686 (16,78%) · 1: 3.688 (33,95%) · 2: 2.667 (69,14%) · 3–8: 463 linhas |

Diferenças de taxa por `SEX`, `EDUCATION` e `MARRIAGE` são descritivas, não causais; avaliação de disparidades na etapa 4.

### Numéricas

| Coluna | Mín | P1 | Mediana | P99 | Máx | Negativos | Zeros |
|---|---:|---:|---:|---:|---:|---:|---:|
| `LIMIT_BAL` | 10.000 | 10.000 | 140.000 | 500.000 | 1.000.000 | 0 | 0 |
| `AGE` | 21 | 22 | 34 | 60 | 79 | 0 | 0 |
| `BILL_AMT1` | −165.580 | −81 | 22.381,5 | 350.110,68 | 964.511 | 590 | 2.008 |
| `BILL_AMT6` | −339.603 | −331,03 | 17.071 | 279.505,06 | 961.664 | 688 | 4.020 |
| `PAY_AMT1` | 0 | 0 | 2.100 | 66.522,18 | 873.552 | 0 | 5.249 |
| `PAY_AMT6` | 0 | 0 | 1.500 | 82.619,05 | 528.666 | 0 | 7.173 |

- `BILL_AMT1..6` têm entre 590 e 688 valores negativos por coluna (saldo credor possível); não devem ser rejeitados pelo contrato.
- `PAY_AMT*` e `LIMIT_BAL` não têm negativos; `LIMIT_BAL` mínimo 10.000; `AGE` entre 21 e 79. Esses valores observados orientam, mas não definem sozinhos, os limites do contrato (tarefa 1.2).
- Distribuições monetárias com cauda longa (P99 muito abaixo do máximo). Estatísticas de todas as colunas `BILL_AMT*`/`PAY_AMT*` no JSON.

## Estratégia de separação (tarefa 0.6)

Implementação: `credit_risk.data.split.split_dataset(df, seed=42)`.

- **Proporções:** treino/referência 60%, avaliação 20%, produção (holdout) 20%; estratificado pelo alvo; `seed = 42`.
- **Linhas repetidas agrupadas, nenhuma removida:** linhas com features idênticas (ignorando `ID` e alvo) formam um grupo, sorteado inteiro para uma única partição. A estratificação usa o alvo da 1ª linha de cada grupo. Implementado com dois `train_test_split` do scikit-learn sobre os grupos (60/40 e depois 50/50 do restante).

### Medições (seed 42, 2026-12-21)

| Medida | Valor |
|---|---:|
| Grupos de features | 29.944 |
| Grupos com mais de uma linha | 52 (108 linhas; máximo 3 linhas por grupo) |
| Grupos com alvo divergente entre as cópias | 21 |
| Grupos divididos entre partições | 0 |

| Partição | Linhas | Proporção | Inadimplentes | Taxa |
|---|---:|---:|---:|---:|
| Treino/referência | 17.996 | 59,99% | 3.984 | 22,14% |
| Avaliação | 6.003 | 20,01% | 1.327 | 22,11% |
| Produção (holdout) | 6.001 | 20,00% | 1.325 | 22,08% |

Os 52 grupos repetidos ficaram em: treino 27, avaliação 13, produção 12. Nos 21 grupos com alvo divergente, as mesmas features têm desfechos diferentes; isso é ruído irredutível do dataset, não erro de carga.

Reproduzir: `uv run --offline pytest tests/integration/test_split_real.py`.

### Conjuntos gravados (tarefa 1.1)

```bash
uv run --offline python -m credit_risk.main prepare --input "data/raw/default of credit card clients.xls" --seed 42
```

| Arquivo (não versionado) | Uso | Linhas | SHA-256 (seed 42) |
|---|---|---:|---|
| `data/reference/train.csv` | treino e referência de drift | 17.996 | `157743851b321c24c48b8dc905144852e8f386d8e133b620370f92ccbf1772dc` |
| `data/evaluation/evaluation.csv` | avaliação do baseline | 6.003 | `60505f48da7b1d6452fe9cce28980b95eb93d8d47be630a6798b67c3b82cad6a` |
| `data/production/production.csv` | produção (holdout), base dos lotes simulados | 6.001 | `8824719623be91400dc5083dc78fa1af19f4faa67319b5f71f1f0d5e541b0482` |

- CSV sem índice, 25 colunas (`ID`, features, `default`), quebra de linha LF. A produção mantém o alvo para medir desempenho; a inferência remove `default` antes de prever.
- `data/split_manifest.json` registra seed, SHA-256 da origem, contagens/taxa e SHA-256 de cada CSV, e versões de pandas/numpy/scikit-learn.
- Duas execuções com seed 42 geraram CSVs byte a byte idênticos (hashes acima, pandas 2.3.3, numpy 2.5.5, scikit-learn 1.10.0). Exit code 2 sem gravar nada se a entrada não existir ou o layout divergir.

### Regras contra vazamento

- Ajuste de imputação, encoding, scaler e modelo: **somente no treino**.
- Escolha de threshold (se houver): **somente na avaliação**.
- Produção nunca participa de ajuste; é a base dos lotes simulados de drift (etapa 2).
- `ID` não entra como feature; serve apenas para rastrear linhas e controlar duplicidade.
- Treino e referência de drift compartilham o mesmo conjunto histórico, conforme o enunciado.

### Limites dos dados

- **Corte transversal único** (abr–set/2005): não há coortes futuras reais. A partição "produção" e todos os períodos de drift são **simulações** sobre o holdout e devem ser rotulados como tal.
- **Contexto específico:** Taiwan, 2005, NT$; não generalizar para outros mercados ou períodos.
- **Variáveis omitidas:** sem renda, emprego, patrimônio ou histórico externo; relevante para a análise causal (etapa 4).
- **Códigos não documentados** em `EDUCATION`, `MARRIAGE` e `PAY_*` (seção EDA) exigem decisão explícita no contrato/pré-processamento.
- **Rótulos** refletem o mês seguinte ao período observado; não há informação sobre a política de concessão que gerou a amostra (possível viés de seleção).

## Dados pessoais e governança (resumo)

O dataset é público e não contém nomes ou documentos, mas inclui atributos sensíveis para discriminação (`SEX`, `AGE`, `MARRIAGE`, `EDUCATION`). Relatórios e logs do projeto usam apenas agregados. Detalhamento na etapa 4.
