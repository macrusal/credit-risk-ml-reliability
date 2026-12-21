# Contratos de dados (tarefa 1.2)

Implementação: `src/credit_risk/validation/contracts.py` (Pandera 0.37.1, API `pandera.pandas`).

## Contratos

Os dois contratos são gerados pelo mesmo construtor (`_build_schema`) e diferem apenas no alvo:

| Contrato | Uso | Alvo `default` |
|---|---|---|
| `training` | dados de treino, referência e avaliação | obrigatório, ∈ {0, 1} |
| `inference` | lotes de produção antes da predição | opcional; se presente, ∈ {0, 1} |

Princípios:
- **Sem coerção** (`coerce=False`): tipo diferente de `int64` é rejeitado, nunca convertido (ex.: `"1"` em texto ou `1.0` em float).
- **Sem remoção nem preenchimento:** o lote é aceito ou rejeitado inteiro; o DataFrame de entrada não é modificado (testado).
- **Validação completa** (`lazy=True`): todas as violações do lote são reportadas de uma vez.
- **Drift não é violação:** não há limites derivados de mínimos/máximos observados na EDA.

## Regras rígidas

| # | Regra (`rule` no relatório) | Colunas | Justificativa |
|---|---|---|---|
| 1 | Coluna obrigatória presente (`missing_column`) | `ID`, 23 features, alvo no `training` | layout UCI |
| 2 | Sem colunas inesperadas (`unexpected_column`) | lote | evita entrada silenciosa de features (decisão de Marcelo) |
| 3 | Tipo `int64` exato (`dtype`) | todas | bruto e CSVs gravados são `int64` |
| 4 | Sem nulos (`not_null`) | todas | EDA: 0 nulos |
| 5 | Lote não vazio (`non_empty`) | lote | lote vazio não pode passar como válido |
| 6 | `ID` único no lote (`unique`) | `ID` | controle de duplicidade; conta todas as linhas envolvidas |
| 7 | Valor > 0 (`positive`) | `LIMIT_BAL`, `AGE` | crédito concedido e validade física da idade (decisão de Marcelo); sem limite superior |
| 8 | Domínio (`domain`) | `SEX` ∈ {1, 2} | documentado; nenhum código extra na EDA |
| 9 | Domínio (`domain`) | `EDUCATION` ∈ {0, 1, 2, 3, 4, 5, 6} | 1–4 documentados; **0, 5, 6 preservados** |
| 10 | Domínio (`domain`) | `MARRIAGE` ∈ {0, 1, 2, 3} | 1–3 documentados; **0 preservado** |
| 11 | Domínio (`domain`) | `PAY_0`, `PAY_2`..`PAY_6` ∈ {−2, −1, 0, 1, …, 9} | −1 e 1–9 documentados (9 não observado); **−2 e 0 preservados** |
| 12 | Domínio (`domain`) | `default` ∈ {0, 1} | alvo binário |

### Códigos não documentados

`EDUCATION` 0/5/6, `MARRIAGE` 0 e `PAY_*` −2/0 entram no domínio **como valores conhecidos, sem significado atribuído**. Nenhuma linha é descartada nem alterada; eventual agrupamento ou codificação será decidido no pré-processamento (tarefa 1.3). Um código **novo** (ex.: `EDUCATION` = 7) é rejeitado, pois seria uma categoria nunca vista pelo modelo.

### Sem regra rígida (intencional)

- `BILL_AMT1..6`: aceitam negativos (590–688 por coluna no dataset; saldo credor possível).
- `PAY_AMT1..6`: nenhum limite (não negativos na EDA, mas não há documentação que proíba).
- `LIMIT_BAL` e `AGE`: sem limite superior; `AGE` sem mínimo de maioridade (não documentado).
Valores fora da faixa observada (ex.: `LIMIT_BAL` = 10.000.000, `AGE` = 18 ou 120) passam e ficam para o monitoramento de drift (etapa 2).

## Relatório e logs

`validate_batch(df, contract)` retorna `ValidationReport` (`contract`, `rows`, `valid`, `violations`), com violações agregadas por coluna e regra. `assert_valid` lança `ContractViolationError` com o relatório (uso previsto na tarefa 1.4 para bloquear inferência).

Valores que falharam, índices de linha e IDs **não** aparecem no relatório nem nos logs (testado). Exemplo real de saída para um lote inválido de 5 linhas (temporário em `build/`, não versionado):

```text
WARNING credit_risk.validation.contracts contrato=training status=invalido regra=domain coluna=EDUCATION falhas=1
WARNING credit_risk.validation.contracts contrato=training status=invalido regra=unexpected_column coluna=EXTRA falhas=1
WARNING credit_risk.validation.contracts contrato=training status=invalido regra=unique coluna=ID falhas=2
WARNING credit_risk.validation.contracts contrato=training status=invalido regra=positive coluna=LIMIT_BAL falhas=1
Contrato training: INVÁLIDO (5 linhas)
```

## Comando

```bash
uv run --offline python -m credit_risk.main validate --input data/reference/train.csv --contract training
uv run --offline python -m credit_risk.main validate --input <lote.csv> --contract inference
```

| Exit code | Significado |
|---:|---|
| 0 | lote válido |
| 2 | erro de entrada (arquivo inexistente, vazio ou ilegível) |
| 3 | violação de contrato |

## Bloqueio da inferência (tarefa 1.4)

### Lote inválido de demonstração

```bash
uv run --offline python -m credit_risk.main make-invalid --input data/production/production.csv --output data/production/invalid.csv --seed 42
```

A origem é validada pelo contrato `inference` **antes** da injeção (exit 3 sem gerar nada se inválida). São sorteadas 200 linhas (seed 42) e alteradas linhas distintas. O manifesto `data/production/invalid_manifest.json` registra seed, SHA-256 da origem e do lote, e as alterações **injetadas**; o relatório do Pandera conta **ocorrências**, que podem ser maiores:

| Alteração injetada | Linhas | Ocorrências reportadas pelo contrato |
|---|---:|---|
| `EDUCATION` = 7 | 5 | `domain` EDUCATION: 5 |
| `LIMIT_BAL` = −1 | 5 | `positive` LIMIT_BAL: 5 |
| `PAY_AMT1` nulo | 5 | `not_null` PAY_AMT1: 5 **e** `dtype` PAY_AMT1: 5 (a coluna vira float) |
| ID duplicado | 2 pares | `unique` ID: 4 (as 4 linhas envolvidas) |
| coluna extra `SCORE_EXTERNO` | 1 coluna | `unexpected_column` SCORE_EXTERNO: 1 |

Duas gerações com seed 42 produziram o mesmo arquivo: SHA-256 `434c813cc7094a43631943f84fe9451a06da561143d9a3c324806fb6f9dc9878`.

### Comando `predict`

```bash
uv run --offline python -m credit_risk.main predict --input <lote.csv> --model-dir artifacts/model [--output <arquivo>]
```

Ordem garantida (`src/credit_risk/modeling/predict.py`):

1. Remove **apenas** a coluna-alvo conhecida (`default`), se existir; colunas inesperadas não são removidas.
2. Valida o lote com o contrato `inference`. Inválido → exit 3; **o modelo não é carregado, `predict_scores` não é chamado e nenhum arquivo é criado ou sobrescrito.**
3. Lê o threshold de `metadata.json` e carrega o modelo verificando o SHA-256 **antes** da desserialização. Metadados ausentes/ilegíveis/incompletos, modelo ausente, hash divergente ou falha de desserialização → exit 4.
4. Calcula a probabilidade da classe positiva (1 = inadimplência, localizada em `classes_`) e grava `ID`, `score`, `prediction` em `data/predictions/<lote>_predictions.csv` (padrão; não versionado) via arquivo temporário + `replace`.

| Exit code | Significado |
|---:|---|
| 0 | predições gravadas |
| 2 | erro de entrada (lote inexistente, vazio ou ilegível) |
| 3 | violação de contrato — inferência bloqueada |
| 4 | erro de integridade, metadados ou carga do modelo |

Prova de não chamada (`tests/unit/test_predict.py`): `load_model` e `predict_scores` são substituídos por mocks com `wraps`; para lotes inválidos (coluna extra, domínio, nulo, vazio) nenhum dos dois é chamado; para lote válido, ambos são chamados uma vez. Testes de CLI em diretórios temporários confirmam que execuções com exit 3 e 4 não criam nem alteram um arquivo de predições preexistente.

### Evidências com dados reais (2026-12-21)

| Execução | Exit | Resultado |
|---|---:|---|
| `make-invalid` (produção → `invalid.csv`) | 0 | 200 linhas, 5 tipos de alteração; origem validada (6.001 linhas) |
| `predict --input data/production/invalid.csv` | **3** | 6 violações agregadas (tabela acima); `data/predictions/invalid_predictions.csv` **não** criado |
| `predict --input data/production/production.csv` | 0 | 6.001 predições, threshold 0,5, taxa prevista 10,95% |
| `predict` com cópia adulterada do modelo (em `build/`) | **4** | "SHA-256 do modelo não confere"; nenhuma saída |
| `predict` com lote inexistente | 2 | "Lote não encontrado" |

Saída real do lote inválido (apenas agregados, sem IDs nem valores):

```text
WARNING credit_risk.modeling.predict inferencia=bloqueada motivo=contrato linhas=200 violacoes=6
Inferência bloqueada pelo contrato:
Contrato inference: INVÁLIDO (200 linhas)
  regra=domain coluna=EDUCATION falhas=5
  regra=unique coluna=ID falhas=4
  regra=positive coluna=LIMIT_BAL falhas=5
  regra=dtype coluna=PAY_AMT1 falhas=5
  regra=not_null coluna=PAY_AMT1 falhas=5
  regra=unexpected_column coluna=SCORE_EXTERNO falhas=1
```

## Evidências (2026-12-21)

| Lote | Contrato | Resultado |
|---|---|---|
| `data/raw/…xls` (30.000 linhas, via teste de integração) | training | válido |
| `data/reference/train.csv` (17.996) | training | válido, exit 0 |
| `data/evaluation/evaluation.csv` (6.003) | training | válido, exit 0 |
| `data/production/production.csv` (6.001) | training | válido, exit 0 |
| produção sem `default` (6.001) | inference | válido, exit 0 |
| lote inválido de 5 linhas (acima) | training | inválido, exit 3 |
| arquivo inexistente | training | exit 2 |

Testes: `tests/unit/test_contracts.py` (18 casos inválidos, um por regra/variação; 27 casos válidos, incluindo cada código preservado e negativos de `BILL_AMT*`; não modificação; agregação; ausência de valores e IDs nos logs), `tests/integration/test_contracts_real.py` (dataset real e partições) e `tests/integration/test_validate_cli.py` (exit codes 0/2/3).

```bash
uv run --offline pytest tests/unit/test_contracts.py tests/integration/test_contracts_real.py tests/integration/test_validate_cli.py
```
