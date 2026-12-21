# Baseline — ficha do modelo (tarefa 1.3)

Implementação: `src/credit_risk/data/preprocessing.py`, `src/credit_risk/modeling/train.py` e `src/credit_risk/modeling/evaluate.py`.

## Finalidade

Modelo de referência **simples e congelado** para comparar desempenho em cenários de drift (etapa 2). Não é otimizado nem destinado a decisões reais de crédito.

## Decisões (aprovadas por Marcelo)

| Decisão | Escolha |
|---|---|
| Atributos demográficos | `SEX`, `MARRIAGE` e `AGE` **fora do modelo**; `EDUCATION` mantido. As colunas continuam nos dados e no contrato de inferência para auditoria por grupo (etapa 4). Excluí-las **não garante ausência de viés**: outras variáveis podem atuar como proxies. |
| Codificação categórica | One-hot de `EDUCATION` e `PAY_0`, `PAY_2`..`PAY_6` com as categorias **fixas do contrato** (docs/contracts.md). Cada código não documentado (`EDUCATION` 0/5/6, `PAY_*` −2/0) é uma categoria própria, sem agrupamento nem ordem; nenhum significado atribuído. Códigos do contrato ausentes no treino (ex.: `PAY_0` = 9) são codificados sem erro. |
| Numéricas | `StandardScaler` em `LIMIT_BAL`, `BILL_AMT1..6`, `PAY_AMT1..6`. Sem imputação (o contrato proíbe nulos). |
| Desbalanceamento | `class_weight=None`, threshold fixo **0,5**; sem ajuste de threshold. |
| Estimador | `LogisticRegression(max_iter=1000, random_state=42)`, demais parâmetros padrão do scikit-learn 1.10 (`alpha=1.0`, `solver="auto"`); sem busca de hiperparâmetros. Convergiu em 65 iterações, sem avisos. |

Entrada do modelo: 7 categóricas (92 colunas após one-hot + padronização, das quais 13 numéricas). Excluídos: `ID`, `SEX`, `MARRIAGE`, `AGE` e o alvo.

## Proteções

- Treino e avaliação passam pelo contrato `training` **antes** de qualquer ajuste; violação → `ContractViolationError`, exit 3, nenhum `fit` e nenhum artefato gravado (testado com mock).
- Ajuste (`fit`) somente no treino; avaliação usa apenas `transform`/`predict_proba`.
- `load_model` só carrega o `.joblib` se o SHA-256 conferir com `metadata.json`; arquivo adulterado → `ModelIntegrityError` (testado). Carregar apenas artefatos gerados localmente por este projeto.

## Comando

```bash
uv run --offline python -m credit_risk.main train --data-dir data --output-dir artifacts/model --seed 42
```

Exit 0 = treino concluído; 2 = arquivo ausente/ilegível; 3 = violação de contrato (sem treino).

Saídas (não versionadas): `artifacts/model/baseline.joblib` e `artifacts/model/metadata.json` (features usadas/excluídas e categorias, parâmetros, seed, threshold, SHA-256 do modelo e dos CSVs, versões, métricas).

## Métricas medidas (2026-12-21, seed 42, threshold 0,5, classe positiva = 1)

| Métrica | Treino (17.996) | Avaliação (6.003) |
|---|---:|---:|
| ROC-AUC | 0,7755 | **0,7587** |
| Average precision | 0,5517 | **0,5219** |
| Accuracy | 0,8209 | 0,8193 |
| Precision | 0,6811 | 0,6714 |
| Recall | 0,3592 | 0,3572 |
| F1 | 0,4703 | 0,4663 |
| Taxa observada | 22,14% | 22,11% |
| Taxa prevista | 11,67% | 11,76% |
| Matriz (tn / fp / fn / tp) | 13.342 / 670 / 2.553 / 1.431 | 4.444 / 232 / 853 / 474 |

Treino e avaliação próximos (ROC-AUC 0,7755 vs 0,7587): sem sinal de sobreajuste relevante. A avaliação é a referência para comparar lotes na etapa 2.

SHA-256 do modelo gerado nesta execução: `818e85af9a2148f3b60d27601e0f1ca1a6b180e78c11b869702c0497afa6e84d` (scikit-learn 1.10.0, pandas 2.3.3, numpy 2.5.5, joblib 1.6.0). Reproduzir as métricas: `uv run --offline pytest tests/integration/test_train_cli.py`.

## Limitações

- **Recall baixo (35,7%)** com threshold 0,5: o modelo identifica cerca de 1 em cada 3 inadimplentes e prevê metade da taxa observada. Consequência conhecida da escolha `class_weight=None` + threshold fixo; aceitável para um baseline de monitoramento, não para uso decisório.
- **Reprodutibilidade numérica:** métricas idênticas entre execuções; coeficientes iguais até ~1e-16 (variação de ponto flutuante da biblioteca BLAS observada dentro do pytest). O teste usa tolerância relativa de 1e-12 nos coeficientes.
- Bytes do `.joblib` podem variar entre versões de bibliotecas; por isso o hash é registrado por execução e verificado na carga.
- Métricas por grupo (`SEX`, `AGE`, `MARRIAGE`, `EDUCATION`) ainda não avaliadas (tarefa 4.3).
- Dados de 2005, Taiwan; sem validação temporal real (ver limites em docs/dataset.md).
