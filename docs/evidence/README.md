# Evidências agregadas

Seleção revisada dos resultados do projeto, para avaliação sem executar o pipeline. Todos os arquivos vêm da **reprodução final de 2027-01-01** (cópia limpa com os arquivos versionados, ambiente novo do `uv.lock` e só o dataset bruto; ver [Reprodutibilidade](../../README.md#-reprodutibilidade)). Na comparação com o repositório local, os arquivos de drift, sensibilidade e governança ficaram idênticos byte a byte. O resumo do `demo` é o da execução `demo-20270101T111343Z`.

Para regenerar, rode os comandos da coluna "Origem" na ordem do [fluxo completo](../../README.md#-instalação-e-execução); as saídas vão para `reports/` (não versionado) e só depois de revisadas entram aqui. Pré-requisitos: `prepare`, `train`, `make-invalid` e os quatro `simulate`.

```bash
uv run --offline python -m credit_risk.main monitor --output-dir reports/drift
uv run --offline python -m credit_risk.main report --output-dir reports/drift
uv run --offline python -m credit_risk.main sensitivity --seeds 20
uv run --offline python -m credit_risk.main demo
uv run --offline python -m credit_risk.main privacy-risk
uv run --offline python -m credit_risk.main fairness
uv run --offline python -m credit_risk.main causal
```

## Política de publicação

- **Só agregados:** por feature, cenário, seed, grupo ou condição. Nenhum `ID`, score ou predição individual, lote, partição, modelo, `mlruns/` ou log.
- **Grupos com menos de 100 registros** aparecem como `<100`, sem métricas.
- **Sem caminhos locais, nomes de usuário ou segredos.** Campos `input` trazem só o nome do arquivo; caminhos em `config.json` são relativos ao projeto.
- **Identificadores técnicos não identificam pessoas:** `batch_id` é o nome do lote mais os 12 primeiros caracteres do SHA-256 do arquivo, `run_id` é o identificador aleatório do MLflow e `demo_id` é o horário UTC da demonstração. Os hashes SHA-256 identificam arquivos, não registros.
- **Contagens de resultado do modelo** (matriz de confusão, predições que mudam de classe no experimento causal) não são células de grupos de pessoas; a regra de 100 registros vale para grupos definidos por atributos pessoais.
- A estrutura de cada arquivo (colunas e chaves exatas, ausência de campos por registro, séries longas, caminhos e grupos pequenos) é conferida por `tests/unit/test_evidence.py`.
- **Cada arquivo depende de aprovação humana** antes de ser versionado.

## Drift (R2)

| Arquivo | Finalidade | Origem | Limitações |
|---|---|---|---|
| [`drift/summary.csv`](drift/summary.csv) | por cenário M1–M4: features com drift, PSI máximo, ROC-AUC e Δ contra a avaliação, recall, inadimplência observada e prevista, segmento do choque | `monitor --output-dir reports/drift` | períodos simulados a partir do holdout; rótulos do M4 são sintéticos (`label_source`) |
| [`drift/config.json`](drift/config.json) | parâmetros congelados (faixas do PSI, ε, KS com Holm, regra combinada), SHA-256 da referência, do modelo e dos lotes, versões | `monitor` | limiares do PSI são heurísticas de mercado |
| `drift/<cenário>/drift_stats.csv`: [`drift/control/drift_stats.csv`](drift/control/drift_stats.csv), [`drift/data_drift_light/drift_stats.csv`](drift/data_drift_light/drift_stats.csv), [`drift/data_drift_strong/drift_stats.csv`](drift/data_drift_strong/drift_stats.csv), [`drift/concept_drift/drift_stats.csv`](drift/concept_drift/drift_stats.csv) | por feature: PSI e nível, KS, p-valor bruto e com Holm, decisão, tamanhos das amostras; `bins` é a **quantidade** de faixas, não seus limites | `monitor` | KS acusa diferenças pequenas com 3.000 × 17.996 linhas; por isso a regra exige também PSI ≥ 0,10 |
| `drift/<cenário>/metrics.json`: [`drift/control/metrics.json`](drift/control/metrics.json), [`drift/data_drift_light/metrics.json`](drift/data_drift_light/metrics.json), [`drift/data_drift_strong/metrics.json`](drift/data_drift_strong/metrics.json), [`drift/concept_drift/metrics.json`](drift/concept_drift/metrics.json) | métricas do modelo congelado no lote, matriz de confusão, Δ contra a avaliação, segmento do choque | `monitor` | uma seed (42); a variação entre seeds está em `drift/sensitivity/` |
| `drift/<cenário>/evidently_drift.csv`: [`drift/control/evidently_drift.csv`](drift/control/evidently_drift.csv), [`drift/data_drift_light/evidently_drift.csv`](drift/data_drift_light/evidently_drift.csv), [`drift/data_drift_strong/evidently_drift.csv`](drift/data_drift_strong/evidently_drift.csv), [`drift/concept_drift/evidently_drift.csv`](drift/concept_drift/evidently_drift.csv) | tabela do Evidently por feature: método, valor do PSI, limite 0,10 e decisão (as features deslocadas, com valores e limites) | `report --output-dir reports/drift` | o Evidently usa faixas de largura igual e não aponta `PAY_AMT1` no M3 ([docs/drift.md](../drift.md#relatórios-evidently-tarefa-25)) |
| [`drift/evidently_summary.csv`](drift/evidently_summary.csv) | resumo do Evidently por cenário, com SHA-256 da referência e do lote | `report` | idem |
| [`drift/sensitivity/summary.csv`](drift/sensitivity/summary.csv) | taxas de detecção por cenário nas seeds 1 a 20 | `sensitivity --seeds 20` | 20 seeds; a seed 42 é mais favorável que o típico no M4 |
| [`drift/sensitivity/runs.csv`](drift/sensitivity/runs.csv) | uma linha por seed e cenário (80) | `sensitivity --seeds 20` | idem |
| [`drift/sensitivity/config.json`](drift/sensitivity/config.json) | seeds, parâmetros dos cenários, hashes da origem, da referência e do modelo | `sensitivity --seeds 20` | — |

### Por que os HTML do Evidently não estão aqui

Os relatórios `reports/drift/<cenário>/evidently.html` continuam sendo gerados localmente pelo comando `report` e anexados no MLflow. **A exclusão da publicação é uma decisão deliberada de governança**, tomada após inspecionar os dados embutidos no HTML. Eles não têm `ID` nem valores por registro, mas contêm:

- o **mínimo e o máximo exatos** de cada feature numérica, na referência e no lote, que são valores de registros individuais (os extremos);
- **histogramas com células pequenas**: no relatório do M1, 200 barras com 1 a 9 registros e 326 com 1 a 99, o que contraria a regra de supressão abaixo de 100.

O mesmo vale para o snapshot `evidently.json`. No lugar deles entram os CSV acima (valores e limites por feature) e capturas revisadas da tabela de drift, sem tooltips abertos.

## Observabilidade (R3)

| Arquivo | Finalidade | Origem | Limitações |
|---|---|---|---|
| [`observability/demo_summary.csv`](observability/demo_summary.csv) | as 5 execuções da demonstração (normal, baixa intensidade, data drift, concept drift, inválido): status no MLflow, exit code esperado e obtido, alertas, drift, ROC-AUC e se o resultado confere | `demo` | resumo lido do backend local; os `run_id` se referem ao `mlruns/` da reprodução, que não é publicado |
| [`observability/demo_summary.json`](observability/demo_summary.json) | o mesmo resumo, com o `demo_id` | `demo` | idem |

## Governança (R4)

| Arquivo | Finalidade | Origem | Limitações |
|---|---|---|---|
| [`governance/reidentification.json`](governance/reidentification.json) | unicidade por combinação de quase-identificadores (Q1, Q2, Q3): classes, k mínimo e mediano, % de registros únicos e em classes menores que 5 e 10 | `privacy-risk` | indicadores sobre os dados disponíveis; **não comprovam anonimização nem são probabilidades de reidentificação** |
| [`governance/group_metrics.json`](governance/group_metrics.json) | métricas por grupo (`SEX`, faixa de idade, `MARRIAGE`, `EDUCATION`) na avaliação, com IC bootstrap de 1.000 reamostras, disparidades e grupos suprimidos | `fairness` | diferenças entre grupos não provam discriminação nem a descartam; denominadores pequenos ficam sem valor |
| [`governance/group_metrics.csv`](governance/group_metrics.csv) | a tabela por grupo do mesmo relatório | `fairness` | idem |
| [`governance/causal_effect.json`](governance/causal_effect.json) | experimento contrafactual pareado: placebo, controle negativo, redução de 30% em `PAY_AMT*` e sensibilidade (10% e 50%) | `causal` | efeito sobre a **saída do modelo congelado**, não sobre a inadimplência real ([docs/causal-analysis.md](../causal-analysis.md)) |

## Capturas dos dashboards

Pasta `img/`, com nomes `mlflow-*.png` e `evidently-*.png`. As capturas são feitas e revisadas por Marcelo e só entram aqui depois de conferidas: sem caminhos absolutos, nome de usuário do sistema, barra de endereço, aba de artefatos do MLflow ou tooltips com valores. Cada imagem publicada precisa estar listada nesta seção (conferido por teste).

*Nenhuma captura publicada até o momento.*
