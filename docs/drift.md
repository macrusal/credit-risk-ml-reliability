# Simulação de lotes e drift (Etapa 2)

Todos os períodos desta etapa são **simulações** construídas a partir do holdout de produção (6.001 linhas de `data/production/production.csv`). Não representam coortes temporais reais do dataset. O modelo baseline, o threshold 0,5 e o pré-processamento permanecem congelados ([model.md](model.md)).

## Regras comuns aos cenários (tarefa 2.1)

- **Origem exclusiva:** antes de amostrar, o SHA-256 da entrada é comparado com o da partição `production` em `data/split_manifest.json`. Se for diferente, ou o manifesto estiver ausente ou ilegível, o comando termina com exit 2 sem gravar nada.
- **Originais preservados:** a saída vai para `data/simulation/` (não versionado). Destinos dentro de `data/raw`, `data/reference`, `data/evaluation` ou `data/production` são recusados com exit 2. A gravação é atômica, e um teste confere que o hash da origem não muda.
- **Volume comparável:** 3.000 linhas por lote, cerca de 50% da produção. A margem permite que os cenários de drift (tarefa 2.2) façam reamostragem ponderada sem repetir ID.
- **IDs:** linhas inteiras amostradas sem reposição, com IDs únicos no lote e todos pertencentes à produção, logo sem sobreposição com treino ou avaliação.
- **Contratos:** a origem e o lote passam pelo contrato `training` (rótulo observado obrigatório), e o lote sem o alvo passa pelo contrato `inference`. Uma origem inválida termina com exit 3.
- **Reprodutibilidade:** seed fixa (42), manifesto sem data de criação, CSV com quebra de linha LF. A mesma seed produz CSV e manifesto idênticos byte a byte.

## Cenário de controle (M1)

Amostra aleatória simples sem reposição de 3.000 linhas da produção, **sem nenhuma alteração** de features ou rótulos (cada linha é idêntica à linha de mesmo ID na origem, verificado por teste). É o "mecanismo sem choque" contra o qual os cenários de drift serão comparados.

```bash
uv run --offline python -m credit_risk.main simulate --scenario control --seed 42 \
  --input data/production/production.csv --output-dir data/simulation
```

Resultado (2026-12-22, seed 42):

| Campo | Valor |
|---|---|
| Linhas | 3.000 (de 6.001) |
| Inadimplentes observados | 665 (22,17%; produção: 22,08%) |
| Contratos | `training` válido, `inference` válido |
| `control.csv` SHA-256 | `a5a84be7557213f551294783a7437db8cd7f861034751bcfa5e6c07d5b0062c8` |
| `control_manifest.json` SHA-256 | `640c0dc601e5f1700ae73fbc322f5872b0096a23a4b129520f29a08632748294` (2.3, com `label_source`; na 2.1 era `b1d94219…15c1`) |
| Origem SHA-256 | `8824719623be91400dc5083dc78fa1af19f4faa67319b5f71f1f0d5e541b0482` |

O manifesto (`data/simulation/control_manifest.json`) registra cenário, período, `simulated: true`, seed, contagens, método, hashes da origem e da saída, resultado dos contratos e `drift_assessment: "não avaliado (testes estatísticos na tarefa 2.4)"`.

Reproduzido do zero num diretório isolado (`prepare` a partir do `.xls` e depois `simulate`), com CSV e manifesto byte a byte idênticos.

## Cenários de data drift (M2 e M3, tarefa 2.2)

**Mecanismo:** reponderação de linhas inteiras da produção, sem reposição e sem alterar nenhum valor (features, `ID` e rótulo observado de cada linha são idênticos aos da origem, verificado por teste).

1. Para cada linha da produção, `r` = média dos percentis (`rank(pct=True)`, empates pela média) de `LIMIT_BAL` e `PAY_AMT1`, calculados na própria produção.
2. Peso `w = exp(−k · r)`, normalizado para somar 1. Quanto maior `k`, mais o lote favorece limites e pagamentos baixos.
3. Sorteio de 3.000 linhas sem reposição com probabilidade proporcional a `w` (`numpy.random.default_rng(42).choice(..., replace=False, p=w)`).

Os pesos dependem **exclusivamente** de `LIMIT_BAL` e `PAY_AMT1`, nunca do alvo nem de outras colunas. Um teste confirma que inverter o alvo e alterar `BILL_AMT1` e `AGE` não muda as linhas selecionadas.

**Features-alvo:** `LIMIT_BAL` e `PAY_AMT1`, indicadas pela arquitetura e com o 2º e o 3º maiores módulos de coeficiente padronizado entre as numéricas do baseline congelado (−0,234 e −0,227; o maior é `BILL_AMT2`, +0,266). Coeficiente é associação dentro do modelo, não importância causal.

**Intensidades fixas:** M2 `data_drift_light` com k = 1 e M3 `data_drift_strong` com k = 3. Esses valores ficam congelados para as tarefas seguintes e não serão ajustados para obter significância estatística.

```bash
uv run --offline python -m credit_risk.main simulate --scenario data_drift_light --seed 42
uv run --offline python -m credit_risk.main simulate --scenario data_drift_strong --seed 42
```

### Resultados descritivos (2026-12-22, seed 42)

São estatísticas descritivas, **não testes de drift**. PSI e KS ficam para a tarefa 2.4.

| Lote | Linhas | Mediana `LIMIT_BAL` | Média `LIMIT_BAL` | Mediana `PAY_AMT1` | Média `PAY_AMT1` | Inadimplentes observados |
|---|---:|---:|---:|---:|---:|---:|
| Produção (origem) | 6.001 | 140.000 | 167.296 | 2.031 | 5.538 | 1.325 (22,08%) |
| M1 controle | 3.000 | 140.000 | 167.893 | 2.008 | 5.756 | 665 (22,17%) |
| M2 leve (k = 1) | 3.000 | 120.000 | 153.126 | 1.989 | 4.928 | 701 (23,37%) |
| M3 forte (k = 3) | 3.000 | 90.000 | 129.205 | 1.568 | 3.251 | 768 (25,60%) |

No cenário leve, o deslocamento aparece sobretudo em `LIMIT_BAL`; a mediana de `PAY_AMT1` quase não muda (2.031 para 1.989).

**Features correlacionadas também se deslocam.** Como as linhas são selecionadas inteiras, outras colunas associadas às features-alvo mudam junto, mesmo sem intervenção direta:

| Lote | Mediana `PAY_AMT2` | Mediana `BILL_AMT1` | Mediana `BILL_AMT2` | Mediana `AGE` |
|---|---:|---:|---:|---:|
| Produção | 2.000 | 21.912 | 21.489 | 34 |
| M1 controle | 2.000 | 22.187 | 22.068 | 34 |
| M2 leve | 1.973 | 20.085 | 19.572 | 34 |
| M3 forte | 1.700 | 18.180 | 17.367 | 34 |

Os testes da tarefa 2.4 podem, portanto, apontar drift em features que não são alvo; o manifesto registra quais foram as features-alvo (`target_features`).

**P(X) e P(Y|X).** A simulação altera a composição da população, P(X), sem intervenção direta no mecanismo P(Y|X): cada linha mantém o rótulo observado. Isso **não** comprova empiricamente que a distribuição condicional seja igual entre os lotes. A alta da taxa de inadimplência (22,17% no controle, 23,37% no M2, 25,60% no M3) é uma consequência observada da mudança de composição, já que limites e pagamentos baixos se associam a mais inadimplência nestes dados. Ela **não** é, isoladamente, evidência de concept drift, simulado separadamente na tarefa 2.3.

| Arquivo | SHA-256 |
|---|---|
| `data_drift_light.csv` | `f4dcd7ddb27440552fafecb7a2dc5cd2711ec3718eba8aeaccb4abec03e594ba` |
| `data_drift_light_manifest.json` | `6c093b4395de133e25524efbe92396047914e27b572b5b2672bd0f9bf2442390` (2.3, com `label_source`) |
| `data_drift_strong.csv` | `08e1981f57b86e7f260ccedc633415936a397eaa4c00abc8a322e567979f4e48` |
| `data_drift_strong_manifest.json` | `837a51b8d3fbf259c79e20ab6686582d72ac8f4178718bdc4d329f4b88eff0f5` (2.3, com `label_source`) |

O manifesto dos cenários de drift acrescenta ao do controle: `target_features`, `intensity_k`, a fórmula dos pesos (`weights`) e `descriptive_shift` (medianas e médias das features-alvo na origem e no lote, com a nota "estatística descritiva; não é teste de drift"). O CSV do controle continua com o mesmo hash da tarefa 2.1. Na tarefa 2.3, todos os manifestos ganharam o campo `label_source` (`observado` em M1–M3), o que mudou os hashes dos manifestos, mas não os dos CSVs.

### IDs entre cenários

Cada lote tem `ID` único, todos vindos da produção e nenhum em treino ou avaliação. Entre cenários **há sobreposição esperada**, porque todos saem do mesmo holdout de 6.001 linhas:

| Par | IDs em comum |
|---|---:|
| M1 controle e M2 leve | 1.505 |
| M1 controle e M3 forte | 1.518 |
| M2 leve e M3 forte | 1.626 |

Os lotes devem ser comparados com a referência de treino, não tratados como amostras independentes entre si.

Os três cenários foram reproduzidos do zero num diretório isolado (`prepare` e depois `simulate`), com CSVs e manifestos idênticos byte a byte.

## Cenário de concept drift (M4, tarefa 2.3)

**Mecanismo:** X fixa e choque hipotético nos rótulos de um segmento definido só por X.

1. As features e os IDs são os do controle M1: a mesma amostra, na mesma ordem, recriada a partir da produção verificada. P(X) é idêntica entre M1 e M4 por construção.
2. **Segmento hipotético "alavancados em dia":** `BILL_AMT1 / LIMIT_BAL ≥ 0,8` e `PAY_0 ≤ 0`, ou seja, alta utilização do limite sem atraso no último mês. A regra não usa o alvo nem atributos sensíveis (`SEX`, `AGE`, `MARRIAGE`).
3. **Choque:** no segmento, cada rótulo observado 0 passa a 1 com probabilidade **p = 0,3** (sorteio uniforme com `numpy.random.default_rng(42)`). Fora do segmento os rótulos observados são mantidos, e nunca há mudança de 1 para 0. Em termos de mecanismo: P'(Y=1|X∈S) = P(Y=1|X∈S) + p·(1 − P(Y=1|X∈S)).
4. **Controle com a mesma X e sem choque:** é o próprio M1. Um teste confirma que o mecanismo com p = 0 reproduz o controle.

Não é inversão aleatória de rótulos: a mudança se restringe a um segmento definido, numa única direção e com probabilidade documentada. O modelo baseline **não** é usado para gerar os rótulos, o que evita dependência circular entre o gerador e o modelo avaliado. A narrativa (um choque econômico que atinge clientes muito endividados, mesmo em dia) é hipotética e não foi observada nos dados. O valor p = 0,3 fica congelado para as tarefas seguintes.

```bash
uv run --offline python -m credit_risk.main simulate --scenario concept_drift --seed 42
```

### Resultados (2026-12-22, seed 42)

| Medida | M1 controle (observado) | M4 concept drift (sintético) |
|---|---:|---:|
| Linhas no segmento | 582 (19,4%) | 582 (19,4%) |
| Negativos elegíveis no segmento | 487 | — |
| Rótulos 0 → 1 | — | 171 (35,1% dos elegíveis) |
| Inadimplência no segmento | 16,32% | 45,70% |
| Inadimplência fora do segmento | 23,6% | 23,6% |
| Inadimplência total | 22,17% (665) | 27,87% (836) |

Com p = 0,3, o esperado seriam cerca de 146 mudanças (30% de 487); o sorteio com seed 42 produziu 171 (35,1%). É variação amostral do sorteio, registrada como resultado: p e a seed não foram alterados.

A taxa total do M4 (27,87%) é próxima da do M3 (25,60%), mas por mecanismos diferentes: no M3 muda a composição da população, P(X), com rótulos observados; no M4, P(X) é a mesma do controle e muda o rótulo dentro do segmento. Portanto, a taxa de inadimplência sozinha não distingue data drift de concept drift. A distinção deverá vir da comparação de X com a referência e do desempenho do modelo congelado com rótulos (tarefa 2.4).

Nos lotes M1–M3, com rótulos observados, o segmento tem tamanho e taxa parecidos (M1 582 / 16,3%; M2 572 / 18,4%; M3 559 / 17,4%).

| Arquivo | SHA-256 |
|---|---|
| `concept_drift.csv` | `6c645e35c9c873e1fda92d732fb70f38071fb09d1627b361d623d1a80a2924e3` |
| `concept_drift_manifest.json` | `64acb3b2fa329196b285996008fbf31cd7196d3219044465e44ba32ed97ea83c` |

O manifesto registra `label_source: "sintético"`, a regra do segmento, `shock_probability`, as contagens em `label_changes` e a nota "Rótulos sintéticos gerados por regra documentada; não são observações reais de inadimplência". Os quatro cenários foram reproduzidos do zero num diretório isolado, com CSVs e manifestos idênticos byte a byte.

## Limitações

- **Os rótulos do M4 são sintéticos.** Métricas calculadas com eles medem a reação do modelo congelado ao choque simulado, não o desempenho em inadimplência real.
- O choque é uma hipótese de cenário; o projeto não afirma que ele ocorra, nem que exista relação causal entre utilização e inadimplência.

- O deslocamento descritivo foi verificado para a seed 42 nestes dados e para as fixtures sintéticas dos testes; não se assume monotonicidade para qualquer seed ou amostra.
- O controle **não é declarado livre de drift**: ele não sofre manipulação artificial, mas a ausência de drift estatístico só será afirmada (ou não) após os testes PSI/KS da tarefa 2.4.
- A amostragem introduz variação amostral em relação à produção completa (taxa de 22,17% contra 22,08%); essa variação faz parte do que o controle deve calibrar.
- Os cenários são definidos como constantes em Python (`src/credit_risk/simulation/scenarios.py`), não em `configs/drift_scenarios.yaml`, para não adicionar dependência direta.
