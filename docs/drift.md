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

## Monitoramento: testes de drift e modelo congelado (tarefa 2.4)

Cada cenário (M1–M4) é comparado com a **referência** de treino (`data/reference/train.csv`, 17.996 linhas). O baseline congelado (SHA-256 verificado antes da carga, threshold 0,5 dos metadados) prevê cada lote depois da validação do contrato, e as métricas usam os rótulos do lote. Os parâmetros abaixo foram **fixados antes da primeira execução** e não foram ajustados depois de ver os resultados.

| Parâmetro | Valor |
|---|---|
| Features monitoradas | as 20 do modelo: 13 numéricas (`LIMIT_BAL`, `BILL_AMT1-6`, `PAY_AMT1-6`) e 7 categóricas (`EDUCATION`, `PAY_*`) |
| PSI numérico | 10 faixas pelos decis da referência, extremos abertos, limites repetidos unidos (as `PAY_AMT` ficam com 9 ou 10 faixas) |
| PSI categórico | uma faixa por categoria do domínio do contrato |
| Suavização | proporção zero → ε = 1e-4, nos dois lados; PSI = Σ (a − e)·ln(a/e) |
| Níveis de PSI | < 0,10 estável; 0,10 a 0,25 moderado; ≥ 0,25 significativo (heurísticas de mercado, não regra universal) |
| KS | `scipy.stats.ks_2samp` bilateral, só nas numéricas |
| Testes múltiplos | Holm-Bonferroni sobre as 13 numéricas de cada cenário, α = 0,05 |
| **Regra de drift** | numérica: KS rejeita após Holm **e** PSI ≥ 0,10; categórica: PSI ≥ 0,10 |
| Indicador de desempenho | queda de ROC-AUC ≥ 0,05 contra a avaliação do baseline (0,7587); alertas com níveis ficam para a etapa 3 |

```bash
uv run --offline python -m credit_risk.main monitor --output-dir reports/drift
```

Saídas em `reports/drift/` (não versionado): `<cenário>/drift_stats.csv` (uma linha por feature), `<cenário>/metrics.json`, `summary.json`, `summary.csv` e `config.json` (parâmetros, hashes da referência, do modelo e dos lotes, versões das bibliotecas). Lote com hash diferente do manifesto ou referência ausente: exit 2; lote fora do contrato: exit 3; modelo adulterado ou ausente: exit 4. Em qualquer falha nada é gravado.

### Resultados de drift (2026-12-22)

| Cenário | Features com drift | KS rejeita (de 13) | PSI ≥ 0,10 | Maior PSI |
|---|---|---:|---:|---:|
| M1 controle | nenhuma | 0 | 0 | 0,010 (`PAY_AMT2`) |
| M2 leve | nenhuma | 13 | 0 | 0,025 (`PAY_AMT1`) |
| M3 forte | **`LIMIT_BAL`, `PAY_AMT1`** | 13 | 2 | 0,142 (`PAY_AMT1`) |
| M4 concept drift | nenhuma | 0 | 0 | 0,010 (`PAY_AMT2`) |

| Feature-alvo | M1 PSI / D | M2 PSI / D | M3 PSI / D |
|---|---|---|---|
| `LIMIT_BAL` | 0,004 / 0,016 | 0,022 / 0,069 | **0,117 / 0,153** |
| `PAY_AMT1` | 0,007 / 0,023 | 0,025 / 0,075 | **0,142 / 0,174** |

- **Controle (calibração de falso alarme):** nenhuma rejeição do KS após Holm e nenhum PSI ≥ 0,10. Com estes parâmetros, o M1 não produziu falso alarme.
- **M2:** o KS rejeita em todas as 13 numéricas, mas nenhum PSI chega a 0,10. Pela regra combinada, não há drift detectado. Com 3.000 contra 17.996 linhas, o KS acusa diferenças pequenas; o PSI mostra que a magnitude é baixa. O resultado fica registrado como não detecção, e k = 1 não foi alterado.
- **M3:** as duas features alteradas são as únicas detectadas, com PSI no nível moderado. Features correlacionadas (`PAY_AMT2`, `BILL_AMT*`) têm KS significativo, mas PSI < 0,07.
- **M4:** a tabela de drift é **idêntica** à do M1, porque a X é a mesma.

### Desempenho do modelo congelado

| Cenário | Rótulos | ROC-AUC (Δ) | AP (Δ) | Precision | Recall (Δ) | F1 (Δ) | Inadimplência observada | Prevista |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Avaliação (baseline) | observados | 0,7587 | 0,5219 | 0,6714 | 0,3572 | 0,4663 | 22,11% | 11,76% |
| M1 controle | observados | 0,7610 (+0,0023) | 0,5488 (+0,0269) | 0,7048 | 0,3519 (−0,0053) | 0,4694 (+0,0031) | 22,17% | 11,07% |
| M2 leve | observados | 0,7714 (+0,0127) | 0,5667 (+0,0448) | 0,7118 | 0,3524 (−0,0048) | 0,4714 (+0,0051) | 23,37% | 11,57% |
| M3 forte | observados | 0,7694 (+0,0107) | 0,5841 (+0,0622) | 0,6993 | 0,3724 (+0,0152) | 0,4860 (+0,0197) | 25,60% | 13,63% |
| M4 concept drift | **sintéticos** | **0,7027 (−0,0560)** | 0,5259 (+0,0040) | 0,7048 | **0,2799 (−0,0773)** | 0,4007 (−0,0656) | 27,87% | 11,07% |

- **Data drift não implicou queda de desempenho:** no M3 o ROC-AUC não caiu (+0,0107). Mudar P(X) mantendo P(Y|X) observada não degradou o modelo nestes dados.
- **No M4 o indicador de queda de ROC-AUC (≥ 0,05) é acionado** com a seed 42, sem nenhuma feature com drift. Entre as seeds 1 a 20 ele só é acionado em 25% delas (ver [Sensibilidade à seed](#sensibilidade-à-seed-tarefa-26)): a seed 42 está entre as mais desfavoráveis ao modelo. As previsões são idênticas às do M1 (mesma X, taxa prevista 11,07%); só os rótulos mudaram. As métricas do M4 usam rótulos sintéticos e não são desempenho real.
- O AP do M4 sobe levemente (+0,0040) porque o AP depende da prevalência, que aumentou; por isso o ROC-AUC e o recall são os indicadores mais informativos aqui.

### Segmento do choque (`BILL_AMT1 / LIMIT_BAL ≥ 0,8` e `PAY_0 ≤ 0`)

| Cenário | Linhas | Score médio previsto | Inadimplência no segmento | Recall no segmento |
|---|---:|---:|---:|---:|
| M1 controle | 582 | 0,1406 | 16,32% | 0,0 |
| M2 leve | 572 | 0,1427 | 18,36% | 0,0 |
| M3 forte | 559 | 0,1455 | 17,35% | 0,0 |
| M4 concept drift | 582 | 0,1406 | 45,70% | 0,0 |

O modelo dá a mesma probabilidade média (0,14) ao segmento no M1 e no M4, mas a inadimplência do segmento no M4 é quase três vezes maior: a relação entre X e Y que o modelo aprendeu deixou de valer ali. Nenhuma linha do segmento passa do threshold 0,5 em nenhum cenário.

### Como os cenários se distinguem

| Cenário | Drift em X | Queda de desempenho | Leitura |
|---|---|---|---|
| M1 | não | não | linha de base |
| M2 | não detectado pela regra (só KS) | não | deslocamento pequeno demais para o critério |
| M3 | sim, nas 2 features-alvo | não | data drift sem degradação |
| M4 | não | sim, concentrada no segmento (pareada contra o M1 em 20 de 20 seeds; indicador fixo de 0,05 em 5 de 20) | concept drift simulado |

A taxa de inadimplência sozinha não separa M3 (25,60%) de M4 (27,87%); quem separa é a combinação de testes em X com o desempenho medido com rótulos. Os rótulos do M4 são sintéticos, e esta comparação não demonstra causalidade.

O monitoramento completo foi reproduzido do zero num diretório isolado (`prepare`, `train`, 4× `simulate` e `monitor`), com o modelo e os 11 arquivos de `reports/drift/` idênticos byte a byte.

## Relatórios Evidently (tarefa 2.5)

Um relatório Evidently 0.7.23 (`DataDriftPreset`) por cenário, comparando o lote com a referência de treino nas 20 features do modelo, com **PSI e limite 0,10** em todas (`num_method` e `cat_method` = `psi`). O HTML mostra, para cada feature, o valor do PSI, o limite e se houve drift, além das distribuições da referência e do lote. A decisão de drift do projeto continua sendo a regra combinada da tarefa 2.4; o Evidently é a visualização e uma segunda medida.

```bash
uv run --offline python -m credit_risk.main report --output-dir reports/drift
```

Saídas em `reports/drift/` (não versionado): `<cenário>/evidently.html` (cerca de 4,7 MB, autocontido), `<cenário>/evidently.json` (snapshot), `<cenário>/evidently_drift.csv` (feature, método, valor, limite, drift) e `evidently_summary.csv`. Lote divergente do manifesto ou referência ausente: exit 2; lote fora do contrato: exit 3; em qualquer falha nada é gravado. O subcomando `monitor` não foi alterado, e as saídas da tarefa 2.4 mantiveram os mesmos bytes.

### Resultados (2026-12-22)

| Cenário | Evidently: PSI ≥ 0,10 | Regra da tarefa 2.4 | PSI `LIMIT_BAL` (Evidently / 2.4) | PSI `PAY_AMT1` (Evidently / 2.4) |
|---|---|---|---|---|
| M1 controle | nenhuma | nenhuma | 0,007 / 0,004 | 0,011 / 0,007 |
| M2 leve | nenhuma | nenhuma | 0,023 / 0,022 | 0,011 / 0,025 |
| M3 forte | **`LIMIT_BAL`** (0,111) | **`LIMIT_BAL`, `PAY_AMT1`** | 0,111 / 0,117 | **0,016 / 0,142** |
| M4 concept drift | nenhuma | nenhuma | 0,007 / 0,004 | 0,011 / 0,007 |

**Divergência em `PAY_AMT1` no M3.** O Evidently não aponta `PAY_AMT1`; a regra da 2.4 aponta. A causa está no agrupamento do PSI do Evidently 0.7.23: apesar da docstring de `get_binned_data` falar em quantis da referência, o código usa, nas numéricas com mais de 20 valores distintos, faixas de **largura igual** pela regra de Sturges (`np.histogram_bin_edges(..., bins="sturges")`) sobre referência e lote juntos. Em `PAY_AMT1`, muito assimétrica (muitos zeros e cauda longa), quase todos os registros caem na primeira faixa, e o PSI fica insensível ao deslocamento (0,016). A 2.4 usa os decis da referência, que acompanham a massa da distribuição (0,142). Em `LIMIT_BAL`, menos assimétrica, os dois valores ficam próximos (0,111 e 0,117). A configuração aprovada não foi alterada para fazer os resultados coincidirem.

Nos quatro cenários, nenhuma feature tem drift pelo Evidently sem também ter pela regra da 2.4; o M4 tem o mesmo relatório do M1 (mesma X).

### Reprodutibilidade, rede e privacidade

- `evidently.json`, `evidently_drift.csv` e `evidently_summary.csv` são idênticos byte a byte entre execuções e na reprodução do zero.
- O HTML **não** é idêntico byte a byte: o Evidently gera identificadores aleatórios (hexadecimais de 32 caracteres e UUIDs baseados no horário) para os componentes. Com esses identificadores substituídos, os quatro HTMLs da reprodução do zero são idênticos aos do repositório.
- O HTML não carrega scripts externos (nenhum `<script src>`). O único endereço externo no arquivo é o `topojsonURL` padrão do plotly (`https://cdn.plot.ly/`), usado apenas em mapas, que este relatório não tem.
- **Telemetria:** o módulo `evidently.telemetry` envia eventos a um servidor externo, mas só é importado pela interface web e pelo coletor do Evidently, não pela geração de relatórios. Por precaução, o pacote `credit_risk.monitoring` define `DO_NOT_TRACK=1` antes de qualquer import do Evidently, e um teste confirma que `evidently.telemetry` não é carregado.
- **Conteúdo do HTML: agregado, com ressalvas de privacidade.** São passadas ao Evidently só as 20 features do modelo, sem `ID` e sem rótulo. A inspeção completa dos dados embutidos (tarefa 5.2) não encontrou valores por registro: as séries dos gráficos são médias por blocos de linhas, faixas de ±1 desvio-padrão e histogramas. Mas o HTML e o snapshot `evidently.json` contêm o **mínimo e o máximo exatos** de cada feature numérica, na referência e no lote (valores de registros individuais, os extremos), e histogramas com **células pequenas** (no M1, 200 barras com 1 a 9 registros e 326 com 1 a 99). A geração local continua disponível (`report` e anexo no MLflow); **a exclusão desses arquivos da publicação é uma decisão deliberada de governança**. As evidências publicadas usam `evidently_drift.csv` e `evidently_summary.csv` ([docs/evidence/](evidence/README.md#por-que-os-html-do-evidently-não-estão-aqui)).
- **Legibilidade confirmada por Marcelo** em 2027-01-01: a tabela-resumo do relatório do M3 (`reports/drift/data_drift_strong/evidently.html`, aberto localmente) foi revisada e publicada como captura em [docs/evidence/](evidence/README.md#capturas-dos-dashboards).

## Sensibilidade à seed (tarefa 2.6)

Todos os resultados acima usam a seed 42. Para medir quanto eles dependem dela, os quatro cenários foram regenerados **em memória** com as seeds 1 a 20, com os mesmos mecanismos e parâmetros congelados (k = 1 e 3, p = 0,3, segmento, ε, faixas, α, regra de drift e indicador de 0,05). Para cada seed e cenário, aplicou-se a regra de drift da tarefa 2.4 e calculou-se o ROC-AUC do modelo congelado. Nenhum parâmetro foi alterado depois de ver os resultados; os resultados oficiais continuam sendo os da seed 42.

```bash
uv run --offline python -m credit_risk.main sensitivity --seeds 20
```

Saídas em `reports/drift/sensitivity/` (não versionado): `runs.csv` (uma linha por seed e cenário), `summary.csv` e `config.json`. Reproduzíveis byte a byte. A origem é conferida pelo manifesto da separação (exit 2 se divergir), e o modelo, pelo SHA-256 (exit 4).

### Medidas declaradas antes da execução (seeds 1 a 20)

| Cenário | Alguma feature com drift | `LIMIT_BAL` detectada | `PAY_AMT1` detectada | Outras features detectadas | Indicador de queda de ROC-AUC | ROC-AUC mín. / mediana / máx. | Maior PSI (faixa) |
|---|---:|---:|---:|---:|---:|---|---|
| M1 controle | **0 de 20** | 0 | 0 | 0 | 0 de 20 | 0,7435 / 0,7672 / 0,7805 | 0,005 a 0,012 |
| M2 leve | 0 de 20 | 0 | 0 | 0 | 0 de 20 | 0,7542 / 0,7673 / 0,7837 | 0,020 a 0,034 |
| M3 forte | 20 de 20 | **20 de 20** | **20 de 20** | 0 | 0 de 20 | 0,7579 / 0,7654 / 0,7739 | 0,132 a 0,176 |
| M4 concept drift (rótulos sintéticos) | 0 de 20 | 0 | 0 | 0 | **5 de 20** | 0,6954 / 0,7131 / 0,7315 | 0,005 a 0,012 |

- **Controle:** nenhum falso alarme em 20 seeds. Isso é uma frequência observada em 20 repetições, não uma estimativa precisa da taxa de falso alarme; com 0 eventos em 20, uma taxa de até cerca de 14% ainda seria compatível com os dados (limite superior exato unilateral de 95%: 1 − 0,05^(1/20) ≈ 0,139).
- **M2:** o deslocamento leve nunca passou da regra combinada (maior PSI 0,034). Com k = 1, a regra não detecta este nível de mudança.
- **M3:** as duas features-alvo foram detectadas em todas as seeds, e nenhuma outra feature foi apontada.
- **M4:** nenhuma feature com drift em X, em nenhuma seed. Já o indicador fixo de queda de ROC-AUC (≥ 0,05 contra a avaliação, 0,7587) só foi acionado em 5 das 20 seeds: a queda mediana foi de 0,0456, abaixo do limite. **O resultado da seed 42 (−0,0560) é favorável à detecção em comparação com a maioria das seeds.**

### Medida adicional, definida depois de ver os resultados

Como o M4 tem exatamente a X do M1 da mesma seed, a comparação natural é **pareada**: ROC-AUC do M4 menos ROC-AUC do M1, seed a seed. Esta medida não fazia parte das medidas declaradas e é apresentada apenas como descrição.

| Medida | Mín. | Mediana | Máx. |
|---|---:|---:|---:|
| ROC-AUC M4 − M1, mesma seed | −0,0626 | −0,0509 | −0,0372 |

A queda pareada é negativa em todas as 20 seeds, e o maior ROC-AUC do M4 (0,7315) fica abaixo do menor do M1 (0,7435). Ou seja, o choque simulado sempre piora o modelo congelado, mas a magnitude fica perto do limite de 0,05: o indicador fixo contra a avaliação tem sensibilidade limitada para este nível de choque. O limite não foi alterado; a calibração dos alertas fica para a etapa 3.

## Limitações

**Dados e simulação**
- Todos os períodos (M1 a M4) são simulações a partir do holdout de produção, não coortes temporais reais.
- Os lotes compartilham IDs entre si (todos saem das mesmas 6.001 linhas) e devem ser comparados com a referência, não tratados como amostras independentes entre si. Nenhum ID aparece em treino ou avaliação.
- A amostragem introduz variação em relação à produção completa (por exemplo, 22,17% de inadimplência no controle contra 22,08% na produção).
- O data drift é obtido por reponderação de linhas inteiras: features correlacionadas com `LIMIT_BAL` e `PAY_AMT1` também se deslocam, e a taxa de inadimplência muda como consequência da composição.
- Os cenários são constantes em Python (`src/credit_risk/simulation/scenarios.py`), não `configs/drift_scenarios.yaml`, para não adicionar dependência direta.

**Rótulos e desempenho**
- **Os rótulos do M4 são sintéticos.** Métricas com eles medem a reação do modelo congelado ao choque simulado, não o desempenho em inadimplência real.
- O choque é uma hipótese de cenário; o projeto não afirma que ele ocorra, nem que exista relação causal entre utilização e inadimplência. A simulação altera P(X) (M2, M3) ou P(Y|X) (M4) por construção, mas isso não comprova empiricamente igualdade ou diferença das distribuições condicionais reais.
- O indicador de queda de ROC-AUC (≥ 0,05) foi acionado no M4 com a seed 42, mas só em 5 de 20 seeds: a sensibilidade dele para este nível de choque é limitada.

**Testes estatísticos**
- Os limiares de PSI (0,10 e 0,25) são heurísticas de mercado, não regra universal. A regra combinada foi fixada antes da execução e não foi calibrada para estes dados.
- A taxa de falso alarme do controle (0 em 20 seeds) é uma frequência em 20 repetições, compatível com taxas de até cerca de 14%.
- Com k = 1 (M2), a regra não detecta o deslocamento em nenhuma seed; o KS sozinho rejeitaria, mas o PSI indica magnitude baixa.
- O KS assume variáveis contínuas; nas numéricas com muitos empates (como as `PAY_AMT`, com massa em zero) o p-valor é aproximado.
- O PSI do Evidently 0.7.23 usa faixas de largura igual nas numéricas e é pouco sensível em features muito assimétricas, como as `PAY_AMT`; por isso a decisão de drift do projeto usa a regra da tarefa 2.4.
- O campo `drift_assessment: "não avaliado"` dos manifestos de simulação descreve o momento da geração; os resultados dos testes estão em `reports/drift/`. "Sem drift detectado" significa que a regra não apontou drift, não que não exista nenhuma diferença distribucional.

**Relatórios**
- O HTML do Evidently não é reproduzível byte a byte (identificadores gerados a cada execução); JSON e CSV são.
- Revise o conteúdo de qualquer HTML antes de publicá-lo. Só a captura revisada da tabela-resumo do M3 é publicada; os HTML completos não.
