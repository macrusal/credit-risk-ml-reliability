# Análise causal (tarefa 4.4)

Hipótese causal sobre o risco de crédito, DAG hipotético e um experimento contrafactual **sobre o modelo congelado**. O experimento identifica o efeito de uma intervenção nas **entradas do modelo** sobre a **saída do modelo**; não identifica nenhum efeito sobre a inadimplência real.

## Pergunta

> Se um choque econômico hipotético reduzisse os valores pagos (`PAY_AMT1`..`PAY_AMT6`), mantendo todas as outras entradas iguais, quanto mudaria o risco que o modelo congelado atribui aos mesmos clientes?

Ambiente acadêmico. A resposta descreve o comportamento do modelo diante de uma mudança controlada nas entradas, útil para entender sensibilidade e riscos operacionais; não descreve o que aconteceria com pessoas reais.

## DAG hipotético

```mermaid
flowchart LR
    S["Choque macroeconômico<br/>(não observado)"] --> R["Renda e emprego<br/>(não observados)"]
    D["Atributos demográficos<br/>SEX, AGE, MARRIAGE, EDUCATION"] --> R
    R --> C["Capacidade de pagamento<br/>(não observada)"]
    C --> PA["PAY_AMT* (valor pago)"]
    C --> PS["PAY_* (atraso)"]
    C --> B["BILL_AMT* (fatura)"]
    H["Política do banco e histórico"] --> L["LIMIT_BAL"]
    R --> L
    L --> B
    PA --> Y["Inadimplência real"]
    PS --> Y
    C --> Y
    PA --> M["Escore do modelo"]
    PS --> M
    B --> M
    L --> M
    D -.->|só EDUCATION| M
```

Em texto: um choque macroeconômico afeta renda e emprego, que determinam a capacidade de pagamento; ela se manifesta nos valores pagos (`PAY_AMT*`), nos atrasos (`PAY_*`) e nas faturas (`BILL_AMT*`), e causa a inadimplência. O limite (`LIMIT_BAL`) é decidido pelo banco com base no histórico e na renda. Os atributos demográficos influenciam renda e emprego, o que explica por que `AGE` aparece como proxy na 4.3 mesmo fora do modelo. O modelo só vê as entradas observadas; dos atributos demográficos, só `EDUCATION`.

**Variáveis omitidas** (não existem no dataset): renda, emprego e desemprego, outras dívidas, histórico de crédito fora do banco, condições macroeconômicas. Sem elas, o dataset observacional de um único período (Taiwan, 2005), sem variação exógena, **não identifica** o efeito de `PAY_AMT*` sobre a inadimplência real: a associação aprendida pelo modelo mistura o efeito direto com a capacidade de pagamento não observada.

**O que a intervenção faz.** `do(PAY_AMT* := PAY_AMT* × (1 − δ))` é aplicada **no espaço de entradas do modelo**: corta as arestas que chegam a `PAY_AMT*` e mantém `PAY_*`, `BILL_AMT*` e `LIMIT_BAL` fixos. Um choque real moveria também essas variáveis; o experimento isola só o caminho `PAY_AMT* → escore`.

## Desenho pré-registrado

Fixado no código (`src/credit_risk/governance/causal.py`) e neste documento **antes da primeira execução sobre os dados reais**; não foi alterado depois de ver os resultados.

| Item | Decisão |
|---|---|
| População | `data/production/production.csv` (holdout, nunca usado no ajuste), validada pelo contrato de inferência |
| Intervenção | `PAY_AMT1`..`PAY_AMT6` × (1 − δ), arredondado ao inteiro mais próximo; valores não negativos continuam não negativos |
| Intensidade principal | **δ = 0,30** |
| Sensibilidade | δ = 0,10 e 0,50 (descritivas, dose-resposta) |
| Contrato | o lote com intervenção é validado de novo pelo contrato de inferência; se falhar, nada é calculado (exit 3) |
| Medidas pareadas | diferença média de escore; diferença na proporção de positivos no limiar congelado (0,5); registros que passam de negativo para positivo e o inverso; quantis 5%, 50% e 95% da diferença individual (só agregados) |
| Intervalos | bootstrap pareado, 1.000 reamostragens dos registros, 95% por percentis, seed 42 |
| Placebo | δ = 0: efeito esperado **exatamente** 0 |
| Controle negativo | redução de 30% em `AGE`, que o modelo não usa: efeito esperado **exatamente** 0 |
| Modelo | congelado, verificado por SHA-256; limiar de `metadata.json`; nada é retreinado |

O placebo e o controle negativo **verificam a montagem do experimento** (leitura, intervenção, modelo e cálculo pareado), não a hipótese econômica. A comparação aleatorizada entre tratamento e controle não é feita: com um modelo determinístico e o desenho pareado, ela não acrescenta informação.

## Execução

```bash
uv run --offline python -m credit_risk.main causal
```

Saída só agregada em `reports/governance/causal_effect.json` (não versionado): nenhum `ID`, escore individual ou valor de entrada. O lote original não é alterado; cada contrafactual é uma cópia validada pelo contrato.

## Resultados (2026-12-25, primeira execução do desenho pré-registrado)

Holdout de produção, 6.001 registros, limiar 0,5. Escore médio sem intervenção 0,2197; proporção de positivos 0,1095 (657 registros). Intervalos de 95% por bootstrap pareado (1.000 reamostragens, seed 42).

| Condição | δ | Colunas | Δ escore médio [IC 95%] | Δ positivos [IC 95%] | 0 → 1 | 1 → 0 | Δ individual (5% / 50% / 95%) |
|---|---:|---|---|---|---:|---:|---|
| Placebo | 0,00 | `PAY_AMT*` | 0 [0; 0] | 0 [0; 0] | 0 | 0 | 0 / 0 / 0 |
| Controle negativo | 0,30 | `AGE` | 0 [0; 0] | 0 [0; 0] | 0 | 0 | 0 / 0 / 0 |
| **Principal** | **0,30** | `PAY_AMT*` | **+0,0047 [+0,0045; +0,0048]** | **+0,0010 [+0,0003; +0,0018]** | **6** | **0** | +0,00003 / +0,0029 / +0,0155 |
| Sensibilidade | 0,10 | `PAY_AMT*` | +0,0015 [+0,0015; +0,0016] | +0,0005 [0,0000; +0,0012] | 3 | 0 | +0,00001 / +0,0009 / +0,0049 |
| Sensibilidade | 0,50 | `PAY_AMT*` | +0,0080 [+0,0078; +0,0082] | +0,0017 [+0,0008; +0,0028] | 10 | 0 | +0,00005 / +0,0048 / +0,0270 |

**Montagem verificada.** Placebo e controle negativo deram exatamente zero, inclusive nos intervalos: a intervenção, o contrato, o modelo e o cálculo pareado não introduzem diferença espúria, e `AGE` de fato não entra no modelo.

### Leitura

- **Direção:** reduzir os valores pagos aumenta o risco atribuído pelo modelo em todos os níveis testados, e em praticamente todos os registros (o quantil de 5% da diferença individual é positivo; nenhum registro passa de positivo para negativo). A direção é coerente com a hipótese do DAG.
- **Magnitude pequena:** com δ = 0,30, o escore médio sobe 0,0047 (≈ 2% relativo) e só **6 de 6.001** registros cruzam o limiar (+0,10 ponto percentual na proporção de positivos). Mesmo com δ = 0,50, são 10.
- **Dose-resposta:** o efeito cresce com δ (0,0015, 0,0047, 0,0080), de forma menos que proporcional à redução.
- **Por que o efeito é pequeno:** não é por peso pequeno no modelo: `PAY_AMT1` tem o 3º maior coeficiente padronizado entre as numéricas (−0,227; [drift.md](drift.md)). É porque os valores pagos são muito assimétricos: no treino, o desvio-padrão de `PAY_AMT1` é 18.140 e a mediana no holdout é 2.031, então reduzir 30% move a entrada padronizada só cerca de 0,03 desvio-padrão no registro mediano (0,09 na média). O padronizador linear faz a mesma redução relativa pesar muito mais para quem paga valores altos do que para a maioria (correção da leitura inicial, revisada na 4.5).
- **Implicação operacional:** mantidos os atrasos (`PAY_*`) e as faturas, uma redução proporcional dos pagamentos quase não muda as classificações. É coerente com a Etapa 2, em que o drift em `PAY_AMT1` (M3) foi detectado sem perda de ROC-AUC. Por isso o monitoramento de drift em `PAY_AMT*` continua necessário: uma mudança relevante nos pagamentos pode passar sem efeito visível no escore.

**O que os resultados não dizem:** que pagar menos causa inadimplência, quanto a inadimplência real mudaria num choque, ou que o modelo está correto ao atribuir esse peso a `PAY_AMT*`. São propriedades do modelo congelado, não do mundo.

## Limitações

- A intervenção move só `PAY_AMT*`; um choque real também alteraria `PAY_*`, `BILL_AMT*` e possivelmente `LIMIT_BAL` (ver DAG). O efeito total de um choque seria outro.
- Reduções proporcionais uniformes em todos os registros e meses; choques reais seriam heterogêneos.
- O efeito medido depende da forma do modelo (regressão logística com padronização linear de valores muito assimétricos); outro modelo ou outra transformação daria outra resposta.
- O bootstrap reflete a variação da população de registros, não a incerteza do modelo (que é fixo).
- Placebo e controle negativo verificam a montagem; não validam a hipótese econômica.
- Sem variação exógena nem variáveis de renda e emprego, nenhuma conclusão causal sobre inadimplência real é possível com este dataset.

## Recomendações para revisão humana

1. Não usar este experimento como evidência de efeito causal real; ele mede a sensibilidade do modelo.
2. Avaliar cenários de choque que também movam `PAY_*` e `BILL_AMT*`, com intensidades definidas por especialistas de negócio, antes de qualquer uso em planejamento.
3. Manter o monitoramento de drift em `PAY_AMT*` e de desempenho com rótulos reais, porque reduções proporcionais nos pagamentos mudam pouco o escore.
4. Avaliar uma transformação que reflita melhor a assimetria dos valores (por exemplo, logaritmo) num eventual novo modelo, com validação própria; o modelo congelado não é alterado.
5. Para identificar efeitos reais, seriam necessários dados com variação exógena (por exemplo, mudanças de política ou experimentos controlados), com aprovação ética e base legal (ver [governance.md](governance.md)).
