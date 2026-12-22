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
| `control_manifest.json` SHA-256 | `b1d94219013fcbf927308ce3285062914741c59d198e6c4c11a51c9daa9615c1` |
| Origem SHA-256 | `8824719623be91400dc5083dc78fa1af19f4faa67319b5f71f1f0d5e541b0482` |

O manifesto (`data/simulation/control_manifest.json`) registra cenário, período, `simulated: true`, seed, contagens, método, hashes da origem e da saída, resultado dos contratos e `drift_assessment: "não avaliado (testes estatísticos na tarefa 2.4)"`.

Reproduzido do zero num diretório isolado (`prepare` a partir do `.xls` e depois `simulate`), com CSV e manifesto byte a byte idênticos.

## Limitações

- O controle **não é declarado livre de drift**: ele não sofre manipulação artificial, mas a ausência de drift estatístico só será afirmada (ou não) após os testes PSI/KS da tarefa 2.4.
- A amostragem introduz variação amostral em relação à produção completa (taxa de 22,17% contra 22,08%); essa variação faz parte do que o controle deve calibrar.
- Os cenários são definidos como constantes em Python (`src/credit_risk/simulation/scenarios.py`), não em `configs/drift_scenarios.yaml`, para não adicionar dependência direta.
