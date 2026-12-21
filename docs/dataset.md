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
- Valores fora da codificação documentada (por exemplo, códigos não listados em `EDUCATION`, `MARRIAGE` ou `PAY_*`) **ainda não foram medidos**; serão quantificados na EDA (tarefa 0.5) antes de definir regras de contrato.

## Dados pessoais e governança (resumo)

O dataset é público e não contém nomes ou documentos, mas inclui atributos sensíveis para discriminação (`SEX`, `AGE`, `MARRIAGE`, `EDUCATION`). Relatórios e logs do projeto usam apenas agregados. Detalhamento na etapa 4.
