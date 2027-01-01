# Governança de dados

Etapa 4. Este documento cresce a cada tarefa: inventário, propósito, minimização e risco de identificação (4.1), privacidade, base legal hipotética, retenção, acesso e Privacy by Design/Default (4.2) e disparidades por grupo (4.3). A análise causal (4.4) está em [causal-analysis.md](causal-analysis.md).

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
| `reports/drift/` | `monitor`, `report`, `sensitivity` | PSI, KS, métricas, HTML Evidently de lotes de 3.000 linhas | agregado; HTML e `evidently.json` com ressalvas (abaixo) |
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
- **HTML do Evidently (e snapshot `evidently.json`):** agregado, com ressalvas. Não tem `ID` nem valores por registro, mas traz o **mínimo e o máximo exatos** de cada feature numérica (os extremos, como na EDA) e histogramas com **células pequenas** (no M1, 200 barras com 1 a 9 registros). Só é anexado no MLflow para lotes com pelo menos 3.000 linhas (Etapa 3), o que não elimina essas células. A geração local foi mantida; **não publicar esses arquivos é uma decisão deliberada de governança** (tarefa 5.2), e as evidências publicadas em [docs/evidence/](evidence/README.md) usam só as tabelas agregadas por feature.

## Limitações (4.1)

- A unicidade é medida só com os atributos do dataset; não modela dados externos nem adversários.
- As combinações Q1 a Q3 são uma seleção fixada a priori, não uma busca exaustiva; combinações com `PAY_*` ou `BILL_AMT*` seriam ainda mais únicas.
- O inventário vale para o código desta versão; novos pontos de gravação precisam ser adicionados aqui.

## Enquadramento legal (4.2)

**Não é parecer jurídico nem afirmação de conformidade.** As referências abaixo foram conferidas por Marcelo no texto consolidado do Planalto; as paráfrases são resumos de trabalho e não substituem o texto oficial:

- LGPD, Lei 13.709/2018: <https://www.planalto.gov.br/ccivil_03/_ato2015-2018/2018/lei/l13709.htm>
- Cadastro Positivo, Lei 12.414/2011: <https://www.planalto.gov.br/ccivil_03/_ato2011-2014/2011/lei/l12414.htm>

| Dispositivo | Paráfrase de trabalho | Como se aplica aqui |
|---|---|---|
| LGPD, art. 3º | âmbito: tratamento no território nacional, voltado à oferta a pessoas no Brasil ou de dados coletados no Brasil | **fintech hipotética:** aplicável. **Acadêmico:** dataset coletado em Taiwan, tratado no Brasil; o enquadramento não é presumido |
| LGPD, art. 4º, II, b | a lei não se aplica a tratamento para fins exclusivamente acadêmicos, aplicando-se nesse caso os arts. 7º e 11 | **acadêmico:** mesmo nessa hipótese, exige base legal (art. 7º) e cuidado com dados sensíveis (art. 11); por isso o projeto adota as mesmas salvaguardas do cenário hipotético |
| LGPD, art. 5º, II | define dado pessoal sensível (origem racial ou étnica, convicção religiosa, opinião política, filiação, saúde, vida sexual, genético ou biométrico) | `SEX`, `AGE` e `MARRIAGE` **não** estão na lista, mas são atributos com risco de discriminação; tratados como protegidos para auditoria |
| LGPD, art. 6º | princípios, incluindo necessidade, transparência, segurança, prevenção, **não discriminação** (IX) e responsabilização (X) | matriz de controles abaixo |
| LGPD, art. 7º, X | base legal de proteção do crédito | **fintech hipotética:** base legal candidata para o escore; a escolha final caberia ao controlador |
| LGPD, art. 12 | dado anonimizado não é dado pessoal, salvo quando a anonimização puder ser revertida com esforços razoáveis | os dados **não** são tratados como anonimizados: a 4.1 mostrou registros únicos por quase-identificadores |
| LGPD, arts. 15 e 16 | término do tratamento (finalidade atingida, fim do prazo, pedido do titular, determinação da autoridade) e eliminação, com conservação apenas em hipóteses previstas, como obrigação legal ou estudo com anonimização sempre que possível | política de retenção abaixo |
| LGPD, art. 18 | direitos do titular: confirmação, acesso, correção, anonimização, bloqueio ou eliminação, portabilidade, informação, revogação | fluxo proposto abaixo |
| LGPD, art. 20 | direito de solicitar revisão de decisões tomadas unicamente com base em tratamento automatizado, inclusive de perfil de crédito; informação clara sobre critérios, observado o segredo comercial | **fintech hipotética:** o escore não decide sozinho; revisão humana proposta |
| LGPD, art. 37 | registro das operações de tratamento pelo controlador e pelo operador | JSONL e MLflow registram as operações do pipeline (parcial: não registram acesso humano aos arquivos) |
| LGPD, art. 46 | medidas de segurança técnicas e administrativas, desde a concepção | Privacy by Design abaixo |
| Lei 12.414/2011, art. 7º-A | veda, na nota de crédito de banco de dados regido por essa lei, informações não vinculadas ao risco de crédito e as relacionadas, entre outras, a origem social e étnica, saúde, informação genética, **sexo** e convicções | **só se** a fintech hipotética operar no âmbito dessa lei (banco de dados de cadastro positivo); o modelo já exclui `SEX`, o que não elimina proxies (4.3) |

**Dois contextos.** No **acadêmico**, o projeto não decide sobre pessoas e não declara um regime jurídico; adota as salvaguardas como boa prática. A origem estrangeira e a disponibilidade pública do dataset **não** são tratadas como exclusão automática da LGPD nem como anonimização. No **hipotético**, as medidas abaixo são **propostas de governança** que um controlador avaliaria com seu jurídico e encarregado.

## Princípios e controles (art. 6º)

Cada evidência é um teste ou arquivo deste repositório; `tests/unit/test_governance_evidence.py` confere que todas as referências a testes existem.

| Princípio | Controle no projeto | Evidência | Lacuna e proposta (cenário hipotético) |
|---|---|---|---|
| Finalidade e adequação | uso restrito à estimativa de risco e à sustentação do modelo | `docs/governance.md` (contexto) | finalidade declarada ao titular em aviso de privacidade |
| Necessidade | `ID`, `SEX`, `AGE`, `MARRIAGE` fora do modelo | `artifacts/model/metadata.json` (`features.excluded`); `tests/unit/test_train.py::test_excluded_features_do_not_change_scores` | cópia demográfica separada, só para auditoria |
| Qualidade | contrato rejeita o lote inteiro antes da inferência | `tests/unit/test_contracts.py::test_hard_rule_rejects_batch`; `tests/integration/test_predict_cli.py::test_predict_invalid_batch_exit_3_leaves_output_untouched` | processo de correção na origem |
| Transparência | modelo linear (regressão logística) com coeficientes inspecionáveis; métricas e limites documentados | `docs/model.md` | **sem explicação individual**; propor motivos principais por decisão |
| Segurança | tracking só local, destinos remotos recusados, telemetria desligada, nenhuma conexão de rede | `tests/unit/test_tracking.py::test_non_local_or_escaping_uri_is_rejected`; `tests/unit/test_tracking.py::test_telemetry_disabled_by_package_outside_test_environment`; `tests/integration/test_run_batch_cli.py::test_run_batch_opens_no_network_connection` | criptografia em repouso, autenticação, segregação de ambientes |
| Prevenção | logs e artefatos sem IDs nem valores individuais; mensagens de exceção não gravadas | `tests/integration/test_run_batch_cli.py::test_logs_tags_and_artifacts_have_no_ids_or_unlisted_fields`; `tests/integration/test_run_batch_cli.py::test_unexpected_error_closes_run_failed_without_leaking_message`; `tests/unit/test_contracts.py::test_report_and_logs_hide_values_and_ids` | revisão periódica de saídas (ex.: a EDA, abaixo) |
| Não discriminação | atributos protegidos fora do modelo; auditoria por grupo com supressão de grupos pequenos | `tests/unit/test_fairness.py::test_assess_suppresses_below_100_and_compares_only_reported`; seção 4.3 | monitorar disparidades a cada lote |
| Livre acesso | — | — | canal do titular (art. 18) |
| Responsabilização | execuções correlacionadas por `batch_id` e `run_id`; hashes de dados e modelo | `tests/unit/test_observability.py::test_jsonl_keeps_only_allowed_fields_and_context`; `tests/unit/test_train.py::test_load_rejects_tampered_model` | registro de acesso humano e de decisões revisadas |

## Direitos do titular e revisão (arts. 18 e 20), cenário hipotético

O projeto não decide sobre pessoas; o fluxo é **proposto**, não implementado.

1. **Decisão:** o escore apoia a decisão; recusa ou redução de limite passa por regra de negócio e pode ser revista por pessoa habilitada.
2. **Pedido de revisão:** o titular solicita; um analista revê com os dados de entrada, o escore, o modelo (`model_sha256`) e o lote (`batch_id`), sem reexecutar sobre dados diferentes.
3. **Informação:** critérios principais em linguagem clara (variáveis de maior peso no modelo linear), ressalvado o segredo comercial.
4. **Acesso, correção e eliminação:** localizados pelo `ID` nos destinos individuais do inventário (partições, lotes, arquivos de predição); destinos agregados não contêm o titular.

## Retenção e descarte (arts. 15 e 16)

Prazos não são fixados aqui: em cada caso, **o prazo é definido pelo controlador conforme a obrigação legal ou regulatória aplicável**.

| Destino | Gatilho de término | Eliminação | O que pode permanecer |
|---|---|---|---|
| Dataset bruto e partições (`data/`) | finalidade atingida; fim do prazo; pedido do titular | apagar os arquivos e cópias | nada individual |
| Lotes simulados e inválido | fim da demonstração | regenerar sob demanda (`simulate`, `make-invalid`) | manifestos agregados |
| Arquivos de predição (`data/predictions/`) | fim do uso da decisão | apagar; são dado inferido vinculado ao `ID` | taxas agregadas no MLflow |
| Modelo (`artifacts/model/`) | substituição do modelo | apagar após o período de auditoria | metadados e métricas |
| `mlruns/`, `logs/`, `reports/` | fim do período de auditoria | apagar as pastas | relatório final agregado |

**Acadêmico:** após a avaliação da FIAP, eliminar `data/`, `artifacts/`, `mlruns/`, `logs/`, `reports/` e `build/` da máquina local, decisão e execução de quem opera ([operations.md](operations.md#9-limpeza)). O repositório versionado não contém dados.

## Controle de acesso e segurança (arts. 37 e 46)

| Perfil (hipotético) | Acesso |
|---|---|
| Ciência de dados | partições sem atributos demográficos; modelo; relatórios agregados |
| Operação | lotes de entrada, MLflow e logs (agregados) |
| Auditoria de vieses | cópia demográfica, só para métricas por grupo |
| Encarregado (DPO) | inventário, registro de operações e pedidos de titulares |

**Já protegido por padrão no projeto:** dados, modelos, banco de tracking, logs e relatórios fora do Git (testado); tracking e interface só locais; logs com campos de lista fixa. **Exigiria infraestrutura real:** autenticação e autorização por perfil, criptografia em repouso e em trânsito, trilha de acesso humano, backup e resposta a incidentes.

## Privacy by Design e by Default

Padrões efetivos, sem configuração adicional de quem opera:

| Padrão | Evidência |
|---|---|
| Nada de dados, modelos, banco de tracking, logs ou relatórios no Git | `.gitignore`; `tests/unit/test_governance_evidence.py::test_gitignore_protects_generated_and_personal_data` |
| Tracking só em SQLite dentro do projeto; URI remota recusada | `tests/integration/test_tracking_cli.py::test_tracking_check_remote_uri_exit_2` |
| Telemetria do MLflow e do Evidently desligada pelo pacote | `tests/unit/test_tracking.py::test_telemetry_disabled_by_package_outside_test_environment` |
| Atributos demográficos fora do modelo | `tests/unit/test_train.py::test_excluded_features_do_not_change_scores` |
| Lote inválido não chega ao modelo | `tests/integration/test_predict_cli.py::test_predict_invalid_batch_exit_3_leaves_output_untouched` |
| Logs, tags e artefatos só agregados | `tests/integration/test_run_batch_cli.py::test_logs_tags_and_artifacts_have_no_ids_or_unlisted_fields` |
| HTML do Evidently só em lotes ≥ 3.000 linhas | `tests/integration/test_run_batch_cli.py::test_evidently_html_attached_for_large_batch_without_ids` |
| Indicadores de unicidade só agregados | `tests/integration/test_privacy_cli.py::test_report_and_output_expose_no_individual_values` |

**Regra de células pequenas (nova, 4.2).** Saídas criadas a partir da Etapa 4 não publicam métricas de grupos com menos de 100 registros (aplicada na 4.3). **Lacuna registrada:** a EDA da Etapa 1 (`reports/eda/eda_summary.json` e tabelas de [dataset.md](dataset.md)) mantém mínimo, máximo e contagens de células pequenas; foi preservada para não alterar etapa fechada. Num cenário real, substituir extremos por quantis e suprimir células abaixo do limite.

## Limitações (4.2)

- As paráfrases legais são resumos de trabalho; o texto oficial prevalece.
- Retenção, perfis e revisão humana são propostas para o cenário hipotético; nada disso é implementado no código.
- O enquadramento da atividade acadêmica (art. 4º) não é decidido aqui.
- Os controles testados protegem a execução local; não cobrem a máquina, o sistema de arquivos nem backups de quem opera.

## Disparidades por grupo (4.3)

```bash
uv run --offline python -m credit_risk.main fairness
```

Avalia o **modelo e o limiar congelados** (0,5, de `metadata.json`, modelo verificado por SHA-256) na partição `evaluation` (6.003 linhas, validada pelo contrato de treino). Nada é retreinado, recalibrado nem mitigado. Saídas só agregadas em `reports/governance/group_metrics.csv` e `group_metrics.json` (não versionados).

**Regras fixadas antes de calcular as métricas** (os tamanhos dos grupos foram consultados só para saber quais seriam suprimidos):

- Grupos: `SEX`, faixas de `AGE` (21–29, 30–39, 40–49, 50+, as mesmas da 4.1), `MARRIAGE` e `EDUCATION`. **`EDUCATION` é usada pelo modelo; `SEX`, `AGE` e `MARRIAGE` não.**
- Grupo com menos de **100** registros: suprimido (aparece como `<100`, sem métricas), e não é agrupado com outros códigos.
- TPR e FNR exigem ao menos **30 positivos**; FPR, **30 negativos**; ROC-AUC, 30 de cada classe. Abaixo disso, a métrica fica vazia com o motivo "denominador insuficiente", nunca zero.
- Intervalos de 95% por bootstrap com **1.000 reamostragens da partição inteira**, percentis, seed 42; reamostragens em que a métrica fica indefinida são descartadas, e o número de válidas é registrado.
- Disparidade por atributo, só entre grupos reportados: **diferença com sinal entre o grupo de maior e o de menor valor pontual**, com o par fixado em todas as reamostragens (assim o intervalo pode cruzar o zero), e a razão menor/maior. A razão 0,8 ("regra dos 4/5") é **só referência de leitura, não critério legal nem limiar de alerta**.

Métricas: `default_rate` (inadimplência observada), `mean_score`, `calibration_gap` (score médio − inadimplência observada), `ppr` (proporção prevista como inadimplente), `tpr`, `fpr`, `fnr` e `roc_auc`. A ROC-AUC geral calculada pelo comando é 0,7587, igual à avaliação congelada (conferência independente da implementação).

### Resultados reais (2026-12-25)

| Atributo | Grupo | No modelo | n | Inadimplência | Score médio | Positivos previstos | TPR | FPR | ROC-AUC |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `SEX` | 1 (masc.) | não | 2.331 | 0,234 | 0,228 | 0,127 [0,113; 0,140] | 0,376 [0,336; 0,415] | 0,050 [0,040; 0,060] | 0,775 [0,750; 0,799] |
| | 2 (fem.) | não | 3.672 | 0,213 | 0,216 | 0,112 [0,102; 0,123] | 0,344 [0,312; 0,376] | 0,049 [0,041; 0,057] | 0,747 [0,726; 0,765] |
| `AGE` | 21–29 | não | 1.925 | 0,229 | 0,239 | 0,142 [0,126; 0,158] | 0,409 [0,365; 0,455] | 0,063 [0,051; 0,076] | 0,765 [0,738; 0,791] |
| | 30–39 | não | 2.247 | 0,207 | 0,209 | 0,098 [0,086; 0,110] | 0,326 [0,289; 0,369] | 0,038 [0,030; 0,047] | 0,757 [0,732; 0,782] |
| | 40–49 | não | 1.276 | 0,224 | 0,213 | 0,111 [0,093; 0,127] | 0,329 [0,275; 0,385] | 0,048 [0,035; 0,061] | 0,768 [0,739; 0,801] |
| | 50+ | não | 555 | 0,243 | 0,228 | 0,130 [0,101; 0,160] | 0,356 [0,278; 0,431] | 0,057 [0,035; 0,081] | 0,724 [0,671; 0,775] |
| `MARRIAGE` | 1 (casado) | não | 2.727 | 0,245 | 0,224 | 0,124 [0,112; 0,137] | 0,361 [0,324; 0,396] | 0,048 [0,038; 0,057] | 0,757 [0,734; 0,777] |
| | 2 (solteiro) | não | 3.190 | 0,202 | 0,219 | 0,113 [0,102; 0,125] | 0,357 [0,321; 0,394] | 0,052 [0,043; 0,061] | 0,765 [0,742; 0,785] |
| | 0, 3 | não | <100 cada | suprimidos (2 grupos, 86 registros) | | | | | |
| `EDUCATION` | 1 (pós-grad.) | **sim** | 2.149 | 0,189 | 0,191 | 0,075 [0,065; 0,087] | 0,285 [0,244; 0,330] | 0,026 [0,019; 0,034] | 0,773 [0,745; 0,800] |
| | 2 (universidade) | **sim** | 2.755 | 0,240 | 0,240 | 0,139 [0,126; 0,151] | 0,388 [0,349; 0,423] | 0,060 [0,050; 0,071] | 0,754 [0,733; 0,776] |
| | 3 (ensino médio) | **sim** | 1.003 | 0,253 | 0,245 | 0,158 [0,136; 0,179] | 0,398 [0,335; 0,456] | 0,076 [0,058; 0,094] | 0,721 [0,684; 0,758] |
| | 0, 4, 5, 6 | **sim** | <100 cada | suprimidos (4 grupos, 96 registros) | | | | | |
| Todos | | | 6.003 | 0,221 | 0,221 | 0,118 | 0,357 | 0,050 | 0,759 |

Disparidades (diferença maior − menor grupo, com intervalo; razão menor/maior):

| Atributo | Positivos previstos | TPR | FPR |
|---|---|---|---|
| `SEX` (1 − 2) | +0,015 [−0,002; 0,031]; razão 0,88 | +0,031 [−0,021; 0,083]; 0,92 | +0,001 [−0,011; 0,014]; 0,97 |
| `AGE` (21–29 − 30–39) | +0,045 [0,026; 0,064]; razão 0,68 | +0,083 [0,020; 0,142]; 0,80 | +0,026 [0,010; 0,040]; 0,59 |
| `MARRIAGE` | 1 − 2: +0,011 [−0,006; 0,028]; 0,91 | 1 − 2: +0,004 [−0,048; 0,056]; 0,99 | 2 − 1: +0,004 [−0,008; 0,017]; 0,92 |
| `EDUCATION` (3 − 1) | +0,082 [0,058; 0,104]; razão 0,48 | +0,113 [0,037; 0,186]; 0,72 | +0,050 [0,029; 0,068]; 0,35 |

### Leitura

- **`SEX` e `MARRIAGE`:** as diferenças de positivos previstos, TPR e FPR são pequenas e os intervalos cruzam o zero; não há evidência de disparidade nesta amostra, o que **não prova ausência de disparidade**.
- **`EDUCATION` (usada pelo modelo):** a maior disparidade. Ensino médio (3) é classificado como inadimplente 2,1 vezes mais que pós-graduação (1), e a FPR (bons pagadores marcados como risco) é quase 3 vezes maior (0,076 contra 0,026). Parte disso acompanha a inadimplência observada, maior no grupo 3 (0,253 contra 0,189), e a calibração média é próxima de zero nos três grupos; ainda assim, a diferença de FPR significa mais pessoas adimplentes desse grupo afetadas por um erro do modelo.
- **`AGE` (não usada pelo modelo):** 21–29 tem mais positivos previstos e FPR maior que 30–39, com intervalos que não cruzam o zero. Como a idade está fora do modelo, a diferença vem de outras variáveis associadas a ela, o que ilustra que **excluir o atributo não elimina a disparidade**. O grupo 50+ tem a menor ROC-AUC (0,724), com intervalo largo pelo tamanho menor.
- **Calibração por grupo:** o modelo subestima o risco de casados (`calibration_gap` −0,021 [−0,036; −0,007]) e superestima o de solteiros (+0,017 [0,004; 0,029]), sem usar `MARRIAGE`.
- A razão abaixo de 0,8 em `EDUCATION` e `AGE` é um sinal para investigação, não um veredito.

Diferenças entre grupos **não provam discriminação nem sua ausência**: podem refletir diferenças reais de risco, viés nos rótulos históricos ou variáveis que funcionam como proxy. A decisão sobre o que é aceitável cabe a uma revisão humana com contexto de negócio e jurídico.

### Mitigações possíveis (documentadas, não aplicadas)

| Opção | O que faz | Custo ou risco |
|---|---|---|
| Revisão humana perto do limiar | casos com score próximo de 0,5 passam por analista | custo operacional; consistência entre analistas |
| Monitoramento por grupo a cada lote | as mesmas métricas no `run-batch`, com alerta | exige atributos protegidos na operação, com acesso restrito (4.2) |
| Retirar ou generalizar `EDUCATION` | reduz o uso direto do atributo | pode perder desempenho e não remove proxies (como mostra `AGE`) |
| Reponderação ou restrição de equidade no treino | equilibra taxas de erro entre grupos | troca entre critérios de equidade incompatíveis entre si; exige novo treino e validação |
| Limiares por grupo | iguala TPR ou FPR | usa o atributo na decisão, o que pode ser vedado (ex.: Lei 12.414, art. 7º-A, para `SEX`) |

### Limitações (4.3)

- Uma única partição de 6.003 linhas; grupos de 555 a 3.672 registros. Intervalos largos em 50+ e `EDUCATION` 3.
- Com mais de dois grupos, o par comparado é escolhido pela própria estimativa pontual; o intervalo fixa o par, mas não corrige esse efeito de seleção (tende a favorecer diferenças maiores).
- Sem interseções (ex.: sexo × idade) e sem modelo explícito de proxies.
- Grupos suprimidos ficam fora da comparação; seus totais por atributo são publicados, e o tamanho de um grupo só seria dedutível se fosse o único suprimido do atributo (não é o caso aqui).
- Os rótulos são históricos (Taiwan, 2005) e podem carregar viés; métricas de erro herdam esse viés.
