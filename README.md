# credit-risk-ml-reliability

Tech Challenge FIAP MLET — Fase 4. Sustentação de um modelo de risco de crédito: bloquear ingestão inválida (contratos de dados), detectar data drift e concept drift, observar o pipeline (logs e MLflow local) e documentar governança (LGPD) e causalidade.

> **Estado:** Etapa 0 (fundação) em andamento. Nenhum critério da rubrica verificado. Ver [docs/entrega.md](docs/entrega.md).

## Documentos

- [PROJECT_PLAN.md](PROJECT_PLAN.md) — backlog, orçamento e marcos
- [ARCHITECTURE.md](ARCHITECTURE.md) — decisões de arquitetura, fluxo e contratos
- [docs/entrega.md](docs/entrega.md) — rastreabilidade da rubrica e evidências
- [docs/time-tracking.md](docs/time-tracking.md) — horas planejadas e realizadas

## Pré-requisitos

- Python 3.12 (`requires-python = ">=3.12,<3.13"`)
- [uv](https://docs.astral.sh/uv/)

## Setup

Passo **online** (executado uma única vez por Marcelo, para resolver e baixar dependências):

```bash
uv lock --python 3.12
uv sync --python 3.12
```

Passos **offline** (após o setup; validados em 2026-12-21, macOS x86_64):

```bash
uv run --offline pytest
uv run --offline ruff check .
uv lock --offline --check
uv sync --offline --locked --dry-run
```

Versões principais fixadas em `uv.lock` (142 pacotes): Python 3.12.2, pandas 2.3.3, numpy 2.5.5, scikit-learn 1.10.0, pandera 0.37.1, evidently 0.7.23, scipy 1.18.1, mlflow 3.19.0, pytest 9.2.0, ruff 0.17.8.

> pandas está restrito a `<3`: evidently 0.7.23 importa uma API interna removida no pandas 3 (`ImportError: infer_dtype_from_object`).

## Estrutura

```text
src/credit_risk/     código do pacote
tests/unit/          testes unitários
tests/integration/   testes de integração (a criar)
docs/                rastreabilidade, horas e documentação complementar
data/, artifacts/, reports/, logs/, mlruns/   saídas locais, fora do versionamento
```

## Dataset

PENDENTE (tarefa 0.4). Candidato: UCI Default of Credit Card Clients; origem, licença e hash a validar.

## Execução, monitoramento e drift

PENDENTE (etapas 1–3).

## Governança (LGPD) e causalidade

PENDENTE (etapa 4).

## Vídeo STAR

PENDENTE (Marcelo).
