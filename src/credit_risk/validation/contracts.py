"""Contratos Pandera de treinamento e inferência (regras rígidas; ver docs/contracts.md).

Sem coerção de tipos, sem remoção ou preenchimento de linhas: o lote é aceito ou rejeitado
inteiro. Relatórios e logs são agregados por coluna/regra, sem valores nem identificadores.
"""

import logging
from dataclasses import dataclass, field
from typing import Any

import pandas as pd
import pandera.pandas as pa

from credit_risk.data.loader import (
    BILL_AMT_COLUMNS,
    ID_COLUMN,
    PAY_AMT_COLUMNS,
    PAY_STATUS_COLUMNS,
    TARGET,
)

logger = logging.getLogger(__name__)

TRAINING = "training"
INFERENCE = "inference"
BATCH_SCOPE = "lote"

# Domínios fechados: códigos documentados + códigos não documentados preservados da EDA
# (EDUCATION 0/5/6, MARRIAGE 0, PAY_* -2/0). Nenhum significado é atribuído a estes últimos.
CATEGORICAL_DOMAINS: dict[str, list[int]] = {
    "SEX": [1, 2],
    "EDUCATION": [0, 1, 2, 3, 4, 5, 6],
    "MARRIAGE": [0, 1, 2, 3],
    **{col: [-2, -1, 0, *range(1, 10)] for col in PAY_STATUS_COLUMNS},
}
TARGET_DOMAIN = [0, 1]
# Sem limites superiores nem mínimos observados: dados válidos com drift devem passar.
POSITIVE_COLUMNS = ["LIMIT_BAL", "AGE"]
UNBOUNDED_COLUMNS = [*BILL_AMT_COLUMNS, *PAY_AMT_COLUMNS]

# Nomes internos do Pandera -> nomes de regra estáveis usados em relatórios e logs.
_PANDERA_RULES = {
    "column_in_dataframe": "missing_column",
    "column_in_schema": "unexpected_column",
    "not_nullable": "not_null",
    "field_uniqueness": "unique",
}
_PANDERA_RULE_PREFIXES = {"dtype(": "dtype", "isin(": "domain", "greater_than(": "positive"}


class ContractViolationError(ValueError):
    """Lote rejeitado pelo contrato; carrega o relatório agregado."""

    def __init__(self, report: "ValidationReport") -> None:
        super().__init__(report.summary())
        self.report = report


@dataclass(frozen=True)
class Violation:
    column: str
    rule: str
    count: int


@dataclass(frozen=True)
class ValidationReport:
    contract: str
    rows: int
    violations: tuple[Violation, ...] = field(default_factory=tuple)

    @property
    def valid(self) -> bool:
        return not self.violations

    def summary(self) -> str:
        status = "VÁLIDO" if self.valid else "INVÁLIDO"
        lines = [f"Contrato {self.contract}: {status} ({self.rows} linhas)"]
        lines += [f"  regra={v.rule} coluna={v.column} falhas={v.count}" for v in self.violations]
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return {
            "contract": self.contract,
            "rows": self.rows,
            "valid": self.valid,
            "violations": [vars(v) for v in self.violations],
        }


def _int_column(checks: list[pa.Check] | None = None, **kwargs: Any) -> pa.Column:
    return pa.Column("int64", checks=checks or [], nullable=False, coerce=False, **kwargs)


def _build_schema(contract: str, target_required: bool) -> pa.DataFrameSchema:
    columns: dict[str, pa.Column] = {ID_COLUMN: _int_column(unique=True)}
    columns |= {col: _int_column([pa.Check.gt(0)]) for col in POSITIVE_COLUMNS}
    columns |= {
        col: _int_column([pa.Check.isin(domain)]) for col, domain in CATEGORICAL_DOMAINS.items()
    }
    columns |= {col: _int_column() for col in UNBOUNDED_COLUMNS}
    columns[TARGET] = _int_column([pa.Check.isin(TARGET_DOMAIN)], required=target_required)
    return pa.DataFrameSchema(
        columns,
        checks=[pa.Check(lambda df: len(df) > 0, name="non_empty")],
        strict=True,
        coerce=False,
        name=contract,
    )


SCHEMAS = {
    TRAINING: _build_schema(TRAINING, target_required=True),
    INFERENCE: _build_schema(INFERENCE, target_required=False),
}


def _rule_name(check: str) -> str:
    for prefix, rule in _PANDERA_RULE_PREFIXES.items():
        if check.startswith(prefix):
            return rule
    return _PANDERA_RULES.get(check, check)


def _aggregate(failure_cases: pd.DataFrame) -> tuple[Violation, ...]:
    """Conta falhas por coluna/regra; descarta valores (failure_case) e índices."""
    rows = []
    for record in failure_cases.to_dict("records"):
        rule = _rule_name(str(record["check"]))
        if rule in {"missing_column", "unexpected_column"}:
            column = str(record["failure_case"])  # aqui o "valor" é o nome da coluna
        elif record["schema_context"] == "DataFrameSchema":
            column = BATCH_SCOPE
        else:
            column = str(record["column"])
        rows.append((column, rule))
    counts = pd.Series(rows, dtype="object").value_counts(sort=False)
    return tuple(Violation(column, rule, int(n)) for (column, rule), n in sorted(counts.items()))


def validate_batch(df: pd.DataFrame, contract: str) -> ValidationReport:
    """Valida o lote inteiro (lazy) sem modificá-lo e registra log agregado."""
    try:
        SCHEMAS[contract].validate(df, lazy=True, inplace=False)
        report = ValidationReport(contract=contract, rows=len(df))
    except pa.errors.SchemaErrors as exc:
        violations = _aggregate(exc.failure_cases)
        report = ValidationReport(contract=contract, rows=len(df), violations=violations)
    _log(report)
    return report


def assert_valid(df: pd.DataFrame, contract: str) -> ValidationReport:
    report = validate_batch(df, contract)
    if not report.valid:
        raise ContractViolationError(report)
    return report


def _log(report: ValidationReport) -> None:
    if report.valid:
        logger.info("contrato=%s status=valido linhas=%d", report.contract, report.rows)
        return
    for v in report.violations:
        logger.warning(
            "contrato=%s status=invalido regra=%s coluna=%s falhas=%d",
            report.contract,
            v.rule,
            v.column,
            v.count,
        )
