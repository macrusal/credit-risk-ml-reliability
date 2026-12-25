"""Matriz de severidade dos alertas (tarefa 3.3), com os critérios congelados da Etapa 2.

Alertas descrevem o lote e o ambiente; não mudam o código de saída de uma execução que
terminou tecnicamente bem. Funções puras: recebem resultados já calculados.
"""

from dataclasses import asdict, dataclass
from typing import Any

import pandas as pd

from credit_risk.monitoring.drift import NUMERIC, PSI_MODERATE, PSI_SIGNIFICANT
from credit_risk.monitoring.scenario_report import ROC_AUC_DROP

INFO, WARNING, CRITICAL = "INFO", "WARNING", "CRITICAL"
LEVELS = {INFO: 1, WARNING: 2, CRITICAL: 3}
DISK_MIN_FREE_GB = 1.0  # decisão operacional da 3.3, não vem da Etapa 2


@dataclass(frozen=True)
class Alert:
    severity: str
    signal: str
    criterion: str
    value: float | None = None
    threshold: float | None = None
    feature: str | None = None
    label_source: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {key: value for key, value in asdict(self).items() if value is not None}


def contract_alert(violated_rules: int, violation_count: int) -> Alert:
    return Alert(CRITICAL, "contract_violation", "qualquer regra rígida do contrato violada",
                 float(violation_count), 0.0)  # fmt: skip


def pipeline_failure_alert(stage: str, error_class: str) -> Alert:
    return Alert(CRITICAL, "pipeline_failure", f"etapa {stage} falhou ({error_class})")


def drift_alerts(table: pd.DataFrame) -> list[Alert]:
    """Drift pela regra combinada da 2.4: CRITICAL com PSI >= 0,25, WARNING abaixo disso.

    KS rejeitado depois de Holm sem PSI relevante (< 0,10) vira INFO: diferença estatística
    sem magnitude. PSI >= 0,10 sem rejeição do KS não é drift pela regra e não gera alerta.
    """
    alerts: list[Alert] = []
    for row in table.to_dict("records"):
        psi = float(row["psi"])
        if row["drift"]:
            severity = CRITICAL if psi >= PSI_SIGNIFICANT else WARNING
            threshold = PSI_SIGNIFICANT if severity == CRITICAL else PSI_MODERATE
            alerts.append(Alert(severity, "data_drift", "regra combinada KS+Holm e PSI (2.4)",
                                psi, threshold, row["feature"]))  # fmt: skip
        elif row["type"] == NUMERIC and bool(row["ks_reject"]) and psi < PSI_MODERATE:
            alerts.append(Alert(INFO, "ks_without_magnitude", "KS rejeitado após Holm, PSI < 0,10",
                                psi, PSI_MODERATE, row["feature"]))  # fmt: skip
    return alerts


def performance_alerts(delta_roc_auc: float | None, label_source: str | None) -> list[Alert]:
    """Queda de ROC-AUC >= 0,05 contra a avaliação: WARNING (sem nível CRITICAL congelado)."""
    if delta_roc_auc is None or delta_roc_auc > -ROC_AUC_DROP:
        return []
    return [Alert(WARNING, "roc_auc_drop", "queda de ROC-AUC >= 0,05 contra a avaliação (2.4)",
                  delta_roc_auc, -ROC_AUC_DROP, label_source=label_source)]  # fmt: skip


def unavailable_alert(signal: str, criterion: str) -> Alert:
    return Alert(INFO, signal, criterion)


def disk_alert(free_gb: float) -> list[Alert]:
    if free_gb >= DISK_MIN_FREE_GB:
        return []
    return [Alert(WARNING, "low_disk", "espaço livre em disco < 1 GB (decisão operacional)",
                  round(free_gb, 3), DISK_MIN_FREE_GB)]  # fmt: skip


def artifacts_alert(writable: bool) -> list[Alert]:
    if writable:
        return []
    return [Alert(CRITICAL, "artifacts_not_writable", "armazenamento de artefatos não gravável")]


def summarize(alerts: list[Alert]) -> dict[str, float]:
    counts = {f"alerts_{s.lower()}": float(sum(a.severity == s for a in alerts)) for s in LEVELS}
    return {
        **counts,
        "alert_max_level": float(max((LEVELS[a.severity] for a in alerts), default=0)),
    }


def max_severity(alerts: list[Alert]) -> str:
    return max((a.severity for a in alerts), key=LEVELS.__getitem__, default="NONE")
