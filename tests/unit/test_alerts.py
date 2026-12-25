import pandas as pd
import pytest

from credit_risk.monitoring import alerts
from credit_risk.monitoring.drift import CATEGORICAL, NUMERIC


def _row(feature: str, psi: float, drift: bool, ks_reject: object, kind: str = NUMERIC) -> dict:
    return {"feature": feature, "type": kind, "psi": psi, "drift": drift, "ks_reject": ks_reject}


@pytest.mark.parametrize(
    ("psi", "expected"),
    [
        (0.10, alerts.WARNING),
        (0.2499, alerts.WARNING),
        (0.25, alerts.CRITICAL),
        (0.4, alerts.CRITICAL),
    ],
)
def test_drift_severity_follows_frozen_psi_levels(psi: float, expected: str) -> None:
    (alert,) = alerts.drift_alerts(pd.DataFrame([_row("LIMIT_BAL", psi, True, True)]))
    assert (alert.severity, alert.signal, alert.feature, alert.value) == (
        expected, "data_drift", "LIMIT_BAL", psi,
    )  # fmt: skip


def test_ks_without_magnitude_is_info_only_below_moderate_psi() -> None:
    table = pd.DataFrame(
        [
            _row("BILL_AMT1", 0.0999, False, True),  # KS rejeita, PSI < 0,10 -> INFO
            _row("BILL_AMT2", 0.12, False, False),  # PSI alto sem KS: não é drift pela regra
            _row("BILL_AMT3", 0.01, False, False),
            _row("PAY_0", 0.05, False, None, CATEGORICAL),
        ]
    )
    (alert,) = alerts.drift_alerts(table)
    assert (alert.severity, alert.signal, alert.feature) == (
        alerts.INFO, "ks_without_magnitude", "BILL_AMT1",
    )  # fmt: skip


def test_numpy_booleans_from_drift_table_are_handled() -> None:
    table = pd.DataFrame([_row("BILL_AMT1", 0.01, False, True)]).astype({"ks_reject": bool})
    assert [a.severity for a in alerts.drift_alerts(table)] == [alerts.INFO]


@pytest.mark.parametrize(
    ("delta", "fires"), [(-0.0499, False), (-0.05, True), (-0.2, True), (None, False)]
)
def test_roc_auc_drop_is_warning_only(delta: float | None, fires: bool) -> None:
    found = alerts.performance_alerts(delta, "sintético")
    assert [(a.severity, a.label_source) for a in found] == (
        [(alerts.WARNING, "sintético")] if fires else []
    )


@pytest.mark.parametrize(("free_gb", "fires"), [(0.999, True), (1.0, False), (50.0, False)])
def test_disk_threshold(free_gb: float, fires: bool) -> None:
    assert [a.severity for a in alerts.disk_alert(free_gb)] == ([alerts.WARNING] if fires else [])


def test_summary_counts_and_max_level() -> None:
    found = [alerts.unavailable_alert("labels_unavailable", "x"),
             alerts.contract_alert(2, 7), *alerts.performance_alerts(-0.1, None)]  # fmt: skip
    assert alerts.summarize(found) == {
        "alerts_info": 1.0, "alerts_warning": 1.0, "alerts_critical": 1.0, "alert_max_level": 3.0,
    }  # fmt: skip
    assert alerts.max_severity(found) == alerts.CRITICAL
    assert alerts.summarize([])["alert_max_level"] == 0.0
    assert alerts.max_severity([]) == "NONE"


def test_alert_dict_omits_empty_fields() -> None:
    assert alerts.pipeline_failure_alert("drift", "OSError").to_dict() == {
        "severity": "CRITICAL", "signal": "pipeline_failure",
        "criterion": "etapa drift falhou (OSError)",
    }  # fmt: skip
