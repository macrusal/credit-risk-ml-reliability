"""Relatórios Evidently de data drift por cenário simulado (tarefa 2.5).

PSI com limite 0,10 nas 20 features do modelo, para o HTML mostrar valor e limite no mesmo
critério de magnitude da tarefa 2.4. A decisão de drift do projeto continua sendo a regra
combinada KS + PSI de `monitoring.drift`.
"""

import json
import os
import tempfile
from importlib.metadata import version
from pathlib import Path
from typing import Any

import pandas as pd
from evidently import DataDefinition, Dataset, Report
from evidently.presets import DataDriftPreset

from credit_risk.data.loader import TARGET, file_sha256
from credit_risk.data.preprocessing import CATEGORICAL_FEATURES, NUMERIC_FEATURES
from credit_risk.monitoring.drift import PSI_MODERATE
from credit_risk.monitoring.scenario_report import MonitoringInputError, load_scenario
from credit_risk.validation.contracts import INFERENCE, TRAINING, assert_valid

FEATURES = [*NUMERIC_FEATURES, *CATEGORICAL_FEATURES]
METHOD = "psi"
THRESHOLD = PSI_MODERATE
HTML_FILE = "evidently.html"
JSON_FILE = "evidently.json"
TABLE_FILE = "evidently_drift.csv"
SUMMARY_FILE = "evidently_summary.csv"
VALUE_DRIFT = "evidently:metric_v2:ValueDrift"
DRIFTED_COUNT = "evidently:metric_v2:DriftedColumnsCount"


def _definition() -> DataDefinition:
    return DataDefinition(
        numerical_columns=NUMERIC_FEATURES, categorical_columns=CATEGORICAL_FEATURES
    )


def build_report(reference: pd.DataFrame, batch: pd.DataFrame) -> Any:
    """Snapshot Evidently do lote contra a referência, só com as features do modelo."""
    preset = DataDriftPreset(
        columns=FEATURES,
        num_method=METHOD,
        cat_method=METHOD,
        num_threshold=THRESHOLD,
        cat_threshold=THRESHOLD,
    )
    current = Dataset.from_pandas(batch[FEATURES], data_definition=_definition())
    baseline = Dataset.from_pandas(reference[FEATURES], data_definition=_definition())
    return Report([preset]).run(current, baseline)


def drift_rows(snapshot: dict[str, Any]) -> pd.DataFrame:
    """Uma linha por feature: método, valor do PSI do Evidently, limite e se há drift."""
    rows = [
        {
            "feature": metric["config"]["column"],
            "method": metric["config"]["method"],
            "value": round(float(metric["value"]), 6),
            "threshold": metric["config"]["threshold"],
        }
        for metric in snapshot["metrics"]
        if metric["config"]["type"] == VALUE_DRIFT
    ]
    table = pd.DataFrame(rows, columns=["feature", "method", "value", "threshold"])
    table["drift"] = table["value"] >= table["threshold"]
    return table.set_index("feature").loc[FEATURES].reset_index()


def drifted_share(snapshot: dict[str, Any]) -> dict[str, float]:
    metric = next(m for m in snapshot["metrics"] if m["config"]["type"] == DRIFTED_COUNT)
    return {"count": int(metric["value"]["count"]), "share": round(metric["value"]["share"], 4)}


def _html(snapshot: Any) -> str:
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / HTML_FILE
        snapshot.save_html(str(path))
        return path.read_text("utf-8")


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def report_scenarios(
    scenarios: list[str], reference_path: Path, simulation_dir: Path, output_dir: Path
) -> list[dict[str, Any]]:
    """Gera tudo em memória antes de gravar: uma falha não deixa saída parcial."""
    if not reference_path.is_file():
        raise MonitoringInputError(f"Referência não encontrada: {reference_path}")
    reference = pd.read_csv(reference_path)
    assert_valid(reference, TRAINING)
    outputs: dict[str, tuple[str, str, pd.DataFrame]] = {}
    summary: list[dict[str, Any]] = []
    for scenario in scenarios:
        batch, manifest = load_scenario(simulation_dir, scenario)
        assert_valid(batch.drop(columns=[TARGET]), INFERENCE)
        snapshot = build_report(reference, batch)
        data = snapshot.dict()
        table = drift_rows(data)
        share = drifted_share(data)
        outputs[scenario] = (
            _html(snapshot),
            json.dumps(data, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
            table,
        )
        summary.append(
            {
                "scenario": scenario,
                "period": manifest.get("period"),
                "method": METHOD,
                "threshold": THRESHOLD,
                "features_with_drift": share["count"],
                "drift_share": share["share"],
                "drift_features": ";".join(table.loc[table["drift"], "feature"]),
                "max_value": float(table["value"].max()),
                "reference_sha256": file_sha256(reference_path),
                "batch_sha256": manifest["output"]["sha256"],
                "evidently": version("evidently"),
            }
        )
    for scenario, (html, snapshot_json, table) in outputs.items():
        _atomic_write(output_dir / scenario / HTML_FILE, html)
        _atomic_write(output_dir / scenario / JSON_FILE, snapshot_json)
        _atomic_write(
            output_dir / scenario / TABLE_FILE, table.to_csv(index=False, lineterminator="\n")
        )
    _atomic_write(
        output_dir / SUMMARY_FILE, pd.DataFrame(summary).to_csv(index=False, lineterminator="\n")
    )
    return summary
