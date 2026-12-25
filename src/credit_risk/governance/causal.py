"""Experimento contrafactual pareado sobre o modelo congelado (tarefa 4.4).

Intervenção nas entradas (`PAY_AMT*` reduzidos em δ) aplicada aos mesmos registros; mede a
mudança na saída do modelo, não na inadimplência real. Desenho fixado antes da execução
(docs/causal-analysis.md): δ, seed, reamostragens, placebo e controle negativo.
"""

import json
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from credit_risk.data.loader import PAY_AMT_COLUMNS, file_sha256
from credit_risk.validation.contracts import INFERENCE, assert_valid

PRIMARY_DELTA = 0.30
SENSITIVITY_DELTAS = (0.10, 0.50)
NEGATIVE_CONTROL_COLUMNS = ["AGE"]  # fora do modelo: efeito esperado exatamente 0
N_BOOTSTRAP = 1_000
SEED = 42
CI_LEVEL = 0.95
QUANTILES = (0.05, 0.50, 0.95)
REPORT_FILE = "causal_effect.json"
NOTE = (
    "Efeito de uma intervenção nas entradas sobre a saída do modelo congelado, nos mesmos "
    "registros; não identifica efeito causal sobre a inadimplência real."
)


def intervene(df: pd.DataFrame, delta: float, columns: list[str]) -> pd.DataFrame:
    """Cópia com `columns` × (1 − δ), arredondadas ao inteiro mais próximo."""
    if not 0 <= delta < 1:
        raise ValueError(f"δ fora de [0, 1): {delta}")
    out = df.copy()
    for column in columns:
        out[column] = np.rint(df[column].to_numpy() * (1 - delta)).astype("int64")
    return out


def paired_effect(before: np.ndarray, after: np.ndarray, threshold: float) -> dict[str, Any]:
    diff = after - before
    pred_before, pred_after = before >= threshold, after >= threshold
    return {
        "mean_score_before": float(before.mean()),
        "mean_score_after": float(after.mean()),
        "mean_score_diff": float(diff.mean()),
        "ppr_before": float(pred_before.mean()),
        "ppr_after": float(pred_after.mean()),
        "ppr_diff": float(pred_after.mean() - pred_before.mean()),
        "flips_to_positive": int((~pred_before & pred_after).sum()),
        "flips_to_negative": int((pred_before & ~pred_after).sum()),
        **{f"diff_q{int(q * 100):02d}": float(np.quantile(diff, q)) for q in QUANTILES},
    }


def _bootstrap(before: np.ndarray, after: np.ndarray, threshold: float,
               n_bootstrap: int, seed: int) -> dict[str, list[float]]:  # fmt: skip
    """Reamostra os registros; antes e depois ficam pareados em cada réplica."""
    rng = np.random.default_rng(seed)
    diff = after - before
    pred_diff = (after >= threshold).astype(int) - (before >= threshold).astype(int)
    n = len(diff)
    means, pprs = np.empty(n_bootstrap), np.empty(n_bootstrap)
    for b in range(n_bootstrap):
        idx = rng.integers(0, n, n)
        means[b], pprs[b] = diff[idx].mean(), pred_diff[idx].mean()
    tail = 100 * (1 - CI_LEVEL) / 2
    return {
        "mean_score_diff": [float(v) for v in np.percentile(means, [tail, 100 - tail])],
        "ppr_diff": [float(v) for v in np.percentile(pprs, [tail, 100 - tail])],
    }


def _r(value: Any) -> Any:
    return round(value, 6) if isinstance(value, float) else value


def run_experiment(
    df: pd.DataFrame,
    score: Callable[[pd.DataFrame], np.ndarray],
    threshold: float,
    n_bootstrap: int = N_BOOTSTRAP,
    seed: int = SEED,
) -> dict[str, Any]:
    """Placebo, controle negativo, intervenção principal e sensibilidade, só agregados."""
    baseline = np.asarray(score(df))
    conditions = [
        ("placebo", 0.0, PAY_AMT_COLUMNS),
        ("controle_negativo", PRIMARY_DELTA, NEGATIVE_CONTROL_COLUMNS),
        ("principal", PRIMARY_DELTA, PAY_AMT_COLUMNS),
        *((f"sensibilidade_{d:.2f}", d, PAY_AMT_COLUMNS) for d in SENSITIVITY_DELTAS),
    ]
    results = []
    for name, delta, columns in conditions:
        treated = intervene(df, delta, columns)
        assert_valid(treated, INFERENCE)  # o contrafactual continua um lote válido
        after = np.asarray(score(treated))
        effect = paired_effect(baseline, after, threshold)
        ci = _bootstrap(baseline, after, threshold, n_bootstrap, seed)
        entry = {"condition": name, "delta": delta, "columns": columns}
        entry.update({k: _r(v) for k, v in effect.items()})
        for metric, (low, high) in ci.items():
            entry[f"{metric}_ci_low"], entry[f"{metric}_ci_high"] = _r(low), _r(high)
        results.append(entry)
    return {
        "rows": int(len(df)),
        "threshold": threshold,
        "conditions": results,
        "config": {
            "primary_delta": PRIMARY_DELTA,
            "sensitivity_deltas": list(SENSITIVITY_DELTAS),
            "negative_control_columns": NEGATIVE_CONTROL_COLUMNS,
            "n_bootstrap": n_bootstrap,
            "seed": seed,
            "ci_level": CI_LEVEL,
        },  # fmt: skip
    }


def write_report(result: dict[str, Any], output_dir: Path, input_path: Path,
                 model_sha256: str) -> Path:  # fmt: skip
    payload = {"input": input_path.name, "input_sha256": file_sha256(input_path),
               "model_sha256": model_sha256, **result, "note": NOTE}  # fmt: skip
    path = output_dir / REPORT_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    return path
