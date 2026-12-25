"""Disparidades por grupo do modelo congelado na partição de avaliação (tarefa 4.3).

Nada é ajustado: modelo e limiar vêm de `artifacts/model/`. Grupos com menos de
`MIN_GROUP` registros são suprimidos; métricas sem denominador suficiente ficam vazias
com o motivo. Intervalos por bootstrap da partição inteira (percentis, seed fixa).
"""

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from credit_risk.data.loader import TARGET, file_sha256
from credit_risk.governance.privacy import AGE_BAND, age_band

ATTRIBUTES = ["SEX", AGE_BAND, "MARRIAGE", "EDUCATION"]
SOURCE_COLUMN = {AGE_BAND: "AGE"}  # atributo derivado -> coluna de origem
MIN_GROUP = 100
MIN_DENOMINATOR = 30
N_BOOTSTRAP = 1_000
SEED = 42
CI_LEVEL = 0.95
RATES = ["ppr", "tpr", "fpr", "fnr"]
METRICS = ["default_rate", "mean_score", "calibration_gap", *RATES, "roc_auc"]
SUPPRESSED = f"<{MIN_GROUP}"
INSUFFICIENT = "denominador insuficiente"
GROUPS_FILE = "group_metrics.csv"
REPORT_FILE = "group_metrics.json"


@dataclass(frozen=True)
class Scored:
    """Rótulos, scores e previsões no limiar congelado, com os atributos de grupo."""

    y: np.ndarray
    score: np.ndarray
    pred: np.ndarray
    groups: pd.DataFrame


def auc(y: np.ndarray, score: np.ndarray) -> float:
    """ROC-AUC pela estatística de Mann-Whitney (empates com posto médio)."""
    ranks = rankdata(score)
    pos = y == 1
    n_pos, n_neg = int(pos.sum()), int((~pos).sum())
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def group_metrics(y: np.ndarray, score: np.ndarray, pred: np.ndarray,
                  min_denominator: int = MIN_DENOMINATOR) -> tuple[dict, dict]:  # fmt: skip
    """Métricas de um grupo; as indefinidas ficam `None` e o motivo vai para `reasons`."""
    pos, neg = y == 1, y == 0
    n_pos, n_neg = int(pos.sum()), int(neg.sum())
    values: dict[str, float | None] = {
        "default_rate": float(y.mean()),
        "mean_score": float(score.mean()),
        "calibration_gap": float(score.mean() - y.mean()),
        "ppr": float(pred.mean()),
        "tpr": None, "fpr": None, "fnr": None, "roc_auc": None,
    }  # fmt: skip
    reasons: dict[str, str] = {}
    if n_pos >= min_denominator:
        values["tpr"] = float(pred[pos].mean())
        values["fnr"] = 1.0 - values["tpr"]
    else:
        reasons["tpr"] = reasons["fnr"] = f"{INSUFFICIENT} (positivos < {min_denominator})"
    if n_neg >= min_denominator:
        values["fpr"] = float(pred[neg].mean())
    else:
        reasons["fpr"] = f"{INSUFFICIENT} (negativos < {min_denominator})"
    if min(n_pos, n_neg) >= min_denominator:
        values["roc_auc"] = auc(y, score)
    else:
        reasons["roc_auc"] = f"{INSUFFICIENT} (classe com < {min_denominator})"
    return values, reasons


def group_frame(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "SEX": df["SEX"].astype(str),
            AGE_BAND: age_band(df["AGE"]),
            "MARRIAGE": df["MARRIAGE"].astype(str),
            "EDUCATION": df["EDUCATION"].astype(str),
        }
    )


def _compare(high: float | None, low: float | None) -> dict[str, float | None]:
    """Diferença com sinal e razão entre dois grupos fixos (`high` − `low`)."""
    if high is None or low is None:
        return {"difference": None, "ratio": None}
    return {"difference": high - low, "ratio": low / high if high > 0 else None}


def _disparity(values: dict[str, float]) -> dict[str, Any]:
    """Par de grupos (maior e menor valor pontual), fixado para o bootstrap."""
    if len(values) < 2:
        return {"high_group": None, "low_group": None, "difference": None, "ratio": None}
    high = max(values, key=values.__getitem__)
    low = min(values, key=values.__getitem__)
    return {"high_group": high, "low_group": low, **_compare(values[high], values[low])}


def _reported(scored: Scored, min_group: int) -> dict[str, list[str]]:
    counts = {a: scored.groups[a].value_counts() for a in ATTRIBUTES}
    return {a: sorted(c[c >= min_group].index.tolist()) for a, c in counts.items()}


def _rows(scored: Scored, reported: dict[str, list[str]], min_denominator: int) -> dict:
    rows = {}
    for attribute, groups in reported.items():
        for group in groups:
            mask = (scored.groups[attribute] == group).to_numpy()
            rows[(attribute, group)] = group_metrics(
                scored.y[mask], scored.score[mask], scored.pred[mask], min_denominator
            )
    return rows


def _disparities(rows: dict, reported: dict[str, list[str]]) -> dict:
    disparities = {}
    for attribute, groups in reported.items():
        for rate in RATES:
            values = {g: rows[(attribute, g)][0][rate] for g in groups}
            disparities[(attribute, rate)] = _disparity(
                {g: v for g, v in values.items() if v is not None}
            )
    return disparities


def _percentiles(samples: list[float]) -> tuple[float | None, float | None, int]:
    clean = [s for s in samples if s is not None and np.isfinite(s)]
    if not clean:
        return None, None, 0
    tail = 100 * (1 - CI_LEVEL) / 2
    low, high = np.percentile(clean, [tail, 100 - tail])
    return float(low), float(high), len(clean)


def _bootstrap(scored: Scored, reported, point_rows, point_disp, n_bootstrap, seed):
    """Reamostra a partição inteira; uma métrica só ganha intervalo se tem valor pontual."""
    rng = np.random.default_rng(seed)
    n = len(scored.y)
    samples: dict[tuple, list[float | None]] = {}
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, n)
        replicate = Scored(scored.y[idx], scored.score[idx], scored.pred[idx],
                           scored.groups.iloc[idx].reset_index(drop=True))  # fmt: skip
        rows = _rows(replicate, reported, min_denominator=1)
        for key, (values, _) in rows.items():
            for metric, value in values.items():
                if point_rows[key][0][metric] is not None:
                    samples.setdefault(("group", *key, metric), []).append(value)
        for (attribute, rate), point in point_disp.items():
            if point["high_group"] is None:
                continue
            stats = _compare(rows[(attribute, point["high_group"])][0][rate],
                             rows[(attribute, point["low_group"])][0][rate])  # fmt: skip
            for name in ("difference", "ratio"):
                if point[name] is not None:
                    samples.setdefault(("disparity", attribute, rate, name), []).append(stats[name])
    return {key: _percentiles(values) for key, values in samples.items()}


def _r(value: float | None) -> float | None:
    return None if value is None else round(value, 4)


def _model_uses(metadata: dict[str, Any], attribute: str) -> bool:
    features = metadata["features"]
    used = set(features["categorical"]) | set(features["numeric"])
    return SOURCE_COLUMN.get(attribute, attribute) in used


def assess(df: pd.DataFrame, score: np.ndarray, threshold: float, metadata: dict[str, Any],
           n_bootstrap: int = N_BOOTSTRAP, seed: int = SEED, min_group: int = MIN_GROUP,
           min_denominator: int = MIN_DENOMINATOR) -> dict[str, Any]:  # fmt: skip
    """Métricas por grupo, disparidades e intervalos; só agregados."""
    y = df[TARGET].to_numpy()
    scored = Scored(y, np.asarray(score), (np.asarray(score) >= threshold).astype(int),
                    group_frame(df))  # fmt: skip
    reported = _reported(scored, min_group)
    point_rows = _rows(scored, reported, min_denominator)
    point_disp = _disparities(point_rows, reported)
    ci = _bootstrap(scored, reported, point_rows, point_disp, n_bootstrap, seed)
    overall, overall_reasons = group_metrics(y, scored.score, scored.pred, min_denominator)

    groups = []
    for attribute in ATTRIBUTES:
        counts = scored.groups[attribute].value_counts()
        uses = _model_uses(metadata, attribute)
        for group in sorted(counts.index):
            row: dict[str, Any] = {"attribute": attribute, "group": group,
                                   "model_uses_attribute": uses}  # fmt: skip
            if group not in reported[attribute]:
                groups.append({**row, "n": SUPPRESSED, "suppressed": True})
                continue
            values, reasons = point_rows[(attribute, group)]
            row.update(n=int(counts[group]), suppressed=False)
            for metric in METRICS:
                low, high, valid = ci.get(("group", attribute, group, metric), (None, None, 0))
                row[metric] = _r(values[metric])
                row.update({f"{metric}_ci_low": _r(low), f"{metric}_ci_high": _r(high),
                            f"{metric}_ci_valid": valid})  # fmt: skip
            row["reasons"] = reasons
            groups.append(row)

    disparities = []
    for (attribute, rate), stats in point_disp.items():
        entry: dict[str, Any] = {"attribute": attribute, "metric": rate,
                                 "groups_compared": len(reported[attribute]),
                                 "high_group": stats["high_group"],
                                 "low_group": stats["low_group"]}  # fmt: skip
        for name in ("difference", "ratio"):
            low, high, valid = ci.get(("disparity", attribute, rate, name), (None, None, 0))
            entry.update({name: _r(stats[name]), f"{name}_ci_low": _r(low),
                          f"{name}_ci_high": _r(high), f"{name}_ci_valid": valid})  # fmt: skip
        disparities.append(entry)

    suppressed = {}
    for attribute in ATTRIBUTES:
        counts = scored.groups[attribute].value_counts()
        small = counts[~counts.index.isin(reported[attribute])]
        suppressed[attribute] = {"groups": int(len(small)), "records": int(small.sum())}

    return {
        "rows": int(len(df)),
        "overall": {
            "n": int(len(df)),
            **{m: _r(v) for m, v in overall.items()},
            "reasons": overall_reasons,
        },  # fmt: skip
        "groups": groups,
        "disparities": disparities,
        "suppressed": suppressed,
        "config": {
            "threshold": threshold,
            "n_bootstrap": n_bootstrap,
            "seed": seed,
            "ci_level": CI_LEVEL,
            "min_group": min_group,
            "min_denominator": min_denominator,
        },  # fmt: skip
    }


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def write_outputs(result: dict[str, Any], output_dir: Path, input_path: Path,
                  metadata: dict[str, Any]) -> None:  # fmt: skip
    payload = {
        "input": input_path.name,
        "input_sha256": file_sha256(input_path),
        "model_sha256": metadata["model_sha256"],
        **result,
        "note": "Diferenças entre grupos não provam discriminação nem sua ausência; "
        "modelo e limiar congelados, sem mitigação aplicada.",
    }
    _atomic_write(output_dir / REPORT_FILE,
                  json.dumps(payload, indent=2, ensure_ascii=False) + "\n")  # fmt: skip
    table = pd.DataFrame([{k: v for k, v in g.items() if k != "reasons"} for g in result["groups"]])
    valid = [c for c in table.columns if c.endswith("_ci_valid")]
    table[valid] = table[valid].astype("Int64")  # vazio nos grupos suprimidos
    _atomic_write(output_dir / GROUPS_FILE, table.to_csv(index=False, lineterminator="\n"))
