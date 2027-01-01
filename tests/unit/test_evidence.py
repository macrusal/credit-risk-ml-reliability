"""As evidências publicadas em docs/evidence/ são só agregados, com estrutura conhecida.

Cada arquivo tem colunas ou chaves fixas. Campos por registro (ID, score, predição), caminhos
locais, séries longas e grupos com menos de 100 registros são recusados. HTML do Evidently não é
publicado (mínimos, máximos e células pequenas; ver docs/evidence/README.md). As capturas são só as
aprovadas, em PNG sem metadados; o conteúdo visual foi revisado por Marcelo, não por teste.
"""

import csv
import json
import re
import struct
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
EVIDENCE = ROOT / "docs" / "evidence"
SCENARIOS = ("control", "data_drift_light", "data_drift_strong", "concept_drift")
MIN_GROUP = 100
MAX_LIST = 50  # a maior lista legítima tem 20 itens (seeds); um lote tem 3.000 linhas
RECORD_FIELDS = {"ID", "id", "score", "prediction", "index", "row_id"}
LOCAL_PATH = re.compile(r"/Users/|/home/|[A-Za-z]:\\|file://")
SECRET = re.compile(r"(?i)(api[_-]?key|token|password|secret)\s*[:=]")
IMAGES = (
    "img/evidently-m3-drift.png",
    "img/mlflow-demo-runs.png",
    "img/mlflow-run-alerts.png",
    "img/mlflow-run-metrics.png",
    "img/mlflow-runs-comparison.png",
)  # capturas revisadas e aprovadas por Marcelo
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
PNG_METADATA = {b"tEXt", b"iTXt", b"zTXt", b"eXIf", b"tIME"}
MAX_IMAGE_BYTES = 1_000_000
HEX32 = re.compile(r"[0-9a-f]{32}")
DEMO_ID = re.compile(r"demo-\d{8}T\d{6}Z")

GROUP_METRICS = (
    "default_rate",
    "mean_score",
    "calibration_gap",
    "ppr",
    "tpr",
    "fpr",
    "fnr",
    "roc_auc",
)

CSV_COLUMNS = {
    "drift/summary.csv": "scenario,period,label_source,rows,features_with_drift,drift_features,"
    "max_psi,roc_auc,delta_roc_auc,recall,observed_default_rate,predicted_default_rate,"
    "segment_mean_score,segment_default_rate",
    "drift/evidently_summary.csv": "scenario,period,method,threshold,features_with_drift,"
    "drift_share,drift_features,max_value,reference_sha256,batch_sha256,evidently",
    "drift/sensitivity/runs.csv": "seed,scenario,period,label_source,features_with_drift,"
    "drift_features,LIMIT_BAL_drift,PAY_AMT1_drift,other_features_drift,max_psi,roc_auc,"
    "delta_roc_auc,roc_auc_drop_indicator,default_rate",
    "drift/sensitivity/summary.csv": "scenario,period,label_source,seeds,any_drift_rate,"
    "LIMIT_BAL_detection_rate,PAY_AMT1_detection_rate,both_targets_rate,other_features_rate,"
    "roc_auc_drop_rate,roc_auc_min,roc_auc_median,roc_auc_max",
    "observability/demo_summary.csv": "role,batch_name,batch_id,run_id,mlflow_status,exit_code,"
    "expected_exit,pipeline_status,expected_pipeline_status,observability_status,"
    "alert_max_severity,alerts_critical,alerts_warning,alerts_info,drift_features,roc_auc,"
    "delta_roc_auc,label_source,matches_expected,demo_id",
    "governance/group_metrics.csv": "attribute,group,model_uses_attribute,n,suppressed,"
    + ",".join(f"{m}{s}" for m in GROUP_METRICS for s in ("", "_ci_low", "_ci_high", "_ci_valid")),
}
for _s in SCENARIOS:
    CSV_COLUMNS[f"drift/{_s}/drift_stats.csv"] = (
        "feature,type,bins,psi,psi_level,ks_statistic,ks_pvalue,ks_pvalue_holm,ks_reject,drift,"
        "n_reference,n_batch"
    )
    CSV_COLUMNS[f"drift/{_s}/evidently_drift.csv"] = "feature,method,value,threshold,drift"

JSON_KEYS = {
    "drift/config.json": {"reference", "model", "scenarios", "parameters",
                          "roc_auc_drop_indicator", "versions"},
    "drift/sensitivity/config.json": {"seeds", "rows", "official_seed", "note", "scenarios",
                                      "source", "reference", "model", "parameters", "versions"},
    "observability/demo_summary.json": {"demo_id", "batches"},
    "governance/reidentification.json": {"input", "input_sha256", "age_bands",
                                         "quasi_identifiers", "results", "note"},
    "governance/group_metrics.json": {"input", "input_sha256", "model_sha256", "rows", "overall",
                                      "groups", "disparities", "suppressed", "config", "note"},
    "governance/causal_effect.json": {"input", "input_sha256", "model_sha256", "rows",
                                      "threshold", "conditions", "config", "note"},
}  # fmt: skip
for _s in SCENARIOS:
    JSON_KEYS[f"drift/{_s}/metrics.json"] = {
        "scenario", "period", "label_source", "batch_sha256", "metrics", "baseline_evaluation",
        "delta_vs_baseline", "roc_auc_drop_indicator", "segment", "drift_features",
    }  # fmt: skip
# M4 declara que os rótulos são sintéticos.
JSON_KEYS["drift/concept_drift/metrics.json"] |= {"metrics_note"}

DATA_FILES = sorted({*CSV_COLUMNS, *JSON_KEYS})


def leaks(text: str) -> list[str]:
    """Caminhos locais e padrões de segredo encontrados no texto."""
    return [m.group(0) for pattern in (LOCAL_PATH, SECRET) for m in pattern.finditer(text)]


def _published() -> list[str]:
    return sorted(p.relative_to(EVIDENCE).as_posix() for p in EVIDENCE.rglob("*") if p.is_file())


def _walk(value: object, key: str = ""):
    """Pares (chave, valor) de todo o JSON, inclusive listas."""
    if isinstance(value, dict):
        for k, v in value.items():
            yield k, v
            yield from _walk(v, k)
    elif isinstance(value, list):
        for v in value:
            yield from _walk(v, key)


def _json(name: str) -> dict:
    return json.loads((EVIDENCE / name).read_text("utf-8"))


def _csv(name: str) -> list[dict[str, str]]:
    with (EVIDENCE / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _png_chunks(data: bytes) -> list[bytes]:
    chunks, i = [], len(PNG_SIGNATURE)
    while i < len(data):
        size, kind = struct.unpack(">I4s", data[i : i + 8])
        chunks.append(kind)
        i += 12 + size  # tamanho, tipo, dados e CRC
    return chunks


def test_only_listed_files_are_published() -> None:
    allowed = {*DATA_FILES, *IMAGES, "README.md"}
    unexpected = [p for p in _published() if p not in allowed]
    assert unexpected == [], f"arquivos fora da lista aprovada: {unexpected}"
    assert [f for f in (*DATA_FILES, *IMAGES) if not (EVIDENCE / f).is_file()] == []


@pytest.mark.parametrize("name", IMAGES)
def test_images_are_small_png_without_metadata(name: str) -> None:
    data = (EVIDENCE / name).read_bytes()
    assert data.startswith(PNG_SIGNATURE)
    assert len(data) <= MAX_IMAGE_BYTES
    chunks = _png_chunks(data)
    assert chunks[0] == b"IHDR" and chunks[-1] == b"IEND"
    assert not set(chunks) & PNG_METADATA, "metadados de texto, EXIF ou data na imagem"


@pytest.mark.parametrize("name", IMAGES)
def test_images_are_shown_in_main_readme(name: str) -> None:
    assert f"docs/evidence/{name}" in (ROOT / "README.md").read_text("utf-8")


@pytest.mark.parametrize("name", sorted(CSV_COLUMNS))
def test_csv_has_exact_columns(name: str) -> None:
    header = (EVIDENCE / name).read_text("utf-8").splitlines()[0]
    assert header == CSV_COLUMNS[name]


@pytest.mark.parametrize("name", sorted(JSON_KEYS))
def test_json_has_exact_keys(name: str) -> None:
    assert set(_json(name)) == JSON_KEYS[name]


@pytest.mark.parametrize("name", [*DATA_FILES, "README.md"])
def test_no_local_paths_or_secrets(name: str) -> None:
    assert leaks((EVIDENCE / name).read_text("utf-8")) == []


@pytest.mark.parametrize("name", sorted(JSON_KEYS))
def test_json_has_no_record_fields_or_long_series(name: str) -> None:
    for key, value in _walk(_json(name)):
        assert key not in RECORD_FIELDS, f"campo por registro: {key}"
        if isinstance(value, list):
            assert len(value) <= MAX_LIST, f"lista longa em {key}: {len(value)}"
    assert "/" not in _json(name).get("input", ""), "input deve ser só o nome do arquivo"


@pytest.mark.parametrize("name", sorted(CSV_COLUMNS))
def test_csv_has_no_record_fields_or_record_rows(name: str) -> None:
    assert not set(CSV_COLUMNS[name].split(",")) & RECORD_FIELDS
    assert len(_csv(name)) <= 100  # tabelas por feature, grupo, cenário ou seed


def test_drift_bins_are_counts_not_edges() -> None:
    for s in SCENARIOS:
        assert {r["bins"] for r in _csv(f"drift/{s}/drift_stats.csv")} <= {"7", "9", "10", "12"}


def test_reported_groups_have_at_least_100_records() -> None:
    groups = _json("governance/group_metrics.json")["groups"]
    for g in [*groups, *_csv("governance/group_metrics.csv")]:
        if str(g["suppressed"]) in ("True", "true"):
            assert g["n"] == "<100"
            assert all(g.get(k) in (None, "") for k in ("ppr", "tpr", "roc_auc"))
        else:
            assert int(g["n"]) >= MIN_GROUP


def test_technical_identifiers_are_hashes_and_timestamps() -> None:
    scenarios = _json("drift/config.json")["scenarios"]
    summary = _json("observability/demo_summary.json")
    assert DEMO_ID.fullmatch(summary["demo_id"])
    for batch in summary["batches"]:
        name, _, suffix = batch["batch_id"].rpartition("-")
        assert name == batch["batch_name"] and re.fullmatch(r"[0-9a-f]{12}", suffix)
        if name in scenarios:  # lote simulado: sufixo = início do SHA-256 do arquivo
            assert scenarios[name].startswith(suffix)
        assert HEX32.fullmatch(batch["run_id"])  # gerado pelo MLflow


def test_readme_describes_every_file() -> None:
    readme = (EVIDENCE / "README.md").read_text("utf-8")
    missing = [p for p in _published() if p != "README.md" and f"`{p}`" not in readme]
    assert missing == [], f"arquivos sem descrição no README de evidências: {missing}"


def test_leak_detector_flags_paths_and_secrets() -> None:
    assert leaks('{"path": "/Users/alguem/x.csv"}') == ["/Users/"]
    assert leaks("token = abc") and leaks(r"C:\dados")
    assert leaks('{"path": "data/reference/train.csv"}') == []
