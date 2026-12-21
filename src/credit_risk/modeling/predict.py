"""Inferência em lote: contrato primeiro; o modelo só é carregado para lotes válidos."""

import logging
import os
from pathlib import Path

import pandas as pd

from credit_risk.data.loader import ID_COLUMN, TARGET
from credit_risk.modeling.train import load_model, predict_scores, read_model_metadata
from credit_risk.validation.contracts import INFERENCE, ContractViolationError, assert_valid

logger = logging.getLogger(__name__)

PREDICTIONS_DIR = Path("data") / "predictions"
PREDICTION_COLUMNS = [ID_COLUMN, "score", "prediction"]


def run_inference(df: pd.DataFrame, model_dir: Path) -> pd.DataFrame:
    """Remove apenas o alvo conhecido, valida o lote e só então carrega o modelo e prevê.

    Colunas inesperadas não são removidas: o contrato rejeita o lote inteiro.
    """
    batch = df.drop(columns=[TARGET]) if TARGET in df.columns else df
    try:
        assert_valid(batch, INFERENCE)
    except ContractViolationError as exc:
        logger.warning(
            "inferencia=bloqueada motivo=contrato linhas=%d violacoes=%d",
            exc.report.rows,
            len(exc.report.violations),
        )
        raise
    threshold = float(read_model_metadata(model_dir)["threshold"])
    pipeline = load_model(model_dir)
    scores = predict_scores(pipeline, batch)
    predictions = pd.DataFrame(
        {
            ID_COLUMN: batch[ID_COLUMN].to_numpy(),
            "score": scores,
            "prediction": (scores >= threshold).astype("int64"),
        }
    )
    logger.info(
        "inferencia=concluida linhas=%d threshold=%s taxa_prevista=%.4f",
        len(predictions),
        threshold,
        predictions["prediction"].mean(),
    )
    return predictions


def default_output_path(input_path: Path) -> Path:
    return PREDICTIONS_DIR / f"{input_path.stem}_predictions.csv"


def write_predictions(predictions: pd.DataFrame, path: Path) -> None:
    """Grava via arquivo temporário + replace: nunca deixa saída parcial."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp")
    predictions.to_csv(tmp, index=False, lineterminator="\n")
    os.replace(tmp, path)
