from pathlib import Path

import pandas as pd
import pytest

from credit_risk import main as cli
from credit_risk.data.loader import TARGET
from credit_risk.validation.contracts import INFERENCE, TRAINING
from tests.synthetic import synthetic_valid_frame


def _csv(tmp_path: Path, df: pd.DataFrame) -> Path:
    path = tmp_path / "batch.csv"
    df.to_csv(path, index=False)
    return path


def _run(path: Path, contract: str) -> int:
    return cli.main(["validate", "--input", str(path), "--contract", contract])


@pytest.mark.parametrize("contract", [TRAINING, INFERENCE])
def test_validate_valid_batch_exit_0(
    tmp_path: Path, contract: str, capsys: pytest.CaptureFixture
) -> None:
    assert _run(_csv(tmp_path, synthetic_valid_frame()), contract) == cli.EXIT_OK
    assert "VÁLIDO" in capsys.readouterr().out


def test_validate_invalid_batch_exit_3_with_aggregated_output(
    tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    df = synthetic_valid_frame()
    df.loc[[0, 1], "EDUCATION"] = 7
    code = _run(_csv(tmp_path, df), TRAINING)
    out = capsys.readouterr().out
    assert code == cli.EXIT_CONTRACT_VIOLATION
    assert "INVÁLIDO" in out
    assert "regra=domain coluna=EDUCATION falhas=2" in out


def test_validate_training_requires_target_inference_does_not(tmp_path: Path) -> None:
    path = _csv(tmp_path, synthetic_valid_frame().drop(columns=[TARGET]))
    assert _run(path, TRAINING) == cli.EXIT_CONTRACT_VIOLATION
    assert _run(path, INFERENCE) == cli.EXIT_OK


def test_validate_header_only_csv_is_rejected_as_empty(tmp_path: Path) -> None:
    path = _csv(tmp_path, synthetic_valid_frame().iloc[0:0])
    assert _run(path, INFERENCE) == cli.EXIT_CONTRACT_VIOLATION


@pytest.mark.parametrize("content", [None, ""], ids=["inexistente", "arquivo_vazio"])
def test_validate_unreadable_input_exit_2(
    tmp_path: Path, content: str | None, capsys: pytest.CaptureFixture
) -> None:
    path = tmp_path / "batch.csv"
    if content is not None:
        path.write_text(content, encoding="utf-8")
    assert _run(path, TRAINING) == cli.EXIT_INPUT_ERROR
    assert "Erro de entrada" in capsys.readouterr().err
