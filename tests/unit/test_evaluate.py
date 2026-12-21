import pytest

from credit_risk.modeling.evaluate import compute_metrics

# Exemplo calculado à mão: com limiar 0,5 -> predições [0, 1, 1, 0, 1, 0].
Y_TRUE = [0, 0, 1, 1, 1, 0]
Y_SCORE = [0.1, 0.6, 0.7, 0.4, 0.9, 0.2]


def test_threshold_metrics_match_hand_computation() -> None:
    m = compute_metrics(Y_TRUE, Y_SCORE, threshold=0.5)
    assert m["confusion_matrix"] == {"tn": 2, "fp": 1, "fn": 1, "tp": 2}
    assert m["accuracy"] == pytest.approx(0.6667)
    assert m["precision"] == pytest.approx(0.6667)
    assert m["recall"] == pytest.approx(0.6667)
    assert m["f1"] == pytest.approx(0.6667)
    assert m["observed_default_rate"] == 0.5
    assert m["predicted_default_rate"] == 0.5
    assert m["positive_class"] == 1


def test_ranking_metrics_match_hand_computation() -> None:
    m = compute_metrics(Y_TRUE, Y_SCORE, threshold=0.5)
    # 8 de 9 pares (positivo, negativo) ordenados corretamente.
    assert m["roc_auc"] == pytest.approx(0.8889)
    # Precisões nos positivos ordenados por score: 1/1, 2/2, 3/4.
    assert m["average_precision"] == pytest.approx(0.9167)


def test_threshold_changes_confusion_matrix() -> None:
    m = compute_metrics(Y_TRUE, Y_SCORE, threshold=0.3)
    assert m["confusion_matrix"] == {"tn": 2, "fp": 1, "fn": 0, "tp": 3}


def test_single_class_leaves_ranking_metrics_undefined() -> None:
    m = compute_metrics([0, 0, 0], [0.2, 0.7, 0.1], threshold=0.5)
    assert m["roc_auc"] is None
    assert m["average_precision"] is None
    assert m["confusion_matrix"] == {"tn": 2, "fp": 1, "fn": 0, "tp": 0}
