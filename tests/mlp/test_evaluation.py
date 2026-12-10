
from src.mlp.evaluate import calculate_metrics


def test_metrics_for_perfect_predictions():
    confusion = [[0] * 10 for _ in range(10)]

    for digit in range(10):
        confusion[digit][digit] = 10

    metrics = calculate_metrics(confusion)

    assert metrics["macro_precision"] == 1.0
    assert metrics["macro_recall"] == 1.0
    assert metrics["macro_f1"] == 1.0


def test_metrics_for_incorrect_predictions():
    confusion = [[0] * 10 for _ in range(10)]
    confusion[0][1] = 5
    confusion[1][1] = 5

    metrics = calculate_metrics(confusion)

    assert 0 <= metrics["macro_precision"] <= 1
    assert 0 <= metrics["macro_recall"] <= 1
    assert 0 <= metrics["macro_f1"] <= 1
