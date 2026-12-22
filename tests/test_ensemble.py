import numpy as np
import pandas as pd
import pytest

from src.ensemble import create_submission, ensemble_predictions
from src.utils import mapk, normalize_matrix

OPTIONS = ["A", "B", "C", "D", "E"]


def _onehot(idx, n=2):
    m = np.zeros((n, 5))
    m[:, idx] = 1.0
    return m


def test_weights_follow_model_numbering():
    # weights[0] belongs to model 1 (TF-IDF); it used to be applied to ELECTRA.
    tfidf, electra, minilm, rag = _onehot(0), _onehot(1), _onehot(2), _onehot(3)
    _, preds = ensemble_predictions(tfidf, electra, minilm, rag, [1.0, 0.0, 0.0, 0.0], OPTIONS)
    assert all(p.split()[0] == "A" for p in preds)
    _, preds = ensemble_predictions(tfidf, electra, minilm, rag, [0.0, 0.0, 0.0, 1.0], OPTIONS)
    assert all(p.split()[0] == "D" for p in preds)


def test_wrong_weight_count_raises():
    m = _onehot(0)
    with pytest.raises(ValueError):
        ensemble_predictions(m, m, m, m, [0.5, 0.5], OPTIONS)


def test_predictions_are_three_distinct_letters():
    rng = np.random.default_rng(0)
    mats = [rng.normal(size=(4, 5)) for _ in range(4)]
    _, preds = ensemble_predictions(*mats, [0.25] * 4, OPTIONS)
    assert all(len(set(p.split())) == 3 for p in preds)


def test_normalize_and_mapk():
    m = normalize_matrix(np.array([[1.0, 3.0, 2.0, 2.0, 1.0], [5.0] * 5]))
    assert m.min() == 0.0 and m.max() == 1.0
    assert mapk(["A", "B", "C"], [["A", "B", "C"], ["A", "B", "C"], ["D", "E", "A"]]) == pytest.approx(0.5)


def test_create_submission_uses_ids(tmp_path):
    out = tmp_path / "s.csv"
    create_submission(pd.DataFrame({"id": [10, 11]}), ["A B C", "B C D"], str(out))
    assert pd.read_csv(out)["id"].tolist() == [10, 11]
