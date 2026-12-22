import numpy as np
import pandas as pd

from src.data import clean_data, clean_text_artifact, create_tfidf_features, preprocess_text

OPTIONS = ["A", "B", "C", "D", "E"]


def _frame(n=6, with_answer=True):
    df = pd.DataFrame({
        "id": range(n),
        "prompt": [f"Q{i}: What is item {i}? Select the correct option." for i in range(n)],
        **{o: [f"{o}) answer {o.lower()} {i}" for i in range(n)] for o in OPTIONS},
    })
    if with_answer:
        df["answer"] = [OPTIONS[i % 5] for i in range(n)]
    return df


def test_clean_text_strips_prefixes_and_suffixes():
    assert clean_text_artifact("Question 3: Why \u201csky\u201d blue? Select the correct answer.") == 'Why "sky" blue?'
    assert clean_text_artifact("(B) Rayleigh scattering", is_option=True, opt_letter="B") == "Rayleigh scattering"


def test_missing_text_becomes_empty_not_literal_nan():
    # NaN used to become the string "nan", which survived the empty-prompt filter
    # and was fed to every model as if it were real text.
    assert clean_text_artifact(np.nan) == ""
    assert clean_text_artifact(None, is_option=True, opt_letter="A") == ""


def test_clean_data_drops_invalid_train_rows_only():
    train = _frame()
    train.loc[0, "prompt"] = np.nan
    train.loc[1, "answer"] = "Z"
    train = pd.concat([train, train.iloc[[2]]], ignore_index=True)
    out = clean_data(train, is_train=True)
    assert len(out) == 4
    assert list(out.index) == list(range(4))

    test = _frame(with_answer=False)
    test.loc[0, "prompt"] = np.nan
    assert len(clean_data(test, is_train=False)) == len(test)


def test_tfidf_features_shapes_and_labels():
    train = clean_data(_frame(10))
    test = clean_data(_frame(3, with_answer=False), is_train=False)
    tr, va = train.iloc[:8], train.iloc[8:]
    x_tr, x_va, y_tr, x_te = create_tfidf_features(
        preprocess_text(tr, OPTIONS), preprocess_text(va, OPTIONS), tr,
        preprocess_text(test, OPTIONS), OPTIONS, word_max_features=50, char_max_features=50,
    )
    assert x_tr.shape[0] == 40 and x_va.shape[0] == 10 and x_te.shape[0] == 15
    assert x_tr.shape[1] == x_va.shape[1] == x_te.shape[1]
    assert y_tr.reshape(-1, 5).sum(axis=1).tolist() == [1.0] * 8
