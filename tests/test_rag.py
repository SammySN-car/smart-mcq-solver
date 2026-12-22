import pytest

pytest.importorskip("torch")
faiss = pytest.importorskip("faiss")

from src.models.rag import WikiRAGIndex, build_wiki_chunks, chunk_text  # noqa: E402


def test_chunk_text_overlap_and_coverage():
    words = [f"word{i:02d}" for i in range(25)]
    chunks = chunk_text(" ".join(words), chunk_size=10, chunk_overlap=2)
    assert chunks[0].split() == words[:10]
    assert chunks[1].split()[0] == "word08"
    assert chunks[-1].split()[-1] == "word24"


@pytest.mark.parametrize("size,overlap", [(10, 10), (10, 12), (0, 0), (10, -1)])
def test_chunk_text_rejects_non_advancing_windows(size, overlap):
    # overlap >= size used to loop forever (start never advanced).
    with pytest.raises(ValueError):
        chunk_text("a b c d e f g", chunk_size=size, chunk_overlap=overlap)


def test_build_wiki_chunks_skips_short_articles():
    long_article = " ".join(f"token{i}" for i in range(50))
    assert build_wiki_chunks(["tiny", long_article], chunk_size=20, chunk_overlap=5)


def test_retrieve_never_returns_faiss_padding():
    chunks = [
        "photosynthesis converts light energy into chemical energy in plants",
        "mitochondria are the powerhouse of the eukaryotic cell organelles",
        "black holes form when massive stars collapse under their gravity",
    ]
    index = WikiRAGIndex(chunks, max_features=200, svd_dim=8, top_k=2)
    got = index.retrieve("light energy plants", top_k=10)
    assert got[0] == chunks[0]
    assert len(got) == len(chunks) == len(set(got))


# ---- option scoring -------------------------------------------------------

import sys  # noqa: E402
import types  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from src.models import rag  # noqa: E402
from src.models.rag import build_scoring_inputs, fill_missing_scores  # noqa: E402


def test_scoring_inputs_keep_option_and_mask_prefix():
    prefix, option = list(range(100, 600)), [7, 8, 9]
    ids, labels = build_scoring_inputs(prefix, option, max_length=16)
    assert len(ids) == 16 and ids[-3:] == option
    assert ids[:13] == prefix[-13:]  # left-truncated: the end of the prefix survives
    assert labels == [-100] * 13 + option


def test_scoring_inputs_edge_cases():
    assert build_scoring_inputs([1, 2], [], 8) is None
    ids, labels = build_scoring_inputs([1, 2], list(range(20)), 8)
    assert len(ids) == 8 and labels[0] == -100
    with pytest.raises(ValueError):
        build_scoring_inputs([1], [2], 1)


def test_fill_missing_scores():
    assert fill_missing_scores([-1.0, np.nan, -3.0]).tolist() == [-1.0, -3.0, -3.0]
    assert fill_missing_scores([np.nan, np.nan]).tolist() == [0.0, 0.0]


class _Tok:
    def __init__(self):
        self.vocab = {}

    def __call__(self, text, add_special_tokens=True):
        return {"input_ids": [self.vocab.setdefault(w, len(self.vocab) + 1) for w in text.split()]}

    @classmethod
    def from_pretrained(cls, *a, **k):
        return TOKENIZER


class _LM(torch.nn.Module):
    """Loss = share of scored (non -100) tokens that are not the 'right' word."""

    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.zeros(1))

    def forward(self, input_ids, labels):
        scored = labels[labels != -100]
        right = TOKENIZER.vocab.get("mitochondria", -1)
        return types.SimpleNamespace(loss=(scored != right).float().mean())

    @classmethod
    def from_pretrained(cls, *a, **k):
        return cls()


TOKENIZER = _Tok()


def test_long_context_does_not_truncate_away_the_option(monkeypatch):
    # With right-truncation at max_length the 'Candidate Option' fell off the end
    # whenever the retrieved context was long, so all five options scored the same.
    fake = types.ModuleType("transformers")
    fake.AutoTokenizer, fake.AutoModelForCausalLM = _Tok, _LM
    monkeypatch.setitem(sys.modules, "transformers", fake)
    monkeypatch.setitem(sys.modules, "peft", None)
    long_article = " ".join(f"filler{i}" for i in range(3000))
    monkeypatch.setattr(rag, "load_wiki_articles", lambda max_articles: [long_article])

    options = ["A", "B", "C", "D", "E"]
    test = pd.DataFrame({"prompt": ["What is the powerhouse of the cell?"],
                         "A": ["ribosome"], "B": ["mitochondria"], "C": ["nucleus"],
                         "D": ["golgi"], "E": [""]})
    scores = rag.train_qwen_rag(
        None, test, options, "fake", {"max_length": 32, "use_qlora": False},
        {"chunk_size": 200, "chunk_overlap": 0, "max_features": 500, "svd_dim": 4, "top_k": 3}, "cpu",
    )
    assert scores.shape == (1, 5)
    assert int(np.argmax(scores[0])) == 1
    assert np.isfinite(scores).all()
