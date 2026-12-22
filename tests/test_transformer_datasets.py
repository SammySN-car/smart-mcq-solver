import pandas as pd
import pytest

pytest.importorskip("transformers")
torch = pytest.importorskip("torch")

from src.models import electra, minilm  # noqa: E402

OPTIONS = ["A", "B", "C", "D", "E"]


class _Tok:
    def __call__(self, *texts, max_length, padding, truncation, return_tensors):
        ids = torch.ones((1, max_length), dtype=torch.long)
        return {"input_ids": ids, "attention_mask": ids}

    @classmethod
    def from_pretrained(cls, *a, **k):
        return cls()


@pytest.mark.parametrize("module,cls", [(electra, "CustomDataset2"), (minilm, "CustomDataset3")])
def test_datasets_use_configured_max_length(monkeypatch, module, cls):
    # max_length in config.yaml was ignored (hardcoded 256 / 128).
    monkeypatch.setattr(module, "AutoTokenizer", _Tok)
    df = pd.DataFrame({"prompt": ["q"], **{o: [o] for o in OPTIONS}, "answer": ["C"]})
    ids, mask, label = getattr(module, cls)(df, "fake", OPTIONS, max_length=48)[0]
    assert ids.shape == (5, 48) and int(label) == 2
    ids, mask = getattr(module, cls)(df, "fake", OPTIONS, is_test=True, max_length=16)[0]
    assert ids.shape == (5, 16)
