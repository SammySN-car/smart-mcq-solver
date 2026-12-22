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
