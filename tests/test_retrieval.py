"""Unit tests for fusion, the hybrid retriever and the evaluation metrics."""

import pytest
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding

from eval.run_eval import recall_at_k, reciprocal_rank
from rag.index import load_or_build
from rag.retrieval import HybridRetriever, reciprocal_rank_fusion

DOCS = [
    Document(page_content=t, metadata={"source": s, "id": f"{s}#0"})
    for s, t in [("a", "nurse with Epic EHR"), ("b", "chef and baker"), ("c", "python developer")]
]
EMB = DeterministicFakeEmbedding(size=16)


def make(mode, **kw):
    return HybridRetriever(store=FAISS.from_documents(DOCS, EMB), documents=DOCS, mode=mode, **kw)


def test_rrf_rewards_items_ranked_well_in_both_lists():
    # b is 2nd and 1st; a is 1st and 3rd; c is 3rd and 2nd
    assert reciprocal_rank_fusion([["a", "b", "c"], ["b", "c", "a"]]) == ["b", "a", "c"]


def test_bm25_finds_exact_keyword_and_skips_non_matches():
    assert [d.metadata["source"] for d in make("bm25").invoke("Epic EHR")] == ["a"]


def test_top_k_and_bad_mode():
    assert len(make("hybrid", top_k=2).invoke("python")) == 2
    with pytest.raises(ValueError):
        make("magic")


def test_metrics():
    assert recall_at_k(["x", "a", "b"], {"a", "z"}, k=3) == 0.5
    assert reciprocal_rank(["x", "a"], {"a"}) == 0.5
    assert reciprocal_rank(["x"], {"a"}) == 0.0


def test_index_is_rebuilt_when_resumes_change(tmp_path):
    assert load_or_build(DOCS[:2], tmp_path, EMB).index.ntotal == 2
    assert load_or_build(DOCS, tmp_path, EMB).index.ntotal == 3
