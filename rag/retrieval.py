"""Hybrid retrieval: vector search + BM25 keyword search, merged with RRF,
with an optional cross-encoder reranker.

Vector search understands meaning  ("protect us from hackers" ~ security analyst).
BM25 matches exact words           ("Bloomberg Terminal", "Epic EHR").
"""

from __future__ import annotations

import re

from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_core.vectorstores import VectorStore
from pydantic import ConfigDict, PrivateAttr
from rank_bm25 import BM25Okapi

RERANK_MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9+#]+", text.lower())


def reciprocal_rank_fusion(rankings: list[list[str]], k: int = 60) -> list[str]:
    """Merge several ranked lists of ids. Each list gives an id 1 / (k + rank) points.

    Only the rank is used, so cosine distances and BM25 scores, which are on
    different scales, never have to be compared directly.
    """
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1 / (k + rank)
    return sorted(scores, key=scores.get, reverse=True)


class CrossEncoderReranker:
    """Reads the question and a chunk together and scores how well they match."""

    def __init__(self, model_name: str = RERANK_MODEL):
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        self._model = TextCrossEncoder(model_name=model_name)

    def rerank(self, question: str, docs: list[Document]) -> list[Document]:
        scores = list(self._model.rerank(question, [d.page_content for d in docs]))
        order = sorted(range(len(docs)), key=lambda i: scores[i], reverse=True)
        return [docs[i] for i in order]


class HybridRetriever(BaseRetriever):
    """A LangChain retriever, so it plugs into any LangChain chain.

    mode: "vector", "bm25" or "hybrid"
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    store: VectorStore
    documents: list[Document]  # every chunk; metadata["id"] is unique
    mode: str = "hybrid"
    top_k: int = 5
    fetch_k: int = 20  # candidates taken from each search before merging
    reranker: CrossEncoderReranker | None = None

    _bm25: BM25Okapi = PrivateAttr()
    _by_id: dict[str, Document] = PrivateAttr()

    def model_post_init(self, _context) -> None:
        if self.mode not in {"vector", "bm25", "hybrid"}:
            raise ValueError(f"Unknown mode: {self.mode}")
        self._bm25 = BM25Okapi([tokenize(d.page_content) for d in self.documents])
        self._by_id = {d.metadata["id"]: d for d in self.documents}

    def _vector_ids(self, query: str) -> list[str]:
        return [d.metadata["id"] for d in self.store.similarity_search(query, k=self.fetch_k)]

    def _bm25_ids(self, query: str) -> list[str]:
        scores = self._bm25.get_scores(tokenize(query))
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        return [self.documents[i].metadata["id"] for i in order[: self.fetch_k] if scores[i] > 0]

    def _get_relevant_documents(self, query: str, *, run_manager=None) -> list[Document]:
        rankings = []
        if self.mode in {"vector", "hybrid"}:
            rankings.append(self._vector_ids(query))
        if self.mode in {"bm25", "hybrid"}:
            rankings.append(self._bm25_ids(query))
        docs = [self._by_id[i] for i in reciprocal_rank_fusion(rankings)]
        if self.reranker and docs:
            docs = self.reranker.rerank(query, docs[: self.fetch_k])
        return docs[: self.top_k]
