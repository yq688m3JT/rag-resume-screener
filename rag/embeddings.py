"""Choose the embedding model.

local  (default): BAAI/bge-small-en-v1.5, runs on the laptop, free, no API key
openai          : text-embedding-3-large, needs OPENAI_API_KEY
"""

from __future__ import annotations

import os

from langchain_core.embeddings import Embeddings

LOCAL_MODEL = "BAAI/bge-small-en-v1.5"
OPENAI_MODEL = "text-embedding-3-large"


class LocalEmbeddings(Embeddings):
    """Wraps a small ONNX model in LangChain's Embeddings interface."""

    def __init__(self, model_name: str = LOCAL_MODEL):
        from fastembed import TextEmbedding

        self._model = TextEmbedding(model_name=model_name)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [v.tolist() for v in self._model.passage_embed(texts)]

    def embed_query(self, text: str) -> list[float]:
        return next(iter(self._model.query_embed(text))).tolist()


def get_embeddings() -> tuple[Embeddings, str]:
    """Return (embedding model, short name). The name is used as the index folder."""
    provider = os.getenv("EMBEDDINGS", "local").lower()
    if provider == "openai":
        from langchain_openai import OpenAIEmbeddings

        model = os.getenv("OPENAI_EMBEDDING_MODEL", OPENAI_MODEL)
        return OpenAIEmbeddings(model=model), model
    if provider == "local":
        return LocalEmbeddings(), LOCAL_MODEL.split("/")[-1]
    raise ValueError(f"EMBEDDINGS must be 'local' or 'openai', got {provider!r}")
