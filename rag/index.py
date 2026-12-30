"""Build, save and load the FAISS vector index."""

from __future__ import annotations

from pathlib import Path

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from .ingest import load_resumes

INDEX_NAME = "resumes"


def load_documents(resume_dir: str | Path) -> list[Document]:
    """Resume chunks as LangChain documents, each with a unique id."""
    chunks = load_resumes(resume_dir)
    if not chunks:
        raise RuntimeError(f"No resumes found in {resume_dir}")
    return [
        Document(page_content=c.text, metadata={"source": c.source, "id": f"{c.source}#{i}"})
        for i, c in enumerate(chunks)
    ]


def build_index(documents: list[Document], index_dir: str | Path, embeddings: Embeddings) -> FAISS:
    """Embed every chunk and save the index to `index_dir`."""
    store = FAISS.from_documents(documents, embeddings)
    store.save_local(str(index_dir), index_name=INDEX_NAME)
    return store


def load_or_build(documents: list[Document], index_dir: str | Path, embeddings: Embeddings) -> FAISS:
    """Reuse the saved index if it holds exactly these chunks, otherwise rebuild it."""
    if (Path(index_dir) / f"{INDEX_NAME}.faiss").exists():
        # The index is a file we created ourselves, so loading it is safe.
        store = FAISS.load_local(
            str(index_dir), embeddings, index_name=INDEX_NAME, allow_dangerous_deserialization=True
        )
        saved = {(d.metadata["id"], d.page_content) for d in store.docstore._dict.values()}
        if saved == {(d.metadata["id"], d.page_content) for d in documents}:
            return store
    return build_index(documents, index_dir, embeddings)
