"""FastAPI service for the RAG resume screening assistant.

Run:   uvicorn app.main:app --reload
Docs:  http://127.0.0.1:8000/docs
"""

from __future__ import annotations

import os
import uuid
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from langchain_core.messages import AIMessage, HumanMessage
from pydantic import BaseModel, Field

from rag.chain import ask, build_chain
from rag.embeddings import get_embeddings
from rag.index import load_documents, load_or_build
from rag.llm import get_llm
from rag.retrieval import CrossEncoderReranker, HybridRetriever

load_dotenv()  # reads DEEPSEEK_API_KEY etc. from a local .env file


# ---------- request / response formats (Pydantic validates them) ----------
class SearchRequest(BaseModel):
    question: str = Field(..., min_length=3, examples=["Who has passed a CFA level?"])


class SearchHit(BaseModel):
    source: str
    text: str


class AskRequest(BaseModel):
    question: str = Field(..., min_length=3, examples=["Top 3 candidates for a data analyst role?"])
    session_id: str | None = Field(
        None, description="Send the id from a previous answer to ask a follow-up question."
    )


class AskResponse(BaseModel):
    answer: str
    sources: list[str]  # resume files the answer was based on, best match first
    session_id: str


# ---------- setup ----------
def create_app(embeddings=None, llm=None) -> FastAPI:
    """Build the app. Tests pass fake models; normal runs use the real ones."""
    state: dict = {"histories": {}, "chain": None}

    @asynccontextmanager
    async def lifespan(app: FastAPI):  # runs once at startup, not on every request
        emb, name = (embeddings, "test") if embeddings else get_embeddings()
        documents = load_documents(os.getenv("RESUME_DIR", "data/sample_resumes"))
        # One folder per embedding model: vectors from different models can't be mixed.
        store = load_or_build(documents, os.path.join(os.getenv("INDEX_DIR", "vectorstore"), name), emb)
        state["retriever"] = HybridRetriever(
            store=store,
            documents=documents,
            mode=os.getenv("RETRIEVAL_MODE", "hybrid"),
            top_k=int(os.getenv("TOP_K", "5")),
            reranker=CrossEncoderReranker() if os.getenv("RERANK", "1") == "1" else None,
        )
        model = llm or get_llm()
        if model:
            state["chain"] = build_chain(state["retriever"], model)
        yield

    app = FastAPI(
        title="RAG Resume Screening Assistant",
        description="Ask questions about a folder of resumes. Answers are grounded in the retrieved resume text.",
        version="2.0.0",
        lifespan=lifespan,
    )

    @app.get("/health")
    def health():
        """Simple check that the service is up."""
        return {"status": "ok", "llm_ready": state["chain"] is not None}

    @app.post("/search", response_model=list[SearchHit])
    def search_endpoint(req: SearchRequest):
        """Retrieval only: the best matching resume chunks. Needs no API key."""
        docs = state["retriever"].invoke(req.question)
        return [SearchHit(source=d.metadata["source"], text=d.page_content) for d in docs]

    @app.post("/ask", response_model=AskResponse)
    def ask_endpoint(req: AskRequest):
        """Ask a question about the candidates. Send `session_id` back to continue a conversation."""
        if state["chain"] is None:
            raise HTTPException(status_code=503, detail="No LLM API key is set. /search still works.")
        session_id = req.session_id or str(uuid.uuid4())
        history = state["histories"].get(session_id, [])
        try:
            result = ask(state["chain"], req.question, history)
        except Exception as exc:  # e.g. the LLM API is unreachable or the key is wrong
            raise HTTPException(status_code=502, detail=f"LLM call failed: {type(exc).__name__}") from exc
        state["histories"][session_id] = history + [
            HumanMessage(req.question),
            AIMessage(result["answer"]),
        ]
        return AskResponse(session_id=session_id, **result)

    return app


app = create_app()
