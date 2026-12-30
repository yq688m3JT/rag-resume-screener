"""Compare retrieval methods on a labelled question set. No LLM or API key needed.

Usage:  python -m eval.run_eval

recall@3 : share of the relevant resumes that appear in the top 3
MRR      : 1 / rank of the first relevant resume, averaged over questions
"""

import json
from pathlib import Path

from langchain_core.vectorstores import VectorStore

from rag.embeddings import get_embeddings
from rag.index import build_index, load_documents
from rag.retrieval import CrossEncoderReranker, HybridRetriever

ROOT = Path(__file__).resolve().parents[1]
K = 3


def recall_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    return len(set(ranked[:k]) & relevant) / len(relevant)


def reciprocal_rank(ranked: list[str], relevant: set[str]) -> float:
    for rank, source in enumerate(ranked, start=1):
        if source in relevant:
            return 1 / rank
    return 0.0


def evaluate(retriever: HybridRetriever, questions: list[dict]) -> dict[str, float]:
    recalls, rrs = [], []
    for q in questions:
        docs = retriever.invoke(q["question"])
        ranked = list(dict.fromkeys(d.metadata["source"] for d in docs))  # unique, in order
        recalls.append(recall_at_k(ranked, set(q["relevant"]), K))
        rrs.append(reciprocal_rank(ranked, set(q["relevant"])))
    return {"recall": sum(recalls) / len(recalls), "mrr": sum(rrs) / len(rrs)}


def main() -> None:
    questions = json.loads((ROOT / "eval/questions.json").read_text())
    documents = load_documents(ROOT / "data/sample_resumes")
    embeddings, name = get_embeddings()
    store: VectorStore = build_index(documents, ROOT / "vectorstore" / name, embeddings)
    reranker = CrossEncoderReranker()

    groups = {
        "all": questions,
        "exact": [q for q in questions if q["type"] == "exact"],
        "paraphrase": [q for q in questions if q["type"] == "paraphrase"],
    }
    print(f"{len(documents)} chunks, {len(questions)} questions, embeddings = {name}\n")
    print("| Method | " + " | ".join(f"{g}: recall@{K} / MRR" for g in groups) + " |")
    print("|---|" + "---|" * len(groups))
    for label, mode, rr in [
        ("Vector only", "vector", None),
        ("BM25 only", "bm25", None),
        ("Hybrid (RRF)", "hybrid", None),
        ("Vector + reranker", "vector", reranker),
        ("Hybrid + reranker", "hybrid", reranker),
    ]:
        retriever = HybridRetriever(store=store, documents=documents, mode=mode, top_k=10, reranker=rr)
        cells = [evaluate(retriever, qs) for qs in groups.values()]
        print(f"| {label} | " + " | ".join(f"{c['recall']:.2f} / {c['mrr']:.2f}" for c in cells) + " |")


if __name__ == "__main__":
    main()
