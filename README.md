# RAG Resume Screening Assistant

An HR assistant that answers questions about a folder of resumes, such as *"Who are the top 3 candidates for a financial analyst role?"*, using **retrieval-augmented generation (RAG)**. Every answer lists the resume files it used.

It started as a Google Colab notebook for a Johns Hopkins course project (`notebook/RAG_for_Resumes.ipynb`). I later turned it into a Python package with a FastAPI service, hybrid search, a reranker and a retrieval evaluation.

## How it works

```
resumes (PDF / DOCX / TXT / images)
   │  extract text (PyMuPDF, docx2txt, Tesseract OCR)
   ▼
chunks: 15 sentences, 1-sentence overlap, each tagged with its file name
   │
   ├──► embeddings ──► FAISS vector search ──┐
   │                                         ├──► merge with RRF ──► cross-encoder reranker ──► top 5
   └──► BM25 keyword search ─────────────────┘                                                    │
                                                                                                  ▼
question (+ chat history: follow-ups are first rewritten as a full question) ──► LLM ──► answer + source files
```

## Does each retrieval step help?

`python -m eval.run_eval` compares the methods on 24 labelled questions over 30 fictional resumes. No LLM or API key is needed.

| Method | All: recall@3 / MRR | Exact keywords | Paraphrased |
|---|---|---|---|
| Vector only | 0.83 / 0.83 | 0.79 / 0.83 | 0.88 / 0.82 |
| BM25 only | 0.67 / 0.72 | 1.00 / 1.00 | 0.33 / 0.45 |
| Hybrid (RRF) | 0.81 / 0.85 | 0.96 / 1.00 | 0.67 / 0.69 |
| Vector + reranker | **0.94 / 0.96** | 1.00 / 1.00 | 0.88 / 0.93 |
| Hybrid + reranker | **0.94 / 0.96** | 1.00 / 1.00 | 0.88 / 0.92 |

- Vector search is weak on exact terms: for "Bloomberg Terminal users" the two right resumes are ranked 6th and 12th; BM25 ranks them 1st and 2nd.
- BM25 is weak on paraphrases: for "Someone to protect us from hackers" it does not find the security analyst; vector search ranks them 1st.
- **Hybrid search alone was not better than vector search.** On the "hackers" question, wrong BM25 results push the right resume from 1st to 7th.
- **The reranker made the difference:** it moves that resume back to 1st. With it, vector-only and hybrid candidates score the same on this data.
- Limits: the test set is small, the resumes are short (one chunk each), and the reranker sees 20 of the 30 chunks. On a larger collection the results could change.

## Project layout

| Path | What it does |
|---|---|
| `rag/ingest.py` | Reads each file type and splits text into overlapping chunks |
| `rag/embeddings.py` | Local embeddings (bge-small, free) or OpenAI |
| `rag/index.py` | Builds, saves and reloads the FAISS index |
| `rag/retrieval.py` | BM25 + vector search, RRF, reranker |
| `rag/chain.py` | Follow-up rewriting, HR prompt and answer (LangChain) |
| `rag/llm.py` | DeepSeek or OpenAI chat model |
| `app/main.py` | FastAPI: `GET /health`, `POST /search`, `POST /ask` |
| `eval/` | Labelled questions and the recall@3 / MRR script |
| `tests/` | 12 offline tests with fake models |
| `data/sample_resumes/` | 30 **fictional** resumes |

## Run it locally

Requires Python 3.10+.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # add your DeepSeek (or OpenAI) key; only /ask needs it
uvicorn app.main:app --reload
```

Open **http://127.0.0.1:8000/docs** and try `POST /search` or `POST /ask`:

```json
{ "question": "Who are the best candidates for a financial analyst role?" }
```

To ask a follow-up ("Tell me more about the second one"), send back the `session_id` from the answer.

The first run downloads two small models from Hugging Face (embeddings and reranker). Image resumes also need Tesseract (`brew install tesseract`).

## Tests

```bash
pytest -q
```

## Next steps

- Larger, realistic test set with multi-page resumes
- Answer-quality evaluation (faithfulness), for example with RAGAS
- Metadata filters for years of experience and location
- Store chat sessions in Redis instead of memory

## Tech stack

Python · LangChain · FAISS · BM25 · fastembed (ONNX) · FastAPI · Pydantic · DeepSeek / OpenAI API · pytest
