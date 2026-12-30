"""Build the vector index (the API also does this at startup when resumes change).

Usage:  python build_index.py
"""

import os

from dotenv import load_dotenv

from rag.embeddings import get_embeddings
from rag.index import build_index, load_documents

load_dotenv()

embeddings, name = get_embeddings()
index_dir = os.path.join(os.getenv("INDEX_DIR", "vectorstore"), name)
store = build_index(load_documents(os.getenv("RESUME_DIR", "data/sample_resumes")), index_dir, embeddings)
print(f"Indexed {store.index.ntotal} chunks into {index_dir}/")
