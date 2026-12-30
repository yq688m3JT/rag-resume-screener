"""Read resumes in different formats and split them into chunks.

Supported: .pdf, .docx, .txt, .md, and images (.png, .jpg, .jpeg) via OCR.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

SUPPORTED = {".pdf", ".docx", ".txt", ".md", ".png", ".jpg", ".jpeg"}


@dataclass
class Chunk:
    text: str
    source: str  # file name the chunk came from


def extract_text(path: Path) -> str:
    """Return the plain text of one resume file."""
    ext = path.suffix.lower()
    if ext == ".pdf":
        import fitz  # PyMuPDF

        with fitz.open(path) as pdf:
            return "\n".join(page.get_text() for page in pdf)
    if ext == ".docx":
        import docx2txt

        return docx2txt.process(str(path))
    if ext in {".txt", ".md"}:
        return path.read_text(encoding="utf-8", errors="ignore")
    if ext in {".png", ".jpg", ".jpeg"}:
        import pytesseract  # needs the Tesseract program installed
        from PIL import Image

        return pytesseract.image_to_string(Image.open(path))
    raise ValueError(f"Unsupported file type: {path.name}")


_SENTENCE_END = re.compile(r"(?<=[.!?])\s+|\n+")


def split_sentences(text: str) -> list[str]:
    """Split text into sentences / lines. Resumes are mostly short lines."""
    return [s.strip() for s in _SENTENCE_END.split(text) if s.strip()]


def chunk_text(text: str, source: str, size: int = 15, overlap: int = 1) -> list[Chunk]:
    """Group sentences into chunks of `size` sentences, overlapping by `overlap`.

    Every chunk starts with the file name so the LLM always knows which
    candidate the text belongs to.
    """
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")
    sentences = split_sentences(text)
    chunks: list[Chunk] = []
    step = size - overlap
    for start in range(0, len(sentences), step):
        piece = sentences[start : start + size]
        chunks.append(Chunk(text=f"[{source}] " + " ".join(piece), source=source))
        if start + size >= len(sentences):
            break
    return chunks


def load_resumes(folder: str | Path, size: int = 15, overlap: int = 1) -> list[Chunk]:
    """Read every supported file in `folder` and return all chunks."""
    folder = Path(folder)
    chunks: list[Chunk] = []
    for path in sorted(folder.iterdir()):
        if path.suffix.lower() not in SUPPORTED:
            continue
        text = extract_text(path)
        if text.strip():
            chunks.extend(chunk_text(text, path.name, size, overlap))
    return chunks
