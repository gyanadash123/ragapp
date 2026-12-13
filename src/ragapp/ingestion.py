"""Document extraction and chunking."""

from __future__ import annotations

import io
import re
from typing import Optional

from ragapp.models import Chunk

SUPPORTED_EXTENSIONS = ["pdf", "docx", "txt", "md", "csv", "json", "html", "log"]


def extract_pages(file_bytes: bytes, filename: str) -> list[tuple[Optional[int], str]]:
    """Return [(page_number_or_None, text), ...] for a supported file."""
    name = filename.lower()
    if name.endswith(".pdf"):
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(file_bytes))
        return [(i + 1, page.extract_text() or "") for i, page in enumerate(reader.pages)]
    if name.endswith(".docx"):
        from docx import Document

        doc = Document(io.BytesIO(file_bytes))
        parts = [p.text for p in doc.paragraphs if p.text.strip()]
        for table in doc.tables:
            for row in table.rows:
                parts.append(" | ".join(cell.text.strip() for cell in row.cells))
        return [(None, "\n".join(parts))]
    return [(None, file_bytes.decode("utf-8", errors="ignore"))]


def chunk_text(text: str, chunk_size: int = 1000, overlap: int = 200) -> list[str]:
    """Split text into ~chunk_size-char chunks on paragraph/sentence boundaries."""
    text = re.sub(r"\n{3,}", "\n\n", text.strip())
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]

    sentences = re.split(r"(?<=[.!?])\s+|\n+", text)
    sentences = [s.strip() for s in sentences if s.strip()]

    chunks: list[str] = []
    current: list[str] = []
    current_len = 0
    for sentence in sentences:
        while len(sentence) > chunk_size:
            if current:
                chunks.append(" ".join(current))
                current, current_len = [], 0
            chunks.append(sentence[:chunk_size])
            sentence = sentence[chunk_size - overlap:]
        if current_len + len(sentence) + 1 > chunk_size and current:
            chunks.append(" ".join(current))
            tail, tail_len = [], 0
            for s in reversed(current):
                if tail_len + len(s) > overlap:
                    break
                tail.insert(0, s)
                tail_len += len(s) + 1
            current, current_len = tail, tail_len
        current.append(sentence)
        current_len += len(sentence) + 1
    if current:
        chunks.append(" ".join(current))
    return [c.strip() for c in chunks if c.strip()]


def chunk_document(
    file_bytes: bytes, filename: str, chunk_size: int = 1000, overlap: int = 200
) -> list[Chunk]:
    chunks: list[Chunk] = []
    for page, text in extract_pages(file_bytes, filename):
        for piece in chunk_text(text, chunk_size, overlap):
            chunks.append(
                Chunk(
                    id=f"{filename}#{len(chunks)}",
                    text=piece,
                    source=filename,
                    page=page,
                    chunk_index=len(chunks),
                )
            )
    return chunks
