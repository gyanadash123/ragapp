"""Document extraction and chunking."""

from __future__ import annotations

import io
import re
from typing import Optional
from html.parser import HTMLParser

from ragapp.models import Chunk
from ragapp.openrouter import OpenRouterError, chat_completion

SUPPORTED_EXTENSIONS = ["pdf", "docx", "txt", "md", "csv", "json", "html", "log"]


class _StructuredHTMLParser(HTMLParser):
    _block_tags = {
        "article", "blockquote", "br", "dd", "div", "dl", "dt", "li", "ol",
        "p", "section", "table", "tr", "ul",
    }

    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []

    def handle_starttag(self, tag: str, _attrs: list[tuple[str, Optional[str]]]) -> None:
        if tag == "img":
            alt_text = next(
                (value for key, value in _attrs if key.lower() == "alt"),
                None,
            )
            if alt_text:
                self.parts.append(f" {alt_text} ")
        elif tag in {f"h{level}" for level in range(1, 7)}:
            self.parts.append("\n\n# ")
        elif tag in self._block_tags:
            self.parts.append("\n\n")
        elif tag in {"td", "th"}:
            self.parts.append(" | ")

    def handle_endtag(self, tag: str) -> None:
        if tag in self._block_tags or tag in {f"h{level}" for level in range(1, 7)}:
            self.parts.append("\n\n")

    def handle_data(self, data: str) -> None:
        self.parts.append(data)


def extract_pages(
    file_bytes: bytes,
    filename: str,
    preserve_structure: bool = False,
) -> list[tuple[Optional[int], str]]:
    """Return [(page_number_or_None, text), ...] for a supported file."""
    name = filename.lower()
    if name.endswith(".pdf"):
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(file_bytes))
        return [(i + 1, page.extract_text() or "") for i, page in enumerate(reader.pages)]
    if name.endswith(".docx"):
        from docx import Document

        doc = Document(io.BytesIO(file_bytes))
        parts = []
        for paragraph in doc.paragraphs:
            text = paragraph.text.strip()
            if not text:
                continue
            if preserve_structure:
                style_name = paragraph.style.name if paragraph.style else ""
                style = style_name.lower() if style_name else ""
                if style == "title":
                    text = f"# {text}"
                else:
                    heading = re.match(r"heading\s+([1-6])", style)
                    if heading:
                        text = f"{'#' * int(heading.group(1))} {text}"
            parts.append(text)
        for table in doc.tables:
            for row in table.rows:
                parts.append(" | ".join(cell.text.strip() for cell in row.cells))
        return [(None, "\n".join(parts))]
    if name.endswith(".html") and preserve_structure:
        parser = _StructuredHTMLParser()
        parser.feed(file_bytes.decode("utf-8", errors="ignore"))
        return [(None, "".join(parser.parts))]
    return [(None, file_bytes.decode("utf-8", errors="ignore"))]


def _chunk_by_sentence(text: str, chunk_size: int, overlap: int) -> list[str]:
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


def _chunk_by_paragraph(text: str, chunk_size: int, overlap: int) -> list[str]:
    paragraphs = [p.strip() for p in re.split(r"\n+", text) if p.strip()]
    units: list[str] = []
    for paragraph in paragraphs:
        if len(paragraph) > chunk_size:
            units.extend(_chunk_by_sentence(paragraph, chunk_size, overlap))
        else:
            units.append(paragraph)

    chunks: list[str] = []
    current = ""
    for unit in units:
        if not current:
            current = unit
        elif len(current) + 2 + len(unit) <= chunk_size:
            current = f"{current}\n\n{unit}"
        else:
            chunks.append(current)
            room = max(0, chunk_size - len(unit) - 2)
            tail = current[-min(overlap, room):] if overlap and room else ""
            current = f"{tail}\n\n{unit}" if tail else unit
    if current:
        chunks.append(current)
    return chunks


def _chunk_by_fixed_size(text: str, chunk_size: int, overlap: int) -> list[str]:
    step = chunk_size - overlap
    chunks: list[str] = []
    start = 0
    while start < len(text):
        chunks.append(text[start:start + chunk_size])
        if start + chunk_size >= len(text):
            break
        start += step
    return chunks


def _recursive_chunks(text: str, chunk_size: int) -> list[str]:
    separators = [
        (r"\n\s*\n+", "\n\n"),
        (r"\n+", "\n"),
        (r"(?<=[.!?])\s+", " "),
        (r"\s+", " "),
    ]

    def split_piece(piece: str, separator_index: int) -> list[str]:
        piece = piece.strip()
        if len(piece) <= chunk_size:
            return [piece] if piece else []
        if separator_index == len(separators):
            return _chunk_by_fixed_size(piece, chunk_size, 0)

        pattern, joiner = separators[separator_index]
        parts = re.split(pattern, piece)
        if len(parts) == 1:
            return split_piece(piece, separator_index + 1)

        result: list[str] = []
        current = ""
        for part in parts:
            part = part.strip()
            if not part:
                continue
            if len(part) > chunk_size:
                if current:
                    result.append(current)
                    current = ""
                result.extend(split_piece(part, separator_index + 1))
            elif not current:
                current = part
            elif len(current) + len(joiner) + len(part) <= chunk_size:
                current = f"{current}{joiner}{part}"
            else:
                result.append(current)
                current = part
        if current:
            result.append(current)
        return result

    return split_piece(text, 0)


def _apply_overlap(chunks: list[str], chunk_size: int, overlap: int) -> list[str]:
    if not overlap:
        return chunks
    result = [chunks[0]] if chunks else []
    for index in range(1, len(chunks)):
        core = chunks[index]
        room = max(0, chunk_size - len(core) - 1)
        prefix = chunks[index - 1][-min(overlap, room):] if room else ""
        result.append(f"{prefix} {core}" if prefix else core)
    return result


def _chunk_by_recursive(text: str, chunk_size: int, overlap: int) -> list[str]:
    core_size = max(1, chunk_size - overlap - 1) if overlap else chunk_size
    cores = _recursive_chunks(text, core_size)
    return _apply_overlap(cores, chunk_size, overlap)


def _chunk_by_structure(text: str, chunk_size: int, overlap: int) -> list[str]:
    sections = re.split(r"(?m)(?=^#{1,6}\s+)", text.strip())
    chunks: list[str] = []
    for section in sections:
        section = section.strip()
        if not section:
            continue
        heading = re.match(r"^(#{1,6}\s+[^\n]+)(?:\n+|$)(.*)$", section, re.DOTALL)
        if not heading:
            chunks.extend(_chunk_by_paragraph(section, chunk_size, overlap))
            continue

        title, body = heading.group(1), heading.group(2).strip()
        body_size = chunk_size - len(title) - 2
        if body_size < 1:
            chunks.extend(_chunk_by_recursive(section, chunk_size, overlap))
            continue
        body_overlap = min(overlap, body_size - 1)
        body_chunks = _chunk_by_paragraph(body, body_size, body_overlap)
        if not body_chunks:
            chunks.append(title)
        else:
            chunks.extend(f"{title}\n\n{part}" for part in body_chunks)
    return chunks


def _chunk_by_semantic(text: str, chunk_size: int, overlap: int) -> list[str]:
    from sklearn.feature_extraction.text import TfidfVectorizer

    core_size = max(1, chunk_size - overlap - 1) if overlap else chunk_size
    sentences = [
        sentence.strip()
        for sentence in re.split(r"(?<=[.!?])\s+|\n+", text)
        if sentence.strip()
    ]
    expanded: list[str] = []
    for sentence in sentences:
        if len(sentence) > core_size:
            expanded.extend(_recursive_chunks(sentence, core_size))
        else:
            expanded.append(sentence)
    if not expanded:
        return []

    try:
        vectors = TfidfVectorizer().fit_transform(expanded)
    except ValueError:
        return _apply_overlap(_recursive_chunks(text, core_size), chunk_size, overlap)

    cores: list[str] = []
    current = expanded[0]
    for index, sentence in enumerate(expanded[1:], 1):
        similarity = float(
            vectors.getrow(index - 1).multiply(vectors.getrow(index)).sum()
        )
        if similarity < 0.15 or len(current) + len(sentence) + 1 > core_size:
            cores.append(current)
            current = sentence
        else:
            current = f"{current} {sentence}"
    cores.append(current)
    return _apply_overlap(cores, chunk_size, overlap)


def _chunk_by_sliding_window(text: str, chunk_size: int, overlap: int) -> list[str]:
    sentences = [
        sentence.strip()
        for sentence in re.split(r"(?<=[.!?])\s+|\n+", text)
        if sentence.strip()
    ]
    units: list[str] = []
    for sentence in sentences:
        if len(sentence) > chunk_size:
            units.extend(_recursive_chunks(sentence, chunk_size))
        else:
            units.append(sentence)

    chunks: list[str] = []
    current = ""
    for unit in units:
        if not current:
            current = unit
        elif len(current) + len(unit) + 1 <= chunk_size:
            current = f"{current} {unit}"
        else:
            chunks.append(current)
            room = max(0, chunk_size - len(unit) - 1)
            prefix = current[-min(overlap, room):] if overlap and room else ""
            current = f"{prefix} {unit}" if prefix else unit
    if current:
        chunks.append(current)
    return chunks


def _enrich_with_openrouter(
    pieces: list[str],
    filename: str,
    api_key: str | None,
    model: str,
    base_url: str,
) -> list[str]:
    enriched: list[str] = []
    for index, piece in enumerate(pieces):
        surrounding = "\n\n".join(
            pieces[max(0, index - 1):index] + [piece] + pieces[index + 1:index + 2]
        )
        try:
            context = chat_completion(
                [
                    {
                        "role": "system",
                        "content": (
                            "Write one concise context sentence for the text chunk. "
                            "Use only the supplied document text and do not invent facts."
                        ),
                    },
                    {
                        "role": "user",
                        "content": (
                            f"Document: {filename}\n"
                            f"Nearby document text:\n{surrounding}\n\n"
                            f"Create context for this chunk:\n{piece}"
                        ),
                    },
                ],
                api_key,
                model,
                base_url,
            )
        except OpenRouterError as exc:
            raise RuntimeError(
                f"OpenRouter context enrichment failed for {filename}, "
                f"chunk {index + 1}: {exc}"
            ) from exc
        enriched.append(f"Context: {context}\n\n{piece}")
    return enriched


def chunk_text(
    text: str,
    chunk_size: int,
    overlap: int,
    strategy: str,
) -> list[str]:
    """Split text using a selectable boundary strategy."""
    text = re.sub(r"\n{3,}", "\n\n", text.strip())
    if not text:
        return []
    if chunk_size < 1:
        raise ValueError("chunk_size must be greater than zero")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be at least zero and smaller than chunk_size")
    if strategy not in {
        "fixed", "recursive", "structure", "sentence_paragraph", "semantic",
        "context_enriched", "sliding_window", "sentence", "paragraph",
    }:
        raise ValueError(f"Unknown chunking strategy: {strategy}")
    if strategy == "context_enriched":
        raise ValueError("Context-enriched chunking requires chunk_document and OpenRouter.")
    if len(text) <= chunk_size:
        return [text]

    if strategy in {"sentence_paragraph", "sentence"}:
        return _chunk_by_sentence(text, chunk_size, overlap)
    if strategy == "paragraph":
        return _chunk_by_paragraph(text, chunk_size, overlap)
    if strategy == "fixed":
        return _chunk_by_fixed_size(text, chunk_size, overlap)
    if strategy == "recursive":
        return _chunk_by_recursive(text, chunk_size, overlap)
    if strategy == "structure":
        return _chunk_by_structure(text, chunk_size, overlap)
    if strategy == "semantic":
        return _chunk_by_semantic(text, chunk_size, overlap)
    return _chunk_by_sliding_window(text, chunk_size, overlap)


def chunk_document(
    file_bytes: bytes,
    filename: str,
    chunk_size: int,
    overlap: int,
    strategy: str,
    openrouter_api_key: str | None = None,
    openrouter_model: str | None = None,
    openrouter_base_url: str | None = None,
) -> list[Chunk]:
    chunks: list[Chunk] = []
    for page, text in extract_pages(
        file_bytes,
        filename,
        preserve_structure=strategy == "structure",
    ):
        base_strategy = "sentence_paragraph" if strategy == "context_enriched" else strategy
        pieces = chunk_text(text, chunk_size, overlap, base_strategy)
        if strategy == "context_enriched":
            if not openrouter_model or not openrouter_base_url:
                raise ValueError(
                    "Context-enriched chunking requires OPENROUTER_MODEL "
                    "and OPENROUTER_BASE_URL."
                )
            pieces = _enrich_with_openrouter(
                pieces,
                filename,
                openrouter_api_key,
                openrouter_model,
                openrouter_base_url,
            )
        for piece in pieces:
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
