"""
Chunking strategies: semantic (best quality), recursive (balanced), fixed (fast).
Strategy is set in config/settings.py — chunk_strategy.
"""

from __future__ import annotations
import hashlib
import re
from typing import Callable

from loguru import logger
from config.settings import settings
from config.models import Chunk, PaperMetadata


# ── Section detection ─────────────────────────────────────────────────────────

SECTION_PATTERNS = [
    r"^(abstract|introduction|background|related work|methodology|methods|"
    r"experiments?|results?|discussion|conclusion|references?)[\s\.:]*$",
]

def detect_section(line: str) -> str | None:
    line = line.strip().lower()
    for pattern in SECTION_PATTERNS:
        if re.match(pattern, line, re.IGNORECASE):
            return line.title()
    return None


def split_into_sections(text: str) -> list[tuple[str, str]]:
    """Split document into (section_name, section_text) pairs."""
    sections: list[tuple[str, str]] = []
    current_section = "Body"
    current_lines: list[str] = []

    for line in text.splitlines():
        section = detect_section(line)
        if section and current_lines:
            sections.append((current_section, "\n".join(current_lines)))
            current_section = section
            current_lines = []
        else:
            current_lines.append(line)

    if current_lines:
        sections.append((current_section, "\n".join(current_lines)))

    return sections if sections else [("Body", text)]


# ── Chunking strategies ───────────────────────────────────────────────────────

def fixed_chunk(text: str, size: int, overlap: int) -> list[str]:
    """Simple fixed-size chunking on word boundaries."""
    words = text.split()
    chunks = []
    i = 0
    while i < len(words):
        chunk_words = words[i : i + size]
        chunks.append(" ".join(chunk_words))
        i += size - overlap
    return chunks


def recursive_chunk(text: str) -> list[str]:
    """LangChain RecursiveCharacterTextSplitter — respects paragraph/sentence boundaries."""
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size * 4,   # chars ≈ tokens × 4
        chunk_overlap=settings.chunk_overlap * 4,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return splitter.split_text(text)


def semantic_chunk(text: str, embed_fn: Callable[[list[str]], list[list[float]]]) -> list[str]:
    """
    Semantic chunking: split on sentence boundaries, then merge until
    cosine similarity drops below threshold (topic shift).
    Falls back to recursive if sentence count is very low.
    """
    import numpy as np

    sentences = re.split(r"(?<=[.!?])\s+", text)
    sentences = [s.strip() for s in sentences if len(s.strip()) > 20]

    if len(sentences) < 4:
        return recursive_chunk(text)

    # Embed all sentences in one batch
    embeddings = embed_fn(sentences)

    def cosine(a: list[float], b: list[float]) -> float:
        a, b = np.array(a), np.array(b)
        return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))

    chunks: list[str] = []
    current: list[str] = [sentences[0]]

    for i in range(1, len(sentences)):
        sim = cosine(embeddings[i - 1], embeddings[i])
        if sim < settings.semantic_threshold:
            # Topic shift detected — flush current chunk
            chunks.append(" ".join(current))
            current = [sentences[i]]
        else:
            current.append(sentences[i])

    if current:
        chunks.append(" ".join(current))

    # Merge very short chunks with their neighbour
    merged: list[str] = []
    for chunk in chunks:
        if merged and len(chunk.split()) < 30:
            merged[-1] += " " + chunk
        else:
            merged.append(chunk)

    return merged


# ── Main entry point ──────────────────────────────────────────────────────────

def chunk_document(
    text: str,
    metadata: PaperMetadata,
    embed_fn: Callable[[list[str]], list[list[float]]] | None = None,
) -> list[Chunk]:
    """
    Chunk a document using the configured strategy.
    Returns a flat list of Chunk objects with metadata and section labels.
    """
    sections = split_into_sections(text)
    all_chunks: list[Chunk] = []
    global_index = 0

    for section_name, section_text in sections:
        if not section_text.strip():
            continue

        strategy = settings.chunk_strategy

        if strategy == "semantic" and embed_fn is not None:
            raw_chunks = semantic_chunk(section_text, embed_fn)
        elif strategy == "recursive":
            raw_chunks = recursive_chunk(section_text)
        else:
            raw_chunks = fixed_chunk(
                section_text,
                size=settings.chunk_size,
                overlap=settings.chunk_overlap,
            )

        for raw in raw_chunks:
            raw = raw.strip()
            if len(raw.split()) < 15:
                continue  # skip near-empty chunks

            chunk_id = hashlib.md5(
                f"{metadata.paper_id}:{global_index}:{raw[:50]}".encode()
            ).hexdigest()[:16]

            all_chunks.append(
                Chunk(
                    chunk_id=chunk_id,
                    paper_id=metadata.paper_id,
                    text=raw,
                    metadata=metadata,
                    section=section_name,
                    chunk_index=global_index,
                )
            )
            global_index += 1

    logger.info(
        f"Chunked '{metadata.title[:50]}' → {len(all_chunks)} chunks "
        f"(strategy={settings.chunk_strategy})"
    )
    return all_chunks
