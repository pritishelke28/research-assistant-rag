"""Shared data models used across all layers of the pipeline."""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class PaperMetadata:
    title: str
    authors: list[str]
    year: int
    source: str                       # "pdf", "arxiv", "url"
    paper_id: str                     # hash or arxiv id
    abstract: str = ""
    url: str = ""
    journal: str = ""


@dataclass
class Chunk:
    chunk_id: str
    paper_id: str
    text: str
    metadata: PaperMetadata
    section: str = ""                 # e.g. "Introduction", "Methods"
    chunk_index: int = 0
    embedding: Optional[list[float]] = None

    def citation(self) -> str:
        authors = self.metadata.authors
        author_str = authors[0] + " et al." if len(authors) > 1 else authors[0]
        return f"[{author_str}, {self.metadata.year}, {self.section}]"


@dataclass
class RetrievedChunk:
    chunk: Chunk
    score: float
    retrieval_method: str             # "dense", "sparse", "hybrid"


@dataclass
class SubQuestion:
    question: str
    index: int
    answer: str = ""
    retrieved_chunks: list[RetrievedChunk] = field(default_factory=list)
    web_results: list[dict] = field(default_factory=list)


@dataclass
class AgentState:
    original_question: str
    sub_questions: list[SubQuestion] = field(default_factory=list)
    final_answer: str = ""
    citations: list[str] = field(default_factory=list)
    confidence: float = 0.0
    used_web_search: bool = False
    verification_passed: bool = False
    iteration: int = 0
