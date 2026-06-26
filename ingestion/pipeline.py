"""
Ingestion pipeline orchestrator.
Call ingest_pdfs() or ingest_arxiv() — handles parse → chunk → embed → store end-to-end.
"""

from __future__ import annotations
from pathlib import Path

from loguru import logger
from tqdm import tqdm

from ingestion.parser import parse_pdf, fetch_arxiv_papers, load_documents_from_dir
from ingestion.chunker import chunk_document
from ingestion.embedder import embedder
from ingestion.vector_store import vector_store
from config.models import PaperMetadata


def _ingest_document(text: str, metadata: PaperMetadata) -> int:
    """Chunk → embed → store a single document. Returns chunk count."""
    # Chunk (semantic chunker uses embedder as embed_fn)
    chunks = chunk_document(
        text=text,
        metadata=metadata,
        embed_fn=embedder.embed,
    )

    # Embed all chunks in one batched pass
    chunks = embedder.embed_chunks(chunks)

    # Store in Qdrant + BM25
    vector_store.upsert_chunks(chunks)

    return len(chunks)


def ingest_pdfs(pdf_dir: str | Path) -> dict:
    """
    Ingest all PDFs from a directory.
    Returns summary stats.
    """
    docs = load_documents_from_dir(pdf_dir)
    total_chunks = 0
    failed = []

    for text, metadata in tqdm(docs, desc="Ingesting PDFs"):
        try:
            n = _ingest_document(text, metadata)
            total_chunks += n
        except Exception as e:
            logger.error(f"Failed to ingest {metadata.title}: {e}")
            failed.append(metadata.title)

    summary = {
        "papers_ingested": len(docs) - len(failed),
        "papers_failed": len(failed),
        "total_chunks": total_chunks,
        "failed_titles": failed,
    }
    logger.info(f"Ingestion complete: {summary}")
    return summary


def ingest_arxiv(
    query: str,
    max_results: int = 50,
    download_pdfs: bool = False,
) -> dict:
    """
    Fetch and ingest papers from arxiv.
    With download_pdfs=False, ingests abstract text only (much faster for exploration).
    """
    total_chunks = 0
    paper_count = 0
    failed = []

    for text, metadata in tqdm(
        fetch_arxiv_papers(query, max_results=max_results, download_pdfs=download_pdfs),
        total=max_results,
        desc=f"Ingesting arxiv:{query[:30]}",
    ):
        try:
            n = _ingest_document(text, metadata)
            total_chunks += n
            paper_count += 1
        except Exception as e:
            logger.error(f"Failed to ingest arxiv paper: {e}")
            failed.append(metadata.title)

    summary = {
        "papers_ingested": paper_count,
        "papers_failed": len(failed),
        "total_chunks": total_chunks,
    }
    logger.info(f"Arxiv ingestion complete: {summary}")
    return summary
