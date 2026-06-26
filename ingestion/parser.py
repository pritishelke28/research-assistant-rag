"""
Document parsers for PDFs (local) and arxiv (remote).
Returns structured text + PaperMetadata ready for chunking.
"""

from __future__ import annotations
import hashlib
import re
from pathlib import Path
from typing import Generator
from loguru import logger

from config.models import PaperMetadata


# ── PDF parser ────────────────────────────────────────────────────────────────

def parse_pdf(pdf_path: str | Path) -> tuple[str, PaperMetadata]:
    """
    Extract full text and best-effort metadata from a PDF.
    Uses pdfplumber for layout-aware extraction; falls back to raw text.
    """
    import pdfplumber

    pdf_path = Path(pdf_path)
    pages_text: list[str] = []

    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            text = page.extract_text(x_tolerance=2, y_tolerance=2)
            if text:
                pages_text.append(text)

    full_text = "\n\n".join(pages_text)

    # Heuristic metadata extraction from first page
    first_page = pages_text[0] if pages_text else ""
    title = _extract_title(first_page) or pdf_path.stem
    authors = _extract_authors(first_page)
    year = _extract_year(first_page)
    paper_id = hashlib.md5(full_text[:500].encode()).hexdigest()[:12]

    metadata = PaperMetadata(
        title=title,
        authors=authors,
        year=year,
        source="pdf",
        paper_id=paper_id,
        url=str(pdf_path),
    )

    logger.info(f"Parsed PDF: {title!r} ({len(full_text)} chars, {len(pages_text)} pages)")
    return full_text, metadata


def _extract_title(text: str) -> str:
    """First non-empty line of significant length is usually the title."""
    for line in text.splitlines():
        line = line.strip()
        if 20 < len(line) < 200 and not line.startswith("http"):
            return line
    return ""


def _extract_authors(text: str) -> list[str]:
    """Crude heuristic: look for lines with comma-separated proper names near the top."""
    lines = text.splitlines()[:30]
    for line in lines:
        if re.search(r"[A-Z][a-z]+ [A-Z][a-z]+", line) and "," in line:
            parts = [p.strip() for p in line.split(",") if p.strip()]
            if all(re.match(r"[A-Z][a-z]", p) for p in parts[:3]):
                return parts[:8]
    return ["Unknown"]


def _extract_year(text: str) -> int:
    match = re.search(r"\b(19|20)\d{2}\b", text[:500])
    return int(match.group()) if match else 2024


# ── Arxiv fetcher ─────────────────────────────────────────────────────────────

def fetch_arxiv_papers(
    query: str,
    max_results: int = 50,
    download_pdfs: bool = False,
    save_dir: str | Path = "data/arxiv",
) -> Generator[tuple[str, PaperMetadata], None, None]:
    """
    Search arxiv, yield (full_abstract_text, metadata) for each paper.
    Set download_pdfs=True to also download and parse full PDFs.
    """
    import arxiv

    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    client = arxiv.Client()
    search = arxiv.Search(
        query=query,
        max_results=max_results,
        sort_by=arxiv.SortCriterion.Relevance,
    )

    for result in client.results(search):
        paper_id = result.entry_id.split("/")[-1]
        metadata = PaperMetadata(
            title=result.title,
            authors=[a.name for a in result.authors],
            year=result.published.year,
            source="arxiv",
            paper_id=paper_id,
            abstract=result.summary,
            url=result.entry_id,
            journal=result.journal_ref or "",
        )

        if download_pdfs:
            pdf_path = save_dir / f"{paper_id}.pdf"
            if not pdf_path.exists():
                logger.info(f"Downloading {paper_id}...")
                result.download_pdf(dirpath=str(save_dir), filename=f"{paper_id}.pdf")
            text, _ = parse_pdf(pdf_path)
            # Prepend abstract for better retrieval of key claims
            text = f"Abstract: {result.summary}\n\n{text}"
        else:
            # Abstract-only mode — still useful for large corpora
            text = f"Title: {result.title}\n\nAbstract: {result.summary}"

        logger.info(f"Fetched arxiv:{paper_id} — {result.title[:60]}")
        yield text, metadata


# ── Batch ingestion entry point ───────────────────────────────────────────────

def load_documents_from_dir(pdf_dir: str | Path) -> list[tuple[str, PaperMetadata]]:
    """Load all PDFs from a directory. Returns list of (text, metadata) tuples."""
    pdf_dir = Path(pdf_dir)
    results = []
    pdf_files = list(pdf_dir.glob("*.pdf"))
    logger.info(f"Found {len(pdf_files)} PDFs in {pdf_dir}")
    for pdf_path in pdf_files:
        try:
            text, meta = parse_pdf(pdf_path)
            results.append((text, meta))
        except Exception as e:
            logger.warning(f"Failed to parse {pdf_path.name}: {e}")
    return results
