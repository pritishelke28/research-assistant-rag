"""
Literature review generator.
Two-pass: (1) extract claims per paper → (2) synthesize into structured review sections.
"""

from __future__ import annotations
from loguru import logger
from retrieval.hybrid_retriever import retrieve
from config.llm_provider import llm
from config.settings import settings


REVIEW_SECTIONS = [
    "Background and Motivation",
    "Methodology and Approaches",
    "Key Findings and Results",
    "Limitations and Open Challenges",
    "Future Directions",
]


def _extract_paper_claims(paper_chunks: list[dict], max_chunks: int = 6) -> str:
    """Pass 1: extract key claims from a single paper's chunks."""
    chunk_texts = "\n\n".join(c["text"] for c in paper_chunks[:max_chunks])
    citation = paper_chunks[0]["citation"] if paper_chunks else ""

    prompt = f"""From the following research paper excerpts, extract 3-5 key claims or findings. 
Be precise. Format as a bullet list. Attribute with {citation}.

Excerpts:
{chunk_texts[:3000]}"""

    return llm.complete(prompt, max_tokens=512)


def _synthesize_section(section: str, all_claims: str, topic: str) -> str:
    """Pass 2: write one section of the literature review from aggregated claims."""
    prompt = f"""You are writing the '{section}' section of an academic literature review on: {topic}

Using ONLY the following paper claims and findings, write 2-4 cohesive paragraphs for this section.
Cite papers inline. Be academic and analytical — compare, contrast, and identify patterns.

Paper claims:
{all_claims[:4000]}

Write the '{section}' section:"""

    return llm.complete(
        prompt,
        system="You are an expert academic writer. Write in a formal, precise style.",
        max_tokens=settings.max_tokens_litreview // len(REVIEW_SECTIONS),
    )


def generate_literature_review(topic: str, num_papers_per_query: int = 8) -> dict:
    """
    Generate a structured literature review on a topic.

    Returns:
        {
            "title": str,
            "sections": {section_name: section_text, ...},
            "full_review": str,
            "citations": list[str],
        }
    """
    logger.info(f"Generating literature review on: {topic}")

    # 1. Retrieve relevant chunks across multiple query angles
    query_angles = [
        topic,
        f"{topic} methodology",
        f"{topic} results findings",
        f"{topic} limitations challenges",
        f"{topic} future work",
    ]

    all_chunks: list[dict] = []
    seen_ids: set[str] = set()

    for angle in query_angles:
        results = retrieve(angle, top_k_rerank=num_papers_per_query)
        for rc in results:
            cid = rc.chunk.chunk_id
            if cid not in seen_ids:
                all_chunks.append({
                    "text":     rc.chunk.text,
                    "score":    rc.score,
                    "citation": rc.chunk.citation(),
                    "paper_id": rc.chunk.paper_id,
                    "title":    rc.chunk.metadata.title,
                })
                seen_ids.add(cid)

    logger.info(f"Retrieved {len(all_chunks)} unique chunks from {len(set(c['paper_id'] for c in all_chunks))} papers")

    # 2. Pass 1: extract claims per paper
    by_paper: dict[str, list[dict]] = {}
    for chunk in all_chunks:
        by_paper.setdefault(chunk["paper_id"], []).append(chunk)

    paper_claims_list: list[str] = []
    citations: list[str] = []

    for paper_id, chunks in by_paper.items():
        claims = _extract_paper_claims(chunks)
        paper_claims_list.append(f"Paper: {chunks[0]['title']}\n{claims}")
        citations.append(chunks[0]["citation"])

    all_claims = "\n\n".join(paper_claims_list)

    # 3. Pass 2: synthesize each section
    sections: dict[str, str] = {}
    for section in REVIEW_SECTIONS:
        logger.info(f"Writing section: {section}")
        sections[section] = _synthesize_section(section, all_claims, topic)

    # 4. Assemble full review
    full_review_parts = [f"# Literature Review: {topic}\n"]
    for section, text in sections.items():
        full_review_parts.append(f"## {section}\n\n{text}")

    full_review_parts.append(f"\n## References\n" + "\n".join(f"- {c}" for c in citations))
    full_review = "\n\n".join(full_review_parts)

    return {
        "title": f"Literature Review: {topic}",
        "sections": sections,
        "full_review": full_review,
        "citations": citations,
        "num_papers": len(by_paper),
    }
