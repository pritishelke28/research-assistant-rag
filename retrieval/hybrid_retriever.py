"""
Hybrid retrieval engine.
Dense (Qdrant) + Sparse (BM25) → RRF fusion → CrossEncoder rerank.
Optionally uses HyDE (hypothetical document embeddings) for vague queries.
"""

from __future__ import annotations
import numpy as np
from loguru import logger

from config.settings import settings
from config.models import Chunk, RetrievedChunk
from ingestion.embedder import embedder
from ingestion.vector_store import vector_store
from config.llm_provider import llm


# ── HyDE ──────────────────────────────────────────────────────────────────────

def hyde_expand(query: str) -> list[float]:
    """
    Generate a hypothetical answer passage, embed it.
    The embedding often retrieves better results than embedding the query directly.
    """
    prompt = (
        f"Write a concise, factual passage (3-5 sentences) that would be a perfect answer "
        f"to the following research question. Write it as if extracted from an academic paper.\n\n"
        f"Question: {query}"
    )
    hypothetical_doc = llm.complete(prompt, max_tokens=256)
    logger.debug(f"HyDE doc: {hypothetical_doc[:100]}...")
    return embedder.embed([hypothetical_doc])[0]


# ── RRF fusion ────────────────────────────────────────────────────────────────

def reciprocal_rank_fusion(
    dense_results: list[RetrievedChunk],
    sparse_results: list[RetrievedChunk],
    k: int | None = None,
) -> list[RetrievedChunk]:
    """
    Combine dense and sparse ranked lists via Reciprocal Rank Fusion.
    RRF score = sum(1 / (k + rank)) across lists.
    """
    k = k or settings.rrf_k
    scores: dict[str, float] = {}
    chunk_map: dict[str, RetrievedChunk] = {}

    for rank, rc in enumerate(dense_results, start=1):
        cid = rc.chunk.chunk_id
        scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)
        chunk_map[cid] = rc

    for rank, rc in enumerate(sparse_results, start=1):
        cid = rc.chunk.chunk_id
        scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)
        chunk_map[cid] = rc

    sorted_ids = sorted(scores, key=lambda x: scores[x], reverse=True)

    fused = []
    for cid in sorted_ids:
        rc = chunk_map[cid]
        fused.append(RetrievedChunk(
            chunk=rc.chunk,
            score=scores[cid],
            retrieval_method="hybrid",
        ))

    return fused


# ── CrossEncoder reranking ────────────────────────────────────────────────────

class CrossEncoderReranker:
    def __init__(self):
        self._model = None

    def _load(self):
        if self._model is not None:
            return
        from sentence_transformers import CrossEncoder
        self._model = CrossEncoder(settings.reranker_model)
        logger.info(f"Loaded CrossEncoder: {settings.reranker_model}")

    def rerank(self, query: str, candidates: list[RetrievedChunk], top_k: int | None = None) -> list[RetrievedChunk]:
        """Score all candidates against the query; return top_k sorted by score."""
        top_k = top_k or settings.top_k_rerank
        if not candidates:
            return []

        self._load()
        pairs = [(query, rc.chunk.text) for rc in candidates]
        scores = self._model.predict(pairs)

        reranked = sorted(
            zip(candidates, scores),
            key=lambda x: x[1],
            reverse=True,
        )

        result = []
        for rc, score in reranked[:top_k]:
            result.append(RetrievedChunk(
                chunk=rc.chunk,
                score=float(score),
                retrieval_method="reranked",
            ))

        logger.debug(f"Reranked {len(candidates)} → top {len(result)} chunks")
        return result


reranker = CrossEncoderReranker()


# ── Main retrieval function ───────────────────────────────────────────────────

def retrieve(
    query: str,
    use_hyde: bool | None = None,
    top_k_dense: int | None = None,
    top_k_sparse: int | None = None,
    top_k_rerank: int | None = None,
) -> list[RetrievedChunk]:
    """
    Full hybrid retrieval pipeline for a single query string.
    Returns top_k_rerank chunks, sorted by reranker score.
    """
    use_hyde = use_hyde if use_hyde is not None else settings.use_hyde

    # 1. Embed query (with optional HyDE expansion)
    if use_hyde:
        query_embedding = hyde_expand(query)
    else:
        query_embedding = embedder.embed([query])[0]

    # 2. Dense retrieval
    dense_results = vector_store.search_dense(
        query_embedding=query_embedding,
        top_k=top_k_dense or settings.top_k_dense,
    )

    # 3. Sparse retrieval
    sparse_results = vector_store.search_sparse(
        query=query,
        top_k=top_k_sparse or settings.top_k_sparse,
    )

    logger.debug(f"Dense: {len(dense_results)}, Sparse: {len(sparse_results)} results")

    # 4. RRF fusion
    fused = reciprocal_rank_fusion(dense_results, sparse_results)

    # 5. CrossEncoder reranking on top candidates
    top_reranked = reranker.rerank(
        query=query,
        candidates=fused[:60],         # rerank top 60 candidates
        top_k=top_k_rerank or settings.top_k_rerank,
    )

    return top_reranked


# ── Multi-hop retrieval ───────────────────────────────────────────────────────

def retrieve_multi_hop(sub_questions: list[str]) -> dict[str, list[RetrievedChunk]]:
    """
    Run retrieval independently for each sub-question.
    Returns {sub_question: [RetrievedChunk, ...]} mapping.
    """
    results: dict[str, list[RetrievedChunk]] = {}
    for q in sub_questions:
        results[q] = retrieve(q)
        logger.info(f"Retrieved {len(results[q])} chunks for: {q[:60]}")
    return results
