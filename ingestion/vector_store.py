"""
Vector store: Qdrant (dense ANN) + BM25 index (sparse).
Both are kept in sync — every ingested chunk lives in both.
"""

from __future__ import annotations
import json
import pickle
from pathlib import Path
from typing import Any

from loguru import logger
from rank_bm25 import BM25Okapi

from config.settings import settings
from config.models import Chunk, PaperMetadata, RetrievedChunk


class VectorStore:
    """
    Unified interface over Qdrant (dense) + BM25 (sparse).
    Call upsert_chunks() to add documents, then search_dense() / search_sparse() / search_hybrid().
    """

    BM25_PATH = Path("data/bm25_index.pkl")

    def __init__(self):
        self._qdrant = None
        self._bm25: BM25Okapi | None = None
        self._bm25_chunks: list[Chunk] = []   # parallel list for BM25 lookup

    # ── Qdrant setup ──────────────────────────────────────────────────────────

    def _get_qdrant(self):
        if self._qdrant is not None:
            return self._qdrant
        from qdrant_client import QdrantClient
        from qdrant_client.models import Distance, VectorParams

        client = QdrantClient(
            url=settings.qdrant_url,
            api_key=settings.qdrant_api_key or None,
        )

        # Create collection if it doesn't exist
        existing = [c.name for c in client.get_collections().collections]
        if settings.qdrant_collection not in existing:
            client.create_collection(
                collection_name=settings.qdrant_collection,
                vectors_config=VectorParams(
                    size=settings.embedding_dim,
                    distance=Distance.COSINE,
                ),
            )
            logger.info(f"Created Qdrant collection: {settings.qdrant_collection}")

        self._qdrant = client
        return client

    # ── Upsert ────────────────────────────────────────────────────────────────

    def upsert_chunks(self, chunks: list[Chunk]) -> None:
        """Store chunks in Qdrant and update BM25 index."""
        self._upsert_qdrant(chunks)
        self._update_bm25(chunks)

    def _upsert_qdrant(self, chunks: list[Chunk]) -> None:
        from qdrant_client.models import PointStruct

        client = self._get_qdrant()
        points = []

        for chunk in chunks:
            if chunk.embedding is None:
                logger.warning(f"Chunk {chunk.chunk_id} has no embedding — skipping Qdrant upsert")
                continue

            payload: dict[str, Any] = {
                "chunk_id":   chunk.chunk_id,
                "paper_id":   chunk.paper_id,
                "text":       chunk.text,
                "section":    chunk.section,
                "chunk_index": chunk.chunk_index,
                # Flatten PaperMetadata for Qdrant payload
                "title":      chunk.metadata.title,
                "authors":    chunk.metadata.authors,
                "year":       chunk.metadata.year,
                "source":     chunk.metadata.source,
                "url":        chunk.metadata.url,
                "abstract":   chunk.metadata.abstract,
            }
            points.append(PointStruct(
                id=abs(hash(chunk.chunk_id)) % (2**63),
                vector=chunk.embedding,
                payload=payload,
            ))

        if points:
            client.upsert(collection_name=settings.qdrant_collection, points=points)
            logger.info(f"Upserted {len(points)} points to Qdrant")

    def _update_bm25(self, new_chunks: list[Chunk]) -> None:
        self._bm25_chunks.extend(new_chunks)
        tokenized = [c.text.lower().split() for c in self._bm25_chunks]
        self._bm25 = BM25Okapi(tokenized)

        # Persist to disk so BM25 survives restarts
        self.BM25_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(self.BM25_PATH, "wb") as f:
            pickle.dump((self._bm25, self._bm25_chunks), f)
        logger.info(f"BM25 index updated ({len(self._bm25_chunks)} total chunks)")

    def load_bm25(self) -> bool:
        """Load BM25 index from disk. Returns True if successful."""
        if self.BM25_PATH.exists():
            with open(self.BM25_PATH, "rb") as f:
                self._bm25, self._bm25_chunks = pickle.load(f)
            logger.info(f"Loaded BM25 index ({len(self._bm25_chunks)} chunks)")
            return True
        return False

    # ── Search ────────────────────────────────────────────────────────────────

    def search_dense(self, query_embedding: list[float], top_k: int | None = None) -> list[RetrievedChunk]:
        """ANN search in Qdrant."""
        top_k = top_k or settings.top_k_dense
        client = self._get_qdrant()

        results = client.search(
            collection_name=settings.qdrant_collection,
            query_vector=query_embedding,
            limit=top_k,
            with_payload=True,
        )

        retrieved = []
        for r in results:
            p = r.payload
            meta = PaperMetadata(
                title=p["title"], authors=p["authors"], year=p["year"],
                source=p["source"], paper_id=p["paper_id"],
                abstract=p.get("abstract", ""), url=p.get("url", ""),
            )
            chunk = Chunk(
                chunk_id=p["chunk_id"], paper_id=p["paper_id"],
                text=p["text"], metadata=meta,
                section=p.get("section", ""), chunk_index=p.get("chunk_index", 0),
            )
            retrieved.append(RetrievedChunk(chunk=chunk, score=r.score, retrieval_method="dense"))

        return retrieved

    def search_sparse(self, query: str, top_k: int | None = None) -> list[RetrievedChunk]:
        """BM25 keyword search."""
        top_k = top_k or settings.top_k_sparse
        if self._bm25 is None:
            self.load_bm25()
        if self._bm25 is None:
            logger.warning("BM25 index not available")
            return []

        tokens = query.lower().split()
        scores = self._bm25.get_scores(tokens)

        # Get top_k indices
        import numpy as np
        top_indices = np.argsort(scores)[::-1][:top_k]

        retrieved = []
        for idx in top_indices:
            if scores[idx] <= 0:
                break
            chunk = self._bm25_chunks[idx]
            retrieved.append(RetrievedChunk(
                chunk=chunk,
                score=float(scores[idx]),
                retrieval_method="sparse",
            ))

        return retrieved


# Singleton
vector_store = VectorStore()
