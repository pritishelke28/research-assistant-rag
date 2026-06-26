"""
Embedding model wrapper.
Uses sentence-transformers (BGE-M3 by default) with batched inference.
Drop-in replacement with OpenAI embeddings by changing settings.embedding_model.
"""

from __future__ import annotations
import numpy as np
from loguru import logger
from tqdm import tqdm

from config.settings import settings
from config.models import Chunk


class EmbeddingModel:
    """Wraps sentence-transformers with batching. Exposes embed() for lists of strings."""

    def __init__(self):
        self._model = None   # lazy load
        self._use_openai = settings.embedding_model.startswith("text-embedding")

    def _load(self):
        if self._model is not None:
            return
        if self._use_openai:
            from openai import OpenAI
            self._model = OpenAI(api_key=settings.openai_api_key)
            logger.info(f"Loaded OpenAI embeddings: {settings.embedding_model}")
        else:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(
                settings.embedding_model,
                device="cpu",        # change to "cuda" if GPU available
            )
            logger.info(f"Loaded SentenceTransformer: {settings.embedding_model}")

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Embed a list of strings. Returns list of float vectors."""
        self._load()
        if not texts:
            return []

        if self._use_openai:
            return self._embed_openai(texts)
        return self._embed_st(texts)

    def _embed_st(self, texts: list[str]) -> list[list[float]]:
        batch_size = settings.embedding_batch_size
        all_embeddings: list[list[float]] = []

        for i in tqdm(range(0, len(texts), batch_size), desc="Embedding", leave=False):
            batch = texts[i : i + batch_size]
            vecs = self._model.encode(
                batch,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            all_embeddings.extend(vecs.tolist())

        return all_embeddings

    def _embed_openai(self, texts: list[str]) -> list[list[float]]:
        batch_size = 100  # OpenAI limit
        all_embeddings: list[list[float]] = []

        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            resp = self._model.embeddings.create(
                model=settings.embedding_model,
                input=batch,
            )
            all_embeddings.extend([d.embedding for d in resp.data])

        return all_embeddings

    def embed_chunks(self, chunks: list[Chunk]) -> list[Chunk]:
        """Embed a list of Chunk objects in-place. Returns them with .embedding set."""
        texts = [c.text for c in chunks]
        embeddings = self.embed(texts)
        for chunk, emb in zip(chunks, embeddings):
            chunk.embedding = emb
        logger.info(f"Embedded {len(chunks)} chunks (dim={len(embeddings[0])})")
        return chunks


# Singleton
embedder = EmbeddingModel()
