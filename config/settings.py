"""
Central configuration for the Research Assistant.
All tuneable parameters live here - change once, applied everywhere.
"""

from pydantic_settings import BaseSettings
from pydantic import Field
from typing import Literal


class Settings(BaseSettings):
    # LLM provider
    llm_provider: Literal["openai", "anthropic"] = "openai"
    openai_api_key: str = ""
    openai_model: str = "gpt-4o"
    anthropic_api_key: str = ""
    anthropic_model: str = "claude-opus-4-6"

    # Embeddings
    embedding_model: str = "BAAI/bge-m3"
    embedding_dim: int = 1024
    embedding_batch_size: int = 64

    # Chunking
    chunk_strategy: Literal["semantic", "recursive", "fixed"] = "semantic"
    chunk_size: int = 512
    chunk_overlap: int = 64
    semantic_threshold: float = 0.85

    # Qdrant
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str = ""
    qdrant_collection: str = "research_papers"

    # Retrieval
    top_k_dense: int = 40
    top_k_sparse: int = 40
    top_k_rerank: int = 8
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    rrf_k: int = 60

    # HyDE
    use_hyde: bool = True
    hyde_num_docs: int = 3

    # Agents
    tavily_api_key: str = ""
    max_sub_questions: int = 4
    web_search_threshold: float = 0.5
    max_agent_iterations: int = 6

    # Generation
    max_tokens_qa: int = 1024
    max_tokens_litreview: int = 4096
    temperature: float = 0.1

    # RAGAS
    ragas_batch_size: int = 10
    eval_output_dir: str = "evaluation/results"

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


settings = Settings()