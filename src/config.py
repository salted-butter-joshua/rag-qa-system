"""Application configuration using pydantic-settings."""

from functools import lru_cache
from typing import Optional

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Ollama Configuration
    llm_ollama_base_url: str = "http://ollama_ip:8012"
    #embedding_ollama_base_url: str = "http://ollama_ip:8008"
    embedding_ollama_base_url: str = "http://ollama_ip:8000"

    # Chroma Configuration
    chroma_persist_directory: str = "./chroma_db"

    # Logical document catalog (JSON). Keeps doc_id ↔ vector_ids mapping across restarts.
    document_registry_path: str = "./data/document_registry.json"

    # Collection Settings
    collection_name: str = "rag_documents"
    kb_id: str = "default_kb"
    chunk_policy_version: str = "v2"

    # Document Processing Settings
    chunk_size: int = 1000
    chunk_overlap: int = 200

    # Model Configuration
    embedding_model: str = "nomic-embed-text"
    llm_model: str = "llama3.2"
    llm_temperature: float = 0.0

    # Retrieval Settings
    retrieval_k: int = 4
    retrieval_stage1_k: int = 4
    retrieval_stage2_k: int = 8
    retrieval_enable_planner: bool = True
    retrieval_strategy_weight_hierarchical: float = 1.05
    retrieval_strategy_weight_semantic: float = 1.0
    retrieval_strategy_weight_recursive: float = 1.02
    retrieval_strategy_weight_table: float = 1.1
    retrieval_strategy_weight_document: float = 0.98
    retrieval_level_weight_top: float = 0.9
    retrieval_level_weight_sub: float = 1.05
    retrieval_level_weight_bottom: float = 1.15
    retrieval_level_weight_large: float = 0.95
    retrieval_level_weight_medium: float = 1.0
    retrieval_level_weight_small: float = 1.1
    retrieval_dedup_enable: bool = True
    retrieval_containment_threshold: float = 0.82
    prompt_semantic_dedup_threshold: float = 0.92
    prompt_budget_chars: int = 12000
    prompt_max_docs: int = 8
    prompt_quota_top: int = 1
    prompt_quota_sub: int = 2
    prompt_quota_bottom: int = 6

    # Logging
    log_level: str = "INFO"

    # RAGAS Evaluation Settings
    enable_ragas_evaluation: bool = True
    ragas_timeout_seconds: float = 30.0
    ragas_log_results: bool = True
    ragas_llm_model: Optional[str] = None  # Defaults to llm_model if not set
    ragas_llm_temperature: Optional[float] = None  # Defaults to llm_temperature if not set
    ragas_embedding_model: Optional[str] = None  # Defaults to embedding_model if not set

    # API Settings
    api_host: str = "0.0.0.0"
    api_port: int = 8000

    # Application Info
    app_name: str = "RAG Q&A System"
    app_version: str = "0.1.0"


@lru_cache
def get_settings() -> Settings:
    """Get cached settings instance."""
    return Settings()
