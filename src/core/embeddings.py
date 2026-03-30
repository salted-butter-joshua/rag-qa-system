"""Embedding generation module using Ollama embeddings."""

from functools import lru_cache

from langchain_ollama import OllamaEmbeddings

from src.config import get_settings
from src.utils.logger import get_logger

logger = get_logger(__name__)


@lru_cache
def get_embeddings() -> OllamaEmbeddings:
    """Get cached Ollama embeddings instance.

    Returns:
        Configured OllamaEmbeddings instance
    """
    settings = get_settings()
    logger.info(f"Initializing embeddings model: {settings.embedding_model}")

    embeddings = OllamaEmbeddings(
        model=settings.embedding_model,
        base_url=settings.embedding_ollama_base_url,
    )

    logger.info("Embeddings model initialized successfully")
    return embeddings


class EmbeddingService:
    """Service for generating embeddings."""

    def __init__(self):
        """Initialize embedding service."""
        settings = get_settings()
        self.embeddings = get_embeddings()
        self.model_name = settings.embedding_model

    def embed_query(self, text: str) -> list[float]:
        """Generate embedding for a single query.

        Args:
            text: Query text

        Returns:
            Embedding vector as list of floats
        """
        logger.debug(f"Generating embedding for query: {text[:50]}...")
        return self.embeddings.embed_query(text)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Generate embeddings for multiple documents.

        Args:
            texts: List of document texts

        Returns:
            List of embedding vectors
        """
        logger.debug(f"Generating embeddings for {len(texts)} documents")
        return self.embeddings.embed_documents(texts)
