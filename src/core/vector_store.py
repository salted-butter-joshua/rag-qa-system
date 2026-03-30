"""Vector store module for Chroma operations."""

from functools import lru_cache
import json
from typing import Any
from uuid import uuid4

from langchain_chroma import Chroma
from langchain_core.documents import Document

from src.config import get_settings
from src.core.embeddings import get_embeddings
from src.utils.logger import get_logger

logger = get_logger(__name__)
settings = get_settings()


@lru_cache
def get_chroma_client() -> Chroma:
    """Get cached Chroma vector store instance.

    Returns:
        Configured Chroma instance
    """
    logger.info(f"Initializing Chroma with persist directory: {settings.chroma_persist_directory}")

    # Chroma will create the directory if it doesn't exist
    chroma = Chroma(
        collection_name=settings.collection_name,
        embedding_function=get_embeddings(),
        persist_directory=settings.chroma_persist_directory,
    )

    logger.info("Chroma client initialized successfully")
    return chroma


class VectorStoreService:
    """Service for managing vector store operations."""

    # Keep a lightweight in-memory registry for chunk metadata for visualization purposes.
    # This registry is best effort and kept until process restart.
    chunk_registry: dict[str, dict[str, Any]] = {}

    @staticmethod
    def _sanitize_metadata_value(value: Any) -> Any:
        """Normalize metadata values to Chroma-supported scalar types.

        Chroma metadata accepts: str, int, float, bool, None.
        Complex objects are serialized to compact JSON strings.
        """
        if value is None or isinstance(value, (str, int, float, bool)):
            return value
        if isinstance(value, (list, tuple, set, dict)):
            try:
                return json.dumps(value, ensure_ascii=False, separators=(",", ":"))
            except Exception:
                return str(value)
        return str(value)

    @classmethod
    def _sanitize_document_metadata(cls, document: Document) -> None:
        meta = document.metadata or {}
        document.metadata = {
            str(k): cls._sanitize_metadata_value(v)
            for k, v in meta.items()
        }

    def __init__(self, collection_name: str | None = None):
        """Initialize vector store service.

        Args:
            collection_name: Name of the Chroma collection (default from settings)
        """
        self.collection_name = collection_name or settings.collection_name
        self.vector_store = get_chroma_client()

        logger.info(f"VectorStoreService initialized for collection: {self.collection_name}")

    def add_documents(self, documents: list[Document]) -> list[str]:
        """Add documents to the vector store.

        Args:
            documents: List of Document objects to add

        Returns:
            List of document IDs
        """
        if not documents:
            logger.warning("No documents to add")
            return []

        logger.info(f"Adding {len(documents)} documents to collection")

        # Align metadata shape to Chroma constraints before upsert.
        for doc in documents:
            self._sanitize_document_metadata(doc)

        # Generate unique IDs for each document
        ids = [str(uuid4()) for _ in documents]

        # Add to vector store
        self.vector_store.add_documents(documents, ids=ids)

        # Keep lightweight metadata registry for UI inspection of chunk details
        for _id, document in zip(ids, documents):
            self.chunk_registry[_id] = {
                "id": _id,
                "content": document.page_content,
                "metadata": document.metadata,
            }

        logger.info(f"Successfully added {len(documents)} documents")
        return ids

    def delete_vector_ids(self, ids: list[str]) -> int:
        """Delete embeddings by Chroma point ids; cleans in-memory chunk_registry."""
        if not ids:
            return 0
        col = self.vector_store._collection
        batch_size = 256
        deleted = 0
        for i in range(0, len(ids), batch_size):
            chunk = ids[i : i + batch_size]
            col.delete(ids=chunk)
            deleted += len(chunk)
        for vid in ids:
            VectorStoreService.chunk_registry.pop(vid, None)
        logger.info(f"Deleted {deleted} vectors from Chroma by id")
        return deleted

    def delete_vectors_by_doc_id_metadata(self, doc_id: str) -> None:
        """Delete any remaining rows whose metadata doc_id matches (cleanup / legacy)."""
        col = self.vector_store._collection
        for where in ({"doc_id": doc_id}, {"doc_id": {"$eq": doc_id}}):
            try:
                col.delete(where=where)
                break
            except Exception as e:
                logger.debug(f"Chroma delete attempt where={where!r}: {e}")
        to_pop = [
            k
            for k, v in VectorStoreService.chunk_registry.items()
            if (v.get("metadata") or {}).get("doc_id") == doc_id
        ]
        for k in to_pop:
            VectorStoreService.chunk_registry.pop(k, None)
        logger.info(f"Chroma metadata cleanup doc_id={doc_id}, purged {len(to_pop)} chunk_registry entries")

    def search(
        self,
        query: str,
        k: int | None = None,
    ) -> list[Document]:
        """Search for similar documents.

        Args:
            query: Search query
            k: Number of results to return (default from settings)

        Returns:
            List of similar Document objects
        """
        k = k or settings.retrieval_k
        logger.debug(f"Searching for: {query[:50]}... (k={k})")

        results = self.vector_store.similarity_search(query, k=k)

        logger.debug(f"Found {len(results)} results")
        return results

    def search_with_scores(
        self,
        query: str,
        k: int | None = None,
    ) -> list[tuple[Document, float]]:
        """Search for similar documents with relevance scores.

        Args:
            query: Search query
            k: Number of results to return

        Returns:
            List of (Document, score) tuples
        """
        k = k or settings.retrieval_k
        logger.debug(f"Searching with scores for: {query[:50]}... (k={k})")

        results = self.vector_store.similarity_search_with_score(query, k=k)

        logger.debug(f"Found {len(results)} results with scores")
        return results

    def search_with_scores_filtered(
        self,
        query: str,
        *,
        k: int | None = None,
        where: dict[str, Any] | None = None,
    ) -> list[tuple[Document, float]]:
        """Search with optional metadata filter (Chroma where clause)."""
        k = k or settings.retrieval_k
        where = where or {}
        logger.debug(f"Filtered search query={query[:50]}..., k={k}, where={where}")
        try:
            results = self.vector_store.similarity_search_with_score(
                query,
                k=k,
                filter=where if where else None,
            )
            logger.debug(f"Filtered search got {len(results)} results")
            return results
        except Exception as e:
            logger.warning(f"Filtered similarity search failed, fallback to unfiltered: {e}")
            return self.search_with_scores(query, k=k)

    def get_retriever(self, k: int | None = None) -> Any:
        """Get a retriever for the vector store.

        Args:
            k: Number of documents to retrieve

        Returns:
            LangChain retriever object
        """
        k = k or settings.retrieval_k

        return self.vector_store.as_retriever(
            search_type="similarity",
            search_kwargs={"k": k},
        )

    def delete_collection(self) -> None:
        """Delete the entire collection."""
        logger.warning(f"Deleting collection: {self.collection_name}")
        self.vector_store.delete_collection()
        VectorStoreService.chunk_registry.clear()
        get_chroma_client.cache_clear()
        logger.info(f"Collection '{self.collection_name}' deleted")

    def get_collection_info(self) -> dict:
        """Get information about the collection.

        Returns:
            Dictionary with collection statistics
        """
        try:
            count = self.vector_store._collection.count()
            return {
                "name": self.collection_name,
                "documents_count": count,
                "persist_directory": settings.chroma_persist_directory,
                "status": "active",
            }
        except Exception as e:
            logger.error(f"Error getting collection info: {e}")
            return {
                "name": self.collection_name,
                "documents_count": 0,
                "persist_directory": settings.chroma_persist_directory,
                "status": "error",
            }

    def health_check(self) -> bool:
        """Check if vector store is healthy.

        Returns:
            True if healthy, False otherwise
        """
        try:
            # Try to access the collection
            self.vector_store._collection.count()
            return True
        except Exception as e:
            logger.error(f"Vector store health check failed: {e}")
            return False

    def list_chunk_ids(
        self,
        source: str | None = None,
        domain: str | None = None,
        limit: int = 100,
    ) -> list[str]:
        """List chunk IDs for visualization / browsing.

        Args:
            source: Filter by document source filename
            domain: Filter by domain metadata
            limit: Maximum number of chunk IDs to return

        Returns:
            List of chunk IDs
        """
        logger.debug(f"Retrieving chunk IDs (source={source}, domain={domain}, limit={limit})")

        try:
            ids = []
            for chunk_id, chunk in self.chunk_registry.items():
                if source and chunk["metadata"].get("source") != source:
                    continue
                if domain and chunk["metadata"].get("domain") != domain:
                    continue
                ids.append(chunk_id)
                if len(ids) >= limit:
                    break

            logger.info(f"list_chunk_ids returned {len(ids)} ids")
            return ids

        except Exception as e:
            logger.exception(f"Error listing chunk IDs: {e}")
            return []

    def get_chunk_info(self, chunk_id: str) -> dict[str, Any] | None:
        """Get detailed info for a single chunk ID."""
        logger.debug(f"Retrieving chunk info by ID: {chunk_id}")

        chunk = self.chunk_registry.get(chunk_id)
        if chunk:
            return chunk

        # Fallback to direct Chroma query if supported
        try:
            entry = self.vector_store._collection.get(ids=[chunk_id], include=["metadatas", "documents"])
            documents = (entry.get("documents") or [])
            metadatas = (entry.get("metadatas") or [])
            if documents and metadatas:
                return {
                    "id": chunk_id,
                    "content": documents[0],
                    "metadata": metadatas[0],
                }
        except Exception as e:
            logger.warning(f"Failed fallback chunk fetch for {chunk_id}: {e}")

        return None

    def peek_stored_chunks(
        self,
        limit: int = 50,
        offset: int = 0,
    ) -> dict[str, Any]:
        """Return a window of raw chunks directly from Chroma (inspection / admin UI).

        Does not rely on the in-process chunk registry, so it works after restarts.

        Args:
            limit: Max rows to return (capped for safety).
            offset: Skip first N rows (simple pagination).

        Returns:
            Dict with ``items`` (list of id/content/metadata), ``total_count``, and paging fields.
        """
        safe_limit = max(1, min(int(limit), 200))
        safe_offset = max(0, int(offset))

        try:
            total = int(self.vector_store._collection.count())
        except Exception as e:
            logger.error(f"peek_stored_chunks: count failed: {e}")
            return {
                "items": [],
                "total_count": 0,
                "limit": safe_limit,
                "offset": safe_offset,
                "error": str(e),
            }

        try:
            try:
                raw = self.vector_store._collection.get(
                    limit=safe_limit,
                    offset=safe_offset,
                    include=["metadatas", "documents"],
                )
            except TypeError:
                # Older Chroma clients may not support offset on get()
                raw = self.vector_store._collection.get(
                    limit=safe_limit,
                    include=["metadatas", "documents"],
                )
        except Exception as e:
            logger.exception(f"peek_stored_chunks: get failed: {e}")
            return {
                "items": [],
                "total_count": total,
                "limit": safe_limit,
                "offset": safe_offset,
                "error": str(e),
            }

        ids = raw.get("ids") or []
        documents = raw.get("documents") or []
        metadatas = raw.get("metadatas") or []

        items: list[dict[str, Any]] = []
        for i, chunk_id in enumerate(ids):
            items.append(
                {
                    "id": chunk_id,
                    "content": documents[i] if i < len(documents) else "",
                    "metadata": metadatas[i] if i < len(metadatas) else {},
                }
            )

        return {
            "items": items,
            "total_count": total,
            "limit": safe_limit,
            "offset": safe_offset,
            "error": None,
        }
