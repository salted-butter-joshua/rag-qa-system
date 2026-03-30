"""Resolve document registry entries to chunk text (via vector store)."""

from __future__ import annotations

from typing import Any

from src.core.document_registry import DocumentRecord, get_document_registry
from src.core.vector_store import VectorStoreService
from src.utils.logger import get_logger

logger = get_logger(__name__)


def get_document_record(doc_id: str) -> DocumentRecord | None:
    return get_document_registry().get(doc_id)


def list_document_summaries() -> list[dict[str, Any]]:
    return get_document_registry().list_summaries()


def get_document_chunks_resolved(doc_id: str) -> dict[str, Any]:
    """Return registry row plus per-chunk rows aligned with chunk_index."""
    reg = get_document_registry().get(doc_id)
    if not reg:
        return {"found": False, "doc": None, "chunks": []}

    vs = VectorStoreService()
    chunks: list[dict[str, Any]] = []
    for i, vid in enumerate(reg.vector_ids):
        info = vs.get_chunk_info(vid)
        if info:
            chunks.append(
                {
                    "chunk_index": i,
                    "vector_id": vid,
                    "content": info.get("content", ""),
                    "metadata": info.get("metadata") or {},
                }
            )
        else:
            chunks.append(
                {
                    "chunk_index": i,
                    "vector_id": vid,
                    "content": "",
                    "metadata": {},
                    "warning": "Chunk not found in vector store (restarted without registry sync).",
                }
            )

    return {
        "found": True,
        "doc": reg.model_dump(mode="json"),
        "chunks": chunks,
    }


def delete_document_by_doc_id(doc_id: str) -> dict[str, Any]:
    """Remove vectors for this logical document from Chroma, then drop the registry row.

    Order: delete by known vector ids, then metadata sweep, then JSON catalog.
    """
    doc_id = (doc_id or "").strip()
    if not doc_id:
        return {"deleted": False, "reason": "empty_doc_id", "vectors_removed": 0}

    reg = get_document_registry()
    rec = reg.get(doc_id)
    if not rec:
        return {"deleted": False, "reason": "not_found", "vectors_removed": 0}

    vs = VectorStoreService()
    removed = 0
    if rec.vector_ids:
        try:
            removed = vs.delete_vector_ids(rec.vector_ids)
        except Exception as e:
            logger.warning(f"delete_vector_ids had errors (will try metadata sweep): {e}")
    try:
        vs.delete_vectors_by_doc_id_metadata(doc_id)
    except Exception as e:
        logger.warning(f"metadata sweep delete: {e}")
    reg.delete_document(doc_id)
    logger.info(f"Deleted logical document doc_id={doc_id} vectors_removed={removed}")
    return {"deleted": True, "doc_id": doc_id, "vectors_removed": removed}
