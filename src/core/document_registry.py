"""Persistent document catalog: one logical document per upload with vector id mapping.

Stores JSON on disk (atomic replace) suitable for single-node deployments.
For multi-node production, replace backend with Postgres / object metadata store.
"""

from __future__ import annotations

import json
import os
import tempfile
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from src.config import get_settings
from src.utils.logger import get_logger

logger = get_logger(__name__)

_REGISTRY_LOCK = threading.RLock()
_FILE_VERSION = 1


class DocumentRecord(BaseModel):
    """Logical document indexed into the vector store."""

    doc_id: str = Field(..., description="Stable id for this upload (UUID).")
    filename: str = Field(..., description="Original filename.")
    file_size_bytes: int = Field(0, ge=0)
    domain: str = Field(..., description="Processing domain.")
    chunk_count: int = Field(..., ge=0)
    vector_ids: list[str] = Field(
        default_factory=list,
        description="Chroma point ids in chunk order (same order as chunk_index).",
    )
    created_at: str = Field(
        ...,
        description="UTC ISO8601 timestamp when indexing completed.",
    )
    status: str = Field("indexed", description="indexed | failed")
    extra: dict[str, Any] = Field(default_factory=dict, description="Caller metadata (e.g. upload channel).")


class DocumentRegistryStore(BaseModel):
    """On-disk root object."""

    version: int = 1
    documents: dict[str, DocumentRecord] = Field(default_factory=dict)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


class DocumentRegistry:
    """JSON-backed registry with process-wide lock."""

    def __init__(self, path: Path | None = None) -> None:
        settings = get_settings()
        self._path = path or Path(settings.document_registry_path)
        self._path.parent.mkdir(parents=True, exist_ok=True)

    def _load(self) -> DocumentRegistryStore:
        if not self._path.exists():
            return DocumentRegistryStore(version=_FILE_VERSION)
        try:
            raw = self._path.read_text(encoding="utf-8")
            data = json.loads(raw)
            return DocumentRegistryStore.model_validate(data)
        except Exception as e:
            logger.exception(f"Corrupt document registry at {self._path}, starting fresh: {e}")
            return DocumentRegistryStore(version=_FILE_VERSION)

    def _save(self, store: DocumentRegistryStore) -> None:
        store.version = _FILE_VERSION
        payload = store.model_dump(mode="json")
        text = json.dumps(payload, ensure_ascii=False, indent=2)
        fd, tmp = tempfile.mkstemp(
            prefix="docreg_",
            suffix=".json",
            dir=str(self._path.parent),
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(text)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, self._path)
        except Exception:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise

    def upsert(self, record: DocumentRecord) -> None:
        with _REGISTRY_LOCK:
            store = self._load()
            store.documents[record.doc_id] = record
            self._save(store)
            logger.info(f"Document registry upsert doc_id={record.doc_id} chunks={record.chunk_count}")

    def get(self, doc_id: str) -> DocumentRecord | None:
        with _REGISTRY_LOCK:
            store = self._load()
            return store.documents.get(doc_id)

    def list_summaries(self) -> list[dict[str, Any]]:
        """Lightweight rows for tables (newest first)."""
        with _REGISTRY_LOCK:
            store = self._load()
            rows: list[dict[str, Any]] = []
            for r in store.documents.values():
                rows.append(
                    {
                        "doc_id": r.doc_id,
                        "filename": r.filename,
                        "domain": r.domain,
                        "chunk_count": r.chunk_count,
                        "file_size_bytes": r.file_size_bytes,
                        "created_at": r.created_at,
                        "status": r.status,
                    }
                )
            rows.sort(key=lambda x: x.get("created_at") or "", reverse=True)
            return rows

    def delete_document(self, doc_id: str) -> bool:
        """Remove one logical document from the catalog. Returns True if it existed."""
        with _REGISTRY_LOCK:
            store = self._load()
            if doc_id not in store.documents:
                return False
            del store.documents[doc_id]
            self._save(store)
            logger.info(f"Document registry removed doc_id={doc_id}")
            return True

    def clear(self) -> None:
        """Remove all catalog entries (e.g. when vector collection is wiped)."""
        with _REGISTRY_LOCK:
            self._save(DocumentRegistryStore(version=_FILE_VERSION, documents={}))
            logger.warning("Document registry cleared")


_registry_singleton: DocumentRegistry | None = None


def get_document_registry() -> DocumentRegistry:
    global _registry_singleton
    if _registry_singleton is None:
        _registry_singleton = DocumentRegistry()
    return _registry_singleton
