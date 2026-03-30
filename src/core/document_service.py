"""Production-ready document processing service with monitoring and error handling."""

import asyncio
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Dict, List, Optional, Any, AsyncGenerator
from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor
import psutil
import threading

from langchain_core.documents import Document

from src.core.document_processor import DocumentProcessor
from src.core.document_registry import DocumentRecord, get_document_registry, utc_now_iso
from src.core.vector_store import VectorStoreService
from src.core.document_config import (
    ALL_SUPPORTED_EXTENSIONS,
    PROCESSING_LIMITS,
    ERROR_MESSAGES,
)
from src.utils.logger import get_logger

logger = get_logger(__name__)


def _inject_doc_chunk_metadata(chunks: List[Document], doc_id: str, filename: str) -> None:
    """Attach stable logical id and chunk ordering to every vector row (Chroma metadata)."""
    total = len(chunks)
    for i, doc in enumerate(chunks):
        if doc.metadata is None:
            doc.metadata = {}
        doc.metadata["doc_id"] = doc_id
        doc.metadata["chunk_index"] = str(i)
        doc.metadata["chunk_total"] = str(total)
        doc.metadata.setdefault("source", filename)
        # Governance and multi-KB metadata
        from src.config import get_settings
        settings = get_settings()
        doc.metadata.setdefault("kb_id", settings.kb_id)
        doc.metadata.setdefault("chunk_policy_version", settings.chunk_policy_version)
        doc.metadata.setdefault("ingest_version", utc_now_iso())


def _persist_document_record(
    doc_id: str,
    filename: str,
    file_size_bytes: int,
    domain: str,
    vector_ids: list[str],
    extra: Dict[str, Any],
) -> None:
    record = DocumentRecord(
        doc_id=doc_id,
        filename=filename,
        file_size_bytes=file_size_bytes,
        domain=domain,
        chunk_count=len(vector_ids),
        vector_ids=vector_ids,
        created_at=utc_now_iso(),
        status="indexed",
        extra=extra,
    )
    get_document_registry().upsert(record)


@dataclass
class ProcessingMetrics:
    """Metrics for document processing operations."""
    processing_time: float
    file_size: int
    chunks_created: int
    documents_stored: int
    domain: str
    success: bool
    error_message: Optional[str] = None


@dataclass
class SystemResources:
    """System resource usage metrics."""
    cpu_percent: float
    memory_percent: float
    disk_usage: float
    active_threads: int


class DocumentProcessingService:
    """Production-ready document processing service."""

    def __init__(
        self,
        max_workers: int = 4,
        enable_metrics: bool = True,
        enable_resource_monitoring: bool = True,
    ):
        """Initialize the document processing service.

        Args:
            max_workers: Maximum number of worker threads
            enable_metrics: Whether to collect processing metrics
            enable_resource_monitoring: Whether to monitor system resources
        """
        self.max_workers = max_workers
        self.enable_metrics = enable_metrics
        self.enable_resource_monitoring = enable_resource_monitoring

        # Thread pool for CPU-intensive operations
        self.executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="doc_processor")

        # Metrics storage
        self.metrics_history: List[ProcessingMetrics] = []
        self._metrics_lock = threading.Lock()

        # Resource monitoring
        self.resource_history: List[SystemResources] = []
        self._resource_lock = threading.Lock()
        self._monitoring_active = False

        logger.info(f"DocumentProcessingService initialized with {max_workers} workers")

    async def start_monitoring(self):
        """Start background resource monitoring."""
        if self.enable_resource_monitoring and not self._monitoring_active:
            self._monitoring_active = True
            asyncio.create_task(self._monitor_resources())

    async def stop_monitoring(self):
        """Stop background resource monitoring."""
        self._monitoring_active = False

    async def _monitor_resources(self):
        """Background task to monitor system resources."""
        while self._monitoring_active:
            try:
                resources = SystemResources(
                    cpu_percent=psutil.cpu_percent(interval=1),
                    memory_percent=psutil.virtual_memory().percent,
                    disk_usage=psutil.disk_usage('/').percent,
                    active_threads=threading.active_count(),
                )

                with self._resource_lock:
                    self.resource_history.append(resources)
                    # Keep only last 100 entries
                    if len(self.resource_history) > 100:
                        self.resource_history = self.resource_history[-100:]

            except Exception as e:
                logger.warning(f"Resource monitoring error: {e}")

            await asyncio.sleep(30)  # Monitor every 30 seconds

    @asynccontextmanager
    async def processing_context(self, filename: str, domain: str):
        """Context manager for processing operations with metrics collection."""
        start_time = time.time()
        file_size = 0
        success = False
        error_message = None

        try:
            # Get file size if possible
            if Path(filename).exists():
                file_size = Path(filename).stat().st_size

            logger.info(f"Processing started: filename={filename}, domain={domain}")
            yield
            success = True
            logger.info(f"Processing succeeded: filename={filename}, domain={domain}")

        except Exception as e:
            error_message = str(e)
            logger.exception(
                f"Processing failed: filename={filename}, domain={domain}, error={error_message}"
            )
            raise
        finally:
            processing_time = time.time() - start_time

            if self.enable_metrics:
                metrics = ProcessingMetrics(
                    processing_time=processing_time,
                    file_size=file_size,
                    chunks_created=0,  # Will be updated by caller
                    documents_stored=0,  # Will be updated by caller
                    domain=domain,
                    success=success,
                    error_message=error_message,
                )

                with self._metrics_lock:
                    self.metrics_history.append(metrics)
                    # Keep only last 1000 entries
                    if len(self.metrics_history) > 1000:
                        self.metrics_history = self.metrics_history[-1000:]

    def validate_file(self, filename: str, file_size: int) -> None:
        """Validate file before processing.

        Args:
            filename: Name of the file
            file_size: Size of the file in bytes

        Raises:
            ValueError: If file is invalid
        """
        # Check file extension
        extension = Path(filename).suffix.lower()
        if extension not in ALL_SUPPORTED_EXTENSIONS:
            raise ValueError(
                ERROR_MESSAGES["unsupported_extension"].format(
                    extension=extension,
                    supported=sorted(ALL_SUPPORTED_EXTENSIONS)
                )
            )

        # Check file size
        if file_size > PROCESSING_LIMITS["max_file_size"]:
            raise ValueError(
                f"File too large: {file_size} bytes. Maximum allowed: {PROCESSING_LIMITS['max_file_size']} bytes"
            )

    async def process_document_async(
        self,
        file_path: str,
        domain: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Process a document asynchronously with full error handling.

        Args:
            file_path: Path to the document file
            domain: Document domain override
            metadata: Additional metadata

        Returns:
            Processing result with chunks and metrics
        """
        file_path_obj = Path(file_path)
        filename = file_path_obj.name

        # Validate file
        file_size = file_path_obj.stat().st_size
        self.validate_file(filename, file_size)

        # Auto-detect domain if not provided
        if domain is None:
            domain = self._detect_domain(filename)
            logger.debug(f"Domain auto-detected in async process: {domain}")

        async with self.processing_context(filename, domain):
            logger.debug(f"Submitting document '{filename}' to thread pool (domain={domain})")
            # Run processing in thread pool to avoid blocking
            loop = asyncio.get_event_loop()
            result = await loop.run_in_executor(
                self.executor,
                self._process_document_sync,
                file_path,
                domain,
                metadata or {}
            )

            # Update metrics
            if self.enable_metrics and self.metrics_history:
                self.metrics_history[-1].chunks_created = len(result.get("chunks", []))
                self.metrics_history[-1].documents_stored = len(result.get("document_ids", []))

            return result

    def _process_document_sync(
        self,
        file_path: str,
        domain: str,
        metadata: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Synchronous document processing."""
        try:
            processor = DocumentProcessor(
                domain=domain,
            )

            # Process document
            chunks = processor.process_file(file_path, domain)

            if not chunks:
                raise ValueError(ERROR_MESSAGES["empty_document"])

            doc_id = str(uuid.uuid4())
            fname = Path(file_path).name
            file_size_bytes = int(Path(file_path).stat().st_size)
            _inject_doc_chunk_metadata(chunks, doc_id, fname)

            vector_store = VectorStoreService()
            vector_ids = vector_store.add_documents(chunks)
            _persist_document_record(
                doc_id=doc_id,
                filename=fname,
                file_size_bytes=file_size_bytes,
                domain=domain,
                vector_ids=vector_ids,
                extra=dict(metadata or {}),
            )

            return {
                "success": True,
                "doc_id": doc_id,
                "filename": fname,
                "domain": domain,
                "chunks": len(chunks),
                "document_ids": vector_ids,
                "metadata": metadata,
            }

        except Exception as e:
            logger.exception(f"Document processing failed for {file_path}: {e}")
            raise

    async def process_upload_async(
        self,
        file_data: bytes,
        filename: str,
        domain: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Process uploaded file data asynchronously.

        Args:
            file_data: Raw file bytes
            filename: Original filename
            domain: Document domain override
            metadata: Additional metadata

        Returns:
            Processing result
        """
        # Validate file
        file_size = len(file_data)
        self.validate_file(filename, file_size)

        # Auto-detect domain if not provided
        if domain is None:
            domain = self._detect_domain(filename)
            logger.debug(f"Domain auto-detected in upload async process: {domain}")

        async with self.processing_context(filename, domain):
            logger.debug(f"Submitting upload '{filename}' to thread pool (domain={domain})")
            # Run processing in thread pool
            loop = asyncio.get_event_loop()
            result = await loop.run_in_executor(
                self.executor,
                self._process_upload_sync,
                file_data,
                filename,
                domain,
                metadata or {}
            )

            # Update metrics
            if self.enable_metrics and self.metrics_history:
                self.metrics_history[-1].chunks_created = len(result.get("chunks", []))
                self.metrics_history[-1].documents_stored = len(result.get("document_ids", []))

            return result

    def _process_upload_sync(
        self,
        file_data: bytes,
        filename: str,
        domain: str,
        metadata: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Synchronous upload processing."""
        try:
            processor = DocumentProcessor(
                domain=domain,
            )

            # Process upload
            from io import BytesIO
            file_obj = BytesIO(file_data)
            chunks = processor.process_upload(file_obj, filename, domain)

            if not chunks:
                raise ValueError(ERROR_MESSAGES["empty_document"])

            doc_id = str(uuid.uuid4())
            file_size_bytes = len(file_data)
            _inject_doc_chunk_metadata(chunks, doc_id, filename)

            vector_store = VectorStoreService()
            vector_ids = vector_store.add_documents(chunks)
            _persist_document_record(
                doc_id=doc_id,
                filename=filename,
                file_size_bytes=file_size_bytes,
                domain=domain,
                vector_ids=vector_ids,
                extra=dict(metadata or {}),
            )

            return {
                "success": True,
                "doc_id": doc_id,
                "filename": filename,
                "domain": domain,
                "chunks": len(chunks),
                "document_ids": vector_ids,
                "metadata": metadata,
            }

        except Exception as e:
            logger.exception(f"Upload processing failed for {filename}: {e}")
            raise

    def _detect_domain(self, filename: str) -> str:
        """Auto-detect document domain based on filename."""
        from src.core.document_config import DOMAIN_KEYWORDS

        filename_lower = filename.lower()

        for domain, keywords in DOMAIN_KEYWORDS.items():
            if any(keyword in filename_lower for keyword in keywords):
                return domain

        # Check file extensions for code files
        extension = Path(filename).suffix.lower()
        if extension in {".py", ".js", ".ts", ".java", ".cpp", ".c", ".cs", ".php", ".rb", ".go", ".rs"}:
            return "technical"

        return "general"

    def get_metrics(self) -> Dict[str, Any]:
        """Get processing metrics and statistics."""
        with self._metrics_lock:
            if not self.metrics_history:
                return {"total_processed": 0, "success_rate": 0.0}

            total = len(self.metrics_history)
            successful = sum(1 for m in self.metrics_history if m.success)
            avg_time = sum(m.processing_time for m in self.metrics_history) / total

            return {
                "total_processed": total,
                "success_rate": successful / total,
                "average_processing_time": avg_time,
                "total_chunks_created": sum(m.chunks_created for m in self.metrics_history),
                "domain_distribution": self._get_domain_distribution(),
            }

    def _get_domain_distribution(self) -> Dict[str, int]:
        """Get distribution of processed domains."""
        distribution = {}
        for metrics in self.metrics_history:
            distribution[metrics.domain] = distribution.get(metrics.domain, 0) + 1
        return distribution

    def get_system_resources(self) -> Optional[SystemResources]:
        """Get current system resource usage."""
        with self._resource_lock:
            return self.resource_history[-1] if self.resource_history else None

    async def cleanup(self):
        """Cleanup resources."""
        await self.stop_monitoring()
        self.executor.shutdown(wait=True)
        logger.info("DocumentProcessingService cleaned up")


# Global service instance
document_service = DocumentProcessingService()