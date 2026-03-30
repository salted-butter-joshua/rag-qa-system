"""Document management endpoints."""

from datetime import datetime
from fastapi import APIRouter, File, HTTPException, UploadFile

from src.api.schemas import (
    ChunkIdListResponse,
    ChunkInfo,
    DocumentCatalogDetailResponse,
    DocumentCatalogItem,
    DocumentCatalogListResponse,
    DocumentChunksResponse,
    DocumentChunkItem,
    DocumentDeleteResponse,
    DocumentListResponse,
    DocumentUploadResponse,
    ErrorResponse,
)
from src.core.document_catalog import (
    delete_document_by_doc_id,
    get_document_chunks_resolved,
    get_document_record,
    list_document_summaries,
)
from src.core.document_registry import get_document_registry
from src.core.document_service import document_service
from src.core.vector_store import VectorStoreService
from src.utils.logger import get_logger

logger = get_logger(__name__)
router = APIRouter(prefix="/documents", tags=["Documents"])


@router.get(
    "/catalog",
    response_model=DocumentCatalogListResponse,
    summary="List logical documents",
    description="Indexed uploads with doc_id, filename, and chunk counts (from document registry).",
)
async def list_document_catalog() -> DocumentCatalogListResponse:
    rows = list_document_summaries()
    items = [DocumentCatalogItem(**r) for r in rows]
    return DocumentCatalogListResponse(total=len(items), documents=items)


@router.get(
    "/catalog/{doc_id}/chunks",
    response_model=DocumentChunksResponse,
    summary="List chunks for a document",
    description="Returns chunk text and metadata aligned with chunk_index; resolves vector ids via the store.",
)
async def get_document_chunks(doc_id: str) -> DocumentChunksResponse:
    payload = get_document_chunks_resolved(doc_id)
    if not payload["found"]:
        raise HTTPException(status_code=404, detail=f"Document not found: {doc_id}")

    doc = payload["doc"]
    chunks_raw = payload["chunks"]
    items = [
        DocumentChunkItem(
            chunk_index=c["chunk_index"],
            vector_id=c["vector_id"],
            content=c.get("content", ""),
            metadata=c.get("metadata") or {},
            warning=c.get("warning"),
        )
        for c in chunks_raw
    ]
    return DocumentChunksResponse(
        doc_id=doc["doc_id"],
        filename=doc["filename"],
        chunk_count=doc["chunk_count"],
        chunks=items,
    )


@router.get(
    "/catalog/{doc_id}",
    response_model=DocumentCatalogDetailResponse,
    summary="Get document registry record",
    description="Logical document metadata and ordered vector ids.",
)
async def get_document_catalog_detail(doc_id: str) -> DocumentCatalogDetailResponse:
    rec = get_document_record(doc_id)
    if not rec:
        raise HTTPException(status_code=404, detail=f"Document not found: {doc_id}")
    return DocumentCatalogDetailResponse(**rec.model_dump())


@router.delete(
    "/catalog/{doc_id}",
    response_model=DocumentDeleteResponse,
    summary="Delete a logical document",
    description="Removes all Chroma vectors for this doc_id (by id list + metadata sweep) and the registry entry.",
    responses={404: {"description": "Unknown doc_id"}},
)
async def delete_document_catalog(doc_id: str) -> DocumentDeleteResponse:
    result = delete_document_by_doc_id(doc_id)
    if not result.get("deleted"):
        raise HTTPException(
            status_code=404,
            detail=result.get("reason", "not_found"),
        )
    return DocumentDeleteResponse(
        deleted=True,
        doc_id=result["doc_id"],
        vectors_removed=result.get("vectors_removed", 0),
    )


@router.post(
    "/upload",
    response_model=DocumentUploadResponse,
    responses={
        400: {"model": ErrorResponse, "description": "Invalid file type"},
        500: {"model": ErrorResponse, "description": "Processing error"},
    },
    summary="Upload and ingest a document",
    description="Upload a document to be processed and added to the vector store. Supports multiple file types with domain-specific processing.",
)
async def upload_document(
    file: UploadFile = File(..., description="Document file to upload"),
) -> DocumentUploadResponse:
    """Upload and process a document."""
    logger.info(f"Received document upload: {file.filename}")

    # Validate file
    if not file.filename:
        raise HTTPException(
            status_code=400,
            detail="Filename is required",
        )

    try:
        # Read file data
        file_data = await file.read()

        # Process document with new service
        result = await document_service.process_upload_async(
            file_data=file_data,
            filename=file.filename,
            metadata={"upload_timestamp": datetime.utcnow().isoformat()}
        )

        logger.info(
            f"Successfully processed {file.filename}: doc_id={result['doc_id']} "
            f"{result['chunks']} chunks, {len(result['document_ids'])} vectors, "
            f"domain: {result['domain']}"
        )

        return DocumentUploadResponse(
            message="Document uploaded and processed successfully",
            filename=file.filename,
            doc_id=result["doc_id"],
            chunks_created=result["chunks"],
            document_ids=result["document_ids"],
            domain=result["domain"],
        )

    except ValueError as e:
        logger.warning(f"Invalid file upload: {e}")
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.exception(f"Error processing document: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Error processing document: {str(e)}",
        )


@router.get(
    "/info",
    response_model=DocumentListResponse,
    summary="Get collection information",
    description="Get information about the document collection.",
)
async def get_collection_info() -> DocumentListResponse:
    """Get information about the document collection."""
    logger.debug("Collection info requested")

    try:
        vector_store = VectorStoreService()
        info = vector_store.get_collection_info()

        return DocumentListResponse(
            collection_name=info["name"],
            total_documents=info["documents_count"],
            status=info["status"],
        )
    except Exception as e:
        logger.exception(f"Error getting collection info: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Error getting collection info: {str(e)}",
        )


@router.get(
    "/chunks",
    response_model=ChunkIdListResponse,
    summary="List vector store chunk IDs",
    description="Return chunk IDs indexed in the vector store for visualization and navigation.",
)
async def list_chunk_ids(
    source: str | None = None,
    domain: str | None = None,
    limit: int = 100,
) -> ChunkIdListResponse:
    """List chunk IDs for inspection."""
    logger.info(f"Chunk ID list requested (source={source}, domain={domain}, limit={limit})")

    try:
        vector_store = VectorStoreService()
        chunk_ids = vector_store.list_chunk_ids(source=source, domain=domain, limit=limit)

        return ChunkIdListResponse(
            total_chunks=len(chunk_ids),
            chunk_ids=chunk_ids,
        )
    except Exception as e:
        logger.exception(f"Error listing chunk IDs: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Error listing chunk IDs: {str(e)}",
        )


@router.get(
    "/chunks/{chunk_id}",
    response_model=ChunkInfo,
    summary="Get chunk info by ID",
    description="Fetch a single chunk's content and metadata by its vector store ID.",
)
async def get_chunk_by_id(chunk_id: str) -> ChunkInfo:
    logger.info(f"Chunk lookup requested: {chunk_id}")

    try:
        vector_store = VectorStoreService()
        chunk = vector_store.get_chunk_info(chunk_id)

        if not chunk:
            raise HTTPException(status_code=404, detail=f"Chunk not found: {chunk_id}")

        return ChunkInfo(**chunk)
    except HTTPException:
        raise
    except Exception as e:
        logger.exception(f"Error retrieving chunk {chunk_id}: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Error retrieving chunk {chunk_id}: {str(e)}",
        )


@router.delete(
    "/collection",
    responses={
        200: {"description": "Collection deleted successfully"},
        500: {"model": ErrorResponse, "description": "Deletion error"},
    },
    summary="Delete the entire collection",
    description="Delete all documents from the vector store. Use with caution!",
)
async def delete_collection() -> dict:
    """Delete the entire document collection."""
    logger.warning("Collection deletion requested")

    try:
        vector_store = VectorStoreService()
        vector_store.delete_collection()
        get_document_registry().clear()

        return {"message": "Collection deleted successfully"}
    except Exception as e:
        logger.exception(f"Error deleting collection: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Error deleting collection: {str(e)}",
        )
