"""Tests for document processing and endpoints."""

import io
from unittest.mock import MagicMock, patch, AsyncMock


class TestDocumentProcessor:
    """Test document processor functionality."""

    def test_supported_extensions(self):
        """Test that supported extensions are defined."""
        from src.core.document_processor import DocumentProcessor

        processor = DocumentProcessor()
        assert ".pdf" in processor.SUPPORTED_EXTENSIONS
        assert ".txt" in processor.SUPPORTED_EXTENSIONS
        assert ".csv" in processor.SUPPORTED_EXTENSIONS

    def test_processor_initialization(self, mock_settings):
        """Test processor initialization with settings."""
        from src.core.document_processor import DocumentProcessor

        processor = DocumentProcessor(chunk_size=500, chunk_overlap=100)
        assert processor.chunk_size == 500
        assert processor.chunk_overlap == 100

    def test_split_documents(self, mock_settings, sample_chunks):
        """Test document splitting."""
        from src.core.document_processor import DocumentProcessor

        processor = DocumentProcessor(domain="general")

        # Force hierarchical route to avoid embedding calls in this unit test.
        with patch("src.parser.chunking.router.ChunkingRouter.route") as mock_route:
            from src.parser.chunking.types import ChunkingTags, RouteResult

            mock_route.return_value = RouteResult(
                strategies=("hierarchical",),
                tags=ChunkingTags(document_type="text", domain="general", structure_strength="medium", noise_score=0.0),
                extra={},
            )
            result = processor.split_documents(sample_chunks)
        assert isinstance(result, list)
        assert result, "Expected at least one chunk"
        assert "chunk_strategy" in (result[0].metadata or {})

    def test_csv_routes_to_table(self, mock_settings):
        """CSV-like documents should route to table strategy and set metadata."""
        from langchain_core.documents import Document
        from src.core.document_processor import DocumentProcessor

        processor = DocumentProcessor(domain="general")
        docs = [
            Document(page_content="name: Alice, age: 30", metadata={"document_type": "csv", "row_number": 1, "source": "t.csv"}),
            Document(page_content="name: Bob, age: 25", metadata={"document_type": "csv", "row_number": 2, "source": "t.csv"}),
        ]
        chunks = processor.split_documents(docs)
        assert chunks
        assert all((c.metadata or {}).get("chunk_strategy") == "table" for c in chunks)
        assert any((c.metadata or {}).get("chunk_level") == "summary" for c in chunks)

    def test_weak_text_routes_to_semantic_with_mock_embeddings(self, mock_settings):
        """Weakly-structured text should route to semantic strategy (embeddings mocked)."""
        from langchain_core.documents import Document
        from src.core.document_processor import DocumentProcessor

        # Mock embeddings used inside semantic strategy module
        fake = MagicMock()
        # Provide deterministic 3 vectors; adjacent cosine sim will be high
        fake.embed_documents.return_value = [
            [1.0, 0.0],
            [0.9, 0.1],
            [0.95, 0.05],
        ]
        with patch("src.parser.chunking.strategies.semantic.get_embeddings", return_value=fake):
            processor = DocumentProcessor(domain="general")
            docs = [
                Document(
                    page_content="Sentence one. Sentence two. Sentence three.",
                    metadata={"document_type": "text", "source": "t.txt"},
                )
            ]
            chunks = processor.split_documents(docs)
        assert chunks
        assert all((c.metadata or {}).get("chunk_strategy") == "semantic" for c in chunks)

    def test_hierarchical_outputs_multiple_levels(self, mock_settings):
        """Hierarchical strategy should emit top/sub/bottom levels."""
        from langchain_core.documents import Document
        from src.core.document_processor import DocumentProcessor
        from src.parser.chunking.types import ChunkingTags, RouteResult

        processor = DocumentProcessor(domain="general")
        doc = Document(
            page_content=(
                "# Top Section\n"
                "Intro paragraph for top section.\n\n"
                "## Sub A\n"
                "Sub section paragraph one. Sub section paragraph two.\n\n"
                "## Sub B\n"
                "Another sub section text."
            ),
            metadata={"document_type": "text", "source": "h.md"},
        )

        with patch("src.parser.chunking.router.ChunkingRouter.route") as mock_route:
            mock_route.return_value = RouteResult(
                strategies=("hierarchical",),
                tags=ChunkingTags(document_type="text", domain="general", structure_strength="strong", noise_score=0.0),
                extra={},
            )
            chunks = processor.split_documents([doc])

        levels = {(c.metadata or {}).get("chunk_level") for c in chunks}
        assert "top" in levels
        assert "sub" in levels
        assert "bottom" in levels
        # Bottom chunks should be at least as specific as sub chunks via hierarchy path length
        sub_paths = [((c.metadata or {}).get("hierarchy_path") or "") for c in chunks if (c.metadata or {}).get("chunk_level") == "sub"]
        bottom_paths = [((c.metadata or {}).get("hierarchy_path") or "") for c in chunks if (c.metadata or {}).get("chunk_level") == "bottom"]
        assert sub_paths and bottom_paths
        assert max(p.count(">") for p in bottom_paths) >= max(p.count(">") for p in sub_paths)
        # No exact duplicate payloads across levels (industrial non-overlap guard)
        payloads = [((c.metadata or {}).get("chunk_level"), (c.page_content or "").strip()) for c in chunks]
        assert len(payloads) == len(set(payloads))

    def test_pdf_uses_document_boundary_strategy(self, mock_settings):
        """PDF-like docs should include document strategy chunks."""
        from langchain_core.documents import Document
        from src.core.document_processor import DocumentProcessor
        from src.parser.chunking.types import ChunkingTags, RouteResult

        processor = DocumentProcessor(domain="general")
        docs = [
            Document(page_content="Page 1 content.", metadata={"document_type": "pdf", "page": 1, "source": "a.pdf"}),
            Document(page_content="Page 2 content.", metadata={"document_type": "pdf", "page": 2, "source": "a.pdf"}),
        ]

        with patch("src.parser.chunking.router.ChunkingRouter.route") as mock_route:
            mock_route.return_value = RouteResult(
                strategies=("document",),
                tags=ChunkingTags(document_type="pdf", domain="general", structure_strength="medium", noise_score=0.0),
                extra={},
            )
            chunks = processor.split_documents(docs)

        assert chunks
        assert all((c.metadata or {}).get("chunk_strategy") == "document" for c in chunks)
        assert all((c.metadata or {}).get("document_boundary") is True for c in chunks)

    def test_chinese_chapter_and_subsection_levels(self, mock_settings):
        """Chinese chapter formats should map 章->top and 1.1->sub, not same level."""
        from langchain_core.documents import Document
        from src.core.document_processor import DocumentProcessor
        from src.parser.chunking.types import ChunkingTags, RouteResult

        processor = DocumentProcessor(domain="legal")
        doc = Document(
            page_content=(
                "第一章 总则\n"
                "本章概述。\n\n"
                "1.1 目的\n"
                "为加强公司数据安全管理。\n\n"
                "1.2 适用范围\n"
                "本制度适用于全体员工。\n\n"
                "1. 管理原则\n"
                "1. 预防为主、防治结合；\n"
                "2. 安全责任到人；"
            ),
            metadata={"document_type": "text", "source": "cn.txt"},
        )

        with patch("src.parser.chunking.router.ChunkingRouter.route") as mock_route:
            mock_route.return_value = RouteResult(
                strategies=("hierarchical",),
                tags=ChunkingTags(document_type="text", domain="legal", structure_strength="strong", noise_score=0.0),
                extra={},
            )
            chunks = processor.split_documents([doc])

        # 1.1/1.2 should appear in sub-level hierarchy path under chapter heading.
        sub_paths = [
            str((c.metadata or {}).get("hierarchy_path", ""))
            for c in chunks
            if (c.metadata or {}).get("chunk_level") == "sub"
        ]
        assert any("第一章 总则 > 1.1 目的" in p for p in sub_paths)
        assert any("第一章 总则 > 1.2 适用范围" in p for p in sub_paths)


class TestDocumentEndpoints:
    """Test document API endpoints."""

    def test_get_collection_info(self, client, mock_vector_store):
        """Test getting collection information."""
        response = client.get("/documents/info")

        assert response.status_code == 200
        data = response.json()
        assert "collection_name" in data
        assert "total_documents" in data
        assert "status" in data

    def test_list_chunk_ids(self, client, mock_vector_store):
        """Test chunk ID list query endpoint."""
        response = client.get("/documents/chunks?source=test.txt&domain=general&limit=2")

        assert response.status_code == 200
        data = response.json()
        assert "total_chunks" in data
        assert data["total_chunks"] == 2
        assert "chunk_ids" in data
        assert len(data["chunk_ids"]) == 2

    def test_get_chunk_by_id(self, client, mock_vector_store):
        """Test chunk lookup by ID endpoint."""
        response = client.get("/documents/chunks/id1")

        assert response.status_code == 200
        data = response.json()
        assert data["id"] == "id1"
        assert data["content"] == "chunk 1"
        assert data["metadata"]["source"] == "test.txt"

    def test_upload_invalid_file_type(self, client):
        """Test uploading unsupported file type."""
        # Create a mock file with unsupported extension
        file_content = b"test content"
        files = {"file": ("test.xyz", io.BytesIO(file_content), "application/octet-stream")}
        response = client.post("/documents/upload", files=files)
        assert response.status_code == 400

    def test_upload_valid_text_file(self, client, mock_vector_store):
        """Test uploading a valid text file."""
        file_content = b"This is test content for the RAG system."
        files = {"file": ("test.txt", io.BytesIO(file_content), "text/plain")}

        with patch("src.api.routes.documents.document_service.process_upload_async", new_callable=AsyncMock) as mock_proc:
            mock_proc.return_value = {
                "success": True,
                "doc_id": "doc1",
                "filename": "test.txt",
                "domain": "general",
                "chunks": 1,
                "document_ids": ["id1"],
                "metadata": {},
            }
            response = client.post("/documents/upload", files=files)

        assert response.status_code == 200
        data = response.json()
        assert data["filename"] == "test.txt"
        assert "doc_id" in data
        assert "chunks_created" in data
        assert "document_ids" in data

    def test_delete_collection(self, client, mock_vector_store):
        """Test deleting the collection."""
        response = client.delete("/documents/collection")

        assert response.status_code == 200
        data = response.json()
        assert "message" in data
