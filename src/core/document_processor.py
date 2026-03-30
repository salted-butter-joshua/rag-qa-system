"""Document processing module for loading and chunking documents with domain-specific strategies."""

import tempfile
from pathlib import Path
from typing import BinaryIO, Dict, List, Optional, Any
from abc import ABC, abstractmethod

from langchain_community.document_loaders import (
    CSVLoader,
    PyPDFLoader,
    TextLoader,
    Docx2txtLoader,
    UnstructuredHTMLLoader,
    UnstructuredMarkdownLoader,
)
from langchain_core.documents import Document
from langchain_text_splitters import (
    RecursiveCharacterTextSplitter,
    Language,
)
from bs4 import BeautifulSoup
import chardet

from src.config import get_settings
from src.utils.logger import get_logger
from src.parser.chunking.tagger import tag_documents
from src.parser.chunking.router import ChunkingRouter
from src.parser.chunking.types import ChunkingContext
from src.parser.chunking.strategies.hierarchical import HierarchicalChunkingStrategy
from src.parser.chunking.strategies.recursive import RecursiveMultiLevelChunkingStrategy
from src.parser.chunking.strategies.table import TableChunkingStrategy
from src.parser.chunking.strategies.semantic import SemanticChunkingStrategy
from src.parser.chunking.strategies.document import DocumentBoundaryChunkingStrategy
from src.parser.preprocess.cleaners import clean_text

logger = get_logger(__name__)


class DocumentParsingStrategy(ABC):
    """Abstract base class for document parsing strategies."""

    @abstractmethod
    def parse(self, file_path: Path, metadata: Dict[str, Any]) -> List[Document]:
        """Parse document and return Document objects."""
        pass

    @abstractmethod
    def get_supported_extensions(self) -> List[str]:
        """Return list of supported file extensions."""
        pass


class PDFParsingStrategy(DocumentParsingStrategy):
    """Strategy for parsing PDF documents."""

    def get_supported_extensions(self) -> List[str]:
        return [".pdf"]

    def parse(self, file_path: Path, metadata: Dict[str, Any]) -> List[Document]:
        """Parse PDF with page-level metadata."""
        logger.info(f"Loading PDF: {file_path.name}")

        loader = PyPDFLoader(str(file_path))
        documents = loader.load()

        # Enhance metadata with page numbers and source info
        for i, doc in enumerate(documents):
            doc.metadata.update({
                **metadata,
                "page": i + 1,
                "total_pages": len(documents),
                "document_type": "pdf",
            })

        logger.info(f"Loaded {len(documents)} pages from {file_path.name}")
        return documents


class WordParsingStrategy(DocumentParsingStrategy):
    """Strategy for parsing Word documents."""

    def get_supported_extensions(self) -> List[str]:
        return [".docx", ".doc"]

    def parse(self, file_path: Path, metadata: Dict[str, Any]) -> List[Document]:
        """Parse Word document."""
        logger.info(f"Loading Word document: {file_path.name}")

        loader = Docx2txtLoader(str(file_path))
        documents = loader.load()

        # Enhance metadata
        for doc in documents:
            doc.metadata.update({
                **metadata,
                "document_type": "word",
            })

        logger.info(f"Loaded Word document: {file_path.name}")
        return documents


class TextParsingStrategy(DocumentParsingStrategy):
    """Strategy for parsing plain text documents."""

    def get_supported_extensions(self) -> List[str]:
        return [".txt", ".md", ".markdown"]

    def parse(self, file_path: Path, metadata: Dict[str, Any]) -> List[Document]:
        """Parse text/markdown with encoding detection."""
        logger.info(f"Loading text file: {file_path.name}")

        # Detect encoding
        with open(file_path, 'rb') as f:
            raw_data = f.read()
            detected = chardet.detect(raw_data)
            encoding = detected.get('encoding', 'utf-8')

        # Load with detected encoding
        loader = TextLoader(str(file_path), encoding=encoding)
        documents = loader.load()

        # Enhance metadata
        for doc in documents:
            doc.metadata.update({
                **metadata,
                "document_type": "text",
                "encoding": encoding,
            })

        logger.info(f"Loaded text file: {file_path.name} (encoding: {encoding})")
        return documents


class HTMLParsingStrategy(DocumentParsingStrategy):
    """Strategy for parsing HTML documents."""

    def get_supported_extensions(self) -> List[str]:
        return [".html", ".htm"]

    def parse(self, file_path: Path, metadata: Dict[str, Any]) -> List[Document]:
        """Parse HTML with content extraction."""
        logger.info(f"Loading HTML file: {file_path.name}")

        with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
            html_content = f.read()

        # Extract text content using BeautifulSoup
        soup = BeautifulSoup(html_content, 'html.parser')

        # Remove script and style elements
        for script in soup(["script", "style"]):
            script.extract()

        text_content = soup.get_text(separator='\n', strip=True)

        # Create document
        document = Document(
            page_content=text_content,
            metadata={
                **metadata,
                "document_type": "html",
                "title": soup.title.string if soup.title else file_path.stem,
            }
        )

        logger.info(f"Loaded HTML file: {file_path.name}")
        return [document]


class CodeParsingStrategy(DocumentParsingStrategy):
    """Strategy for parsing code files."""

    SUPPORTED_LANGUAGES = {
        ".py": Language.PYTHON,
        ".js": Language.JS,
        ".ts": Language.TS,
        ".java": Language.JAVA,
        ".cpp": Language.CPP,
        ".c": Language.C,
        ".cs": Language.CSHARP,
        ".php": Language.PHP,
        ".rb": Language.RUBY,
        ".go": Language.GO,
        ".rs": Language.RUST,
    }

    def get_supported_extensions(self) -> List[str]:
        return list(self.SUPPORTED_LANGUAGES.keys())

    def parse(self, file_path: Path, metadata: Dict[str, Any]) -> List[Document]:
        """Parse code file with syntax-aware chunking."""
        logger.info(f"Loading code file: {file_path.name}")

        extension = file_path.suffix.lower()
        language = self.SUPPORTED_LANGUAGES.get(extension)

        with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
            code_content = f.read()

        document = Document(
            page_content=code_content,
            metadata={
                **metadata,
                "document_type": "code",
                "language": language.value if language else "unknown",
            }
        )

        logger.info(f"Loaded code file: {file_path.name} (language: {language.value if language else 'unknown'})")
        return [document]


class CSVStructuredParsingStrategy(DocumentParsingStrategy):
    """Strategy for parsing CSV with structured data handling."""

    def get_supported_extensions(self) -> List[str]:
        return [".csv"]

    def parse(self, file_path: Path, metadata: Dict[str, Any]) -> List[Document]:
        """Parse CSV with row-level metadata."""
        logger.info(f"Loading CSV: {file_path.name}")

        loader = CSVLoader(str(file_path), encoding="utf-8")
        documents = loader.load()

        # Enhance metadata with row information
        for i, doc in enumerate(documents):
            doc.metadata.update({
                **metadata,
                "document_type": "csv",
                "row_number": i + 1,
            })

        logger.info(f"Loaded {len(documents)} rows from {file_path.name}")
        return documents


class DocumentProcessor:
    """Advanced document processor with domain-specific strategies."""

    def __init__(
        self,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
        domain: str = "general",
    ):
        """Initialize document processor.

        Args:
            chunk_size: Size of text chunks (default from settings)
            chunk_overlap: Overlap between chunks (default from settings)
            domain: Domain for processing strategy ('legal', 'technical', 'financial', 'general')
        """
        settings = get_settings()
        self.chunk_size = chunk_size or settings.chunk_size
        self.chunk_overlap = chunk_overlap or settings.chunk_overlap
        self.domain = domain

        # Initialize parsing strategies
        self.strategies = {
            strategy.__name__: strategy()
            for strategy in [
                PDFParsingStrategy,
                WordParsingStrategy,
                TextParsingStrategy,
                HTMLParsingStrategy,
                CodeParsingStrategy,
                CSVStructuredParsingStrategy,
            ]
        }

        # Flatten supported extensions
        self.SUPPORTED_EXTENSIONS = set()
        for strategy in self.strategies.values():
            self.SUPPORTED_EXTENSIONS.update(strategy.get_supported_extensions())

        # Initialize text splitters based on domain
        self._init_splitters()

        logger.info(
            f"DocumentProcessor initialized with chunk_size={self.chunk_size}, "
            f"chunk_overlap={self.chunk_overlap}, domain={self.domain}"
        )

    def _execute_strategy_parse(self, strategy: DocumentParsingStrategy, file_path: Path, metadata: Dict[str, Any]) -> List[Document]:
        """Safely execute the parsing strategy with detailed logging."""
        try:
            logger.debug(f"Parsing file {file_path.name} with strategy {strategy.__class__.__name__}")
            documents = strategy.parse(file_path, metadata)
            logger.debug(f"Parsed {len(documents)} docs from {file_path.name} using {strategy.__class__.__name__}")
            return documents
        except Exception as exc:
            logger.exception(
                f"Exception during parse by {strategy.__class__.__name__} for {file_path.name}: {exc}"
            )
            raise

    def _init_splitters(self):
        """Initialize text splitters based on domain."""
        if self.domain == "technical":
            self.text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=self.chunk_size,
                chunk_overlap=self.chunk_overlap,
                separators=["\n\n##", "\n\n###", "\n```", "\n\n", "\n", ". ", " ", ""],
            )
        elif self.domain == "legal":
            self.text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=self.chunk_size,
                chunk_overlap=self.chunk_overlap,
                separators=["\n\nSECTION", "\n\nArticle", "\n\n§", "\n\n", "\n", ". ", " ", ""],
            )
        elif self.domain == "financial":
            self.text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=self.chunk_size,
                chunk_overlap=self.chunk_overlap,
                separators=["\n\nTable", "\n\nFigure", "\n\nSection", "\n\n", "\n", ". ", " ", ""],
            )
        else:  # general
            self.text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=self.chunk_size,
                chunk_overlap=self.chunk_overlap,
                separators=["\n\n", "\n", ". ", " ", ""],
            )

    def load_file(self, file_path: str | Path) -> List[Document]:
        """Load a file using appropriate parsing strategy.

        Args:
            file_path: Path to file

        Returns:
            List of Document objects

        Raises:
            ValueError: If file extension is not supported
        """
        file_path = Path(file_path)
        extension = file_path.suffix.lower()

        if extension not in self.SUPPORTED_EXTENSIONS:
            raise ValueError(
                f"Unsupported file extension: {extension}. "
                f"Supported: {sorted(self.SUPPORTED_EXTENSIONS)}"
            )

        # Find appropriate strategy
        for strategy in self.strategies.values():
            if extension in strategy.get_supported_extensions():
                metadata = {
                    "source": str(file_path),
                    "filename": file_path.name,
                    "domain": self.domain,
                }
                return self._execute_strategy_parse(strategy, file_path, metadata)

        error_msg = f"No strategy found for extension: {extension}"
        logger.error(error_msg)
        raise ValueError(error_msg)

    def load_from_upload(
        self,
        file: BinaryIO,
        filename: str,
        domain: str | None = None,
    ) -> List[Document]:
        """Load document from uploaded file with domain detection.

        Args:
            file: File-like object
            filename: Original filename
            domain: Override domain detection

        Returns:
            List of Document objects
        """
        extension = Path(filename).suffix.lower()

        if extension not in self.SUPPORTED_EXTENSIONS:
            raise ValueError(
                f"Unsupported file extension: {extension}. "
                f"Supported: {sorted(self.SUPPORTED_EXTENSIONS)}"
            )

        # Auto-detect domain if not specified
        if domain is None:
            domain = self._detect_domain(filename)
            logger.debug(f"Domain auto-detected as '{domain}' for file {filename}")

        # Update processor domain if different
        if domain != self.domain:
            logger.debug(f"Switching processing domain from {self.domain} to {domain}")
            self.domain = domain
            self._init_splitters()

        # Save to temporary file for processing
        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=extension,
        ) as tmp_file:
            file_contents = file.read()
            tmp_file.write(file_contents)
            tmp_path = tmp_file.name

        try:
            documents = self.load_file(tmp_path)

            # Update metadata with original filename and detected domain
            for doc in documents:
                doc.metadata.update({
                    "source": filename,
                    "domain": domain,
                })

            logger.info(
                f"Loaded and mapped {len(documents)} doc(s) from upload {filename}"
            )
            return documents

        except Exception as exc:
            logger.exception(
                f"Error processing uploaded file {filename} via temp file {tmp_path}: {exc}"
            )
            raise

        finally:
            # Clean up temp file
            Path(tmp_path).unlink(missing_ok=True)

    def _detect_domain(self, filename: str) -> str:
        """Auto-detect document domain based on filename and content hints."""
        filename_lower = filename.lower()

        # Legal documents
        if any(keyword in filename_lower for keyword in ['contract', 'agreement', 'policy', 'legal', 'law', 'regulation']):
            return "legal"

        # Technical documents
        if any(keyword in filename_lower for keyword in ['api', 'documentation', 'guide', 'manual', 'spec', 'readme']):
            return "technical"

        # Financial documents
        if any(keyword in filename_lower for keyword in ['financial', 'report', 'statement', 'budget', 'invoice', 'ledger']):
            return "financial"

        # Code files
        if any(filename_lower.endswith(ext) for ext in ['.py', '.js', '.java', '.cpp', '.c', '.cs', '.php', '.rb', '.go', '.rs']):
            return "technical"

        return "general"

    def split_documents(self, documents: List[Document]) -> List[Document]:
        """Split documents into chunks using routed strategies.

        Args:
            documents: List of Document objects

        Returns:
            List of chunked Document objects
        """
        logger.info(f"Splitting {len(documents)} documents into chunks (domain: {self.domain})")

        try:
            # Pre-clean (helps OCR-ish noise; safe for normal text)
            cleaned_docs: list[Document] = []
            for d in documents:
                if not (d.page_content or ""):
                    continue
                cleaned = Document(
                    page_content=clean_text(d.page_content),
                    metadata=dict(d.metadata or {}),
                )
                cleaned_docs.append(cleaned)

            if not cleaned_docs:
                logger.warning("No content to split after cleaning.")
                return []

            tags = tag_documents(cleaned_docs, domain=self.domain)
            ctx = ChunkingContext(
                default_chunk_size=int(self.chunk_size),
                default_chunk_overlap=int(self.chunk_overlap),
            )
            route = ChunkingRouter.route(tags, ctx)

            strategy_impls = {
                "hierarchical": HierarchicalChunkingStrategy(),
                "recursive": RecursiveMultiLevelChunkingStrategy(),
                "table": TableChunkingStrategy(),
                "semantic": SemanticChunkingStrategy(),
                "document": DocumentBoundaryChunkingStrategy(),
            }

            out: list[Document] = []
            for strat_name in route.strategies:
                impl = strategy_impls.get(strat_name)
                if impl is None:
                    logger.info(f"Chunking strategy not implemented yet: {strat_name} (skipped)")
                    continue
                out.extend(
                    impl.split(
                        cleaned_docs,
                        tags=route.tags,
                        ctx=ctx,
                        route_extra=route.extra,
                    )
                )
                if len(out) >= ctx.max_chunks:
                    out = out[: ctx.max_chunks]
                    break

            # Fallback: if route produced nothing, use hierarchical
            if not out:
                out = HierarchicalChunkingStrategy().split(
                    cleaned_docs,
                    tags=route.tags,
                    ctx=ctx,
                    route_extra=route.extra,
                )

            # Normalize chunk metadata and ordering
            for i, chunk in enumerate(out):
                if chunk.metadata is None:
                    chunk.metadata = {}
                chunk.metadata["chunk_id"] = i
                chunk.metadata["chunk_size"] = len(chunk.page_content or "")

            logger.info(
                f"Created {len(out)} chunks (strategies={list(route.strategies)}, "
                f"strength={route.tags.structure_strength}, type={route.tags.document_type})"
            )
            return out

        except Exception as exc:
            logger.exception(f"Failed to split documents for domain '{self.domain}': {exc}")
            raise

    @staticmethod
    def format_chunk_hierarchy(chunks: List[Document]) -> str:
        """Return a readable hierarchy view for debugging/printing.

        Example line:
          [001] (bottom) Intro > SubA :: first 120 chars...
        """
        lines: list[str] = []
        for i, c in enumerate(chunks):
            meta = c.metadata or {}
            level = str(meta.get("chunk_level", "na"))
            headings = meta.get("headings")
            if isinstance(headings, list):
                path = " > ".join(str(x) for x in headings if x is not None and str(x).strip())
            else:
                path = str(meta.get("hierarchy_path", "Document"))
            body = (c.page_content or "").replace("\n", " ").strip()
            if len(body) > 120:
                body = body[:120] + "..."
            lines.append(f"[{i:03d}] ({level}) {path} :: {body}")
        return "\n".join(lines)

    def process_file(self, file_path: str | Path, domain: str | None = None) -> List[Document]:
        """Load and split a file in one step with optional domain override.

        Args:
            file_path: Path to file
            domain: Override domain detection

        Returns:
            List of chunked Document objects
        """
        if domain and domain != self.domain:
            logger.debug(f"process_file overriding domain from {self.domain} to {domain}")
            self.domain = domain
            self._init_splitters()

        try:
            documents = self.load_file(file_path)
            chunks = self.split_documents(documents)
            logger.info(
                f"process_file completed for {Path(file_path).name} with {len(chunks)} chunks"
            )
            return chunks

        except Exception as exc:
            logger.exception(f"process_file failed for {file_path}: {exc}")
            raise

    def process_upload(
        self,
        file: BinaryIO,
        filename: str,
        domain: str | None = None,
    ) -> List[Document]:
        """Load and split an uploaded file with domain detection.

        Args:
            file: File-like object
            filename: Original filename
            domain: Override domain detection

        Returns:
            List of chunked Document objects
        """
        try:
            documents = self.load_from_upload(file, filename, domain)
            chunks = self.split_documents(documents)
            logger.info(
                f"process_upload completed for {filename} with {len(chunks)} chunks"
            )
            return chunks

        except Exception as exc:
            logger.exception(f"process_upload failed for {filename}: {exc}")
            raise
