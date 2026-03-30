"""Document processing configuration for different domains and file types."""

from typing import Dict, List, Set

# Supported file extensions by category
SUPPORTED_EXTENSIONS = {
    "documents": {".pdf", ".docx", ".doc", ".txt", ".md", ".markdown"},
    "web": {".html", ".htm"},
    "data": {".csv"},
    "code": {".py", ".js", ".ts", ".java", ".cpp", ".c", ".cs", ".php", ".rb", ".go", ".rs"},
}

# All supported extensions
ALL_SUPPORTED_EXTENSIONS = set()
for category in SUPPORTED_EXTENSIONS.values():
    ALL_SUPPORTED_EXTENSIONS.update(category)

# Domain detection keywords
DOMAIN_KEYWORDS = {
    "legal": [
        "contract", "agreement", "policy", "legal", "law", "regulation",
        "clause", "terms", "conditions", "liability", "jurisdiction"
    ],
    "technical": [
        "api", "documentation", "guide", "manual", "spec", "readme",
        "tutorial", "reference", "sdk", "framework", "library"
    ],
    "financial": [
        "financial", "report", "statement", "budget", "invoice", "ledger",
        "accounting", "fiscal", "revenue", "expense", "profit"
    ],
    "medical": [
        "medical", "health", "patient", "diagnosis", "treatment",
        "clinical", "pharmaceutical", "drug", "therapy"
    ],
    "academic": [
        "research", "paper", "thesis", "dissertation", "study",
        "analysis", "methodology", "literature", "review"
    ],
}

# Domain-specific chunking configurations
DOMAIN_CHUNK_CONFIGS = {
    "legal": {
        "chunk_size": 1500,
        "chunk_overlap": 300,
        "separators": ["\n\nSECTION", "\n\nArticle", "\n\n§", "\n\n", "\n", ". ", " ", ""],
    },
    "technical": {
        "chunk_size": 1200,
        "chunk_overlap": 200,
        "separators": ["\n\n##", "\n\n###", "\n```", "\n\n", "\n", ". ", " ", ""],
    },
    "financial": {
        "chunk_size": 1000,
        "chunk_overlap": 150,
        "separators": ["\n\nTable", "\n\nFigure", "\n\nSection", "\n\n", "\n", ". ", " ", ""],
    },
    "medical": {
        "chunk_size": 1300,
        "chunk_overlap": 250,
        "separators": ["\n\nDiagnosis", "\n\nTreatment", "\n\nPatient", "\n\n", "\n", ". ", " ", ""],
    },
    "academic": {
        "chunk_size": 1400,
        "chunk_overlap": 280,
        "separators": ["\n\nAbstract", "\n\nIntroduction", "\n\nMethod", "\n\nResults", "\n\n", "\n", ". ", " ", ""],
    },
    "general": {
        "chunk_size": 1000,
        "chunk_overlap": 200,
        "separators": ["\n\n", "\n", ". ", " ", ""],
    },
}

# =========================
# Industrial chunking router configs (new)
# =========================

# Structure strength thresholds (tagger heuristic guidance).
# These are used as *configuration* values for the router layer; the current
# heuristic tagger derives strength directly, but these remain the contract
# for future tuning and for observability/logging.
STRUCTURE_STRENGTH_THRESHOLDS = {
    # If noise_score >= noisy, route to semantic chunking
    "noisy": 0.55,
    # Reserved for score-based taggers (future)
    "strong_score": 14.0,
    "medium_score": 6.0,
}

# Strategy defaults used by router/strategy layer.
STRATEGY_DEFAULTS = {
    "document": {
        "chunk_size": 1000,
        "chunk_overlap": 200,
        "preserve_document_boundary": True,
    },
    "hierarchical": {
        "chunk_size": 1000,
        "chunk_overlap": 200,
    },
    "recursive": {
        "levels": [
            {"level": "large", "chunk_size": 1600, "chunk_overlap": 250},
            {"level": "medium", "chunk_size": 1000, "chunk_overlap": 200},
            {"level": "small", "chunk_size": 600, "chunk_overlap": 120},
        ],
    },
    "semantic": {
        "similarity_threshold": 0.70,
        "max_sentences_per_chunk": 18,
    },
    "table": {
        "chunk_size": 900,
    },
}

# Routing rules (document_type + domain + structure_strength -> strategies).
# This is the desired stable configuration surface; the current router is
# implemented in code but should follow this mapping.
ROUTING_RULES = [
    # Tables
    {"when": {"document_type": "csv"}, "use": ["table"]},
    # Doc-boundary first for page/section oriented documents
    {"when": {"document_type": "pdf"}, "use": ["document", "hierarchical"]},
    {"when": {"document_type": "word"}, "use": ["document", "hierarchical"]},
    {"when": {"document_type": "html"}, "use": ["document", "hierarchical"]},
    # Weak/noisy text
    {"when": {"structure_strength": "weak"}, "use": ["semantic"]},
    # Strong structure: hierarchical + recursive multi-level
    {"when": {"structure_strength": "strong"}, "use": ["hierarchical", "recursive"]},
    # Default
    {"when": {}, "use": ["hierarchical"]},
]

# File type to loader mapping
LOADER_MAPPING = {
    ".pdf": "PyPDFLoader",
    ".docx": "Docx2txtLoader",
    ".doc": "Docx2txtLoader",
    ".txt": "TextLoader",
    ".md": "TextLoader",
    ".markdown": "TextLoader",
    ".html": "BeautifulSoup",
    ".htm": "BeautifulSoup",
    ".csv": "CSVLoader",
    # Code files use TextLoader with special handling
}

# Content type detection
CONTENT_TYPE_MAPPING = {
    "application/pdf": ".pdf",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document": ".docx",
    "application/msword": ".doc",
    "text/plain": ".txt",
    "text/markdown": ".md",
    "text/html": ".html",
    "text/csv": ".csv",
    "application/json": ".json",
}

# Error messages
ERROR_MESSAGES = {
    "unsupported_extension": "Unsupported file extension: {extension}. Supported: {supported}",
    "empty_document": "No content could be extracted from the document",
    "processing_failed": "Failed to process document: {error}",
    "invalid_domain": "Invalid domain: {domain}. Supported: {supported_domains}",
}

# Processing limits
PROCESSING_LIMITS = {
    "max_file_size": 50 * 1024 * 1024,  # 50MB
    "max_pages_pdf": 500,
    "max_rows_csv": 10000,
    "timeout_seconds": 300,
}