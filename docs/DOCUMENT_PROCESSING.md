# Document Processing Strategies

This document describes the advanced document processing strategies implemented in the RAG system, supporting multiple file types and domain-specific parsing.

## Supported File Types

### Documents
- **PDF** (`.pdf`): Full text extraction with page-level metadata
- **Word** (`.docx`, `.doc`): Text extraction from Word documents
- **Text** (`.txt`, `.md`, `.markdown`): Plain text with encoding detection

### Web Content
- **HTML** (`.html`, `.htm`): Content extraction with BeautifulSoup, removes scripts/styles

### Data Files
- **CSV** (`.csv`): Structured data with row-level metadata

### Code Files
- **Python** (`.py`)
- **JavaScript/TypeScript** (`.js`, `.ts`)
- **Java** (`.java`)
- **C/C++** (`.c`, `.cpp`)
- **C#** (`.cs`)
- **PHP** (`.php`)
- **Ruby** (`.rb`)
- **Go** (`.go`)
- **Rust** (`.rs`)

## Domain-Specific Processing

### General Documents
- **Chunk Size**: 1000 characters
- **Overlap**: 200 characters
- **Separators**: Paragraphs, lines, sentences

### Technical Documents
- **Chunk Size**: 1200 characters
- **Overlap**: 200 characters
- **Separators**: Headers (`##`, `###`), code blocks, paragraphs
- **Best for**: API docs, manuals, tutorials, code documentation

### Legal Documents
- **Chunk Size**: 1500 characters
- **Overlap**: 300 characters
- **Separators**: Sections, Articles, clauses (`§`), paragraphs
- **Best for**: Contracts, agreements, regulations, legal texts

### Financial Documents
- **Chunk Size**: 1000 characters
- **Overlap**: 150 characters
- **Separators**: Tables, figures, sections, paragraphs
- **Best for**: Reports, statements, budgets, financial data

### Medical Documents
- **Chunk Size**: 1300 characters
- **Overlap**: 250 characters
- **Separators**: Diagnosis, treatment, patient sections

### Academic Documents
- **Chunk Size**: 1400 characters
- **Overlap**: 280 characters
- **Separators**: Abstract, introduction, methods, results

## Auto-Domain Detection

The system automatically detects document domains based on:

### Keywords
- **Legal**: contract, agreement, policy, legal, law, regulation
- **Technical**: api, documentation, guide, manual, spec, readme
- **Financial**: financial, report, statement, budget, invoice, ledger
- **Medical**: medical, health, patient, diagnosis, treatment
- **Academic**: research, paper, thesis, dissertation, study

### File Extensions
- Code files (`.py`, `.js`, etc.) → Technical domain

## Production Features

### Error Handling
- File validation (size, type, corruption)
- Graceful degradation for encoding issues
- Comprehensive error messages

### Performance
- Asynchronous processing
- Thread pool for CPU-intensive operations
- Configurable worker limits
- Resource monitoring

### Monitoring & Metrics
- Processing time tracking
- Success/failure rates
- Domain distribution statistics
- System resource usage

### Security
- File size limits (50MB default)
- Content type validation
- Safe temporary file handling

## API Usage

### Upload with Domain Detection

```python
from src.core.document_service import document_service

# Auto-detect domain
result = await document_service.process_upload_async(
    file_data=file_bytes,
    filename="contract.pdf"
)

# Manual domain override
result = await document_service.process_upload_async(
    file_data=file_bytes,
    filename="api_docs.md",
    domain="technical"
)
```

### REST API

```bash
# Upload with auto-detection
curl -X POST "http://localhost:8000/documents/upload" \
  -F "file=@document.pdf" \
  -F "domain=auto"

# Upload with specific domain
curl -X POST "http://localhost:8000/documents/upload" \
  -F "file=@contract.pdf" \
  -F "domain=legal"
```

## Configuration

Domain-specific settings can be customized in `src/core/document_config.py`:

```python
DOMAIN_CHUNK_CONFIGS = {
    "legal": {
        "chunk_size": 1500,
        "chunk_overlap": 300,
        "separators": ["\n\nSECTION", "\n\nArticle", "\n\n§", "\n\n", "\n", ". ", " ", ""],
    },
    # ... other domains
}
```

## Testing

Run the test suite to validate processing strategies:

```bash
python scripts/test_document_processing.py
```

This will test:
- Different file types
- Domain-specific chunking
- Auto-domain detection
- Performance metrics

## Best Practices

1. **Choose Appropriate Domains**: Use domain-specific processing for better chunking quality
2. **Monitor Performance**: Enable metrics collection for production monitoring
3. **Handle Large Files**: Be aware of file size limits and processing timeouts
4. **Validate Content**: Always check that extracted content is meaningful
5. **Use Auto-Detection**: Let the system detect domains when unsure

## Troubleshooting

### Common Issues

1. **Empty Chunks**: Check if document has extractable text content
2. **Encoding Errors**: System auto-detects encoding, but some files may need manual handling
3. **Large Files**: Increase timeout or file size limits if needed
4. **Memory Issues**: Monitor system resources and adjust worker limits

### Debug Mode

Enable debug logging to see detailed processing information:

```python
import logging
logging.getLogger("src.core.document_processor").setLevel(logging.DEBUG)
```