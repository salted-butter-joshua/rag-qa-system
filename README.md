# RAG Q&A System

Production-oriented Retrieval-Augmented Generation (RAG) service built with FastAPI, LangChain, Ollama, and Chroma.  
This project provides document ingestion, semantic retrieval, answer generation, optional RAGAS evaluation, and API-first operations.

[![Python](https://img.shields.io/badge/Python-3.12%2B-blue.svg)](#)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688.svg)](#)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](#)

## Source Attribution

This repository is adapted from the upstream open-source project:

- [sourangshupal/rag-qa-project](https://github.com/sourangshupal/rag-qa-project/tree/main)

The current codebase includes local modifications, configuration changes, and environment-specific adaptations.

## Table of Contents

- [Overview](#overview)
- [Core Capabilities](#core-capabilities)
- [Architecture](#architecture)
- [Project Structure](#project-structure)
- [Quick Start](#quick-start)
- [Configuration](#configuration)
- [API Reference](#api-reference)
- [Evaluation and Observability](#evaluation-and-observability)
- [Testing](#testing)
- [Troubleshooting](#troubleshooting)
- [Contributing](#contributing)
- [License](#license)

## Overview

RAG Q&A System enables users to:

- upload and parse documents (`PDF`, `TXT`, `CSV`);
- index document chunks into a vector store;
- ask natural-language questions over ingested content;
- receive grounded responses with optional source evidence;
- evaluate answer quality using RAGAS metrics.

The service is designed as a clean, typed API that can be integrated into internal tools, chat UIs, or external orchestration pipelines.

## Core Capabilities

- **Document Ingestion**
  - File validation and parsing
  - Chunking with overlap controls
  - Domain-aware processing metadata
- **Retrieval + Generation**
  - Semantic search over vector embeddings
  - LLM answer generation grounded in retrieved context
  - Optional source return for transparency
- **Evaluation**
  - RAGAS metrics: `faithfulness`, `answer_relevancy`
  - Async evaluation flow with error fallback
  - NaN/invalid-score normalization to API-safe values
- **Operational Readiness**
  - Health and readiness endpoints
  - Structured logging
  - OpenAPI docs (`/docs`, `/redoc`)

## Architecture

```text
Client
  -> FastAPI API Layer
      -> Document Service (parse/chunk/metadata)
      -> Chunking Router (tagger -> router -> strategies)
      -> Embeddings + Vector Store (semantic retrieval)
      -> RAG Chain (retrieval + answer generation)
      -> RAGAS Evaluator (optional quality scoring)
```

For an end-to-end ingestion/chunking data-flow diagram (sequence + flowchart), see:

- `docs/DATA_FLOW.md`

## Project Structure

```text
rag-qa-project-main/
  docs/
    DATA_FLOW.md
  src/
    api/
      routes/
        documents.py
        query.py
        health.py
      schemas.py
    core/
      document_service.py
      document_processor.py
      document_config.py
      document_registry.py
      document_catalog.py
      vector_store.py
      rag_chain.py
      ragas_evaluator.py
    parser/
      chunking/
        tagger.py
        router.py
        strategies/
          hierarchical.py
          semantic.py
          recursive.py
          table.py
      preprocess/
        cleaners.py
    utils/
      logger.py
    main.py
    gradio_app.py
  static/
  tests/
  requirements.txt
  uv.lock
```

## Quick Start

### 1) Prerequisites

- Python `3.12+`
- Running Ollama-compatible LLM endpoint and embedding endpoint
- Writable local directory for vector persistence

### 2) Install Dependencies

Using `uv` (recommended):

```bash
uv sync
```

Or with pip:

```bash
pip install -r requirements.txt
```

### 3) Configure Environment

Create `.env` in project root and set required values:

```bash
# Required service endpoints
LLM_OLLAMA_BASE_URL=http://localhost:11434
EMBEDDING_OLLAMA_BASE_URL=http://localhost:11434

# Vector store
CHROMA_PERSIST_DIRECTORY=./chroma_db
COLLECTION_NAME=rag_documents

# Models
EMBEDDING_MODEL=qwen3-embedding:0.6b
LLM_MODEL=qwen3.5:27b
LLM_TEMPERATURE=0
```

Optional (evaluation and tracing):

```bash
RAGAS_LLM_MODEL=
RAGAS_LLM_TEMPERATURE=
RAGAS_EMBEDDING_MODEL=
RAGAS_LOG_RESULTS=true

LANGSMITH_TRACING=false
LANGSMITH_API_KEY=
LANGSMITH_PROJECT=rag-qa-production
LANGSMITH_ENDPOINT=https://api.smith.langchain.com
```

### 4) Run the Service

```bash
uvicorn src.main:app --reload
```

Open:

- Swagger UI: `http://localhost:8000/docs`
- ReDoc: `http://localhost:8000/redoc`

### 5) Run the Gradio UI (optional)

The Gradio UI exposes Upload / Documents / Vector store pages for ingestion and inspection.

```bash
python -m src.gradio_app
```

Open:

- Gradio UI: `http://localhost:7860`

## Configuration

Key environment variables:

| Variable | Default | Description |
| --- | --- | --- |
| `LLM_OLLAMA_BASE_URL` | - | Ollama-compatible chat endpoint |
| `EMBEDDING_OLLAMA_BASE_URL` | - | Ollama-compatible embedding endpoint |
| `CHROMA_PERSIST_DIRECTORY` | `./chroma_db` | Local Chroma persistence directory |
| `COLLECTION_NAME` | `rag_documents` | Vector collection name |
| `CHUNK_SIZE` | `1000` | Global default chunk size (used as a baseline; router/strategies may override per doc type/strength) |
| `CHUNK_OVERLAP` | `200` | Global default overlap (used as a baseline; router/strategies may override) |
| `EMBEDDING_MODEL` | `qwen3-embedding:0.6b` | Embedding model |
| `LLM_MODEL` | `qwen3.5:27b` | Chat/generation model |
| `LLM_TEMPERATURE` | `0` | Generation temperature |
| `RETRIEVAL_K` | `4` | Top-k retrieval count |
| `RAGAS_LLM_MODEL` | uses `LLM_MODEL` | LLM used by RAGAS evaluator |
| `RAGAS_EMBEDDING_MODEL` | uses `EMBEDDING_MODEL` | Embedding model used by evaluator |
| `RAGAS_LOG_RESULTS` | `true` | Log evaluation metric outputs |
| `LOG_LEVEL` | `INFO` | Logging verbosity |
| `API_HOST` | `0.0.0.0` | API bind host |
| `API_PORT` | `8000` | API bind port |

### Chunking router configuration

Chunking is routed dynamically by:

- **document type** (e.g. `csv`, `text`, `pdf`)
- **domain** (e.g. `legal`, `technical`, `financial`, `academic`, `general`)
- **structure strength** (heuristic tagger output: `strong|medium|weak`) and `noise_score`

Key config surfaces live in:

- `src/core/document_config.py`: `ROUTING_RULES`, `STRATEGY_DEFAULTS`, `STRUCTURE_STRENGTH_THRESHOLDS`

## API Reference

Base URL: `http://localhost:8000`

### Health

#### `GET /health`
Basic liveness endpoint.

#### `GET /health/ready`
Readiness endpoint with vector-store connectivity check.

---

### Documents

#### `POST /documents/upload`
Upload and ingest a single file.

- **Content-Type**: `multipart/form-data`
- **Field**: `file`
- **Supported formats**: `PDF`, `TXT`, `CSV`

Example:

```bash
curl -X POST "http://localhost:8000/documents/upload" \
  -H "Content-Type: multipart/form-data" \
  -F "file=@sample.pdf"
```

#### `GET /documents/info`
Return collection metadata (`collection_name`, `total_documents`, `status`).

#### `GET /documents/chunks`
List indexed chunk IDs for inspection.

Query parameters:

- `source` (optional): filter by source filename
- `domain` (optional): filter by detected domain
- `limit` (optional, default `100`): max IDs returned

#### `GET /documents/chunks/{chunk_id}`
Fetch a specific chunk content and metadata by vector-store ID.

#### `DELETE /documents/collection`
Delete the whole collection and all indexed chunks.

---

### Query

#### `POST /query`
Standard Q&A endpoint.

Request body:

```json
{
  "question": "What are the key findings?",
  "include_sources": true,
  "enable_evaluation": false
}
```

Response fields:

- `question`
- `answer`
- `sources` (optional)
- `processing_time_ms`
- `evaluation` (optional)

#### `POST /query/stream`
Streaming answer endpoint (`text/plain` chunked response).

#### `POST /query/search`
Retrieval-only endpoint (no answer generation), returns scored relevant chunks.

## Evaluation and Observability

### RAGAS

When `enable_evaluation=true`, the service computes:

- `faithfulness`
- `answer_relevancy`

Both scores are normalized to safe API values:

- valid finite range `[0, 1]` -> returned as float
- invalid/NaN/infinite/out-of-range -> returned as `null`

This prevents response-model validation failures when upstream evaluators return unstable numeric values.

### LangSmith

LangSmith can be enabled via environment variables.  
Use API endpoint:

- `https://api.smith.langchain.com`

Do not use web UI URLs as SDK endpoints (can cause `405 Method Not Allowed` on ingest APIs).

## Testing

Run all tests:

```bash
pytest -v
```

Run specific suites:

```bash
pytest tests/test_query.py -v
pytest tests/test_ragas_evaluator.py -v
```

## Troubleshooting

- **Evaluation returns `NaN`**
  - Check retrieval quality and context relevance
  - Check evaluator model stability/output format
  - Enable detailed logs and inspect raw evaluation payload
- **LangSmith `405` errors**
  - Verify endpoint is `https://api.smith.langchain.com`
  - Confirm API key and project settings
- **No answer quality / weak grounding**
  - Increase document quality and chunk consistency
  - Tune `CHUNK_SIZE`, `CHUNK_OVERLAP`, and `RETRIEVAL_K`

## Contributing

Contributions are welcome. Please follow:

1. Create a feature branch.
2. Implement changes with tests.
3. Run lint/tests locally.
4. Open a pull request with clear scope and rationale.

Recommended local checks:

```bash
ruff check src tests
pytest -v
```

## License

This project is licensed under the MIT License.  
If your fork/distribution includes upstream code, please preserve original attribution and license notices from the source project.
