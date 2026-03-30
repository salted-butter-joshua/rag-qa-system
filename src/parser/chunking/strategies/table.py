from __future__ import annotations

from typing import Any

from langchain_core.documents import Document

from src.parser.chunking.strategies.base import ChunkingStrategy
from src.parser.chunking.types import ChunkingContext, ChunkingTags, merge_chunk_metadata


class TableChunkingStrategy(ChunkingStrategy):
    """Chunk structured row documents into row blocks for retrieval."""

    name = "table"

    def split(
        self,
        documents: list[Document],
        *,
        tags: ChunkingTags,
        ctx: ChunkingContext,
        route_extra: dict[str, Any],
    ) -> list[Document]:
        # CSVLoader returns one Document per row (usually). We group rows into blocks.
        rows = [d for d in documents if (d.page_content or "").strip()]
        if not rows:
            return []

        out: list[Document] = []
        block_lines: list[str] = []
        block_meta: dict[str, Any] = {}
        approx_len = 0

        def flush_block() -> None:
            nonlocal block_lines, block_meta, approx_len, out
            if not block_lines:
                return
            content = "\n".join(block_lines).strip()
            if not content:
                block_lines = []
                block_meta = {}
                approx_len = 0
                return
            doc = Document(page_content=content, metadata=dict(block_meta))
            merge_chunk_metadata(
                doc,
                chunk_strategy=self.name,
                tags=tags,
                extra={"chunk_level": "row_block"},
            )
            out.append(doc)
            block_lines = []
            block_meta = {}
            approx_len = 0

        # Optional small summary chunk (first few rows) to boost recall on column names.
        head_preview = "\n".join((r.page_content or "").strip() for r in rows[: min(5, len(rows))]).strip()
        if head_preview:
            summary = Document(
                page_content=head_preview,
                metadata=dict(rows[0].metadata or {}),
            )
            merge_chunk_metadata(
                summary,
                chunk_strategy=self.name,
                tags=tags,
                extra={"chunk_level": "summary"},
            )
            out.append(summary)

        max_len = max(200, int(ctx.default_chunk_size))
        for r in rows:
            line = (r.page_content or "").strip()
            if not line:
                continue
            row_no = (r.metadata or {}).get("row_number")
            prefix = f"Row {row_no}: " if row_no is not None else ""
            chunk_line = f"{prefix}{line}"

            if not block_meta:
                block_meta = dict(r.metadata or {})

            if approx_len + len(chunk_line) + 1 > max_len and block_lines:
                flush_block()
                block_meta = dict(r.metadata or {})

            block_lines.append(chunk_line)
            approx_len += len(chunk_line) + 1

            if len(out) >= ctx.max_chunks:
                break

        flush_block()
        return out[: ctx.max_chunks]

