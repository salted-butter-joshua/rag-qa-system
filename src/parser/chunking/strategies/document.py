from __future__ import annotations

from typing import Any

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.parser.chunking.strategies.base import ChunkingStrategy
from src.parser.chunking.types import ChunkingContext, ChunkingTags, merge_chunk_metadata


class DocumentBoundaryChunkingStrategy(ChunkingStrategy):
    """Chunk while preserving each parsed Document as a hard boundary.

    Useful for page-based docs (PDF/Word/HTML) where crossing boundaries can
    blur provenance and reduce retrievability.
    """

    name = "document"

    def split(
        self,
        documents: list[Document],
        *,
        tags: ChunkingTags,
        ctx: ChunkingContext,
        route_extra: dict[str, Any],
    ) -> list[Document]:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=max(200, int(ctx.default_chunk_size)),
            chunk_overlap=max(0, int(ctx.default_chunk_overlap)),
            separators=["\n\n", "\n", ". ", " ", ""],
        )

        out: list[Document] = []
        for doc_idx, doc in enumerate(documents):
            text = (doc.page_content or "").strip()
            if not text:
                continue

            meta = dict(doc.metadata or {})
            # If already short, keep as one document-boundary chunk.
            if len(text) <= ctx.default_chunk_size:
                one = Document(page_content=text, metadata=meta)
                merge_chunk_metadata(
                    one,
                    chunk_strategy=self.name,
                    tags=tags,
                    extra={
                        "chunk_level": "document",
                        "document_unit_index": doc_idx,
                        "document_boundary": True,
                    },
                )
                out.append(one)
            else:
                pieces = splitter.create_documents([text], metadatas=[meta])
                for part_idx, p in enumerate(pieces):
                    merge_chunk_metadata(
                        p,
                        chunk_strategy=self.name,
                        tags=tags,
                        extra={
                            "chunk_level": "document",
                            "document_unit_index": doc_idx,
                            "document_part": part_idx,
                            "document_boundary": True,
                        },
                    )
                    out.append(p)

            if len(out) >= ctx.max_chunks:
                return out[: ctx.max_chunks]

        return out

