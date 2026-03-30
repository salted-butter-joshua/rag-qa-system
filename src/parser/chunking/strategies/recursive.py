from __future__ import annotations

from typing import Any

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.parser.chunking.strategies.base import ChunkingStrategy
from src.parser.chunking.types import ChunkingContext, ChunkingTags, merge_chunk_metadata


def _separators_for(tags: ChunkingTags) -> list[str]:
    if tags.domain == "legal":
        return ["\n\nSECTION", "\n\nArticle", "\n\n§", "\n\n", "\n", ". ", " ", ""]
    if tags.domain == "technical":
        return ["\n\n##", "\n\n###", "\n```", "\n\n", "\n", ". ", " ", ""]
    if tags.domain == "financial":
        return ["\n\nTable", "\n\nFigure", "\n\nSection", "\n\n", "\n", ". ", " ", ""]
    if tags.domain == "academic":
        return ["\n\nAbstract", "\n\nIntroduction", "\n\nMethod", "\n\nResults", "\n\n", "\n", ". ", " ", ""]
    return ["\n\n", "\n", ". ", " ", ""]


class RecursiveMultiLevelChunkingStrategy(ChunkingStrategy):
    """Emit multiple chunk granularities for the same doc set."""

    name = "recursive"

    def split(
        self,
        documents: list[Document],
        *,
        tags: ChunkingTags,
        ctx: ChunkingContext,
        route_extra: dict[str, Any],
    ) -> list[Document]:
        out: list[Document] = []
        seps = _separators_for(tags)

        for level_name, chunk_size, chunk_overlap in ctx.recursive_levels:
            splitter = RecursiveCharacterTextSplitter(
                chunk_size=int(chunk_size),
                chunk_overlap=int(chunk_overlap),
                separators=seps,
            )
            chunks = splitter.split_documents(documents)
            for ch in chunks:
                merge_chunk_metadata(
                    ch,
                    chunk_strategy=self.name,
                    tags=tags,
                    extra={"chunk_level": level_name},
                )
                out.append(ch)
                if len(out) >= ctx.max_chunks:
                    return out[: ctx.max_chunks]
        return out

