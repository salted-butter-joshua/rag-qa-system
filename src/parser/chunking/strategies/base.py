from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from langchain_core.documents import Document

from src.parser.chunking.types import ChunkingContext, ChunkingTags


class ChunkingStrategy(ABC):
    name: str

    @abstractmethod
    def split(
        self,
        documents: list[Document],
        *,
        tags: ChunkingTags,
        ctx: ChunkingContext,
        route_extra: dict[str, Any],
    ) -> list[Document]:
        raise NotImplementedError

