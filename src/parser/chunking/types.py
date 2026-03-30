from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from langchain_core.documents import Document


StructureStrength = Literal["strong", "medium", "weak"]


@dataclass(frozen=True)
class ChunkingTags:
    document_type: str
    domain: str
    structure_strength: StructureStrength
    noise_score: float = 0.0


@dataclass(frozen=True)
class ChunkingContext:
    """Routing/strategy context.

    Keep this lightweight and serializable so we can log route decisions later.
    """

    # Defaults (can be overridden by router/strategy)
    default_chunk_size: int = 1000
    default_chunk_overlap: int = 200

    # Recursive multi-level output
    enable_recursive_levels: bool = True
    recursive_levels: tuple[tuple[str, int, int], ...] = (
        ("large", 1600, 250),
        ("medium", 1000, 200),
        ("small", 600, 120),
    )

    # Semantic chunking (used later; kept here for config consistency)
    semantic_similarity_threshold: float = 0.50
    semantic_max_sentences_per_chunk: int = 18

    # Safety
    max_chunks: int = 5000


@dataclass(frozen=True)
class RouteResult:
    strategies: tuple[str, ...]
    tags: ChunkingTags
    extra: dict[str, Any]


def merge_chunk_metadata(
    chunk: Document,
    *,
    chunk_strategy: str,
    tags: ChunkingTags,
    extra: dict[str, Any] | None = None,
) -> None:
    if chunk.metadata is None:
        chunk.metadata = {}
    chunk.metadata.setdefault("domain", tags.domain)
    chunk.metadata["document_type"] = tags.document_type
    chunk.metadata["structure_strength"] = tags.structure_strength
    chunk.metadata["chunk_strategy"] = chunk_strategy
    if extra:
        for k, v in extra.items():
            if v is None:
                continue
            chunk.metadata[k] = v

