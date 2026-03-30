from __future__ import annotations

from dataclasses import dataclass

from src.parser.chunking.types import ChunkingContext, ChunkingTags, RouteResult


@dataclass(frozen=True)
class ChunkingRoute:
    """Resolved route decision for one document batch."""

    strategies: tuple[str, ...]
    extra: dict


class ChunkingRouter:
    """Decide which chunking strategy (or combination) to apply.

    This is intentionally simple and deterministic. Configuration-driven routing
    can be layered later via document_config.py.
    """

    @staticmethod
    def route(tags: ChunkingTags, ctx: ChunkingContext) -> RouteResult:
        strategies: list[str] = []
        extra: dict = {}

        # Table-like content should use table strategy (added later).
        if tags.document_type == "csv":
            strategies.append("table")
            return RouteResult(strategies=tuple(strategies), tags=tags, extra=extra)

        # Page/section oriented source types: keep document boundaries first.
        if tags.document_type in {"pdf", "word", "html"}:
            strategies.append("document")
            if tags.structure_strength == "strong":
                strategies.append("hierarchical")
                if ctx.enable_recursive_levels:
                    strategies.append("recursive")
            elif tags.structure_strength == "weak" or tags.noise_score >= 0.55:
                strategies.append("semantic")
            else:
                strategies.append("hierarchical")
            return RouteResult(strategies=tuple(strategies), tags=tags, extra=extra)

        # Code files benefit from syntax-aware or at least hierarchical splitting.
        if tags.document_type == "code":
            strategies.append("hierarchical")
            return RouteResult(strategies=tuple(strategies), tags=tags, extra=extra)

        # Weak structure or noisy text: prefer semantic chunking.
        if tags.structure_strength == "weak" or tags.noise_score >= 0.55:
            strategies.append("semantic")
            extra["semantic_candidate"] = True
            return RouteResult(strategies=tuple(strategies), tags=tags, extra=extra)

        # Strong structure: hierarchical first; recursive levels can be added later.
        if tags.structure_strength == "strong":
            strategies.append("hierarchical")
            if ctx.enable_recursive_levels:
                strategies.append("recursive")
            return RouteResult(strategies=tuple(strategies), tags=tags, extra=extra)

        # Medium: hierarchical only (plus recursive later if enabled).
        strategies.append("hierarchical")
        if ctx.enable_recursive_levels:
            extra["recursive_candidate"] = True
        return RouteResult(strategies=tuple(strategies), tags=tags, extra=extra)

