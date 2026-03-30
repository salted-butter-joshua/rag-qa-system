from __future__ import annotations

import math
import re
from typing import Any

from langchain_core.documents import Document

from src.core.embeddings import get_embeddings
from src.parser.chunking.strategies.base import ChunkingStrategy
from src.parser.chunking.types import ChunkingContext, ChunkingTags, merge_chunk_metadata


_RE_SENTENCE_SPLIT = re.compile(r"(?<=[。！？.!?])\s+|\n{2,}")


def _cosine(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = 0.0
    na = 0.0
    nb = 0.0
    for x, y in zip(a, b):
        dot += x * y
        na += x * x
        nb += y * y
    if na <= 0.0 or nb <= 0.0:
        return 0.0
    return float(dot / (math.sqrt(na) * math.sqrt(nb)))


def _sentences(text: str) -> list[str]:
    t = (text or "").strip()
    if not t:
        return []
    parts = [p.strip() for p in _RE_SENTENCE_SPLIT.split(t) if p and p.strip()]
    # avoid extremely long "sentences" by hard cutting
    out: list[str] = []
    for p in parts:
        if len(p) <= 1200:
            out.append(p)
        else:
            # split long segments into smaller pieces
            step = 600
            for i in range(0, len(p), step):
                out.append(p[i : i + step].strip())
    return [s for s in out if s]


class SemanticChunkingStrategy(ChunkingStrategy):
    """Group consecutive sentences by embedding similarity."""

    name = "semantic"

    def split(
        self,
        documents: list[Document],
        *,
        tags: ChunkingTags,
        ctx: ChunkingContext,
        route_extra: dict[str, Any],
    ) -> list[Document]:
        # Flatten to one text stream while preserving base metadata (source/domain etc.)
        base_meta: dict[str, Any] = {}
        for d in documents:
            if d.metadata:
                base_meta = dict(d.metadata)
                break

        text = "\n\n".join((d.page_content or "").strip() for d in documents if (d.page_content or "").strip())
        sents = _sentences(text)
        if len(sents) <= 1:
            # Fallback to single chunk
            single = Document(page_content=text.strip(), metadata=dict(base_meta))
            merge_chunk_metadata(
                single,
                chunk_strategy=self.name,
                tags=tags,
                extra={"chunk_level": "semantic"},
            )
            return [single] if single.page_content else []

        emb = get_embeddings()
        vectors = emb.embed_documents(sents)

        threshold = float(ctx.semantic_similarity_threshold)
        max_sents = int(ctx.semantic_max_sentences_per_chunk)
        max_chars = max(200, int(ctx.default_chunk_size))

        out: list[Document] = []
        cur: list[str] = [sents[0]]
        cur_chars = len(sents[0])
        cur_count = 1

        def flush() -> None:
            nonlocal cur, cur_chars, cur_count, out
            body = " ".join(cur).strip()
            if not body:
                cur = []
                cur_chars = 0
                cur_count = 0
                return
            doc = Document(page_content=body, metadata=dict(base_meta))
            merge_chunk_metadata(
                doc,
                chunk_strategy=self.name,
                tags=tags,
                extra={"chunk_level": "semantic", "semantic_threshold": threshold},
            )
            out.append(doc)
            cur = []
            cur_chars = 0
            cur_count = 0

        for i in range(1, len(sents)):
            sim = _cosine(vectors[i - 1], vectors[i])
            next_len = len(sents[i])
            should_split = (
                sim < threshold
                or cur_count >= max_sents
                or (cur_chars + next_len + 1) > max_chars
            )
            if should_split and cur:
                flush()
                cur = [sents[i]]
                cur_chars = next_len
                cur_count = 1
            else:
                cur.append(sents[i])
                cur_chars += next_len + 1
                cur_count += 1

            if len(out) >= ctx.max_chunks:
                break

        if cur and len(out) < ctx.max_chunks:
            flush()

        return out[: ctx.max_chunks]

