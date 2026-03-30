from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from typing import Any

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.parser.chunking.types import ChunkingContext, ChunkingTags, merge_chunk_metadata
from src.parser.chunking.strategies.base import ChunkingStrategy


class HierarchicalChunkingStrategy(ChunkingStrategy):
    """Industrial-style hierarchical chunking with non-overlap guarantees.

    Design goals:
    - Bottom chunks contain full, searchable source text (primary recall layer).
    - Top/Sub chunks provide structural context summaries (coarse-to-fine routing).
    - Avoid repeated payload across levels: source paragraphs are assigned once
      to bottom chunks; upper layers use heading-driven summaries instead.
    """

    name = "hierarchical"

    _RE_MD = re.compile(r"^\s{0,3}(#{1,6})\s+(.+?)\s*$")
    _RE_EN_HEADING = re.compile(
        r"^\s*(section|article|chapter|part|appendix|annex|§)\s*([A-Za-z0-9\-\.]*)\s*[:：.\-]?\s+(.+?)\s*$",
        re.IGNORECASE,
    )
    _RE_CN_HEADING = re.compile(
        r"^\s*第([一二三四五六七八九十百零〇两\d]+)(编|篇|章|节|条)\s*[:：.\-]?\s*(.+?)\s*$"
    )
    # Strict hierarchical numbering heading: 1 / 1.1 / 1.1.1 ...
    _RE_NUM_HEADING = re.compile(
        r"^\s*(\d+(?:\.\d+){0,5})\s*(?:[)）]|\.)?\s+(.+?)\s*$"
    )
    # Likely list items, not section headings.
    _RE_LIST_ITEM = re.compile(r"^\s*(?:[-*•]|[0-9]+[\.、\)）])\s+\S+")

    @dataclass
    class _Node:
        level: int
        title: str
        parent: "HierarchicalChunkingStrategy._Node | None" = None
        lines: list[str] = field(default_factory=list)
        children: list["HierarchicalChunkingStrategy._Node"] = field(default_factory=list)

    def _separators_for_bottom(self, tags: ChunkingTags) -> list[str]:
        """Bottom-level fallback splitter inside one sub-block."""
        if tags.domain == "legal":
            return ["\n\n", "\n", "；", "。", ". ", " ", ""]
        if tags.domain == "technical":
            return ["\n\n", "\n", ". ", " ", ""]
        if tags.domain == "financial":
            return ["\n\n", "\n", "。", ". ", " ", ""]
        if tags.domain == "academic":
            return ["\n\n", "\n", "。", ". ", " ", ""]
        return ["\n\n", "\n", ". ", " ", ""]

    def _map_cn_unit_level(self, unit: str) -> int:
        # Coarse convention for Chinese policy/legal/corporate docs.
        if unit in {"编", "篇", "章"}:
            return 1
        if unit == "节":
            return 2
        if unit == "条":
            return 3
        return 2

    def _is_likely_list_item(self, line: str, title: str, code: str) -> bool:
        s = line.strip()
        # If code has no hierarchy dot (e.g., "1."), this is often a list bullet.
        if "." not in code and self._RE_LIST_ITEM.match(s):
            # Additional heuristic: sentence-like endings strongly indicate list content.
            if s.endswith(("。", "；", ";", "，", ",")):
                return True
            # Chinese list item with long verbal body is usually not a heading.
            if len(title) >= 8:
                return True
        return False

    def _heading_info(self, line: str) -> tuple[int, str] | None:
        m_md = self._RE_MD.match(line)
        if m_md:
            level = min(3, len(m_md.group(1)))
            return level, m_md.group(2).strip()

        m_cn = self._RE_CN_HEADING.match(line)
        if m_cn:
            unit = m_cn.group(2)
            title = (m_cn.group(3) or "").strip()
            if title:
                return self._map_cn_unit_level(unit), f"第{m_cn.group(1)}{unit} {title}"

        m_en = self._RE_EN_HEADING.match(line)
        if m_en:
            keyword = (m_en.group(1) or "").strip().title()
            idx = (m_en.group(2) or "").strip()
            title = (m_en.group(3) or "").strip()
            if title:
                text = f"{keyword} {idx} {title}".strip()
                return 1, re.sub(r"\s{2,}", " ", text)

        m_num = self._RE_NUM_HEADING.match(line)
        if m_num:
            code = (m_num.group(1) or "").strip()
            title = (m_num.group(2) or "").strip()
            if not title:
                return None
            if self._is_likely_list_item(line, title, code):
                return None
            depth = code.count(".") + 1
            level = 1 if depth <= 1 else (2 if depth == 2 else 3)
            return level, f"{code} {title}".strip()
        return None

    def _build_tree(self, text: str) -> _Node:
        """Build heading tree from plain text with stack-based scoping."""
        root = self._Node(level=0, title="Document", parent=None)
        stack: list[HierarchicalChunkingStrategy._Node] = [root]

        for raw in (text or "").splitlines():
            info = self._heading_info(raw)
            if info:
                level, title = info
                level = max(1, min(6, int(level)))
                # pop until parent level < current heading level
                while len(stack) > 1 and stack[-1].level >= level:
                    stack.pop()
                node = self._Node(level=level, title=title, parent=stack[-1])
                stack[-1].children.append(node)
                stack.append(node)
            else:
                stack[-1].lines.append(raw)
        return root

    def _heading_path(self, node: _Node) -> list[str]:
        path: list[str] = []
        cur = node
        while cur is not None and cur.level > 0:
            path.append(cur.title)
            cur = cur.parent
        path.reverse()
        return path

    def _collect_self_text(self, node: _Node) -> str:
        return "\n".join(node.lines).strip()

    def _collect_descendant_headings(self, node: _Node, limit: int = 12) -> list[str]:
        out: list[str] = []

        def walk(n: HierarchicalChunkingStrategy._Node) -> None:
            nonlocal out
            for ch in n.children:
                if len(out) >= limit:
                    return
                out.append(ch.title)
                walk(ch)

        walk(node)
        return out[:limit]

    def _normalize_paragraphs(self, text: str) -> list[str]:
        return [p.strip() for p in re.split(r"\n{2,}", text) if p and p.strip()]

    def _stable_key(self, level: str, path: str, text: str) -> str:
        payload = f"{level}\n{path}\n{text}".strip()
        return hashlib.sha1(payload.encode("utf-8")).hexdigest()

    def split(
        self,
        documents: list[Document],
        *,
        tags: ChunkingTags,
        ctx: ChunkingContext,
        route_extra: dict[str, Any],
    ) -> list[Document]:
        out: list[Document] = []
        seen_keys: set[str] = set()

        bottom_splitter = RecursiveCharacterTextSplitter(
            chunk_size=max(220, int(ctx.default_chunk_size)),
            # Overlap kept tiny to reduce semantic leakage + duplicates.
            chunk_overlap=min(40, max(0, int(ctx.default_chunk_overlap // 5))),
            separators=self._separators_for_bottom(tags),
        )

        chunk_idx = 0
        for doc_idx, doc in enumerate(documents):
            raw = (doc.page_content or "").strip()
            if not raw:
                continue

            tree = self._build_tree(raw)
            top_nodes = tree.children or [tree]

            # 1) top layer: heading-oriented summary only (no full-body repetition).
            for top_node in top_nodes:
                top_path = self._heading_path(top_node)
                top_title = top_path[0] if top_path else "Document"
                sub_heads = self._collect_descendant_headings(top_node, limit=10)
                top_self = self._collect_self_text(top_node)
                top_self_preview = ""
                if top_self:
                    paragraphs = self._normalize_paragraphs(top_self)
                    top_self_preview = paragraphs[0][:280] if paragraphs else ""

                parts = [f"Section: {top_title}"]
                if sub_heads:
                    parts.append("Subsections: " + " | ".join(sub_heads))
                if top_self_preview:
                    parts.append("Overview: " + top_self_preview)
                top_text = "\n".join(parts).strip()
                if not top_text:
                    continue

                top_path_str = " > ".join(top_path) if top_path else "Document"
                top_key = self._stable_key("top", top_path_str, top_text)
                if top_key not in seen_keys:
                    d = Document(page_content=top_text, metadata=dict(doc.metadata or {}))
                    merge_chunk_metadata(
                        d,
                        chunk_strategy=self.name,
                        tags=tags,
                        extra={
                            "chunk_id": chunk_idx,
                            "chunk_level": "top",
                            "hierarchy_path": top_path_str,
                            "headings": top_path,
                            "top_heading": top_title,
                            "document_unit_index": doc_idx,
                        },
                    )
                    out.append(d)
                    seen_keys.add(top_key)
                    chunk_idx += 1
                    if len(out) >= ctx.max_chunks:
                        return out[: ctx.max_chunks]

                # 2) sub layer: subsection summary only (still non-overlapping with bottom payload).
                sub_nodes = top_node.children if top_node is not tree else []
                for sub_node in sub_nodes:
                    sub_path = self._heading_path(sub_node)
                    sub_path_str = " > ".join(sub_path)
                    sub_self = self._collect_self_text(sub_node)
                    sub_desc_heads = self._collect_descendant_headings(sub_node, limit=8)
                    sub_self_preview = ""
                    if sub_self:
                        paragraphs = self._normalize_paragraphs(sub_self)
                        sub_self_preview = paragraphs[0][:320] if paragraphs else ""
                    sub_parts: list[str] = [f"Subsection: {sub_node.title}"]
                    if sub_desc_heads:
                        sub_parts.append("Nested: " + " | ".join(sub_desc_heads))
                    if sub_self_preview:
                        sub_parts.append("Focus: " + sub_self_preview)
                    sub_text = "\n".join(sub_parts).strip()
                    if not sub_text:
                        continue

                    sub_key = self._stable_key("sub", sub_path_str, sub_text)
                    if sub_key not in seen_keys:
                        d = Document(page_content=sub_text, metadata=dict(doc.metadata or {}))
                        merge_chunk_metadata(
                            d,
                            chunk_strategy=self.name,
                            tags=tags,
                            extra={
                                "chunk_id": chunk_idx,
                                "chunk_level": "sub",
                                "hierarchy_path": sub_path_str,
                                "headings": sub_path,
                                "top_heading": top_title,
                                "sub_heading": sub_node.title,
                                "document_unit_index": doc_idx,
                            },
                        )
                        out.append(d)
                        seen_keys.add(sub_key)
                        chunk_idx += 1
                        if len(out) >= ctx.max_chunks:
                            return out[: ctx.max_chunks]

                    # 3) bottom layer: full, specific source text; assigned once.
                    atomic = self._collect_self_text(sub_node)
                    if not atomic:
                        continue
                    bottom_docs = bottom_splitter.create_documents(
                        [atomic],
                        metadatas=[dict(doc.metadata or {})],
                    )
                    for bottom_part_idx, bdoc in enumerate(bottom_docs):
                        b_path = sub_path_str or top_path_str
                        b_text = (bdoc.page_content or "").strip()
                        if not b_text:
                            continue
                        bottom_key = self._stable_key("bottom", b_path, b_text)
                        if bottom_key in seen_keys:
                            continue
                        merge_chunk_metadata(
                            bdoc,
                            chunk_strategy=self.name,
                            tags=tags,
                            extra={
                                "chunk_id": chunk_idx,
                                "chunk_level": "bottom",
                                "hierarchy_path": b_path,
                                "headings": sub_path or top_path,
                                "top_heading": top_title,
                                "sub_heading": sub_node.title,
                                "document_unit_index": doc_idx,
                                "bottom_part": bottom_part_idx,
                            },
                        )
                        out.append(bdoc)
                        seen_keys.add(bottom_key)
                        chunk_idx += 1
                        if len(out) >= ctx.max_chunks:
                            return out[: ctx.max_chunks]

            # Heading-less document fallback: emit only bottom chunks (no dup top/sub).
            if tree is not None and not tree.children:
                base_docs = bottom_splitter.create_documents(
                    [raw],
                    metadatas=[dict(doc.metadata or {})],
                )
                for part_idx, bdoc in enumerate(base_docs):
                    text = (bdoc.page_content or "").strip()
                    if not text:
                        continue
                    k = self._stable_key("bottom", "Document", text)
                    if k in seen_keys:
                        continue
                    merge_chunk_metadata(
                        bdoc,
                        chunk_strategy=self.name,
                        tags=tags,
                        extra={
                            "chunk_id": chunk_idx,
                            "chunk_level": "bottom",
                            "hierarchy_path": "Document",
                            "headings": ["Document"],
                            "document_unit_index": doc_idx,
                            "bottom_part": part_idx,
                        },
                    )
                    out.append(bdoc)
                    seen_keys.add(k)
                    chunk_idx += 1
                    if len(out) >= ctx.max_chunks:
                        return out[: ctx.max_chunks]
        return out

