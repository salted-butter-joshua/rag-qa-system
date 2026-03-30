from __future__ import annotations

import re
from dataclasses import dataclass

from langchain_core.documents import Document

from src.parser.chunking.types import ChunkingTags, StructureStrength


_RE_MARKDOWN_HEADER = re.compile(r"^\s{0,3}#{1,6}\s+\S+", re.MULTILINE)
_RE_NUMBERED_CLAUSE = re.compile(r"^\s*(Section|SECTION|Article|ARTICLE|§)\b", re.MULTILINE)
_RE_OUTLINE_NUMBERING = re.compile(r"^\s*\d+(\.\d+){0,4}[\)\.]?\s+\S+", re.MULTILINE)
_RE_BULLETS = re.compile(r"^\s*[-*•]\s+\S+", re.MULTILINE)
_RE_TABLE_PIPES = re.compile(r"^\s*\|.*\|\s*$", re.MULTILINE)


@dataclass(frozen=True)
class StrengthSignals:
    header_hits: int
    clause_hits: int
    outline_hits: int
    bullet_hits: int
    table_hits: int
    newline_density: float
    non_alnum_ratio: float


def _concat_text(documents: list[Document], max_chars: int = 20000) -> str:
    parts: list[str] = []
    total = 0
    for d in documents:
        t = d.page_content or ""
        if not t:
            continue
        remain = max_chars - total
        if remain <= 0:
            break
        parts.append(t[:remain])
        total += min(len(t), remain)
    return "\n".join(parts)

ALLOWED_PUNCT = set("，。、；：？！‘’“”（）【】《》…—·-,.()/*[]:;!?")

def _compute_signals(text: str) -> StrengthSignals:
    if not text:
        return StrengthSignals(0, 0, 0, 0, 0, 0.0, 0.0)

    header_hits = len(_RE_MARKDOWN_HEADER.findall(text))
    clause_hits = len(_RE_NUMBERED_CLAUSE.findall(text))
    outline_hits = len(_RE_OUTLINE_NUMBERING.findall(text))
    bullet_hits = len(_RE_BULLETS.findall(text))
    table_hits = len(_RE_TABLE_PIPES.findall(text))

    newlines = text.count("\n")
    newline_density = newlines / max(1, len(text))

    non_alnum_chars = []  # 存储所有噪声
    for idx, ch in enumerate(text):
        # 噪声规则：不是字母/数字，也不是空格/换行/tab
        if not ch.isalnum() and not ch.isspace() and ch not in ALLOWED_PUNCT:
            non_alnum_chars.append((idx, ch))  # 记录位置 + 字符

    non_alnum = sum(1 for ch in text if not ch.isalnum() and not ch.isspace() and ch not in ALLOWED_PUNCT)
    non_alnum_ratio = non_alnum / max(1, len(text))

    if non_alnum_chars:
        for idx, char in non_alnum_chars:
            # 安全显示不可见字符，避免打印乱码
            display_char = char.encode("unicode_escape").decode()
            print(f"位置 {idx:<5} | 字符: {display_char}")
    else:
        print("✅ 未检测到任何噪声字符")

    return StrengthSignals(
        header_hits=header_hits,
        clause_hits=clause_hits,
        outline_hits=outline_hits,
        bullet_hits=bullet_hits,
        table_hits=table_hits,
        newline_density=newline_density,
        non_alnum_ratio=non_alnum_ratio,
    )


def _strength_from_signals(sig: StrengthSignals, *, document_type: str) -> StructureStrength:
    # Structured by nature
    if document_type in {"csv", "table"}:
        return "strong"
    if document_type in {"code"}:
        return "medium"

    score = 0.0
    score += min(8, sig.header_hits) * 1.2
    score += min(8, sig.clause_hits) * 1.6
    score += min(10, sig.outline_hits) * 1.1
    score += min(10, sig.bullet_hits) * 0.6
    score += min(6, sig.table_hits) * 1.4

    # More newlines generally indicates clearer structure (up to a point)
    score += min(0.02, sig.newline_density) * 400.0

    # Very high punctuation/noise can indicate OCR/garbled text
    noise = min(1.0, sig.non_alnum_ratio * 8.0)

    # Thresholds tuned conservatively to avoid over-classifying as strong
    if score >= 14:
        return "strong"
    if score >= 6:
        return "medium"
    return "weak"


def tag_documents(
    documents: list[Document],
    *,
    domain: str,
) -> ChunkingTags:
    """Derive chunking tags for routing.

    We rely on loader metadata for document_type when possible.
    """
    doc_type = "general"
    for d in documents:
        meta = d.metadata or {}
        if meta.get("document_type"):
            doc_type = str(meta["document_type"])
            break

    text = _concat_text(documents)
    sig = _compute_signals(text)
    strength = _strength_from_signals(sig, document_type=doc_type)

    # Simple noise score for routing decisions (0..1)
    noise_score = min(1.0, sig.non_alnum_ratio * 10.0)

    return ChunkingTags(
        document_type=doc_type,
        domain=domain or "general",
        structure_strength=strength,
        noise_score=float(noise_score),
    )

