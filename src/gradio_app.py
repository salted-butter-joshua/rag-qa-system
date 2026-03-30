"""Gradio UI for RAG Q&A with RAGAS evaluation."""

from __future__ import annotations

import asyncio
import html
import json
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import gradio as gr

from src.config import get_settings
from src.core.document_catalog import (
    delete_document_by_doc_id,
    get_document_chunks_resolved,
    list_document_summaries,
)
from src.core.document_service import document_service
from src.core.rag_chain import RAGChain
from src.core.vector_store import VectorStoreService
from src.utils.logger import get_logger

logger = get_logger(__name__)
settings = get_settings()

# Light, minimal UI: high readability, no “mystery white blocks” from inline code on dark surfaces.
APP_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Noto+Sans+SC:wght@400;500;600;700&display=swap');

:root {
  --ink: #0c4a6e;
  --muted: #0284c7;
  --line: #bae6fd;
  --surface: #ffffff;
  --canvas: #f0f9ff;
  --accent: #0369a1;
  --accent-soft: #e0f2fe;
}

.gradio-container {
  font-family: "Inter", "Noto Sans SC", "Microsoft YaHei", "PingFang SC", ui-sans-serif, system-ui, sans-serif !important;
  background: var(--canvas) !important;
  color: var(--ink) !important;
  max-width: 1080px !important;
  width: 100% !important;
  margin: 0 auto !important;
  padding: 1.25rem 1rem 2rem !important;
  box-sizing: border-box !important;
  overflow-x: hidden !important; /* 禁止横向滚动，彻底杜绝跳动 */
}

/* Tabs: four items share the full tab bar — equal width each (same page proportion as each other; stable when switching) */
.tabs {
  margin-top: 0.75rem !important;
  border-bottom: 1px solid var(--line) !important;
  gap: 0.35rem !important;
  display: flex !important;
  flex-wrap: nowrap !important;
  width: 100% !important;
  max-width: 1080px !important;
  margin: 0 auto 0.75rem auto !important;
  padding: 0 !important;
  box-sizing: border-box !important;
}

button.scroll-hide.tab-nav,
.gradio-container .tabs > button {
  color: var(--muted) !important;
  font-weight: 600 !important;
  font-size: 0.9375rem !important;
  padding: 0.6rem 0.5rem !important;
  border-radius: 10px 10px 0 0 !important;
  border: 1px solid transparent !important;
  background: transparent !important;
  flex: 1 1 0% !important;
  min-width: 0 !important;
  max-width: none !important;
  width: auto !important;
  text-center: center !important;
  box-sizing: border-box !important;
  white-space: normal !important;
  line-height: 1.25 !important;
  word-break: break-word !important;
  overflow-wrap: break-word !important;
  display: flex !important;
  align-items: center !important;
  justify-content: center !important;
}

button.scroll-hide.tab-nav.selected,
.gradio-container .tabs > button.selected {
  color: var(--ink) !important;
  background: var(--surface) !important;
  border-color: var(--line) !important;
  border-bottom-color: var(--surface) !important;
  box-shadow: 0 -1px 0 var(--surface);
  flex: 1 1 0% !important;
  min-width: 0 !important;
}

/* Cards / blocks */
.block {
  border-color: var(--line) !important;
  border-radius: 12px !important;
  background: var(--surface) !important;
  box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04) !important;
}

.gr-row, .gr-column {
  width: 100% !important;
  box-sizing: border-box !important;
  margin: 0 !important;
}

textarea,
input[type="text"],
input[type="number"] {
  background: #fafbfc !important;
  color: var(--ink) !important;
  border: 1px solid var(--line) !important;
  border-radius: 10px !important;
}

label span,
.block-label span {
  color: var(--muted) !important;
  font-weight: 600 !important;
  font-size: 0.8125rem !important;
  letter-spacing: 0.01em;
}

/* Primary: restrained slate (not loud purple) */
.primary {
  background: var(--accent) !important;
  border: 1px solid var(--accent) !important;
  color: #ffffff !important;
  font-weight: 600 !important;
  border-radius: 10px !important;
}

.secondary {
  border: 1px solid var(--line) !important;
  color: var(--ink) !important;
  background: var(--surface) !important;
  border-radius: 10px !important;
}

/* Narrow primary actions (upload / refresh) so they do not read as a full-width bar */
.compact-btn {
  max-width: 260px !important;
}

/* Markdown: readable inline code (fixes empty white rectangles on some Gradio builds) */
.gradio-markdown,
.gradio-markdown p,
.gradio-markdown li {
  color: var(--ink) !important;
  line-height: 1.65 !important;
}

.gradio-markdown code {
  background: var(--accent-soft) !important;
  color: #0f172a !important;
  border: 1px solid #e2e8f0 !important;
  padding: 0.1rem 0.35rem !important;
  border-radius: 6px !important;
  font-size: 0.9em !important;
}

.gradio-markdown pre {
  background: #f8fafc !important;
  border: 1px solid var(--line) !important;
  border-radius: 10px !important;
  color: var(--ink) !important;
}

/* Code component (JSON viewers) */
.code-wrap, .cm-editor {
  border-radius: 10px !important;
  border: 1px solid var(--line) !important;
}

footer {
  display: none;
}

.app-title {
  font-size: 1.625rem;
  font-weight: 700;
  letter-spacing: -0.03em;
  color: var(--ink);
  margin-bottom: 0.35rem;
}

.app-subtitle {
  color: var(--muted);
  font-size: 0.9375rem;
  font-weight: 400;
  margin-bottom: 0;
  max-width: 42rem;
  line-height: 1.55;
}

.app-hero {
  background: var(--surface);
  border: 1px solid var(--line);
  border-radius: 16px;
  padding: 1.35rem 1.5rem 1.15rem;
  margin-bottom: 1.25rem;
  box-shadow: 0 1px 3px rgba(15, 23, 42, 0.06);
}

.footer-note {
  color: var(--muted);
  font-size: 0.8125rem;
  margin-top: 1.5rem;
  line-height: 1.5;
  max-width: 40rem;
}

/* Metric strip (HTML injected) */
.card {
  border: 1px solid var(--line);
  background: var(--surface);
  border-radius: 12px;
  padding: 14px 16px;
  box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
}

.metric-grid {
  display: grid;
  grid-template-columns: repeat(4, minmax(96px, 1fr));
  gap: 12px;
}

.metric-item {
  border: 1px solid var(--line);
  border-radius: 10px;
  padding: 12px;
  background: #fafbfc;
}

.metric-label {
  color: var(--muted);
  font-size: 11px;
  font-weight: 600;
  text-transform: uppercase;
  letter-spacing: 0.04em;
}

.metric-value {
  color: var(--ink);
  font-size: 1.125rem;
  font-weight: 700;
  margin-top: 6px;
}

/* Production-style status banners (full width, aligned) */
.status-banner {
  width: 100%;
  box-sizing: border-box;
  border-radius: 10px;
  padding: 12px 14px;
  margin: 0 0 14px 0;
  display: flex;
  align-items: flex-start;
  gap: 10px;
  font-size: 0.9375rem;
  line-height: 1.45;
}

.status-banner .status-icon {
  flex-shrink: 0;
  width: 1.5rem;
  height: 1.5rem;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  border-radius: 8px;
  font-weight: 700;
  font-size: 0.875rem;
}

.status-banner.status-ok {
  background: #ecfdf5;
  border: 1px solid #a7f3d0;
  color: #065f46;
}

.status-banner.status-ok .status-icon {
  background: #d1fae5;
  color: #047857;
}

.status-banner.status-err {
  background: #fef2f2;
  border: 1px solid #fecaca;
  color: #991b1b;
}

.status-banner.status-err .status-icon {
  background: #fee2e2;
  color: #b91c1c;
}

.status-banner .status-title {
  font-weight: 600;
  margin: 0;
}

.status-banner .status-detail {
  margin: 6px 0 0 0;
  font-size: 0.875rem;
  color: inherit;
  opacity: 0.92;
  word-break: break-word;
}

.metric-card-error .metric-error-note {
  margin: 0 0 12px 0;
  padding: 8px 10px;
  font-size: 0.8125rem;
  color: #6b7280;
  background: #f9fafb;
  border: 1px solid #e5e7eb;
  border-radius: 8px;
}

/* Accordions: lighter chrome */
.wrap[class*="accordion"] {
  border-radius: 12px !important;
}

/* Keep each tab content spacing stable */
.tabitem {
  padding-top: 12px !important;
  padding-left: 0 !important;
  padding-right: 0 !important;
  width: 100% !important;
  max-width: 1080px !important;
  margin: 0 auto !important;
  box-sizing: border-box !important;
  overflow: visible !important;
}

/* Documents controls: production-style grouped toolbar */
.doc-toolbar {
  background: #f8fafc !important;
  border: 1px solid #e2e8f0 !important;
  border-radius: 12px !important;
  padding: 8px 10px !important;
  margin-bottom: 8px !important;
}

.doc-toolbar-row {
  align-items: end !important;
  gap: 10px !important;
}

.doc-toolbar-row .block {
  margin-bottom: 0 !important;
}

.doc-toolbar-row + .doc-toolbar-row {
  margin-top: 0 !important;
}

/* Two toolbar rows share 4:1:1 columns — row-2 controls sit under row-1 fields */
.doc-toolbar-row.doc-toolbar-align {
  align-items: flex-end !important;
}

.doc-toolbar-row.doc-toolbar-align + .doc-toolbar-row.doc-toolbar-align {
  margin-top: 4px !important;
}

.doc-toolbar-cell-keyword,
.doc-toolbar-cell-pagesize,
.doc-toolbar-cell-page,
.doc-toolbar-cell-left,
.doc-toolbar-cell-mid,
.doc-toolbar-cell-apply {
  min-width: 0 !important;
}

.doc-toolbar-cell-left .doc-toolbar-subrow {
  gap: 8px !important;
  width: 100% !important;
  align-items: center !important;
}

.doc-toolbar-cell-left .doc-toolbar-subrow > .block {
  flex: 1 1 0 !important;
  min-width: 0 !important;
}

/* Middle column: same horizontal footprint as Page size (label + field) above */
.doc-toolbar-cell-pagesize > .form,
.doc-toolbar-cell-pagesize > .block,
.doc-toolbar-cell-pagesize .wrap {
  width: 100% !important;
  max-width: 100% !important;
  box-sizing: border-box !important;
}

.doc-toolbar-cell-pagesize input[type="number"],
.doc-toolbar-cell-pagesize input {
  width: 100% !important;
  max-width: 100% !important;
  box-sizing: border-box !important;
}

.doc-toolbar-cell-mid .doc-page-status-wrap {
  width: 100% !important;
  max-width: 100% !important;
  box-sizing: border-box !important;
}

.doc-toolbar-cell-mid > .form,
.doc-toolbar-cell-mid > .block,
.doc-toolbar-cell-mid .wrap {
  width: 100% !important;
  max-width: 100% !important;
  padding-left: 0 !important;
  padding-right: 0 !important;
  margin-left: 0 !important;
  margin-right: 0 !important;
  box-sizing: border-box !important;
}

.doc-toolbar-cell-apply .compact-btn {
  width: 100% !important;
}

.doc-toolbar-row .doc-page-status-wrap {
  display: flex !important;
  align-items: center !important;
  justify-content: flex-start !important;
  height: 40px !important;
  min-height: 40px !important;
  max-height: 40px !important;
  overflow: hidden !important;
}

/* Gradio HTML wrapper: avoid extra vertical padding */
.doc-toolbar-row .doc-page-status-wrap > div {
  height: 40px !important;
  min-height: 40px !important;
  max-height: 40px !important;
  width: 100% !important;
  max-width: 100% !important;
  box-sizing: border-box !important;
  display: flex !important;
  align-items: center !important;
  padding: 0 !important;
  margin: 0 !important;
}

.doc-toolbar-row button {
  height: 40px !important;
  min-height: 40px !important;
  border-radius: 9px !important;
}

.doc-toolbar-row input {
  height: 40px !important;
  min-height: 40px !important;
}

.doc-toolbar-row .compact-btn {
  max-width: none !important;
}

/* Page x/y — same height as Prev/Next (40px); under Page size: full width of that column */
.doc-page-status {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  box-sizing: border-box !important;
  height: 40px !important;
  min-height: 40px !important;
  max-height: 40px !important;
  padding: 0 12px !important;
  line-height: 1 !important;
  border-radius: 9px !important;
  background: #fff;
  border: 1px solid #e2e8f0;
  color: #475569;
  font-size: 0.875rem;
  font-weight: 600;
}

.doc-toolbar-cell-mid .doc-page-status {
  display: flex !important;
  width: 100% !important;
  max-width: 100% !important;
  min-width: 0 !important;
}

/* Document catalog viewer: consistent cards and spacing */
.doc-view {
  border: 1px solid var(--line);
  border-radius: 12px;
  background: #fbfcfe;
  padding: 16px;
  margin-top: 8px;
}

.doc-head {
  padding: 2px 4px 14px;
  border-bottom: 1px dashed #d7e0ea;
  margin-bottom: 14px;
}

.doc-title {
  font-weight: 700;
  font-size: 1.02rem;
  color: var(--ink);
  margin-bottom: 10px;
  word-break: break-word;
}

.doc-meta-grid {
  display: grid;
  grid-template-columns: repeat(2, minmax(240px, 1fr));
  gap: 8px 14px;
}

.doc-meta-item {
  background: #f3f6fb;
  border: 1px solid #e4ebf3;
  border-radius: 8px;
  padding: 8px 10px;
  font-size: 0.875rem;
  color: #334155;
}

.doc-meta-key {
  color: #64748b;
  font-weight: 600;
  margin-right: 6px;
}

.doc-chunk {
  border: 1px solid #e2e8f0;
  border-radius: 10px;
  background: #ffffff;
  padding: 12px;
  margin-top: 10px;
}

.doc-chunk-head {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 12px;
  margin-bottom: 8px;
}

.doc-chunk-index {
  font-weight: 700;
  color: #0f172a;
}

.doc-chunk-vid {
  font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", monospace;
  font-size: 0.78rem;
  color: #475569;
  background: #f8fafc;
  border: 1px solid #e2e8f0;
  border-radius: 6px;
  padding: 3px 7px;
  word-break: break-all;
}

.doc-chunk-body {
  white-space: pre-wrap;
  line-height: 1.65;
  color: #0f172a;
  padding-left: 2px;
}

.doc-chunk-body mark {
  background: #fef08a;
  color: #111827;
  border-radius: 3px;
  padding: 0 2px;
}

.doc-chunk-meta {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
  margin: 4px 0 10px 0;
}

.doc-chunk-tag {
  font-size: 0.76rem;
  color: #334155;
  background: #f8fafc;
  border: 1px solid #e2e8f0;
  border-radius: 999px;
  padding: 2px 8px;
  line-height: 1.2;
}

.doc-chunk-path {
  margin: 0 0 8px 0;
  font-size: 0.8rem;
  color: #64748b;
  background: #f8fafc;
  border: 1px dashed #cbd5e1;
  border-radius: 6px;
  padding: 6px 8px;
  word-break: break-word;
}

.doc-pagebar {
  margin-top: 12px;
  border-top: 1px dashed #d7e0ea;
  padding-top: 10px;
  color: #64748b;
  font-size: 0.84rem;
}

.doc-warning {
  margin-top: 8px;
  font-size: 0.8125rem;
  color: #9a3412;
  background: #fff7ed;
  border: 1px solid #fed7aa;
  border-radius: 8px;
  padding: 6px 8px;
}

@media (max-width: 900px) {
  .doc-meta-grid {
    grid-template-columns: 1fr;
  }
}
"""


def _gradio_theme() -> gr.Theme:
    """Light, minimal theme: bright canvas, white panels, restrained accent."""
    base = gr.themes.Base(primary_hue="sky", neutral_hue="slate")
    try:
        return base.set(
            body_background_fill="*neutral_100",
            block_background_fill="white",
            block_border_color="*neutral_200",
            block_label_text_color="*neutral_600",
            block_title_text_color="*neutral_900",
            input_background_fill="*neutral_50",
            body_text_color="*neutral_800",
            border_color_primary="*neutral_700",
            button_primary_background_fill="*neutral_800",
            button_primary_text_color="white",
            button_secondary_background_fill="white",
            button_secondary_border_color="*neutral_200",
        )
    except Exception:
        return gr.themes.Soft(primary_hue="slate", neutral_hue="slate")


def _fmt_score(value: float | None) -> str:
    if value is None:
        return "N/A"
    return f"{value:.3f}"


def _fmt_sources(sources: list[dict[str, Any]]) -> str:
    if not sources:
        return "No source documents returned."

    blocks = []
    for i, src in enumerate(sources, start=1):
        metadata = src.get("metadata", {})
        source_name = metadata.get("source", "unknown")
        domain = metadata.get("domain", "general")
        content = src.get("content", "").strip() or "(empty chunk)"
        blocks.append(
            f"### Source {i}\n"
            f"- **Source:** {source_name}\n"
            f"- **Domain:** {domain}\n\n"
            f"{content}\n"
        )
    return "\n---\n".join(blocks)


def _metrics_card(
    faithfulness: float | None,
    answer_relevancy: float | None,
    eval_time_ms: float | None,
    source_count: int,
) -> str:
    eval_time_text = "N/A" if eval_time_ms is None else f"{eval_time_ms:.1f} ms"
    return f"""
<div class="card">
  <div class="metric-grid">
    <div class="metric-item">
      <div class="metric-label">Faithfulness</div>
      <div class="metric-value">{_fmt_score(faithfulness)}</div>
    </div>
    <div class="metric-item">
      <div class="metric-label">Answer Relevancy</div>
      <div class="metric-value">{_fmt_score(answer_relevancy)}</div>
    </div>
    <div class="metric-item">
      <div class="metric-label">Evaluation Time</div>
      <div class="metric-value">{eval_time_text}</div>
    </div>
    <div class="metric-item">
      <div class="metric-label">Sources Used</div>
      <div class="metric-value">{source_count}</div>
    </div>
  </div>
</div>
"""


def _metrics_card_query_failed(reason: str) -> str:
    """Shown when the RAG query fails — avoids misleading N/A scores."""
    safe = html.escape(reason.strip() or "The query did not complete.")
    return f"""
<div class="card metric-card-error">
  <p class="metric-error-note">{safe}</p>
  <div class="metric-grid">
    <div class="metric-item">
      <div class="metric-label">Faithfulness</div>
      <div class="metric-value">—</div>
    </div>
    <div class="metric-item">
      <div class="metric-label">Answer Relevancy</div>
      <div class="metric-value">—</div>
    </div>
    <div class="metric-item">
      <div class="metric-label">Evaluation Time</div>
      <div class="metric-value">—</div>
    </div>
    <div class="metric-item">
      <div class="metric-label">Sources Used</div>
      <div class="metric-value">—</div>
    </div>
  </div>
</div>
"""


def _banner_ok(title: str, detail: str | None = None) -> str:
    detail_html = (
        f'<p class="status-detail">{html.escape(detail)}</p>' if detail else ""
    )
    return (
        '<div class="status-banner status-ok">'
        '<span class="status-icon">✓</span>'
        "<div>"
        f'<p class="status-title">{html.escape(title)}</p>'
        f"{detail_html}"
        "</div>"
        "</div>"
    )


def _banner_err(title: str, detail: str) -> str:
    return (
        '<div class="status-banner status-err">'
        '<span class="status-icon">!</span>'
        "<div>"
        f'<p class="status-title">{html.escape(title)}</p>'
        f'<p class="status-detail">{html.escape(detail)}</p>'
        "</div>"
        "</div>"
    )


BANNER_EMPTY = ""
PAGE_INFO_EMPTY = '<div class="doc-page-status">Page 1/1</div>'


def _page_info_html(page: int, total_pages: int) -> str:
    return f'<div class="doc-page-status">Page {page}/{total_pages}</div>'


def _safe_int(value: Any, default: int, min_value: int = 1, max_value: int = 1000) -> int:
    try:
        iv = int(value)
    except (TypeError, ValueError):
        iv = default
    return max(min_value, min(max_value, iv))


def _highlight_text(text: str, keyword: str | None) -> str:
    escaped = html.escape(text)
    kw = (keyword or "").strip()
    if not kw:
        return escaped
    pattern = re.compile(re.escape(kw), re.IGNORECASE)
    return pattern.sub(lambda m: f"<mark>{m.group(0)}</mark>", escaped)


def _format_doc_chunks_view(
    doc_id: str | None,
    keyword: str | None = None,
    page: int = 1,
    page_size: int = 10,
) -> tuple[str, str, int, int]:
    """Structured HTML + JSON for the document catalog viewer."""
    if not doc_id:
        return '<div class="doc-view">Select a document from the list.</div>', "{}", 1, 1
    data = get_document_chunks_resolved(doc_id)
    if not data["found"]:
        return '<div class="doc-view">Document not found in the catalog.</div>', "{}", 1, 1

    page_size = _safe_int(page_size, default=10, min_value=1, max_value=100)
    chunks = data["chunks"]
    total_chunks = len(chunks)
    total_pages = max(1, (total_chunks + page_size - 1) // page_size)
    page = _safe_int(page, default=1, min_value=1, max_value=total_pages)
    start = (page - 1) * page_size
    end = min(total_chunks, start + page_size)
    page_chunks = chunks[start:end]

    doc = data["doc"]
    def _as_headings_text(v: Any) -> str:
        if isinstance(v, list):
            return " > ".join(str(x) for x in v if x is not None and str(x).strip())
        if v is None:
            return ""
        return str(v)

    header = (
        '<div class="doc-head">'
        f'<div class="doc-title">{html.escape(doc["filename"])}</div>'
        '<div class="doc-meta-grid">'
        f'<div class="doc-meta-item"><span class="doc-meta-key">doc_id</span>{html.escape(doc["doc_id"])}</div>'
        f'<div class="doc-meta-item"><span class="doc-meta-key">domain</span>{html.escape(str(doc["domain"]))}</div>'
        f'<div class="doc-meta-item"><span class="doc-meta-key">chunks</span>{doc["chunk_count"]}</div>'
        f'<div class="doc-meta-item"><span class="doc-meta-key">size</span>{doc.get("file_size_bytes", 0)} bytes</div>'
        f'<div class="doc-meta-item"><span class="doc-meta-key">created</span>{html.escape(doc["created_at"])}</div>'
        '</div>'
        '</div>'
    )
    parts = ['<div class="doc-view">', header]
    for c in page_chunks:
        vi = html.escape(c["vector_id"])
        prev = (c.get("content") or "")[:1500]
        if len(c.get("content") or "") > 1500:
            prev += "\n…"
        meta = c.get("metadata") or {}
        chunk_level = html.escape(str(meta.get("chunk_level", "—")))
        chunk_strategy = html.escape(str(meta.get("chunk_strategy", "—")))
        struct_strength = html.escape(str(meta.get("structure_strength", "—")))
        headings_path = _as_headings_text(meta.get("headings")) or str(meta.get("hierarchy_path", "") or "")
        path_html = (
            f'<div class="doc-chunk-path"><span class="doc-meta-key">Hierarchy</span>{html.escape(headings_path)}</div>'
            if headings_path else ""
        )
        warn = c.get("warning")
        warn_html = f'<div class="doc-warning">{html.escape(warn)}</div>' if warn else ""
        parts.append(
            '<div class="doc-chunk">'
            '<div class="doc-chunk-head">'
            f'<div class="doc-chunk-index">Chunk {c["chunk_index"]}</div>'
            f'<div class="doc-chunk-vid">{vi}</div>'
            '</div>'
            '<div class="doc-chunk-meta">'
            f'<span class="doc-chunk-tag">level: {chunk_level}</span>'
            f'<span class="doc-chunk-tag">strategy: {chunk_strategy}</span>'
            f'<span class="doc-chunk-tag">strength: {struct_strength}</span>'
            '</div>'
            f'{path_html}'
            f'<div class="doc-chunk-body">{_highlight_text(prev, keyword) if prev else "(empty)"}</div>'
            f'{warn_html}'
            '</div>'
        )
    parts.append(
        f'<div class="doc-pagebar">Showing chunks {start + 1 if total_chunks else 0}-{end} '
        f'of {total_chunks} · Page {page}/{total_pages}</div>'
    )
    parts.append("</div>")
    payload = {
        "doc": doc,
        "paging": {
            "page": page,
            "page_size": page_size,
            "total_pages": total_pages,
            "total_chunks": total_chunks,
            "start": start,
            "end": end,
            "keyword": keyword or "",
        },
        "chunks": page_chunks,
    }
    return "".join(parts), json.dumps(payload, ensure_ascii=False, indent=2), page, total_pages


def load_catalog_ui(keyword: str = "", page_size: int = 10) -> tuple[Any, str, str, str, Any, str]:
    """Populate dropdown and first document view."""
    rows = list_document_summaries()
    if not rows:
        return (
            gr.Dropdown(choices=[], value=None),
            _banner_ok("Catalog", "No documents indexed yet. Upload on the Upload tab."),
            '<div class="doc-view">No documents in the catalog.</div>',
            "{}",
            gr.update(value=1),
            PAGE_INFO_EMPTY,
        )
    choices = [
        (f"{r['filename']} ({r['domain']}) — {r['chunk_count']} chunks", r["doc_id"]) for r in rows
    ]
    first_id = rows[0]["doc_id"]
    md, raw, page, total_pages = _format_doc_chunks_view(
        first_id, keyword=keyword, page=1, page_size=page_size
    )
    return (
        gr.Dropdown(choices=choices, value=first_id),
        _banner_ok("Catalog loaded", f"{len(rows)} document(s). Select one to inspect chunks."),
        md,
        raw,
        gr.update(value=page),
        _page_info_html(page, total_pages),
    )


def on_catalog_select(
    doc_id: str | None,
    keyword: str = "",
    page: int = 1,
    page_size: int = 10,
) -> tuple[str, str, Any, str]:
    md, raw, page, total_pages = _format_doc_chunks_view(
        doc_id, keyword=keyword, page=page, page_size=page_size
    )
    return md, raw, gr.update(value=page), _page_info_html(page, total_pages)


def doc_prev_page(doc_id: str | None, keyword: str, page: int, page_size: int) -> tuple[str, str, Any, str]:
    return on_catalog_select(doc_id, keyword, _safe_int(page, 1) - 1, page_size)


def doc_next_page(doc_id: str | None, keyword: str, page: int, page_size: int) -> tuple[str, str, Any, str]:
    return on_catalog_select(doc_id, keyword, _safe_int(page, 1) + 1, page_size)


def delete_selected_document(
    doc_id: str | None,
    keyword: str = "",
    page_size: int = 10,
) -> tuple[Any, str, str, str, Any, str]:
    """Remove selected logical document from Chroma and registry, then refresh the list."""
    if not doc_id:
        return (
            gr.update(),
            _banner_err("No selection", "Choose a document in the dropdown first."),
            "_Nothing deleted._",
            "{}",
            gr.update(value=1),
            PAGE_INFO_EMPTY,
        )
    try:
        result = delete_document_by_doc_id(doc_id)
    except Exception as exc:
        logger.exception(f"Document delete failed: {exc}")
        return (
            gr.update(),
            _banner_err("Delete failed", str(exc)),
            "_",
            json.dumps({"deleted": False, "error": str(exc)}, ensure_ascii=False, indent=2),
            gr.update(value=1),
            PAGE_INFO_EMPTY,
        )
    if not result.get("deleted"):
        return (
            gr.update(),
            _banner_err("Not found", str(result.get("reason", "unknown"))),
            "_",
            json.dumps(result, ensure_ascii=False, indent=2),
            gr.update(value=1),
            PAGE_INFO_EMPTY,
        )
    dd, _prev, md, raw, page_num, page_info = load_catalog_ui(keyword=keyword, page_size=page_size)
    return (
        dd,
        _banner_ok(
            "Document removed",
            f"doc_id {result['doc_id']} — deleted {result['vectors_removed']} vector(s) from Chroma.",
        ),
        md,
        raw,
        page_num,
        page_info,
    )


def _extract_upload(file_obj: Any) -> tuple[bytes, str]:
    """Extract file bytes and filename from Gradio File input."""
    if file_obj is None:
        raise ValueError("Please upload a file first.")

    if isinstance(file_obj, str):
        path = Path(file_obj)
        return path.read_bytes(), path.name

    if isinstance(file_obj, dict):
        if "path" in file_obj:
            path = Path(file_obj["path"])
            return path.read_bytes(), path.name
        if "name" in file_obj and "data" in file_obj:
            return file_obj["data"], Path(file_obj["name"]).name

    raise ValueError("Unsupported file payload from Gradio upload component.")


async def handle_upload(file_obj: Any) -> tuple[str, str, str]:
    """Upload document and index into vector store."""
    try:
        file_data, filename = _extract_upload(file_obj)
        result = await document_service.process_upload_async(
            file_data=file_data,
            filename=filename,
            metadata={"uploaded_from": "gradio", "timestamp": datetime.utcnow().isoformat()},
        )

        banner = _banner_ok(
            "Upload completed",
            f"doc_id {result['doc_id']} · {result['chunks']} chunks · "
            f"{len(result['document_ids'])} vectors · domain {result['domain']}",
        )
        detail = (
            f"- **doc_id:** {result['doc_id']}\n"
            f"- **File:** {result['filename']}\n"
            f"- **Domain:** {result['domain']}\n"
            f"- **Chunks:** {result['chunks']}\n"
            f"- **Vector ids:** {len(result['document_ids'])}"
        )
        raw = json.dumps(result, ensure_ascii=False, indent=2)
        return banner, detail, raw
    except Exception as exc:
        logger.exception(f"Upload failed in Gradio UI: {exc}")
        return _banner_err("Upload failed", str(exc)), "", "{}"


async def handle_query(
    question: str,
    include_sources: bool,
    enable_evaluation: bool,
) -> tuple[str, str, str, str, str]:
    """Run query and optionally include RAGAS evaluation.

    Returns aligned (banner_html, answer, metrics_html, sources_md, eval_json).
    On failure: banner shows error; answer empty; metrics show failure card; JSON includes ok:false.
    """
    question = (question or "").strip()
    if not question:
        err = "Please enter a question before running the query."
        return (
            _banner_err("Invalid input", err),
            "",
            _metrics_card_query_failed(err),
            "_No sources — fix the input above and try again._",
            json.dumps({"ok": False, "error": err}, ensure_ascii=False, indent=2),
        )

    rag_chain = RAGChain()
    t0 = time.perf_counter()

    try:
        if enable_evaluation:
            result = await rag_chain.aquery_with_evaluation(
                question=question,
                include_sources=include_sources,
            )
            answer = result["answer"]
            sources = result.get("sources", []) if include_sources else []
            evaluation = result.get("evaluation", {}) or {}
        elif include_sources:
            result = await rag_chain.aquery_with_sources(question)
            answer = result["answer"]
            sources = result.get("sources", [])
            evaluation = {}
        else:
            answer = await rag_chain.aquery(question)
            sources = []
            evaluation = {}

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        banner = _banner_ok(
            "Query completed",
            f"End-to-end time {elapsed_ms:.0f} ms (generation"
            f"{' + RAGAS' if enable_evaluation else ''}).",
        )
        card = _metrics_card(
            faithfulness=evaluation.get("faithfulness"),
            answer_relevancy=evaluation.get("answer_relevancy"),
            eval_time_ms=evaluation.get("evaluation_time_ms"),
            source_count=len(sources),
        )
        sources_md = _fmt_sources(sources) if include_sources else "_Sources were not requested for this run._"
        eval_payload = dict(evaluation) if evaluation else {}
        eval_payload["ok"] = True
        eval_payload["query_total_ms"] = round(elapsed_ms, 2)
        eval_json = json.dumps(eval_payload, ensure_ascii=False, indent=2)
        return banner, answer, card, sources_md, eval_json
    except Exception as exc:
        logger.exception(f"Query failed in Gradio UI: {exc}")
        msg = str(exc)
        return (
            _banner_err("Query failed", msg),
            "",
            _metrics_card_query_failed("RAG or evaluation did not complete. See the banner above."),
            "_No sources were returned because the query failed._",
            json.dumps({"ok": False, "error": msg}, ensure_ascii=False, indent=2),
        )


def load_collection_info() -> tuple[str, str, str]:
    """Load vector store collection information."""
    try:
        info = VectorStoreService().get_collection_info()
        summary = (
            "#### Collection\n\n"
            f"- **Name:** {info.get('name', '—')}\n"
            f"- **Status:** {info.get('status', '—')}\n"
            f"- **Vector count:** {info.get('documents_count', 0)}\n"
            f"- **Persist directory:** {info.get('persist_directory', '—')}"
        )
        banner = _banner_ok(
            "Stats loaded",
            f"{info.get('documents_count', 0)} vectors · collection {info.get('name', '—')}",
        )
        return banner, summary, json.dumps(info, ensure_ascii=False, indent=2)
    except Exception as exc:
        logger.exception(f"Failed loading collection info in Gradio UI: {exc}")
        return (
            _banner_err("Could not load collection", str(exc)),
            "",
            "{}",
        )


def handle_semantic_search(query: str, top_k: int) -> tuple[str, str, str]:
    """Search Chroma by semantic similarity (same pipeline as retrieval)."""
    query = (query or "").strip()
    if not query:
        return (
            _banner_err("Invalid input", "Enter a search query."),
            "_No results._",
            json.dumps({"ok": False, "error": "empty query"}, ensure_ascii=False, indent=2),
        )

    k = max(1, min(int(top_k or 4), 50))
    try:
        vs = VectorStoreService()
        pairs = vs.search_with_scores(query, k=k)
        lines = [f"**Query:** {query}  ·  **Top K:** {k}\n"]
        for i, (doc, score) in enumerate(pairs, start=1):
            meta = doc.metadata or {}
            src = meta.get("source", "unknown")
            dom = meta.get("domain", "—")
            preview = (doc.page_content or "").strip()[:1200]
            if len(doc.page_content or "") > 1200:
                preview += "\n…"
            lines.append(
                f"#### Result {i}  ·  score **{round(float(score), 6)}**\n"
                f"- **Source:** {src}  ·  **Domain:** {dom}\n\n"
                f"{preview}\n"
            )
        md = "\n---\n".join(lines)
        raw = json.dumps(
            {
                "ok": True,
                "hits": [
                    {
                        "score": float(s),
                        "metadata": d.metadata,
                        "content_preview": (d.page_content or "")[:2000],
                    }
                    for d, s in pairs
                ],
            },
            ensure_ascii=False,
            indent=2,
        )
        banner = _banner_ok("Search completed", f"{len(pairs)} hit(s) returned (top_k={k}).")
        return banner, md, raw
    except Exception as exc:
        logger.exception(f"Semantic search failed: {exc}")
        return (
            _banner_err("Search failed", str(exc)),
            "_Search did not complete._",
            json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False, indent=2),
        )


def handle_peek_chunks(limit: int, offset: int) -> tuple[str, str, str]:
    """List raw vectors stored in Chroma (paginated)."""
    try:
        data = VectorStoreService().peek_stored_chunks(limit=int(limit or 50), offset=int(offset or 0))
        err = data.get("error")
        if err:
            return (
                _banner_err("Could not read chunks", str(err)),
                "_No rows loaded._",
                json.dumps({"ok": False, **data}, ensure_ascii=False, indent=2),
            )

        total = data.get("total_count", 0)
        items = data.get("items") or []
        lim = data.get("limit", 0)
        off = data.get("offset", 0)

        header = (
            f"**Total vectors:** {total}  ·  **This page:** {len(items)} rows  ·  "
            f"**Offset:** {off}  ·  **Limit:** {lim}\n"
        )
        parts = [header]
        for i, it in enumerate(items, start=1):
            cid = it.get("id", "")
            meta = it.get("metadata") or {}
            src = meta.get("source", "—")
            dom = meta.get("domain", "—")
            body = (it.get("content") or "").strip()
            if len(body) > 1500:
                body = body[:1500] + "\n…"
            parts.append(
                f"##### Row {off + i}\n"
                f"- **Id:** {cid}\n"
                f"- **Source:** {src}  ·  **Domain:** {dom}\n\n"
                f"{body or '(empty)'}\n"
            )
        md = "\n---\n".join(parts) if parts else "_No rows returned._"
        payload = dict(data)
        payload["ok"] = True
        banner = _banner_ok("Page loaded", f"{len(items)} row(s) · total in DB: {total}.")
        return banner, md, json.dumps(payload, ensure_ascii=False, indent=2)
    except Exception as exc:
        logger.exception(f"peek_stored_chunks UI failed: {exc}")
        return (
            _banner_err("Browse failed", str(exc)),
            "_No rows loaded._",
            json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False, indent=2),
        )


def handle_chunk_by_id(chunk_id: str) -> tuple[str, str, str]:
    """Fetch a single chunk by ID from registry or Chroma."""
    chunk_id = (chunk_id or "").strip()
    if not chunk_id:
        return (
            _banner_err("Invalid input", "Paste a chunk id first."),
            "_Nothing to show._",
            json.dumps({"ok": False, "error": "empty id"}, ensure_ascii=False, indent=2),
        )

    try:
        chunk = VectorStoreService().get_chunk_info(chunk_id)
        if not chunk:
            return (
                _banner_err("Not found", f"No vector row for id: {chunk_id}"),
                "_Use Browse or upload logs to copy a valid id._",
                json.dumps({"ok": False, "error": "not found", "id": chunk_id}, ensure_ascii=False, indent=2),
            )
        meta = chunk.get("metadata") or {}
        body = (chunk.get("content") or "").strip()
        md = (
            f"**Id:** {chunk.get('id', chunk_id)}\n\n"
            f"- **Source:** {meta.get('source', '—')}\n"
            f"- **Domain:** {meta.get('domain', '—')}\n\n"
            f"{body or '(empty)'}\n"
        )
        out = dict(chunk)
        out["ok"] = True
        banner = _banner_ok("Chunk loaded", meta.get("source", "unknown source"))
        return banner, md, json.dumps(out, ensure_ascii=False, indent=2)
    except Exception as exc:
        logger.exception(f"get_chunk_info failed: {exc}")
        return (
            _banner_err("Lookup failed", str(exc)),
            "_Could not load chunk._",
            json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False, indent=2),
        )


def build_app() -> gr.Blocks:
    with gr.Blocks(title="RAG Q&A Studio") as demo:
        gr.HTML(
            '<div class="app-hero">'
            '<div class="app-title">RAG Q&A Studio</div>'
            '<div class="app-subtitle">Minimal workspace for ingestion, grounded answers, '
            "RAGAS scoring, and Chroma inspection.</div>"
            "</div>"
        )

        with gr.Tab("Ask & Evaluate"):
            with gr.Row():
                with gr.Column(scale=7):
                    question = gr.Textbox(
                        label="Question",
                        placeholder="Ask a question about your indexed documents…",
                        lines=4,
                    )
                with gr.Column(scale=3):
                    include_sources = gr.Checkbox(label="Include sources", value=True)
                    enable_evaluation = gr.Checkbox(label="Enable RAGAS evaluation", value=True)
                    ask_btn = gr.Button("Run Query", variant="primary")

            query_status = gr.HTML(value=BANNER_EMPTY, show_label=False)
            answer = gr.Textbox(
                label="Answer",
                lines=8,
                placeholder="The model answer appears here after a successful run.",
            )
            metrics = gr.HTML(value=_metrics_card(None, None, None, 0), label="Evaluation metrics")

            with gr.Accordion("Sources", open=True):
                sources_md = gr.Markdown("_Run a query to see retrieved passages._")

            with gr.Accordion("Raw evaluation JSON", open=False):
                eval_json = gr.Code(value="{}", language="json", label="Evaluation payload")

            ask_btn.click(
                fn=handle_query,
                inputs=[question, include_sources, enable_evaluation],
                outputs=[query_status, answer, metrics, sources_md, eval_json],
            )

        with gr.Tab("Upload"):
            gr.Markdown(
                f"Upload PDF, TXT, or CSV. Text is split into chunks and indexed into collection "
                f"**{settings.collection_name}** (Chroma, local persist)."
            )
            upload_file = gr.File(label="Document", file_count="single", type="filepath")
            upload_btn = gr.Button("Upload & index", variant="primary", elem_classes=["compact-btn"])
            upload_banner = gr.HTML(value=BANNER_EMPTY, show_label=False)
            upload_detail = gr.Markdown("_Choose a file and click **Upload & index**._")
            upload_json = gr.Code(value="{}", language="json", label="Raw result")

            upload_btn.click(
                fn=handle_upload,
                inputs=[upload_file],
                outputs=[upload_banner, upload_detail, upload_json],
            )

        with gr.Tab("Documents"):
            gr.Markdown(
                "Each successful upload receives a stable **doc_id** and ordered **vector** ids (one per chunk). "
                "Chunk text is loaded from the vector store for inspection."
            )
            with gr.Row():
                catalog_refresh = gr.Button("Refresh list", variant="primary", elem_classes=["compact-btn"])
                catalog_delete = gr.Button("Delete selected", variant="secondary", elem_classes=["compact-btn"])
            catalog_banner = gr.HTML(value=BANNER_EMPTY, show_label=False)
            doc_pick = gr.Dropdown(
                label="Indexed document",
                choices=[],
                value=None,
            )
            with gr.Column(elem_classes=["doc-toolbar"]):
                with gr.Row(elem_classes=["doc-toolbar-row", "doc-toolbar-align"]):
                    with gr.Column(scale=4, elem_classes=["doc-toolbar-cell-keyword"]):
                        keyword_input = gr.Textbox(
                            label="Highlight keyword",
                            placeholder="Enter a keyword to highlight in chunk content...",
                        )
                    with gr.Column(scale=1, elem_classes=["doc-toolbar-cell-pagesize"]):
                        page_size_input = gr.Number(
                            label="Page size",
                            value=10,
                            minimum=1,
                            maximum=100,
                            step=1,
                        )
                    with gr.Column(scale=1, elem_classes=["doc-toolbar-cell-page"]):
                        page_input = gr.Number(label="Page", value=1, minimum=1, step=1)
                with gr.Row(elem_classes=["doc-toolbar-row", "doc-toolbar-align"]):
                    with gr.Column(scale=4, elem_classes=["doc-toolbar-cell-left"]):
                        with gr.Row(elem_classes=["doc-toolbar-subrow"]):
                            prev_page_btn = gr.Button(
                                "Prev page",
                                variant="secondary",
                                elem_classes=["compact-btn"],
                            )
                            next_page_btn = gr.Button(
                                "Next page",
                                variant="secondary",
                                elem_classes=["compact-btn"],
                            )
                    with gr.Column(scale=1, elem_classes=["doc-toolbar-cell-mid"]):
                        page_info = gr.HTML(PAGE_INFO_EMPTY, elem_classes=["doc-page-status-wrap"])
                    with gr.Column(scale=1, elem_classes=["doc-toolbar-cell-apply"]):
                        apply_filter_btn = gr.Button(
                            "Apply",
                            variant="secondary",
                            elem_classes=["compact-btn"],
                        )
            chunks_md = gr.HTML('<div class="doc-view">Click "Refresh list" to load the catalog.</div>')
            chunks_json = gr.Code(value="{}", language="json", label="Raw payload")
            catalog_refresh.click(
                fn=load_catalog_ui,
                inputs=[keyword_input, page_size_input],
                outputs=[doc_pick, catalog_banner, chunks_md, chunks_json, page_input, page_info],
            )
            doc_pick.change(
                fn=on_catalog_select,
                inputs=[doc_pick, keyword_input, page_input, page_size_input],
                outputs=[chunks_md, chunks_json, page_input, page_info],
            )
            apply_filter_btn.click(
                fn=on_catalog_select,
                inputs=[doc_pick, keyword_input, page_input, page_size_input],
                outputs=[chunks_md, chunks_json, page_input, page_info],
            )
            prev_page_btn.click(
                fn=doc_prev_page,
                inputs=[doc_pick, keyword_input, page_input, page_size_input],
                outputs=[chunks_md, chunks_json, page_input, page_info],
            )
            next_page_btn.click(
                fn=doc_next_page,
                inputs=[doc_pick, keyword_input, page_input, page_size_input],
                outputs=[chunks_md, chunks_json, page_input, page_info],
            )
            catalog_delete.click(
                fn=delete_selected_document,
                inputs=[doc_pick, keyword_input, page_size_input],
                outputs=[doc_pick, catalog_banner, chunks_md, chunks_json, page_input, page_info],
            )

        with gr.Tab("Vector store"):
            gr.Markdown(
                "Browse what is already in Chroma: collection stats, similarity search, "
                "paged raw chunks, and fetch by vector id."
            )

            with gr.Accordion("Collection overview", open=True):
                with gr.Row():
                    refresh_col_btn = gr.Button("Refresh stats", variant="primary", elem_classes=["compact-btn"])
                collection_banner = gr.HTML(value=BANNER_EMPTY, show_label=False)
                collection_summary = gr.Markdown("_Click **Refresh stats** to load._")
                collection_json = gr.Code(value="{}", language="json", label="Raw collection info")
                refresh_col_btn.click(
                    fn=load_collection_info,
                    inputs=[],
                    outputs=[collection_banner, collection_summary, collection_json],
                )

            with gr.Accordion("Semantic search (similarity)", open=True):
                with gr.Row():
                    search_q = gr.Textbox(label="Search query", placeholder="Keywords or a short question…", scale=4)
                    search_k = gr.Number(label="Top K", value=settings.retrieval_k, minimum=1, maximum=50, step=1)
                search_btn = gr.Button("Search vectors", variant="primary", elem_classes=["compact-btn"])
                search_banner = gr.HTML(value=BANNER_EMPTY, show_label=False)
                search_md = gr.Markdown("_Results appear here._")
                search_json = gr.Code(value="{}", language="json", label="Raw hits")
                search_btn.click(
                    fn=handle_semantic_search,
                    inputs=[search_q, search_k],
                    outputs=[search_banner, search_md, search_json],
                )

            with gr.Accordion("Browse stored chunks (paginated)", open=False):
                with gr.Row():
                    peek_limit = gr.Number(label="Limit", value=20, minimum=1, maximum=200, step=1)
                    peek_offset = gr.Number(label="Offset", value=0, minimum=0, step=1)
                peek_btn = gr.Button("Load chunk window", variant="secondary", elem_classes=["compact-btn"])
                peek_banner = gr.HTML(value=BANNER_EMPTY, show_label=False)
                peek_md = gr.Markdown("_Load a window from Chroma._")
                peek_json = gr.Code(value="{}", language="json", label="Raw peek payload")
                peek_btn.click(
                    fn=handle_peek_chunks,
                    inputs=[peek_limit, peek_offset],
                    outputs=[peek_banner, peek_md, peek_json],
                )

            with gr.Accordion("Get chunk by ID", open=False):
                chunk_id_in = gr.Textbox(label="Chunk ID (UUID)", placeholder="Paste a vector id…")
                chunk_btn = gr.Button("Fetch chunk", variant="secondary", elem_classes=["compact-btn"])
                chunk_banner = gr.HTML(value=BANNER_EMPTY, show_label=False)
                chunk_md = gr.Markdown("_Enter an id from browse or upload logs._")
                chunk_json = gr.Code(value="{}", language="json", label="Raw chunk")
                chunk_btn.click(
                    fn=handle_chunk_by_id,
                    inputs=[chunk_id_in],
                    outputs=[chunk_banner, chunk_md, chunk_json],
                )

        gr.HTML(
            '<div class="footer-note">Tip: If evaluation scores are N/A, check retrieval quality and evaluator models. '
            "Use **Vector store → Semantic search** to verify what Chroma returns for your question.</div>"
        )

        demo.load(
            fn=load_catalog_ui,
            inputs=[keyword_input, page_size_input],
            outputs=[doc_pick, catalog_banner, chunks_md, chunks_json, page_input, page_info],
        )

    return demo


def main() -> None:
    demo = build_app()
    demo.queue(default_concurrency_limit=8).launch(
        server_name=settings.api_host,
        server_port=7860,
        share=False,
        theme=_gradio_theme(),
        css=APP_CSS,
    )


if __name__ == "__main__":
    if hasattr(asyncio, "WindowsSelectorEventLoopPolicy"):
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    main()
