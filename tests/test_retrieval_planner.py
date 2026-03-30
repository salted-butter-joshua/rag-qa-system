"""Tests for strategy-aware retrieval planning."""

from unittest.mock import MagicMock

from langchain_core.documents import Document

from src.core.rag_chain import RAGChain


def _mk_doc(text: str, **meta) -> Document:
    return Document(page_content=text, metadata=meta)


class TestRetrievalPlanner:
    def test_build_plan_table_lookup(self):
        chain = RAGChain(vector_store_service=MagicMock())
        plan = chain._build_retrieval_plan("请在表格中统计字段数量")
        names = [s.name for s in plan.stages]
        assert "table" in names
        assert plan.reason == "table_lookup"

    def test_fuse_results_deduplicates(self):
        chain = RAGChain(vector_store_service=MagicMock())
        d1 = _mk_doc(
            "same text",
            doc_id="a",
            hierarchy_path="A>B",
            chunk_strategy="hierarchical",
            chunk_level="bottom",
        )
        d2 = _mk_doc(
            "same text",
            doc_id="a",
            hierarchy_path="A>B",
            chunk_strategy="semantic",
            chunk_level="bottom",
        )
        fused = chain._fuse_results(
            staged=[[(d1, 0.2)], [(d2, 0.25)]],
            top_k=5,
        )
        assert len(fused) == 1
        assert fused[0].page_content == "same text"

    def test_pack_context_docs_dedup_and_quota(self):
        chain = RAGChain(vector_store_service=MagicMock())
        fake_emb = MagicMock()
        # close vectors for top/sub duplicate pair, distinct for bottom
        fake_emb.embed_documents.return_value = [
            [1.0, 0.0],   # top
            [0.98, 0.02], # sub (near-dup)
            [0.0, 1.0],   # bottom
        ]
        chain._embeddings = fake_emb
        docs = [
            _mk_doc("Section summary text", doc_id="d1", chunk_level="top", chunk_strategy="hierarchical"),
            _mk_doc("Section summary text with small edits", doc_id="d1", chunk_level="sub", chunk_strategy="hierarchical"),
            _mk_doc("Atomic factual sentence.", doc_id="d1", chunk_level="bottom", chunk_strategy="hierarchical"),
        ]
        packed = chain._pack_context_docs("请给出具体条款细节", docs)
        # should keep bottom and suppress one near-duplicate summary
        assert any((d.metadata or {}).get("chunk_level") == "bottom" for d in packed)
        assert len(packed) <= 2

