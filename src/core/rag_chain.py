"""RAG chain module using strategy-aware retrieval planning."""

import hashlib
from dataclasses import dataclass
from math import sqrt
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_ollama import ChatOllama

from src.config import get_settings
from src.core.embeddings import get_embeddings
from src.core.vector_store import VectorStoreService
from src.utils.logger import get_logger

logger = get_logger(__name__)
settings = get_settings()


# RAG Prompt Template
RAG_PROMPT_TEMPLATE = """You are a helpful assistant. Answer the question based on the provided context.

If you cannot answer the question based on the context, say "I don't have enough information to answer that question."

Do not make up information. Only use the context provided.

Context:
{context}

Question: {question}

Answer:"""


def format_docs(docs: list[Document]) -> str:
    """Format documents into a single context string.

    Args:
        docs: List of Document objects

    Returns:
        Formatted context string
    """
    return "\n\n---\n\n".join(doc.page_content for doc in docs)


@dataclass(frozen=True)
class RetrievalStage:
    name: str
    k: int
    where: dict


@dataclass(frozen=True)
class RetrievalPlan:
    stages: tuple[RetrievalStage, ...]
    reason: str


class RAGChain:
    """RAG chain for question answering."""

    def __init__(self, vector_store_service: VectorStoreService | None = None):
        """Initialize RAG chain.

        Args:
            vector_store_service: Optional VectorStoreService instance
        """
        self.vector_store = vector_store_service or VectorStoreService()
        self.retriever = self.vector_store.get_retriever()
        self._embeddings = None

        # Initialize evaluator (lazy load)
        self._evaluator = None

        # Initialize LLM
        self.llm = ChatOllama(
            model=settings.llm_model,
            temperature=settings.llm_temperature,
            base_url=settings.llm_ollama_base_url,
            reasoning=False
        )

        # Create prompt template
        self.prompt = ChatPromptTemplate.from_template(RAG_PROMPT_TEMPLATE)

        # Build LCEL chain
        self.chain = (
            {
                "context": self.retriever | format_docs,
                "question": RunnablePassthrough(),
            }
            | self.prompt
            | self.llm
            | StrOutputParser()
        )

        logger.info(
            f"RAGChain initialized with model={settings.llm_model}, "
            f"retrieval_k={settings.retrieval_k}"
        )

    @staticmethod
    def _meta_str(meta: dict, key: str, default: str = "") -> str:
        v = (meta or {}).get(key, default)
        return "" if v is None else str(v)

    @staticmethod
    def _dedup_key(doc: Document) -> str:
        meta = doc.metadata or {}
        doc_id = str(meta.get("doc_id", ""))
        path = str(meta.get("hierarchy_path", ""))
        text = (doc.page_content or "").strip()
        h = hashlib.sha1(text.encode("utf-8")).hexdigest()[:16]
        return f"{doc_id}|{path}|{h}"

    @staticmethod
    def _normalized_text(text: str) -> str:
        return " ".join((text or "").replace("\n", " ").split()).strip().lower()

    def _containment_ratio(self, a: str, b: str) -> float:
        """Approximate containment: min(len(intersection-like substr))/min_len."""
        aa = self._normalized_text(a)
        bb = self._normalized_text(b)
        if not aa or not bb:
            return 0.0
        small, large = (aa, bb) if len(aa) <= len(bb) else (bb, aa)
        if small in large:
            return 1.0
        # token overlap fallback
        ts = set(small.split())
        tl = set(large.split())
        if not ts:
            return 0.0
        return len(ts & tl) / max(1, len(ts))

    @staticmethod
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
        return float(dot / (sqrt(na) * sqrt(nb)))

    def _analyze_query(self, question: str) -> str:
        q = (question or "").strip().lower()
        # Table/field lookup intent
        if any(k in q for k in ["表", "table", "字段", "列", "行", "统计", "sum", "count", "平均"]):
            return "table_lookup"
        # Summarization intent
        if any(k in q for k in ["总结", "概述", "overview", "summar", "整体", "全局"]):
            return "summary"
        # Factual/detail intent
        if any(k in q for k in ["条款", "第", "细节", "具体", "why", "how", "是什么", "目的"]):
            return "fact_detail"
        return "general"

    def _build_retrieval_plan(self, question: str) -> RetrievalPlan:
        if not settings.retrieval_enable_planner:
            return RetrievalPlan(
                stages=(RetrievalStage(name="default", k=settings.retrieval_k, where={"kb_id": settings.kb_id}),),
                reason="planner_disabled",
            )

        intent = self._analyze_query(question)
        s1 = max(1, int(settings.retrieval_stage1_k))
        s2 = max(s1, int(settings.retrieval_stage2_k))

        if intent == "table_lookup":
            return RetrievalPlan(
                stages=(
                    RetrievalStage("table", s2, {"kb_id": settings.kb_id, "chunk_strategy": "table"}),
                    RetrievalStage("fallback_bottom", s1, {"kb_id": settings.kb_id, "chunk_level": "bottom"}),
                ),
                reason="table_lookup",
            )

        if intent == "summary":
            return RetrievalPlan(
                stages=(
                    RetrievalStage("top_summary", s1, {"kb_id": settings.kb_id, "chunk_level": "top"}),
                    RetrievalStage("large_recursive", s2, {"kb_id": settings.kb_id, "chunk_level": "large"}),
                    RetrievalStage("semantic", s1, {"kb_id": settings.kb_id, "chunk_strategy": "semantic"}),
                ),
                reason="summary",
            )

        if intent == "fact_detail":
            return RetrievalPlan(
                stages=(
                    RetrievalStage("sub_coarse", s1, {"kb_id": settings.kb_id, "chunk_level": "sub"}),
                    RetrievalStage("bottom_fine", s2, {"kb_id": settings.kb_id, "chunk_level": "bottom"}),
                    RetrievalStage("small_recursive", s1, {"kb_id": settings.kb_id, "chunk_level": "small"}),
                ),
                reason="fact_detail",
            )

        return RetrievalPlan(
            stages=(
                RetrievalStage("sub", s1, {"kb_id": settings.kb_id, "chunk_level": "sub"}),
                RetrievalStage("bottom", s2, {"kb_id": settings.kb_id, "chunk_level": "bottom"}),
                RetrievalStage("semantic", s1, {"kb_id": settings.kb_id, "chunk_strategy": "semantic"}),
            ),
            reason="general",
        )

    def _strategy_weight(self, meta: dict) -> float:
        s = self._meta_str(meta, "chunk_strategy", "hierarchical")
        return {
            "hierarchical": settings.retrieval_strategy_weight_hierarchical,
            "semantic": settings.retrieval_strategy_weight_semantic,
            "recursive": settings.retrieval_strategy_weight_recursive,
            "table": settings.retrieval_strategy_weight_table,
            "document": settings.retrieval_strategy_weight_document,
        }.get(s, 1.0)

    def _level_weight(self, meta: dict) -> float:
        lvl = self._meta_str(meta, "chunk_level", "")
        return {
            "top": settings.retrieval_level_weight_top,
            "sub": settings.retrieval_level_weight_sub,
            "bottom": settings.retrieval_level_weight_bottom,
            "large": settings.retrieval_level_weight_large,
            "medium": settings.retrieval_level_weight_medium,
            "small": settings.retrieval_level_weight_small,
        }.get(lvl, 1.0)

    def _fuse_results(self, staged: list[list[tuple[Document, float]]], top_k: int) -> list[Document]:
        scored: dict[str, tuple[Document, float]] = {}
        for stage_ranked in staged:
            for rank, (doc, raw_score) in enumerate(stage_ranked, start=1):
                meta = doc.metadata or {}
                # Chroma distance-like score: lower may be better on some backends.
                # We map to similarity-ish with inverse transform.
                base = 1.0 / (1.0 + float(raw_score))
                weighted = base * self._strategy_weight(meta) * self._level_weight(meta)
                # tiny rank prior to stabilize ties
                weighted += 1e-6 * max(1, (1000 - rank))
                key = self._dedup_key(doc)
                prev = scored.get(key)
                if prev is None or weighted > prev[1]:
                    scored[key] = (doc, weighted)

        docs = [x[0] for x in sorted(scored.values(), key=lambda p: p[1], reverse=True)]
        return docs[:top_k]

    def _dedup_retrieval_candidates(self, docs: list[Document]) -> list[Document]:
        """Lightweight dedup right after retrieval fusion."""
        if not settings.retrieval_dedup_enable:
            return docs
        kept: list[Document] = []
        seen_keys: set[str] = set()
        for d in docs:
            key = self._dedup_key(d)
            if key in seen_keys:
                continue
            # containment suppression against already kept docs in same doc_id
            meta = d.metadata or {}
            doc_id = str(meta.get("doc_id", ""))
            text = d.page_content or ""
            skip = False
            for ex in kept:
                em = ex.metadata or {}
                if str(em.get("doc_id", "")) != doc_id:
                    continue
                ratio = self._containment_ratio(text, ex.page_content or "")
                if ratio >= float(settings.retrieval_containment_threshold):
                    # Prefer finer-grained levels when overlap is high.
                    lvl_new = self._meta_str(meta, "chunk_level", "")
                    lvl_old = self._meta_str(em, "chunk_level", "")
                    pref = {"bottom": 5, "small": 4, "sub": 3, "medium": 2, "top": 1, "large": 0}
                    if pref.get(lvl_new, 0) <= pref.get(lvl_old, 0):
                        skip = True
                        break
            if skip:
                continue
            kept.append(d)
            seen_keys.add(key)
        return kept

    def _pack_context_docs(self, question: str, docs: list[Document]) -> list[Document]:
        """Strict dedup and budget packing before prompt."""
        if not docs:
            return docs
        intent = self._analyze_query(question)

        # Dynamic level quotas by intent.
        quota_top = int(settings.prompt_quota_top)
        quota_sub = int(settings.prompt_quota_sub)
        quota_bottom = int(settings.prompt_quota_bottom)
        if intent == "summary":
            quota_top, quota_sub, quota_bottom = 2, 3, 3
        elif intent == "table_lookup":
            quota_top, quota_sub, quota_bottom = 0, 1, 4
        elif intent == "fact_detail":
            quota_top, quota_sub, quota_bottom = 0, 2, 6

        max_docs = max(1, int(settings.prompt_max_docs))
        max_chars = max(1000, int(settings.prompt_budget_chars))

        # Enforce quota by level first (fallback bucket for others).
        buckets: dict[str, list[Document]] = {"top": [], "sub": [], "bottom": [], "other": []}
        for d in docs:
            lvl = self._meta_str(d.metadata or {}, "chunk_level", "")
            if lvl in {"top", "sub", "bottom"}:
                buckets[lvl].append(d)
            else:
                buckets["other"].append(d)

        staged: list[Document] = (
            buckets["bottom"][:quota_bottom]
            + buckets["sub"][:quota_sub]
            + buckets["top"][:quota_top]
            + buckets["other"]
        )

        # Semantic dedup on staged docs (small candidate set).
        texts = [self._normalized_text(d.page_content or "") for d in staged if (d.page_content or "").strip()]
        embeddings = self.embeddings.embed_documents(texts) if texts else []
        packed: list[Document] = []
        packed_vecs: list[list[float]] = []
        char_budget = 0
        idx = 0
        for d in staged:
            text = self._normalized_text(d.page_content or "")
            if not text:
                continue
            vec = embeddings[idx] if idx < len(embeddings) else []
            idx += 1

            # Strict pre-prompt dedup: containment + semantic near duplicate.
            dup = False
            for j, ex in enumerate(packed):
                if self._containment_ratio(text, ex.page_content or "") >= 0.9:
                    dup = True
                    break
                if j < len(packed_vecs) and vec:
                    if self._cosine(vec, packed_vecs[j]) >= float(settings.prompt_semantic_dedup_threshold):
                        dup = True
                        break
            if dup:
                continue

            next_chars = len(d.page_content or "")
            if len(packed) >= max_docs or (char_budget + next_chars) > max_chars:
                continue
            packed.append(d)
            packed_vecs.append(vec)
            char_budget += next_chars

        return packed

    def _retrieve_docs(self, question: str, *, k: int | None = None) -> list[Document]:
        plan = self._build_retrieval_plan(question)
        logger.debug(f"Retrieval plan reason={plan.reason}, stages={[(s.name, s.k, s.where) for s in plan.stages]}")
        staged: list[list[tuple[Document, float]]] = []
        for stage in plan.stages:
            hits = self.vector_store.search_with_scores_filtered(
                question,
                k=stage.k,
                where=stage.where,
            )
            staged.append(hits)
        final_k = k or settings.retrieval_k
        fused_docs = self._fuse_results(staged, top_k=max(final_k * 3, final_k))
        dedup_docs = self._dedup_retrieval_candidates(fused_docs)
        packed_docs = self._pack_context_docs(question, dedup_docs)
        logger.debug(
            f"Retrieval pipeline docs: fused={len(fused_docs)} dedup={len(dedup_docs)} packed={len(packed_docs)}"
        )
        return packed_docs[:final_k]

    @property
    def evaluator(self):
        """Get or create RAGAS evaluator instance."""
        if self._evaluator is None:
            from src.core.ragas_evaluator import RAGASEvaluator

            self._evaluator = RAGASEvaluator()
        return self._evaluator

    @property
    def embeddings(self):
        if self._embeddings is None:
            self._embeddings = get_embeddings()
        return self._embeddings

    def query(self, question: str) -> str:
        """Execute a RAG query.

        Args:
            question: User question

        Returns:
            Generated answer
        """
        logger.info(f"Processing query: {question[:100]}...")

        try:
            docs = self._retrieve_docs(question, k=settings.retrieval_k)
            context = format_docs(docs)
            answer = (
                self.prompt
                | self.llm
                | StrOutputParser()
            ).invoke({"context": context, "question": question})
            logger.info("Query processed successfully")
            return answer
        except Exception as e:
            logger.error(f"Error processing query: {e}")
            raise

    def query_with_sources(self, question: str) -> dict:
        """Execute a RAG query and return sources.

        Args:
            question: User question

        Returns:
            Dictionary with answer and source documents
        """
        logger.info(f"Processing query with sources: {question[:100]}...")

        try:
            source_docs = self._retrieve_docs(question, k=settings.retrieval_k)
            context = format_docs(source_docs)
            answer = (
                self.prompt
                | self.llm
                | StrOutputParser()
            ).invoke({"context": context, "question": question})

            # Format sources
            sources = [
                {
                    "content": (
                        doc.page_content[:500] + "..."
                        if len(doc.page_content) > 500
                        else doc.page_content
                    ),
                    "metadata": doc.metadata,
                }
                for doc in source_docs
            ]

            logger.info(f"Query processed with {len(sources)} sources")

            return {
                "answer": answer,
                "sources": sources,
            }
        except Exception as e:
            logger.error(f"Error processing query with sources: {e}")
            raise

    async def aquery(self, question: str) -> str:
        """Execute an async RAG query.

        Args:
            question: User question

        Returns:
            Generated answer
        """
        logger.info(f"Processing async query: {question[:100]}...")

        try:
            docs = self._retrieve_docs(question, k=settings.retrieval_k)
            context = format_docs(docs)
            chain = self.prompt | self.llm | StrOutputParser()
            answer = await chain.ainvoke({"context": context, "question": question})
            logger.info("Async query processed successfully")
            return answer
        except Exception as e:
            logger.error(f"Error processing async query: {e}")
            raise

    async def aquery_with_sources(self, question: str) -> dict:
        """Execute an async RAG query and return sources.

        Args:
            question: User question

        Returns:
            Dictionary with answer and source documents
        """
        logger.info(f"Processing async query with sources: {question[:100]}...")

        try:
            source_docs = self._retrieve_docs(question, k=settings.retrieval_k)
            context = format_docs(source_docs)
            chain = self.prompt | self.llm | StrOutputParser()
            answer = await chain.ainvoke({"context": context, "question": question})

            # Format sources
            sources = [
                {
                    "content": (
                        doc.page_content[:500] + "..."
                        if len(doc.page_content) > 500
                        else doc.page_content
                    ),
                    "metadata": doc.metadata,
                }
                for doc in source_docs
            ]

            logger.info(f"Async query processed with {len(sources)} sources")

            return {
                "answer": answer,
                "sources": sources,
            }
        except Exception as e:
            logger.error(f"Error processing async query with sources: {e}")
            raise

    async def aquery_with_evaluation(self, question: str, include_sources: bool = True) -> dict:
        """Execute async RAG query with RAGAS evaluation.

        Args:
            question: User question
            include_sources: Whether to include sources in response

        Returns:
            Dictionary with answer, sources, and evaluation scores
        """
        logger.info(f"Processing query with evaluation: {question[:100]}...")

        try:
            # Get answer and sources
            result = await self.aquery_with_sources(question)
            answer = result["answer"]
            sources = result["sources"]

            # Prepare contexts for evaluation
            contexts = [source["content"] for source in sources]

            # Run evaluation with error handling
            try:
                evaluation = await self.evaluator.aevaluate(
                    question=question, answer=answer, contexts=contexts
                )
                logger.info(
                    f"Evaluation completed - "
                    f"faithfulness={evaluation.get('faithfulness', 'N/A')}, "
                    f"answer_relevancy={evaluation.get('answer_relevancy', 'N/A')}"
                )
            except Exception as e:
                logger.warning(f"Evaluation failed: {e}", exc_info=True)
                evaluation = {
                    "faithfulness": None,
                    "answer_relevancy": None,
                    "evaluation_time_ms": None,
                    "error": str(e),
                }

            return {"answer": answer, "sources": sources, "evaluation": evaluation}

        except Exception as e:
            logger.error(f"Error in query with evaluation: {e}")
            raise

    def stream(self, question: str):
        """Stream RAG response.

        Args:
            question: User question

        Yields:
            Response chunks
        """
        logger.info(f"Streaming query: {question[:100]}...")

        try:
            docs = self._retrieve_docs(question, k=settings.retrieval_k)
            context = format_docs(docs)
            chain = self.prompt | self.llm | StrOutputParser()
            for chunk in chain.stream({"context": context, "question": question}):
                yield chunk
        except Exception as e:
            logger.error(f"Error streaming query: {e}")
            raise
