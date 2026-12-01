"""Unit tests for HybridRetriever weighted RRF fusion."""

import sys
from pathlib import Path

from langchain_community.retrievers import BM25Retriever
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever

ROOT: Path = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.core.rag import HybridRetriever


class _StubRetriever(BaseRetriever):
    """Deterministic stub retriever returning fixed documents."""

    docs: list[Document]

    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: CallbackManagerForRetrieverRun,
    ) -> list[Document]:
        return self.docs


def test_hybrid_retriever_alpha_weighting() -> None:
    """Higher alpha favors dense results; lower alpha favors sparse BM25 results."""
    doc_dense = Document(id="d1", page_content="semantic vector match")
    doc_sparse = Document(id="s1", page_content="exact keyword match")
    doc_other = Document(id="o1", page_content="unrelated filler document")

    dense = _StubRetriever(docs=[doc_dense])
    bm25 = BM25Retriever.from_documents([doc_dense, doc_sparse, doc_other], k=2)

    dense_heavy = HybridRetriever(dense_retriever=dense, bm25_retriever=bm25, k=2, alpha=0.9, rrf_k=60)
    results_dense = dense_heavy.invoke("exact keyword")
    assert results_dense[0].id == "d1"

    sparse_heavy = HybridRetriever(dense_retriever=dense, bm25_retriever=bm25, k=2, alpha=0.1, rrf_k=60)
    results_sparse = sparse_heavy.invoke("exact keyword")
    assert results_sparse[0].id == "s1"


def test_hybrid_retriever_empty_bm25_fallback() -> None:
    """HybridRetriever falls back cleanly to dense results when bm25_retriever is None."""
    doc_dense = Document(id="d1", page_content="only dense")
    dense = _StubRetriever(docs=[doc_dense])

    retriever = HybridRetriever(dense_retriever=dense, bm25_retriever=None, k=2, alpha=0.5, rrf_k=60)
    results = retriever.invoke("query")
    assert [d.id for d in results] == ["d1"]


def test_hybrid_retriever_respects_k_limit() -> None:
    """HybridRetriever returns at most k fused documents."""
    docs = [Document(id=f"doc-{i}", page_content=f"content {i}") for i in range(5)]
    dense = _StubRetriever(docs=docs)
    bm25 = BM25Retriever.from_documents(docs, k=5)

    retriever = HybridRetriever(dense_retriever=dense, bm25_retriever=bm25, k=3, alpha=0.5, rrf_k=60)
    results = retriever.invoke("content")
    assert len(results) == 3
