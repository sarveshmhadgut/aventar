"""
test_app.py: Comprehensive unit tests for the FastAPI web application and REST API endpoints.
"""

import sys
import threading
from collections.abc import Generator
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient
from langchain_core.documents import Document

ROOT: Path = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.app import (
    CancellationCallbackHandler,
    DocumentChunkModel,
    app,
    invalidate_pipeline_caches,
    serialize_doc,
)
from src.core.nodes import rag_query_rewriting_node
from src.exception import WorkflowCancelledError

client: TestClient = TestClient(app)


@pytest.fixture(autouse=True)
def reset_api_caches() -> Generator[None]:
    """Ensure API and pipeline caches are cleared before and after each test."""
    invalidate_pipeline_caches()
    yield
    invalidate_pipeline_caches()


def test_health_endpoint() -> None:
    """Test health check endpoint returns 200 and operational telemetry."""
    response = client.get("/health")
    assert response.status_code == 200
    data: dict[str, Any] = response.json()
    assert data.get("status") == "operational"
    assert data.get("unit") == "CRAG-01"
    assert data.get("pipeline") == "LANGGRAPH-V1"
    assert data.get("vector_store") == "ChromaDB"


def test_index_endpoint() -> None:
    """Test root HTML endpoint renders index template with standard semantics and security headers."""
    response = client.get("/")
    assert response.status_code == 200
    assert "Content-Security-Policy" in response.headers
    assert response.headers.get("X-Content-Type-Options") == "nosniff"
    assert response.headers.get("X-Frame-Options") == "DENY"
    assert response.headers.get("Referrer-Policy") == "strict-origin-when-cross-origin"
    assert "Aventar" in response.text
    assert "Corrective RAG" in response.text
    assert "hit-threshold-slider" in response.text
    assert "miss-threshold-slider" in response.text
    assert 'id="llm-model-select"' in response.text
    assert 'id="chunk-size-input"' in response.text
    assert 'id="chunk-overlap-input"' in response.text
    assert 'id="retrieval-k-slider"' in response.text
    assert 'id="ingest-panel"' in response.text
    assert 'id="specs-panel"' not in response.text
    assert "Engine Specs" not in response.text
    assert 'class="meta-info"' in response.text
    assert 'id="header-model-val"' in response.text
    assert "LLM MODEL:" in response.text
    assert "VECTOR DB:" in response.text
    assert "ChromaDB" in response.text
    assert "WEB TOOL:" in response.text
    assert "DuckDuckGo" in response.text
    assert 'id="reset-params-btn"' in response.text
    assert (
        response.text.index('id="llm-model-select"')
        < response.text.index('id="hit-threshold-slider"')
        < response.text.index('id="miss-threshold-slider"')
        < response.text.index('id="retrieval-k-slider"')
        < response.text.index('id="chunk-size-input"')
        < response.text.index('id="chunk-overlap-input"')
        < response.text.index('id="reset-params-btn"')
        < response.text.index('id="ingest-panel"')
    )
    assert 'id="stepper-node-text"' not in response.text
    assert 'class="col-inspect"' not in response.text
    assert 'id="chunk-modal-backdrop"' not in response.text
    assert 'id="copy-response-btn"' not in response.text
    assert 'class="copy-btn copy-context-btn"' not in response.text
    assert 'class="glyph-icon' in response.text
    assert 'class="composer-dock"' in response.text
    assert 'class="chat-composer"' in response.text
    assert 'aria-describedby="hit-tooltip"' in response.text
    assert 'aria-describedby="miss-tooltip"' in response.text
    assert 'class="glyph-icon glyph-heading"' in response.text
    assert '<label for="query-input"' in response.text
    assert '<div id="system-confirm-popover"' in response.text
    assert 'popover="auto"' in response.text
    assert '<th scope="col"' in response.text
    assert 'hidden="until-found"' in response.text
    assert 'integrity="sha384-' in response.text
    assert "⏱" not in response.text
    assert "&#128196;" not in response.text
    assert 'id="toggle-all-btn"' in response.text
    assert "Collapse All" in response.text
    assert 'id="res-badge-route"' in response.text
    assert 'id="res-badge-cache"' in response.text
    assert 'id="res-badge-latency"' in response.text
    assert 'id="expand-all-btn"' not in response.text
    assert 'id="collapse-all-btn"' not in response.text
    assert (
        response.text.index('class="metrics-grid"')
        < response.text.index('id="section-response"')
        < response.text.index('id="toggle-all-btn"')
        < response.text.index('id="res-badge-latency"')
        < response.text.index('id="query-input"')
    )


def test_serialize_doc_with_document() -> None:
    """Test serialize_doc correctly parses LangChain Document instance and extracts filename only."""
    doc = Document(
        page_content="Sample text on reinforcement learning.",
        metadata={"score": 8.5, "source": "/Users/user/documents/paper.pdf", "page": 4},
    )
    model: DocumentChunkModel = serialize_doc(doc)
    assert model.page_content == "Sample text on reinforcement learning."
    assert model.score == 8.5
    assert model.source == "paper.pdf"
    assert model.page == 4


def test_serialize_doc_with_dict() -> None:
    """Test serialize_doc handles dictionary input."""
    data = {
        "page_content": "Dictionary chunk content.",
        "metadata": {"custom": "value"},
        "score": 7.0,
        "source": "manual.md",
        "page": 1,
    }
    model: DocumentChunkModel = serialize_doc(data)
    assert model.page_content == "Dictionary chunk content."
    assert model.score == 7.0
    assert model.source == "manual.md"
    assert model.page == 1


def test_serialize_doc_with_raw_string() -> None:
    """Test serialize_doc handles string fallback."""
    raw_text = "Plain string passage"
    model: DocumentChunkModel = serialize_doc(raw_text)
    assert model.page_content == raw_text
    assert model.score is None
    assert model.metadata == {}


@patch("app.app.save_run_artifacts")
@patch("app.app.get_cached_workflow")
def test_query_api_success(mock_get_wf: MagicMock, mock_save_artifacts: MagicMock) -> None:
    """Test /api/query successfully invokes workflow and returns structured results."""
    mock_workflow = MagicMock()
    mock_get_wf.return_value = mock_workflow

    mock_doc = Document(
        page_content="RLHF aligns model behavior via preference feedback.",
        metadata={"score": 9.0, "source": "rlhf_overview.pdf", "page": 2},
    )

    mock_workflow.invoke.return_value = {
        "query": "How does RLHF work?",
        "rewritten_rag_query": "Reinforcement Learning Human Feedback mechanisms",
        "rag_context": "RLHF aligns model behavior via preference feedback.",
        "rewritten_query": "",
        "web_search_context": "",
        "refined_context": "RLHF aligns models using preference feedback.",
        "response": "RLHF trains a reward model based on human preference pairs.",
        "retrieved_documents": [mock_doc],
        "hit_documents": [mock_doc],
        "ambiguous_documents": [],
        "miss_documents": [],
    }

    payload = {
        "query": "How does RLHF work?",
        "model": "gemini-4-hydrogen",
        "hit_min_threshold": 7.5,
        "miss_max_threshold": 3.5,
        "use_existing_store": True,
    }

    response = client.post("/api/query", json=payload)
    assert response.status_code == 200

    data = response.json()
    assert data.get("query") == "How does RLHF work?"
    assert "RLHF trains a reward model" in data.get("response", "")
    assert len(data.get("hit_documents", [])) == 1
    assert data.get("hit_documents", [])[0]["score"] == 9.0
    assert data.get("run_id") is not None
    assert data.get("duration_seconds") >= 0.0

    mock_workflow.invoke.assert_called_once()
    mock_save_artifacts.assert_called_once()


def test_query_api_empty_query() -> None:
    """Test /api/query rejects empty query with HTTP 400."""
    response = client.post("/api/query", json={"query": "   "})
    assert response.status_code == 400
    assert "cannot be empty" in response.json().get("detail", "")


@patch("app.app.get_cached_workflow")
def test_query_api_internal_server_error(mock_get_wf: MagicMock) -> None:
    """Test /api/query returns 500 when workflow execution encounters a critical exception."""
    mock_workflow = MagicMock()
    mock_get_wf.return_value = mock_workflow
    mock_workflow.invoke.side_effect = RuntimeError("Mocked graph compilation failure")

    response = client.post("/api/query", json={"query": "Valid query triggers failure"})
    assert response.status_code == 500
    assert "CRAG Pipeline Error" in response.json().get("detail", "")


@patch("app.app.get_cached_rag_engine")
def test_list_documents_endpoint(mock_get_engine: MagicMock) -> None:
    """Test /api/documents returns indexed document inventory."""
    mock_engine = MagicMock()
    mock_get_engine.return_value = mock_engine
    mock_engine.get_indexed_sources.return_value = {"paper1.pdf", "paper2.pdf"}

    response = client.get("/api/documents")
    assert response.status_code == 200
    data = response.json()
    assert data.get("total_documents") == 2
    assert "paper1.pdf" in data.get("documents", [])
    assert "paper2.pdf" in data.get("documents", [])


@patch("app.app.get_cached_rag_engine")
def test_upload_document_success(mock_get_engine: MagicMock, tmp_path: Path) -> None:
    """Test /api/upload successfully saves file and indexes splits into vector store."""
    mock_engine = MagicMock()
    mock_get_engine.return_value = mock_engine
    mock_engine.ingest_single_document.return_value = 8
    mock_engine.get_indexed_sources.return_value = {"uploaded_guide.pdf"}

    pdf_content = b"%PDF-1.4 Mock PDF stream content"
    with patch("app.app.DOCUMENTS_DIRPATH", tmp_path):
        response = client.post(
            "/api/upload",
            files={"file": ("uploaded_guide.pdf", pdf_content, "application/pdf")},
        )
    assert response.status_code == 200
    data = response.json()
    assert data.get("filename") == "uploaded_guide.pdf"
    assert data.get("chunks_indexed") == 8
    assert "uploaded_guide.pdf" in data.get("documents", [])
    mock_engine.ingest_single_document.assert_called_once()


@patch("app.app.get_cached_rag_engine")
def test_upload_document_failure_rollback(mock_get_engine: MagicMock, tmp_path: Path) -> None:
    """Test /api/upload cleans up uploaded file if ingestion raises an error."""
    mock_engine = MagicMock()
    mock_get_engine.return_value = mock_engine
    mock_engine.ingest_single_document.side_effect = RuntimeError("Failed to parse")

    pdf_content = b"%PDF-1.4 Mock corrupted content"
    with patch("app.app.DOCUMENTS_DIRPATH", tmp_path):
        response = client.post(
            "/api/upload",
            files={"file": ("corrupt.pdf", pdf_content, "application/pdf")},
        )
        assert response.status_code == 500
        assert not (tmp_path / "corrupt.pdf").exists()


def test_upload_document_invalid_extension() -> None:
    """Test /api/upload rejects non-PDF file uploads."""
    response = client.post(
        "/api/upload",
        files={"file": ("notes.txt", b"plain text notes", "text/plain")},
    )
    assert response.status_code == 400
    assert "Only PDF documents" in response.json().get("detail", "")


def test_upload_document_empty_file() -> None:
    """Test /api/upload rejects zero-byte PDF uploads."""
    response = client.post(
        "/api/upload",
        files={"file": ("empty.pdf", b"", "application/pdf")},
    )
    assert response.status_code == 400
    assert "empty" in response.json().get("detail", "")


@patch("app.app.get_cached_rag_engine")
def test_delete_document_success(mock_get_engine: MagicMock) -> None:
    """Test /api/documents/{filename} successfully removes document and returns updated inventory."""
    mock_engine = MagicMock()
    mock_get_engine.return_value = mock_engine
    mock_engine.remove_document.return_value = True
    mock_engine.get_indexed_sources.return_value = {"other.pdf"}

    response = client.delete("/api/documents/guide.pdf")
    assert response.status_code == 200
    data = response.json()
    assert data.get("filename") == "guide.pdf"
    assert data.get("total_documents") == 1
    assert "guide.pdf" in data.get("message", "")
    mock_engine.remove_document.assert_called_once_with("guide.pdf")


@patch("app.app.get_cached_rag_engine")
def test_delete_document_not_found(mock_get_engine: MagicMock) -> None:
    """Test /api/documents/{filename} returns 404 when document does not exist."""
    mock_engine = MagicMock()
    mock_get_engine.return_value = mock_engine
    mock_engine.remove_document.return_value = False
    mock_engine.get_indexed_sources.return_value = {"other.pdf"}

    response = client.delete("/api/documents/missing.pdf")
    assert response.status_code == 404
    assert "not found" in response.json().get("detail", "")


def test_delete_document_invalid_extension() -> None:
    """Test /api/documents/{filename} rejects non-PDF filename."""
    response = client.delete("/api/documents/malicious.txt")
    assert response.status_code == 400
    assert "Invalid PDF" in response.json().get("detail", "")


@patch("app.app.get_cached_rag_engine")
def test_reindex_documents_success(mock_get_engine: MagicMock) -> None:
    """Test /api/reindex executes complete ingestion pipeline and returns confirmation."""
    mock_engine = MagicMock()
    mock_get_engine.return_value = mock_engine
    mock_engine.get_indexed_sources.return_value = {"doc1.pdf", "doc2.pdf"}

    response = client.post("/api/reindex")
    assert response.status_code == 200
    data = response.json()
    assert data.get("total_documents") == 2
    assert "Ingestion successful." in data.get("message", "")
    mock_engine.run_ingestion_pipeline.assert_called_once()


@patch("app.app.save_run_artifacts")
@patch("app.app.get_cached_workflow")
def test_query_api_caches_results_and_supports_bypass(
    mock_get_wf: MagicMock,
    mock_save_artifacts: MagicMock,
) -> None:
    """Test /api/query serves repeated identical requests from cache unless bypass_cache=True."""
    mock_workflow = MagicMock()
    mock_get_wf.return_value = mock_workflow
    mock_doc = Document(
        page_content="RLHF uses reward modeling.",
        metadata={"score": 9.2, "source": "rlhf.pdf", "page": 1},
    )
    mock_workflow.invoke.return_value = {
        "query": "What is RLHF?",
        "rewritten_rag_query": "Reinforcement learning human feedback",
        "rag_context": "RLHF uses reward modeling.",
        "rewritten_query": "",
        "web_search_context": "",
        "refined_context": "RLHF uses reward modeling.",
        "response": "RLHF aligns LLMs with human preferences.",
        "retrieved_documents": [mock_doc],
        "hit_documents": [mock_doc],
        "ambiguous_documents": [],
        "miss_documents": [],
    }

    payload = {"query": "What is RLHF?"}
    first = client.post("/api/query", json=payload)
    assert first.status_code == 200
    assert first.headers.get("X-Cache") == "MISS"
    assert first.json().get("cached") is False
    assert mock_workflow.invoke.call_count == 1

    second = client.post("/api/query", json={"query": "  what is rlhf? "})
    assert second.status_code == 200
    assert second.headers.get("X-Cache") == "HIT"
    assert second.json().get("cached") is True
    assert second.json().get("response") == "RLHF aligns LLMs with human preferences."
    assert mock_workflow.invoke.call_count == 1

    bypassed = client.post("/api/query", json={"query": "What is RLHF?", "bypass_cache": True})
    assert bypassed.status_code == 200
    assert bypassed.headers.get("X-Cache") == "MISS"
    assert bypassed.json().get("cached") is False
    assert mock_workflow.invoke.call_count == 2


@patch("app.app.get_cached_rag_engine")
@patch("app.app.save_run_artifacts")
@patch("app.app.get_cached_workflow")
def test_upload_invalidates_query_cache(
    mock_get_wf: MagicMock,
    mock_save_artifacts: MagicMock,
    mock_get_engine: MagicMock,
    tmp_path: Path,
) -> None:
    """Test /api/upload invalidates cached /api/query results."""
    mock_workflow = MagicMock()
    mock_get_wf.return_value = mock_workflow
    mock_workflow.invoke.return_value = {
        "query": "Cache invalidation test",
        "response": "Initial answer",
        "retrieved_documents": [],
        "hit_documents": [],
        "ambiguous_documents": [],
        "miss_documents": [],
    }

    mock_engine = MagicMock()
    mock_get_engine.return_value = mock_engine
    mock_engine.ingest_single_document.return_value = 3
    mock_engine.get_indexed_sources.return_value = {"new_doc.pdf"}

    res1 = client.post("/api/query", json={"query": "Cache invalidation test"})
    assert res1.headers.get("X-Cache") == "MISS"

    with patch("app.app.DOCUMENTS_DIRPATH", tmp_path):
        upload_res = client.post(
            "/api/upload",
            files={"file": ("new_doc.pdf", b"%PDF-1.4 mock", "application/pdf")},
        )
    assert upload_res.status_code == 200

    res2 = client.post("/api/query", json={"query": "Cache invalidation test"})
    assert res2.headers.get("X-Cache") == "MISS"
    assert mock_workflow.invoke.call_count == 2


def test_cache_management_endpoints_and_http_headers() -> None:
    """Test /api/cache/stats, /api/cache/clear, and HTTP Cache-Control headers."""
    stats_res = client.get("/api/cache/stats")
    assert stats_res.status_code == 200
    assert stats_res.headers.get("Cache-Control") == "no-store"
    stats_data = stats_res.json()
    assert "query_cache" in stats_data
    assert "web_search_cache" in stats_data

    clear_res = client.post("/api/cache/clear")
    assert clear_res.status_code == 200
    assert clear_res.json().get("message") == "Pipeline caches cleared."

    index_res = client.get("/")
    assert index_res.headers.get("Cache-Control") == "no-cache"

    static_versioned = client.get("/static/css/style.css?v=98")
    assert static_versioned.status_code == 200
    assert "immutable" in static_versioned.headers.get("Cache-Control", "")


@patch("app.app.save_run_artifacts")
@patch("app.app.get_cached_workflow")
def test_query_api_forwards_runtime_model_and_retrieval_k(
    mock_get_wf: MagicMock,
    mock_save_artifacts: MagicMock,
) -> None:
    """Test /api/query passes runtime model and retrieval_k to workflow configurable and cache key."""
    mock_workflow = MagicMock()
    mock_get_wf.return_value = mock_workflow
    mock_workflow.invoke.return_value = {
        "query": "Configurable test",
        "response": "Answer",
        "retrieved_documents": [],
        "hit_documents": [],
        "ambiguous_documents": [],
        "miss_documents": [],
    }

    res1 = client.post(
        "/api/query",
        json={"query": "Configurable test", "model": "gemini-2.5-pro", "retrieval_k": 8},
    )
    assert res1.status_code == 200
    assert res1.headers.get("X-Cache") == "MISS"
    call_config = mock_workflow.invoke.call_args.kwargs.get("config", {})
    assert call_config.get("configurable", {}).get("model") == "gemini-2.5-pro"
    assert call_config.get("configurable", {}).get("retrieval_k") == 8

    # Changing retrieval_k must miss cache and invoke workflow again
    res2 = client.post(
        "/api/query",
        json={"query": "Configurable test", "model": "gemini-2.5-pro", "retrieval_k": 3},
    )
    assert res2.status_code == 200
    assert res2.headers.get("X-Cache") == "MISS"
    assert mock_workflow.invoke.call_count == 2

    # Changing thinking_level must also miss cache and forward to configurable
    res3 = client.post(
        "/api/query",
        json={"query": "Configurable test", "model": "gemini-2.5-pro", "retrieval_k": 3, "thinking_level": "high"},
    )
    assert res3.status_code == 200
    assert res3.headers.get("X-Cache") == "MISS"
    assert mock_workflow.invoke.call_count == 3
    assert (
        mock_workflow.invoke.call_args.kwargs.get("config", {}).get("configurable", {}).get("thinking_level") == "high"
    )

    # Changing retrieval_alpha or retrieval_rrf_k must miss cache and forward to configurable
    res4 = client.post(
        "/api/query",
        json={
            "query": "Configurable test",
            "model": "gemini-2.5-pro",
            "retrieval_k": 3,
            "thinking_level": "high",
            "retrieval_alpha": 0.75,
            "retrieval_rrf_k": 30,
        },
    )
    assert res4.status_code == 200
    assert res4.headers.get("X-Cache") == "MISS"
    assert mock_workflow.invoke.call_count == 4
    configurable4 = mock_workflow.invoke.call_args.kwargs.get("config", {}).get("configurable", {})
    assert configurable4.get("retrieval_alpha") == 0.75
    assert configurable4.get("retrieval_rrf_k") == 30


@patch("app.app.get_cached_rag_engine")
def test_upload_and_reindex_forward_and_validate_chunk_params(
    mock_get_engine: MagicMock,
    tmp_path: Path,
) -> None:
    """Test /api/upload and /api/reindex accept valid chunk params and reject overlap >= size."""
    mock_engine = MagicMock()
    mock_get_engine.return_value = mock_engine
    mock_engine.ingest_single_document.return_value = 5
    mock_engine.get_indexed_sources.return_value = {"doc.pdf"}

    with patch("app.app.DOCUMENTS_DIRPATH", tmp_path):
        upload_res = client.post(
            "/api/upload",
            files={"file": ("doc.pdf", b"%PDF-1.4 content", "application/pdf")},
            data={"chunk_size": "600", "chunk_overlap": "100"},
        )
    assert upload_res.status_code == 200
    mock_engine.ingest_single_document.assert_called_once()
    assert mock_engine.ingest_single_document.call_args.kwargs == {"chunk_size": 600, "chunk_overlap": 100}

    reindex_res = client.post("/api/reindex", json={"chunk_size": 800, "chunk_overlap": 150})
    assert reindex_res.status_code == 200
    mock_engine.run_ingestion_pipeline.assert_called_once_with(chunk_size=800, chunk_overlap=150)

    bad_reindex = client.post("/api/reindex", json={"chunk_size": 500, "chunk_overlap": 500})
    assert bad_reindex.status_code == 400
    assert "chunk_overlap" in bad_reindex.json().get("detail", "")


def test_query_cancel_endpoint_unknown_request_id() -> None:
    """Test /api/query/cancel returns cancelled=False when request_id is not active."""
    res = client.post("/api/query/cancel", json={"request_id": "nonexistent-req-123"})
    assert res.status_code == 200
    data = res.json()
    assert data.get("cancelled") is False
    assert data.get("request_id") == "nonexistent-req-123"


@patch("app.app.save_run_artifacts")
@patch("app.app.get_cached_workflow")
def test_query_cancel_endpoint_aborts_inflight_query(
    mock_get_wf: MagicMock,
    mock_save_artifacts: MagicMock,
) -> None:
    """Test /api/query/cancel signals active request cancel_event and aborts execution."""
    started = threading.Event()
    observed_cancelled = threading.Event()
    mock_workflow = MagicMock()
    mock_get_wf.return_value = mock_workflow

    def slow_invoke(_state: dict[str, Any], config: dict[str, Any] | None = None) -> dict[str, Any]:
        started.set()
        cancel_event = (config or {}).get("configurable", {}).get("cancel_event")
        assert cancel_event is not None
        if cancel_event.wait(timeout=2.0):
            observed_cancelled.set()
            raise WorkflowCancelledError("Cancelled in test")
        return {"response": "should not finish"}

    mock_workflow.invoke.side_effect = slow_invoke

    cancel_responses: list[dict[str, Any]] = []

    def trigger_cancel() -> None:
        assert started.wait(timeout=2.0)
        cancel_res = client.post("/api/query/cancel", json={"request_id": "req-cancel-test"})
        cancel_responses.append(cancel_res.json())

    canceller = threading.Thread(target=trigger_cancel)
    canceller.start()
    query_res = client.post(
        "/api/query",
        json={"query": "Long running query", "request_id": "req-cancel-test"},
    )
    canceller.join(timeout=2.0)

    assert query_res.status_code == 499
    assert observed_cancelled.is_set()
    assert cancel_responses == [{"cancelled": True, "request_id": "req-cancel-test"}]
    mock_save_artifacts.assert_not_called()


def test_cancellation_propagates_in_nodes_and_callbacks() -> None:
    """Test CancellationCallbackHandler and nodes raise WorkflowCancelledError when cancel_event is set."""
    cancel_event = threading.Event()
    cancel_event.set()

    handler = CancellationCallbackHandler(cancel_event)
    with pytest.raises(WorkflowCancelledError):
        handler.on_llm_start({}, ["prompt"])

    with pytest.raises(WorkflowCancelledError):
        rag_query_rewriting_node(
            {"query": "What is CRAG?"},
            config={"configurable": {"cancel_event": cancel_event}},
        )
