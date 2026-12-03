"""
app.py: FastAPI server and interactive Vigilis-inspired web console for Corrective RAG (CRAG).
"""

import asyncio
import html
import secrets
import sys
import threading
import time
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

import uvicorn
from dotenv import load_dotenv
from fastapi import Body, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.documents import Document
from langchain_core.runnables import RunnableConfig
from langgraph.graph.state import CompiledStateGraph
from pydantic import BaseModel, Field

ROOT: Path = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.core.graph import get_workflow
from src.core.rag import RAGEngine
from src.core.tools import clear_web_search_cache, get_web_search_cache_stats
from src.exception import MyException, WorkflowCancelledError
from src.logger import logging
from src.utils.artifacts import sanitize_query_slug, save_run_artifacts
from src.utils.cache import TTLCache, clear_llm_cache
from src.utils.helpers import load_yaml_file

try:
    load_dotenv()

    CONFIG_DIRPATH: Path = (ROOT / "config").resolve()
    PARAMS_FILEPATH: Path = (CONFIG_DIRPATH / "params.yml").resolve()
    PARAMS: dict[str, Any] = load_yaml_file(PARAMS_FILEPATH)

    PATHS_CONFIG: dict[str, Any] = PARAMS.get("paths", {})
    FILES_DIRNAME: str = str(PATHS_CONFIG.get("files_dir", "files"))
    PERSIST_DIRNAME: str = str(PATHS_CONFIG.get("persist_directory", "chroma_store"))

    DOCUMENTS_DIRPATH: Path = (ROOT / FILES_DIRNAME / "documents").resolve()
    PERSIST_DIRPATH: Path = (ROOT / PERSIST_DIRNAME).resolve()

    EVALUATION_CONFIG: dict[str, Any] = PARAMS.get("evaluation", {})
    MISS_MAX_THRESHOLD: float = float(EVALUATION_CONFIG.get("miss_max_threshold", 3.5))
    HIT_MIN_THRESHOLD: float = float(EVALUATION_CONFIG.get("hit_min_threshold", 7.5))
    DEFAULT_USE_EXISTING: bool = bool(PATHS_CONFIG.get("use_existing_store", True))

    LLM_CONFIG: dict[str, Any] = PARAMS.get("llm", {})
    DEFAULT_LLM_MODEL: str = str(LLM_CONFIG.get("model", "gemini-4-hydrogen"))
    DEFAULT_THINKING_LEVEL: str = str(LLM_CONFIG.get("thinking_level", "medium"))
    _RAW_MODELS: list[str] = [
        DEFAULT_LLM_MODEL,
        "gemini-3.8-flash",
        "gemini-4-hydrogen",
    ]
    AVAILABLE_LLM_MODELS: list[str] = list(dict.fromkeys(m for m in _RAW_MODELS if m))
    AVAILABLE_EFFORT_LEVELS: list[str] = ["low", "medium", "high"]

    SPLIT_CONFIG: dict[str, Any] = PARAMS.get("document_splitting", {})
    DEFAULT_CHUNK_SIZE: int = int(SPLIT_CONFIG.get("chunk_size", 1000))
    DEFAULT_CHUNK_OVERLAP: int = int(SPLIT_CONFIG.get("chunk_overlap", 200))

    RETRIEVER_CONFIG: dict[str, Any] = PARAMS.get("retriever", {})
    DEFAULT_RETRIEVAL_K: int = int(RETRIEVER_CONFIG.get("k", 5))
    DEFAULT_RETRIEVAL_ALPHA: float = float(RETRIEVER_CONFIG.get("alpha", 0.5))
    DEFAULT_RETRIEVAL_RRF_K: int = int(RETRIEVER_CONFIG.get("rrf_k", 60))

    CACHING_CONFIG: dict[str, Any] = PARAMS.get("caching", {})
    CACHE_ENABLED: bool = bool(CACHING_CONFIG.get("enabled", True))
    QUERY_CACHE_TTL_SECONDS: float = float(CACHING_CONFIG.get("query_ttl_seconds", 900))
    QUERY_CACHE_MAX_ENTRIES: int = int(CACHING_CONFIG.get("query_max_entries", 128))
    STATIC_MAX_AGE_SECONDS: int = int(CACHING_CONFIG.get("static_max_age_seconds", 31536000))

    STATIC_DIRPATH: Path = (ROOT / "app" / "static").resolve()
    TEMPLATES_DIRPATH: Path = (ROOT / "app" / "templates").resolve()

except Exception as e:
    logging.info(f"Failed to initialize FastAPI application dependencies: {e}")
    raise MyException(e, sys) from e

app: FastAPI = FastAPI(
    title="Corrective RAG (CRAG) Control Console",
    description="Vigilis-inspired interactive interface for LangGraph Corrective RAG with Gemini & ChromaDB.",
    version="0.1.0",
)

if STATIC_DIRPATH.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIRPATH)), name="static")

templates: Jinja2Templates = Jinja2Templates(directory=str(TEMPLATES_DIRPATH))


@app.middleware("http")
async def add_security_headers(
    request: Request,
    call_next: Callable[[Request], Awaitable[Response]],
) -> Response:
    """Attach per-request CSP nonce and standard HTTP security headers."""
    nonce: str = secrets.token_urlsafe(16)
    request.state.csp_nonce = nonce
    response: Response = await call_next(request)
    csp_directives: list[str] = [
        "default-src 'self'",
        f"script-src 'nonce-{nonce}' 'strict-dynamic' 'report-sample'",
        "style-src 'self' https://fonts.googleapis.com",
        "font-src 'self' https://fonts.gstatic.com",
        "img-src 'self' data:",
        "connect-src 'self'",
        "object-src 'none'",
        "base-uri 'none'",
        "frame-ancestors 'none'",
        "form-action 'self'",
    ]
    response.headers.setdefault("Content-Security-Policy", "; ".join(csp_directives))
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
    response.headers.setdefault("Permissions-Policy", "camera=(), geolocation=(), microphone=()")
    response.headers.setdefault("Cross-Origin-Opener-Policy", "same-origin-allow-popups")
    response.headers.setdefault("Cross-Origin-Resource-Policy", "same-origin")

    request_path: str = request.url.path
    if request_path.startswith("/static/"):
        if "v" in request.query_params:
            response.headers.setdefault("Cache-Control", f"public, max-age={STATIC_MAX_AGE_SECONDS}, immutable")
        else:
            response.headers.setdefault("Cache-Control", "public, max-age=3600")
    elif request_path.startswith("/api/"):
        response.headers.setdefault("Cache-Control", "no-store")
    elif request_path == "/":
        response.headers.setdefault("Cache-Control", "no-cache")

    return response


# Cached workflow, engine singletons, and query response TTL cache
_workflow_instance: CompiledStateGraph | None = None
_rag_engine_instance: RAGEngine | None = None
_QUERY_CACHE: TTLCache[dict[str, Any]] = TTLCache(
    max_entries=QUERY_CACHE_MAX_ENTRIES,
    ttl_seconds=QUERY_CACHE_TTL_SECONDS,
    enabled=CACHE_ENABLED,
)
_ACTIVE_QUERY_EVENTS: dict[str, threading.Event] = {}
_ACTIVE_QUERY_LOCK: threading.Lock = threading.Lock()
_SINGLETON_LOCK: threading.Lock = threading.Lock()
MAX_UPLOAD_BYTES: int = 50 * 1024 * 1024


def _get_css_version() -> str:
    """Return a cache-busting version token derived from style.css mtime."""
    css_path: Path = STATIC_DIRPATH / "css" / "style.css"
    try:
        return str(int(css_path.stat().st_mtime))
    except OSError:
        return "1"


class CancellationCallbackHandler(BaseCallbackHandler):
    """LangChain callback handler that aborts execution when a cancel event is set."""

    def __init__(self, cancel_event: threading.Event) -> None:
        """Initialize the callback handler with a thread-safe cancellation event.

        Args:
            cancel_event (threading.Event): Event signalled on client disconnect or cancel.
        """
        super().__init__()
        self.cancel_event: threading.Event = cancel_event

    def _check(self) -> None:
        if self.cancel_event.is_set():
            raise WorkflowCancelledError("Workflow execution cancelled by client.")

    def on_chain_start(self, *args: Any, **kwargs: Any) -> None:
        """Check cancellation before any LangChain chain starts."""
        self._check()

    def on_llm_start(self, *args: Any, **kwargs: Any) -> None:
        """Check cancellation before any LLM call starts."""
        self._check()

    def on_chat_model_start(self, *args: Any, **kwargs: Any) -> None:
        """Check cancellation before any chat model call starts."""
        self._check()

    def on_retriever_start(self, *args: Any, **kwargs: Any) -> None:
        """Check cancellation before any retriever query starts."""
        self._check()

    def on_tool_start(self, *args: Any, **kwargs: Any) -> None:
        """Check cancellation before any tool execution starts."""
        self._check()


def invalidate_pipeline_caches() -> dict[str, int]:
    """Invalidate query, web search, and LLM caches after vector store mutations.

    Returns:
        dict[str, int]: Counts of evicted entries across caches.
    """
    query_cleared: int = _QUERY_CACHE.clear()
    web_cleared: int = clear_web_search_cache()
    llm_cleared: int = 1 if clear_llm_cache() else 0
    logging.info(
        f"Invalidated pipeline caches (query={query_cleared}, web_search={web_cleared}, llm_cleared={llm_cleared})."
    )
    return {
        "query_cache_cleared": query_cleared,
        "web_search_cache_cleared": web_cleared,
        "llm_cache_cleared": llm_cleared,
    }


def get_cached_workflow() -> CompiledStateGraph:
    """Retrieve or initialize the compiled LangGraph workflow instance.

    Returns:
        CompiledStateGraph: The compiled state graph ready for invocation.
    """
    global _workflow_instance
    with _SINGLETON_LOCK:
        if _workflow_instance is None:
            _workflow_instance = get_workflow(save_workflow_file=False)
        return _workflow_instance


def get_cached_rag_engine() -> RAGEngine:
    """Retrieve or initialize the active RAGEngine instance.

    Returns:
        RAGEngine: Active RAGEngine instance connected to vector store.
    """
    global _rag_engine_instance
    with _SINGLETON_LOCK:
        if _rag_engine_instance is None:
            _rag_engine_instance = RAGEngine(
                files_dirpath=DOCUMENTS_DIRPATH,
                persist_dirpath=PERSIST_DIRPATH,
                use_existing=True,
            )
        return _rag_engine_instance


class QueryRequest(BaseModel):
    """Request schema for executing a query through the Corrective RAG pipeline."""

    query: str = Field(..., min_length=1, description="User question or analysis prompt")
    model: str = Field(default=DEFAULT_LLM_MODEL, description="LLM model identifier")
    thinking_level: str = Field(default=DEFAULT_THINKING_LEVEL, description="Reasoning / thinking effort level")
    retrieval_k: int = Field(
        default=DEFAULT_RETRIEVAL_K,
        ge=1,
        le=20,
        description="Top-K chunks retrieved from vector DB",
    )
    retrieval_alpha: float = Field(
        default=DEFAULT_RETRIEVAL_ALPHA,
        ge=0.0,
        le=1.0,
        description="Hybrid dense vs sparse BM25 RRF weight",
    )
    retrieval_rrf_k: int = Field(
        default=DEFAULT_RETRIEVAL_RRF_K,
        ge=1,
        le=200,
        description="Reciprocal Rank Fusion constant",
    )
    hit_min_threshold: float = Field(default=HIT_MIN_THRESHOLD, ge=0.0, le=10.0)
    miss_max_threshold: float = Field(default=MISS_MAX_THRESHOLD, ge=0.0, le=10.0)
    use_existing_store: bool = Field(default=DEFAULT_USE_EXISTING)
    bypass_cache: bool = Field(default=False, description="Bypass cached query results for fresh execution")
    request_id: str | None = Field(default=None, description="Optional client request ID for cancellation")


class CancelQueryRequest(BaseModel):
    """Request schema for cancelling an active query execution."""

    request_id: str = Field(..., min_length=1, description="Client request ID to cancel")


class ReindexRequest(BaseModel):
    """Optional configuration overrides for rebuilding the vector index."""

    chunk_size: int | None = Field(default=None, ge=100, le=8000)
    chunk_overlap: int | None = Field(default=None, ge=0, le=2000)


class DocumentChunkModel(BaseModel):
    """Schema for a single evaluated document chunk."""

    page_content: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    score: float | None = None
    source: str | None = None
    page: int | str | None = None


class QueryResponse(BaseModel):
    """Response schema mirroring main.py output inspection panels."""

    query: str
    rewritten_rag_query: str
    rag_context: str
    rewritten_query: str
    web_search_context: str
    refined_context: str
    response: str
    retrieved_documents: list[DocumentChunkModel]
    hit_documents: list[DocumentChunkModel]
    ambiguous_documents: list[DocumentChunkModel]
    miss_documents: list[DocumentChunkModel]
    run_id: str
    duration_seconds: float
    cached: bool = False


def serialize_doc(doc: Any) -> DocumentChunkModel:
    """Convert a LangChain Document or dictionary chunk into DocumentChunkModel with clean filename.

    Args:
        doc (Any): Document chunk instance or dictionary.

    Returns:
        DocumentChunkModel: Clean serializable document model.
    """
    if isinstance(doc, Document):
        meta: dict[str, Any] = dict(doc.metadata) if doc.metadata else {}
        score_val: Any = meta.get("score")
        score: float | None = float(score_val) if score_val is not None else None
        source_val: Any = meta.get("source")
        source: str | None = Path(str(source_val)).name if source_val is not None else None
        if source is not None:
            meta["source"] = source
        page_val: Any = meta.get("page")
        page: int | str | None = page_val if page_val is not None else None
        return DocumentChunkModel(
            page_content=doc.page_content,
            metadata=meta,
            score=score,
            source=source,
            page=page,
        )
    if isinstance(doc, dict):
        dict_meta: dict[str, Any] = dict(doc.get("metadata", {}))
        source_val = doc.get("source") or dict_meta.get("source")
        source = Path(str(source_val)).name if source_val is not None else None
        if source is not None:
            dict_meta["source"] = source
        return DocumentChunkModel(
            page_content=str(doc.get("page_content", "")),
            metadata=dict_meta,
            score=doc.get("score"),
            source=source,
            page=doc.get("page"),
        )
    return DocumentChunkModel(page_content=str(doc))


@app.get("/", response_class=HTMLResponse)
def index(request: Request) -> Response:
    """Render the Vigilis-inspired Corrective RAG console UI.

    Args:
        request (Request): Incoming HTTP request.

    Returns:
        Response: Rendered HTML template.
    """
    try:
        return templates.TemplateResponse(
            request=request,
            name="index.html",
            context={
                "default_model": DEFAULT_LLM_MODEL,
                "available_models": AVAILABLE_LLM_MODELS,
                "default_effort": DEFAULT_THINKING_LEVEL,
                "available_efforts": AVAILABLE_EFFORT_LEVELS,
                "default_chunk_size": DEFAULT_CHUNK_SIZE,
                "default_chunk_overlap": DEFAULT_CHUNK_OVERLAP,
                "default_retrieval_k": DEFAULT_RETRIEVAL_K,
                "default_retrieval_alpha": DEFAULT_RETRIEVAL_ALPHA,
                "default_retrieval_rrf_k": DEFAULT_RETRIEVAL_RRF_K,
                "hit_min_threshold": HIT_MIN_THRESHOLD,
                "miss_max_threshold": MISS_MAX_THRESHOLD,
                "use_existing_store": DEFAULT_USE_EXISTING,
                "csp_nonce": getattr(request.state, "csp_nonce", ""),
                "css_version": _get_css_version(),
            },
        )
    except Exception as e:
        logging.info(f"Failed to render index template: {e}")
        return HTMLResponse(content=f"<h1>Error rendering console: {html.escape(str(e))}</h1>", status_code=500)


@app.get("/health")
def health() -> JSONResponse:
    """Check health and pipeline availability.

    Returns:
        JSONResponse: Operational telemetry and service status.
    """
    return JSONResponse(
        content={
            "status": "operational",
            "unit": "CRAG-01",
            "pipeline": "LANGGRAPH-V1",
            "vector_store": "ChromaDB",
            "default_model": DEFAULT_LLM_MODEL,
        }
    )


@app.get("/api/documents")
def list_documents() -> JSONResponse:
    """List all source documents indexed in the vector store.

    Returns:
        JSONResponse: List of indexed filenames and count.
    """
    try:
        engine: RAGEngine = get_cached_rag_engine()
        sources: set[str] = engine.get_indexed_sources()
        return JSONResponse(
            content={
                "total_documents": len(sources),
                "documents": sorted(list(sources)),
                "persist_directory": str(PERSIST_DIRPATH.name),
            }
        )
    except Exception as e:
        logging.info(f"Failed to list indexed documents: {e}")
        raise HTTPException(status_code=500, detail="Failed to fetch indexed documents.") from e


def _validate_chunk_params(chunk_size: int | None, chunk_overlap: int | None) -> tuple[int | None, int | None]:
    """Validate optional chunk_size and chunk_overlap bounds against defaults."""
    if chunk_size is None and chunk_overlap is None:
        return None, None
    resolved_size: int = chunk_size if chunk_size is not None else DEFAULT_CHUNK_SIZE
    resolved_overlap: int = chunk_overlap if chunk_overlap is not None else DEFAULT_CHUNK_OVERLAP
    if resolved_size < 100 or resolved_size > 8000:
        raise HTTPException(status_code=400, detail="chunk_size must be between 100 and 8000.")
    if resolved_overlap < 0 or resolved_overlap >= resolved_size:
        raise HTTPException(status_code=400, detail="chunk_overlap must be non-negative and less than chunk_size.")
    return resolved_size, resolved_overlap


@app.post("/api/upload")
async def upload_document(
    file: UploadFile = File(...),
    chunk_size: int | None = Form(default=None),
    chunk_overlap: int | None = Form(default=None),
) -> JSONResponse:
    """Upload a PDF document, persist to disk, and index splits into ChromaDB.

    Args:
        file (UploadFile): Uploaded PDF document file.
        chunk_size (int | None): Optional chunk size override.
        chunk_overlap (int | None): Optional chunk overlap override.

    Returns:
        JSONResponse: Confirmation with chunk count and updated document inventory.
    """
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF documents (.pdf) are supported.")

    resolved_size, resolved_overlap = _validate_chunk_params(chunk_size, chunk_overlap)

    DOCUMENTS_DIRPATH.mkdir(parents=True, exist_ok=True)
    safe_filename: str = Path(file.filename).name
    target_filepath: Path = DOCUMENTS_DIRPATH / safe_filename

    try:
        contents: bytes = await file.read()
        if not contents:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")
        if len(contents) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="Uploaded file exceeds 50 MB limit.")

        with open(target_filepath, "wb") as f:
            f.write(contents)

        engine: RAGEngine = get_cached_rag_engine()
        if resolved_size is not None or resolved_overlap is not None:
            chunks_indexed = await asyncio.to_thread(
                engine.ingest_single_document,
                target_filepath,
                chunk_size=resolved_size,
                chunk_overlap=resolved_overlap,
            )
        else:
            chunks_indexed = await asyncio.to_thread(engine.ingest_single_document, target_filepath)
        sources: set[str] = engine.get_indexed_sources()
        invalidate_pipeline_caches()

        return JSONResponse(
            content={
                "message": "File indexed.",
                "filename": safe_filename,
                "chunks_indexed": chunks_indexed,
                "total_documents": len(sources),
                "documents": sorted(list(sources)),
            }
        )
    except HTTPException:
        if target_filepath.exists():
            target_filepath.unlink(missing_ok=True)
        raise
    except Exception as e:
        if target_filepath.exists():
            target_filepath.unlink(missing_ok=True)
        logging.info(f"Failed to upload and index document {safe_filename}: {e}")
        raise HTTPException(status_code=500, detail="Failed to ingest document into vector store.") from e


@app.delete("/api/documents/{filename}")
def delete_document(filename: str) -> JSONResponse:
    """Remove an individual document and its chunks from ChromaDB and disk.

    Args:
        filename (str): Name of the PDF file to remove.

    Returns:
        JSONResponse: Updated document inventory and confirmation message.
    """
    safe_filename: str = Path(filename).name
    if not safe_filename or not safe_filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Invalid PDF filename.")

    try:
        engine: RAGEngine = get_cached_rag_engine()
        removed: bool = engine.remove_document(safe_filename)
        sources: set[str] = engine.get_indexed_sources()

        if not removed and safe_filename not in sources and safe_filename.lower() not in {s.lower() for s in sources}:
            raise HTTPException(status_code=404, detail=f"Document '{safe_filename}' not found.")

        # Re-fetch sources after removal
        sources = engine.get_indexed_sources()
        invalidate_pipeline_caches()
        return JSONResponse(
            content={
                "message": f"'{safe_filename}' removed.",
                "filename": safe_filename,
                "total_documents": len(sources),
                "documents": sorted(list(sources)),
            }
        )
    except HTTPException:
        raise
    except Exception as e:
        logging.info(f"Failed to delete {safe_filename}: {e}")
        raise HTTPException(status_code=500, detail="Failed to delete document.") from e


@app.post("/api/reindex")
def reindex_documents(payload: ReindexRequest | None = Body(default=None)) -> JSONResponse:
    """Run the complete ingestion pipeline over files/documents/ and rebuild vector store.

    Args:
        payload (ReindexRequest | None): Optional chunk_size and chunk_overlap overrides.

    Returns:
        JSONResponse: Confirmation with re-indexed document count and inventory.
    """
    global _workflow_instance, _rag_engine_instance
    resolved_size, resolved_overlap = _validate_chunk_params(
        payload.chunk_size if payload else None,
        payload.chunk_overlap if payload else None,
    )
    try:
        engine: RAGEngine = get_cached_rag_engine()
        if resolved_size is not None or resolved_overlap is not None:
            engine.run_ingestion_pipeline(
                chunk_size=resolved_size,
                chunk_overlap=resolved_overlap,
            )
        else:
            engine.run_ingestion_pipeline()
        # Reset cached workflow, engine, and pipeline caches so subsequent operations pick up the refreshed index
        with _SINGLETON_LOCK:
            _workflow_instance = None
            _rag_engine_instance = None
        invalidate_pipeline_caches()
        refreshed_engine: RAGEngine = get_cached_rag_engine()
        sources: set[str] = refreshed_engine.get_indexed_sources()

        return JSONResponse(
            content={
                "message": "Ingestion successful.",
                "total_documents": len(sources),
                "documents": sorted(list(sources)),
            }
        )
    except Exception as e:
        logging.info(f"Failed to reindex documents: {e}")
        raise HTTPException(status_code=500, detail="Ingestion pipeline failed.") from e


@app.get("/api/cache/stats")
def get_cache_stats() -> JSONResponse:
    """Return runtime cache statistics for query and web search caches.

    Returns:
        JSONResponse: Snapshot of cache hit/miss counters and capacities.
    """
    return JSONResponse(
        content={
            "query_cache": _QUERY_CACHE.stats(),
            "web_search_cache": get_web_search_cache_stats(),
        }
    )


@app.post("/api/cache/clear")
def clear_caches() -> JSONResponse:
    """Clear all query, web search, and LLM caches.

    Returns:
        JSONResponse: Evicted entry counts per cache layer.
    """
    cleared: dict[str, int] = invalidate_pipeline_caches()
    return JSONResponse(
        content={
            "message": "Pipeline caches cleared.",
            **cleared,
        }
    )


@app.post("/api/query/cancel")
def cancel_query(payload: CancelQueryRequest) -> JSONResponse:
    """Signal an in-flight /api/query execution to stop at the next node/chain boundary.

    Args:
        payload (CancelQueryRequest): Request containing the active client request_id.

    Returns:
        JSONResponse: Whether an active query matched and was signalled.
    """
    req_id: str = payload.request_id.strip()
    cancelled: bool = False
    with _ACTIVE_QUERY_LOCK:
        event: threading.Event | None = _ACTIVE_QUERY_EVENTS.get(req_id)
        if event is not None:
            event.set()
            cancelled = True
    if cancelled:
        logging.info(f"Signalled backend cancellation for request_id '{req_id}'.")
    return JSONResponse(content={"cancelled": cancelled, "request_id": req_id})


@app.post("/api/query", response_model=QueryResponse)
async def run_query(http_request: Request, request: QueryRequest, response: Response) -> QueryResponse:
    """Execute a query through the LangGraph workflow and persist run artifacts.

    Args:
        http_request (Request): Raw FastAPI request used to detect client disconnection.
        request (QueryRequest): Form parameters and query.
        response (Response): FastAPI HTTP response for setting X-Cache headers.

    Returns:
        QueryResponse: Structured outputs matching main.py console headers.
    """
    t0: float = time.perf_counter()
    clean_query: str = request.query.strip()
    if not clean_query:
        raise HTTPException(status_code=400, detail="Query cannot be empty.")

    cache_key: tuple[str, str, str, int, float, int, float, float, bool] = (
        clean_query.lower(),
        request.model,
        request.thinking_level,
        request.retrieval_k,
        round(request.retrieval_alpha, 3),
        request.retrieval_rrf_k,
        round(request.hit_min_threshold, 2),
        round(request.miss_max_threshold, 2),
        request.use_existing_store,
    )

    if not request.bypass_cache:
        cached_payload: dict[str, Any] | None = _QUERY_CACHE.get(cache_key)
        if cached_payload is not None:
            duration_cached: float = round(time.perf_counter() - t0, 4)
            response.headers["X-Cache"] = "HIT"
            logging.info(f"API query cache hit for '{clean_query}'.")
            return QueryResponse(
                **{
                    **cached_payload,
                    "duration_seconds": duration_cached,
                    "cached": True,
                }
            )

    run_slug: str = sanitize_query_slug(clean_query)
    run_id: str = f"{run_slug}_{int(time.time())}"
    client_req_id: str = (request.request_id or "").strip() or run_id
    cancel_event: threading.Event = threading.Event()
    with _ACTIVE_QUERY_LOCK:
        _ACTIVE_QUERY_EVENTS[client_req_id] = cancel_event

    try:
        wf: CompiledStateGraph = get_cached_workflow()
        config: RunnableConfig = {
            "run_name": f"aventar_api_{run_id}",
            "callbacks": [CancellationCallbackHandler(cancel_event)],
            "metadata": {
                "pipeline": "aventar",
                "model": request.model,
            },
            "configurable": {
                "model": request.model,
                "thinking_level": request.thinking_level,
                "retrieval_k": request.retrieval_k,
                "retrieval_alpha": request.retrieval_alpha,
                "retrieval_rrf_k": request.retrieval_rrf_k,
                "use_existing": request.use_existing_store,
                "files_dirpath": DOCUMENTS_DIRPATH,
                "persist_dirpath": PERSIST_DIRPATH,
                "miss_max_threshold": request.miss_max_threshold,
                "hit_min_threshold": request.hit_min_threshold,
                "cancel_event": cancel_event,
            },
        }

        invoke_task: asyncio.Task[Any] = asyncio.create_task(
            asyncio.to_thread(wf.invoke, {"query": clean_query}, config=config)
        )
        while not invoke_task.done():
            await asyncio.wait({invoke_task}, timeout=0.1)
            if cancel_event.is_set() or await http_request.is_disconnected():
                cancel_event.set()
                logging.info(f"Client cancelled or disconnected for query '{clean_query}' ({client_req_id}).")
                raise HTTPException(status_code=499, detail="Query execution cancelled by client.")

        raw_output: Any = await invoke_task
        if cancel_event.is_set():
            raise HTTPException(status_code=499, detail="Query execution cancelled by client.")

        workflow_output: dict[str, Any] = dict(raw_output) if isinstance(raw_output, dict) else {}

        # Persist execution artifacts to files/artifacts/
        try:
            save_run_artifacts(query=clean_query, state=workflow_output, model=request.model)
        except Exception as artifact_err:
            logging.info(f"Non-critical artifact save error for run {run_id}: {artifact_err}")

        duration: float = round(time.perf_counter() - t0, 3)

        retrieved: list[Any] = workflow_output.get("retrieved_documents", [])
        hits: list[Any] = workflow_output.get("hit_documents", [])
        ambiguous: list[Any] = workflow_output.get("ambiguous_documents", [])
        misses: list[Any] = workflow_output.get("miss_documents", [])

        query_response: QueryResponse = QueryResponse(
            query=clean_query,
            rewritten_rag_query=str(workflow_output.get("rewritten_rag_query", "")),
            rag_context=str(workflow_output.get("rag_context", "")),
            rewritten_query=str(workflow_output.get("rewritten_query", "")),
            web_search_context=str(workflow_output.get("web_search_context", "")),
            refined_context=str(workflow_output.get("refined_context", "")),
            response=str(workflow_output.get("response", "")),
            retrieved_documents=[serialize_doc(d) for d in retrieved],
            hit_documents=[serialize_doc(d) for d in hits],
            ambiguous_documents=[serialize_doc(d) for d in ambiguous],
            miss_documents=[serialize_doc(d) for d in misses],
            run_id=run_id,
            duration_seconds=duration,
            cached=False,
        )
        _QUERY_CACHE.set(cache_key, query_response.model_dump())
        response.headers["X-Cache"] = "MISS"
        return query_response

    except WorkflowCancelledError as cancel_err:
        logging.info(f"CRAG workflow cancelled for query '{clean_query}': {cancel_err}")
        raise HTTPException(status_code=499, detail="Query execution cancelled by client.") from cancel_err
    except HTTPException:
        raise
    except Exception as e:
        logging.info(f"CRAG workflow execution failed for query '{clean_query}': {e}")
        raise HTTPException(status_code=500, detail="CRAG Pipeline Error. Check server logs for details.") from e
    finally:
        with _ACTIVE_QUERY_LOCK:
            _ACTIVE_QUERY_EVENTS.pop(client_req_id, None)


if __name__ == "__main__":
    uvicorn.run("app.app:app", host="127.0.0.1", port=8000, reload=True)

__all__: list[str] = [
    "CancelQueryRequest",
    "CancellationCallbackHandler",
    "DocumentChunkModel",
    "QueryRequest",
    "QueryResponse",
    "ReindexRequest",
    "add_security_headers",
    "app",
    "cancel_query",
    "clear_caches",
    "delete_document",
    "get_cache_stats",
    "get_cached_rag_engine",
    "get_cached_workflow",
    "health",
    "index",
    "invalidate_pipeline_caches",
    "list_documents",
    "reindex_documents",
    "run_query",
    "serialize_doc",
    "upload_document",
]
