"""
nodes.py: Execution node functions for the Corrective RAG LangGraph workflow.
"""

import os
import sys
import threading
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from langchain_core.documents.base import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import Runnable, RunnableConfig
from langchain_google_genai import ChatGoogleGenerativeAI

ROOT: Path = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.core.rag import RAGEngine
from src.core.state import (
    DocumentGrade,
    EvaluationSchema,
    RAGQueryRewritingSchema,
    RefinementSchema,
    State,
    WebQueryRewritingSchema,
)
from src.core.tools import web_search
from src.exception import MyException, WorkflowCancelledError, _raise_if_cancelled
from src.logger import logging
from src.utils.cache import configure_llm_cache
from src.utils.display import get_terminal_width
from src.utils.helpers import (
    build_scoring_rubric,
    load_yaml_file,
    resolve_field,
)

try:
    load_dotenv()

    WIDTH: int = get_terminal_width()

    CONFIG_DIRPATH: Path = (ROOT / "config").resolve()
    PARAMS_FILEPATH: Path = (CONFIG_DIRPATH / "params.yml").resolve()
    PROMPTS_FILEPATH: Path = (CONFIG_DIRPATH / "prompts.yml").resolve()

    PARAMS: dict[str, Any] = load_yaml_file(PARAMS_FILEPATH)
    PROMPTS: dict[str, Any] = load_yaml_file(PROMPTS_FILEPATH)

    PATHS_CONFIG: dict[str, Any] = PARAMS.get("paths", {})
    FILES_DIRNAME: str = str(PATHS_CONFIG.get("files_dir", "files"))
    PERSIST_DIRNAME: str = str(PATHS_CONFIG.get("persist_directory", "chroma_store"))

    DOCUMENTS_DIRPATH: Path = (ROOT / FILES_DIRNAME / "documents").resolve()
    PERSIST_DIRPATH: Path = (ROOT / PERSIST_DIRNAME).resolve()

    TRACING_CONFIG: dict[str, Any] = PARAMS.get("tracing", {})
    if TRACING_CONFIG.get("enabled", True):
        os.environ.setdefault("LANGCHAIN_TRACING_V2", "true")
        os.environ.setdefault(
            "LANGCHAIN_PROJECT",
            str(TRACING_CONFIG.get("project", "aventar")),
        )

    LLM_CONFIG: dict[str, Any] = PARAMS.get("llm", {})

    EVALUATION_PARAMS: dict[str, Any] = PARAMS.get("evaluation", {})
    MISS_MAX_THRESHOLD: float = float(EVALUATION_PARAMS.get("miss_max_threshold", 3.5))
    HIT_MIN_THRESHOLD: float = float(EVALUATION_PARAMS.get("hit_min_threshold", 7.5))

    EVALUATION_SYSTEM_PROMPT: str = str(PROMPTS.get("evaluation", {}).get("system", ""))
    EVALUATION_USER_PROMPT: str = str(PROMPTS.get("evaluation", {}).get("user", "{query}"))

    EVALUATION_PROMPT_TEMPLATE: ChatPromptTemplate = ChatPromptTemplate.from_messages(
        [
            ("system", EVALUATION_SYSTEM_PROMPT),
            ("user", EVALUATION_USER_PROMPT),
        ]
    )

    RAG_QUERY_REWRITING_SYSTEM_PROMPT: str = str(PROMPTS.get("rag_query_rewriting", {}).get("system", ""))
    RAG_QUERY_REWRITING_USER_PROMPT: str = str(PROMPTS.get("rag_query_rewriting", {}).get("user", "{query}"))

    RAG_QUERY_REWRITING_PROMPT_TEMPLATE: ChatPromptTemplate = ChatPromptTemplate.from_messages(
        [
            ("system", RAG_QUERY_REWRITING_SYSTEM_PROMPT),
            ("user", RAG_QUERY_REWRITING_USER_PROMPT),
        ]
    )

    WEB_QUERY_REWRITING_SYSTEM_PROMPT: str = str(PROMPTS.get("web_query_rewriting", {}).get("system", ""))
    WEB_QUERY_REWRITING_USER_PROMPT: str = str(PROMPTS.get("web_query_rewriting", {}).get("user", "{query}"))

    WEB_QUERY_REWRITING_PROMPT_TEMPLATE: ChatPromptTemplate = ChatPromptTemplate.from_messages(
        [
            ("system", WEB_QUERY_REWRITING_SYSTEM_PROMPT),
            ("user", WEB_QUERY_REWRITING_USER_PROMPT),
        ]
    )

    REFINEMENT_SYSTEM_PROMPT: str = str(PROMPTS.get("refinement", {}).get("system", ""))
    REFINEMENT_USER_PROMPT: str = str(PROMPTS.get("refinement", {}).get("user", "{query}"))

    REFINEMENT_PROMPT_TEMPLATE: ChatPromptTemplate = ChatPromptTemplate.from_messages(
        [
            ("system", REFINEMENT_SYSTEM_PROMPT),
            ("user", REFINEMENT_USER_PROMPT),
        ]
    )

    GENERATION_SYSTEM_PROMPT: str = str(PROMPTS.get("generation", {}).get("system", ""))
    GENERATION_USER_PROMPT: str = str(PROMPTS.get("generation", {}).get("user", "{query}"))

    GENERATION_PROMPT_TEMPLATE: ChatPromptTemplate = ChatPromptTemplate.from_messages(
        [
            ("system", GENERATION_SYSTEM_PROMPT),
            ("user", GENERATION_USER_PROMPT),
        ]
    )

    MODEL: ChatGoogleGenerativeAI = ChatGoogleGenerativeAI(**LLM_CONFIG)
    DEFAULT_LLM_MODEL: str = str(LLM_CONFIG.get("model", "gemini-3.8-flash"))
    DEFAULT_THINKING_LEVEL: str = str(LLM_CONFIG.get("thinking_level", "medium")).strip()
    _MODEL_CACHE: dict[str, ChatGoogleGenerativeAI] = {f"{DEFAULT_LLM_MODEL}:{DEFAULT_THINKING_LEVEL}": MODEL}
    _MODEL_CACHE_LOCK: threading.Lock = threading.Lock()
    PARSER: StrOutputParser = StrOutputParser()
    RAG_ENGINE: RAGEngine = RAGEngine()
    configure_llm_cache(PARAMS)

except Exception as e:
    logging.info(f"Failed to initialize nodes module dependencies: {e}")
    raise MyException(e, sys) from e


def get_llm_model(config: RunnableConfig | None = None) -> ChatGoogleGenerativeAI:
    """Resolve the active ChatGoogleGenerativeAI instance for runtime configuration.

    Args:
        config (RunnableConfig | None): Runtime config optionally providing
            `configurable.model` and `configurable.thinking_level`.

    Returns:
        ChatGoogleGenerativeAI: Configured model instance, defaulting to module-level MODEL.
    """
    configurable: dict[str, Any] = config.get("configurable", {}) if config else {}
    requested_model: str = str(configurable.get("model") or "").strip() or DEFAULT_LLM_MODEL
    default_thinking: str = str(LLM_CONFIG.get("thinking_level", "medium")).strip()
    requested_thinking: str = str(configurable.get("thinking_level") or "").strip() or default_thinking

    if requested_model == DEFAULT_LLM_MODEL and requested_thinking == default_thinking:
        return MODEL

    cache_key: str = f"{requested_model}:{requested_thinking}"
    with _MODEL_CACHE_LOCK:
        if cache_key not in _MODEL_CACHE:
            model_kwargs: dict[str, Any] = {
                **LLM_CONFIG,
                "model": requested_model,
                "thinking_level": requested_thinking,
            }
            _MODEL_CACHE[cache_key] = ChatGoogleGenerativeAI(**model_kwargs)
        return _MODEL_CACHE[cache_key]


def set_rag_engine(rag_engine: RAGEngine) -> None:
    """Set the centralized RAGEngine instance across the core pipeline.

    Args:
        rag_engine (RAGEngine): The active RAGEngine instance to configure.
    """
    global RAG_ENGINE
    RAG_ENGINE = rag_engine


def ingestion_node(
    state: State,
    config: RunnableConfig,
) -> dict[str, Any]:
    """Execute document ingestion pipeline on the centralized RAGEngine.

    Args:
        state (State): Current graph state.
        config (RunnableConfig): Runtime configuration providing optional path overrides.

    Returns:
        dict[str, Any]: Empty state update.

    Raises:
        MyException: If document ingestion fails.
        WorkflowCancelledError: If execution is cancelled.
    """
    try:
        _raise_if_cancelled(config)
        configurable: dict[str, Any] = config.get("configurable", {})
        files_dirpath: Path | str = configurable.get("files_dirpath", DOCUMENTS_DIRPATH)
        persist_dirpath: Path | str = configurable.get("persist_dirpath", PERSIST_DIRPATH)

        RAG_ENGINE.update_paths(
            files_dirpath=files_dirpath,
            persist_dirpath=persist_dirpath,
        )
        RAG_ENGINE.run_ingestion_pipeline()
        _raise_if_cancelled(config)
        return {}
    except WorkflowCancelledError:
        raise
    except Exception as e:
        logging.error(f"Failed to execute ingestion_node: {e}")
        raise MyException(e, sys) from e


def rag_query_rewriting_node(
    state: State,
    config: RunnableConfig | None = None,
) -> dict[str, Any]:
    """Rewrite conversational user query into a coherent semantic query optimized for dense vector retrieval.

    Args:
        state (State): Current graph state containing the user query.
        config (RunnableConfig | None): Runtime configuration for tracing propagation.

    Returns:
        dict[str, Any]: State update containing rewritten_rag_query.

    Raises:
        MyException: If query rewriting fails.
        WorkflowCancelledError: If execution is cancelled.
    """
    try:
        _raise_if_cancelled(config)
        query: str = state.get("query", "")
        if not query:
            return {"rewritten_rag_query": ""}

        llm_model: ChatGoogleGenerativeAI = get_llm_model(config)
        structured_rag_query_rewriting_model: Runnable[Any, Any] = llm_model.with_structured_output(
            schema=RAGQueryRewritingSchema
        )
        rewrite_chain = (RAG_QUERY_REWRITING_PROMPT_TEMPLATE | structured_rag_query_rewriting_model).with_config(
            run_name="rag_query_rewriting"
        )

        result: Any = rewrite_chain.invoke({"query": query}, config=config)
        _raise_if_cancelled(config)
        rewritten_rag_query: str = resolve_field(result, "rewritten_query", default=query)
        return {"rewritten_rag_query": rewritten_rag_query}

    except WorkflowCancelledError:
        raise
    except Exception as e:
        logging.error(f"Failed to execute rag_query_rewriting_node: {e}")
        raise MyException(e, sys) from e


def retrieval_node(
    state: State,
    config: RunnableConfig | None = None,
) -> dict[str, Any]:
    """Retrieve relevant context for the query using the centralized RAGEngine.

    Args:
        state (State): Current graph state containing the query or rewritten_rag_query.
        config (RunnableConfig | None): Runtime configuration for tracing propagation.

    Returns:
        dict[str, Any]: State update containing formatted context.

    Raises:
        MyException: If vector retrieval fails.
        WorkflowCancelledError: If execution is cancelled.
    """
    try:
        _raise_if_cancelled(config)
        query: str = state.get("rewritten_rag_query") or state.get("query", "")
        configurable: dict[str, Any] = config.get("configurable", {}) if config else {}
        retrieval_k: Any = configurable.get("retrieval_k")
        retrieval_alpha: Any = configurable.get("retrieval_alpha")
        retrieval_rrf_k: Any = configurable.get("retrieval_rrf_k")
        retriever: BaseRetriever = RAG_ENGINE.get_retriever(
            k=int(retrieval_k) if retrieval_k is not None else None,
            alpha=float(retrieval_alpha) if retrieval_alpha is not None else None,
            rrf_k=int(retrieval_rrf_k) if retrieval_rrf_k is not None else None,
        )
        retrieval_config: RunnableConfig = {**(config or {}), "run_name": "vectorstore_retrieval"}
        retrieved_documents: list[Document] = retriever.invoke(
            query,
            config=retrieval_config,
        )
        _raise_if_cancelled(config)
        return {
            "retrieved_documents": retrieved_documents,
        }
    except WorkflowCancelledError:
        raise
    except Exception as e:
        logging.error(f"Failed to execute retrieval_node: {e}")
        raise MyException(e, sys) from e


def evaluation_node(
    state: State,
    config: RunnableConfig,
) -> dict[str, Any]:
    """Grade all retrieved documents in a single batch into hits, misses, and ambiguous groups.

    Args:
        state (State): Current graph state containing query and retrieved documents.
        config (RunnableConfig): Runtime configuration providing grading thresholds.

    Returns:
        dict[str, Any]: State update containing hit, miss, and ambiguous document groups.

    Raises:
        MyException: If document grading fails.
        WorkflowCancelledError: If execution is cancelled.
    """
    try:
        _raise_if_cancelled(config)
        retrieved_documents: list[Document] = state.get("retrieved_documents", [])
        if not retrieved_documents:
            return {
                "hit_documents": [],
                "miss_documents": [],
                "ambiguous_documents": [],
                "rag_context": "",
            }

        llm_model: ChatGoogleGenerativeAI = get_llm_model(config)
        structured_evaluation_model: Runnable[Any, Any] = llm_model.with_structured_output(schema=EvaluationSchema)
        eval_runnable = EVALUATION_PROMPT_TEMPLATE | structured_evaluation_model
        evaluation_chain: Runnable[dict[str, Any], Any] = eval_runnable.with_config(run_name="evaluation")

        configurable: dict[str, Any] = config.get("configurable", {}) if config else {}
        hit_min_threshold: float = float(configurable.get("hit_min_threshold", HIT_MIN_THRESHOLD))
        miss_max_threshold: float = float(configurable.get("miss_max_threshold", MISS_MAX_THRESHOLD))

        # Dynamically compile scoring rubric using runtime configurable thresholds
        scoring_rubric: str = build_scoring_rubric(
            hit_min_threshold=hit_min_threshold,
            miss_max_threshold=miss_max_threshold,
        )

        numbered_chunks: list[str] = []
        for index, document in enumerate(retrieved_documents, start=1):
            doc_text = getattr(document, "page_content", str(document))
            numbered_chunks.append(f"[Document {index}]\n{doc_text}")
        documents_text: str = "\n\n".join(numbered_chunks)

        result: EvaluationSchema = evaluation_chain.invoke(
            input={
                "query": state.get("query", ""),
                "documents_text": documents_text,
                "scoring_rubric": scoring_rubric,
            },
            config=config,
        )
        _raise_if_cancelled(config)

        evaluations: list[DocumentGrade] = getattr(result, "evaluations", []) or []
        score_map: dict[int, float] = {}
        for item in evaluations:
            if getattr(item, "document_index", None) is not None:
                score_map[item.document_index] = float(item.score)

        hit_documents: list[Document] = []
        miss_documents: list[Document] = []
        ambiguous_documents: list[Document] = []

        # Calibrate documents into 3-tier relevance buckets based on rubric score thresholds
        for index, document in enumerate(retrieved_documents, start=1):
            score: float = score_map.get(index, 0.0)
            document.metadata["score"] = score

            if score >= hit_min_threshold:
                hit_documents.append(document)
            elif score <= miss_max_threshold:
                miss_documents.append(document)
            else:
                ambiguous_documents.append(document)

        # Filter out misses; retain hits and ambiguous documents as usable RAG context
        rag_context: str = "\n\n".join([document.page_content for document in (hit_documents + ambiguous_documents)])
        return {
            "hit_documents": hit_documents,
            "miss_documents": miss_documents,
            "ambiguous_documents": ambiguous_documents,
            "rag_context": rag_context,
        }

    except WorkflowCancelledError:
        raise
    except Exception as e:
        logging.error(f"Failed to execute evaluation_node: {e}")
        raise MyException(e, sys) from e


def web_query_rewriting_node(
    state: State,
    config: RunnableConfig | None = None,
) -> dict[str, Any]:
    """Rewrite conversational query into search-optimized keywords for web search.

    Args:
        state (State): Current graph state containing the user query.
        config (RunnableConfig | None): Runtime configuration for tracing propagation.

    Returns:
        dict[str, Any]: State update containing rewritten_query.

    Raises:
        MyException: If query rewriting fails.
        WorkflowCancelledError: If execution is cancelled.
    """
    try:
        _raise_if_cancelled(config)
        query: str = state.get("query", "")
        if not query:
            return {"rewritten_query": ""}

        llm_model: ChatGoogleGenerativeAI = get_llm_model(config)
        structured_web_query_rewriting_model: Runnable[Any, Any] = llm_model.with_structured_output(
            schema=WebQueryRewritingSchema
        )
        rewrite_chain = (WEB_QUERY_REWRITING_PROMPT_TEMPLATE | structured_web_query_rewriting_model).with_config(
            run_name="web_query_rewriting"
        )

        result: Any = rewrite_chain.invoke({"query": query}, config=config)
        _raise_if_cancelled(config)
        rewritten_query: str = resolve_field(result, "rewritten_query", default=query)
        return {"rewritten_query": rewritten_query}

    except WorkflowCancelledError:
        raise
    except Exception as e:
        logging.error(f"Failed to execute web_query_rewriting_node: {e}")
        raise MyException(e, sys) from e


def web_search_node(
    state: State,
    config: RunnableConfig | None = None,
) -> dict[str, Any]:
    """Execute web search to augment context when retrieved documents are insufficient.

    Args:
        state (State): Current graph state containing the user query, rewritten_query, and context.
        config (RunnableConfig | None): Runtime configuration for tracing propagation.

    Returns:
        dict[str, Any]: State update containing updated context with web search results.

    Raises:
        MyException: If web search execution fails.
        WorkflowCancelledError: If execution is cancelled.
    """
    try:
        _raise_if_cancelled(config)
        query: str = state.get("rewritten_query") or state.get("query", "")
        search_config: RunnableConfig = {**(config or {}), "run_name": "duckduckgo_web_search"}
        search_result: dict[str, Any] = web_search.invoke(
            {"search_query": query},
            config=search_config,
        )
        _raise_if_cancelled(config)
        web_content: str = str(search_result.get("response", "")).strip()

        return {"web_search_context": web_content}

    except WorkflowCancelledError:
        raise
    except Exception as e:
        logging.error(f"Failed to execute web_search_node: {e}")
        raise MyException(e, sys) from e


def generation_node(
    state: State,
    config: RunnableConfig | None = None,
) -> dict[str, Any]:
    """Node that generates the final response using refined context and query.

    Args:
        state (State): Current graph state containing refined_context and query.
        config (RunnableConfig | None): Runtime configuration for tracing propagation.

    Returns:
        dict[str, Any]: State update containing the model response.

    Raises:
        MyException: If generation chain fails.
        WorkflowCancelledError: If execution is cancelled.
    """
    try:
        _raise_if_cancelled(config)
        llm_model: ChatGoogleGenerativeAI = get_llm_model(config)
        generation_runnable = GENERATION_PROMPT_TEMPLATE | llm_model | PARSER
        generation_chain: Runnable[dict[str, Any], str] = generation_runnable.with_config(run_name="llm_generation")

        model_response: str = generation_chain.invoke(
            {
                "refined_context": state.get("refined_context", ""),
                "query": state.get("query", ""),
            },
            config=config,
        )
        _raise_if_cancelled(config)
        return {"response": model_response}

    except WorkflowCancelledError:
        raise
    except Exception as e:
        logging.error(f"Failed to execute generation_node: {e}")
        raise MyException(e, sys) from e


def refinement_node(
    state: State,
    config: RunnableConfig | None = None,
) -> dict[str, Any]:
    """Refine combined RAG and Web search context into dense, query-relevant context.

    Args:
        state (State): Current graph state containing query, rag_context, and web_search_context.
        config (RunnableConfig | None): Runtime configuration for tracing propagation.

    Returns:
        dict[str, Any]: State update containing refined_context.

    Raises:
        MyException: If context refinement fails.
        WorkflowCancelledError: If execution is cancelled.
    """
    try:
        _raise_if_cancelled(config)
        query: str = state.get("query", "")
        rag_context: str = state.get("rag_context", "")
        web_search_context: str = state.get("web_search_context", "")

        combined_context: str = f"{rag_context}\n\n{web_search_context}".strip()
        if not combined_context:
            return {"refined_context": ""}

        llm_model: ChatGoogleGenerativeAI = get_llm_model(config)
        structured_refinement_model: Runnable[Any, Any] = llm_model.with_structured_output(schema=RefinementSchema)
        refinement_runnable = REFINEMENT_PROMPT_TEMPLATE | structured_refinement_model
        refinement_chain: Runnable[dict[str, Any], Any] = refinement_runnable.with_config(run_name="context_refinement")

        result: Any = refinement_chain.invoke(
            {
                "combined_context": combined_context,
                "query": query,
            },
            config=config,
        )
        _raise_if_cancelled(config)

        refined_context: str = resolve_field(result, "refined_context")
        return {"refined_context": refined_context}

    except WorkflowCancelledError:
        raise
    except Exception as e:
        logging.error(f"Failed to execute refinement_node: {e}")
        raise MyException(e, sys) from e


__all__: list[str] = [
    "evaluation_node",
    "generation_node",
    "get_llm_model",
    "ingestion_node",
    "rag_query_rewriting_node",
    "refinement_node",
    "retrieval_node",
    "set_rag_engine",
    "web_query_rewriting_node",
    "web_search_node",
]
