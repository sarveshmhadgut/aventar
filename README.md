# Aventar – Adaptive Retrieval Evaluation and Web Fallback RAG

---

**Aventar** turns the typical vector-search RAG pipeline into a self-evaluating, adaptive knowledge engine. Instead of relying on a plain retrieve-and-generate loop, it uses LangGraph to orchestrate a corrective agentic workflow—combining rubric-calibrated document grading, autonomous web search fallback, and context refinement—to give you answers that are actually verified, grounded, and complete.

## Table of Contents

- [What Makes It Interesting](#what-makes-it-interesting)
- [The Problem: Why Corrective Architecture Matters](#the-problem-why-corrective-architecture-matters)
- [Features](#features)
- [Tech Stack](#tech-stack)
- [Architecture Deep Dive](#architecture-deep-dive)
  - [High-Level System Architecture](#high-level-system-architecture)
  - [LangGraph Workflow and State Machine](#langgraph-workflow-and-state-machine)
  - [State Schema and Delta Propagation](#state-schema-and-delta-propagation)
- [Core Subsystems Deep Dive](#core-subsystems-deep-dive)
  - [1. Dynamic Ingestion and Deterministic Embedding](#1-dynamic-ingestion-and-deterministic-embedding)
  - [2. Dual-Engine Query Reformulation](#2-dual-engine-query-reformulation)
  - [3. Calibrated Document Evaluation and Routing Gate](#3-calibrated-document-evaluation-and-routing-gate)
  - [4. Autonomous Web Search Fallback](#4-autonomous-web-search-fallback)
  - [5. Context Refinement and Synthesis](#5-context-refinement-and-synthesis)
- [Node and Tool Ecosystem](#node-and-tool-ecosystem)
- [How It Works](#how-it-works)
- [Configuration Reference](#configuration-reference)
- [Directory Structure](#directory-structure)
- [Getting Started](#getting-started)
- [Troubleshooting and FAQ](#troubleshooting-and-faq)

## What Makes It Interesting

Under the hood it is a proper LangGraph state machine, so it does significantly more than static retrieval-augmented generation:

- **Adaptive Relevance Rubric**: Evaluates retrieved chunks against calibrated score thresholds ($\text{Hit} \ge 7.5$, $\text{Ambiguous}$, $\text{Miss} \le 3.5$) using structured Pydantic schemas.
- **Autonomous Web Fallback**: Seamlessly rewrites conversational queries into SEO keyword searches and queries DuckDuckGo whenever internal knowledge is insufficient or missing.
- **Distilled Context Refinement**: Strips redundant text, irrelevant passages, and web noise to synthesize a concise, factual context prior to LLM generation.
- **Idempotent Ingestion and Storage**: Ingests PDFs with PyMuPDF, chunks with character splitters, and generates deterministic UUID5 document IDs in Chroma.

## The Problem: Why Corrective Architecture Matters

Standard naive RAG implementations suffer from five major failure modes in production:

| Production Failure Mode | Standard Naive RAG | Corrective RAG Architecture |
| :--- | :--- | :--- |
| **Garbage In, Garbage Out** | Passes irrelevant, tangential vector chunks directly to the LLM context | Evaluator Node with Rubric-based Scoring (`EvaluationSchema`) filters misses |
| **Knowledge Cutoff and Missing Data** | Fails completely or hallucinates when the topic is absent from local store | Autonomous Web Fallback via DuckDuckGo (`web_search_node`) fills knowledge gaps |
| **Context Window Bloat** | Stuffs unrefined document passages into prompt, degrading model reasoning | Refinement Node (`RefinementSchema`) distills only query-critical facts |
| **Brittle Semantic Matching** | Conversational filler degrades vector cosine similarity search | Dual Query Rewriting: dense vector query (`rag_query_rewriting`) and keyword SEO query (`web_query_rewriting`) |
| **Re-indexing Overhead** | Re-embeds identical documents on every pipeline execution | Idempotent Chroma store with deterministic UUIDs and incremental source detection |

## Features

- **Adaptive State Machine**: Orchestrated via LangGraph with conditional routing based on document evaluation.
- **Interactive FastAPI Web Console**: Browser UI (`app/app.py`) with runtime model/effort selection, live threshold sliders, PDF drag-and-drop ingestion, in-flight query cancellation, and security headers (per-request CSP nonces).
- **Rubric-Calibrated Evaluator**: Grades document batches on a 0.0 to 10.0 scale into hits, misses, and ambiguous splits.
- **Dual Query Rewriting**: Separately optimizes conversational questions into semantic vector queries and 3-to-6 keyword SEO web queries.
- **Graceful Web Fallback**: DuckDuckGo web search integration with query simplification and transient network retry handling.
- **Context Refinement**: Distills and de-duplicates combined vector and web search results into a clean knowledge context.
- **Deterministic Vector Store and PDF Cleaning**: Chroma persistence with PyMuPDF extraction, noise cleaning (`pdf_cleaning.py`), and UUID5 idempotent chunk hashing.
- **Multi-Layer TTL Caching**: Thread-safe query, web search, and LLM response caching (`src/utils/cache.py`) with cache-invalidation on document mutations.
- **Full Observability**: Native LangSmith tracing for step-by-step token tracking, latency analysis, and node execution inspection.

## Tech Stack

| Component | Technology | Role |
| :--- | :--- | :--- |
| **Backend** | Python 3.14+, LangGraph | Adaptive graph orchestration engine |
| **Web Console** | FastAPI, Uvicorn, Jinja2 | Interactive control console and REST API |
| **LLM** | Google Gemini (`gemini-3.8-flash`, `gemini-4-hydrogen`) | Structured evaluation, query rewriting, and final synthesis |
| **Embeddings** | Google Generative AI Embeddings (`gemini-embedding-2`) | Dense vector document representations |
| **Vector Store** | Chroma (`langchain-chroma`) | Persistent vector database with disk checkpointing |
| **Document Parser** | PyMuPDF (`pymupdf`) | High-speed PDF ingestion, cleaning, and page-level metadata extraction |
| **Tools** | DuckDuckGo (`ddgs` / `duckduckgo-search`) | Live external web search fallback |
| **Caching** | `TTLCache`, LangChain In-Memory/SQLite Cache | Query, web search, and LLM response caching |
| **Configuration** | PyYAML, Pydantic v2 | Declarative hyperparameters and type-safe structured schemas |
| **Observability** | LangSmith (`langchain-core`) | End-to-end execution tracing and run inspection |
| **Package Management** | `uv`, Ruff, MyPy | Deterministic packaging, linting, and type verification |

## Architecture Deep Dive

### High-Level System Architecture

```mermaid
%%{init: {
  "theme": "base",
  "themeVariables": {
    "edgeLabelBackground": "transparent",
    "lineColor": "#C7C6F5"
  }
}}%%
graph TD
    subgraph CLI ["Client & Web Console Layer"]
        USER["CLI Driver<br/>(main.py)"]
        WEB_UI["FastAPI Web Console<br/>(app/app.py)"]
    end

    subgraph ENGINE ["LangGraph Orchestration Engine (src/core/graph.py)"]
        INGEST_NODE["Ingestion Node<br/>(src/core/nodes.py)"]
        REWRITE_RAG["RAG Query Rewriting Node<br/>(src/core/nodes.py)"]
        RETRIEVE_NODE["Retrieval Node<br/>(src/core/nodes.py)"]
        EVAL_NODE["Evaluation Node<br/>(Grading Rubric 0.0 - 10.0)"]
        REWRITE_WEB["Web Query Rewriting Node<br/>(SEO Keyword Synthesizer)"]
        SEARCH_NODE["Web Search Node<br/>(DuckDuckGo Engine)"]
        REFINE_NODE["Refinement Node<br/>(Context Distillation)"]
        GEN_NODE["Generation Node<br/>(Final LLM Synthesis)"]
    end

    subgraph RETRIEVAL_CORE ["RAG & Vector Core (src/core/rag.py)"]
        PYMUPDF_PARSER["PyMuPDF Parser<br/>(files/documents/*.pdf)"]
        RECURSIVE_SPLIT["RecursiveCharacterTextSplitter<br/>(chunk_size=1000, overlap=200)"]
        CHROMA_DB[("Chroma Vector Store<br/>(chroma_store/)")]
        GEMINI_EMBED["Google Generative AI Embeddings<br/>(gemini-embedding-2)"]
    end

    subgraph EXTERNAL_TOOLS ["External Tools & Fallback (src/core/tools.py)"]
        DDG_SEARCH["DuckDuckGo Search Engine<br/>(DDGS / ddgs.text())"]
    end

    subgraph TELEMETRY ["Telemetry & Observability"]
        LANGSMITH_TRACE["LangSmith Tracing<br/>(LANGCHAIN_TRACING_V2=true)"]
        LOGGING_SYS["Rotating File & Console Logger<br/>(src/logger/__init__.py)"]
    end

    USER --> INGEST_NODE
    USER --> REWRITE_RAG
    WEB_UI --> INGEST_NODE
    WEB_UI --> REWRITE_RAG
    INGEST_NODE --> PYMUPDF_PARSER
    PYMUPDF_PARSER --> RECURSIVE_SPLIT
    RECURSIVE_SPLIT --> GEMINI_EMBED
    GEMINI_EMBED --> CHROMA_DB

    REWRITE_RAG --> RETRIEVE_NODE
    RETRIEVE_NODE --> CHROMA_DB
    CHROMA_DB --> EVAL_NODE

    EVAL_NODE -->|"All Chunks Hit - Score >= 7.5"| REFINE_NODE
    EVAL_NODE -->|"Miss <= 3.5 or Ambiguous Chunks"| REWRITE_WEB

    REWRITE_WEB --> SEARCH_NODE
    SEARCH_NODE --> DDG_SEARCH
    DDG_SEARCH --> REFINE_NODE

    REFINE_NODE --> GEN_NODE

    ENGINE -.-> LANGSMITH_TRACE
    ENGINE -.-> LOGGING_SYS

    style CLI fill:#000,stroke:#7CD6FF,stroke-dasharray: 4 4,color:#7CD6FF
    style ENGINE fill:#000,stroke:#B5A3FF,color:#B5A3FF
    style RETRIEVAL_CORE fill:#000,stroke:#80FFEA,color:#80FFEA
    style EXTERNAL_TOOLS fill:#000,stroke:#FDE6B0,color:#FDE6B0
    style TELEMETRY fill:#000,stroke:#FFA2B8,color:#FFA2B8

    classDef clientNode fill:#7CD6FF22,stroke:#7CD6FF,color:#F0F0FF;
    classDef orchNode fill:#B5A3FF22,stroke:#B5A3FF,color:#FFFFFF;
    classDef storageNode fill:#80FFEA22,stroke:#80FFEA,color:#F0F0FF;
    classDef toolNode fill:#FDE6B022,stroke:#FDE6B0,color:#FFFFFF;
    classDef teleNode fill:#FEB2D922,stroke:#FEB2D9,color:#FFFFFF;

    class USER,WEB_UI clientNode;
    class INGEST_NODE,REWRITE_RAG,RETRIEVE_NODE,EVAL_NODE,REWRITE_WEB,SEARCH_NODE,REFINE_NODE,GEN_NODE orchNode;
    class PYMUPDF_PARSER,RECURSIVE_SPLIT,CHROMA_DB,GEMINI_EMBED storageNode;
    class DDG_SEARCH toolNode;
    class LANGSMITH_TRACE,LOGGING_SYS teleNode;

    linkStyle default stroke:#aaaaaa,stroke-width:1px;
```

### LangGraph Workflow and State Machine

The master state machine is defined and compiled in [src/core/graph.py](src/core/graph.py):

```mermaid
%%{init: {
  "theme": "base",
  "themeVariables": {
    "edgeLabelBackground": "transparent",
    "lineColor": "#aaaaaa"
  }
}}%%
flowchart TD
    __start__([<p>__start__</p>]):::first

    subgraph IngestSub ["ingestion (Document Ingestion Pipeline)"]
        INGESTION["ingestion<br/><i>Extract, Split, Embed PDFs</i>"]
    end

    subgraph RetrievalSub ["retrieval (Dense Semantic Retrieval)"]
        RAG_REWRITE["rag_query_rewriting<br/><i>Dense Vector Query Optimization</i>"]
        RETRIEVAL["retrieval<br/><i>VectorStoreRetriever k=5</i>"]
        EVALUATION["evaluation<br/><i>Batch Grading 0.0 - 10.0 Rubric</i>"]

        RAG_REWRITE --> RETRIEVAL
        RETRIEVAL --> EVALUATION
    end

    ROUTE_INGEST{route_ingestion}
    __start__ --> ROUTE_INGEST
    ROUTE_INGEST -->|"initiate_ingestion"| INGESTION
    ROUTE_INGEST -->|"skip_ingestion"| RAG_REWRITE
    INGESTION --> RAG_REWRITE

    ROUTE_WEB{route_web_search}
    EVALUATION --> ROUTE_WEB

    subgraph FallbackSub ["web_fallback (Autonomous Search Augmentation)"]
        WEB_REWRITE["web_query_rewriting<br/><i>SEO Keyword Extraction</i>"]
        WEB_SEARCH["web_search<br/><i>DuckDuckGo API Retrieval</i>"]

        WEB_REWRITE --> WEB_SEARCH
    end

    subgraph SynthesisSub ["synthesis (Refinement & Generation)"]
        REFINEMENT["refinement<br/><i>Context De-duplication & Distillation</i>"]
        GENERATION["generation<br/><i>Prompt Template + LLM + Parser</i>"]

        REFINEMENT --> GENERATION
    end

    ROUTE_WEB -->|"search_web (Miss or Ambiguous)"| WEB_REWRITE
    WEB_SEARCH --> REFINEMENT
    ROUTE_WEB -->|"refinement (High Confidence Hits Only)"| REFINEMENT

    GENERATION --> __end__
    __end__([<p>__end__</p>]):::last

    style IngestSub fill:#000,stroke:#B5A3FF,color:#C7C6F5
    style RetrievalSub fill:#000,stroke:#B5A3FF,color:#C7C6F5
    style FallbackSub fill:#000,stroke:#B5A3FF,color:#C7C6F5
    style SynthesisSub fill:#000,stroke:#B5A3FF,color:#C7C6F5

    classDef default fill:#B5A3FF,color:#1e1e2e;
    classDef first fill:#AF87FF,color:#1e1e2e;
    classDef last fill:#AF87FF,color:#1e1e2e;
    classDef decisionNode fill:#FCCEA1,color:#1e1e2e;
    classDef actionNode fill:#B5A3FF,color:#1e1e2e;

    class ROUTE_INGEST,ROUTE_WEB decisionNode;
    class INGESTION,RAG_REWRITE,RETRIEVAL,EVALUATION,WEB_REWRITE,WEB_SEARCH,REFINEMENT,GENERATION actionNode;

    linkStyle default stroke:#aaaaaa,stroke-width:1px;
```

### State Schema and Delta Propagation

The centralized state schema is declared as a `TypedDict` in [src/core/state.py](src/core/state.py):

```python
class State(TypedDict):
    """Schema representing the LangGraph workflow state."""

    query: str
    rewritten_rag_query: str
    rewritten_query: str
    retrieved_documents: list[Document]
    hit_documents: list[Document]
    miss_documents: list[Document]
    ambiguous_documents: list[Document]
    web_search_context: str
    rag_context: str
    refined_context: str
    response: str
```

#### How the State Machine Handles Data Mutations

- **Discrete Node Returns**: In LangGraph, each node function receives the global `State` dictionary and returns a partial dictionary containing only the keys it mutates.
- **Granular Classification Buckets**: The `evaluation_node` takes `retrieved_documents` and classifies them into `hit_documents`, `miss_documents`, and `ambiguous_documents`, dynamically updating `rag_context` with only usable context.
- **Context Synthesis Gate**: The `refinement_node` consumes both `rag_context` and `web_search_context`, producing a single unified `refined_context` string passed to `generation_node`.

## Core Subsystems Deep Dive

### 1. Dynamic Ingestion and Deterministic Embedding

Located in [src/core/rag.py](src/core/rag.py):

- **PyMuPDF PDF Parsing**: Extracts text from PDF files located in `files/documents/` while preserving page-level metadata (`page`, `source`, `word_count`, `character_count`).
- **Deterministic Chunk IDs**: Splits text using `RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)` and computes deterministic UUID5 hashes based on the chunk content (`generate_uuid(name=split.page_content, as_hex=True)`).
- **Incremental Source Detection**: When `use_existing: True`, `get_indexed_sources()` inspects existing vector store metadata. It only embeds newly detected PDFs without re-indexing existing documents.

### 2. Dual-Engine Query Reformulation

Located in [src/core/nodes.py](src/core/nodes.py):

The system recognizes that vector cosine similarity and search engine indexers require fundamentally different query structures:

- **Vector Optimization (`rag_query_rewriting_node`)**: Uses `RAGQueryRewritingSchema` to strip conversational fluff while maintaining grammatical context and exact technical acronyms optimized for dense vector cosine similarity.
- **SEO Keyword Synthesis (`web_query_rewriting_node`)**: Uses `WebQueryRewritingSchema` to formulate 3 to 6 high-intent keyword terms stripped of stop words, punctuation, and filler phrases, ideal for search engine queries.

```python
class WebQueryRewritingSchema(BaseModel):
    rewritten_query: str = Field(
        description="Search-engine-optimized keyword query consisting of 3 to 6 high-intent search terms."
    )
```

### 3. Calibrated Document Evaluation and Routing Gate

Located in [src/core/nodes.py](src/core/nodes.py) and [src/core/routing.py](src/core/routing.py):

- **Scoring Rubric**: Evaluates all retrieved passages in a single structured batch call (`EvaluationSchema`), assigning calibrated scores from $0.0$ to $10.0$.
  - **Hit ($\ge 7.5$)**: Directly addresses the query with authoritative factual context.
  - **Ambiguous ($3.5 < \text{score} < 7.5$)**: Tangentially related or incomplete context.
  - **Miss ($\le 3.5$)**: Irrelevant, off-topic, or conflicting context.
- **Deterministic Routing**: In `route_web_search(state)`:
  - If any document is classified as a miss or ambiguous, or if no hit documents exist, the state machine routes to `web_query_rewriting` $\rightarrow$ `web_search`.
  - If all retrieved documents meet or exceed the hit threshold, the pipeline bypasses external web search and transitions directly to `refinement`.

### 4. Autonomous Web Search Fallback

Located in [src/core/tools.py](src/core/tools.py):

- **DuckDuckGo Integration**: Uses `DDGS` to retrieve live web snippets (`region: us-en`, `max_results: 5`).
- **Algorithmic Query Simplification**: Strips natural language question prefixes (e.g. `How does...`, `What is...`) if the initial query fails to return results.
- **Graceful Network Degradation**: Intercepts transient DNS failures, rate limits (HTTP 429), and connection timeouts without crashing the LangGraph execution, returning an empty search context to let the pipeline degrade gracefully.

### 5. Context Refinement and Synthesis

Located in [src/core/nodes.py](src/core/nodes.py):

- **Context Distillation (`refinement_node`)**: Rather than concatenating raw vector documents and raw HTML search results, the refinement node invokes Gemini with `RefinementSchema` to synthesize a concise, de-duplicated factual brief.
- **Final Generation (`generation_node`)**: The generation prompt receives only the refined context and the original query, ensuring the final response is strictly grounded without hallucinated artifacts.

## Node and Tool Ecosystem

| Node / Tool | Implementation | File | Purpose | Why Not Naive Execution? |
| :--- | :--- | :--- | :--- | :--- |
| `ingestion` | `RAGEngine.run_ingestion_pipeline` | [rag.py](src/core/rag.py) | Ingests, chunks, and persists documents | Generates deterministic UUID5 hashes to prevent duplicate vectors |
| `rag_query_rewriting` | `MODEL.with_structured_output` | [nodes.py](src/core/nodes.py) | Reformulates query for vector retrieval | Conversational questions score poorly on cosine similarity |
| `retrieval` | `VectorStoreRetriever.invoke` | [nodes.py](src/core/nodes.py) | Fetches top-$k$ nearest document splits | Pulls relevant local knowledge candidates into graph state |
| `evaluation` | `EvaluationSchema` batch rubric | [nodes.py](src/core/nodes.py) | Grades chunks from 0.0 to 10.0 | Prevents hallucination by filtering out unverified context |
| `web_query_rewriting` | `WebQueryRewritingSchema` | [nodes.py](src/core/nodes.py) | Formulates 3-6 keyword SEO terms | Search engines penalize conversational paragraphs |
| `web_search` | `DDGS().text()` via `web_search` tool | [tools.py](src/core/tools.py) | Fetches live web snippets | Recovers when local documentation has missing or outdated facts |
| `refinement` | `RefinementSchema` structured output | [nodes.py](src/core/nodes.py) | De-duplicates & distills context | Removes promotional fluff and conflicting snippets |
| `generation` | `GENERATION_PROMPT_TEMPLATE \| MODEL` | [nodes.py](src/core/nodes.py) | Synthesizes final response | Formulates an accurate, grounded answer for the user |

## How It Works

Imagine you ask: *"How does Reinforcement Learning from Human Feedback (RLHF) work?"*

1. **Ingestion Gate (`route_ingestion`)**: The workflow checks if the Chroma vector store already exists in `chroma_store/`. If found and `use_existing: true`, it bypasses ingestion; otherwise, it parses and indexes all PDFs in `files/documents/`.
2. **Dense Query Optimization (`rag_query_rewriting`)**: Gemini transforms the input into an optimized semantic search query, e.g.: *"Reinforcement Learning from Human Feedback RLHF reward modeling policy optimization PPO mechanism"*.
3. **Vector Retrieval (`retrieval`)**: The retriever fetches the top-$k$ document chunks ($k=5$) from the Chroma store.
4. **Calibrated Batch Grading (`evaluation`)**: The evaluation node scores each retrieved chunk against the rubric:
   - Chunk 1: Score $8.5$ $\rightarrow$ Classified as **Hit**.
   - Chunk 2: Score $4.0$ $\rightarrow$ Classified as **Ambiguous** (mentions policy optimization broadly, but lacks RLHF specifics).
   - Chunk 3: Score $2.0$ $\rightarrow$ Classified as **Miss** (discusses unrelated supervised fine-tuning metrics).
5. **Conditional Branching (`route_web_search`)**: Because ambiguous and miss chunks were detected, the router determines internal knowledge is incomplete and activates `web_query_rewriting`.
6. **SEO Search Fallback (`web_query_rewriting` and `web_search`)**:
   - The query rewriter condenses the intent into: `"RLHF reinforcement learning human feedback reward model"`.
   - DuckDuckGo returns live, authoritative web snippets describing the standard three-phase RLHF process.
7. **Context Refinement (`refinement`)**: Combines Chunk 1, Chunk 2, and the DuckDuckGo snippets, stripping duplicate definitions and formatting a compact knowledge brief.
8. **Final Synthesis (`generation`)**: Gemini generates a comprehensive, well-structured explanation strictly grounded in the refined context.

## Configuration Reference

The application is configured through [config/params.yml](config/params.yml) and [config/prompts.yml](config/prompts.yml):

```yaml
llm:
  model: "gemini-3.8-flash"
  thinking_level: "medium"
  max_output_tokens: 5000

embeddings:
  model: "gemini-embedding-2"

document_splitting:
  chunk_size: 1000
  chunk_overlap: 200

retriever:
  search_type: "similarity"
  k: 5

evaluation:
  hit_min_threshold: 7.5
  miss_max_threshold: 3.5

paths:
  files_dir: "files"
  artifacts_dir: "artifacts"
  max_artifacts_runs: 50
  persist_directory: "chroma_store"
  use_existing_store: true

tracing:
  enabled: true
  project: "aventar"

web_search:
  region: "us-en"
  max_results: 5

caching:
  enabled: true
  query_ttl_seconds: 900
  query_max_entries: 128
  web_search_ttl_seconds: 600
  web_search_max_entries: 256
  llm_cache_enabled: true
  llm_cache_backend: "memory"
  llm_cache_maxsize: 512
  llm_cache_sqlite_path: "files/cache/llm_cache.db"
  static_max_age_seconds: 31536000
```

## Directory Structure

```text
aventar/
├── app/
│   ├── static/css/
│   │   └── style.css            # Frosted-glass UI styles and halftone shaders
│   ├── templates/
│   │   └── index.html           # Interactive Web Console UI and WebGL2 halftone canvas
│   └── app.py                   # FastAPI server, REST endpoints, and CSP middleware
├── config/
│   ├── params.yml               # Hyperparameters, thresholds, caching, and model configs
│   └── prompts.yml              # XML-sandboxed prompt templates for all workflow nodes
├── files/
│   ├── artifacts/               # Run catalogs and session markdown traces
│   ├── documents/               # Directory for source PDF documents
│   └── workflows/               # Serialized LangGraph workflow dumps
├── src/
│   ├── core/
│   │   ├── graph.py             # LangGraph workflow compilation and entrypoint
│   │   ├── nodes.py             # Execution functions for all pipeline nodes
│   │   ├── rag.py               # RAGEngine, PyMuPDF ingestion, Chroma vector store
│   │   ├── routing.py           # Conditional routing decision functions
│   │   ├── state.py             # State TypedDict and Pydantic schemas
│   │   └── tools.py             # DuckDuckGo web search tool with retry and caching
│   ├── utils/
│   │   ├── artifacts.py         # Run artifact persistence and slug sanitization
│   │   ├── cache.py             # Thread-safe TTLCache and LangChain LLM cache setup
│   │   ├── display.py           # Terminal output formatting and width helpers
│   │   ├── helpers.py           # YAML loading, rubric builder, UUID generator
│   │   ├── pdf_cleaning.py      # PDF text normalization and boilerplate stripping
│   │   └── serialization.py     # Graph serialization utility
│   ├── exception/
│   │   └── __init__.py          # Custom domain exception hierarchy
│   └── logger/
│       └── __init__.py          # Rotating file and console logger
├── chroma_store/                # Persisted Chroma vector database files
├── main.py                      # CLI entrypoint and workflow demonstration
├── pyproject.toml               # Project metadata and dependencies
├── run_tests.sh                 # Curated formatting, lint, type, and pytest runner
└── README.md                    # Project documentation
```

## Getting Started

### 1. Prerequisites and Setup

Clone the repository and sync dependencies using `uv`:

```bash
git clone https://github.com/sarveshmhadgut/aventar.git
cd aventar
uv sync --all-extras --dev
```

### 2. Configure Environment Variables

Create a `.env` file in the project root based on `.env.example`:

```bash
cp .env.example .env
```

Ensure the following API keys are configured:

```env
GOOGLE_API_KEY="your-google-gemini-api-key"
LANGCHAIN_API_KEY="your-langsmith-api-key"
LANGCHAIN_TRACING_V2="true"
LANGCHAIN_PROJECT=aventar
```

> [!NOTE]
> `LANGCHAIN_API_KEY` is optional but strongly recommended for visual execution tracing and node latency inspection.

### 3. Add Source Documents

Place any reference PDF documents into the `files/documents/` directory (or upload them directly in the Web Console):

```bash
mkdir -p files/documents
cp /path/to/your/document.pdf files/documents/
```

### 4. Run the Pipeline

Start the interactive FastAPI Web Console:

```bash
uv run uvicorn app.app:app --reload
```

Or run the CLI pipeline directly using `uv`:

```bash
uv run python main.py
```

#### REST API Endpoints

- `GET /` — Interactive Web Console UI
- `GET /health` — Service and vector store telemetry
- `POST /api/query` — Execute the CRAG pipeline (`model`, `thinking_level`, `retrieval_k`, thresholds, `bypass_cache`, `request_id`)
- `POST /api/query/cancel` — Signal cancellation for an active `request_id`
- `GET /api/documents` — List indexed PDF sources
- `POST /api/upload` — Upload and index a PDF document (up to 50 MB)
- `DELETE /api/documents/{filename}` — Remove a PDF document and its vectors
- `POST /api/reindex` — Rebuild the Chroma index with optional `chunk_size` and `chunk_overlap`
- `GET /api/cache/stats` and `POST /api/cache/clear` — Inspect or clear runtime caches

To invoke the compiled graph programmatically:

```python
from src.core.graph import workflow

state_input = {"query": "How does Reinforcement Learning from Human Feedback (RLHF) work?"}

result = workflow.invoke(state_input)
print(result["response"])
```

## Troubleshooting and FAQ

### Automatic Web Search Trigger Conditions

If any retrieved chunk scores below `hit_min_threshold` ($7.5$) or between $3.5$ and $7.5$, the pipeline treats local context as incomplete and automatically falls back to web search. You can tune these thresholds in `config/params.yml`.

### Forcing Document Re-indexing

Set `use_existing_store: false` under `paths` in `config/params.yml`, or pass `configurable={"use_existing": False}` in the `RunnableConfig` when invoking the workflow:

```python
workflow.invoke(
    {"query": "Your question"},
    config={"configurable": {"use_existing": False}},
)
```

### Handling Search Rate Limits and Timeouts

The `web_search` tool in `src/core/tools.py` catches network timeouts, connection errors, and HTTP 429 rate limits gracefully. Instead of terminating the pipeline, it logs a warning and returns an empty search context, allowing `refinement_node` and `generation_node` to complete using available local context.
