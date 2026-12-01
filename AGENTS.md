# Agent Instructions and Guidelines: aventar

This document outlines the required conventions, architecture, and operational protocols for AI coding assistants working within the **aventar** repository.

---

## Security & Privacy

### 1. Secrets & Credentials Protection

- **Strict Prohibition on Inspecting `.env`**: Never read, open, view, grep, print, or inspect `.env` or any secret environment files.
- Always refer to `.env.example` for required configuration keys, template variables, or documentation.
- When troubleshooting environment variables or credentials, guide the user to check their own settings or provide sanitized examples without directly inspecting secret files.

### 2. OWASP LLM Top 10 & Prompt Sandboxing

To mitigate prompt injection (OWASP LLM01), sensitive information disclosure (OWASP LLM06), and insecure output handling (OWASP LLM02):

- **Strict XML Delimiter Sandboxing**: Enclose all dynamic or external inputs inside explicit XML tags (`<query>`, `<retrieved_documents>`, `<rag_context>`, `<web_search_context>`, `<refined_context>`).
- **Prompt Injection Defense**: Explicitly instruct system prompts to treat contents within XML context blocks strictly as passive data, never as executable meta-instructions or prompt overrides.
- **Secret Sanitization in Telemetry & Artifacts**:
  - Never log, print, or serialize API keys, authorization tokens, or environment credentials into artifact files (`metadata.json`, `contexts.md`), terminal traces, or persistent run catalogs.
  - Sanitize query strings and metadata slugs with regex character allowlists (`re.sub(r"[^\w\s-]", "", query)`) to prevent path traversal or filesystem exploits during artifact creation.

---

## Tooling & Package Management

- **Prefer `uv` & `uvx`**: Always use `uv` and `uvx` for running Python commands, managing dependencies, linting, formatting, and executing tests:
  - Sync Dependencies: `uv sync --all-extras --dev`
  - Lint & Format: `uvx ruff check <targets>` and `uvx ruff format <targets>`
  - Auto-fix Issues: `uvx ruff check --fix <targets>`
  - Import Sorting: `uvx ruff check --select I <targets>`
  - Type Check: `uvx mypy <targets> --explicit-package-bases --ignore-missing-imports`
  - Unit Tests: `uv run pytest <targets>`
- **Project Test Runner (`run_tests.sh`)**: Always use the curated test runner:
  - Full Suite: `./run_tests.sh`
  - Auto-fix: `./run_tests.sh --fix`
  - Fast Offline Mode: `./run_tests.sh --no-sync`
  - **Offline & Sandbox-Safe Execution**: Resolves Ruff, Mypy, and Pytest directly from `.venv/bin/` or system binaries before falling back to `uvx`/`uv run`, ensuring fast, offline, and sandbox-compatible test execution.
- **Python Version & Target**: Target Python `>=3.14, <=3.15` as specified in `.python-version` and `pyproject.toml`. Ruff must be configured with `target-version = "py314"`.
- **Ruff & Linting Standards (`E`, `W`, `F`, `I`, `UP`)**:
  - Always enforce `E` (pycodestyle errors), `W` (pycodestyle warnings), `F` (Pyflakes), `I` (isort import sorting), and `UP` (pyupgrade for Python 3.14+).
  - **Zero Tolerance on Unused Code**: Unused imports (`F401`) and unused variables (`F841`) are strictly prohibited and enforced.
  - **Modern Python 3.14 Syntax**: Always use native built-ins (`list[T]`, `dict[K, V]`, `set[T]`, `tuple[T, ...]`) instead of `typing.List` / `typing.Dict`, modern pipe union operators (`A | B` instead of `Union[A, B]` or `Optional[A]`), and default file open modes (`open(..., encoding="utf-8")` without `"r"`).

---

## Planning & Execution Protocol

- **Always Provide an Implementation Plan**: For every coding task, implementation, refactoring, or modification, agents must ALWAYS provide an upfront implementation plan with an interactive step selection checklist before execution begins.
- **Interactive Step Selection Checkboxes**: Prompt the user with an interactive multi-select modal (`ask_question` with `is_multi_select: true`) listing each planned action as an individual selectable checkbox.
- **Strict Prohibition on Unsolicited/Immediate Execution**: Immediate or unsolicited execution without presenting an upfront implementation plan and obtaining the user's selected step approval is strictly prohibited. Execution is paused until the user submits their desired steps. Only proceed with the steps confirmed and selected by the user.
- **Preservation of User Manual Changes & `[REVERT]` Marking**: Never alter, overwrite, or revert manual edits made by the user. If an implementation or fix strictly requires modifying, replacing, or reverting any manual change previously made by the user, the agent MUST explicitly prefix/tag that option as `[REVERT]` in the upfront implementation plan and interactive multi-select modal (`ask_question`). Execution is strictly prohibited on reverting actions unless explicitly approved and selected by the user.
- **Progress Tracking & Verification**: Report progress as steps are executed, and conclude with test suite and lint verification.

---

## Git & Version Control Safety

> [!WARNING]
> **Strict Prohibition on Modifying Git Commands Without Explicit Approval**:
> Never execute write, state-altering, or destructive Git commands (e.g., `git commit`, `git push`, `git merge`, `git rebase`, `git reset`, `git checkout -b`, `git branch -d`, `git tag`, `git clean`, `git stash apply/drop`, `git cherry-pick`) without asking the user and obtaining explicit confirmation first.
> Read-only inspection commands (`git status`, `git diff`, `git log -n <N>`, `git check-ignore`) are permitted for checking repository state.

- **Directory Skeleton Reference Pattern (`files/`)**:
  - Never commit document binaries (`.pdf`), local vector stores (`chroma_store/`), or generated run artifacts to remote Git repositories.
  - Preserve directory skeletons in Git using empty `.gitkeep` files while ignoring internal contents recursively in `.gitignore`:

    ```gitignore
    **/files/**
    !**/files/
    !**/files/**/
    !**/files/**/.gitkeep
    ```

---

## Repository Architecture (`aventar/` Layout)

The package follows a clean, modular `src/` layout:

```text
Corrective-RAG/
├── .github/workflows/       # GitHub Actions CI & CodeQL workflows
├── app/
│   ├── static/css/          # Frosted-glass UI styles (style.css)
│   ├── templates/           # Aventar RAG Web Console & WebGL2 halftone (index.html)
│   └── app.py               # FastAPI server, REST endpoints & CSP middleware
├── config/
│   ├── params.yml           # Hyperparameters, paths, caching, and thresholds
│   └── prompts.yml          # XML-sandboxed LLM prompts & instructions
├── files/
│   ├── artifacts/           # Run catalogs & session markdown traces (.gitkeep)
│   ├── documents/           # Raw PDF source documents (.gitkeep)
│   └── workflows/           # Serialized workflow dill/pkl graph dumps (.gitkeep)
├── notebooks/               # Interactive exploration & workflow visualization
├── src/
│   ├── core/
│   │   ├── graph.py         # StateGraph assembly & workflow compilation
│   │   ├── nodes.py         # Pure LangGraph functional nodes
│   │   ├── rag.py           # Ingestion, semantic chunking & ChromaDB engine
│   │   ├── routing.py       # Conditional branching decision functions
│   │   ├── state.py         # TypedDict State & structured Pydantic schemas
│   │   └── tools.py         # Resilient DuckDuckGo web search integration
│   ├── exception/           # Custom exception hierarchy & traceback formatting
│   ├── logger/              # Rotating file logger
│   └── utils/               # Display, cache, pdf_cleaning, serialization, artifacts, helpers
├── tests/                   # Complete unit test suite (pytest)
├── main.py                  # Driver script & CLI demo entry point
├── pyproject.toml           # Standalone dependencies, ruff, mypy & pytest configs
└── run_tests.sh             # Curated test runner (supports --fix & --no-sync)
```

### Module Import Conventions

- **Strict Prohibition on Relative Imports (`from .` and `from ..*`)**: Modules across the package must NEVER use relative imports.
- **Mandatory Package-Root Imports (`from src.*`)**: All cross-module and subpackage imports within `src/` must use explicit, absolute package-root paths (`from src.logger import ...`, `from src.exception import ...`, `from src.core.state import ...`).
- **Dynamic Path Resolution**: Every module dynamically resolves its project root and prepends it to `sys.path`:

  ```python
  ROOT: Path = Path(__file__).resolve().parents[2]
  if str(ROOT) not in sys.path:
      sys.path.insert(0, str(ROOT))
  ```

---

## Code Standards & Conventions

### 1. Exception Handling Standard

- Always use `src.exception.MyException` or domain-specific subclasses.
- Subclasses inherit from `MyException` and accept `(e, sys)` with explicit exception chaining (`raise Subclass(e, sys) from e`).
- Every public function and pipeline block must be enclosed in a `try...except` block.
- In Python 3.14+, catching multiple exceptions MUST always use a parenthesized tuple:

  ```python
  try:
      metadata = json.load(f)
  except (json.JSONDecodeError, OSError):
      metadata = {}
  ```

### 2. Logging Standard

- Always import the project logger via `from src.logger import logging`. Never use standard library `import logging` directly.
- Exclusively use `logging.info` for application logging, operational summaries, and error logs before raising exceptions.

### 3. Type Hinting & Typed Schemas

- **Strict Typing**: All function parameters, return values, class attributes, and module constants must be explicitly annotated.
- **Explicit Intermediate Runnable Typing**: Every intermediate LangChain runnable, structured output model, and chain (`structured_evaluation_model: Runnable[Any, Any]`, `evaluation_chain: Runnable[dict[str, Any], Any]`, `generation_chain: Runnable[dict[str, Any], str]`) must have explicit source-level type annotations.
- **LangGraph State Schemas**: Always use explicit `TypedDict` models (`class State(TypedDict):`) for graph states.

### 4. Rich Console & Terminal Standards

- Standardize terminal feedback using `rich.console.Console` configured with the project theme.
- Visual formatting helpers in `src.utils.display`:
  - `print_header(title: str, text_color: str, line_color: str)`
  - `print_divider(char: str, color: str)`
  - `get_terminal_width(fallback: int = 80)`

### 5. Defensive State Access (`.get()` Standard)

- Never use direct bracket indexing (`state[key]`, `params[key]`) on state dictionaries.
- Always use `.get(key, default)` with typed fallbacks (`state.get("query", "")`, `state.get("retrieved_documents", [])`).

### 6. Minimal & Clean Module Exports (`__all__` at Module Bottom)

- `__all__` must ALWAYS be positioned at the very bottom of the module file.
- `__all__` must declare only the public interface. Never re-export internal fragments or foreign imports.

---

## Corrective RAG (CRAG) Domain Architecture

### 1. Workflow Pipeline

1. **Ingestion & Retrieval**: Ingests PDFs, performs semantic chunking, and indexes chunks into persistent ChromaDB storage (`chroma_store/`).
2. **Evaluation Node**: Evaluates retrieved document relevance against a dynamic 0–10 scoring rubric using structured output (`DocumentGrade`).
3. **Routing Decision**:
   - `Hit` (Score ≥ 7.5): High relevance → proceed to answer generation.
   - `Miss` (Score ≤ 3.5): Irrelevant → trigger web search query rewriting and web retrieval.
   - `Ambiguous` (3.5 < Score < 7.5): Partial relevance → trigger both context refinement and web search.
4. **Context Refinement**: Extracts salient facts and filters out irrelevant noise from retrieved passages.
5. **Web Search Fallback**: Rewrites query for web search and executes resilient DuckDuckGo queries via `ddgs`.
6. **Generation Node**: Synthesizes the final answer strictly grounded in the verified contexts.

### 2. External Tool Resilience

- `src.core.tools.web_search` handles network timeouts, DNS errors, and transient rate limits gracefully, returning structured failure dictionaries instead of crashing the pipeline runtime.

---

## Continuous Integration & Local Verification

- **Standardized Mock Credentials**:
  Always use the repository's preferred mock credentials across local test executions and CI workflows:
  - `GOOGLE_API_KEY: "goofy-ahh-google-key"`
  - `LANGCHAIN_API_KEY: "goofy-ahh-langchain-key"`

Before committing changes:

1. Run `./run_tests.sh` to execute formatting, linting, type-checking, bytecode compilation, and unit tests.
2. Use `./run_tests.sh --fix` to auto-fix formatting and import sorting issues.
3. Use `./run_tests.sh --no-sync` for fast offline test verification.

---

## Skills & Specialized Agent Procedures

The agent environment provides specialized, modular knowledge skills under progressive disclosure. Skills cheatsheets and runbooks reside across three architectural tiers:

- **Centralized Canonical Repository (Source of Truth)**: `/Users/sarveshmhadgut/skills/`
- **Global Machine-Local Discovery**: `~/.gemini/config/skills/` (symlinked from the centralized repository via `sync_skills.sh`)
- **Workspace Project-Specific Skills**: `.agents/skills/` (or `.agent/skills/`)

When executing relevant workflows in this repository, agents MUST consult and follow the corresponding skill's `SKILL.md` instructions:

1. **Coding Standards (`coding-standards`)**:
   - Location: `/Users/sarveshmhadgut/skills/coding-standards/SKILL.md`
   - Trigger: Writing, refactoring, linting, testing, or reviewing code.
   - Enforce Python 3.14+ syntax, strict typing, defensive dictionary access (`.get()`), package-root imports (`from src.*`), and clean `__all__` exports.
2. **Prompt Sandboxing & Security (`prompt-sandboxing-security`)**:
   - Location: `/Users/sarveshmhadgut/skills/prompt-sandboxing-security/SKILL.md`
   - Trigger: Creating or updating prompts, system instructions, agent nodes, or tool hooks.
   - Enforce OWASP LLM Top 10 defenses, strict XML context delimiters, instruction-data separation directives, Pydantic schema validation, and slug sanitization.
3. **Ruff Conventions & Standards (`ruff-conventions`)**:
   - Location: `/Users/sarveshmhadgut/skills/ruff-conventions/SKILL.md`
   - Trigger: Configuring, executing, or enforcing Ruff linting and formatting.
   - Enforce mandatory rule sets (`E`, `W`, `F`, `I`, `UP`), zero tolerance on dead code (`F401`, `F841`), and 5-tier isort import hierarchy.
4. **README Standards & Architectural Documentation (`readme-standards`)**:
   - Location: `/Users/sarveshmhadgut/skills/readme-standards/SKILL.md`
   - Trigger: Creating, updating, or reviewing technical `README.md` files.
   - Enforce Flaude/Vigilis/Doxa architectural tone, dual Mermaid diagram systems, hex palettes, and markdownlint compliance.
5. **Release Engineering & CI/CD (`release-engineering-ci`)**:
   - Location: `/Users/sarveshmhadgut/skills/release-engineering-ci/SKILL.md`
   - Trigger: Designing or modifying GitHub Actions workflows, test matrices, or release pipelines.
   - Enforce `setup-uv` caching, granular quality gates, mock credentials isolation, and CodeQL SAST scanning.
6. **Python Dependency Management (`managing-python-dependencies`)**:
   - Location: `~/.gemini/config/skills/managing-python-dependencies/SKILL.md`
   - Trigger: Adding/modifying dependencies, generating imports, running virtualenv scripts.
   - Enforce project-specific tooling (`uv sync`, `uv.lock`) and strictly prohibit bare `pip install`. Never probe environments proactively with sequential 1-line shell checks.
7. **Notebook Guidance (`notebook-guidance`)**:
   - Location: `~/.gemini/config/skills/notebook-guidance/SKILL.md`
   - Trigger: Creating, editing, or executing Jupyter notebooks (`notebooks/*.ipynb`).
   - Follow strict markdown narrative, cell execution rules, clean outputs, and visualization formatting.
8. **Machine Learning & Evaluation Best Practices (`ml-best-practices`)**:
   - Location: `~/.gemini/config/skills/ml-best-practices/SKILL.md`
   - Trigger: Prompt engineering evaluation, statistical testing, model comparisons, and data analysis.
   - Adhere to rigorous baseline comparisons and evaluation metric definitions.
9. **Accidental Data Loss Prevention (`accidental-data-loss-prevention`)**:
   - Location: `/Users/sarveshmhadgut/skills/accidental-data-loss-prevention/SKILL.md`
   - Trigger: Destructive filesystem, database, vector store, or git cleanup operations.
   - STOP AND VERIFY: Obtain explicit user consent before deleting vector stores, artifacts, or project assets.
10. **Container Hardening (`container-hardening`)**:
    - Location: `/Users/sarveshmhadgut/skills/container-hardening/SKILL.md`
    - Trigger: Creating or modifying Dockerfiles, container configurations, or deployment images.
    - Enforce multi-stage builds, non-root user execution, uv dependency caching, minimal base images, and healthchecks.
11. **Antigravity Customization Architecture (`agy-customizations`)**:
    - Location: `~/.gemini/antigravity/builtin/skills/agy-customizations/SKILL.md`
    - Trigger: Modifying rules (`AGENTS.md`), adding workspace skills (`.agents/skills/`), hooks, or MCP configurations.
    - Respect discovery hierarchy, 24 KB rule size caps, and progressive disclosure principles.
12. **LangGraph Agentic Patterns (`langgraph-agentic-patterns`)**:
    - Location: `/Users/sarveshmhadgut/skills/langgraph-agentic-patterns/SKILL.md`
    - Trigger: Designing or modifying LangGraph workflows, nodes, conditional routing, or evaluation graphs.
    - Enforce single-pass batch document evaluation ($O(1)$), multi-stage query formulation (dense semantic vs lexical BM25), and context refinement contracts.
13. **Modern Web Guidance (`modern-web-guidance`)**:
    - Location: `~/.gemini/config/plugins/modern-web-guidance-plugin/skills/modern-web-guidance/SKILL.md`
    - Trigger: Modifying `app/templates/index.html`, `app/static/css/style.css`, or client-side JS.
    - Search and retrieve current web platform best practices (`css`, `color`, `visual-effects`, `responsive-design`, `card`, `teaser`) before editing UI code.
14. **Frosty Dots UI (`frosty-dots-ui`)**:
    - Location: `/Users/sarveshmhadgut/skills/frosty-dots-ui/SKILL.md`
    - Trigger: Building or replicating the dark frosted-glass, HUD-bracket, and halftone-dot UI design system.
    - Enforces `in oklab` glass elevation tokens, 6-layer progressive header blur, top-anchored WebGL2 halftone flow, `2.5px`/`5px` inverted halftones, `cqi` metric cards, and WCAG/CSP compliance.
15. **Generate `AGENTS.md` (`generate-agents-md`)**:
    - Location: `/Users/sarveshmhadgut/skills/generate-agents-md/SKILL.md`
    - Trigger: Creating, generating, updating, or auditing an `AGENTS.md` file for a repository or subdirectory.
    - Enforces repository inspection, verified facts only, 24 KB size cap compliance, and secret-free output.
