"""
rag.py: Vector store management, embeddings, RAG chains, and class-based RAGEngine.
"""

import re
import sys
from pathlib import Path
from typing import Any

import pymupdf
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_community.retrievers import BM25Retriever
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_core.vectorstores import VectorStoreRetriever
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

ROOT: Path = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.exception import (
    ConfigurationError,
    DocumentParsingError,
    EmbeddingError,
    MyException,
    ValidationError,
)
from src.logger import logging
from src.utils.display import get_terminal_width
from src.utils.helpers import generate_uuid, load_yaml_file
from src.utils.pdf_cleaning import clean_pdf

try:
    load_dotenv()

    WIDTH: int = get_terminal_width()

    CONFIG_DIRPATH: Path = (ROOT / "config").resolve()
    PARAMS_FILEPATH: Path = (CONFIG_DIRPATH / "params.yml").resolve()
    PARAMS: dict[str, Any] = load_yaml_file(PARAMS_FILEPATH)

    PATHS_CONFIG: dict[str, Any] = PARAMS.get("paths", {})
    FILES_DIRNAME: str = str(PATHS_CONFIG.get("files_dir", "files"))
    PERSIST_DIRNAME: str = str(PATHS_CONFIG.get("persist_directory", "chroma_store"))

    DOCUMENTS_DIRPATH: Path = (ROOT / FILES_DIRNAME / "documents").resolve()
    PERSIST_DIRPATH: Path = (ROOT / PERSIST_DIRNAME).resolve()

    SPLIT_CONFIG: dict[str, Any] = PARAMS.get("document_splitting", {})
    CHUNK_SIZE: int = int(SPLIT_CONFIG.get("chunk_size", 1000))
    CHUNK_OVERLAP: int = int(SPLIT_CONFIG.get("chunk_overlap", 200))

    EMBEDDINGS_CONFIG: dict[str, Any] = PARAMS.get("embeddings", {})
    RETRIEVER_CONFIG: dict[str, Any] = PARAMS.get("retriever", {})
    SEARCH_K: int = int(RETRIEVER_CONFIG.get("k", 4))

    EMBEDDING_MODEL: GoogleGenerativeAIEmbeddings = GoogleGenerativeAIEmbeddings(**EMBEDDINGS_CONFIG)

except Exception as e:
    logging.info(f"Failed to initialize rag module dependencies: {e}")
    raise MyException(e, sys) from e


class HybridRetriever(BaseRetriever):
    """Hybrid retriever combining dense vector search and sparse BM25 via weighted RRF."""

    dense_retriever: BaseRetriever
    bm25_retriever: BM25Retriever | None = None
    k: int = 5
    alpha: float = 0.5
    rrf_k: int = 60

    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: CallbackManagerForRetrieverRun,
    ) -> list[Document]:
        """Fuse dense and sparse retrieval results using weighted Reciprocal Rank Fusion."""
        dense_docs: list[Document] = self.dense_retriever.invoke(query)
        sparse_docs: list[Document] = self.bm25_retriever.invoke(query) if self.bm25_retriever is not None else []

        rrf_scores: dict[str, float] = {}
        doc_map: dict[str, Document] = {}

        for rank, doc in enumerate(dense_docs, start=1):
            key: str = doc.id or doc.page_content
            doc_map.setdefault(key, doc)
            rrf_scores[key] = rrf_scores.get(key, 0.0) + self.alpha / (self.rrf_k + rank)

        for rank, doc in enumerate(sparse_docs, start=1):
            key = doc.id or doc.page_content
            doc_map.setdefault(key, doc)
            rrf_scores[key] = rrf_scores.get(key, 0.0) + (1.0 - self.alpha) / (self.rrf_k + rank)

        ranked_keys: list[str] = sorted(rrf_scores, key=lambda key: rrf_scores[key], reverse=True)
        return [doc_map[key] for key in ranked_keys[: self.k]]


class RAGEngine:
    """Encapsulates vector store lifecycle, embeddings, ingestion, and retriever access."""

    def __init__(
        self,
        files_dirpath: Path | str = DOCUMENTS_DIRPATH,
        persist_dirpath: Path | str = PERSIST_DIRPATH,
        embedding_model: GoogleGenerativeAIEmbeddings = EMBEDDING_MODEL,
        use_existing: bool = True,
    ) -> None:
        """Initialize the RAGEngine with directory paths and models.

        Args:
            files_dirpath (Path | str): Path to the source documents directory.
            persist_dirpath (Path | str): Path for vector store persistence.
            embedding_model (GoogleGenerativeAIEmbeddings): Embeddings model instance.
            use_existing (bool): Whether to load an existing persisted vector store.

        Raises:
            ValidationError: If configuration paths are invalid.
        """
        try:
            logging.info("Initializing RAGEngine...")
            self.files_dirpath: Path = Path(files_dirpath)
            self.persist_dirpath: Path = Path(persist_dirpath)
            self.use_existing: bool = use_existing

            self.embedding_model: GoogleGenerativeAIEmbeddings = embedding_model
            self._vector_store: Chroma | None = None
            logging.info("RAGEngine initialized successfully.")

        except Exception as e:
            logging.info(f"Failed to initialize RAGEngine: {e}")
            raise ValidationError(e, sys) from e

    @property
    def vector_store(
        self,
    ) -> Chroma:
        """Lazily load or return the active Chroma vector store.

        Returns:
            Chroma: Active vector store instance.
        """
        if self._vector_store is None:
            self._vector_store = self.get_vector_store()
        return self._vector_store

    def get_indexed_sources(self, sync_disk: bool = True) -> set[str]:
        """Return the set of document filenames already indexed in the vector store.

        Args:
            sync_disk (bool): If True, automatically removes orphaned chunk records
                whose physical PDF documents no longer exist on disk.

        Returns:
            set[str]: Lowercase filenames of indexed documents.
        """
        try:
            store_exists: bool = self.persist_dirpath.exists() and any(self.persist_dirpath.iterdir())
            if not store_exists:
                return set()
            if self._vector_store is None:
                self._vector_store = Chroma(
                    persist_directory=str(self.persist_dirpath),
                    embedding_function=self.embedding_model,
                )
            records: Any = self._vector_store._collection.get(include=["metadatas"])
            all_ids: list[str] = records.get("ids", []) or []
            metadatas: list[dict[str, Any]] = records.get("metadatas", []) or []

            disk_files: set[str] = (
                {p.name.lower() for p in self.files_dirpath.glob("*.pdf")} if self.files_dirpath.exists() else set()
            )

            orphaned_ids: list[str] = []
            active_sources: set[str] = set()

            for chunk_id, meta in zip(all_ids, metadatas):
                if meta and meta.get("source"):
                    source_name: str = Path(str(meta["source"])).name.lower()
                    if sync_disk and disk_files and source_name not in disk_files:
                        orphaned_ids.append(chunk_id)
                    else:
                        active_sources.add(source_name)

            if orphaned_ids:
                logging.info(f"Purging {len(orphaned_ids)} orphaned chunk records from vector store...")
                self._vector_store._collection.delete(ids=orphaned_ids)

            return active_sources

        except (OSError, ValueError, KeyError, RuntimeError) as e:
            logging.info(f"Failed to check indexed sources: {e}")
            return set()

    def update_paths(
        self,
        files_dirpath: Path | str | None = None,
        persist_dirpath: Path | str | None = None,
    ) -> None:
        """Update source files and persistence directory paths dynamically.

        Args:
            files_dirpath (Path | str | None): Optional new source files directory path.
            persist_dirpath (Path | str | None): Optional new persistence directory path.
        """
        if files_dirpath is not None:
            self.files_dirpath = Path(files_dirpath)
        if persist_dirpath is not None:
            self.persist_dirpath = Path(persist_dirpath)

    def _extract_pdf_pages(self, pdf_path: Path) -> list[Document]:
        """Extract and clean page-level Document objects from a PDF file.

        Args:
            pdf_path (Path): Path to the source PDF document.

        Returns:
            list[Document]: Non-empty, preprocessed page Document instances.
        """
        pages: list[Document] = []
        with pymupdf.open(pdf_path) as f:
            for i, page in enumerate(f):
                cleaned_text: str = clean_pdf(page.get_text())
                if not cleaned_text:
                    continue
                pages.append(
                    Document(
                        id=generate_uuid(name=cleaned_text, as_hex=True),
                        page_content=cleaned_text,
                        metadata={
                            "source": pdf_path.name,
                            "page": i + 1,
                            "word_count": len(re.findall(r"\w+", cleaned_text)),
                            "character_count": len(cleaned_text),
                        },
                    )
                )
        return pages

    def _ingest_documents(
        self,
        dirpath: Path | str,
    ) -> list[Document]:
        """Ingest PDF documents from a directory using PyMuPDF with metadata and deterministic IDs.

        Args:
            dirpath (Path | str): Directory containing PDF files.

        Returns:
            list[Document]: Ingested LangChain Document objects.

        Raises:
            ValidationError: If directory does not exist or input is invalid.
            DocumentParsingError: If reading or parsing PDF documents fails.
        """
        try:
            path: Path = Path(dirpath)
            if not path.exists():
                raise ValidationError(f"Directory not found: {path}", sys)

            logging.info(f"Ingesting PDF documents from: {path}")
            documents: list[Document] = []

            for file in path.rglob("*.pdf"):
                try:
                    documents.extend(self._extract_pdf_pages(file))
                except Exception as file_err:
                    logging.info(f"Skipping unreadable or corrupt PDF document '{file.name}': {file_err}")

            logging.info(f"Successfully ingested {len(documents)} document pages.")
            return documents

        except MyException:
            raise
        except Exception as e:
            logging.info(f"Failed to ingest documents: {e}")
            raise DocumentParsingError(e, sys) from e

    def _split_documents(
        self,
        documents: list[Document],
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
    ) -> list[Document]:
        """Split documents into splits using RecursiveCharacterTextSplitter.

        Args:
            documents (list[Document]): List of documents to split.
            chunk_size (int): Maximum chunk character length.
            chunk_overlap (int): Character overlap between consecutive splits.

        Returns:
            list[Document]: Chunked document objects.

        Raises:
            ValidationError: If documents input is empty or invalid.
            DocumentParsingError: If splitting fails.
        """
        try:
            if not documents:
                raise ValidationError("documents cannot be empty", sys)

            logging.info(f"Splitting {len(documents)} documents (chunk_size={chunk_size}, overlap={chunk_overlap})...")

            splitter: RecursiveCharacterTextSplitter = RecursiveCharacterTextSplitter(
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
            raw_splits: list[Document] = splitter.split_documents(documents)
            splits: list[Document] = []

            for split in raw_splits:
                # Sanitize document text encoding and trim boundary whitespace
                cleaned_content: str = split.page_content.encode("utf-8", "ignore").decode("utf-8", "ignore").strip()
                if not cleaned_content:
                    continue
                split.page_content = cleaned_content
                # Deterministic UUID5 ensures idempotent IDs across re-index runs
                split.id = generate_uuid(name=cleaned_content, as_hex=True)
                splits.append(split)

            logging.info(f"Successfully created {len(splits)} document splits.")
            return splits

        except MyException:
            raise
        except Exception as e:
            logging.info(f"Failed to split documents: {e}")
            raise DocumentParsingError(e, sys) from e

    def _embed_documents(
        self,
        documents: list[Document] | None = None,
        force_recreate: bool = False,
    ) -> Chroma:
        """Load existing Chroma vector store or create a new one from documents.

        Args:
            documents (list[Document] | None): Document splits to embed.
            force_recreate (bool): Whether to force indexing even if store exists.

        Returns:
            Chroma: Active Chroma vector store.

        Raises:
            EmbeddingError: If embedding or vector store persistence fails.
        """
        try:
            persist_dir_str: str = str(self.persist_dirpath)
            store_exists: bool = self.persist_dirpath.exists() and any(self.persist_dirpath.iterdir())

            if self.use_existing and store_exists and not force_recreate:
                logging.info(f"Loading existing vector store from: {persist_dir_str}...")

                self._vector_store = Chroma(
                    persist_directory=persist_dir_str,
                    embedding_function=self.embedding_model,
                )
                logging.info("Vector store loaded successfully from disk.")

                # Ingest any documents in files_dirpath that are not yet indexed in the vector store
                target_path: Path = Path(self.files_dirpath)
                if target_path.exists():
                    existing_sources: set[str] = self.get_indexed_sources()
                    all_pdf_files: list[Path] = list(target_path.rglob("*.pdf"))
                    missing_pdf_files: list[Path] = [
                        pdf for pdf in all_pdf_files if pdf.name.lower() not in existing_sources
                    ]

                    if missing_pdf_files:
                        logging.info(
                            f"Detected {len(missing_pdf_files)} unindexed document(s): "
                            f"{[f.name for f in missing_pdf_files]}. Ingesting and embedding..."
                        )
                        missing_documents: list[Document] = []

                        for pdf in missing_pdf_files:
                            try:
                                missing_documents.extend(self._extract_pdf_pages(pdf))
                            except Exception as file_err:
                                logging.info(f"Skipping unreadable or corrupt PDF document '{pdf.name}': {file_err}")

                        if missing_documents:
                            chunk_size: int = int(SPLIT_CONFIG.get("chunk_size", CHUNK_SIZE))
                            chunk_overlap: int = int(SPLIT_CONFIG.get("chunk_overlap", CHUNK_OVERLAP))
                            missing_splits: list[Document] = self._split_documents(
                                documents=missing_documents,
                                chunk_size=chunk_size,
                                chunk_overlap=chunk_overlap,
                            )

                            batch_size: int = 100

                            for start_idx in range(0, len(missing_splits), batch_size):
                                batch: list[Document] = missing_splits[start_idx : start_idx + batch_size]
                                batch_ids = [
                                    getattr(s, "id", None) or generate_uuid(name=s.page_content, as_hex=True)
                                    for s in batch
                                ]
                                self._vector_store.add_documents(documents=batch, ids=batch_ids)

                            logging.info(f"Successfully indexed {len(missing_splits)} new splits into vector store.")

            else:
                if store_exists:
                    logging.info(f"Clearing existing vector store at {persist_dir_str} before re-indexing...")
                    try:
                        clear_store: Chroma = Chroma(
                            persist_directory=persist_dir_str,
                            embedding_function=self.embedding_model,
                        )
                        existing_records: Any = clear_store._collection.get()
                        if existing_records and existing_records.get("ids"):
                            clear_store._collection.delete(ids=existing_records["ids"])
                            logging.info(f"Cleared {len(existing_records['ids'])} existing chunks for fresh index.")
                    except Exception as clear_err:
                        logging.info(f"Notice while clearing existing collection: {clear_err}")

                if documents is None:
                    logging.info("No documents provided; auto-ingesting from files directory...")

                    ingested_documents: list[Document] = self._ingest_documents(self.files_dirpath)
                    chunk_size = int(SPLIT_CONFIG.get("chunk_size", CHUNK_SIZE))
                    chunk_overlap = int(SPLIT_CONFIG.get("chunk_overlap", CHUNK_OVERLAP))
                    documents = self._split_documents(
                        documents=ingested_documents,
                        chunk_size=chunk_size,
                        chunk_overlap=chunk_overlap,
                    )

                logging.info(f"Creating new vector store with {len(documents)} splits...")
                ids: list[str] = [
                    getattr(split, "id", None) or generate_uuid(name=split.page_content, as_hex=True)
                    for split in documents
                ]
                batch_size = 100

                if len(documents) > batch_size:
                    first_batch: list[Document] = documents[:batch_size]
                    first_ids: list[str] = ids[:batch_size]
                    self._vector_store = Chroma.from_documents(
                        documents=first_batch,
                        embedding=self.embedding_model,
                        persist_directory=persist_dir_str,
                        ids=first_ids,
                    )
                    for start_idx in range(batch_size, len(documents), batch_size):
                        batch = documents[start_idx : start_idx + batch_size]
                        batch_ids = ids[start_idx : start_idx + batch_size]
                        self._vector_store.add_documents(documents=batch, ids=batch_ids)
                else:
                    self._vector_store = Chroma.from_documents(
                        documents=documents,
                        embedding=self.embedding_model,
                        persist_directory=persist_dir_str,
                        ids=ids,
                    )
                logging.info("New vector store created and persisted.")

            return self._vector_store

        except Exception as e:
            logging.info(f"Failed to embed documents into vector store: {e}")
            raise EmbeddingError(e, sys) from e

    def run_ingestion_pipeline(
        self,
        files_dirpath: Path | str | None = None,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
    ) -> Chroma:
        """Execute complete pipeline: ingest documents, split documents, and embed into vector store.

        Args:
            files_dirpath (Path | str | None): Directory containing source documents.
            chunk_size (int | None): Optional chunk size override. Defaults to configured value.
            chunk_overlap (int | None): Optional chunk overlap override. Defaults to configured value.

        Returns:
            Chroma: Active vector store after ingestion.

        Raises:
            MyException: If any pipeline stage fails.
        """
        try:
            target_dirpath: Path = Path(files_dirpath) if files_dirpath is not None else self.files_dirpath
            logging.info(f"Running ingestion pipeline on: {target_dirpath}...")
            documents: list[Document] = self._ingest_documents(target_dirpath)

            resolved_chunk_size: int = (
                chunk_size if chunk_size is not None else int(SPLIT_CONFIG.get("chunk_size", CHUNK_SIZE))
            )
            resolved_chunk_overlap: int = (
                chunk_overlap if chunk_overlap is not None else int(SPLIT_CONFIG.get("chunk_overlap", CHUNK_OVERLAP))
            )

            splits: list[Document] = self._split_documents(
                documents=documents,
                chunk_size=resolved_chunk_size,
                chunk_overlap=resolved_chunk_overlap,
            )

            logging.info("Ingestion pipeline ran successfully.")
            return self._embed_documents(documents=splits, force_recreate=True)

        except MyException:
            raise
        except Exception as e:
            logging.info(f"Ingestion pipeline failed: {e}")
            raise MyException(e, sys) from e

    def get_vector_store(self) -> Chroma:
        """Get the active Chroma vector store, initializing if necessary.

        Returns:
            Chroma: The Chroma vector store instance.
        """
        return self._embed_documents(documents=None, force_recreate=False)

    def get_retriever(
        self,
        k: int | None = None,
        alpha: float | None = None,
        rrf_k: int | None = None,
    ) -> BaseRetriever:
        """Retrieve documents using hybrid (dense + BM25 RRF) or similarity search.

        Args:
            k (int | None): Number of documents to retrieve. Defaults to configured value.
            alpha (float | None): Weight for dense vs sparse RRF (0.0-1.0). Defaults to configured value.
            rrf_k (int | None): Reciprocal Rank Fusion constant. Defaults to configured value.

        Returns:
            BaseRetriever: Configured retriever instance.

        Raises:
            ConfigurationError: If retriever construction fails.
        """
        try:
            k_value: int = k if k is not None else int(RETRIEVER_CONFIG.get("k", SEARCH_K))
            search_type: str = str(RETRIEVER_CONFIG.get("search_type", "hybrid"))
            alpha_value: float = alpha if alpha is not None else float(RETRIEVER_CONFIG.get("alpha", 0.5))
            rrf_k_value: int = rrf_k if rrf_k is not None else int(RETRIEVER_CONFIG.get("rrf_k", 60))

            logging.info(
                f"Configuring retriever (k={k_value}, search_type={search_type}, "
                f"alpha={alpha_value}, rrf_k={rrf_k_value})..."
            )

            dense_search_type: str = "similarity" if search_type == "hybrid" else search_type
            dense_retriever: VectorStoreRetriever = self.vector_store.as_retriever(
                search_type=dense_search_type,
                search_kwargs={"k": k_value},
            )

            if search_type != "hybrid":
                logging.info("Retriever configured.")
                return dense_retriever

            records: Any = self.vector_store._collection.get(include=["documents", "metadatas"])
            raw_docs: list[str] = records.get("documents", []) or []
            raw_metas: list[dict[str, Any]] = records.get("metadatas", []) or []
            raw_ids: list[str] = records.get("ids", []) or []

            corpus_docs: list[Document] = [
                Document(id=doc_id, page_content=content, metadata=meta or {})
                for doc_id, content, meta in zip(raw_ids, raw_docs, raw_metas)
                if content
            ]

            bm25_retriever: BM25Retriever | None = (
                BM25Retriever.from_documents(corpus_docs, k=k_value) if corpus_docs else None
            )

            retriever: HybridRetriever = HybridRetriever(
                dense_retriever=dense_retriever,
                bm25_retriever=bm25_retriever,
                k=k_value,
                alpha=alpha_value,
                rrf_k=rrf_k_value,
            )

            logging.info("Hybrid retriever configured.")
            return retriever

        except Exception as e:
            logging.info(f"Failed to create retriever: {e}")
            raise ConfigurationError(e, sys) from e

    def ingest_single_document(
        self,
        file_path: Path | str,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
    ) -> int:
        """Parse, split, and embed a single PDF document into the Chroma vector store.

        Args:
            file_path (Path | str): Path to the target PDF file.
            chunk_size (int | None): Custom chunk size. Defaults to configured value.
            chunk_overlap (int | None): Custom chunk overlap. Defaults to configured value.

        Returns:
            int: Number of chunk splits successfully added to the vector store.

        Raises:
            ValidationError: If file does not exist or is not a PDF.
            DocumentParsingError: If PDF parsing fails.
            EmbeddingError: If vector store addition fails.
        """
        try:
            path: Path = Path(file_path).resolve()
            if not path.is_file():
                raise ValidationError(f"Document file not found: {path}", sys)
            if path.suffix.lower() != ".pdf":
                raise ValidationError(f"Unsupported file format (expected .pdf): {path.name}", sys)

            logging.info(f"Ingesting single PDF document: {path}")
            pages: list[Document] = []
            try:
                pages = self._extract_pdf_pages(path)
            except Exception as read_err:
                logging.info(f"Failed to open/parse PDF document {path.name}: {read_err}")
                raise DocumentParsingError(f"Failed to open/parse PDF {path.name}: {read_err}", sys) from read_err

            if not pages:
                logging.info(f"PDF document {path.name} contains no readable pages.")
                return 0

            c_size: int = chunk_size if chunk_size is not None else int(SPLIT_CONFIG.get("chunk_size", CHUNK_SIZE))
            c_overlap: int = (
                chunk_overlap if chunk_overlap is not None else int(SPLIT_CONFIG.get("chunk_overlap", CHUNK_OVERLAP))
            )

            splits: list[Document] = self._split_documents(
                documents=pages,
                chunk_size=c_size,
                chunk_overlap=c_overlap,
            )

            store: Chroma = self.vector_store
            batch_size: int = 100
            for start_idx in range(0, len(splits), batch_size):
                batch: list[Document] = splits[start_idx : start_idx + batch_size]
                batch_ids: list[str] = [
                    getattr(s, "id", None) or generate_uuid(name=s.page_content, as_hex=True) for s in batch
                ]
                store.add_documents(documents=batch, ids=batch_ids)

            logging.info(f"Successfully ingested and indexed {len(splits)} splits from {path.name}.")
            return len(splits)

        except MyException:
            raise
        except Exception as e:
            logging.info(f"Failed to ingest single document {file_path}: {e}")
            raise DocumentParsingError(e, sys) from e

    def remove_document(self, filename: str) -> bool:
        """Remove a document's chunks from ChromaDB and delete its physical file.

        Args:
            filename (str): Name of the file to remove (e.g. '8.2-SQL.pdf').

        Returns:
            bool: True if removed successfully, False if document was not found.

        Raises:
            ValidationError: If filename contains invalid characters or directory traversal.
        """
        try:
            safe_filename: str = Path(filename).name
            if not safe_filename:
                raise ValidationError("Filename cannot be empty", sys)

            logging.info(f"Removing document '{safe_filename}' from vector store and disk...")

            # 1. Delete matching chunk records from active Chroma vector store (case- and path-insensitive)
            removed_from_store: bool = False
            try:
                store_exists: bool = self.persist_dirpath.exists() and any(self.persist_dirpath.iterdir())
                if self._vector_store is not None or store_exists:
                    store: Chroma = self.vector_store
                    records: Any = store._collection.get(include=["metadatas"])
                    matching_ids: list[str] = [
                        chunk_id
                        for chunk_id, meta in zip(records.get("ids", []) or [], records.get("metadatas", []) or [])
                        if meta and Path(str(meta.get("source", ""))).name.lower() == safe_filename.lower()
                    ]
                    if matching_ids:
                        store._collection.delete(ids=matching_ids)
                        logging.info(f"Deleted {len(matching_ids)} vector chunks matching '{safe_filename}'.")
                        removed_from_store = True
            except Exception as chroma_err:
                logging.info(f"Chroma delete notice for '{safe_filename}': {chroma_err}")

            # 2. Delete physical document file from disk if present
            target_file: Path = (self.files_dirpath / safe_filename).resolve()
            removed_from_disk: bool = False
            if target_file.is_file():
                target_file.unlink(missing_ok=True)
                logging.info(f"Deleted physical file: {target_file}")
                removed_from_disk = True

            return removed_from_store or removed_from_disk

        except MyException:
            raise
        except Exception as e:
            logging.info(f"Failed to remove document '{filename}': {e}")
            raise MyException(e, sys) from e


__all__: list[str] = [
    "HybridRetriever",
    "RAGEngine",
]
