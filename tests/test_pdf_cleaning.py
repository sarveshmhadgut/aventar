"""
test_pdf_cleaning.py: Unit tests for PDF preprocessing and RAGEngine ingestion cleaning.
"""

import sys
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

ROOT: Path = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.core.rag import RAGEngine
from src.exception import ValidationError
from src.utils.pdf_cleaning import (
    clean_pdf,
    normalize_characters,
    normalize_pdf_whitespace,
    remove_page_artifacts,
    repair_hyphenated_line_breaks,
)


def test_normalize_characters_removes_control_chars_and_ligatures() -> None:
    """Verify control bytes, BOM, Unicode spaces, ligatures, and CRLF normalization."""
    raw: str = "\ufeffEf\ufb01cient\u00a0work\u2003here\u200b\x00\x07\r\nNext line\rEnd"
    cleaned: str = normalize_characters(raw)
    assert cleaned == "Efficient work here\nNext line\nEnd"


def test_repair_hyphenated_line_breaks() -> None:
    """Verify hyphenated words wrapped across lines are reconnected."""
    raw: str = "reinforce-\n  ment learning and opti-\t\nmization"
    assert repair_hyphenated_line_breaks(raw) == "reinforcement learning and optimization"


def test_remove_page_artifacts_strips_headers_footers_and_watermarks() -> None:
    """Verify page numbers, Roman numerals, dot leaders, and watermarks are stripped."""
    raw: str = "Page 3 of 12\nChapter-1\n- iv -\nOceanofPDF.com\nSection One . . . . . 42\nActual content stays."
    cleaned: str = remove_page_artifacts(raw)
    assert "Page 3 of 12" not in cleaned
    assert "Chapter-1" not in cleaned
    assert "- iv -" not in cleaned
    assert "OceanofPDF.com" not in cleaned
    assert ". . . . ." not in cleaned
    assert "Actual content stays." in cleaned


def test_normalize_pdf_whitespace_collapses_soft_wraps_and_extra_spaces() -> None:
    """Verify all newlines, tabs, and spacing before punctuation collapse to single spaces."""
    raw: str = "  First   line   with  \n  soft   wrap ,   here .\n\n\n\nSecond   paragraph !  "
    cleaned: str = normalize_pdf_whitespace(raw)
    assert cleaned == "First line with soft wrap, here. Second paragraph!"


def test_clean_pdf_end_to_end_and_empty_inputs() -> None:
    """Verify full PDF cleaning pipeline and empty/whitespace-only inputs."""
    assert clean_pdf("") == ""
    assert clean_pdf("   \n\t\r\n\u2003\u00a0   ") == ""

    raw: str = (
        "\ufeff  Ef\ufb01cient   re-\nsearch  methods  in\n  AI .\n"
        "Page 1 of 5\n\n\n"
        "  Second   paragraph\u00a0text  .\n"
        "OceanofPDF.com\n"
    )
    assert clean_pdf(raw) == "Efficient research methods in AI. Second paragraph text."


@pytest.mark.parametrize(
    "func",
    [
        normalize_characters,
        repair_hyphenated_line_breaks,
        remove_page_artifacts,
        normalize_pdf_whitespace,
        clean_pdf,
    ],
)
def test_cleaning_functions_reject_none(func: Any) -> None:
    """Verify None inputs raise ValidationError consistently."""
    with pytest.raises(ValidationError):
        func(None)


def _mock_pdf_context(page_texts: list[str]) -> MagicMock:
    """Build a mock pymupdf document context manager returning fixed page texts."""
    mock_pages: list[MagicMock] = []
    for text in page_texts:
        page: MagicMock = MagicMock()
        page.get_text.return_value = text
        mock_pages.append(page)

    mock_doc: MagicMock = MagicMock()
    mock_doc.__enter__.return_value = mock_pages
    mock_doc.__exit__.return_value = False
    return mock_doc


@patch("src.core.rag.pymupdf.open")
def test_rag_engine_extract_pdf_pages_cleans_and_skips_empty(mock_open: MagicMock, tmp_path: Path) -> None:
    """Verify RAGEngine._extract_pdf_pages cleans raw PDF text and skips artifact-only pages."""
    pdf_file: Path = tmp_path / "sample.pdf"
    pdf_file.write_bytes(b"%PDF-1.4")

    mock_open.return_value = _mock_pdf_context(
        [
            "   Page 1 of 2  \n  OceanofPDF.com  ",
            "  Ef\ufb01cient   hy-\nphenated   text .\n\n  Next   line .  ",
        ]
    )

    engine: RAGEngine = RAGEngine(
        files_dirpath=tmp_path,
        persist_dirpath=tmp_path / "store",
        embedding_model=MagicMock(),
    )
    docs = engine._ingest_documents(tmp_path)

    assert len(docs) == 1
    assert docs[0].page_content == "Efficient hyphenated text. Next line."
    assert docs[0].metadata["page"] == 2
    assert docs[0].metadata["source"] == "sample.pdf"
    assert docs[0].metadata["word_count"] == 5
    assert docs[0].metadata["character_count"] == len(docs[0].page_content)
