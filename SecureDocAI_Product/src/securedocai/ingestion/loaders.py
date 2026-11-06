"""Dependency-light, page-oriented document extraction for the product."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

from securedocai.config import OCR_DPI_DEFAULT, OCR_MIN_CHARS_DEFAULT, TESSERACT_LANG_DEFAULT
from securedocai.domain.errors import DocumentProcessingError
from securedocai.domain.models import ExtractionMethod

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ExtractedPage:
    """Text and provenance for one source page or logical document section."""

    text: str
    page: int | None
    extraction_method: ExtractionMethod


def extract_file(path: Path) -> list[ExtractedPage]:
    """Extract supported file types using explicit product-owned input paths."""
    suffix = path.suffix.lower()
    try:
        if suffix == ".txt":
            return _extract_txt(path)
        if suffix == ".docx":
            return _extract_docx(path)
        if suffix == ".pdf":
            return _extract_pdf(path)
    except DocumentProcessingError:
        raise
    except Exception as exc:
        raise DocumentProcessingError(
            document_id="pending",
            message=f"Could not extract '{path.name}'.",
            error_code="EXTRACTION_FAILED",
            cause=exc,
        ) from exc
    raise DocumentProcessingError(
        document_id="pending",
        message=f"Unsupported document type: '{path.suffix or '<none>'}'.",
        error_code="UNSUPPORTED_EXTENSION",
    )


def _extract_txt(path: Path) -> list[ExtractedPage]:
    return [
        ExtractedPage(
            text=path.read_text(encoding="utf-8", errors="replace"),
            page=None,
            extraction_method=ExtractionMethod.TEXT,
        )
    ]


def _extract_docx(path: Path) -> list[ExtractedPage]:
    try:
        from docx import Document as DocxDocument
    except ImportError as exc:
        raise DocumentProcessingError(
            document_id="pending",
            message="DOCX extraction is unavailable because python-docx is not installed.",
            error_code="EXTRACTION_DEPENDENCY_MISSING",
            cause=exc,
        ) from exc
    document = DocxDocument(str(path))
    text = "\n".join(paragraph.text for paragraph in document.paragraphs)
    return [ExtractedPage(text=text, page=None, extraction_method=ExtractionMethod.TEXT)]


def _extract_pdf(path: Path) -> list[ExtractedPage]:
    try:
        import fitz
    except ImportError as exc:
        raise DocumentProcessingError(
            document_id="pending",
            message="PDF extraction is unavailable because PyMuPDF is not installed.",
            error_code="EXTRACTION_DEPENDENCY_MISSING",
            cause=exc,
        ) from exc

    pdf = fitz.open(str(path))
    pages = [
        ExtractedPage(
            text=page.get_text(),
            page=index + 1,
            extraction_method=ExtractionMethod.TEXT,
        )
        for index, page in enumerate(pdf)
    ]
    pdf.close()

    weak_pages = sum(
        not _text_sufficient(page.text) for page in pages
    )
    if pages and weak_pages <= len(pages) / 2:
        return pages
    return _extract_pdf_ocr(path, len(pages))


def _extract_pdf_ocr(path: Path, page_count: int) -> list[ExtractedPage]:
    try:
        import fitz
        import pytesseract
        from PIL import Image
    except ImportError as exc:
        raise DocumentProcessingError(
            document_id="pending",
            message="Scanned PDF requires PyMuPDF, Pillow, and pytesseract for OCR.",
            error_code="OCR_DEPENDENCY_MISSING",
            cause=exc,
        ) from exc

    try:
        pytesseract.get_tesseract_version()
    except Exception as exc:
        raise DocumentProcessingError(
            document_id="pending",
            message="Scanned PDF requires an available Tesseract installation.",
            error_code="OCR_UNAVAILABLE",
            cause=exc,
        ) from exc

    pdf = fitz.open(str(path))
    zoom = OCR_DPI_DEFAULT / 72.0
    matrix = fitz.Matrix(zoom, zoom)
    pages: list[ExtractedPage] = []
    for index, page in enumerate(pdf):
        pixmap = page.get_pixmap(matrix=matrix, alpha=False)
        image = Image.frombytes("RGB", (pixmap.width, pixmap.height), pixmap.samples)
        text = pytesseract.image_to_string(
            image,
            config=f"--psm 3 --oem 3 -l {TESSERACT_LANG_DEFAULT}",
        )
        cleaned = _clean_ocr_text(text)
        if cleaned:
            pages.append(
                ExtractedPage(
                    text=cleaned,
                    page=index + 1,
                    extraction_method=ExtractionMethod.OCR,
                )
            )
    pdf.close()
    if not pages and page_count:
        raise DocumentProcessingError(
            document_id="pending",
            message=f"No text could be extracted from '{path.name}'.",
            error_code="EMPTY_EXTRACTION",
        )
    return pages


def _text_sufficient(text: str) -> bool:
    stripped = text.strip()
    if len(stripped) < OCR_MIN_CHARS_DEFAULT:
        return False
    meaningful = sum(
        character.isalnum() or character in " .,;:!?\n-" for character in stripped
    )
    return meaningful / max(len(stripped), 1) >= 0.3


def _clean_ocr_text(text: str) -> str:
    import re

    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()
