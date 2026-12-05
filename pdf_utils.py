"""PDF text extraction, OCR fallback, and page-aware chunking."""
from __future__ import annotations

import os
import re
from io import BytesIO
from typing import BinaryIO

from pypdf import PdfReader


def extract_pages(file: BinaryIO) -> list[dict]:
    """Extract selectable text while preserving original page numbers."""
    reader = PdfReader(file)
    pages = []
    for page_number, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            pages.append({"page": page_number, "text": text})
    return pages


def _needs_ocr(pages: list[dict], total_pages: int) -> bool:
    extracted_chars = sum(len(p["text"]) for p in pages)
    # Trigger OCR when most pages have no selectable text or extraction is tiny.
    return total_pages > 0 and (len(pages) < max(1, total_pages * 0.5) or extracted_chars < total_pages * 80)


def ocr_pdf_pages(pdf_bytes: bytes) -> list[dict]:
    """OCR each page locally. Requires Tesseract installed on the machine."""
    try:
        import pypdfium2 as pdfium
        import pytesseract
    except ImportError as exc:
        raise RuntimeError(
            "The file appears to be a scan. To enable OCR locally, install the dependencies from requirements.txt "
            "and install Tesseract OCR on your machine."
        ) from exc

    command = os.getenv("TESSERACT_CMD")
    if command:
        pytesseract.pytesseract.tesseract_cmd = command

    document = pdfium.PdfDocument(pdf_bytes)
    pages = []
    for index in range(len(document)):
        page = document[index]
        bitmap = page.render(scale=2)
        image = bitmap.to_pil()
        # English + Arabic OCR; install the corresponding Tesseract language packs.
        text = pytesseract.image_to_string(image, lang="eng+ara").strip()
        if text:
            pages.append({"page": index + 1, "text": text})
    return pages


def chunk_pages(pages: list[dict], max_chars: int = 1200, overlap: int = 180) -> list[dict]:
    """Split page text into overlapping chunks without losing page references."""
    chunks = []
    for page in pages:
        text = re.sub(r"\s+", " ", page["text"]).strip()
        start = 0
        while start < len(text):
            end = min(start + max_chars, len(text))
            chunks.append({"page": page["page"], "text": text[start:end]})
            if end == len(text):
                break
            start = end - overlap
    return chunks


def text_quality(text: str) -> float:
    letters = [char for char in text if char.isalpha()]
    if not letters:
        return 0.0

    def supported(char: str) -> bool:
        code = ord(char)
        return char.isascii() or 0x0600 <= code <= 0x06FF or 0x0750 <= code <= 0x077F or 0xFB50 <= code <= 0xFDFF or 0xFE70 <= code <= 0xFEFF

    return sum(supported(char) for char in letters) / len(letters)
