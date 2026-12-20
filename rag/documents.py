"""Document parsing and overlapping, page-aware chunking."""
import io
import re
from pathlib import Path
from pypdf import PdfReader

MAX_BYTES = 10 * 1024 * 1024
MAX_PAGES = 200
MAX_CHUNKS = 600
MAX_TEXT_CHARS = 1_500_000
CHUNK_WORDS = 160
OVERLAP = 35


class DocumentError(ValueError):
    pass


def read_document(name: str, data: bytes) -> list[tuple[int | None, str]]:
    if not data:
        raise DocumentError("The file is empty.")
    if len(data) > MAX_BYTES:
        raise DocumentError("Files must be 10 MB or smaller.")
    suffix = Path(name).suffix.lower()
    if suffix == ".pdf":
        try:
            reader = PdfReader(io.BytesIO(data))
            if reader.is_encrypted:
                raise DocumentError("Encrypted PDFs are not supported.")
            if len(reader.pages) > MAX_PAGES:
                raise DocumentError("PDFs must have at most 200 pages.")
            pages = []
            total = 0
            for i, page in enumerate(reader.pages, 1):
                text = page.extract_text() or ""
                total += len(text)
                if total > MAX_TEXT_CHARS:
                    raise DocumentError("The document contains too much text.")
                pages.append((i, text))
        except DocumentError:
            raise
        except Exception:
            raise DocumentError("Could not read this PDF. Check that it is a valid PDF.") from None
    elif suffix in {".txt", ".md"}:
        try:
            text = data.decode("utf-8-sig")
        except UnicodeDecodeError:
            raise DocumentError("Text and Markdown files must use UTF-8 encoding.") from None
        if "\x00" in text or len(text) > MAX_TEXT_CHARS:
            raise DocumentError("Invalid text file or too much text.")
        pages = [(None, text)]
    else:
        raise DocumentError("Supported formats are PDF, TXT, and Markdown.")
    if not any(text.strip() for _, text in pages):
        raise DocumentError("No extractable text found. Scanned PDFs require OCR first.")
    return pages


def chunk_pages(pages: list[tuple[int | None, str]]) -> list[dict]:
    result = []
    for page, raw in pages:
        words = re.sub(r"\s+", " ", raw).strip().split()
        start = 0
        while start < len(words):
            end = min(start + CHUNK_WORDS, len(words))
            result.append({"page": page, "text": " ".join(words[start:end]), "ordinal": len(result) + 1})
            if len(result) > MAX_CHUNKS:
                raise DocumentError("Document has too many chunks. Split it into smaller files.")
            if end == len(words):
                break
            start = end - OVERLAP
    return result
