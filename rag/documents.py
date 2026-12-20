"""Document parsing and overlapping, page-aware chunking."""
import csv
import io
import re
import zipfile
from xml.etree import ElementTree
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
    elif suffix == ".docx":
        try:
            with zipfile.ZipFile(io.BytesIO(data)) as archive:
                part = archive.getinfo("word/document.xml")
                if part.file_size > MAX_TEXT_CHARS * 4:
                    raise DocumentError("Word document contains too much expanded data.")
                xml = archive.read(part)
            if re.search(br"<!\s*(?:DOCTYPE|ENTITY)", xml, re.I):
                raise DocumentError("Unsupported XML declaration in Word document.")
            root = ElementTree.fromstring(xml)
            ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
            paragraphs = []
            for para in root.findall(".//w:p", ns):
                text = "".join(t.text or "" for t in para.findall(".//w:t", ns)).strip()
                style = para.find("w:pPr/w:pStyle", ns)
                if style is not None:
                    value = style.get("{" + ns["w"] + "}val", "")
                    match = re.fullmatch(r"Heading([1-6])", value, re.I)
                    if match:
                        text = "#" * int(match[1]) + " " + text
                if text:
                    paragraphs.append(text)
            text = "\n".join(paragraphs)
            if len(text) > MAX_TEXT_CHARS:
                raise DocumentError("The document contains too much text.")
            pages = [(None, text)]
        except DocumentError:
            raise
        except Exception:
            raise DocumentError("Could not read this Word document. Upload a valid DOCX file.") from None
    elif suffix in {".txt", ".md", ".csv"}:
        try:
            text = data.decode("utf-8-sig")
        except UnicodeDecodeError:
            raise DocumentError("Text and Markdown files must use UTF-8 encoding.") from None
        if "\x00" in text or len(text) > MAX_TEXT_CHARS:
            raise DocumentError("Invalid text file or too much text.")
        if suffix == ".csv":
            try:
                rows = csv.reader(io.StringIO(text), strict=True)
                headers = next(rows, [])
                records = []
                total = 0
                if not headers or len(headers) > 100:
                    raise DocumentError("CSV requires a header row and at most 100 columns.")
                for i, row in enumerate(rows, 2):
                    if len(row) != len(headers):
                        raise DocumentError("CSV rows must have the same number of columns as the header.")
                    record = "Row " + str(i) + ": " + "; ".join(f"{key.strip()}: {value.strip()}" for key, value in zip(headers,row)) + "."
                    total += len(record)
                    if total > MAX_TEXT_CHARS:
                        raise DocumentError("CSV contains too much expanded text.")
                    records.append(record)
                text = "\n".join(records)
            except csv.Error:
                raise DocumentError("Could not parse this CSV. Check its quoting and column structure.") from None
        pages = [(None, text)]
    else:
        raise DocumentError("Supported formats are PDF, DOCX, TXT, Markdown, and CSV.")
    if not any(text.strip() for _, text in pages):
        raise DocumentError("No extractable text found. Scanned PDFs require OCR first.")
    return pages


def chunk_pages(pages: list[tuple[int | None, str]]) -> list[dict]:
    result = []
    for page, raw in pages:
        # Preserve paragraph/heading boundaries for new uploads. Existing indexed
        # chunks remain valid and are reconstructed by the answer planner.
        clean = re.sub(r"[^\S\n]+", " ", raw.replace("\r\n","\n").replace("\r","\n")).strip()
        clean = re.sub(r"\n{3,}", "\n\n", clean)
        words = list(re.finditer(r"\S+", clean))
        start = 0
        while start < len(words):
            end = min(start + CHUNK_WORDS, len(words))
            result.append({"page": page, "text": clean[words[start].start():words[end-1].end()], "ordinal": len(result) + 1})
            if len(result) > MAX_CHUNKS:
                raise DocumentError("Document has too many chunks. Split it into smaller files.")
            if end == len(words):
                break
            start = end - OVERLAP
    return result
