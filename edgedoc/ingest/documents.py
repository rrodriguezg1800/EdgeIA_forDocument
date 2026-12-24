"""Parsers for unstructured documents: PDF, Word, Markdown and plain text.

Each parser returns (blocks, warnings). Tables are kept as Markdown blocks so
their row and column structure survives chunking.
"""
from __future__ import annotations

import re
import shutil
from collections import Counter
from pathlib import Path

from .chunking import Block

_NUMBER_HEAD_RE = re.compile(r"^(\d+(?:\.\d+)*)\.?\s+[A-ZÁÉÍÓÚÑ]")
_ROMAN_HEAD_RE = re.compile(r"^[IVXLC]+\.\s+[A-ZÁÉÍÓÚÑ]")
_KEYWORD_HEAD_RE = re.compile(
    r"^(?:CAP[IÍ]TULO|SECCI[OÓ]N|CL[AÁ]USULA|ART[IÍ]CULO|ANEXO|ARTICLE|SECTION|CHAPTER|CLAUSE|APPENDIX)\b\s*\S", re.I)
_BULLET_RE = re.compile(r"^\s*(?:[•·▪◦\-–*]|\(?[a-z0-9]{1,2}[.)])\s+")
_PAGE_NUMBER_RE = re.compile(r"^\s*(?:p[aá]g(?:ina)?\.?|page)?\s*\d+\s*(?:(?:de|of|/)\s*\d+)?\s*$", re.I)


def looks_like_heading(line: str) -> int:
    """Return a heading level (1-3) or 0. Works on layout-free text, so it is a heuristic."""
    text = line.strip()
    words = text.split()
    if not text or len(text) > 90 or len(words) > 12 or text[-1] in ".,;":
        return 0
    letters = [ch for ch in text if ch.isalpha()]
    if len(letters) >= 4 and sum(ch.isupper() for ch in letters) / len(letters) >= 0.9:
        return 1
    match = _NUMBER_HEAD_RE.match(text)
    if match:
        return min(3, match.group(1).count(".") + 1)
    if _ROMAN_HEAD_RE.match(text) or _KEYWORD_HEAD_RE.match(text):
        return 1
    return 0


def table_to_markdown(rows: list[list]) -> str:
    def cell(value) -> str:
        return re.sub(r"\s+", " ", str(value if value is not None else "")).replace("|", "/").strip()

    rows = [[cell(v) for v in row] for row in rows if row and any(v not in (None, "") for v in row)]
    if not rows:
        return ""
    width = max(len(r) for r in rows)
    rows = [r + [""] * (width - len(r)) for r in rows]
    lines = ["| " + " | ".join(rows[0]) + " |", "|" + " --- |" * width]
    lines += ["| " + " | ".join(r) + " |" for r in rows[1:]]
    return "\n".join(lines)


def lines_to_blocks(lines: list[tuple[str, int | None]]) -> list[Block]:
    """Rebuild paragraphs and headings from text lines (PDF text has no paragraph marks)."""
    blocks: list[Block] = []
    paragraph: list[str] = []
    start_page: int | None = None

    def flush() -> None:
        nonlocal paragraph, start_page
        if paragraph:
            blocks.append(Block("para", " ".join(paragraph), page=start_page))
        paragraph, start_page = [], None

    for raw, page in lines:
        line = raw.strip()
        if not line:
            flush()
            continue
        # A wrapped line in the middle of a sentence is never a heading.
        mid_sentence = bool(paragraph) and len(paragraph[-1]) >= 60 and paragraph[-1][-1] not in ".:;?!"
        level = 0 if mid_sentence else looks_like_heading(line)
        if level:
            flush()
            blocks.append(Block("heading", line, level=level, page=page))
            continue
        if paragraph:
            previous = paragraph[-1]
            starts_new = _BULLET_RE.match(line) or (previous[-1] in ".:;?!" and (line[0].isupper() or line[0].isdigit()))
            if starts_new:
                flush()
            elif previous.endswith("-") and line[0].islower():
                paragraph[-1] = previous[:-1] + line  # undo end-of-line hyphenation
                continue
        if not paragraph:
            start_page = page
        paragraph.append(line)
    flush()
    return blocks


def _ocr_page(page, lang: str) -> str | None:
    try:
        import pytesseract
    except ImportError:
        return None
    if not shutil.which("tesseract"):
        return None
    image = page.to_image(resolution=200).original
    return pytesseract.image_to_string(image, lang=lang)


def parse_pdf(path: Path, ocr: bool = True, ocr_lang: str = "spa+eng") -> tuple[list[Block], list[str]]:
    import pdfplumber

    warnings: list[str] = []
    pages: list[tuple[int, list[str], list[str]]] = []
    empty_pages = 0
    with pdfplumber.open(str(path)) as pdf:
        for number, page in enumerate(pdf.pages, 1):
            tables: list[str] = []
            boxes: list[tuple] = []
            try:
                found = page.find_tables()
            except Exception:
                found = []
            for table in found:
                data = table.extract()
                if data and len(data) >= 2 and max(len(r) for r in data) >= 2:
                    markdown = table_to_markdown(data)
                    if markdown:
                        tables.append(markdown)
                        boxes.append(table.bbox)

            def outside_tables(obj, boxes=boxes) -> bool:
                if obj.get("object_type") != "char":
                    return True
                x = (obj["x0"] + obj["x1"]) / 2
                y = (obj["top"] + obj["bottom"]) / 2
                return not any(b[0] <= x <= b[2] and b[1] <= y <= b[3] for b in boxes)

            text = (page.filter(outside_tables) if boxes else page).extract_text() or ""
            if not text.strip() and not tables:
                recovered = _ocr_page(page, ocr_lang) if ocr else None
                if recovered and recovered.strip():
                    text = recovered
                else:
                    empty_pages += 1
            pages.append((number, [ln for ln in text.splitlines() if not _PAGE_NUMBER_RE.match(ln)], tables))

    if empty_pages:
        warnings.append(f"{empty_pages} página(s) sin capa de texto (¿escaneadas?). "
                        "Instale Tesseract y pytesseract para activar el OCR.")

    # Drop running headers and footers: the same first/last line on most pages.
    if len(pages) >= 3:
        def key(line: str) -> str:
            return re.sub(r"\d+", "#", line.strip().lower())

        edges = Counter()
        for _, lines, _ in pages:
            if lines:
                edges.update({key(lines[0]), key(lines[-1])})
        repeated = {k for k, count in edges.items() if k and count >= max(3, 0.6 * len(pages))}
        if repeated:
            pages = [(n, [ln for i, ln in enumerate(lines) if not (i in (0, len(lines) - 1) and key(ln) in repeated)],
                      tables) for n, lines, tables in pages]

    blocks: list[Block] = []
    pending: list[tuple[str, int | None]] = []
    for number, lines, tables in pages:
        pending.extend((line, number) for line in lines)
        if tables:
            blocks.extend(lines_to_blocks(pending))
            pending = []
            blocks.extend(Block("table", t, page=number) for t in tables)
    blocks.extend(lines_to_blocks(pending))
    return blocks, warnings


def parse_docx(path: Path) -> tuple[list[Block], list[str]]:
    import docx
    from docx.table import Table

    document = docx.Document(str(path))
    blocks: list[Block] = []
    for item in document.iter_inner_content():
        if isinstance(item, Table):
            markdown = table_to_markdown([[cell.text for cell in row.cells] for row in item.rows])
            if markdown:
                blocks.append(Block("table", markdown))
            continue
        text = item.text.strip()
        if not text:
            continue
        style = (item.style.name or "").lower() if item.style is not None else ""
        if style.startswith(("heading", "título", "titulo", "title", "encabezado")):
            digits = re.findall(r"\d+", style)
            blocks.append(Block("heading", text, level=min(3, int(digits[0])) if digits else 1))
            continue
        level = looks_like_heading(text)
        bold = bool(item.runs) and all(run.bold for run in item.runs if run.text.strip())
        if level or (bold and len(text) <= 90 and text[-1] not in ".,;"):
            blocks.append(Block("heading", text, level=level or 2))
        else:
            blocks.append(Block("para", text))
    return blocks, []


def markdown_to_blocks(text: str) -> list[Block]:
    blocks: list[Block] = []
    paragraph: list[str] = []
    table: list[str] = []

    def flush() -> None:
        nonlocal paragraph, table
        if paragraph:
            blocks.append(Block("para", " ".join(paragraph)))
        if table:
            blocks.append(Block("table", "\n".join(table)))
        paragraph, table = [], []

    for raw in text.splitlines():
        line = raw.strip()
        heading = re.match(r"^(#{1,6})\s+(.*)$", line)
        if heading:
            flush()
            blocks.append(Block("heading", heading.group(2).strip(), level=min(3, len(heading.group(1)))))
        elif line.startswith("|"):
            if paragraph:
                flush()
            table.append(line)
        elif not line:
            flush()
        else:
            if table:
                flush()
            level = looks_like_heading(line) if not paragraph else 0
            if level:
                blocks.append(Block("heading", line, level=level))
            else:
                paragraph.append(line)
    flush()
    return blocks


def parse_text(path: Path) -> tuple[list[Block], list[str]]:
    data = path.read_bytes()
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = data.decode("latin-1")
    return markdown_to_blocks(text), []


def parse_with_docling(path: Path) -> tuple[list[Block], list[str]]:
    """Optional layout-aware backend. Its models must be pre-downloaded during provisioning."""
    from docling.document_converter import DocumentConverter

    markdown = DocumentConverter().convert(str(path)).document.export_to_markdown()
    return markdown_to_blocks(markdown), ["Parsed with Docling: page numbers are not tracked."]


def parse_document(path: Path, pdf_backend: str = "pdfplumber", ocr: bool = True,
                   ocr_lang: str = "spa+eng") -> tuple[list[Block], list[str]]:
    suffix = path.suffix.lower()
    if suffix in (".txt", ".md"):
        return parse_text(path)
    if pdf_backend == "docling":
        return parse_with_docling(path)
    if suffix == ".pdf":
        return parse_pdf(path, ocr=ocr, ocr_lang=ocr_lang)
    if suffix == ".docx":
        return parse_docx(path)
    raise ValueError(f"Unsupported document type: {suffix}")
