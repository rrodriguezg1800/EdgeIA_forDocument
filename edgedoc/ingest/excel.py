"""Structural Excel parsing.

A workbook is not treated as text. Each sheet is scanned for tables; every table
is returned with typed columns so it can be stored twice:

* as a real SQL table (exact filters and aggregates), and
* as text "cards" (one schema card per table, one card per row) that are embedded
  in the same vector space as the PDF and Word chunks.

Handled along the way: merged cells, two-level headers, title rows, total rows
(kept out of the data so sums are not double counted), units taken from number
formats, and formulas (cached value, LibreOffice recalculation if installed, or
a small built-in evaluator for arithmetic and simple aggregates).
"""
from __future__ import annotations

import ast
import csv
import datetime as dt
import math
import re
import shutil
import subprocess
import tempfile
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from .chunking import Chunk

MAX_ROWS = 200_000
MAX_COLS = 256
_TOTAL_EXACT_RE = re.compile(r"\s*(sub\s*-?\s*)?(gran\s+|grand\s+)?(total(es)?|suma|sum)\s*:?\s*", re.I)
_TOTAL_LOOSE_RE = re.compile(r"^\s*(sub\s*-?\s*)?(gran\s+|grand\s+)?total(es)?\b", re.I)
_NULLISH = {"", "-", "--", "n/a", "na", "n.a.", "nd", "n.d.", "s/d", "null", "none"}
_RESERVED = {"select", "from", "where", "group", "order", "by", "table", "index", "to", "in", "as", "on",
             "and", "or", "not", "null", "limit", "join", "values", "set", "case", "when", "then", "else",
             "end", "desc", "asc", "all", "is", "like", "between", "having", "union", "default", "check",
             "primary", "key", "references", "transaction", "column", "add", "create", "drop", "if"}
_SEMANTIC_ES = {"integer": "entero", "number": "número", "date": "fecha", "text": "texto"}


@dataclass
class Column:
    name: str  # SQL identifier
    header: str  # header as written in the sheet
    sqltype: str
    semantic: str  # integer | number | date | text
    letter: str  # Excel column letter
    unit: str = ""
    stats: dict = field(default_factory=dict)


@dataclass
class ParsedTable:
    sheet: str
    title: str
    cell_range: str
    columns: list[Column]
    rows: list[list]
    row_numbers: list[int]
    totals: list[str] = field(default_factory=list)
    formulas: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


@dataclass
class ParsedWorkbook:
    tables: list[ParsedTable] = field(default_factory=list)
    texts: list[tuple[str, str, str]] = field(default_factory=list)  # (sheet, locator, text)
    warnings: list[str] = field(default_factory=list)


# ----------------------------------------------------------------- helpers
def col_letter(index: int) -> str:
    """1-based column number -> Excel letter."""
    letters = ""
    while index:
        index, rem = divmod(index - 1, 26)
        letters = chr(65 + rem) + letters
    return letters


def _col_number(letters: str) -> int:
    number = 0
    for ch in letters:
        number = number * 26 + ord(ch) - 64
    return number


def slug(text, fallback: str = "col") -> str:
    flat = unicodedata.normalize("NFKD", str(text)).encode("ascii", "ignore").decode().lower()
    flat = re.sub(r"[^a-z0-9]+", "_", flat).strip("_")[:48].strip("_") or fallback
    if flat[0].isdigit():
        flat = "c_" + flat
    if flat in _RESERVED:
        flat += "_"
    return flat


def _is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and not (
        isinstance(value, float) and (math.isnan(value) or math.isinf(value)))


def _iso(value) -> str:
    if isinstance(value, dt.datetime):
        if value.time() == dt.time(0, 0):
            return value.date().isoformat()
        return value.isoformat(sep=" ", timespec="seconds")
    return value.isoformat()


def fmt_value(value, column: Column | None = None) -> str:
    """Render a cell for a text card. No thousands separators: they are ambiguous across locales."""
    if value is None:
        return "(vacío)"
    unit = column.unit if column else ""
    if _is_number(value):
        if unit == "%":
            return f"{value * 100:.2f}".rstrip("0").rstrip(".") + "%"
        text = str(value) if isinstance(value, int) else f"{value:.4f}".rstrip("0").rstrip(".")
        return f"{text} {unit}" if unit else text
    return str(value)


def _unit_from_format(number_format: str | None) -> str:
    if not number_format or number_format == "General":
        return ""
    if "%" in number_format:
        return "%"
    match = re.search(r"\[\$([^\]\-]+)", number_format)
    if match:
        return match.group(1).strip()
    match = re.search(r'"([^"]{1,5})"', number_format)
    if match and re.search(r"[A-Za-z$€£¥/]", match.group(1)):
        return match.group(1).strip()
    for symbol in ("$", "€", "£", "¥"):
        if symbol in number_format:
            return symbol
    return ""


# ------------------------------------------------------- formula evaluation
_FORMULA_TOKEN_RE = re.compile(r"([A-Z]{1,3}\d+):([A-Z]{1,3}\d+)|([A-Z][A-Z0-9.]*)\(|\b([A-Z]{1,3}\d+)\b")
_ALLOWED_NODES = (ast.Expression, ast.BinOp, ast.UnaryOp, ast.Call, ast.Name, ast.Load, ast.Constant,
                  ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.USub, ast.UAdd)


def _flatten(args):
    for arg in args:
        if isinstance(arg, list):
            yield from _flatten(arg)
        else:
            yield arg


def _numbers(args) -> list[float]:
    return [v for v in _flatten(args) if _is_number(v)]


class FormulaEvaluator:
    """Evaluates same-sheet arithmetic and SUM/AVERAGE/MIN/MAX/COUNT/ROUND/ABS/PRODUCT.

    Used only when a workbook has no cached values (files written by scripts or
    report generators and never opened in Excel). Anything else returns None.
    """

    def __init__(self, grid: list[list], formulas: dict[tuple[int, int], str]) -> None:
        self.grid = grid
        self.formulas = formulas
        self.cache: dict[tuple[int, int], object] = {}
        self.visiting: set[tuple[int, int]] = set()
        self.env = {
            "C": self._cell_number, "R": self._range,
            "F_SUM": lambda *a: sum(_numbers(a)),
            "F_AVERAGE": lambda *a: sum(_numbers(a)) / len(_numbers(a)),
            "F_MIN": lambda *a: min(_numbers(a)),
            "F_MAX": lambda *a: max(_numbers(a)),
            "F_COUNT": lambda *a: len(_numbers(a)),
            "F_PRODUCT": lambda *a: math.prod(_numbers(a)),
            "F_ROUND": lambda x, n=0: round(x, int(n)),
            "F_ABS": abs,
        }

    @staticmethod
    def _coords(ref: str) -> tuple[int, int]:
        match = re.fullmatch(r"([A-Z]{1,3})(\d+)", ref)
        return int(match.group(2)) - 1, _col_number(match.group(1)) - 1

    def value(self, r: int, c: int):
        if r < 0 or r >= len(self.grid) or c < 0 or c >= len(self.grid[r]):
            return None
        current = self.grid[r][c]
        if current is None and (r, c) in self.formulas:
            if (r, c) in self.cache:
                return self.cache[(r, c)]
            if (r, c) in self.visiting:
                raise ValueError("circular reference")
            self.visiting.add((r, c))
            try:
                current = self._evaluate(self.formulas[(r, c)])
            finally:
                self.visiting.discard((r, c))
            self.cache[(r, c)] = current
        return current

    def _cell_number(self, ref: str):
        value = self.value(*self._coords(ref))
        if value is None:
            return 0
        if not _is_number(value):
            raise ValueError("non-numeric operand")
        return value

    def _range(self, start: str, end: str) -> list:
        (r0, c0), (r1, c1) = self._coords(start), self._coords(end)
        return [self.value(r, c) for r in range(min(r0, r1), max(r0, r1) + 1)
                for c in range(min(c0, c1), max(c0, c1) + 1)]

    def _evaluate(self, formula: str):
        expression = formula.lstrip("=").replace("$", "").upper()
        if any(ch in expression for ch in '!"[]{}<>=&') or "__" in expression:
            raise ValueError("unsupported formula")

        def replace(match: re.Match) -> str:
            if match.group(1):
                return f'R("{match.group(1)}","{match.group(2)}")'
            if match.group(3):
                return f"F_{match.group(3).replace('.', '_')}("
            return f'C("{match.group(4)}")'

        python = _FORMULA_TOKEN_RE.sub(replace, expression).replace("^", "**")
        python = re.sub(r"(\d)%", r"\1*0.01", python)
        tree = ast.parse(python, mode="eval")
        for node in ast.walk(tree):
            if not isinstance(node, _ALLOWED_NODES):
                raise ValueError("unsupported syntax")
            if isinstance(node, ast.Call) and not (isinstance(node.func, ast.Name) and node.func.id in self.env):
                raise ValueError("unsupported function")
            if isinstance(node, ast.Name) and node.id not in self.env:
                raise ValueError("unknown name")
        return eval(compile(tree, "<formula>", "eval"), {"__builtins__": {}}, self.env)  # noqa: S307

    def fill_missing(self) -> tuple[int, int]:
        """Compute formula cells that have no cached value. Returns (filled, failed)."""
        filled = failed = 0
        for (r, c) in list(self.formulas):
            if r >= len(self.grid) or c >= len(self.grid[r]) or self.grid[r][c] is not None:
                continue
            try:
                result = self.value(r, c)
            except Exception:
                result = None
            if result is None:
                failed += 1
            else:
                filled += 1
        for (r, c), result in self.cache.items():
            if result is not None:
                self.grid[r][c] = result
        return filled, failed


# ------------------------------------------------------- table detection
def _spans(flags: list[bool]) -> list[tuple[int, int]]:
    spans, start = [], None
    for i, flag in enumerate(flags):
        if flag and start is None:
            start = i
        elif not flag and start is not None:
            spans.append((start, i - 1))
            start = None
    if start is not None:
        spans.append((start, len(flags) - 1))
    return spans


def find_regions(grid: list[list]) -> list[tuple[int, int, int, int]]:
    """Blocks of cells separated by fully empty rows or columns: (r0, r1, c0, c1), 0-based inclusive."""
    if not grid:
        return []
    ncols = max(len(row) for row in grid)
    regions = []
    for r0, r1 in _spans([any(v is not None for v in row) for row in grid]):
        col_flags = [any(c < len(grid[r]) and grid[r][c] is not None for r in range(r0, r1 + 1)) for c in range(ncols)]
        for c0, c1 in _spans(col_flags):
            row_flags = [any(v is not None for v in grid[r][c0:c1 + 1]) for r in range(r0, r1 + 1)]
            for s0, s1 in _spans(row_flags):
                regions.append((r0 + s0, r0 + s1, c0, c1))
    return regions


def _infer_column(values: list) -> tuple[str, str, list]:
    cleaned = [None if isinstance(v, str) and v.strip().lower() in _NULLISH else v for v in values]
    present = [v for v in cleaned if v is not None]
    if not present:
        return "TEXT", "text", cleaned
    if all(isinstance(v, bool) for v in present):
        return "INTEGER", "integer", [None if v is None else int(v) for v in cleaned]
    if all(_is_number(v) for v in present):
        if all(float(v).is_integer() and abs(v) < 2**53 for v in present):
            return "INTEGER", "integer", [None if v is None else int(v) for v in cleaned]
        return "REAL", "number", [None if v is None else float(v) for v in cleaned]
    if all(isinstance(v, (dt.datetime, dt.date)) for v in present):
        return "TEXT", "date", [None if v is None else _iso(v) for v in cleaned]
    out = []
    for v in cleaned:
        if v is None:
            out.append(None)
        elif isinstance(v, (dt.datetime, dt.date, dt.time)):
            out.append(_iso(v))
        elif isinstance(v, float) and v.is_integer():
            out.append(str(int(v)))
        else:
            out.append(str(v))
    return "TEXT", "text", out


def _column_stats(semantic: str, values: list) -> dict:
    present = [v for v in values if v is not None]
    if not present:
        return {"empty": True}
    if semantic in ("integer", "number"):
        total = sum(present)
        return {"min": min(present), "max": max(present), "sum": round(total, 4), "avg": round(total / len(present), 4)}
    if semantic == "date":
        return {"min": min(present), "max": max(present)}
    counts = Counter(present)
    return {"distinct": len(counts), "samples": [v for v, _ in counts.most_common(6)]}


def _build_table(sheet: str, grid: list[list], region: tuple[int, int, int, int], merged_h: set,
                 formulas: dict, number_format, title_hint: str = "") -> ParsedTable | None:
    r0, r1, c0, c1 = region
    width = c1 - c0 + 1
    rows = [(r, list(grid[r][c0:c1 + 1])) for r in range(r0, r1 + 1)]
    for _, values in rows:
        values.extend([None] * (width - len(values)))

    titles: list[str] = []
    while len(rows) > 1 and width > 1:
        distinct = {v for v in rows[0][1] if v is not None}
        if len(distinct) == 1 and isinstance(next(iter(distinct)), str):
            titles.append(next(iter(distinct)))
            rows.pop(0)
        else:
            break
    if width < 2 or len(rows) < 2:
        return None

    header_row, header = rows[0]
    filled = [v for v in header if v is not None]
    has_header = len(filled) >= math.ceil(width / 2) and all(isinstance(v, str) for v in filled)
    data_start = 0
    names: list[str | None] = [None] * width
    if has_header:
        names = list(header)
        data_start = 1
        if len(rows) >= 3 and any((header_row, c0 + j) in merged_h for j in range(width)):
            below = rows[1][1]
            below_filled = [v for v in below if v is not None]
            if below_filled and len(below_filled) >= math.ceil(width / 2) and all(isinstance(v, str) for v in below_filled):
                names = []
                for top, sub in zip(header, below):
                    if top is None or top == sub:
                        names.append(sub)
                    elif sub is None:
                        names.append(top)
                    else:
                        names.append(f"{top} > {sub}")
                data_start = 2
    header_rows = {r for r, _ in rows[:data_start]}

    data: list[tuple[int, list]] = []
    total_rows: list[tuple[int, list]] = []
    notes: list[str] = []
    last_filled_row = max((r for r, values in rows if any(v is not None for v in values)), default=r1)
    for r, values in rows[data_start:]:
        filled = [v for v in values if v is not None]
        if not filled:
            continue
        first = filled[0]
        # "Total" alone marks a total row anywhere; "Total 2024" only as the closing row,
        # so a data row such as a company called "Total Energy" is not swallowed.
        is_total = isinstance(first, str) and any(_is_number(v) for v in filled[1:]) and (
            _TOTAL_EXACT_RE.fullmatch(first) or (r == last_filled_row and _TOTAL_LOOSE_RE.match(first)))
        if is_total:
            total_rows.append((r, values))
        elif len(filled) == 1 and isinstance(first, str) and len(first) > 25:
            notes.append(first)
        else:
            data.append((r, values))
    if not data:
        return None

    keep = [j for j in range(width) if names[j] is not None or any(values[j] is not None for _, values in data)]
    columns: list[Column] = []
    converted: list[list] = []
    used: set[str] = {"_fila"}
    for j in keep:
        header_text = str(names[j]).strip() if names[j] is not None else f"col_{j + 1}"
        sqltype, semantic, values = _infer_column([row[j] for _, row in data])
        name = base = slug(header_text, f"col_{j + 1}")
        suffix = 2
        while name in used:
            name = f"{base}_{suffix}"
            suffix += 1
        used.add(name)
        unit = ""
        if semantic in ("integer", "number") and number_format is not None:
            for r, row in data:
                if row[j] is not None:
                    unit = _unit_from_format(number_format(r, c0 + j))
                    break
        columns.append(Column(name, header_text, sqltype, semantic, col_letter(c0 + j + 1), unit,
                              _column_stats(semantic, values)))
        converted.append(values)

    table_rows = [list(values) for values in zip(*converted)]
    row_numbers = [r + 1 for r, _ in data]

    totals_text = []
    for r, values in total_rows:
        cells = [f"{columns[k].header} = {fmt_value(values[j], columns[k])}"
                 for k, j in enumerate(keep) if _is_number(values[j])]
        if cells:
            totals_text.append(f"Fila de totales (fila {r + 1}): " + "; ".join(cells))

    formula_notes = []
    data_row_ids = [r for r, _ in data]
    for k, j in enumerate(keep):
        with_formula = [r for r in data_row_ids if (r, c0 + j) in formulas]
        if with_formula and len(with_formula) >= 0.8 * len(data_row_ids):
            r = with_formula[0]
            formula_notes.append(f"La columna «{columns[k].header}» se calcula con fórmula "
                                 f"(ejemplo {columns[k].letter}{r + 1}: {formulas[(r, c0 + j)]})")
        for r, values in total_rows:
            if (r, c0 + j) in formulas:
                formula_notes.append(f"{columns[k].letter}{r + 1} ({columns[k].header}) {formulas[(r, c0 + j)]} "
                                     f"→ {fmt_value(values[j], columns[k])}")

    first_row = min(header_rows | {data[0][0]})
    last_row = max([data[-1][0]] + [r for r, _ in total_rows])
    cell_range = f"{col_letter(c0 + 1)}{first_row + 1}:{col_letter(c1 + 1)}{last_row + 1}"
    title = " - ".join(titles) or title_hint or sheet
    return ParsedTable(sheet, title, cell_range, columns, table_rows, row_numbers, totals_text,
                       formula_notes[:12], notes)


def tables_from_grid(sheet: str, grid: list[list], merged_h: set | None = None, formulas: dict | None = None,
                     number_format=None, declared: list[tuple[str, tuple[int, int, int, int]]] | None = None,
                     ) -> tuple[list[ParsedTable], list[tuple[str, str, str]]]:
    """Detect every table in one sheet. Returns (tables, free-text regions)."""
    merged_h = merged_h or set()
    formulas = formulas or {}
    tables: list[ParsedTable] = []
    texts: list[tuple[str, str, str]] = []
    work = [list(row) for row in grid]

    for name, (r0, r1, c0, c1) in declared or []:
        table = _build_table(sheet, grid, (r0, r1, c0, c1), merged_h, formulas, number_format, title_hint=name)
        if table:
            tables.append(table)
            for r in range(r0, min(r1 + 1, len(work))):
                for c in range(c0, min(c1 + 1, len(work[r]))):
                    work[r][c] = None

    # A lone text cell is a candidate title for the table below it; if no table
    # follows, it is kept as a free-text note with its own cell address.
    pending_title, pending_locator = "", ""
    for region in find_regions(work):
        r0, r1, c0, c1 = region
        values = [v for r in range(r0, r1 + 1) for v in work[r][c0:c1 + 1] if v is not None]
        distinct = list(dict.fromkeys(values))
        locator = f"{sheet}!{col_letter(c0 + 1)}{r0 + 1}:{col_letter(c1 + 1)}{r1 + 1}"
        if r0 == r1 and len(distinct) == 1 and isinstance(distinct[0], str) and len(distinct[0]) <= 120:
            if pending_title:
                texts.append((sheet, pending_locator, pending_title))
            pending_title, pending_locator = distinct[0], locator
            continue
        table = _build_table(sheet, work, region, merged_h, formulas, number_format, title_hint=pending_title)
        if table:
            tables.append(table)
        else:
            lines = []
            for r in range(r0, r1 + 1):
                cells = list(dict.fromkeys(str(v) for v in work[r][c0:c1 + 1] if v is not None))
                if cells:
                    lines.append(" | ".join(cells))
            text = "\n".join(([pending_title] if pending_title else []) + lines)
            if text.strip():
                texts.append((sheet, locator, text))
        pending_title = ""
    if pending_title:
        texts.append((sheet, pending_locator, pending_title))
    return tables, texts


# ------------------------------------------------------------ file readers
def _find_soffice() -> str | None:
    found = shutil.which("soffice")
    if found:
        return found
    for candidate in (r"C:\Program Files\LibreOffice\program\soffice.exe",
                      r"C:\Program Files (x86)\LibreOffice\program\soffice.exe",
                      "/Applications/LibreOffice.app/Contents/MacOS/soffice"):
        if Path(candidate).is_file():
            return candidate
    return None


def _recalculate_with_libreoffice(path: Path) -> Path | None:
    """Re-save the workbook headless so every formula gets a cached value. Local process, no network."""
    soffice = _find_soffice()
    if not soffice:
        return None
    out_dir = Path(tempfile.mkdtemp(prefix="edgedoc_lo_"))
    try:
        subprocess.run([soffice, "--headless", "--norestore", "--convert-to", "xlsx", "--outdir",
                        str(out_dir), str(path)], check=True, capture_output=True, timeout=180)
    except Exception:
        shutil.rmtree(out_dir, ignore_errors=True)
        return None
    produced = out_dir / (path.stem + ".xlsx")
    return produced if produced.is_file() else None


def _clean(value):
    if isinstance(value, str):
        value = value.strip()
        return value or None
    return value


def parse_excel(path: Path) -> ParsedWorkbook:
    from openpyxl import load_workbook
    from openpyxl.utils import range_boundaries

    result = ParsedWorkbook()
    wb_formulas = load_workbook(str(path), data_only=False)
    wb_values = load_workbook(str(path), data_only=True)

    def formula_map(ws) -> dict[tuple[int, int], str]:
        found = {}
        for row in ws.iter_rows(max_row=min(ws.max_row, MAX_ROWS), max_col=min(ws.max_column, MAX_COLS)):
            for cell in row:
                value = getattr(cell.value, "text", cell.value)  # ArrayFormula carries .text
                if isinstance(value, str) and value.startswith("=") and len(value) > 1:
                    found[(cell.row - 1, cell.column - 1)] = value
        return found

    def missing_cached() -> int:
        count = 0
        for ws in wb_formulas.worksheets:
            values = wb_values[ws.title]
            count += sum(1 for (r, c) in formula_map(ws) if values.cell(row=r + 1, column=c + 1).value is None)
        return count

    recalculated_dir = None
    if missing_cached():
        recalculated = _recalculate_with_libreoffice(path)
        if recalculated:
            recalculated_dir = recalculated.parent
            wb_values = load_workbook(str(recalculated), data_only=True)

    try:
        for ws_f in wb_formulas.worksheets:
            if ws_f.sheet_state != "visible":
                result.warnings.append(f"Hoja oculta omitida: {ws_f.title}")
                continue
            if ws_f.title not in wb_values.sheetnames:
                continue
            ws = wb_values[ws_f.title]
            max_row, max_col = min(ws.max_row or 0, MAX_ROWS), min(ws.max_column or 0, MAX_COLS)
            if (ws.max_row or 0) > MAX_ROWS:
                result.warnings.append(f"{ws.title}: solo se leyeron las primeras {MAX_ROWS} filas.")
            if max_row == 0 or max_col == 0:
                continue
            grid = [[_clean(v) for v in row]
                    for row in ws.iter_rows(min_row=1, max_row=max_row, max_col=max_col, values_only=True)]
            formulas = formula_map(ws_f)
            for (r, c) in formulas:  # a formula string read as a value means "no cached result"
                if r < len(grid) and c < len(grid[r]) and isinstance(grid[r][c], str) and grid[r][c].startswith("="):
                    grid[r][c] = None
            filled, failed = FormulaEvaluator(grid, formulas).fill_missing()
            if filled:
                result.warnings.append(f"{ws.title}: {filled} fórmula(s) sin valor guardado se calcularon localmente.")
            if failed:
                result.warnings.append(f"{ws.title}: {failed} fórmula(s) sin valor guardado no se pudieron calcular "
                                       "(abra y guarde el archivo en Excel o instale LibreOffice).")

            merged_h: set[tuple[int, int]] = set()
            for merged in ws_f.merged_cells.ranges:
                if merged.min_row > max_row or merged.min_col > max_col:
                    continue
                value = grid[merged.min_row - 1][merged.min_col - 1]
                for r in range(merged.min_row, min(merged.max_row, max_row) + 1):
                    for c in range(merged.min_col, min(merged.max_col, max_col) + 1):
                        grid[r - 1][c - 1] = value
                        if merged.max_col > merged.min_col:
                            merged_h.add((r - 1, c - 1))

            declared = []
            for name, table in ws_f.tables.items():
                c0, r0, c1, r1 = range_boundaries(table.ref)
                declared.append((table.displayName or name, (r0 - 1, min(r1, max_row) - 1, c0 - 1, min(c1, max_col) - 1)))

            def number_format(r: int, c: int, ws=ws_f) -> str:
                return ws.cell(row=r + 1, column=c + 1).number_format

            tables, texts = tables_from_grid(ws.title, grid, merged_h, formulas, number_format, declared)
            result.tables.extend(tables)
            result.texts.extend(texts)
    finally:
        wb_formulas.close()
        wb_values.close()
        if recalculated_dir:
            shutil.rmtree(recalculated_dir, ignore_errors=True)
    return result


def _coerce_csv(text: str):
    value = text.strip()
    if not value:
        return None
    if re.fullmatch(r"[+-]?\d+", value):
        digits = value.lstrip("+-")
        return value if len(digits) > 1 and digits[0] == "0" else int(value)  # keep codes like 00123 as text
    if re.fullmatch(r"[+-]?(\d+\.\d*|\.\d+|\d+)([eE][+-]?\d+)?", value):
        return float(value)
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
        try:
            return dt.date.fromisoformat(value)
        except ValueError:
            return value
    return value


def parse_csv(path: Path) -> ParsedWorkbook:
    data = path.read_bytes()
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = data.decode("latin-1")
    try:
        dialect = csv.Sniffer().sniff(text[:8192], delimiters=",;\t|")
    except csv.Error:
        dialect = csv.excel
    rows = [[_coerce_csv(v) for v in row] for row in csv.reader(text.splitlines(), dialect)]
    width = max((len(r) for r in rows), default=0)
    grid = [row + [None] * (width - len(row)) for row in rows[:MAX_ROWS]]
    result = ParsedWorkbook()
    result.tables, result.texts = tables_from_grid(path.stem, grid)
    return result


# ------------------------------------------------------------- text cards
def schema_card(table: ParsedTable, file_name: str) -> str:
    lines = [f"Tabla «{table.title}» — archivo {file_name}, hoja «{table.sheet}», rango {table.cell_range}, "
             f"{len(table.rows)} filas de datos.", "Columnas:"]
    for column in table.columns:
        stats = column.stats
        label = _SEMANTIC_ES[column.semantic] + (f", {column.unit}" if column.unit else "")
        if stats.get("empty"):
            detail = "sin datos"
        elif column.semantic in ("integer", "number"):
            detail = (f"mínimo {fmt_value(stats['min'], column)}, máximo {fmt_value(stats['max'], column)}, "
                      f"suma {fmt_value(stats['sum'], column)}, promedio {fmt_value(stats['avg'], column)}")
        elif column.semantic == "date":
            detail = f"de {stats['min']} a {stats['max']}"
        else:
            samples = ", ".join(str(s)[:40] for s in stats["samples"])
            detail = f"{stats['distinct']} valores distintos; ejemplos: {samples}"
        lines.append(f"- {column.header} ({label}): {detail}")
    lines += table.totals
    if table.formulas:
        lines.append("Fórmulas: " + "; ".join(table.formulas))
    lines += [f"Nota: {note}" for note in table.notes]
    return "\n".join(lines)


def row_card(table: ParsedTable, index: int) -> tuple[str, str]:
    """Return (text, locator) for one data row."""
    row = table.rows[index]
    number = table.row_numbers[index]
    cells = "; ".join(f"{column.header} = {fmt_value(value, column)}"
                      for column, value in zip(table.columns, row) if value is not None)
    locator = f"{table.sheet}!{table.columns[0].letter}{number}:{table.columns[-1].letter}{number}"
    return f"Tabla «{table.title}», hoja «{table.sheet}», fila {number}: {cells}", locator


def table_chunks(table: ParsedTable, table_name: str, file_name: str, max_row_cards: int) -> list[Chunk]:
    chunks = [Chunk("table_schema", schema_card(table, file_name), f"{table.sheet}!{table.cell_range}",
                    table.title, table_name)]
    for index in range(min(len(table.rows), max_row_cards)):
        text, locator = row_card(table, index)
        chunks.append(Chunk("table_row", text, locator, table.title, table_name))
    return chunks


def columns_metadata(table: ParsedTable) -> list[dict]:
    return [{"name": c.name, "header": c.header, "sqltype": c.sqltype, "semantic": c.semantic,
             "unit": c.unit, "stats": c.stats} for c in table.columns]
