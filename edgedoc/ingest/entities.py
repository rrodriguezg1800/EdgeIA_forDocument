"""Entity linking across formats.

The key columns of the Excel tables (project names, contract numbers, people,
suppliers) form a gazetteer. Every chunk, whatever its source, is scanned for
those values and for code-like identifiers. An entity that appears in several
chunks links them, so a contract clause in a PDF can pull in the matching budget
row from a spreadsheet, and the reverse. No language model is involved.
"""
from __future__ import annotations

import re
import unicodedata
from collections import defaultdict

_CODE_RE = re.compile(r"\b[A-Z]{1,6}[-/]\d{2,}(?:[-/.][A-Z0-9]+)*\b|\b[A-Z]{2,6}\d{3,}\b")
_EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
_LONG_NUMBER_RE = re.compile(r"\b\d{8,14}\b")
_GENERIC = set(
    "si no yes true false verdadero falso activo inactivo pendiente pagado pagada cancelado cancelada "
    "aprobado aprobada rechazado rechazada abierto cerrado total subtotal ninguno ninguna otro otros "
    "alto alta medio media bajo baja nuevo nueva completo completa parcial enero febrero marzo abril "
    "mayo junio julio agosto septiembre setiembre octubre noviembre diciembre lunes martes miercoles "
    "jueves viernes sabado domingo open closed pending paid done high medium low none other".split()
)
MAX_TERM_WORDS = 6


def norm_text(text: str) -> str:
    """Lower-case, accent-free, punctuation-free form used to compare mentions."""
    flat = unicodedata.normalize("NFKD", str(text))
    flat = "".join(ch for ch in flat if not unicodedata.combining(ch)).casefold()
    return " ".join(re.findall(r"[a-z0-9]+", flat))


def _usable_term(norm: str) -> bool:
    words = norm.split()
    if not words or len(words) > MAX_TERM_WORDS or len(norm) < 4 or len(norm) > 60:
        return False
    if norm in _GENERIC:
        return False
    if norm.replace(" ", "").isdigit():
        return len(norm.replace(" ", "")) >= 8  # long identifiers only, never years or amounts
    return True


def find_mentions(text: str, vocabulary: dict, first_words: set[str] | None = None) -> set[str]:
    """Exact (normalized) matches of vocabulary terms inside a text."""
    tokens = norm_text(text).split()
    found: set[str] = set()
    for i, token in enumerate(tokens):
        if first_words is not None and token not in first_words:
            continue
        for n in range(1, min(MAX_TERM_WORDS, len(tokens) - i) + 1):
            gram = " ".join(tokens[i:i + n])
            if gram in vocabulary:
                found.add(gram)
    return found


def relink(store, fuzzy: bool = True) -> dict:
    """Rebuild every entity and link from scratch. Cheap enough to run after each ingestion."""
    vocabulary: dict[str, tuple[str, str]] = {}
    for table in store.list_xl_tables():
        for column in table["columns"]:
            if column["semantic"] != "text":
                continue
            for value in store.distinct_text_values(table["table_name"], column["name"]):
                norm = norm_text(value)
                if _usable_term(norm):
                    vocabulary.setdefault(norm, (value.strip(), "tabla"))

    chunks = store.iter_chunk_texts()
    for _, text in chunks:
        for regex, etype in ((_CODE_RE, "codigo"), (_EMAIL_RE, "correo"), (_LONG_NUMBER_RE, "identificador")):
            for match in regex.findall(text):
                norm = norm_text(match)
                if _usable_term(norm):
                    vocabulary.setdefault(norm, (match, etype))
    if not vocabulary:
        store.replace_entities([])
        return {"entities": 0, "links": 0}

    first_words = {term.split()[0] for term in vocabulary}
    buckets: dict[tuple[int, str], list[str]] = defaultdict(list)
    ratio = None
    if fuzzy:
        try:
            from rapidfuzz.fuzz import ratio
        except ImportError:
            ratio = None
    if ratio:
        for term, (_, etype) in vocabulary.items():
            if etype == "tabla" and len(term) >= 8:
                buckets[(len(term.split()), term[:4])].append(term)

    links: dict[str, set[int]] = defaultdict(set)
    for chunk_id, text in chunks:
        for term in find_mentions(text, vocabulary, first_words):
            links[term].add(chunk_id)
        if not buckets:
            continue
        tokens = norm_text(text).split()
        for i, token in enumerate(tokens):  # near-miss spellings of long gazetteer terms
            for n in range(1, min(MAX_TERM_WORDS, len(tokens) - i) + 1):
                candidates = buckets.get((n, token[:4]))
                if not candidates:
                    continue
                gram = " ".join(tokens[i:i + n])
                if gram in vocabulary or len(gram) < 8:
                    continue
                for term in candidates:
                    if abs(len(term) - len(gram)) <= 2 and ratio(term, gram) >= 90:
                        links[term].add(chunk_id)

    cap = max(40, int(0.15 * len(chunks)))  # an entity found almost everywhere links nothing useful
    items = [(term, vocabulary[term][0], vocabulary[term][1], sorted(ids))
             for term, ids in links.items() if 2 <= len(ids) <= cap]
    store.replace_entities(items)
    return {"entities": len(items), "links": sum(len(i[3]) for i in items)}
