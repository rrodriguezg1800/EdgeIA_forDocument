"""Structure-aware chunking.

Parsers produce a flat list of Blocks (heading, paragraph, table). Chunks are
built per section: paragraphs are packed up to a token limit (600 by default),
each chunk starts with the last sentences of the previous one (100 tokens by
default), tables keep their header, and every chunk carries its heading path
(used as retrieval context) and a locator (used for citations).

Sizes are measured with the `count` function the caller passes: the embedding
model's tokenizer during ingestion, a tokenizer-free estimate otherwise.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable

from ..embeddings import estimate_tokens

_SENTENCE_RE = re.compile(r"(?<=[.!?;])\s+(?=[A-ZÁÉÍÓÚÑ¿¡0-9\"(])")


@dataclass
class Block:
    kind: str  # "heading" | "para" | "table"
    text: str
    level: int = 1
    page: int | None = None


@dataclass
class Chunk:
    kind: str  # text | table | table_schema | table_row | note
    text: str
    locator: str = ""
    context: str = ""
    table_name: str | None = None

    def embed_text(self, doc_name: str) -> str:
        header = " | ".join(part for part in (doc_name, self.context) if part)
        return f"{header}\n{self.text}"


def n_words(text: str) -> int:
    return len(text.split())


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE_RE.split(text) if s.strip()]


def _hard_split(sentence: str, limit: int, count: Callable[[str], int]) -> list[str]:
    """Cut one sentence that is longer than the limit into runs of words."""
    words = sentence.split()
    per_piece = max(1, int(len(words) * limit / max(count(sentence), 1) * 0.95))
    pieces: list[str] = []
    start = 0
    while start < len(words):
        size = per_piece
        piece = " ".join(words[start:start + size])
        while size > 1 and count(piece) > limit:  # token density is uneven (codes, numbers): shrink until it fits
            size = max(1, int(size * 0.8))
            piece = " ".join(words[start:start + size])
        pieces.append(piece)
        start += size
    return pieces


def _split_long(text: str, limit: int, count: Callable[[str], int]) -> list[str]:
    """Split one oversized paragraph on sentence boundaries (hard split as a last resort)."""
    pieces: list[str] = []
    current: list[str] = []
    used = 0
    for sentence in split_sentences(text) or [text]:
        parts = [sentence] if count(sentence) <= limit else _hard_split(sentence, limit, count)
        for part in parts:
            size = count(part)
            if current and used + size > limit:
                pieces.append(" ".join(current))
                current, used = [], 0
            current.append(part)
            used += size
    if current:
        pieces.append(" ".join(current))
    return pieces


def _tail(pieces: list[str], overlap: int, count: Callable[[str], int]) -> str:
    """The last whole sentences of a chunk, up to `overlap` tokens, to open the next chunk."""
    if overlap <= 0:
        return ""
    kept: list[str] = []
    used = 0
    for sentence in reversed([s for piece in pieces for s in split_sentences(piece)]):
        size = count(sentence)
        if used + size > overlap:
            if not kept:  # the last sentence alone exceeds the overlap: keep its final words
                words = sentence.split()
                kept.append(" ".join(words[-max(1, int(len(words) * overlap / size)):]))
            break
        kept.insert(0, sentence)
        used += size
    return " ".join(kept)


def _locator(pages: list[int | None], section: str) -> str:
    numbers = sorted({p for p in pages if p is not None})
    parts = []
    if numbers:
        parts.append(f"p. {numbers[0]}" if len(numbers) == 1 else f"pp. {numbers[0]}-{numbers[-1]}")
    if section:
        parts.append(section[:70])
    return " · ".join(parts)


def _split_table(markdown: str, limit: int, count: Callable[[str], int]) -> list[str]:
    """A table that exceeds the limit is cut between rows; every part repeats the header."""
    lines = markdown.splitlines()
    if count(markdown) <= limit or len(lines) <= 4:
        return [markdown]
    header, body = lines[:2], lines[2:]
    room = max(1, limit - count("\n".join(header)))
    parts: list[str] = []
    current: list[str] = []
    used = 0
    for line in body:
        size = count(line)
        if current and used + size > room:
            parts.append("\n".join(header + current))
            current, used = [], 0
        current.append(line)
        used += size
    if current:
        parts.append("\n".join(header + current))
    return parts


def chunk_blocks(blocks: list[Block], chunk_tokens: int = 600, overlap_tokens: int = 100,
                 count: Callable[[str], int] = estimate_tokens) -> list[Chunk]:
    """Pack the blocks of each section into chunks of at most `chunk_tokens` tokens.

    Consecutive chunks of a section share `overlap_tokens` tokens (whole sentences
    where possible). The overlap never crosses a heading: a new section starts clean.
    """
    overlap_tokens = max(0, min(overlap_tokens, chunk_tokens // 2))
    body_limit = chunk_tokens - overlap_tokens  # a new piece always fits after the carried overlap
    chunks: list[Chunk] = []
    headings: list[str] = []
    buffer: list[tuple[str, int | None]] = []
    state = {"tokens": 0, "fresh": False}

    def flush(carry: bool) -> None:
        if buffer and state["fresh"]:
            text = "\n".join(piece for piece, _ in buffer)
            if n_words(text) >= 3:
                chunks.append(Chunk("text", text, _locator([p for _, p in buffer], headings[-1] if headings else ""),
                                    " > ".join(headings)))
        tail = ""
        if carry and buffer:
            # At most half of the chunk is repeated, so a short chunk is not duplicated whole.
            tail = _tail([piece for piece, _ in buffer], min(overlap_tokens, state["tokens"] // 2), count)
        last_page = buffer[-1][1] if buffer else None
        buffer.clear()
        state["tokens"], state["fresh"] = 0, False
        if tail:
            buffer.append((tail, last_page))
            state["tokens"] = count(tail)

    for block in blocks:
        text = block.text.strip()
        if not text:
            continue
        if block.kind == "heading":
            flush(carry=False)
            level = max(1, block.level)
            del headings[level - 1:]
            headings.append(text)
        elif block.kind == "table":
            flush(carry=False)
            section = headings[-1] if headings else ""
            for part in _split_table(text, chunk_tokens, count):
                chunks.append(Chunk("table", part, _locator([block.page], section), " > ".join(headings)))
        else:
            for piece in (_split_long(text, body_limit, count) if count(text) > body_limit else [text]):
                size = count(piece)
                if state["fresh"] and state["tokens"] + size > chunk_tokens:
                    flush(carry=True)
                buffer.append((piece, block.page))
                state["tokens"] += size
                state["fresh"] = True
    flush(carry=False)
    return chunks
