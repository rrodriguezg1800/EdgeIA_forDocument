"""Single-file SQLite store.

One database holds everything: document registry, chunks with their embedding
(float32 BLOB), the FTS5 keyword index, the Excel data as real SQL tables
(xl_*), the entity links that connect formats, and the metric log.
"""
from __future__ import annotations

import json
import re
import sqlite3
import threading
import unicodedata
from datetime import datetime
from pathlib import Path

import numpy as np

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS documents(
    id INTEGER PRIMARY KEY,
    path TEXT UNIQUE NOT NULL,
    name TEXT NOT NULL,
    kind TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    n_chunks INTEGER DEFAULT 0,
    n_tables INTEGER DEFAULT 0,
    ingested_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS chunks(
    id INTEGER PRIMARY KEY,
    doc_id INTEGER NOT NULL,
    kind TEXT NOT NULL,
    text TEXT NOT NULL,
    context TEXT DEFAULT '',
    locator TEXT DEFAULT '',
    table_name TEXT,
    embedding BLOB);
CREATE INDEX IF NOT EXISTS ix_chunks_doc ON chunks(doc_id);
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(body, tokenize='unicode61 remove_diacritics 2');
CREATE TABLE IF NOT EXISTS entities(
    id INTEGER PRIMARY KEY, norm TEXT UNIQUE NOT NULL, display TEXT NOT NULL, etype TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS entity_links(
    entity_id INTEGER NOT NULL, chunk_id INTEGER NOT NULL, PRIMARY KEY(entity_id, chunk_id)) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS ix_links_chunk ON entity_links(chunk_id);
CREATE TABLE IF NOT EXISTS xl_tables(
    table_name TEXT PRIMARY KEY, doc_id INTEGER NOT NULL, sheet TEXT, cell_range TEXT,
    title TEXT, columns_json TEXT, n_rows INTEGER);
CREATE TABLE IF NOT EXISTS metrics(
    id INTEGER PRIMARY KEY, ts TEXT, run_id TEXT, label TEXT, stage TEXT,
    seconds REAL, rss_peak_mb REAL, extra_json TEXT);
"""

_STOPWORDS = set(
    "a al algo ante con como cual cuales de del desde donde el ella ellos en entre era es esa ese eso "
    "esta este esto fue ha han hay la las le les lo los mas me mi o para pero por que se segun ser si "
    "sin sobre su sus te tiene un una uno unos y ya the of and to in is are was for on with by at from "
    "this that what which how".split()
)
_BLOCKED_SQL_FUNCTIONS = {"load_extension", "readfile", "writefile", "edit", "fts5", "zeroblob"}


class SqlRejected(Exception):
    """A generated SQL statement was refused or failed."""


def quote_ident(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def fts_query(text: str) -> str:
    """Turn free text into a safe FTS5 query: OR of quoted terms, plus phrases for codes."""
    raw = unicodedata.normalize("NFKD", text.lower())
    raw = "".join(ch for ch in raw if not unicodedata.combining(ch))
    terms: list[str] = []
    for code in re.findall(r"\w+(?:[-/.]\w+)+", raw):
        parts = re.findall(r"\w+", code)
        if len(parts) > 1:
            terms.append('"' + " ".join(parts) + '"')
    for token in re.findall(r"\w+", raw):
        if len(token) > 1 and token not in _STOPWORDS:
            terms.append(f'"{token}"')
    return " OR ".join(dict.fromkeys(terms))


class Store:
    def __init__(self, path: Path, vector_backend: str = "auto") -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.conn = sqlite3.connect(str(self.path), check_same_thread=False)
        self.conn.executescript(SCHEMA)
        self.conn.commit()
        self.vector_backend = self._init_vector_backend(vector_backend)
        self._matrix: tuple[np.ndarray, np.ndarray, list[str]] | None = None
        self._entity_index: dict[str, int] | None = None

    def _init_vector_backend(self, wanted: str) -> str:
        if wanted in ("auto", "sqlite-vec"):
            try:
                import sqlite_vec

                self.conn.enable_load_extension(True)
                sqlite_vec.load(self.conn)
                self.conn.enable_load_extension(False)
                return "sqlite-vec"
            except Exception as exc:
                if wanted == "sqlite-vec":
                    raise RuntimeError(f"sqlite-vec could not be loaded: {exc}") from exc
        return "numpy"

    def close(self) -> None:
        with self.lock:
            self.conn.close()

    # ------------------------------------------------------------------ meta
    def get_meta(self, key: str) -> str | None:
        with self.lock:
            row = self.conn.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        return row[0] if row else None

    def set_meta(self, key: str, value: str) -> None:
        with self.lock:
            self.conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES(?, ?)", (key, value))
            self.conn.commit()

    # ------------------------------------------------------------- documents
    def find_document(self, path: str) -> tuple[int, str] | None:
        with self.lock:
            row = self.conn.execute("SELECT id, sha256 FROM documents WHERE path=?", (path,)).fetchone()
        return (row[0], row[1]) if row else None

    def add_document(self, path: str, name: str, kind: str, sha256: str) -> int:
        with self.lock:
            cur = self.conn.execute(
                "INSERT INTO documents(path, name, kind, sha256, ingested_at) VALUES(?,?,?,?,?)",
                (path, name, kind, sha256, datetime.now().isoformat(timespec="seconds")),
            )
            self.conn.commit()
            return int(cur.lastrowid)

    def finish_document(self, doc_id: int, n_chunks: int, n_tables: int) -> None:
        with self.lock:
            self.conn.execute("UPDATE documents SET n_chunks=?, n_tables=? WHERE id=?", (n_chunks, n_tables, doc_id))
            self.conn.commit()

    def list_documents(self) -> list[dict]:
        with self.lock:
            rows = self.conn.execute(
                "SELECT id, name, kind, n_chunks, n_tables, ingested_at, path, sha256 FROM documents ORDER BY id"
            ).fetchall()
        keys = ("id", "name", "kind", "n_chunks", "n_tables", "ingested_at", "path", "sha256")
        return [dict(zip(keys, row)) for row in rows]

    def delete_document(self, doc_id: int) -> None:
        with self.lock:
            tables = [r[0] for r in self.conn.execute("SELECT table_name FROM xl_tables WHERE doc_id=?", (doc_id,))]
            for table in tables:
                self.conn.execute(f"DROP TABLE IF EXISTS {quote_ident(table)}")
            self.conn.execute("DELETE FROM xl_tables WHERE doc_id=?", (doc_id,))
            sub = "(SELECT id FROM chunks WHERE doc_id=?)"
            self.conn.execute(f"DELETE FROM chunks_fts WHERE rowid IN {sub}", (doc_id,))
            self.conn.execute(f"DELETE FROM entity_links WHERE chunk_id IN {sub}", (doc_id,))
            self.conn.execute("DELETE FROM chunks WHERE doc_id=?", (doc_id,))
            self.conn.execute("DELETE FROM documents WHERE id=?", (doc_id,))
            self.conn.commit()
            self._invalidate()

    def reset(self) -> None:
        for doc in self.list_documents():
            self.delete_document(doc["id"])
        with self.lock:
            self.conn.execute("DELETE FROM entities")
            self.conn.execute("DELETE FROM entity_links")
            self.conn.execute("DELETE FROM meta")
            self.conn.commit()
            self.conn.execute("VACUUM")
            self._invalidate()

    def _invalidate(self) -> None:
        self._matrix = None
        self._entity_index = None

    # ---------------------------------------------------------------- chunks
    def add_chunks(self, doc_id: int, doc_name: str, chunks: list, embeddings: np.ndarray) -> list[int]:
        """Insert chunks (objects with kind/text/context/locator/table_name) and their vectors."""
        ids: list[int] = []
        vectors = np.asarray(embeddings, dtype=np.float32)
        with self.lock:
            for chunk, vector in zip(chunks, vectors):
                cur = self.conn.execute(
                    "INSERT INTO chunks(doc_id, kind, text, context, locator, table_name, embedding) "
                    "VALUES(?,?,?,?,?,?,?)",
                    (doc_id, chunk.kind, chunk.text, chunk.context, chunk.locator, chunk.table_name, vector.tobytes()),
                )
                chunk_id = int(cur.lastrowid)
                self.conn.execute(
                    "INSERT INTO chunks_fts(rowid, body) VALUES(?, ?)",
                    (chunk_id, f"{doc_name} {chunk.context}\n{chunk.text}"),
                )
                ids.append(chunk_id)
            self.conn.commit()
            self._invalidate()
        return ids

    def count_chunks(self) -> int:
        with self.lock:
            return int(self.conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0])

    def get_chunks(self, ids: list[int]) -> dict[int, dict]:
        if not ids:
            return {}
        marks = ",".join("?" * len(ids))
        with self.lock:
            rows = self.conn.execute(
                "SELECT c.id, c.doc_id, d.name, c.kind, c.text, c.context, c.locator, c.table_name "
                f"FROM chunks c JOIN documents d ON d.id = c.doc_id WHERE c.id IN ({marks})",
                ids,
            ).fetchall()
        keys = ("chunk_id", "doc_id", "doc_name", "kind", "text", "context", "locator", "table_name")
        return {row[0]: dict(zip(keys, row)) for row in rows}

    def iter_chunk_texts(self) -> list[tuple[int, str]]:
        with self.lock:
            return self.conn.execute("SELECT id, context || char(10) || text FROM chunks").fetchall()

    # ---------------------------------------------------------------- search
    def vector_search(self, query: np.ndarray, k: int, kinds: list[str] | None = None) -> list[tuple[int, float]]:
        """Cosine similarity, exhaustive. Returns (chunk_id, similarity) best first."""
        q = np.asarray(query, dtype=np.float32)
        if self.vector_backend == "sqlite-vec":
            where = "embedding IS NOT NULL"
            params: list = [q.tobytes()]
            if kinds:
                where += f" AND kind IN ({','.join('?' * len(kinds))})"
                params += kinds
            params.append(k)
            with self.lock:
                rows = self.conn.execute(
                    f"SELECT id, vec_distance_cosine(embedding, ?) AS d FROM chunks WHERE {where} "
                    "ORDER BY d LIMIT ?",
                    params,
                ).fetchall()
            return [(int(i), 1.0 - float(d)) for i, d in rows]
        ids, matrix, chunk_kinds = self._load_matrix()
        if len(ids) == 0:
            return []
        scores = matrix @ (q / (np.linalg.norm(q) or 1.0))
        if kinds:
            mask = np.array([kind in kinds for kind in chunk_kinds])
            scores = np.where(mask, scores, -np.inf)
        order = np.argsort(-scores)[:k]
        return [(int(ids[i]), float(scores[i])) for i in order if np.isfinite(scores[i])]

    def _load_matrix(self) -> tuple[np.ndarray, np.ndarray, list[str]]:
        if self._matrix is None:
            with self.lock:
                rows = self.conn.execute(
                    "SELECT id, embedding, kind FROM chunks WHERE embedding IS NOT NULL"
                ).fetchall()
            if rows:
                matrix = np.vstack([np.frombuffer(blob, dtype=np.float32) for _, blob, _ in rows])
                norms = np.linalg.norm(matrix, axis=1, keepdims=True)
                matrix = matrix / np.where(norms == 0, 1.0, norms)
            else:
                matrix = np.zeros((0, 1), dtype=np.float32)
            self._matrix = (np.array([r[0] for r in rows]), matrix, [r[2] for r in rows])
        return self._matrix

    def bm25_search(self, text: str, k: int, kinds: list[str] | None = None) -> list[tuple[int, float]]:
        query = fts_query(text)
        if not query:
            return []
        sql = "SELECT chunks_fts.rowid, bm25(chunks_fts) FROM chunks_fts"
        params: list = [query]
        if kinds:
            sql += (" JOIN chunks c ON c.id = chunks_fts.rowid WHERE chunks_fts MATCH ? "
                    f"AND c.kind IN ({','.join('?' * len(kinds))})")
            params += kinds
        else:
            sql += " WHERE chunks_fts MATCH ?"
        sql += " ORDER BY bm25(chunks_fts) LIMIT ?"
        params.append(k)
        with self.lock:
            rows = self.conn.execute(sql, params).fetchall()
        return [(int(i), -float(score)) for i, score in rows]

    # ----------------------------------------------------------- Excel tables
    def create_xl_table(self, table_name: str, doc_id: int, sheet: str, cell_range: str, title: str,
                        columns: list[dict], rows: list[list], row_numbers: list[int]) -> None:
        cols_sql = ", ".join(f"{quote_ident(c['name'])} {c['sqltype']}" for c in columns)
        marks = ",".join("?" * (len(columns) + 1))
        with self.lock:
            self.conn.execute(f"DROP TABLE IF EXISTS {quote_ident(table_name)}")
            self.conn.execute(f'CREATE TABLE {quote_ident(table_name)} ("_fila" INTEGER, {cols_sql})')
            self.conn.executemany(
                f"INSERT INTO {quote_ident(table_name)} VALUES({marks})",
                [[number, *values] for number, values in zip(row_numbers, rows)],
            )
            self.conn.execute(
                "INSERT OR REPLACE INTO xl_tables VALUES(?,?,?,?,?,?,?)",
                (table_name, doc_id, sheet, cell_range, title, json.dumps(columns, ensure_ascii=False), len(rows)),
            )
            self.conn.commit()

    def list_xl_tables(self) -> list[dict]:
        with self.lock:
            rows = self.conn.execute(
                "SELECT t.table_name, t.doc_id, d.name, t.sheet, t.cell_range, t.title, t.columns_json, t.n_rows "
                "FROM xl_tables t JOIN documents d ON d.id = t.doc_id ORDER BY t.table_name"
            ).fetchall()
        keys = ("table_name", "doc_id", "doc_name", "sheet", "cell_range", "title", "columns", "n_rows")
        out = []
        for row in rows:
            item = dict(zip(keys, row))
            item["columns"] = json.loads(item["columns"])
            out.append(item)
        return out

    def distinct_text_values(self, table_name: str, column: str, limit: int = 3000) -> list[str]:
        with self.lock:
            rows = self.conn.execute(
                f"SELECT DISTINCT {quote_ident(column)} FROM {quote_ident(table_name)} "
                f"WHERE {quote_ident(column)} IS NOT NULL LIMIT ?",
                (limit,),
            ).fetchall()
        return [str(r[0]) for r in rows]

    def run_readonly_sql(self, sql: str, max_rows: int = 50) -> tuple[list[str], list[tuple], bool]:
        """Run one SELECT against the xl_* tables only. Returns (columns, rows, truncated).

        Enforced three ways: a read-only connection, an authorizer that allows
        nothing except reading registered Excel tables, and a step budget.
        """
        statement = sql.strip().rstrip(";").strip()
        if not re.match(r"(?is)^(select|with)\b", statement):
            raise SqlRejected("Only SELECT statements are allowed.")
        if ";" in statement:
            raise SqlRejected("Only a single statement is allowed.")
        with self.lock:
            allowed = {r[0] for r in self.conn.execute("SELECT table_name FROM xl_tables")}

        def authorizer(action, arg1, arg2, _db, _source):
            if action in (sqlite3.SQLITE_SELECT, sqlite3.SQLITE_RECURSIVE):
                return sqlite3.SQLITE_OK
            if action == sqlite3.SQLITE_READ:
                return sqlite3.SQLITE_OK if arg1 in allowed else sqlite3.SQLITE_DENY
            if action == sqlite3.SQLITE_FUNCTION:
                blocked = (arg2 or "").lower() in _BLOCKED_SQL_FUNCTIONS
                return sqlite3.SQLITE_DENY if blocked else sqlite3.SQLITE_OK
            return sqlite3.SQLITE_DENY

        budget = {"ticks": 0}

        def progress() -> int:
            budget["ticks"] += 1
            return 1 if budget["ticks"] > 2000 else 0  # about 20 million VM steps

        columns_known = {"_fila"} | allowed
        with self.lock:
            for (columns_json,) in self.conn.execute("SELECT columns_json FROM xl_tables"):
                columns_known |= {c["name"] for c in json.loads(columns_json)}

        readonly = sqlite3.connect(self.path.resolve().as_uri() + "?mode=ro", uri=True)
        try:
            # SQLite silently reads an unknown "identifier" as a string literal, so a
            # hallucinated column would return a wrong number instead of an error.
            if hasattr(readonly, "setconfig"):  # Python 3.12+
                readonly.setconfig(sqlite3.SQLITE_DBCONFIG_DQS_DML, False)
            else:
                aliases = set(re.findall(r'(?i)\bAS\s+"([^"]+)"', statement))
                for identifier in re.findall(r'"([^"]+)"', statement):
                    if identifier not in columns_known and identifier not in aliases:
                        raise SqlRejected(f'no such column or table: "{identifier}"')
            readonly.set_authorizer(authorizer)
            readonly.set_progress_handler(progress, 10_000)
            cursor = readonly.execute(statement)
            columns = [d[0] for d in cursor.description or []]
            rows = cursor.fetchmany(max_rows + 1)
        except sqlite3.Error as exc:
            raise SqlRejected(str(exc)) from exc
        finally:
            readonly.close()
        return columns, rows[:max_rows], len(rows) > max_rows

    # --------------------------------------------------------------- entities
    def replace_entities(self, items: list[tuple[str, str, str, list[int]]]) -> None:
        """items: (normalized form, display form, type, chunk ids)."""
        with self.lock:
            self.conn.execute("DELETE FROM entity_links")
            self.conn.execute("DELETE FROM entities")
            for norm, display, etype, chunk_ids in items:
                cur = self.conn.execute(
                    "INSERT INTO entities(norm, display, etype) VALUES(?,?,?)", (norm, display, etype))
                self.conn.executemany(
                    "INSERT OR IGNORE INTO entity_links VALUES(?, ?)",
                    [(cur.lastrowid, chunk_id) for chunk_id in chunk_ids],
                )
            self.conn.commit()
            self._entity_index = None

    def entity_index(self) -> dict[str, int]:
        if self._entity_index is None:
            with self.lock:
                self._entity_index = dict(self.conn.execute("SELECT norm, id FROM entities").fetchall())
        return self._entity_index

    def entity_info(self, ids: list[int]) -> dict[int, tuple[str, int]]:
        """entity id -> (display form, number of linked chunks)."""
        if not ids:
            return {}
        marks = ",".join("?" * len(ids))
        with self.lock:
            rows = self.conn.execute(
                "SELECT e.id, e.display, COUNT(l.chunk_id) FROM entities e "
                f"JOIN entity_links l ON l.entity_id = e.id WHERE e.id IN ({marks}) GROUP BY e.id",
                ids,
            ).fetchall()
        return {int(r[0]): (r[1], int(r[2])) for r in rows}

    def entities_for_chunks(self, chunk_ids: list[int]) -> list[tuple[int, int]]:
        if not chunk_ids:
            return []
        marks = ",".join("?" * len(chunk_ids))
        with self.lock:
            return self.conn.execute(
                f"SELECT chunk_id, entity_id FROM entity_links WHERE chunk_id IN ({marks})", chunk_ids
            ).fetchall()

    def chunks_for_entities(self, entity_ids: list[int]) -> list[tuple[int, int, int]]:
        """(entity_id, chunk_id, doc_id) for every chunk linked to the entities."""
        if not entity_ids:
            return []
        marks = ",".join("?" * len(entity_ids))
        with self.lock:
            return self.conn.execute(
                "SELECT l.entity_id, l.chunk_id, c.doc_id FROM entity_links l "
                f"JOIN chunks c ON c.id = l.chunk_id WHERE l.entity_id IN ({marks})",
                entity_ids,
            ).fetchall()

    # ---------------------------------------------------------------- metrics
    def save_metrics(self, run_id: str, label: str, records: list) -> None:
        now = datetime.now().isoformat(timespec="seconds")
        with self.lock:
            self.conn.executemany(
                "INSERT INTO metrics(ts, run_id, label, stage, seconds, rss_peak_mb, extra_json) "
                "VALUES(?,?,?,?,?,?,?)",
                [(now, run_id, label, r.stage, r.seconds, r.rss_peak_mb,
                  json.dumps(r.extra, ensure_ascii=False, default=str)) for r in records],
            )
            self.conn.commit()

    def stats(self) -> dict:
        with self.lock:
            one = lambda sql: self.conn.execute(sql).fetchone()[0]  # noqa: E731
            return {
                "documents": one("SELECT COUNT(*) FROM documents"),
                "chunks": one("SELECT COUNT(*) FROM chunks"),
                "excel_tables": one("SELECT COUNT(*) FROM xl_tables"),
                "entities": one("SELECT COUNT(*) FROM entities"),
                "entity_links": one("SELECT COUNT(*) FROM entity_links"),
                "vector_backend": self.vector_backend,
                "db_mb": round(self.path.stat().st_size / 1024**2, 2) if self.path.exists() else 0,
            }
