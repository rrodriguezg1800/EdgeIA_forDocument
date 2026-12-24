"""Text-to-SQL over the Excel tables.

The SLM never does arithmetic. It writes one SELECT, constrained by a grammar
to start with SELECT and contain a single statement; the store then runs it on a
read-only connection whose authorizer only allows reading the xl_* tables.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .ingest.entities import norm_text
from .store import SqlRejected

SELECT_GRAMMAR = 'root ::= "SELECT " [^;]+'
_VERDICT_RE = re.compile(r"\bcase\b.*?\bthen\s+'", re.I | re.S)  # CASE ... THEN 'literal'

_SYSTEM = """Eres un generador de consultas SQL para SQLite. Escribe UNA sola sentencia SELECT que responda la pregunta.
Reglas:
- Usa únicamente las tablas y columnas listadas, con sus nombres exactos entre comillas dobles.
- Para comparar texto usa LIKE con comodines y minúsculas: lower("columna") LIKE '%valor%'.
- Las fechas son texto con formato AAAA-MM-DD; para un año usa: "fecha" LIKE '2024%'.
- Los porcentajes se guardan como fracción (0.15 significa 15%).
- Si la pregunta pide un total, promedio, máximo, mínimo o conteo, usa SUM, AVG, MAX, MIN o COUNT.
- Si listas filas, incluye las columnas que las identifican y termina con LIMIT 40.
- Devuelve datos de las tablas, nunca conclusiones: no uses CASE para escribir textos como 'Sí' o 'No'. Si la pregunta compara un valor con algo que no está en las tablas, devuelve solo el valor de la tabla.
- Devuelve solo el SQL, sin explicaciones.

Ejemplo:
Pregunta: ¿Cuánto suman las ventas de la región Norte?
SQL: SELECT SUM("ventas") AS total_ventas FROM "xl_d1_ventas_1" WHERE lower("region") LIKE '%norte%'"""


@dataclass
class SqlResult:
    sql: str = ""
    columns: list[str] = field(default_factory=list)
    rows: list[tuple] = field(default_factory=list)
    truncated: bool = False
    tables: list[dict] = field(default_factory=list)  # metadata of the tables offered to the model
    error: str = ""
    attempts: int = 0

    @property
    def ok(self) -> bool:
        return bool(self.sql) and not self.error

    def used_tables(self) -> list[dict]:
        used = [t for t in self.tables if t["table_name"].lower() in self.sql.lower()]
        return used or self.tables

    def as_markdown(self) -> str:
        if not self.rows:
            return "(la consulta no devolvió filas)"
        def cell(value) -> str:
            if isinstance(value, float):
                return f"{value:.4f}".rstrip("0").rstrip(".")
            return "" if value is None else str(value)
        if len(self.rows) == 1 and len(self.columns) <= 6:
            # A single row reads better for a small model as "name = value" than as a table.
            return "; ".join(f"{name} = {cell(value)}" for name, value in zip(self.columns, self.rows[0]))
        lines = ["| " + " | ".join(self.columns) + " |", "|" + " --- |" * len(self.columns)]
        lines += ["| " + " | ".join(cell(v) for v in row) + " |" for row in self.rows]
        if self.truncated:
            lines.append(f"(solo se muestran las primeras {len(self.rows)} filas)")
        return "\n".join(lines)


def describe_table(table: dict, question: str, store) -> str:
    """Schema text for the prompt: column names, types, ranges, samples, and any
    stored value that the question mentions (value linking helps small models a lot)."""
    flat_question = f" {norm_text(question)} "
    lines = [f'Tabla "{table["table_name"]}": «{table["title"]}» (archivo {table["doc_name"]}, '
             f'hoja {table["sheet"]}), {table["n_rows"]} filas. Columnas:']
    for column in table["columns"]:
        stats = column.get("stats", {})
        detail = f'encabezado «{column["header"]}»'
        if column["semantic"] in ("integer", "number") and "min" in stats:
            detail += f'; rango {stats["min"]} a {stats["max"]}'
            if column.get("unit"):
                detail += f'; unidad {column["unit"]}' + (" (guardado como fracción)" if column["unit"] == "%" else "")
        elif column["semantic"] == "date" and "min" in stats:
            detail += f'; fechas AAAA-MM-DD de {stats["min"]} a {stats["max"]}'
        elif column["semantic"] == "text" and stats.get("samples"):
            detail += "; ejemplos: " + ", ".join(f"'{str(s)[:30]}'" for s in stats["samples"][:4])
            mentioned = [v for v in store.distinct_text_values(table["table_name"], column["name"], 2000)
                         if len(norm_text(v)) >= 3 and f" {norm_text(v)} " in flat_question]
            if mentioned:
                detail += "; valores mencionados en la pregunta: " + ", ".join(f"'{v}'" for v in mentioned[:4])
        lines.append(f'  "{column["name"]}" {column["sqltype"]} -- {detail}')
    return "\n".join(lines)


def clean_sql(text: str) -> str:
    text = re.sub(r"```(?:sql)?", "", text, flags=re.I).strip()
    match = re.search(r"(?is)\b(select|with)\b.*", text)
    text = match.group(0) if match else text
    text = text.split(";")[0]
    text = re.split(r"\n\s*\n", text)[0]
    text = re.split(r"(?im)^\s*(sql|pregunta|respuesta|explicaci[oó]n)\s*:", text)[0]  # echoed prompt labels
    text = re.sub(r"\s--.*", "", text)  # a trailing comment in which the model explains itself
    return text.strip().rstrip(".").strip()  # ...or ends the statement like a sentence


def answer_with_sql(question: str, store, retriever, llm, cfg) -> SqlResult | None:
    """Pick candidate tables, have the SLM write a SELECT, run it. cfg is SqlCfg."""
    tables = store.list_xl_tables()
    if not tables or llm is None:
        return None
    if len(tables) > cfg.max_tables:
        hits = retriever.search(question, mode="hybrid", k=cfg.max_tables, kinds=["table_schema"])
        wanted = [hit.table_name for hit in hits]
        ranked = [t for name in wanted for t in tables if t["table_name"] == name]
        tables = ranked or tables[: cfg.max_tables]

    schema = "\n\n".join(describe_table(t, question, store) for t in tables)
    messages = [{"role": "system", "content": _SYSTEM},
                {"role": "user", "content": f"{schema}\n\nPregunta: {question}\nSQL:"}]
    valid = "\n".join(f'"{t["table_name"]}": ' + ", ".join(f'"{c["name"]}"' for c in t["columns"]) for t in tables)
    result = SqlResult(tables=tables)
    for attempt in range(cfg.retries + 1):
        result.attempts = attempt + 1
        try:
            completion = llm.complete(messages, max_tokens=220, temperature=0.0, grammar=SELECT_GRAMMAR,
                                      stop=[";", "\n\n", "```"])
        except Exception as exc:
            result.error = f"El modelo no pudo generar SQL: {exc}"
            return result
        result.sql = clean_sql(completion.text)
        try:
            if _VERDICT_RE.search(result.sql):
                # The query answers the question itself ('Sí'/'No') with only the tables in view. Its
                # output would reach the answer prompt labelled as an exact result, so it is refused.
                raise SqlRejected("la consulta devuelve un texto fijo con CASE en lugar de datos de la tabla; "
                                  "devuelve las columnas con los valores y no escribas conclusiones")
            result.columns, result.rows, result.truncated = store.run_readonly_sql(result.sql, cfg.max_rows)
            result.error = ""
            return result
        except SqlRejected as exc:
            result.error = str(exc)
            messages += [{"role": "assistant", "content": result.sql},
                         {"role": "user", "content": f"Esa consulta falló con el error: {exc}.\n"
                                                     f"Los únicos nombres válidos de tabla y columna son:\n{valid}\n"
                                                     "Escribe la consulta corregida, con los nombres entre comillas "
                                                     "dobles."}]
    return result
