"""Query routing: text retrieval, table (SQL) path, or both.

Keyword rules decide first. Only when they are not confident, and an SLM is
loaded, the model classifies the question with JSON-schema-constrained output.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass

from .ingest.entities import norm_text

_AGGREGATE_RE = re.compile(
    r"\b(suma\w*|total(es)?|promedio|media|cuant[oa]s?|maxim[oa]|minim[oa]|mayor(es)?|menor(es)?|"
    r"mas (alt|baj|car|barat|grande|pequen)\w*|cont(ar|eo)|cantidad|numero de|list(a|ar|e|ado)|ranking|"
    r"top|ordena\w*|sum|average|avg|count|how many|how much|highest|lowest|largest|smallest|max|min|list)\b")
_DURATION_RE = re.compile(r"\b(cuant[oa]s?|how (many|much|long)) (tiempo|anos?|dias?|mes(es)?|horas?|semanas?|"
                          r"time|years?|days?|months?|hours?|weeks?)\b")
_TEXT_RE = re.compile(
    r"\b(clausula\w*|articulo\w*|contrato\w*|politica\w*|que dice|segun|resum\w*|explica\w*|describ\w*|"
    r"obligaci\w*|penalidad\w*|plazo\w*|confidencial\w*|procedimiento\w*|clause|policy|contract|"
    r"summar\w*|explain\w*|describe\w*|according)\b")
_ROUTE_SCHEMA = {
    "type": "object",
    "properties": {"route": {"type": "string", "enum": ["text", "table", "hybrid"]}},
    "required": ["route"],
}


@dataclass
class Route:
    route: str  # text | table | hybrid
    confident: bool
    reason: str


def rule_route(question: str, tables: list[dict]) -> Route:
    if not tables:
        return Route("text", True, "no hay tablas cargadas")
    flat = norm_text(question)
    # "¿Cuántos años...?" or "¿Cuánto tiempo...?" asks for a duration stated in a text, not for a count of rows.
    aggregate = bool(_AGGREGATE_RE.search(_DURATION_RE.sub(" ", flat)))
    textual = bool(_TEXT_RE.search(flat))
    # A column header named in the question hints at the tables, unless the header is
    # itself an ordinary document word ("Contrato", "Plazo").
    headers = {norm_text(column["header"]) for table in tables for column in table["columns"]}
    mentions_table = any(len(h) >= 5 and f" {h} " in f" {flat} " and not _TEXT_RE.search(h) for h in headers)
    if aggregate and textual:
        return Route("hybrid", True, "reglas: agregación y referencia a texto")
    if aggregate:
        return Route("table", True, "reglas: pregunta de agregación")
    if mentions_table and textual:
        return Route("hybrid", False, "reglas: menciona una columna y texto")
    if mentions_table:
        return Route("table", False, "reglas: menciona una columna de tabla")
    if textual:
        return Route("text", True, "reglas: referencia a texto de documentos")
    return Route("text", False, "reglas: sin señales claras")


def decide_route(question: str, tables: list[dict], llm=None) -> Route:
    route = rule_route(question, tables)
    if route.confident or llm is None:
        return route
    catalog = "\n".join(
        f"- {t['title']} ({t['doc_name']}): " + ", ".join(c["header"] for c in t["columns"][:12]) for t in tables[:8])
    messages = [
        {"role": "system", "content":
            "Clasifica la pregunta del usuario. Responde en JSON con la clave \"route\":\n"
            "- \"table\": se responde filtrando, contando o calculando sobre las tablas listadas.\n"
            "- \"text\": se responde con el texto de documentos (contratos, políticas, informes).\n"
            "- \"hybrid\": necesita ambas cosas."},
        {"role": "user", "content": f"Tablas disponibles:\n{catalog}\n\nPregunta: {question}"},
    ]
    try:
        completion = llm.complete(messages, max_tokens=24, temperature=0.0, json_schema=_ROUTE_SCHEMA)
        choice = json.loads(completion.text).get("route")
        if choice in ("text", "table", "hybrid"):
            return Route(choice, True, "clasificado por el SLM")
    except Exception:
        pass
    return route
