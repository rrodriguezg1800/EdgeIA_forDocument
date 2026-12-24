"""Hybrid retrieval: dense vectors + BM25, fused by reciprocal rank, then
expanded one hop through the entity links that connect formats."""
from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass

from .ingest.entities import find_mentions

MODES = ("dense", "bm25", "hybrid", "hybrid+entity")
_RRF_K = 60


@dataclass
class Hit:
    chunk_id: int
    doc_id: int
    doc_name: str
    kind: str
    text: str
    context: str
    locator: str
    table_name: str | None
    score: float
    via: str  # which signal brought the chunk in


class Retriever:
    def __init__(self, store, embedder, cfg) -> None:
        self.store = store
        self.embedder = embedder
        self.cfg = cfg  # RetrievalCfg

    def search(self, query: str, mode: str | None = None, k: int | None = None,
               kinds: list[str] | None = None) -> list[Hit]:
        mode = mode or self.cfg.mode
        if mode not in MODES:
            raise ValueError(f"Unknown retrieval mode: {mode}")
        k = k or self.cfg.k_final

        # Each ranking contributes at least k candidates to the fusion, so the k chunks that
        # reach the SLM are always chosen among at least k dense (and k lexical) results.
        # Three times as many are fetched because the rankings are thinned first (see _thin_rows).
        n_dense, n_bm25 = max(self.cfg.k_dense, k), max(self.cfg.k_bm25, k)
        rankings: dict[str, list[tuple[int, float]]] = {}
        if mode != "bm25":
            rankings["dense"] = self.store.vector_search(self.embedder.embed_query(query), 3 * n_dense, kinds)
        if mode != "dense":
            rankings["bm25"] = self.store.bm25_search(query, 3 * n_bm25, kinds)
        if kinds is None:
            known = self.store.get_chunks([chunk_id for ranking in rankings.values() for chunk_id, _ in ranking])
            rankings = {name: self._thin_rows(ranking, known, max(2, k // 2) + 1)
                        for name, ranking in rankings.items()}
        for name, limit in (("dense", n_dense), ("bm25", n_bm25)):
            if name in rankings:
                rankings[name] = rankings[name][:limit]

        fused: dict[int, float] = defaultdict(float)
        signals: dict[int, list[str]] = defaultdict(list)
        for name, ranking in rankings.items():
            for rank, (chunk_id, _) in enumerate(ranking, 1):
                fused[chunk_id] += 1.0 / (_RRF_K + rank)
                signals[chunk_id].append(name)
        ordered = sorted(fused.items(), key=lambda item: -item[1])
        # Row cards of one table are near-duplicates of each other (same headers, same
        # wording). Uncapped, they fill the context and push out the text passages a
        # cross-format question also needs. Table-wide questions go through SQL instead.
        row_cap = max(2, k // 2) if kinds is None else k
        meta = self.store.get_chunks([chunk_id for chunk_id, _ in ordered[: 6 * k]])
        per_table: dict[str, int] = defaultdict(int)
        selected: list[tuple[int, float, str]] = []
        for chunk_id, score in ordered:
            row = meta.get(chunk_id)
            if row is None:
                break
            if row["kind"] == "table_row":
                if per_table[row["table_name"]] >= row_cap:
                    continue
                per_table[row["table_name"]] += 1
            selected.append((chunk_id, score, "+".join(signals[chunk_id])))
            if len(selected) == k:
                break

        if mode == "hybrid+entity" and kinds is None and self.cfg.k_expand > 0:
            selected += self._expand(query, [s[0] for s in selected], fused)

        rows = self.store.get_chunks([s[0] for s in selected])
        return [Hit(score=score, via=via, **rows[chunk_id]) for chunk_id, score, via in selected if chunk_id in rows]

    @staticmethod
    def _thin_rows(ranking: list[tuple[int, float]], known: dict[int, dict], cap: int) -> list[tuple[int, float]]:
        """Keep at most `cap` row cards per table in one ranking, in rank order.

        The row cards of a table share their headers and wording, so a dense
        ranking can consist almost entirely of one table's rows. In the fusion
        they then outvote a chunk that only one ranking found, even at the top of
        that ranking: for example the one row of another table that the question
        is about. Thinning each ranking before the fusion gives that chunk its place.
        """
        kept: list[tuple[int, float]] = []
        per_table: dict[str, int] = defaultdict(int)
        for chunk_id, score in ranking:
            row = known.get(chunk_id)
            if row is not None and row["kind"] == "table_row":
                if per_table[row["table_name"]] >= cap:
                    continue
                per_table[row["table_name"]] += 1
            kept.append((chunk_id, score))
        return kept

    def _expand(self, query: str, top_ids: list[int], fused: dict[int, float]) -> list[tuple[int, float, str]]:
        """Add chunks that share an entity with the question or with the best hits.

        Entities named in the question weigh double. Entities shared by the top
        hits only pull chunks from other documents: that is the cross-format hop.
        Rare entities weigh more than common ones.
        """
        index = self.store.entity_index()
        if not index:
            return []
        query_entities = {index[term] for term in find_mentions(query, index)}
        seed_ids = top_ids[:3]
        # An entity counts as the topic of the hits only when at least two of the
        # top three share it; one stray mention is not followed.
        seen: dict[int, int] = defaultdict(int)
        for _, entity in self.store.entities_for_chunks(seed_ids):
            seen[entity] += 1
        needed = 2 if len(seed_ids) >= 2 else 1
        seed_entities = {entity for entity, count in seen.items() if count >= needed} - query_entities
        if not query_entities and not seed_entities:
            return []
        top_rows = self.store.get_chunks(top_ids)
        seed_docs = {top_rows[cid]["doc_id"] for cid in seed_ids if cid in top_rows}
        top_docs = {row["doc_id"] for row in top_rows.values()}
        info = self.store.entity_info(list(query_entities | seed_entities))

        weight: dict[int, float] = defaultdict(float)
        reason: dict[int, str] = {}
        doc_of: dict[int, int] = {}
        for entity, chunk_id, doc_id in self.store.chunks_for_entities(list(query_entities | seed_entities)):
            if chunk_id in top_ids or entity not in info:
                continue
            from_query = entity in query_entities
            if not from_query and doc_id in seed_docs:
                continue
            display, frequency = info[entity]
            weight[chunk_id] += (2.0 if from_query else 1.0) / math.log(2 + frequency)
            reason.setdefault(chunk_id, display)
            doc_of[chunk_id] = doc_id
        # Documents that the ranked hits do not cover yet come first: the point of the
        # hop is to bring in the other format. Then entity weight, then query relevance.
        ordered = sorted(weight, key=lambda cid: (doc_of[cid] in top_docs, -weight[cid], -fused.get(cid, 0.0)))
        candidates = self.store.get_chunks(ordered[: 6 * self.cfg.k_expand])
        chosen: list[int] = []
        groups: set[tuple] = set()
        for allow_repeat in (False, True):  # first pass: one chunk per document/table
            for cid in ordered:
                if len(chosen) >= self.cfg.k_expand:
                    break
                row = candidates.get(cid)
                if row is None or cid in chosen:
                    continue
                group = (row["doc_id"], row["table_name"])
                if group in groups and not allow_repeat:
                    continue
                groups.add(group)
                chosen.append(cid)
        return [(cid, fused.get(cid, 0.0), f"entidad:{reason[cid]}") for cid in chosen]
