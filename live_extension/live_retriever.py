"""Dual-store hybrid retrieval: frozen kb_v1 (read-only) + live web cache (writable).

frozen mode: calls the frozen HybridRetriever.retrieve_with_trace unchanged (identical to v2.5.0).
live mode:   frozen dense + frozen BM25 + live dense + live FTS5 -> RRF (k=60, top 30) -> the same
             bge-reranker-base with the same [title | section] prefix.
"""
from __future__ import annotations

import collections
import time
from typing import Any, Dict, List

import numpy as np


class DualRetriever:
    def __init__(self, frozen: Any, cache: Any, chunk_cls: Any, is_fact_check_domain: Any, bm25_tokenize: Any) -> None:
        self.fr = frozen            # frozen HybridRetriever (opened from demo_bundle; never written)
        self.cache = cache          # LiveCache
        self.Chunk = chunk_cls
        self.is_fc = is_fact_check_domain
        self.bm25_tokenize = bm25_tokenize
        self.frozen_urls = {str(c.metadata.get("url", "")) for c in frozen.chunks_list if c.metadata.get("url")}

    def retrieve(self, query: str, mode: str = "frozen", k: int = 6) -> Dict[str, Any]:
        if mode != "live" or self.cache is None:
            tr = self.fr.retrieve_with_trace(query, k=k)
            tr["ranked_top10"] = [self._tag(c, "kb_v1_frozen") for c in tr["ranked_top10"]]
            tr["live_candidates"] = 0
            return tr
        return self._retrieve_live(query, k)

    def _tag(self, ch: Any, tier: str) -> Any:
        meta = dict(ch.metadata or {})
        meta.setdefault("source_tier", tier)
        return ch.model_copy(update={"metadata": meta})

    def _frozen_lists(self, query: str) -> tuple[list, list]:
        fr = self.fr
        q_vec = fr.embedder.embed_queries([query])[0].tolist()
        res = fr.collection.query(query_embeddings=[q_vec], n_results=min(100, len(fr.chunk_ids)), include=["distances"])
        dense: List[Any] = []
        for cid, dist in zip(res["ids"][0], res["distances"][0], strict=True):
            base = fr.chunks_by_id.get(cid)
            if base and not self.is_fc(str(base.metadata.get("url", "")), str(base.metadata.get("publisher", ""))):
                dense.append(self._tag(base.model_copy(update={"score": 1.0 - float(dist)}), "kb_v1_frozen"))
                if len(dense) >= 50:
                    break
        sparse: List[Any] = []
        toks = self.bm25_tokenize(query)
        if toks:
            scores = np.asarray(fr.bm25.get_scores(toks), dtype=np.float64)
            nf = min(100, len(scores))
            top = np.argpartition(scores, -nf)[-nf:]
            top = top[np.argsort(scores[top])[::-1]]
            for idx in top:
                if float(scores[idx]) <= 0.0:
                    break
                base = fr.chunks_list[int(idx)]
                if not self.is_fc(str(base.metadata.get("url", "")), str(base.metadata.get("publisher", ""))):
                    sparse.append(self._tag(base.model_copy(update={"score": float(scores[idx])}), "kb_v1_frozen"))
                    if len(sparse) >= 50:
                        break
        return dense, sparse

    def _live_lists(self, query: str) -> tuple[list, list]:
        def load(hits: List[tuple]) -> List[Any]:
            out = []
            for cid, s in hits:
                row = self.cache.chunk(cid)
                if row:
                    out.append(self.Chunk.model_validate({**row, "score": float(s)}))
            return out
        dense = [c.model_copy(update={"score": 1.0 - c.score}) for c in load(self.cache.dense_search(query, 50))]
        return dense, load(self.cache.keyword_search(query, 50))

    def _retrieve_live(self, query: str, k: int) -> Dict[str, Any]:
        t0 = time.perf_counter()
        fd, fs = self._frozen_lists(query)
        ld, ls = self._live_lists(query)
        rrf: Dict[str, float] = collections.defaultdict(float)
        merged: Dict[str, Any] = {}
        for lst in (fd, fs, ld, ls):
            for rank, ch in enumerate(lst, start=1):
                rrf[ch.id] += 1.0 / (60 + rank)
                merged.setdefault(ch.id, ch)
        fused = [merged[c].model_copy(update={"rrf_score": rrf[c], "score": rrf[c]})
                 for c in sorted(rrf, key=lambda x: rrf[x], reverse=True)[:30]]
        pairs = [(query, f"[{c.metadata.get('title', '')} | {c.metadata.get('section', 'Overview')}] {c.text}") for c in fused]
        logits = self.fr.reranker.predict(pairs, batch_size=32, show_progress_bar=False) if pairs else []
        ranked = sorted([c.model_copy(update={"rerank_score": float(s), "score": float(s)}) for c, s in zip(fused, logits, strict=True)],
                        key=lambda c: c.score, reverse=True)[:max(k * 2, 12)]
        return {"candidates": fd + fs + ld + ls, "fused": fused, "ranked_top10": ranked,
                "live_candidates": len(ld) + len(ls), "retrieval_ms": round((time.perf_counter() - t0) * 1000.0, 2)}
