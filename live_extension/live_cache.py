"""Writable live cache for web passages: SQLite (metadata + FTS5 keyword index) + a separate vector store.

Nothing here touches the frozen kb_v1, its Chroma index or its BM25 pickle.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import re
import sqlite3
import threading
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from live_guards import canonical_url, fts_query

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    doc_id TEXT PRIMARY KEY,
    canonical_url TEXT UNIQUE NOT NULL,
    url TEXT NOT NULL,
    content_sha256 TEXT UNIQUE NOT NULL,
    title TEXT NOT NULL,
    publisher TEXT NOT NULL,
    publish_date TEXT DEFAULT 'unknown',
    fetched_utc TEXT NOT NULL,
    ttl_days INTEGER DEFAULT 30,
    source_tier TEXT DEFAULT 'live_web_cached'
);
CREATE TABLE IF NOT EXISTS chunks (
    chunk_id TEXT PRIMARY KEY,
    doc_id TEXT NOT NULL,
    chunk_index INTEGER NOT NULL,
    token_count INTEGER NOT NULL,
    text TEXT NOT NULL,
    FOREIGN KEY (doc_id) REFERENCES documents(doc_id) ON DELETE CASCADE
);
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    chunk_id UNINDEXED,
    title,
    text,
    tokenize='porter unicode61'
);
"""


class MemoryVectorStore:
    """In-memory cosine store with the same interface as ChromaVectorStore (used by unit tests)."""

    def __init__(self) -> None:
        self.ids: List[str] = []
        self.vecs: List[np.ndarray] = []

    def add(self, ids: Sequence[str], embeddings: np.ndarray) -> None:
        for i, v in zip(ids, embeddings, strict=True):
            self.ids.append(i)
            self.vecs.append(np.asarray(v, dtype=np.float32))

    def query(self, vec: Sequence[float], n: int) -> List[Tuple[str, float]]:
        if not self.ids:
            return []
        m = np.vstack(self.vecs)
        sims = m @ np.asarray(vec, dtype=np.float32)
        order = np.argsort(-sims)[:n]
        return [(self.ids[i], float(1.0 - sims[i])) for i in order]

    def delete(self, ids: Sequence[str]) -> None:
        keep = [(i, v) for i, v in zip(self.ids, self.vecs, strict=True) if i not in set(ids)]
        self.ids = [i for i, _ in keep]
        self.vecs = [v for _, v in keep]

    def count(self) -> int:
        return len(self.ids)


class ChromaVectorStore:
    """Separate persistent Chroma collection 'kb_live_cache' (cosine) under live_cache_db/chroma_live."""

    def __init__(self, path: Path, name: str = "kb_live_cache") -> None:
        import chromadb  # local import: unit tests do not need chromadb

        self.client = chromadb.PersistentClient(path=str(path))
        self.col = self.client.get_or_create_collection(name, metadata={"hnsw:space": "cosine"})

    def add(self, ids: Sequence[str], embeddings: np.ndarray) -> None:
        self.col.add(ids=list(ids), embeddings=[list(map(float, v)) for v in embeddings])

    def query(self, vec: Sequence[float], n: int) -> List[Tuple[str, float]]:
        total = self.col.count()
        if total == 0:
            return []
        r = self.col.query(query_embeddings=[list(map(float, vec))], n_results=min(n, total), include=["distances"])
        return list(zip(r["ids"][0], [float(d) for d in r["distances"][0]], strict=True))

    def delete(self, ids: Sequence[str]) -> None:
        if ids:
            self.col.delete(ids=list(ids))

    def count(self) -> int:
        return self.col.count()


def c1_chunks(text: str, encode: Callable[[str], List[int]], decode: Callable[[List[int]], str],
              window: int = 320, overlap: int = 48, max_chunks: int = 15) -> List[Tuple[str, int]]:
    """Same C1 layout as kb_v1: fixed token windows of 320 with 48 overlap. Returns (text, token_count)."""
    toks = encode(text)
    out: List[Tuple[str, int]] = []
    step = window - overlap
    for start in range(0, max(len(toks), 1), step):
        piece = toks[start:start + window]
        if not piece:
            break
        out.append((decode(piece).strip(), len(piece)))
        if start + window >= len(toks) or len(out) >= max_chunks:
            break
    return [(t, n) for t, n in out if t]


class LiveCache:
    """Writable cache. All writes are serialized with a lock (FastAPI may run requests on threads)."""

    def __init__(self, root: Path, embed_passages: Callable[[Sequence[str]], np.ndarray],
                 embed_queries: Callable[[Sequence[str]], np.ndarray],
                 encode: Callable[[str], List[int]], decode: Callable[[List[int]], str],
                 vector_store: Optional[Any] = None, neutralize: Optional[Callable[[str], Tuple[str, bool]]] = None,
                 max_docs: int = 500, max_chunks_per_doc: int = 15, ttl_days: int = 30) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.db_path = self.root / "live_chunks.sqlite"
        self.provenance = self.root / "provenance.jsonl"
        self._lock = threading.RLock()
        self.conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self.conn.execute("PRAGMA foreign_keys=ON")
        self.conn.executescript(SCHEMA)
        self.vs = vector_store if vector_store is not None else ChromaVectorStore(self.root / "chroma_live")
        self.embed_passages, self.embed_queries = embed_passages, embed_queries
        self.encode, self.decode = encode, decode
        self.neutralize = neutralize or (lambda t: (t, False))
        self.max_docs, self.max_chunks_per_doc, self.ttl_days = max_docs, max_chunks_per_doc, ttl_days

    # ------------------------------------------------------------- write path
    def has(self, url: str = "", content_sha: str = "") -> Optional[str]:
        row = self.conn.execute("SELECT doc_id FROM documents WHERE canonical_url=? OR content_sha256=?",
                                (canonical_url(url) if url else "", content_sha)).fetchone()
        return row[0] if row else None

    def ingest_document(self, doc: Dict[str, Any]) -> Dict[str, Any]:
        """Add one cleaned article. doc keys: url, title, publisher, publish_date, text.

        When the cache is over max_docs, the oldest documents are removed after the new one is saved.
        Returns {"status": "added"|"duplicate"|"empty", "doc_id", "chunks_added", "injection_neutralized"}, plus "evicted" when added.
        """
        text = re.sub(r"\s+", " ", doc.get("text") or "").strip()
        canon = canonical_url(doc["url"])
        sha = hashlib.sha256(text.lower().encode("utf-8")).hexdigest()
        with self._lock:
            dup = self.has(doc["url"], sha)
            if dup:
                return {"status": "duplicate", "doc_id": dup, "chunks_added": 0, "injection_neutralized": False}
            clean, neutralized = self.neutralize(text)
            pieces = c1_chunks(clean, self.encode, self.decode, max_chunks=self.max_chunks_per_doc)
            if not pieces:
                return {"status": "empty", "doc_id": None, "chunks_added": 0, "injection_neutralized": neutralized}
            doc_id = "live_" + hashlib.sha256(canon.encode()).hexdigest()[:12]
            ids = [f"{doc_id}__c{i:03d}" for i in range(len(pieces))]
            title = (doc.get("title") or canon)[:300]
            vecs = self.embed_passages([f"{title}. {t}" for t, _ in pieces])
            now = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
            with self.conn:
                self.conn.execute(
                    "INSERT INTO documents VALUES (?,?,?,?,?,?,?,?,?,?)",
                    (doc_id, canon, doc["url"], sha, title, (doc.get("publisher") or "unknown")[:120],
                     str(doc.get("publish_date") or "unknown")[:40], now, self.ttl_days, "live_web_cached"))
                for i, (cid, (t, n)) in enumerate(zip(ids, pieces, strict=True)):
                    self.conn.execute("INSERT INTO chunks VALUES (?,?,?,?,?)", (cid, doc_id, i, n, t))
                    self.conn.execute("INSERT INTO chunks_fts (chunk_id, title, text) VALUES (?,?,?)", (cid, title, t))
            try:
                self.vs.add(ids, vecs)
            except Exception:
                self._delete_docs([doc_id], vectors=False)
                raise
            evicted = self._evict_oldest(keep=doc_id)
            with self.provenance.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"doc_id": doc_id, "url": doc["url"], "canonical_url": canon, "title": title,
                                    "publisher": doc.get("publisher"), "fetched_utc": now, "chunks": len(ids),
                                    "injection_neutralized": neutralized, "evicted": evicted}) + "\n")
            return {"status": "added", "doc_id": doc_id, "chunks_added": len(ids), "injection_neutralized": neutralized, "evicted": evicted}

    def _delete_docs(self, doc_ids: Sequence[str], vectors: bool = True) -> None:
        for d in doc_ids:
            cids = [r[0] for r in self.conn.execute("SELECT chunk_id FROM chunks WHERE doc_id=?", (d,))]
            with self.conn:
                for c in cids:
                    self.conn.execute("DELETE FROM chunks_fts WHERE chunk_id=?", (c,))
                self.conn.execute("DELETE FROM chunks WHERE doc_id=?", (d,))
                self.conn.execute("DELETE FROM documents WHERE doc_id=?", (d,))
            if vectors:
                self.vs.delete(cids)

    def _evict_oldest(self, keep: str) -> List[str]:
        """Remove the oldest documents until the cache is back at max_docs. The document just added is never removed."""
        extra = self.doc_count() - self.max_docs
        if extra <= 0:
            return []
        old = [r[0] for r in self.conn.execute(
            "SELECT doc_id FROM documents WHERE doc_id<>? ORDER BY fetched_utc ASC, rowid ASC LIMIT ?", (keep, extra))]
        self._delete_docs(old)
        return old

    def purge_expired(self) -> int:
        now = dt.datetime.now(dt.timezone.utc)
        old = []
        for doc_id, fetched, ttl in self.conn.execute("SELECT doc_id, fetched_utc, ttl_days FROM documents"):
            try:
                if now - dt.datetime.fromisoformat(fetched) > dt.timedelta(days=int(ttl)):
                    old.append(doc_id)
            except ValueError:
                old.append(doc_id)
        with self._lock:
            self._delete_docs(old)
        return len(old)

    def clear(self) -> Dict[str, int]:
        with self._lock:
            docs = [r[0] for r in self.conn.execute("SELECT doc_id FROM documents")]
            self._delete_docs(docs)
        return {"documents_removed": len(docs)}

    # ------------------------------------------------------------- read path
    def doc_count(self) -> int:
        return int(self.conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0])

    def stats(self) -> Dict[str, Any]:
        chunks = int(self.conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0])
        pubs = [r[0] for r in self.conn.execute("SELECT publisher FROM documents ORDER BY fetched_utc DESC LIMIT 10")]
        return {"live_cached_docs": self.doc_count(), "live_cached_chunks": chunks, "vector_count": self.vs.count(),
                "max_docs": self.max_docs, "ttl_days": self.ttl_days, "recent_publishers": pubs}

    def chunk(self, chunk_id: str) -> Optional[Dict[str, Any]]:
        r = self.conn.execute(
            "SELECT c.chunk_id, c.doc_id, c.chunk_index, c.token_count, c.text, d.title, d.publisher, d.publish_date, d.url, d.fetched_utc "
            "FROM chunks c JOIN documents d ON d.doc_id=c.doc_id WHERE c.chunk_id=?", (chunk_id,)).fetchone()
        if not r:
            return None
        return {"id": r[0], "doc_id": r[1], "chunk_index": r[2], "token_count": r[3], "text": r[4],
                "metadata": {"title": r[5], "section": "Overview", "doc_type": "live_web", "publisher": r[6],
                             "publish_date": r[7], "url": r[8], "fetched_utc": r[9], "strategy_id": "C1",
                             "source_tier": "live_web_cached"}}

    def dense_search(self, query: str, n: int = 50) -> List[Tuple[str, float]]:
        if self.vs.count() == 0:
            return []
        q = self.embed_queries([query])[0]
        return self.vs.query(q, n)

    def keyword_search(self, query: str, n: int = 50) -> List[Tuple[str, float]]:
        mq = fts_query(query)
        if not mq:
            return []
        try:
            rows = self.conn.execute(
                "SELECT chunk_id, bm25(chunks_fts) AS s FROM chunks_fts WHERE chunks_fts MATCH ? ORDER BY s LIMIT ?",
                (mq, n)).fetchall()
        except sqlite3.OperationalError:
            return []
        return [(r[0], float(-r[1])) for r in rows]  # FTS5 bm25: lower is better; flip so higher is better
