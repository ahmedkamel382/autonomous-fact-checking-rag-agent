"""v2.6-demo live API on 127.0.0.1:8001 (the frozen API stays on :8000, untouched)."""
from __future__ import annotations

import os
import sqlite3
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator, Callable, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

import live_config as C

# Filled once by lifespan() when the server starts, so importing this module does not load any model.
run_live_claim: Callable[..., Dict[str, Any]]
CHECKPOINTS_DB: Path
META: Dict[str, Any]
CACHE: Any
HISTORY: Callable[[str], List[Dict[str, Any]]]


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    global run_live_claim, CHECKPOINTS_DB, META, CACHE, HISTORY
    from live_runtime import initialize_live_runner

    run_live_claim, CHECKPOINTS_DB, META = initialize_live_runner()
    CACHE = META.pop("cache")
    HISTORY = META.pop("history")
    yield


app = FastAPI(title="Fact-Checking RAG Agent - v2.6-demo live extension", version=C.LIVE_VERSION, lifespan=lifespan)


class VerifyRequest(BaseModel):
    claim: str = Field(..., min_length=1, max_length=2000)
    thread_id: Optional[str] = None
    session_id: Optional[str] = None
    mode: str = Field("frozen", pattern="^(frozen|live)$")
    trusted_only: bool = True


@app.get("/health")
def health() -> Dict[str, Any]:
    return {"status": "ok", "pipeline_version": C.LIVE_VERSION, "model": META["model"], "device": META["device"],
            "frozen_docs": META["frozen_docs"], "frozen_chunks": META["frozen_chunks"], "web_enabled": META["web_enabled"],
            "mode_support": ["frozen", "live"], "live_cached_docs": CACHE.doc_count(),
            "live_cache": CACHE.stats()}


@app.post("/verify")
def verify(req: VerifyRequest) -> Dict[str, Any]:
    tid = req.thread_id or f"t-{uuid.uuid4().hex[:8]}"
    try:
        out = run_live_claim(req.claim, thread_id=tid, session_id=req.session_id or tid, mode=req.mode, trusted_only=req.trusted_only)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"{type(exc).__name__}: {str(exc)[:300]}") from exc
    payload = out["final_payload"]
    payload["live_cache"] = CACHE.stats()
    if payload.get("blocked") and payload.get("block_status_code") in (422, 429):
        raise HTTPException(status_code=int(payload["block_status_code"]), detail=payload)
    return payload


@app.get("/cache/stats")
def cache_stats() -> Dict[str, Any]:
    return CACHE.stats()


@app.post("/cache/clear")
def cache_clear() -> Dict[str, Any]:
    return {**CACHE.clear(), "live_cache": CACHE.stats()}


@app.get("/trace/{thread_id}")
def trace(thread_id: str) -> Dict[str, Any]:
    if not CHECKPOINTS_DB.exists():
        return {"thread_id": thread_id, "checkpoints": 0, "steps": []}
    con = sqlite3.connect(f"file:{CHECKPOINTS_DB}?mode=ro", uri=True)
    try:
        n = con.execute("SELECT COUNT(*) FROM checkpoints WHERE thread_id=?", (thread_id,)).fetchone()[0]
    except sqlite3.OperationalError:
        n = 0
    finally:
        con.close()
    return {"thread_id": thread_id, "checkpoints": int(n), "checkpoint_db": os.path.basename(str(CHECKPOINTS_DB)),
            "steps": HISTORY(thread_id) if n else []}  # the newest 40, oldest first
