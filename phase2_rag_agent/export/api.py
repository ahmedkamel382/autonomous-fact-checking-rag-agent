# Phase 2 Autonomous Fact-Checking RAG Agent - Standalone Offline FastAPI Service (v2.5.0)
# Run locally: uvicorn api:app --host 127.0.0.1 --port 8000

from contextlib import asynccontextmanager
import os
import sqlite3
import sys
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

PIPELINE_VERSION = "2.5.0"
KB_VERSION = os.environ.get("PHASE2_KB_VERSION", "kb_v1")
MODEL_NAME = os.environ.get("PHASE2_PRIMARY_LLM", "qwen2.5:7b")
CHECKPOINTS_DB = Path(os.environ.get("PHASE2_CHECKPOINTS_DB", "./state_db/checkpoints.sqlite"))

_VERIFY_FN: Optional[Callable[..., Dict[str, Any]]] = None


def register_agent_runner(
    fn: Callable[..., Dict[str, Any]],
    checkpoints_db: Optional[str | Path] = None,
) -> None:
    """Inject compiled LangGraph `run_agent_claim` callable (used inside notebook or tests)."""
    global _VERIFY_FN, CHECKPOINTS_DB
    _VERIFY_FN = fn
    if checkpoints_db is not None:
        CHECKPOINTS_DB = Path(checkpoints_db)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Auto-bind standalone offline runtime_loader when launched via `uvicorn api:app`."""
    global _VERIFY_FN, CHECKPOINTS_DB
    if _VERIFY_FN is None:
        here = str(Path(__file__).resolve().parent)
        if here not in sys.path:
            sys.path.insert(0, here)
        import runtime_loader  # type: ignore

        runner_fn, cp_path, _meta = runtime_loader.initialize_agent_runner()
        _VERIFY_FN = runner_fn
        CHECKPOINTS_DB = cp_path
    yield


app = FastAPI(
    title="Autonomous Fact-Checking RAG Agent API",
    version=PIPELINE_VERSION,
    description="100% local offline LangGraph self-reflective fact-checking service ($0 external API cost).",
    lifespan=lifespan,
)


class VerifyRequest(BaseModel):
    claim: str = Field(min_length=1, max_length=1000)
    thread_id: Optional[str] = Field(default=None)
    session_id: Optional[str] = Field(default="api_session")


class BatchVerifyRequest(BaseModel):
    claims: List[VerifyRequest] = Field(min_length=1, max_length=50)


@app.get("/health")
def health() -> Dict[str, Any]:
    return {
        "status": "ok",
        "pipeline_version": PIPELINE_VERSION,
        "kb_version": KB_VERSION,
        "model": MODEL_NAME,
        "agent_bound": _VERIFY_FN is not None,
    }


@app.post("/verify")
def verify_claim(req: VerifyRequest) -> Dict[str, Any]:
    if _VERIFY_FN is None:
        raise HTTPException(
            status_code=503,
            detail="Agent runner not initialized. Launch via uvicorn (lifespan) or call register_agent_runner().",
        )
    tid = req.thread_id or f"t-{uuid.uuid4().hex[:8]}"
    state = _VERIFY_FN(claim=req.claim, thread_id=tid, session_id=req.session_id or tid)
    payload = state["final_payload"]
    if payload.get("blocked"):
        code = int(payload.get("block_status_code") or 422)
        raise HTTPException(status_code=code, detail=payload.get("summary", "Blocked by input guardrail."))
    return payload


@app.post("/verify/batch")
def verify_batch(req: BatchVerifyRequest) -> Dict[str, Any]:
    results: List[Dict[str, Any]] = []
    for item in req.claims:
        try:
            results.append(verify_claim(item))
        except HTTPException as exc:
            results.append({"error": True, "status_code": exc.status_code, "detail": exc.detail, "claim": item.claim})
    return {"results": results, "count": len(results)}


@app.get("/trace/{thread_id}")
def get_trace(thread_id: str) -> Dict[str, Any]:
    if not CHECKPOINTS_DB.exists():
        raise HTTPException(status_code=404, detail=f"Checkpoint database not found at {CHECKPOINTS_DB}")
    conn = sqlite3.connect(str(CHECKPOINTS_DB))
    try:
        rows = conn.execute(
            "SELECT thread_id, checkpoint_ns, checkpoint_id, parent_checkpoint_id FROM checkpoints WHERE thread_id = ? ORDER BY checkpoint_id DESC LIMIT 20",
            (thread_id,),
        ).fetchall()
    except sqlite3.Error as exc:
        raise HTTPException(status_code=500, detail=f"SQLite read error: {exc}") from exc
    finally:
        conn.close()
    if not rows:
        raise HTTPException(status_code=404, detail=f"No checkpoints found for thread_id='{thread_id}'.")
    return {
        "thread_id": thread_id,
        "checkpoint_count": len(rows),
        "checkpoints": [
            {"thread_id": r[0], "namespace": r[1], "checkpoint_id": r[2], "parent_id": r[3]}
            for r in rows
        ],
    }
