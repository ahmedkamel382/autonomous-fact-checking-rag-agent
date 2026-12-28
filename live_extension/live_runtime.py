"""v2.6-demo runtime: the frozen v2.5.0 graph plus a conditional web_fallback node and five fixes.

The frozen demo_bundle/export/runtime_loader.py is IMPORTED (read-only, no bytecode written next to it)
so its retriever, guards, prompts and schemas are reused byte-for-byte. Nothing in demo_bundle is edited.

Graph (9 nodes):
  input_guard -> supervisor -> retrieve -> context_manager -> grade
  grade: supported/contradicted -> verdict
         insufficient and rewrites left -> supervisor
         insufficient, no rewrites left, live mode, web not yet used -> web_fallback -> retrieve
         otherwise -> verdict
  verdict -> output_guard -> finalize
Frozen mode never reaches web_fallback, so it answers from kb_v1 only.
"""
from __future__ import annotations

import importlib.util
import os
import sqlite3
import sys
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, List, Literal, Optional, Tuple

from pydantic import BaseModel, Field

import live_config as C
from live_guards import (SECOND_LOOK_PROMPT, SUBJECT_CHECK_PROMPT, add_cost, clean_summary, consistency_gate, extended_input_check,
                         insufficient_summary, invoke_llm_robust, is_other_subject, repair_verdict_from_grade)


WITHDRAWN_FLAGS = {"other_subject_evidence_rejected", "second_look_withdrew_fake"}


class SubjectCheck(BaseModel):
    claim_subject: str = Field(max_length=200)
    evidence_subject: str = Field(max_length=200)
    same_subject: bool


class SecondLook(BaseModel):
    claim_subject: str = Field(max_length=200)
    evidence_subject: str = Field(max_length=200)
    fact_about_claim_subject: str = Field(max_length=400)
    relation: Literal["conflicts", "agrees", "not_stated"]


def load_frozen_runtime(kit: Path) -> Any:
    """Import demo_bundle/export/runtime_loader.py without writing __pycache__ into the frozen folder."""
    path = kit / "demo_bundle" / "export" / "runtime_loader.py"
    sys.dont_write_bytecode = True
    spec = importlib.util.spec_from_file_location("frozen_runtime_loader_v250", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    # Must be registered BEFORE execution: pydantic and LangGraph resolve string annotations via sys.modules.
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def route_after_grade(state: Dict[str, Any], max_rewrites: int, web_enabled: bool) -> str:
    """Pure routing rule (unit-tested)."""
    if state.get("grade") in ("supported", "contradicted"):
        return "verdict"
    if int(state.get("rewrite_count", 0)) < max_rewrites:
        return "retry"
    if state.get("mode") == "live" and web_enabled and not state.get("web_used"):
        return "web"
    return "verdict"


def provenance_badge(meta: Dict[str, Any], doc_id: str, new_doc_ids: List[str]) -> str:
    if meta.get("source_tier") != "live_web_cached":
        return "FROZEN KB"
    return "LIVE WEB - NEWLY INDEXED" if doc_id in new_doc_ids else "LIVE CACHE HIT - 0 WEB CALLS"


def summarize_history(snapshots: List[Any]) -> List[Dict[str, Any]]:
    """Turn LangGraph snapshots (newest first) into short readable steps (oldest first).

    The node that produced a snapshot is the one the previous snapshot was waiting to run.
    """
    keys = ("sanitized_claim", "mode", "query", "rewrite_count", "grade", "web_used", "verdict", "confidence", "blocked", "guard_flags")
    out = []
    for i, s in enumerate(snapshots):
        older = snapshots[i + 1] if i + 1 < len(snapshots) else None
        v = s.values or {}
        state = {k: v[k] for k in keys if v.get(k) not in (None, "", [], {})}
        state["evidence_chunks"] = [c.get("id") for c in (v.get("evidence") or [])]
        out.append({"step": (s.metadata or {}).get("step"), "node": ", ".join(older.next).strip("_") if older and older.next else "input",
                    "next": list(s.next), "created_at": s.created_at, "state": state})
    return out[::-1]


def initialize_live_runner(kit: Optional[Path] = None) -> Tuple[Callable[..., Dict[str, Any]], Path, Dict[str, Any]]:
    import json

    from langgraph.graph import END, StateGraph

    from live_cache import LiveCache
    from live_retriever import DualRetriever
    from web_ingestor import WebIngestor, load_domain_config

    kit = Path(kit or C.find_kit_root())
    rl = load_frozen_runtime(kit)
    root = kit / "demo_bundle"
    kb_m = json.loads((root / "kb_v1" / "kb_v1_manifest.json").read_text(encoding="utf-8"))
    cfg: Dict[str, Any] = {"primary_llm": C.MODEL, "ollama_host": f"http://127.0.0.1:{C.OLLAMA_PORT}", "uniform_num_ctx": 4096,
                           "ollama_keep_alive": "30m", "reranker_model": "BAAI/bge-reranker-base", "retrieval_min_rerank_logit": -4.5,
                           "final_evidence_k": 6, "max_chunks_per_doc": 3, "marginal_gain_ratio": 0.40,
                           "evidence_token_budget": 1800, "max_rewrites": 2}
    rep = root / "phase2_reproducibility_manifest.json"
    if rep.exists():
        cfg.update(json.loads(rep.read_text(encoding="utf-8")).get("config") or {})
    bm25_path = root / "bm25_index" / Path(str(kb_m["bm25_path"])).name
    if not bm25_path.exists():
        bm25_path = next((root / "bm25_index").glob("*_bm25.pkl"))
    device = os.environ.get("PHASE2_DEVICE") or ("cuda" if rl.torch.cuda.is_available() else "cpu")
    frozen = rl.HybridRetriever(collection_name=str(kb_m["collection_name"]), bm25_path=bm25_path,
                                embedding_model=str(kb_m.get("embedding_model", "BAAI/bge-small-en-v1.5")),
                                reranker_model=str(cfg["reranker_model"]), chroma_dir=root / "chroma_db", device=device, cfg=cfg)
    dom = load_domain_config(C.TRUSTED_DOMAINS_FILE)
    lim = dom.get("limits", {})
    cache = LiveCache(C.CACHE_DIR, embed_passages=frozen.embedder.embed_passages, embed_queries=frozen.embedder.embed_queries,
                      encode=lambda t: rl.TOKENIZER.encode(t or "", disallowed_special=()), decode=rl.TOKENIZER.decode,
                      neutralize=rl.neutralize_evidence_text, max_docs=int(lim.get("max_cached_docs", 500)),
                      max_chunks_per_doc=int(lim.get("max_chunks_per_article", 15)), ttl_days=int(lim.get("ttl_days", 30)))
    cache.purge_expired()
    retriever = DualRetriever(frozen, cache, rl.Chunk, rl.is_fact_check_domain, rl.bm25_tokenize)
    ingestor = WebIngestor(cache, dom, frozen_urls=retriever.frozen_urls)
    input_guard, output_guard = rl.InputGuardrail(), rl.OutputGuardrail()

    C.STATE_DIR.mkdir(parents=True, exist_ok=True)
    if rl.SqliteSaver is not None:
        checkpointer: Any = rl.SqliteSaver(sqlite3.connect(str(C.CHECKPOINTS_DB), check_same_thread=False))
        checkpointer.setup()
    else:
        checkpointer = rl.MemorySaver()

    model, host = C.MODEL, str(os.environ.get("OLLAMA_HOST", cfg["ollama_host"]))
    if not host.startswith("http"):
        host = "http://" + host
    num_ctx, keep_alive = int(cfg["uniform_num_ctx"]), str(cfg["ollama_keep_alive"])
    max_rw = int(cfg["max_rewrites"])
    client = rl.ollama.Client(host=host)
    web_enabled = os.environ.get("LIVE_WEB_ENABLED", "1") != "0"

    def llm(schema_cls: Any, sys_p: str, usr_p: str, fallback: Callable[[], Any], temp: float, num_predict: int) -> Tuple[Any, Dict[str, Any]]:
        def chat(messages: List[Dict[str, str]], format: Dict[str, Any], options: Dict[str, Any]) -> Dict[str, Any]:  # noqa: A002
            return client.chat(model=model, messages=messages, format=format, options=options, keep_alive=keep_alive)
        opts = {"temperature": temp, "num_ctx": num_ctx, "num_predict": num_predict, "seed": 42}
        return invoke_llm_robust(chat, schema_cls, sys_p, usr_p, fallback, transport_errors=rl._OLLAMA_TRANSPORT_ERRORS, options=opts)

    class LiveState(rl.AgentState, total=False):
        mode: str
        trusted_only: bool
        web_used: bool
        web_receipt: Dict[str, Any]
        live_candidates: int

    def n_input(st: Dict[str, Any]) -> Dict[str, Any]:
        r = extended_input_check(input_guard, st.get("claim", ""), st.get("session_id") or "default")
        cost = dict(st.get("cost") or {})
        if not r["passed"]:
            return {"sanitized_claim": r["sanitized_claim"], "blocked": True, "block_status_code": r["status_code"], "block_reason": r["reason"],
                    "guard_flags": r["guard_flags"], "verdict": "Not Enough Info", "confidence": 0.0,
                    "summary": f"Blocked ({r['status_code']}): {r['reason']}", "citations": [], "ne_reason": f"guardrail_blocked_{r['status_code']}", "cost": cost,
                    # Clear what an earlier claim on the same thread left behind, so a blocked claim never shows its web search.
                    "web_used": False, "web_receipt": {}, "grade": "insufficient", "grade_rationale": "", "query": "", "rewrite_count": 0,
                    "evidence": [], "live_candidates": 0, "retrieval_ms": 0.0, "errors": []}
        return {"sanitized_claim": r["sanitized_claim"], "blocked": False, "rewrite_count": 0, "failed_queries": [], "seen_chunk_ids": [],
                "rewrite_reason": "", "guard_flags": r["guard_flags"], "errors": [], "cost": cost, "web_used": False, "web_receipt": {}}

    def n_sup(st: Dict[str, Any]) -> Dict[str, Any]:
        claim = st.get("sanitized_claim") or st.get("claim", "")
        fq = list(st.get("failed_queries") or [])
        rc = int(st.get("rewrite_count", 0)) + (1 if fq else 0)
        ents = rl.extract_lightweight_entities(claim, 10)
        usr = f"CLAIM:\n{claim}\nEXTRACTED ENTITIES: {ents}\nRETRY: {rc}/2\nFAILED: {fq}\nREASON: {st.get('rewrite_reason') or 'initial'}"
        rw, meta = llm(rl.Rewrite, rl.SUPERVISOR_SYSTEM_PROMPT, usr, lambda: rl.Rewrite(query=claim[:120], entities=[], reason="fallback"), 0.2, 160)
        return {"query": rw.query.strip(), "entities": rw.entities or ents, "rewrite_count": rc, "cost": add_cost(st.get("cost") or {}, meta)}

    def n_ret(st: Dict[str, Any]) -> Dict[str, Any]:
        tr = retriever.retrieve(st.get("query") or st.get("sanitized_claim", ""), mode=st.get("mode", "frozen"), k=int(cfg["final_evidence_k"]))
        return {"candidate_count": len(tr["candidates"]), "fused_doc_ids": list(dict.fromkeys([c.doc_id for c in tr["ranked_top10"]]))[:10],
                "evidence": [c.model_dump() for c in tr["ranked_top10"]], "retrieval_ms": tr["retrieval_ms"], "live_candidates": tr.get("live_candidates", 0)}

    def n_ctx(st: Dict[str, Any]) -> Dict[str, Any]:  # unchanged v2.5.0 logic
        raw_ev = [rl.Chunk.model_validate(c) for c in (st.get("evidence") or [])]
        seen = set(st.get("seen_chunk_ids") or [])
        if int(st.get("rewrite_count", 0)) > 0 and seen:
            rs = [float(c.rerank_score) for c in raw_ev if c.rerank_score is not None]
            fl = max(float(cfg["retrieval_min_rerank_logit"]), (max(rs) - 4.0) if rs else -4.5)
            good = [c for c in raw_ev if c.id not in seen and (c.rerank_score is None or float(c.rerank_score) >= fl)]
            gids = {c.id for c in good}
            raw_ev = good + [c for c in raw_ev if c.id not in gids]
        ev, blk, tlog = rl.assemble_evidence_context(raw_ev, max_chunks=int(cfg["final_evidence_k"]), max_chunks_per_doc=int(cfg["max_chunks_per_doc"]),
                                                     marginal_gain_ratio=float(cfg["marginal_gain_ratio"]), token_budget=int(cfg["evidence_token_budget"]))
        return {"evidence": [c.model_dump() for c in ev], "evidence_block": blk, "truncation_events": tlog}

    def n_grade(st: Dict[str, Any]) -> Dict[str, Any]:
        ev = st.get("evidence") or []
        fq = list(st.get("failed_queries") or [])
        q = st.get("query") or st.get("sanitized_claim", "")
        if not ev:
            fq.append(q)
            return {"grade": "insufficient", "grade_rationale": "Empty retrieval.", "supporting_chunk_ids": [], "contradicting_chunk_ids": [], "failed_queries": fq, "rewrite_reason": "empty"}
        rs = [float(c["rerank_score"]) for c in ev if c.get("rerank_score") is not None]
        if rs and max(rs) < float(cfg["retrieval_min_rerank_logit"]):
            fq.append(q)
            return {"grade": "insufficient", "grade_rationale": "Low cross-encoder relevance score.", "supporting_chunk_ids": [], "contradicting_chunk_ids": [], "failed_queries": fq, "rewrite_reason": "low_rerank"}
        usr = f"EVIDENCE (UNTRUSTED DATA):\n{st.get('evidence_block', '')}\n\nCLAIM:\n{st.get('sanitized_claim', '')}\nReturn JSON matching EvidenceAssessment."
        ass, meta = llm(rl.EvidenceAssessment, rl.GRADER_SYSTEM_PROMPT, usr,
                        lambda: rl.EvidenceAssessment(grade="insufficient", rationale="Schema validation fallback.", missing="schema_failure"), 0.0, 300)
        alias = {f"E{i}": c["id"] for i, c in enumerate(ev, start=1)}
        vids = {c["id"] for c in ev}
        sup = [alias.get(x.upper(), x) for x in ass.supporting_chunk_ids if alias.get(x.upper(), x) in vids]
        con = [alias.get(x.upper(), x) for x in ass.contradicting_chunk_ids if alias.get(x.upper(), x) in vids]
        if ass.grade == "supported" and not sup:
            sup = [ev[0]["id"]]
        if ass.grade == "contradicted" and not con:
            con = [ev[0]["id"]]
        upd = {"grade": ass.grade, "grade_rationale": ass.rationale, "supporting_chunk_ids": sup, "contradicting_chunk_ids": con, "cost": add_cost(st.get("cost") or {}, meta)}
        from_web = any(c["id"] in sup and (c.get("metadata") or {}).get("source_tier") == "live_web_cached" for c in ev)
        withdrawn = bool(WITHDRAWN_FLAGS & set(st.get("guard_flags") or []))
        if st.get("mode") == "live" and (ass.grade == "contradicted" or (ass.grade == "supported" and (withdrawn or from_web))):
            def passages(chunks: List[Dict[str, Any]]) -> str:
                return "\n\n".join(f"title=\"{(c.get('metadata') or {}).get('title', '')}\" | {c.get('text', '')[:1500]}" for c in chunks)

            def ask(schema: Any, prompt: str, chunks: List[Dict[str, Any]], fallback: Callable[[], Any], n: int) -> Any:
                out, m = llm(schema, prompt, f"EVIDENCE:\n{passages(chunks)}\n\nCLAIM:\n{st.get('sanitized_claim', '')}", fallback, 0.0, n)
                upd["cost"] = add_cost(upd["cost"], m)
                return out

            def second_look() -> str:
                return ask(SecondLook, SECOND_LOOK_PROMPT, ev,
                           lambda: SecondLook(claim_subject="", evidence_subject="", fact_about_claim_subject="", relation="not_stated"), 320).relation

            def about_other_subject() -> str:
                chk = ask(SubjectCheck, SUBJECT_CHECK_PROMPT, [c for c in ev if c["id"] in con][:3],
                          lambda: SubjectCheck(claim_subject="", evidence_subject="", same_subject=True), 200)
                other = is_other_subject(chk.claim_subject, chk.evidence_subject, chk.same_subject)
                return f"The evidence is about {chk.evidence_subject}, not {chk.claim_subject}." if other else ""

            why = flag = ""
            # Saved web pages often cover neighbouring seasons or events, so a Real grade based on them (or one that follows
            # a withdrawn Fake grade) needs the second look to agree.
            if ass.grade == "supported":
                if second_look() != "agrees":
                    why, flag = "The two checks of the evidence disagree on whether it supports the claim.", "second_look_withdrew_real"
            elif other := about_other_subject():
                why, flag = other, "other_subject_evidence_rejected"
            elif second_look() == "agrees":
                why, flag = "The two checks of the evidence disagree on whether it refutes the claim.", "second_look_withdrew_fake"
            if why:
                ass = rl.EvidenceAssessment(grade="insufficient", rationale=why[:600], missing=why)
                upd.update(grade="insufficient", grade_rationale=ass.rationale, supporting_chunk_ids=[], contradicting_chunk_ids=[],
                           guard_flags=list(dict.fromkeys(list(st.get("guard_flags") or []) + [flag])))
        if ass.grade == "insufficient":
            fq.append(q)
            upd.update(failed_queries=fq, rewrite_reason=ass.missing or ass.rationale,
                       seen_chunk_ids=list(dict.fromkeys(list(st.get("seen_chunk_ids") or []) + [c["id"] for c in ev])))
        return upd

    def n_web(st: Dict[str, Any]) -> Dict[str, Any]:
        claim = st.get("sanitized_claim") or st.get("claim", "")
        rec = ingestor.run(claim, trusted_only=bool(st.get("trusted_only", True)))
        flags = list(st.get("guard_flags") or [])
        flags.append("web_fallback_used")
        if rec.get("error") and not rec.get("urls_ingested"):
            flags.append("web_fallback_failed")
        return {"web_used": True, "web_receipt": rec, "query": claim, "guard_flags": flags}

    def n_verdict(st: Dict[str, Any]) -> Dict[str, Any]:
        ev = st.get("evidence") or []
        gr = st.get("grade", "insufficient")
        if gr == "insufficient":
            return {"verdict": "Not Enough Info", "confidence": 0.15, "summary": insufficient_summary(st.get("grade_rationale", "")),
                    "citations": [], "ne_reason": "no_evidence"}
        gcids = list(st.get("supporting_chunk_ids") or []) if gr == "supported" else list(st.get("contradicting_chunk_ids") or [])
        usr = f"EVIDENCE:\n{st.get('evidence_block', '')}\n\nGRADER: grade={gr} | {st.get('grade_rationale', '')}\nGRADED CHUNK IDS TO CITE: {gcids}\n\nCLAIM:\n{st.get('sanitized_claim', '')}"
        vo, meta = llm(rl.Verdict, rl.VERDICT_SYSTEM_PROMPT, usr,
                       lambda: rl.Verdict(verdict="Not Enough Info", confidence=0.0, summary="Schema fallback.", citations=[], ne_reason="schema_failure"), 0.0, 400)
        vids = {c["id"] for c in ev}
        alias = {f"E{i}": c["id"] for i, c in enumerate(ev, start=1)}
        cites = [alias.get(x.upper(), x) for x in vo.citations if alias.get(x.upper(), x) in vids]
        v, conf, summ, ne = repair_verdict_from_grade(gr, vo.verdict, float(vo.confidence), vo.summary, vo.ne_reason, st.get("grade_rationale", ""), gcids)
        if v in ("Real", "Fake") and not cites and gcids:
            cites = gcids[:2]
        return {"verdict": v, "confidence": conf, "summary": clean_summary(summ), "citations": cites, "ne_reason": ne, "cost": add_cost(st.get("cost") or {}, meta)}

    def n_out(st: Dict[str, Any]) -> Dict[str, Any]:
        ev = [rl.Chunk.model_validate(c) for c in (st.get("evidence") or [])]
        raw = rl.Verdict(verdict=st.get("verdict", "Not Enough Info"), confidence=float(st.get("confidence", 0.0)),
                         summary=clean_summary(str(st.get("summary", ""))), citations=list(st.get("citations") or [])[:5], ne_reason=st.get("ne_reason"))
        rep, fl = output_guard.validate_and_repair(raw, ev, st.get("guard_flags") or [])
        v, conf, ne, flag = consistency_gate(st.get("grade", "insufficient"), rep.verdict, rep.confidence, rep.ne_reason)
        cites = rep.citations
        if flag:
            fl.append(flag)
            cites = []
        return {"verdict": v, "confidence": round(float(conf), 4), "summary": clean_summary(rep.summary), "citations": cites, "ne_reason": ne, "guard_flags": fl}

    def n_fin(st: Dict[str, Any]) -> Dict[str, Any]:
        cost = dict(st.get("cost") or {})
        total_ms = round((time.perf_counter() - float(cost.pop("start_ts", time.perf_counter()))) * 1000.0, 1)
        rec = dict(st.get("web_receipt") or {})
        new_docs = list(rec.get("doc_ids_ingested") or [])
        ev_by_id = {c["id"]: c for c in (st.get("evidence") or [])}
        rich = []
        for cid in st.get("citations") or []:
            if cid not in ev_by_id:
                continue
            c = ev_by_id[cid]
            m = c.get("metadata") or {}
            rich.append({"chunk_id": cid, "doc_id": c["doc_id"], "title": m.get("title", ""), "url": m.get("url", ""), "publisher": m.get("publisher", ""),
                         "publish_date": m.get("publish_date", "unknown"), "source_tier": m.get("source_tier", "kb_v1_frozen"),
                         "badge": provenance_badge(m, c["doc_id"], new_docs)})
        live_cited = [r for r in rich if r["source_tier"] == "live_web_cached"]
        payload = {
            "claim_id": st.get("claim_id", ""), "thread_id": st.get("thread_id", "default"), "pipeline_version": C.LIVE_VERSION,
            "mode": st.get("mode", "frozen"), "verdict": st.get("verdict", "Not Enough Info"), "confidence": float(st.get("confidence", 0.0)),
            "summary": st.get("summary", ""), "citations": rich, "ne_reason": st.get("ne_reason"),
            "blocked": bool(st.get("blocked", False)), "block_status_code": st.get("block_status_code"),
            "web_used": bool(st.get("web_used", False)), "web_receipt": rec,
            "cache_hit_live": bool(live_cited) and not any(r["doc_id"] in new_docs for r in live_cited),
            "trace": {"rewrites": int(st.get("rewrite_count", 0)), "query": st.get("query", ""), "grade": st.get("grade", "insufficient"),
                      "grade_rationale": st.get("grade_rationale", ""), "retrieval_ms": float(st.get("retrieval_ms", 0.0)), "latency_ms": total_ms,
                      "web_ms": float(rec.get("web_ms", 0.0)), "live_candidates": int(st.get("live_candidates", 0) or 0),
                      "prompt_tokens": int(cost.get("prompt_tokens", 0)), "output_tokens": int(cost.get("output_tokens", 0)),
                      "llm_calls": int(cost.get("llm_calls", 0)), "schema_failures": int(cost.get("schema_failures", 0)),
                      "schema_repairs": int(cost.get("schema_repairs", 0)), "transport_retries": int(cost.get("transport_retries", 0))},
            "guard_flags": list(st.get("guard_flags") or []), "errors": list(st.get("errors") or []),
        }
        return {"final_payload": payload}

    g = StateGraph(LiveState)
    for name, fn in [("input_guard", n_input), ("supervisor", n_sup), ("retrieve", n_ret), ("context_manager", n_ctx), ("grade", n_grade),
                     ("web_fallback", n_web), ("verdict", n_verdict), ("output_guard", n_out), ("finalize", n_fin)]:
        g.add_node(name, fn)
    g.set_entry_point("input_guard")
    g.add_conditional_edges("input_guard", lambda s: "fin" if s.get("blocked") else "sup", {"fin": "finalize", "sup": "supervisor"})
    g.add_edge("supervisor", "retrieve")
    g.add_edge("retrieve", "context_manager")
    g.add_edge("context_manager", "grade")
    g.add_conditional_edges("grade", lambda s: route_after_grade(s, max_rw, web_enabled),
                            {"verdict": "verdict", "retry": "supervisor", "web": "web_fallback"})
    g.add_edge("web_fallback", "retrieve")
    g.add_edge("verdict", "output_guard")
    g.add_edge("output_guard", "finalize")
    g.add_edge("finalize", END)
    compiled = g.compile(checkpointer=checkpointer)

    def run_live_claim(claim: str, thread_id: Optional[str] = None, session_id: str = "live_api", mode: str = "frozen",
                       trusted_only: bool = True, claim_id: Optional[str] = None) -> Dict[str, Any]:
        tid = thread_id or f"t-{uuid.uuid4().hex[:8]}"
        init = {"claim": claim, "thread_id": tid, "claim_id": claim_id or f"adhoc-{uuid.uuid4().hex[:6]}", "session_id": session_id,
                "mode": "live" if mode == "live" else "frozen", "trusted_only": bool(trusted_only), "ablation_config": {},
                "cost": {"prompt_tokens": 0, "output_tokens": 0, "llm_calls": 0, "schema_failures": 0, "start_ts": time.perf_counter()}}
        return compiled.invoke(init, config={"configurable": {"thread_id": tid}, "recursion_limit": 40})

    def thread_history(thread_id: str, limit: int = 40) -> List[Dict[str, Any]]:
        return summarize_history(list(compiled.get_state_history({"configurable": {"thread_id": thread_id}}, limit=limit)))

    meta = {"history": thread_history, "kit_root": str(kit), "model": model, "device": device, "frozen_docs": int(kb_m.get("document_count", 3477)),
            "frozen_chunks": len(frozen.chunk_ids), "web_enabled": web_enabled, "cache": cache}
    return run_live_claim, C.CHECKPOINTS_DB, meta
