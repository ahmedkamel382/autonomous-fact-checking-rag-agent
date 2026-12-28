"""v2.6-demo two-mode Streamlit UI on 127.0.0.1:8502 (the frozen UI stays on :8501, untouched)."""
from __future__ import annotations

import os
import uuid

import requests
import streamlit as st

from live_guards import group_citations

API = os.environ.get("LIVE_API_URL", "http://127.0.0.1:8001")
TIMEOUT = int(os.environ.get("LIVE_UI_TIMEOUT", "180"))
BADGE_COLOR = {"FROZEN KB": "#2b6cb0", "LIVE WEB - NEWLY INDEXED": "#c05621", "LIVE CACHE HIT - 0 WEB CALLS": "#2f855a"}
VERDICT_COLOR = {"Real": "#2f855a", "Fake": "#c53030", "Not Enough Info": "#718096"}

st.set_page_config(page_title="Fact-Checking Agent - v2.6-demo Live", layout="wide")
if "thread_id" not in st.session_state:
    st.session_state.thread_id = f"t-{uuid.uuid4().hex[:8]}"
    st.session_state.history = []


def pill(text: str, color: str) -> str:
    return f"<span style='background:{color};color:white;padding:2px 8px;border-radius:10px;font-size:0.8em'>{text}</span>"


def get(path: str):
    try:
        r = requests.get(API + path, timeout=10)
        return r.json() if r.ok else None
    except requests.RequestException:
        return None


with st.sidebar:
    st.header("Mode")
    mode_label = st.radio("Retrieval mode", ["Frozen KB (v2.5.0 behaviour)", "Live Web Fallback (v2.6-demo)"], index=0)
    mode = "live" if mode_label.startswith("Live") else "frozen"
    trusted_only = st.checkbox("Trusted domains only", value=True, disabled=mode != "live")
    if mode == "live" and not trusted_only:
        st.warning("Lower trust: any site that is not blocked can now be saved and cited. Clear the live cache afterwards.")
    st.divider()
    health = get("/health")
    if health:
        c = health.get("live_cache", {})
        st.metric("Frozen KB documents", f"{health.get('frozen_docs', 0):,}")
        st.metric("Live persistent KB (web-ingested)", f"{c.get('live_cached_docs', 0)} / {c.get('max_docs', 500)}")
        st.caption(f"Saved on disk (SQLite + Chroma), so it survives restarts. Pages expire after {c.get('ttl_days', 30)} days.")
        st.caption(f"Live chunks: {c.get('live_cached_chunks', 0)} | Model: {health.get('model')} | Device: {health.get('device')}")
        if st.button("Clear live cache"):
            try:
                requests.post(API + "/cache/clear", timeout=30)
            except requests.RequestException:
                st.error("Could not reach the live API.")
            st.rerun()
    else:
        st.error("Live API on :8001 is not reachable. Run START_LIVE_DEMO.bat.")
    st.divider()
    st.subheader("Session Isolation & Checkpoint Trace")
    st.caption("Each thread has its own SQLite checkpoints. This is not conversational memory: claims do not influence each other.")
    st.code(st.session_state.thread_id)
    if st.button("New thread"):
        st.session_state.thread_id = f"t-{uuid.uuid4().hex[:8]}"
        st.session_state.history = []
        st.rerun()

st.title("Autonomous Self-Reflective Fact-Checking Agent")
st.caption("v2.6-demo live extension. The frozen v2.5.0 pipeline and its results are unchanged; this is a separate demo.")
claim = st.text_area("Claim to verify", height=90, placeholder="e.g. The Eiffel Tower was completed in 1889.")
if st.button("Verify", type="primary") and claim.strip():
    with st.spinner("Checking the claim... (live mode can take longer on a knowledge-base miss)"):
        try:
            r = requests.post(API + "/verify", json={"claim": claim, "thread_id": st.session_state.thread_id, "mode": mode,
                                                      "trusted_only": trusted_only}, timeout=TIMEOUT)
            data = r.json()
            if r.status_code in (422, 429):
                data = data.get("detail", data)
            elif not r.ok:
                st.error(f"API error {r.status_code}: {data}")
                data = None
        except requests.Timeout:
            st.error(f"No answer within {TIMEOUT} s. Set LIVE_UI_TIMEOUT higher or try again (the model may still be loading).")
            data = None
        except requests.RequestException as exc:
            st.error(f"Could not reach the live API: {exc}")
            data = None
    if data:
        st.session_state.history.insert(0, (claim, data))
        st.rerun()  # the sidebar was drawn before the check, so redraw it with the new cache count

if st.session_state.history:
    with st.expander("View Trace JSON (LangGraph checkpoints for this thread)"):
        if st.button("Load checkpoints"):
            t = get(f"/trace/{st.session_state.thread_id}")
            if t:
                st.write(f"{t.get('checkpoints', 0)} checkpoints saved in {t.get('checkpoint_db', '')}")
                st.write(" → ".join(s["node"] for s in t.get("steps", [])))
                st.json(t, expanded=1)
            else:
                st.error("Could not load the trace from the live API.")

for c_text, d in st.session_state.history:
    with st.container(border=True):
        v = d.get("verdict", "Not Enough Info")
        st.markdown(f"**Claim:** {c_text}")
        tags = [pill(v, VERDICT_COLOR.get(v, "#718096")), pill(f"mode: {d.get('mode', 'frozen')}", "#4a5568")]
        if d.get("web_used"):
            tags.append(pill("web fallback used", "#c05621"))
        if d.get("cache_hit_live"):
            tags.append(pill("live cache hit", "#2f855a"))
        st.markdown(" ".join(tags), unsafe_allow_html=True)
        st.write(f"Confidence: {float(d.get('confidence', 0.0)):.2f}")
        st.write(d.get("summary", ""))
        for cit in group_citations(d.get("citations", [])):
            n = cit["passages"]
            st.markdown(f"{pill(cit.get('badge', 'FROZEN KB'), BADGE_COLOR.get(cit.get('badge'), '#2b6cb0'))} "
                        f"[{cit.get('title') or cit.get('doc_id')}]({cit.get('url', '')}) - {cit.get('publisher', '')}"
                        + (f" ({n} passages)" if n > 1 else ""), unsafe_allow_html=True)
        tr = d.get("trace", {})
        cols = st.columns(5)
        cols[0].metric("Latency (s)", f"{tr.get('latency_ms', 0) / 1000:.1f}")
        cols[1].metric("Rewrites", tr.get("rewrites", 0))
        cols[2].metric("LLM calls", tr.get("llm_calls", 0))
        cols[3].metric("Schema failures", tr.get("schema_failures", 0))
        cols[4].metric("Web time (s)", f"{tr.get('web_ms', 0) / 1000:.1f}")
        if d.get("web_receipt"):
            with st.expander("Web Fallback & Anti-Poisoning Log"):
                st.json(d["web_receipt"])
        with st.expander("Agent trace and guard flags"):
            st.json({"trace": tr, "guard_flags": d.get("guard_flags", []), "ne_reason": d.get("ne_reason"), "thread_id": d.get("thread_id")})
