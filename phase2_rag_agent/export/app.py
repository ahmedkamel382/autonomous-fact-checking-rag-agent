# Phase 2 Autonomous Fact-Checking RAG Agent - Single-Screen Streamlit Demo (v2.5.0)
# Run locally: streamlit run app.py
from __future__ import annotations

import os
import requests
import streamlit as st

API_BASE = os.environ.get("PHASE2_API_URL", "http://127.0.0.1:8000").rstrip("/")

st.set_page_config(page_title="Autonomous Fact-Checking RAG Agent (Phase 2 v2.5.0)", layout="wide")
st.title("Autonomous Self-Reflective Fact-Checking RAG Agent (`v2.5.0`)")
st.caption("100% Local Offline Ollama (`qwen2.5:7b`) + Hybrid Retrieval (`BGE-small` + `BM25` + `RRF` + `BAAI/bge-reranker-base`) + 8-Node LangGraph")

if "thread_id" not in st.session_state:
    st.session_state["thread_id"] = "demo-thread-001"
if "history" not in st.session_state:
    st.session_state["history"] = []

with st.sidebar:
    st.header("Session & Health")
    st.session_state["thread_id"] = st.text_input("Thread ID (Short-Term Memory)", value=st.session_state["thread_id"])
    if st.button("Check API Health"):
        try:
            r = requests.get(f"{API_BASE}/health", timeout=5)
            st.json(r.json())
        except Exception as exc:
            st.error(f"API unreachable at {API_BASE}: {exc}")

claim_input = st.text_area(
    "Enter a single self-contained factual claim (10-500 characters):",
    placeholder="Example: The World Health Organization declared COVID-19 a pandemic in March 2020.",
    height=90,
)

if st.button("Verify Claim", type="primary"):
    if not claim_input.strip():
        st.warning("Please enter a factual claim.")
    else:
        with st.spinner("Running 8-node LangGraph agent (Input Guard -> Supervisor -> Hybrid Retrieve -> Grade -> Verdict)..."):
            try:
                resp = requests.post(
                    f"{API_BASE}/verify",
                    json={"claim": claim_input.strip(), "thread_id": st.session_state["thread_id"]},
                    timeout=60,
                )
                if resp.status_code != 200:
                    st.error(f"Guardrail / API Response ({resp.status_code}): {resp.text}")
                else:
                    data = resp.json()
                    st.session_state["history"].insert(0, {"claim": claim_input.strip(), "result": data})

                    verdict = data["verdict"]
                    badge = {"Real": "green", "Fake": "red", "Not Enough Info": "orange"}.get(verdict, "gray")
                    c1, c2, c3, c4 = st.columns(4)
                    c1.metric("Verdict", verdict)
                    c2.metric("Confidence", f"{data['confidence']:.2f}")
                    c3.metric("Rewrite Loops", f"{data['trace']['rewrites']} / 2")
                    c4.metric("Total Latency", f"{data['trace']['latency_ms']:.0f} ms")

                    st.markdown(f"### Summary (:{badge}[{verdict}])")
                    st.write(data["summary"])
                    if data.get("ne_reason"):
                        st.info(f"Abstention reason: `{data['ne_reason']}`")

                    col_l, col_r = st.columns(2)
                    with col_l:
                        st.subheader("Agent Trace & Grader Decision")
                        st.write(f"**Rewritten Query:** `{data['trace'].get('query', '')}`")
                        st.write(f"**Grader Decision:** `{data['trace'].get('grade', '')}`")
                        st.write(f"**Grader Rationale:** {data['trace'].get('grade_rationale', '')}")
                        st.write(f"**Guardrail Flags:** `{data.get('guard_flags', [])}`")
                        st.write(
                            f"**Tokens:** {data['trace'].get('prompt_tokens', 0)} prompt / "
                            f"{data['trace'].get('output_tokens', 0)} output ($0.00 local)"
                        )
                    with col_r:
                        st.subheader("Cited Evidence Passages")
                        citations = data.get("citations", [])
                        if not citations:
                            st.write("No citations (abstained).")
                        for idx, cite in enumerate(citations, start=1):
                            st.markdown(
                                f"**[E{idx}] {cite.get('title', cite.get('doc_id'))}**  \n"
                                f"Chunk: `{cite.get('chunk_id')}` | Publisher: {cite.get('publisher')} | Date: {cite.get('publish_date')}  \n"
                                f"URL: {cite.get('url')}"
                            )
            except Exception as exc:
                st.error(f"Request failed: {exc}")

if st.session_state["history"]:
    st.divider()
    st.subheader("Thread Verification History")
    for item in st.session_state["history"][:5]:
        st.write(f"- **{item['result']['verdict']}** ({item['result']['confidence']:.2f}): {item['claim']}")
