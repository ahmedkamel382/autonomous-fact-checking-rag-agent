# Phase 2 Autonomous Fact-Checking RAG Agent — Standalone Offline Demo (`v2.5.0`)

This directory contains the 100% local, offline FastAPI backend (`api.py`), self-contained LangGraph runtime loader (`runtime_loader.py`), and Streamlit UI (`app.py`). Zero external LLM API keys or live internet searches are required at inference time.

## Prerequisites
1. Install Python dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Ensure local Ollama is installed with `qwen2.5:7b` pulled (`ollama pull qwen2.5:7b`).
3. Ensure this `export/` folder sits alongside the frozen `kb_v1/`, `chroma_db/`, `bm25_index/`, and `state_db/` directories (or point `PHASE2_WORK_ROOT` to the release bundle root).

## 3-Command Local Offline Startup
```bash
# Terminal 1 — Start local Ollama inference server (100% local, $0 API cost)
OLLAMA_CONTEXT_LENGTH=4096 OLLAMA_NUM_PARALLEL=1 OLLAMA_FLASH_ATTENTION=1 ollama serve

# Terminal 2 — Start standalone FastAPI service (auto-loads frozen KB + LangGraph via lifespan)
PHASE2_WORK_ROOT=.. uvicorn api:app --host 127.0.0.1 --port 8000

# Terminal 3 — Launch interactive single-screen Streamlit verification UI
streamlit run app.py
```

## Endpoints
- `GET /health` — Verifies `pipeline_version == "2.5.0"` and `agent_bound == true`.
- `POST /verify` — Verifies a single factual claim (`10–500` chars) with citations and full agent trace.
- `POST /verify/batch` — Verifies up to 50 claims sequentially.
- `GET /trace/{thread_id}` — Inspects persisted SQLite LangGraph checkpoints for any thread.
