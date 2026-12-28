"""Paths, ports and environment for the v2.6-demo live extension.

The extension never writes into the frozen kit. It only reads:
  <KIT>/demo_bundle/            frozen v2.5.0 KB, Chroma index, BM25 pickle, exported runtime
  <KIT>/tools/ollama/           portable Ollama
  <KIT>/ollama_models/          qwen2.5:7b weights
  <KIT>/.cache/huggingface/     BGE embedder and reranker
  <KIT>/.cache/tiktoken/        cl100k_base table
<KIT> is the folder that holds demo_bundle: the parent of live_extension (TeamRunKit layout)
or <parent>/Phase2_Work (project-folder layout). Override with LIVE_KIT_ROOT.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, Optional

HERE = Path(__file__).resolve().parent
LIVE_VERSION = "2.6-demo"
FROZEN_VERSION = "2.5.0"

API_PORT = 8001
UI_PORT = 8502
OLLAMA_PORT = 11434
FROZEN_PORTS = (8000, 8501)
MODEL = "qwen2.5:7b"

CACHE_DIR = HERE / "live_cache_db"
STATE_DIR = HERE / "state_db"
LOG_DIR = HERE / "logs"
CHECKPOINTS_DB = STATE_DIR / "live_checkpoints.sqlite"
TRUSTED_DOMAINS_FILE = HERE / "trusted_domains.json"
BASELINE_FILE = HERE / "frozen_baseline_hashes.json"


def find_kit_root(explicit: Optional[str] = None) -> Path:
    """Return the folder that contains demo_bundle/kb_v1."""
    candidates = []
    if explicit or os.environ.get("LIVE_KIT_ROOT"):
        candidates.append(Path(explicit or os.environ["LIVE_KIT_ROOT"]))
    candidates += [HERE.parent, HERE.parent / "Phase2_Work"]
    for c in candidates:
        if (c / "demo_bundle" / "kb_v1" / "kb_v1_manifest.json").is_file():
            return c.resolve()
    raise FileNotFoundError(
        "Frozen kit not found. Put live_extension next to demo_bundle (TeamRunKit) "
        "or next to Phase2_Work, or set LIVE_KIT_ROOT."
    )


def frozen_files(kit: Path) -> Dict[str, Path]:
    """Files whose SHA-256 must be identical before and after any live run."""
    b = kit / "demo_bundle"
    files = {
        "kb_v1/documents.jsonl": b / "kb_v1" / "documents.jsonl",
        "kb_v1/kb_v1_manifest.json": b / "kb_v1" / "kb_v1_manifest.json",
        "export/runtime_loader.py": b / "export" / "runtime_loader.py",
        "export/api.py": b / "export" / "api.py",
        "export/app.py": b / "export" / "app.py",
        "phase2_reproducibility_manifest.json": b / "phase2_reproducibility_manifest.json",
        "OFFLINE_EVIDENCE_DEMO.html": kit / "OFFLINE_EVIDENCE_DEMO.html",
        "chroma_db/chroma.sqlite3 (content)": b / "chroma_db" / "chroma.sqlite3",
    }
    for p in sorted((b / "chroma_db").glob("*/*")):
        files[f"chroma_db/{p.parent.name}/{p.name}"] = p
    for p in sorted((kit / "submission_20261221_final").glob("*")):
        files["submission_20261221_final/" + p.name] = p
    for p in sorted((b / "bm25_index").glob("*.pkl")):
        files["bm25_index/" + p.name] = p
    for name in ("01_phase1_v4_clean.ipynb", "02_phase2_rag_agent_v6.ipynb"):
        if (kit / name).is_file():
            files[name] = kit / name
    return files


def runtime_env(kit: Path, allow_web: bool = True) -> Dict[str, str]:
    """Environment for the live API, UI and Ollama.

    Model files load strictly offline (HF_HUB_OFFLINE=1). Web egress stays possible for
    web_ingestor only; local services are excluded from any proxy.
    """
    e = os.environ.copy()
    e.update(
        HF_HUB_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        ANONYMIZED_TELEMETRY="False",
        HF_HOME=str(kit / ".cache" / "huggingface"),
        TIKTOKEN_CACHE_DIR=str(kit / ".cache" / "tiktoken"),
        TOKENIZERS_PARALLELISM="false",
        OLLAMA_HOST=f"127.0.0.1:{OLLAMA_PORT}",
        OLLAMA_MODELS=str(kit / "ollama_models"),
        OLLAMA_CONTEXT_LENGTH="4096",
        OLLAMA_FLASH_ATTENTION="1",
        OLLAMA_NUM_PARALLEL="1",
        OLLAMA_NO_CLOUD="1",
        OLLAMA_NOPRUNE="1",
        PHASE2_WORK_ROOT=str(kit / "demo_bundle"),
        PHASE2_PRIMARY_LLM=MODEL,
        PHASE2_KB_VERSION="kb_v1",
        LIVE_KIT_ROOT=str(kit),
        LIVE_API_URL=f"http://127.0.0.1:{API_PORT}",
        LIVE_WEB_ENABLED="1" if allow_web else "0",
        NO_PROXY="127.0.0.1,localhost",
        no_proxy="127.0.0.1,localhost",
        STREAMLIT_BROWSER_GATHER_USAGE_STATS="false",
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONUTF8="1",
        PYTHONNOUSERSITE="1",
        # Ollama keeps its key pair under HOME; use the extension's own folder, not the kit's.
        USERPROFILE=str(HERE / "ollama_home"),
        HOME=str(HERE / "ollama_home"),
    )
    env_file = HERE / ".env"  # optional; only TAVILY_API_KEY is read
    if env_file.is_file():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            if line.strip().startswith("TAVILY_API_KEY="):
                e["TAVILY_API_KEY"] = line.split("=", 1)[1].strip().strip('"')
    return e
