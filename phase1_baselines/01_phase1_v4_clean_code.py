# Phase 1 notebook code only, exported for reading. The .ipynb file is the original.
# Lines starting with "#NB " are notebook commands (! or %), turned into comments.


# # 01 · Phase 1 Unified Master Pipeline — Data Preparation, De-duplication & Static Baselines
# **Autonomous Fact-Checking RAG Agent · Phase 1 (Data Engineering + Domain Shift Benchmark)**
# 
# This master notebook unifies **Phase 1 Data Preparation** and **Phase 1 Baseline Training & Evaluation** into a single, leak-free, reproducible pipeline (`01_phase1.ipynb`).
# 
# ### Architectural & Methodological Guarantees
# 1. **Strict Secret Hygiene (Cell 1):** No hardcoded Kaggle API tokens. Reads `KAGGLE_API_TOKEN` exclusively from `os.environ` or Google Colab Secrets (`google.colab.userdata`) and fails loudly with clear instructions if absent.
# 2. **Tightened Single-Line Dateline Regex & Near-Duplicate Clustering (Cell 2):**
#    * Strips wire datelines (`WASHINGTON (Reuters) -`, `(Reuters) -`, `21st Century Wire says`) strictly from the opening dateline line (`[^\r\n]{0,140}?`) without crossing newlines or over-stripping article prose.
#    * Implements **MinHash LSH (`datasketch`) + 4-word shingling + Union-Find clustering** to group near-duplicate articles (e.g., syndicated wire rewrites and re-titled copies) *before* splitting.
# 3. **Confound-Free Loaders & Metadata Preservation (Cell 3):**
#    * **PolyglotFakeFacts (`OOD_polyglot_fake_facts`)**: Uses **only** `English translated version` (`language="en_from_<language>"`), never concatenating the untranslated foreign-language headline—isolating **publisher shift** from **language shift**.
#    * **Metadata Columns Retained**: Every dataset preserves `(id, text, label, source_dataset, split, cluster_id, view_role, publisher, source_domain, source_split, language, content_type)` for downstream error analysis.
#    * **Explicit Label Auditing**: Unknown/malformed labels are logged and dropped; LIAR's 6 classes are explicitly mapped (`pants-fire`, `false`, `barely-true` $\rightarrow 1$ Fake; `half-true`, `mostly-true`, `true` $\rightarrow 0$ Real) while preserving the raw 6-way label in `source_split`.
# 4. **Group-Aware Splitting, 1:1 View Alignment & Zero Double-Counting (Cell 4):**
#    * Drops any near-duplicate cluster with conflicting labels (`Fake` and `Real` in the same cluster).
#    * Assigns `train` / `val` / `test` splits **by `cluster_id`** (`StratifiedGroupKFold` / group-stratified partitioning) so no near-duplicate ever crosses the train/val/test boundary.
#    * Removes exact and MinHash near-duplicate train overlap, then keeps `isot_full` and `isot_title_only` in a **strict 1:1 row, ID, cluster, and split alignment** before and after cleaning.
#    * Exports `phase1_isot_full.parquet` (`view_role="primary_full"`) and `phase1_isot_title_only.parquet` (`view_role="control_title"`) separately, and builds `phase1_unified_all.parquet` from **primary views only** so ISOT is never double-counted.
# 5. **Rigorous Evaluation & Error Analysis (Cells 5–9):**
#    * Enforces `split == "test"` across all evaluation suites and asserts zero train/eval text or cluster overlap prior to inference.
#    * Measures inference latency with **warmup passes, 5 timed repeats on GPU, one randomized timed slice, and explicit `torch.cuda.synchronize()`**, reporting both **median** and **p95 ms/claim**, alongside **Balanced Accuracy**, **Macro-F1** (with bootstrap 95% CIs), and **Confusion Matrices**.
#    * Evaluates **both** `isot_full` and `isot_title_only` models on **both** `ID_isot_full_test` and `ID_isot_title_test` (2×2 control matrix), computes all narrative conclusions dynamically from live variables, and breaks down false positives/negatives by top TF-IDF features and `source_domain` / `publisher`.


# ## Cell 1 — Setup, Strict Kaggle Auth & Dependency Installation
# * Safely installs missing packages (`datasketch`, `datasets`, `transformers`, `accelerate`, `pyarrow`, `openpyxl`, `scikit-learn`) without clobbering Google Colab's pre-built PyTorch/CUDA libraries.
# * Resolves `DATA_DIR = Path("/content/data" if IN_COLAB else "./data")` and configures deterministic seeds + Ampere A100 TF32 acceleration.
# * **Security:** Resolves `KAGGLE_API_TOKEN` strictly from `os.environ` or Google Colab Secrets (`userdata.get("KAGGLE_API_TOKEN")`). No hardcoded fallback token exists in this notebook, and authentication status never prints token characters.
# * **Local Polyglot data:** If you uploaded `.data.rar`, place it at `/content/.data.rar` (or `/content/data/.data.rar`). The loader tries to extract it automatically to `/content/.data/polyglot`. If automatic extraction fails, run `!unrar x /content/.data.rar /content/` or upload `Fake.xlsx` and `Real.xlsx` to `/content/.data/polyglot/`.


# ===== code cell 0 =====
# ============================================================================
# Cell 1 — Setup, Strict Kaggle Auth & Missing Dependency Installs
# ============================================================================
import importlib
import importlib.util
import os
import random
import subprocess
import sys
import warnings
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple, Union

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

warnings.filterwarnings("ignore", category=FutureWarning)

# --- 1.1 Install only missing packages -------------------------------------
REQUIRED_PACKAGES: Dict[str, str] = {
    "datasketch": "datasketch",
    "datasets": "datasets",
    "transformers": "transformers",
    "accelerate": "accelerate",
    "pyarrow": "pyarrow",
    "openpyxl": "openpyxl",
    "joblib": "joblib",
    "rarfile": "rarfile",
    "sklearn": "scikit-learn",
    "pandas": "pandas",
    "numpy": "numpy",
    "torch": "torch",
}


def ensure_packages(pkgs: Dict[str, str]) -> None:
    missing = [pip_name for mod_name, pip_name in pkgs.items() if importlib.util.find_spec(mod_name) is None]
    if not missing:
        print("✔ All required packages (including datasketch, transformers, torch) are installed.")
        return
    print(f"Installing missing packages: {missing} ...")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])
    importlib.invalidate_caches()
    print("✔ Package installation complete.")


ensure_packages(REQUIRED_PACKAGES)

# --- 1.2 Standard & ML Library Imports -------------------------------------
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import hashlib
from importlib.metadata import PackageNotFoundError, version as pkg_version
import html
import http.client
import inspect
import io
import json
import logging
import re
import shutil
import struct
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
import zipfile
import zlib

from datasketch import MinHash, MinHashLSH
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedGroupKFold
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from torch.utils.data import DataLoader, Dataset

try:
    import datasets as hf_datasets
except ImportError:
    hf_datasets = None
    logging.warning("Hugging Face datasets not available.")

# --- 1.3 Logging & Display Configuration -----------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%H:%M:%S",
    force=True,
)
log = logging.getLogger("phase1")
for _noisy in ("httpx", "httpx2", "huggingface_hub", "datasets", "urllib3", "filelock", "fsspec"):
    logging.getLogger(_noisy).setLevel(logging.WARNING)

pd.set_option("display.max_colwidth", 110)
pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 20)

# --- 1.4 Runtime Detection, Dynamic Paths & Hardware Acceleration ----------
try:
    import google.colab  # noqa: F401
    IN_COLAB = True
except ImportError:
    IN_COLAB = False

DATA_DIR = Path(os.environ.get("FACTCHECK_DATA_DIR", "/content/data" if IN_COLAB else "./data")).resolve()
RAW_DIR = DATA_DIR / "raw_cache"
ARTIFACTS_DIR = DATA_DIR / "phase1_models"
RAW_DIR.mkdir(parents=True, exist_ok=True)
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42


def set_all_seeds(seed: int = SEED) -> None:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    os.environ.setdefault("PYTHONHASHSEED", str(seed))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except Exception as exc:
        logging.warning("Could not enable deterministic algorithms: %s", exc)


set_all_seeds(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IS_AMPERE_OR_NEWER = bool(torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8)
if IS_AMPERE_OR_NEWER:
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

# --- 1.5 Strict Kaggle Authentication (No Hardcoded Tokens) ----------------
def configure_kaggle_auth(raw_dir: Path = RAW_DIR) -> str:
    """
    Resolve KAGGLE_API_TOKEN strictly from environment variables or Google Colab Secrets.
    Never uses a hardcoded token fallback. If cached ISOT CSVs are already present on disk,
    logs a notice; otherwise raises a clear RuntimeError with setup instructions.
    """
    token = os.environ.get("KAGGLE_API_TOKEN", "").strip()
    if not token and IN_COLAB:
        try:
            from google.colab import userdata
            secret_val = userdata.get("KAGGLE_API_TOKEN")
            if secret_val and secret_val.strip():
                token = secret_val.strip()
                os.environ["KAGGLE_API_TOKEN"] = token
        except Exception:
            pass

    if token:
        os.environ["KAGGLE_API_TOKEN"] = token
        return "configured"

    # Check if ISOT raw files are already cached locally so offline re-runs still work
    isot_cached = list((raw_dir / "isot").rglob("*.csv")) if (raw_dir / "isot").exists() else []
    if len(isot_cached) >= 2:
        log.warning(
            "KAGGLE_API_TOKEN is not set in os.environ or Colab Secrets, "
            "but cached ISOT CSVs were found in %s.",
            raw_dir / "isot",
        )
        return "not set (using cached ISOT CSVs on disk)"

    raise RuntimeError(
        "Missing `KAGGLE_API_TOKEN`! Hardcoded tokens are prohibited for security.\n"
        "How to fix:\n"
        "  • In Google Colab: Click the 🔑 'Secrets' icon in the left sidebar, add `KAGGLE_API_TOKEN` "
        "with your Kaggle token, and toggle 'Notebook access' ON.\n"
        "  • In PyCharm / Local Terminal: Set the environment variable before launching Jupyter:\n"
        "      export KAGGLE_API_TOKEN='your_token_here'   (Linux/macOS)\n"
        "      $env:KAGGLE_API_TOKEN='your_token_here'     (Windows PowerShell)"
    )


KAGGLE_AUTH_STATUS = configure_kaggle_auth(RAW_DIR)

# --- 1.6 Global Pipeline Constants -----------------------------------------
LABEL_FAKE, LABEL_REAL = 1, 0
MIN_TEXT_CHARS = 10
ISOT_MIN_BODY_CHARS = 60
ISOT_SPLIT_RATIOS = (0.80, 0.10, 0.10)
TURINGBENCH_SUBSET = "TT_gpt3"
TURINGBENCH_ALLOWED_LABELS = ("human", "gpt3")
OOD_OFFICIAL_TEST_ONLY = True
CROSS_DATASET_NEAR_DUP_THRESHOLD = 0.85
PIPELINE_VERSION = "4.0.0"
BERT_MAX_LENGTH = 384
HTTP_TIMEOUT = 60
HTTP_RETRIES = 4


def get_package_versions() -> Dict[str, Optional[str]]:
    versions: Dict[str, Optional[str]] = {}
    for dist_name in (
        "pandas", "numpy", "scikit-learn", "torch", "transformers", "datasets",
        "datasketch", "pyarrow", "openpyxl", "joblib", "rarfile",
    ):
        try:
            versions[dist_name] = pkg_version(dist_name)
        except PackageNotFoundError:
            versions[dist_name] = None
    return versions


PIPELINE_CONFIG = {
    "pipeline_version": PIPELINE_VERSION,
    "seed": SEED,
    "isot_min_body_chars": ISOT_MIN_BODY_CHARS,
    "isot_split_ratios": ISOT_SPLIT_RATIOS,
    "minhash_num_perm": 64,
    "isot_jaccard_threshold": 0.80,
    "ood_jaccard_threshold": 0.85,
    "cross_dataset_near_dup_threshold": CROSS_DATASET_NEAR_DUP_THRESHOLD,
    "ood_official_test_only": OOD_OFFICIAL_TEST_ONLY,
    "bert_max_length": BERT_MAX_LENGTH,
    "turingbench_subset": TURINGBENCH_SUBSET,
    "turingbench_allowed_labels": TURINGBENCH_ALLOWED_LABELS,
    "package_versions": get_package_versions(),
}
CONFIG_HASH = hashlib.sha256(json.dumps(PIPELINE_CONFIG, sort_keys=True).encode("utf-8")).hexdigest()[:16]

# Canonical schema preserving full provenance metadata for Phase 1 & Phase 2 error analysis
CANONICAL_COLUMNS: List[str] = [
    "id",
    "text",
    "label",
    "source_dataset",
    "split",
    "cluster_id",
    "view_role",
    "publisher",
    "source_domain",
    "source_split",
    "language",
    "content_type",
]

if torch.cuda.is_available():
    _gpu_info = f"{torch.cuda.get_device_name(0)} ({torch.cuda.get_device_properties(0).total_memory / (1024**3):.1f} GB VRAM)"
else:
    _gpu_info = "CPU (run on Google Colab A100 for full GPU speed)"

print(f"Runtime      : {'Google Colab' if IN_COLAB else 'Local PyCharm / Jupyter'} (Python {sys.version.split()[0]})")
print(f"Device       : {DEVICE} — {_gpu_info}")
print(f"DATA_DIR     : {DATA_DIR}")
print(f"Kaggle Auth  : {KAGGLE_AUTH_STATUS}")
print(f"Pipeline     : v{PIPELINE_VERSION} | config {CONFIG_HASH}")

# ## Cell 2 — Preprocessing, Tightened Single-Line Dateline Regex & Near-Duplicate MinHash Clustering
# 1. **Tightened Single-Line ISOT Dateline Regex (`REUTERS_DATELINE_RE`):**
#    * Matches only on the **first line** (`[^\r\n]`), requiring either:
#      * An optional single-line editorial/correction bracket `^\s*(?:\([^()\r\n]{1,160}\)\s*)?`,
#      * Optional single-line author byline `(?:By\s+[A-Za-z .,'\-]{2,60}\s+)?`,
#      * Uppercase location / date prefix `[A-Z0-9][A-Z0-9 ,./'\-]{0,70}?` + `\(\s*(?:Reuters|AP|AFP)\s*\)\s*[-–—:]+\s*`.
#    * **Never matches across newlines (`\r` or `\n`)** and **never strips arbitrary body text** when `(Reuters)` is mentioned mid-paragraph.
# 2. **Near-Duplicate Clustering (`cluster_near_duplicates_minhash`):**
#    * Combines:
#      * Exact normalized fingerprint matching (`dedup_key`),
#      * Normalized 18-word opening lead matching (catches syndicated wire updates that share the same opening paragraph), and
#      * **`datasketch.MinHashLSH`** (`num_perm=64`, `threshold=0.80`) over 4-word shingles, with a 5-character fallback for very short texts.
#    * Links near-duplicate documents via a disjoint-set **Union-Find** structure and assigns a deterministic `cluster_id` to every row.


# ===== code cell 1 =====
# ============================================================================
# Cell 2 — Preprocessing, Tightened Dateline Regex & MinHash Near-Dedup
# ============================================================================

# --- 2.1 Tightened Single-Line Dateline & Agency Signature Regexes ----------
# Strictly restricted to the opening line (no \r or \n allowed inside any group).
# Handles:
#   1) "WASHINGTON (Reuters) - " / "NEW YORK/LONDON (Reuters) - " / "Jan 29 (Reuters) - "
#   2) "(In Dec. 19 story, corrects ...) By Jane Doe WASHINGTON (Reuters) - "
#   3) "(Reuters) - "
REUTERS_DATELINE_RE = re.compile(
    r"^\s*"
    r"(?:\([^()\r\n]{1,160}\)\s*){0,2}"                        # optional single-line editorial correction note(s)
    r"(?:By\s+[A-Za-z][A-Za-z .,'\-]{1,65}?\s+)?"              # optional single-line "By Author Name "
    r"(?:[A-Z0-9][A-Za-z0-9 ,./'\-]{0,70}?\s+)?"               # optional single-line Dateline city/state/date
    r"\(\s*(?:Reuters|AP|AFP)\s*\)\s*[-–—:]+\s*"               # "(Reuters) - "
)

# Opening wire-service or aggregator signatures on Fake/Real news lines (single-line only)
AGENCY_PREFIX_RE = re.compile(
    r"^\s*(?:"
    r"21st\s+Century\s+Wire\s+says\s*[:\-–—]?\s*"
    r"|By\s+[A-Za-z][A-Za-z .,'\-]{1,50}\s+\(\s*Reuters\s*\)\s*"
    r")",
    re.IGNORECASE,
)

URL_RE = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
HTML_TAG_RE = re.compile(r"<[^<>]{1,200}>")
CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\u200b-\u200f\u2028\u2029\ufeff]")
HORIZONTAL_WS_RE = re.compile(r"[ \t\f\v]+")
WHITESPACE_RE = re.compile(r"\s+")
NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")
WORD_TOKEN_RE = re.compile(r"[a-z0-9]{2,}")

SMART_PUNCT_MAP = str.maketrans({
    "\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"',
    "\u2013": "-", "\u2014": "-", "\u00a0": " ", "\ufffd": " ",
})
MOJIBAKE_MAP = str.maketrans({"Ò": '"', "Ó": '"', "Õ": "'", "Ô": "'", "Ð": "-", "Ñ": "-"})


def is_missing(value) -> bool:
    """Return True for None, NaN, pd.NA, or empty/'nan'/'null' strings."""
    if value is None:
        return True
    try:
        if pd.isna(value):
            return True
    except (TypeError, ValueError):
        pass
    return isinstance(value, str) and value.strip().lower() in {"", "nan", "none", "null"}


def normalize_whitespace(text: str) -> str:
    return WHITESPACE_RE.sub(" ", text).strip()


def strip_isot_dateline(text: str) -> str:
    """
    Strip Reuters/wire dateline prefixes strictly from the opening line of an article
    BEFORE newlines are collapsed, preventing cross-line over-stripping.
    """
    if not text:
        return ""
    # Apply at most twice on the opening line to handle double-prefixed wire stories
    for _ in range(2):
        updated = REUTERS_DATELINE_RE.sub("", text, count=1)
        updated = AGENCY_PREFIX_RE.sub("", updated, count=1)
        if updated == text:
            break
        text = updated
    return text


def clean_text(value, *, strip_dateline: bool = False, fix_mojibake: bool = False) -> str:
    """
    Sanitize raw text:
      1. Unescape HTML entities (up to 2 passes for double-escaped entities).
      2. Normalize Unicode (NFKC) and smart punctuation while keeping line breaks intact.
      3. If `strip_dateline=True`, apply the single-line `strip_isot_dateline` regex.
      4. Strip HTML tags, URLs, control chars, optional mojibake, and normalize whitespace.
    """
    if is_missing(value):
        return ""
    text = html.unescape(str(value))
    if "&" in text:
        text = html.unescape(text)
    text = unicodedata.normalize("NFKC", text)
    if fix_mojibake:
        text = text.translate(MOJIBAKE_MAP)
    text = text.translate(SMART_PUNCT_MAP)
    text = CONTROL_CHARS_RE.sub(" ", text)

    if strip_dateline:
        # Normalize horizontal spaces first while keeping \n boundaries intact for single-line regex safety
        text = HORIZONTAL_WS_RE.sub(" ", text).strip()
        text = strip_isot_dateline(text)

    text = HTML_TAG_RE.sub(" ", text)
    text = URL_RE.sub(" ", text)
    return normalize_whitespace(text)


def join_fields(*parts: str) -> str:
    """Join non-empty text fields cleanly with '. ' unless prior punctuation exists."""
    kept = [p.strip() for p in parts if p and p.strip()]
    if not kept:
        return ""
    out = kept[0]
    for part in kept[1:]:
        out += (" " if out[-1] in ".!?:;\"'" else ". ") + part
    return out


def dedup_key(text: str) -> str:
    """Aggressive alphanumeric fingerprint for exact normalized deduplication."""
    return NON_ALNUM_RE.sub(" ", text.casefold()).strip()


def extract_domain(url_or_domain: object, default: str = "unknown") -> str:
    """Extract clean lowercase hostname (without `www.`) from a URL or domain string."""
    if is_missing(url_or_domain):
        return default
    raw = str(url_or_domain).strip().lower()
    if not raw:
        return default
    if "://" not in raw and "/" in raw:
        raw = "http://" + raw
    if "://" in raw:
        parsed = urllib.parse.urlparse(raw)
        host = parsed.netloc or parsed.path.split("/")[0]
    else:
        host = raw.split("/")[0]
    host = host.split(":")[0].strip()
    if host.startswith("www."):
        host = host[4:]
    return host or default


# --- 2.2 Near-Duplicate Clustering via MinHash LSH + Shingling --------------
class _UnionFind:
    """Disjoint-set Union-Find with path compression for clustering near-duplicates."""

    def __init__(self, n: int):
        self.parent = list(range(n))

    def find(self, i: int) -> int:
        p = self.parent
        while p[i] != i:
            p[i] = p[p[i]]
            i = p[i]
        return i

    def union(self, i: int, j: int) -> None:
        ri, rj = self.find(i), self.find(j)
        if ri != rj:
            if ri < rj:
                self.parent[rj] = ri
            else:
                self.parent[ri] = rj


def _word_shingles(text: str, k: int = 4, max_tokens: int = 240) -> Set[bytes]:
    """Generate k-word shingles (fallback to 5-char shingles for very short texts)."""
    words = WORD_TOKEN_RE.findall(text.lower())[:max_tokens]
    if len(words) >= k:
        return {" ".join(words[i : i + k]).encode("utf-8") for i in range(len(words) - k + 1)}
    norm = NON_ALNUM_RE.sub(" ", text.lower()).strip()
    if len(norm) < 5:
        return {norm.encode("utf-8")} if norm else {b"empty"}
    return {norm[i : i + 5].encode("utf-8") for i in range(len(norm) - 4)}


def cluster_near_duplicates_minhash(
    texts: Sequence[str],
    *,
    extra_keys: Optional[Sequence[str]] = None,
    num_perm: int = 64,
    jaccard_threshold: float = 0.80,
    shingle_k: int = 4,
    prefix_words: int = 18,
    id_prefix: str = "cluster",
) -> Tuple[List[str], Dict[str, int]]:
    """
    Group exact and near-duplicate texts into connected components BEFORE train/val/test splitting.
    Links two documents (i, j) if ANY of the following hold:
      1. Identical normalized full text (`dedup_key(texts[i]) == dedup_key(texts[j])`).
      2. Identical normalized `extra_keys[i]` (e.g., identical article title in ISOT).
      3. Identical normalized opening `prefix_words`-word lead (when >= `prefix_words` words).
      4. MinHash LSH candidate match with true shingle Jaccard similarity >= `jaccard_threshold`.

    Returns:
      cluster_ids: List[str] of length `len(texts)` (e.g. `"isot_c000123"`).
      summary: Dict with clustering counts (`total_docs`, `num_clusters`, `clustered_docs`).
    """
    n = len(texts)
    if n == 0:
        return [], {"total_docs": 0, "num_clusters": 0, "clustered_docs": 0}

    uf = _UnionFind(n)

    # 1) Exact normalized text key grouping
    norm_buckets: Dict[str, int] = {}
    # 2) Opening lead-sentence grouping (catches syndicated wire updates with identical openings)
    lead_buckets: Dict[str, int] = {}
    # 3) Optional extra key grouping (e.g. normalized title)
    extra_buckets: Dict[str, int] = {}

    shingle_sets: List[Set[bytes]] = []
    for idx, raw_t in enumerate(texts):
        t_key = dedup_key(raw_t)
        if t_key:
            if t_key in norm_buckets:
                uf.union(idx, norm_buckets[t_key])
            else:
                norm_buckets[t_key] = idx

        words = t_key.split()
        if len(words) >= prefix_words:
            lead_key = " ".join(words[:prefix_words])
            if lead_key in lead_buckets:
                uf.union(idx, lead_buckets[lead_key])
            else:
                lead_buckets[lead_key] = idx

        if extra_keys is not None:
            e_key = dedup_key(extra_keys[idx])
            if len(e_key) >= 12:
                if e_key in extra_buckets:
                    uf.union(idx, extra_buckets[e_key])
                else:
                    extra_buckets[e_key] = idx

        shingle_sets.append(_word_shingles(raw_t, k=shingle_k))

    # 4) MinHash LSH over unique shingle sets
    lsh = MinHashLSH(threshold=jaccard_threshold, num_perm=num_perm)
    sig_rep_idx: Dict[bytes, int] = {}

    for idx, sh_set in enumerate(shingle_sets):
        # Fast fingerprint of the shingle set to avoid re-hashing identical shingle sets
        set_fp = hashlib.blake2b(b"|".join(sorted(sh_set)), digest_size=12).digest()
        if set_fp in sig_rep_idx:
            uf.union(idx, sig_rep_idx[set_fp])
            continue
        sig_rep_idx[set_fp] = idx

        mh = MinHash(num_perm=num_perm, seed=SEED)
        mh.update_batch(list(sh_set))
        candidates = lsh.query(mh)
        for cand_idx in candidates:
            # Verify true Jaccard similarity on shingle sets to eliminate LSH false positives
            s_cand = shingle_sets[cand_idx]
            inter = len(sh_set & s_cand)
            union = len(sh_set | s_cand)
            if union > 0 and (inter / union) >= jaccard_threshold:
                uf.union(idx, cand_idx)
        lsh.insert(idx, mh)

    roots = [uf.find(i) for i in range(n)]
    unique_roots: Dict[int, int] = {}
    cluster_ids: List[str] = []
    for r in roots:
        if r not in unique_roots:
            unique_roots[r] = len(unique_roots)
        cluster_ids.append(f"{id_prefix}_c{unique_roots[r]:06d}")

    counts = Counter(cluster_ids)
    clustered_docs = sum(c for c in counts.values() if c > 1)
    return cluster_ids, {
        "total_docs": n,
        "num_clusters": len(unique_roots),
        "clustered_docs": clustered_docs,
        "multi_doc_clusters": sum(1 for c in counts.values() if c > 1),
    }



class NearDuplicateLeakageIndex:
    """MinHash LSH index for cross-dataset near-duplicate leakage checks."""

    def __init__(
        self,
        *,
        threshold: float = CROSS_DATASET_NEAR_DUP_THRESHOLD,
        num_perm: int = 64,
        shingle_k: int = 4,
        max_tokens: int = 240,
    ) -> None:
        self.threshold = float(threshold)
        self.num_perm = int(num_perm)
        self.shingle_k = int(shingle_k)
        self.max_tokens = int(max_tokens)
        self.lsh = MinHashLSH(threshold=self.threshold, num_perm=self.num_perm)
        self._inserted = 0

    def add_texts(self, texts: Sequence[str], *, kind: str = "train") -> int:
        added = 0
        for text in texts:
            sh = _word_shingles(str(text), k=self.shingle_k, max_tokens=self.max_tokens)
            if not sh:
                continue
            mh = MinHash(num_perm=self.num_perm, seed=SEED)
            mh.update_batch(list(sh))
            key = f"{kind}_{self._inserted:07d}"
            self._inserted += 1
            self.lsh.insert(key, mh)
            added += 1
        return added

    def find_matches(self, texts: Sequence[str]) -> List[List[str]]:
        matches: List[List[str]] = []
        for text in texts:
            sh = _word_shingles(str(text), k=self.shingle_k, max_tokens=self.max_tokens)
            if not sh:
                matches.append([])
                continue
            mh = MinHash(num_perm=self.num_perm, seed=SEED)
            mh.update_batch(list(sh))
            matches.append(list(self.lsh.query(mh)))
        return matches


# --- 2.3 Unit Self-Tests for Regex Safety & MinHash Clustering --------------
_reuters_tests = {
    "WASHINGTON (Reuters) - The head of a conservative faction": "The head of a conservative faction",
    "NEW YORK/LONDON (Reuters) - Stocks fell sharply": "Stocks fell sharply",
    "SAN JUAN, Puerto Rico (Reuters) -Power was cut": "Power was cut",
    "(In Dec. 19 story, corrects name) By Sharon Bernstein (Reuters) - Virginia Democrat won": "Virginia Democrat won",
    "(Reuters) - Oil rose on Tuesday": "Oil rose on Tuesday",
    "21st Century Wire says Ben Stein spoke on TV": "Ben Stein spoke on TV",
    # Must NOT strip when (Reuters) appears on a later line or mid-sentence after long prose:
    "First paragraph without dateline.\nSecond line mentions (Reuters) - inside text.": (
        "First paragraph without dateline. Second line mentions (Reuters) - inside text."
    ),
}
for _src, _exp in _reuters_tests.items():
    _res = clean_text(_src, strip_dateline=True)
    assert _res == _exp, f"Regex test failed:\n  input: {_src!r}\n  got:   {_res!r}\n  exp:   {_exp!r}"

_toy_docs = [
    "The Federal Reserve raised interest rates by 25 basis points on Wednesday.",
    "The Federal Reserve raised interest rates by 25 basis points on Wednesday!",
    "The Federal Reserve raised interest rates by 25 basis points on Wednesday, officials said.",
    "Completely unrelated sports story about the Champions League final in Madrid.",
]
_toy_cids, _toy_stats = cluster_near_duplicates_minhash(_toy_docs, jaccard_threshold=0.65, shingle_k=3, prefix_words=8)
assert _toy_cids[0] == _toy_cids[1] == _toy_cids[2] and _toy_cids[3] != _toy_cids[0], f"MinHash test failed: {_toy_cids}"
print("✔ Preprocessing, single-line Reuters dateline regex & MinHash LSH self-tests passed.")

# ## Cell 3 — Dataset Loaders (ISOT Aligned Views, FakeNewsNet, Polyglot English-Only, CoAID, TuringBench, LIAR)
# Every loader preserves rich metadata columns (`publisher`, `source_domain`, `source_split`, `language`, `content_type`, `view_role`) and applies explicit label auditing:
# 
# * **`load_isot_raw`**: Loads `Fake.csv` (`label=1`) and `True.csv` (`label=0`), preserves `subject` as `source_domain` (`isot_politicsNews`, `isot_News`, etc.) and infers `publisher` (`reuters` vs. `isot_fake_aggregator`), strips the single-line dateline from `body` before constructing `full_text = join_fields(title, body)`, and keeps a single shared `row_key` per article.
# * **`load_fakenewsnet`**: No official split is available; all available rows are used as external OOD evaluation. Maps `real=1 -> 0 (Real)` and `real=0 -> 1 (Fake)`, logs and drops any unknown labels, and retains `source_domain` (`today.com`, `yournewswire.com`, etc.; `www.` is stripped) and `publisher`.
# * **`load_polyglot` (Language-Confound Fix)**: Uses **strictly** the `English translated version` column (`language="en_from_<language>"`). The non-English `News headline` is **never** concatenated into `text`, ensuring `PolyglotFakeFacts` tests **publisher shift** (`Domain` retained in `source_domain` / `publisher`) rather than foreign-script language shift.
# * **`load_coaid`**: Loads all 4 CoAID releases (`05-01-2020` to `11-01-2020`), retains `content_type` (`article`, `post`, `claim`), and extracts `source_domain` / `publisher` from `news_url` / `fact_check_url`.
# * **`load_turingbench`**: Extracts the official `TT_gpt3/test.csv` for OOD evaluation by default (`train/valid` are used only if `OOD_OFFICIAL_TEST_ONLY=False`) via verified HTTP Range requests (`human -> 0`, `gpt3 -> 1`), retaining the generator name in `publisher` and the original split in `source_split`. Unknown labels are logged and dropped.
# * **`load_liar`**: Maps the 6 PolitiFact classes explicitly (`pants-fire`, `false`, `barely-true` $\rightarrow 1$; `half-true`, `mostly-true`, `true` $\rightarrow 0$), logs and drops any unmapped labels, and retains `speaker` + `party` in `publisher`, `party` in `source_domain`, `context` in `content_type`, and `<orig_split>:<6-way-label>` in `source_split`.


# ===== code cell 2 =====
# ============================================================================
# Cell 3 — Dataset Loaders Retaining Metadata & Eliminating Confounds
# ============================================================================

USER_AGENT = "Mozilla/5.0 (FactCheckRAG-Phase1-Unified/3.0)"
RETRYABLE_HTTP_STATUS = {408, 425, 429, 500, 502, 503, 504}
TRANSIENT_ERRORS = (urllib.error.URLError, http.client.HTTPException, ConnectionError, TimeoutError, OSError)


def _request(url: str, headers: Optional[dict] = None, method: str = "GET") -> urllib.request.Request:
    return urllib.request.Request(url, headers={"User-Agent": USER_AGENT, **(headers or {})}, method=method)


def with_retries(fn, *, what: str, retries: int = HTTP_RETRIES):
    """Execute `fn()` with exponential backoff on transient HTTP/network failures."""
    for attempt in range(1, retries + 1):
        try:
            return fn()
        except urllib.error.HTTPError as exc:
            if exc.code not in RETRYABLE_HTTP_STATUS or attempt == retries:
                raise
            reason = f"HTTP {exc.code}"
        except TRANSIENT_ERRORS as exc:
            if attempt == retries:
                raise
            reason = f"{type(exc).__name__}: {exc}"
        wait = min(2 ** attempt, 30)
        log.warning("  %s — attempt %d/%d failed (%s); retrying in %ds", what, attempt, retries, reason, wait)
        time.sleep(wait)


def http_get(url: str, *, headers: Optional[dict] = None, timeout: int = HTTP_TIMEOUT, method: str = "GET"):
    def _do():
        with urllib.request.urlopen(_request(url, headers, method), timeout=timeout) as resp:
            return resp.status, resp.headers, resp.read()
    return with_retries(_do, what=f"{method} {url}")


def http_get_json(url: str, **kwargs):
    return json.loads(http_get(url, **kwargs)[2].decode("utf-8"))


def http_range(url: str, start: int, end: int, *, timeout: int = HTTP_TIMEOUT) -> bytes:
    status, _, body = http_get(url, headers={"Range": f"bytes={start}-{end}"}, timeout=timeout)
    if status != 206 or len(body) != end - start + 1:
        raise IOError(f"Range not honored (status={status}, got {len(body)} B, expected {end - start + 1} B)")
    return body


def download_file(
    url: str,
    dest: Path,
    *,
    headers: Optional[dict] = None,
    timeout: int = HTTP_TIMEOUT,
    force: bool = False,
) -> Path:
    """Atomically stream `url` to `dest` with Content-Length verification and caching."""
    dest = Path(dest)
    if dest.exists() and dest.stat().st_size > 0 and not force:
        log.info("  cache hit   → %s (%s bytes)", dest.name, f"{dest.stat().st_size:,}")
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")

    def _do() -> int:
        written = 0
        with urllib.request.urlopen(_request(url, headers), timeout=timeout) as resp, open(tmp, "wb") as fh:
            expected = resp.headers.get("Content-Length")
            while chunk := resp.read(1 << 20):
                fh.write(chunk)
                written += len(chunk)
        if expected is not None and int(expected) != written:
            raise ConnectionError(f"Truncated download: {written:,}/{int(expected):,} bytes")
        return written

    log.info("  downloading %s", url)
    size = with_retries(_do, what=f"download {dest.name}")
    tmp.replace(dest)
    log.info("  saved       → %s (%s bytes)", dest.name, f"{size:,}")
    return dest


def require_columns(df: pd.DataFrame, required: Set[str], where: str) -> None:
    missing = set(required) - set(df.columns)
    if missing:
        raise KeyError(f"[{where}] missing required column(s) {sorted(missing)}; found {list(df.columns)}")


def pick_column(df: pd.DataFrame, candidates: Sequence[str], where: str, required: bool = True) -> Optional[str]:
    lookup = {str(c).strip().lower(): c for c in df.columns}
    for cand in candidates:
        if cand.strip().lower() in lookup:
            return lookup[cand.strip().lower()]
    if required:
        raise KeyError(f"[{where}] none of {list(candidates)} found; columns = {list(df.columns)}")
    return None


def read_excel_robust(path: Path) -> pd.DataFrame:
    """Read `.xlsx` via openpyxl with a pure-Python XML zip fallback."""
    try:
        return pd.read_excel(path, engine="openpyxl")
    except Exception as exc:
        log.warning("  read_excel failed on %s (%s) — using XML fallback parser", path.name, exc)
    import xml.etree.ElementTree as ET
    with zipfile.ZipFile(path) as zf:
        shared: List[str] = []
        if "xl/sharedStrings.xml" in zf.namelist():
            for si in ET.fromstring(zf.read("xl/sharedStrings.xml")):
                shared.append("".join(t.text or "" for t in si.iter() if t.tag.endswith("}t")))
        rows = []
        for row in ET.fromstring(zf.read("xl/worksheets/sheet1.xml")).iter():
            if not row.tag.endswith("}row"):
                continue
            cells = {}
            for c in row:
                if not c.tag.endswith("}c"):
                    continue
                col = 0
                for ch in "".join(filter(str.isalpha, c.attrib.get("r", "A"))):
                    col = col * 26 + ord(ch.upper()) - 64
                ctype = c.attrib.get("t", "")
                if ctype == "inlineStr":
                    val = "".join(t.text or "" for t in c.iter() if t.tag.endswith("}t"))
                else:
                    v = next((e.text for e in c if e.tag.endswith("}v")), None)
                    val = shared[int(v)] if (ctype == "s" and v is not None) else (v or "")
                cells[col - 1] = val
            if cells:
                rows.append(cells)
    if not rows:
        return pd.DataFrame()
    width = max(max(r) for r in rows) + 1
    header = [str(rows[0].get(i, f"col_{i}")).strip() for i in range(width)]
    return pd.DataFrame([[r.get(i, "") for i in range(width)] for r in rows[1:]], columns=header)


# ---------------------------------------------------------------------------
# 3.1 ISOT (Kaggle) — Aligned Article-Level Loader with Metadata
# ---------------------------------------------------------------------------
KAGGLE_ISOT_SLUG = "emineyetm/fake-news-detection-datasets"


def _find_isot_csvs(folder: Path) -> Tuple[Optional[Path], Optional[Path]]:
    found = {p.name.lower(): p for p in folder.rglob("*.csv")} if folder.exists() else {}
    return found.get("fake.csv"), found.get("true.csv")


def _download_isot(isot_dir: Path) -> None:
    zip_path = isot_dir / "isot.zip"
    token = os.environ.get("KAGGLE_API_TOKEN", "").strip()
    if not token:
        raise RuntimeError(
            "Cannot download ISOT: `KAGGLE_API_TOKEN` is not set. "
            "Configure it in os.environ or Google Colab Secrets and re-run Cell 1."
        )
    try:
        download_file(
            f"https://www.kaggle.com/api/v1/datasets/download/{KAGGLE_ISOT_SLUG}",
            zip_path,
            headers={"Authorization": f"Bearer {token}"},
            timeout=300,
        )
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(isot_dir)
        return
    except Exception as exc:
        zip_path.unlink(missing_ok=True)
        log.warning("  Kaggle REST download failed (%s) — trying kagglehub fallback", exc)
    import kagglehub
    src = Path(kagglehub.dataset_download(KAGGLE_ISOT_SLUG))
    for csv_path in src.rglob("*.csv"):
        shutil.copy2(csv_path, isot_dir / csv_path.name)


def load_isot_raw_articles(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """
    Load ISOT Fake.csv and True.csv into a single article-level DataFrame containing
    both `full_text` and `title_text` plus preserved metadata (`publisher`, `source_domain`,
    `source_split`, `language`, `content_type`).
    Clustering, conflict removal, and group splitting happen on this unified table in Cell 4
    so `isot_full` and `isot_title_only` are guaranteed 1:1 aligned.
    """
    log.info("▶ Loading ISOT (Kaggle) — In-Distribution articles")
    isot_dir = raw_dir / "isot"
    isot_dir.mkdir(parents=True, exist_ok=True)
    fake_csv, true_csv = _find_isot_csvs(isot_dir)
    if not (fake_csv and true_csv):
        _download_isot(isot_dir)
        fake_csv, true_csv = _find_isot_csvs(isot_dir)
    if not (fake_csv and true_csv):
        raise FileNotFoundError(f"ISOT Fake.csv / True.csv not found under {isot_dir}")

    parts: List[pd.DataFrame] = []
    for path, label, default_pub, src_file in (
        (fake_csv, LABEL_FAKE, "isot_fake_outlet", "Fake.csv"),
        (true_csv, LABEL_REAL, "reuters", "True.csv"),
    ):
        df = pd.read_csv(path, encoding="utf-8", on_bad_lines="skip")
        require_columns(df, {"title", "text"}, f"ISOT/{path.name}")
        subj = (
            df["subject"].fillna("unknown").astype(str).str.strip()
            if "subject" in df.columns
            else pd.Series(["unknown"] * len(df))
        )
        raw_body = df["text"].fillna("").astype(str)
        # Infer specific publisher before dateline stripping for metadata error analysis
        if label == LABEL_REAL:
            pub = np.where(raw_body.str.contains(r"\(\s*Reuters\s*\)", regex=True), "reuters", default_pub)
        else:
            pub = np.where(
                raw_body.str.contains(r"21st\s+Century\s+Wire", case=False, regex=True),
                "21st_century_wire",
                default_pub,
            )

        clean_titles = [clean_text(t, strip_dateline=False) for t in df["title"]]
        clean_bodies = [clean_text(b, strip_dateline=True) for b in raw_body]
        full_texts = [join_fields(t, b) for t, b in zip(clean_titles, clean_bodies)]

        parts.append(
            pd.DataFrame(
                {
                    "title_text": clean_titles,
                    "body_text": clean_bodies,
                    "full_text": full_texts,
                    "label": int(label),
                    "publisher": pub,
                    "source_domain": "isot_" + subj,
                    "source_split": src_file,
                    "language": "en",
                    "content_type": "news_article",
                }
            )
        )

    combined = pd.concat(parts, ignore_index=True)
    n_raw = len(combined)
    # Both title and body must meet minimum length so both views remain 1:1 valid
    valid_mask = (combined["title_text"].str.len() >= MIN_TEXT_CHARS) & (
        combined["body_text"].str.len() >= ISOT_MIN_BODY_CHARS
    )
    combined = combined[valid_mask].reset_index(drop=True)
    combined.attrs["raw_rows"] = int(n_raw)
    combined.attrs["invalid_or_empty"] = int(n_raw - len(combined))
    log.info("  [ISOT] %s raw rows → %s valid articles with both title & body", f"{n_raw:,}", f"{len(combined):,}")
    return combined


# ---------------------------------------------------------------------------
# 3.2 FakeNewsNet (Hugging Face) — OOD Short Headlines with Domain Metadata
# ---------------------------------------------------------------------------
FNN_CSV_URL = "https://huggingface.co/datasets/rickstello/FakeNewsNet/resolve/main/FakeNewsNet.csv"


def load_fakenewsnet(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    log.info("▶ Loading FakeNewsNet (HF) — OOD short headlines")
    raw = None
    if hf_datasets is not None:
        try:
            raw = hf_datasets.load_dataset("rickstello/FakeNewsNet", split="train").to_pandas()
        except Exception as exc:
            log.warning("  datasets.load_dataset failed (%s) — falling back to raw CSV", exc)
    if raw is None:
        raw = pd.read_csv(
            download_file(FNN_CSV_URL, raw_dir / "fakenewsnet" / "FakeNewsNet.csv"),
            encoding="utf-8",
            on_bad_lines="skip",
        )
    require_columns(raw, {"title", "real"}, "FakeNewsNet")

    # Explicit label auditing: `real` must be 0 or 1 (`1 -> Real (0)`, `0 -> Fake (1)`)
    real_num = pd.to_numeric(raw["real"], errors="coerce")
    valid_label_mask = real_num.isin([0, 1])
    n_unknown = int((~valid_label_mask).sum())
    if n_unknown > 0:
        log.warning("  [FakeNewsNet] Dropping %d rows with unknown/malformed `real` label", n_unknown)
    raw = raw[valid_label_mask].reset_index(drop=True)
    labels = (1 - real_num[valid_label_mask].astype(int)).to_numpy()

    domains = [
        extract_domain(d, default=extract_domain(u, default="fakenewsnet_unknown"))
        for d, u in zip(
            raw.get("source_domain", pd.Series([None] * len(raw))),
            raw.get("news_url", pd.Series([None] * len(raw))),
        )
    ]
    return pd.DataFrame(
        {
            "text": [clean_text(t) for t in raw["title"]],
            "label": labels,
            "source_dataset": "fakenewsnet",
            "split": "test",
            "view_role": "ood_eval",
            "publisher": domains,
            "source_domain": domains,
            "source_split": "external_full",
            "language": "en",
            "content_type": "headline",
        }
    )


# ---------------------------------------------------------------------------
# 3.3 PolyglotFakeFacts (Mendeley) — English-Only Text (No Language Confound)
# ---------------------------------------------------------------------------
MENDELEY_POLYGLOT_API = (
    "https://data.mendeley.com/public-api/datasets/8yfrm6z9dx/files?folder_id=root&version=1"
)
LOCAL_POLYGLOT_DIRS = [
    Path("/content/.data/polyglot"),
    Path("/content/data/polyglot"),
    Path("/content/polyglot"),
    Path.cwd() / ".data" / "polyglot",
    Path.cwd() / "data" / "polyglot",
    Path(".data/polyglot"),
    Path("./data/polyglot"),
]
POLYGLOT_RAR_CANDIDATES = [
    Path("/content/.data.rar"),
    Path("/content/data.rar"),
    Path("/content/data/.data.rar"),
    Path.cwd() / ".data.rar",
    Path.cwd() / "data.rar",
    Path.cwd() / "data" / ".data.rar",
    Path.home() / ".data.rar",
]


def _try_extract_polyglot_rar(raw_dir: Path) -> None:
    """Try to extract `.data.rar` into a locations searched by `_locate_or_download_polyglot`."""
    for folder in [*LOCAL_POLYGLOT_DIRS, raw_dir / "polyglot"]:
        if (folder / "Fake.xlsx").exists() and (folder / "Real.xlsx").exists():
            return
    rar_path = next((p for p in POLYGLOT_RAR_CANDIDATES if p.exists()), None)
    if rar_path is None:
        return
    dest = Path("/content") if IN_COLAB else rar_path.parent
    dest.mkdir(parents=True, exist_ok=True)
    try:
        import rarfile
        with rarfile.RarFile(rar_path) as rf:
            rf.extractall(path=dest)
        log.info("  extracted local Polyglot archive %s -> %s via rarfile", rar_path, dest)
        return
    except Exception as exc:
        log.warning("  rarfile extraction failed for %s: %s", rar_path, exc)
    for tool in ("unrar", "unrar-free", "7z", "7za", "bsdtar"):
        exe = shutil.which(tool)
        if not exe:
            continue
        try:
            if tool in {"unrar", "unrar-free"}:
                cmd = [exe, "x", "-o+", str(rar_path), str(dest)]
            elif tool in {"7z", "7za"}:
                cmd = [exe, "x", "-y", f"-o{dest}", str(rar_path)]
            else:
                cmd = [exe, "-xf", str(rar_path), "-C", str(dest)]
            subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            log.info("  extracted local Polyglot archive %s -> %s via %s", rar_path, dest, tool)
            return
        except Exception as exc:
            log.warning("  %s extraction failed for %s: %s", tool, rar_path, exc)
    log.warning(
        "  Could not extract %s automatically. Upload Fake.xlsx/Real.xlsx to %s, "
        "or run `!unrar x %s /content/` in Colab.",
        rar_path,
        raw_dir / "polyglot",
        rar_path,
    )


def _locate_or_download_polyglot(raw_dir: Path) -> Tuple[Path, Path]:
    cache = raw_dir / "polyglot"
    _try_extract_polyglot_rar(raw_dir)
    for folder in [*LOCAL_POLYGLOT_DIRS, cache]:
        if (folder / "Fake.xlsx").exists() and (folder / "Real.xlsx").exists():
            log.info("  using local files in %s", folder)
            return folder / "Fake.xlsx", folder / "Real.xlsx"
    log.info("  querying Mendeley public API")
    try:
        entries = http_get_json(MENDELEY_POLYGLOT_API)
    except Exception as exc:
        raise FileNotFoundError(
            "Polyglot files were not found locally and the Mendeley listing failed. "
            "Upload .data.rar to /content/.data.rar, extract it, or place Fake.xlsx and "
            "Real.xlsx under /content/.data/polyglot/."
        ) from exc
    urls = {
        e["filename"].lower(): e["content_details"]["download_url"]
        for e in entries
        if e.get("filename") and (e.get("content_details") or {}).get("download_url")
    }
    missing = {"fake.xlsx", "real.xlsx"} - urls.keys()
    if missing:
        raise FileNotFoundError(f"Mendeley listing lacks {sorted(missing)}; available: {sorted(urls)}")
    return (
        download_file(urls["fake.xlsx"], cache / "Fake.xlsx", timeout=300),
        download_file(urls["real.xlsx"], cache / "Real.xlsx", timeout=300),
    )


def load_polyglot(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """
    Load PolyglotFakeFacts using ONLY the `English translated version` column.
    CRITICAL FIX: Does NOT concatenate the non-English `News headline` (which is in
    Arabic, Russian, Bulgarian, etc.), eliminating the language shift confound so this
    benchmark strictly measures unseen publisher shift.
    """
    log.info("▶ Loading PolyglotFakeFacts (Mendeley) — OOD English-translated articles only")
    fake_xlsx, real_xlsx = _locate_or_download_polyglot(raw_dir)
    frames: List[pd.DataFrame] = []

    for path, file_label, expected_strs in (
        (fake_xlsx, LABEL_FAKE, {"fake", "false", "1"}),
        (real_xlsx, LABEL_REAL, {"real", "true", "0"}),
    ):
        df = read_excel_robust(path)
        where = f"Polyglot/{path.name}"
        en_col = pick_column(
            df,
            [
                "English translated version",
                "english translated version",
                "English-translated text",
                "English translated text",
                "translated text",
            ],
            where,
        )
        lang_col = pick_column(df, ["Language", "language"], where, required=False)
        dom_col = pick_column(df, ["Domain", "domain"], where, required=False)
        url_col = pick_column(df, ["URL", "url"], where, required=False)
        lab_col = pick_column(df, ["Label", "label"], where, required=False)

        # Audit row-level label column if present
        if lab_col is not None:
            obs = df[lab_col].fillna("").astype(str).str.strip().str.lower()
            bad_mask = (obs != "") & (~obs.isin(expected_strs))
            if int(bad_mask.sum()) > 0:
                log.warning(
                    "  [%s] Dropping %d rows with unexpected Label value: %s",
                    where,
                    int(bad_mask.sum()),
                    obs[bad_mask].value_counts().to_dict(),
                )
                df = df[~bad_mask].reset_index(drop=True)

        domains = [
            extract_domain(
                df[dom_col].iloc[i] if dom_col else None,
                default=extract_domain(df[url_col].iloc[i] if url_col else None, default="polyglot_unknown"),
            )
            for i in range(len(df))
        ]
        orig_langs = (
            df[lang_col].fillna("unknown").astype(str).str.strip().str.lower().tolist()
            if lang_col
            else ["unknown"] * len(df)
        )
        # Strictly English translated text only (no untranslated foreign headline!)
        en_texts = [clean_text(x) for x in df[en_col]]

        frames.append(
            pd.DataFrame(
                {
                    "text": en_texts,
                    "label": int(file_label),
                    "source_dataset": "polyglot_fake_facts",
                    "split": "test",
                    "view_role": "ood_eval",
                    "publisher": domains,
                    "source_domain": domains,
                    "source_split": [f"{path.stem.lower()}_orig_{lg}" for lg in orig_langs],
                    "language": ["en_from_" + lg for lg in orig_langs],
                    "content_type": "translated_article",
                }
            )
        )

    return pd.concat(frames, ignore_index=True)


# ---------------------------------------------------------------------------
# 3.4 CoAID (GitHub Raw CSVs) — OOD Healthcare / COVID-19 Domain Shift
# ---------------------------------------------------------------------------
COAID_BASE = "https://raw.githubusercontent.com/cuilimeng/CoAID/master"
COAID_RELEASES = ("05-01-2020", "07-01-2020", "09-01-2020", "11-01-2020")
COAID_FILES = (
    ("NewsFakeCOVID-19.csv", LABEL_FAKE, "news"),
    ("NewsRealCOVID-19.csv", LABEL_REAL, "news"),
    ("ClaimFakeCOVID-19.csv", LABEL_FAKE, "claim"),
    ("ClaimRealCOVID-19.csv", LABEL_REAL, "claim"),
)
COAID_TEXT_COLS = ("title", "newstitle", "content", "abstract")
COAID_JUNK = ("not the page you", "page not found", "access denied", "enable javascript")


def _coaid_field(value) -> str:
    text = clean_text(value, fix_mojibake=True).strip("\"' ")
    return "" if any(j in text.lower() for j in COAID_JUNK) else text


def load_coaid(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    log.info("▶ Loading CoAID (GitHub) — OOD healthcare/COVID-19")
    cache = raw_dir / "coaid"
    frames: List[pd.DataFrame] = []
    for release in COAID_RELEASES:
        for fname, label, default_ctype in COAID_FILES:
            try:
                path = download_file(f"{COAID_BASE}/{release}/{fname}", cache / f"{release}_{fname}")
            except urllib.error.HTTPError as exc:
                if exc.code == 404:
                    log.info("  %s/%s not present in upstream release — skipped", release, fname)
                    continue
                raise
            df = pd.read_csv(path, encoding="utf-8", encoding_errors="replace", on_bad_lines="skip")
            cols = [c for c in COAID_TEXT_COLS if c in df.columns]
            if not cols:
                continue
            fields = [[_coaid_field(v) for v in df[c]] for c in cols]
            texts = [join_fields(*vals) for vals in zip(*fields)]

            domains = [
                extract_domain(
                    df["news_url"].iloc[i] if "news_url" in df.columns else None,
                    default=extract_domain(
                        df["fact_check_url"].iloc[i] if "fact_check_url" in df.columns else None,
                        default="coaid_unknown",
                    ),
                )
                for i in range(len(df))
            ]
            ctypes = (
                df["type"].fillna(default_ctype).astype(str).str.strip().str.lower().tolist()
                if "type" in df.columns
                else [default_ctype] * len(df)
            )
            frames.append(
                pd.DataFrame(
                    {
                        "text": texts,
                        "label": int(label),
                        "source_dataset": "coaid",
                        "split": "test",
                        "view_role": "ood_eval",
                        "publisher": domains,
                        "source_domain": domains,
                        "source_split": f"{release}/{fname}",
                        "language": "en",
                        "content_type": ctypes,
                    }
                )
            )
    if not frames:
        raise RuntimeError("CoAID: no CSV files could be loaded")
    return pd.concat(frames, ignore_index=True)


# ---------------------------------------------------------------------------
# 3.5 TuringBench (HF Hub ZIP via HTTP Range) — OOD Machine-Generated Text
# ---------------------------------------------------------------------------
TURINGBENCH_ZIP_URL = "https://huggingface.co/datasets/turingbench/TuringBench/resolve/main/TuringBench.zip"
TB_SPLITS = ("train", "valid", "test")
TB_EVAL_SPLITS = ("test",) if OOD_OFFICIAL_TEST_ONLY else TB_SPLITS


def _remote_zip_index(url: str) -> Dict[str, tuple]:
    _, headers, _ = http_get(url, method="HEAD")
    total = int(headers["Content-Length"])
    tail_len = min(total, 1 << 17)
    tail = http_range(url, total - tail_len, total - 1)
    eocd = tail.rfind(b"PK\x05\x06")
    if eocd < 0:
        raise ValueError("ZIP EOCD signature not found")
    cd_size, cd_offset = struct.unpack("<II", tail[eocd + 12 : eocd + 20])
    rel = cd_offset - (total - tail_len)
    cd = tail[rel : rel + cd_size] if rel >= 0 else http_range(url, cd_offset, cd_offset + cd_size - 1)
    index, pos = {}, 0
    while pos + 46 <= len(cd) and cd[pos : pos + 4] == b"PK\x01\x02":
        method, = struct.unpack("<H", cd[pos + 10 : pos + 12])
        crc, comp_size, uncomp_size = struct.unpack("<III", cd[pos + 16 : pos + 28])
        name_len, extra_len, comment_len = struct.unpack("<HHH", cd[pos + 28 : pos + 34])
        local_offset, = struct.unpack("<I", cd[pos + 42 : pos + 46])
        name = cd[pos + 46 : pos + 46 + name_len].decode("utf-8", "replace")
        index[name] = (method, comp_size, uncomp_size, crc, local_offset)
        pos += 46 + name_len + extra_len + comment_len
    return index


def _remote_zip_member(url: str, entry: tuple) -> bytes:
    method, comp_size, uncomp_size, crc, offset = entry
    local = http_range(url, offset, offset + 29)
    name_len, extra_len = struct.unpack("<HH", local[26:30])
    start = offset + 30 + name_len + extra_len
    payload = http_range(url, start, start + comp_size - 1, timeout=180)
    data = zlib.decompress(payload, -zlib.MAX_WBITS) if method == 8 else payload
    if len(data) != uncomp_size or zlib.crc32(data) != crc:
        raise ValueError("TuringBench ZIP member CRC/size mismatch")
    return data


def load_turingbench(raw_dir: Path = RAW_DIR, subset: str = TURINGBENCH_SUBSET) -> pd.DataFrame:
    log.info("▶ Loading TuringBench/%s (HF Hub) — OOD machine-generated text", subset)
    cache = raw_dir / "turingbench" / subset
    cache.mkdir(parents=True, exist_ok=True)
    csvs = {s: cache / f"{s}.csv" for s in TB_EVAL_SPLITS}

    if not all(p.exists() and p.stat().st_size > 0 for p in csvs.values()):
        try:
            index = _remote_zip_index(TURINGBENCH_ZIP_URL)
            for s, dest in csvs.items():
                member = f"TuringBench/{subset}/{s}.csv"
                data = _remote_zip_member(TURINGBENCH_ZIP_URL, index[member])
                dest.write_bytes(data)
                log.info("  extracted %s (%s bytes) via HTTP Range", member, f"{len(data):,}")
        except Exception as exc:
            log.warning("  HTTP Range extraction failed (%s) — downloading full TuringBench.zip", exc)
            zip_path = download_file(TURINGBENCH_ZIP_URL, raw_dir / "turingbench" / "TuringBench.zip", timeout=600)
            with zipfile.ZipFile(zip_path) as zf:
                for s, dest in csvs.items():
                    dest.write_bytes(zf.read(f"TuringBench/{subset}/{s}.csv"))

    frames: List[pd.DataFrame] = []
    for s_name, csv_path in csvs.items():
        df = pd.read_csv(csv_path, encoding="utf-8", on_bad_lines="skip")
        text_col = pick_column(df, ["Generation", "text"], f"TuringBench/{s_name}")
        label_col = pick_column(df, ["label"], f"TuringBench/{s_name}")
        raw_labels = df[label_col].fillna("").astype(str).str.strip().str.lower()
        valid_mask = raw_labels != ""
        n_dropped = int((~valid_mask).sum())
        if n_dropped > 0:
            log.warning("  [TuringBench/%s] Dropping %d rows with empty label", s_name, n_dropped)
        df = df[valid_mask].reset_index(drop=True)
        raw_labels = raw_labels[valid_mask].reset_index(drop=True)

        allowed_labels = set(TURINGBENCH_ALLOWED_LABELS)
        unknown_mask = ~raw_labels.isin(allowed_labels)
        n_unknown = int(unknown_mask.sum())
        if n_unknown > 0:
            log.warning(
                "  [TuringBench/%s] Dropping %d rows with unknown labels: %s",
                s_name,
                n_unknown,
                raw_labels[unknown_mask].value_counts().to_dict(),
            )
        df = df[~unknown_mask].reset_index(drop=True)
        raw_labels = raw_labels[~unknown_mask].reset_index(drop=True)

        binary_labels = np.where(raw_labels == "human", LABEL_REAL, LABEL_FAKE)
        frames.append(
            pd.DataFrame(
                {
                    "text": [clean_text(t) for t in df[text_col]],
                    "label": binary_labels,
                    "source_dataset": "turingbench",
                    "split": "test",
                    "view_role": "ood_eval",
                    "publisher": raw_labels.tolist(),  # 'human' vs 'gpt3'
                    "source_domain": [f"turingbench_{lbl}" for lbl in raw_labels],
                    "source_split": s_name,
                    "language": "en",
                    "content_type": [
                        "human_news" if lbl == "human" else "machine_generated_news" for lbl in raw_labels
                    ],
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


# ---------------------------------------------------------------------------
# 3.6 LIAR (GitHub Raw TSVs) — Explicit 6-Class Mapping & Speaker Metadata
# ---------------------------------------------------------------------------
LIAR_BASE = "https://raw.githubusercontent.com/tfs4/liar_dataset/master"
LIAR_COLUMNS = [
    "statement_id", "label_raw", "statement", "subjects", "speaker", "speaker_job", "state_info",
    "party", "barely_true_ct", "false_ct", "half_true_ct", "mostly_true_ct", "pants_fire_ct", "context",
]
# Standard Wang (2017) binary convention:
#   Fake (1): pants-fire, false, barely-true
#   Real (0): half-true, mostly-true, true
LIAR_BINARY_MAP: Dict[str, int] = {
    "pants-fire": LABEL_FAKE,
    "false": LABEL_FAKE,
    "barely-true": LABEL_FAKE,
    "half-true": LABEL_REAL,
    "mostly-true": LABEL_REAL,
    "true": LABEL_REAL,
}


LIAR_SPLITS = ("test.tsv",) if OOD_OFFICIAL_TEST_ONLY else ("train.tsv", "valid.tsv", "test.tsv")


def load_liar(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    log.info("▶ Loading LIAR (GitHub) — OOD short political claims (half-true -> Real=0)")
    frames: List[pd.DataFrame] = []
    for split_file in LIAR_SPLITS:
        orig_split = split_file.replace(".tsv", "")
        path = download_file(f"{LIAR_BASE}/{split_file}", raw_dir / "liar" / split_file)
        df = pd.read_csv(
            path,
            sep="\t",
            header=None,
            names=LIAR_COLUMNS,
            quoting=csv.QUOTE_NONE,
            encoding="utf-8",
            on_bad_lines="skip",
            dtype=str,
        )
        raw_labels = df["label_raw"].fillna("").astype(str).str.strip().str.lower()
        known_mask = raw_labels.isin(LIAR_BINARY_MAP.keys())
        n_unknown = int((~known_mask).sum())
        if n_unknown > 0:
            bad_vals = raw_labels[~known_mask].value_counts().to_dict()
            log.warning("  [LIAR/%s] Dropping %d rows with unknown labels: %s", split_file, n_unknown, bad_vals)
        df = df[known_mask].reset_index(drop=True)
        raw_labels = raw_labels[known_mask].reset_index(drop=True)

        speakers = df["speaker"].fillna("unknown_speaker").astype(str).str.strip()
        parties = df["party"].fillna("unknown_party").astype(str).str.strip()
        contexts = df["context"].fillna("unknown_context").astype(str).str.strip()

        frames.append(
            pd.DataFrame(
                {
                    "text": [clean_text(s) for s in df["statement"]],
                    "label": raw_labels.map(LIAR_BINARY_MAP).astype(int).to_numpy(),
                    "source_dataset": "liar",
                    "split": "test",
                    "view_role": "ood_eval",
                    "publisher": (speakers + " (" + parties + ")").tolist(),
                    "source_domain": parties.tolist(),
                    "source_split": [f"{orig_split}:{lbl}" for lbl in raw_labels],
                    "language": "en",
                    "content_type": ("claim_in_" + contexts.str.slice(0, 32)).tolist(),
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


OOD_LOADER_REGISTRY: Dict[str, Callable[[Path], pd.DataFrame]] = {
    "fakenewsnet": load_fakenewsnet,
    "polyglot_fake_facts": load_polyglot,
    "coaid": load_coaid,
    "turingbench": load_turingbench,
    "liar": load_liar,
}
print("✔ All Phase 1 dataset loaders defined (with full metadata retention and English-only Polyglot).")

# ## Cell 4 — Near-Duplicate Clustering, Group-Aware Splitting, 1:1 View Alignment & Parquet Export
# This cell fixes all three data-leakage and double-counting bugs:
# 1. **Near-Duplicate Clustering Before Splitting (`prepare_isot_aligned_views`):**
#    * Runs `cluster_near_duplicates_minhash` over all ISOT articles (using both `full_text` and `title_text` keys).
#    * Drops **any cluster that contains conflicting labels** (`Fake` and `Real` in the same cluster), then keeps a single canonical representative per near-duplicate cluster so syndicated wire copies cannot inflate test accuracy.
#    * Assigns `train` / `val` / `test` (`80 / 10 / 10`) **by `cluster_id`** using `StratifiedGroupKFold`, guaranteeing **zero cluster overlap** across splits.
# 2. **Article-Level Cross-Dataset Leakage Removal & Strict 1:1 View Alignment:**
#    * If an OOD test item exactly matches an ISOT training text/title, it is removed. A MinHash near-duplicate index over ISOT training full texts and titles is also used to remove cross-dataset near-duplicates.
#    * Both `isot_full` and `isot_title_only` are projected from the **exact same article table** (`row_key`), and `assert_isot_1to1_alignment` verifies identical row counts, article IDs, labels, splits, clusters, and publishers before and after cleaning.
# 3. **Preventing ISOT Double-Counting:**
#    * `phase1_isot_full.parquet` (`view_role="primary_full"`) and `phase1_isot_title_only.parquet` (`view_role="control_title"`) are exported separately.
#    * `phase1_unified_all.parquet` includes **only primary datasets** (`isot_full` + the 5 OOD datasets), so ISOT articles are never double-counted in corpus statistics.


# ===== code cell 3 =====
# ============================================================================
# Cell 4 — Group-Aware Splitting, Leakage Assertions & Parquet Export
# ============================================================================


def sha256_file(path: Path) -> str:
    """Return the SHA256 of a file for cache-integrity checks."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def assign_group_stratified_splits(
    df: pd.DataFrame,
    group_col: str = "cluster_id",
    label_col: str = "label",
    ratios: Tuple[float, float, float] = ISOT_SPLIT_RATIOS,
    seed: int = SEED,
) -> pd.DataFrame:
    """
    Partition `df` into `train` / `val` / `test` splits (~80/10/10) stratified by `label_col`
    while keeping all members of each `group_col` (`cluster_id`) in the same split.
    Uses a 10-fold `StratifiedGroupKFold`:
      • Fold 0 -> `test` (~10%)
      • Fold 1 -> `val`  (~10%)
      • Folds 2..9 -> `train` (~80%)
    """
    assert abs(sum(ratios) - 1.0) < 1e-6, f"Split ratios must sum to 1.0, got {ratios}"
    sgkf = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=seed)
    groups = df[group_col].to_numpy()
    labels = df[label_col].to_numpy()

    splits = np.full(len(df), "train", dtype=object)
    for fold_idx, (_, holdout_idx) in enumerate(sgkf.split(df, labels, groups)):
        if fold_idx == 0:
            splits[holdout_idx] = "test"
        elif fold_idx == 1:
            splits[holdout_idx] = "val"

    out = df.copy()
    out["split"] = splits

    # Hard assertion: zero cluster overlap across train, val, and test
    train_c = set(out.loc[out["split"] == "train", group_col])
    val_c   = set(out.loc[out["split"] == "val", group_col])
    test_c  = set(out.loc[out["split"] == "test", group_col])
    assert not (train_c & val_c), "Group leak between train and val!"
    assert not (train_c & test_c), "Group leak between train and test!"
    assert not (val_c & test_c), "Group leak between val and test!"
    return out


def assert_isot_1to1_alignment(isot_full: pd.DataFrame, isot_title: pd.DataFrame, stage: str = "") -> None:
    """
    Strictly assert 1:1 row alignment between `isot_full` and `isot_title_only`
    by article key, label, split, cluster_id, and publisher.
    """
    if len(isot_full) != len(isot_title):
        raise AssertionError(
            f"[ISOT Alignment Error @ {stage}] Row count mismatch: "
            f"isot_full={len(isot_full):,} vs isot_title_only={len(isot_title):,}"
        )
    full_suffix = isot_full["id"].str.rsplit("_", n=1).str[-1].reset_index(drop=True)
    title_suffix = isot_title["id"].str.rsplit("_", n=1).str[-1].reset_index(drop=True)
    if not full_suffix.equals(title_suffix):
        raise AssertionError(f"[ISOT Alignment Error @ {stage}] Article ID suffixes are not 1:1 aligned!")

    for col in ["label", "split", "cluster_id", "publisher", "source_domain"]:
        if not isot_full[col].reset_index(drop=True).equals(isot_title[col].reset_index(drop=True)):
            raise AssertionError(f"[ISOT Alignment Error @ {stage}] Column `{col}` is not 1:1 aligned!")


def prepare_isot_aligned_views(raw_isot: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, int]]:
    """
    1. Cluster near-duplicate ISOT articles via MinHash LSH over `full_text` + `title_text`.
    2. Drop all articles belonging to any label-conflicting cluster.
    3. Deduplicate to 1 canonical article per near-duplicate cluster so rewritten wire stories
       cannot leak across splits or inflate test metrics.
    4. Assign group-stratified splits (`train` / `val` / `test`) on the shared article table.
    5. Project `isot_full` and `isot_title_only` from the same `row_key` and verify 1:1 alignment.
    """
    n_input = len(raw_isot)
    n_raw = int(raw_isot.attrs.get("raw_rows", n_input))
    n_invalid = int(raw_isot.attrs.get("invalid_or_empty", 0))
    log.info("  [ISOT] Running MinHash LSH near-duplicate clustering on %s articles...", f"{n_input:,}")
    cids, c_summary = cluster_near_duplicates_minhash(
        raw_isot["full_text"].tolist(),
        extra_keys=raw_isot["title_text"].tolist(),
        num_perm=64,
        jaccard_threshold=0.80,
        shingle_k=4,
        prefix_words=18,
        id_prefix="isot",
    )
    df = raw_isot.copy()
    df["cluster_id"] = cids

    # Drop any cluster with conflicting Fake/Real labels
    label_nunique = df.groupby("cluster_id")["label"].transform("nunique")
    conflict_mask = label_nunique > 1
    n_conflict = int(conflict_mask.sum())
    df = df[~conflict_mask].copy()

    # Keep 1 canonical article per near-duplicate cluster (longest body text first)
    df["_body_len"] = df["body_text"].str.len()
    df = df.sort_values("_body_len", ascending=False)
    n_before_dedup = len(df)
    df = df.drop_duplicates(subset=["cluster_id"], keep="first").sort_index().reset_index(drop=True)
    n_near_dups_dropped = n_before_dedup - len(df)

    # Assign deterministic shared `row_key` and group-stratified splits
    df["row_key"] = np.arange(len(df))
    df = assign_group_stratified_splits(df, group_col="cluster_id", label_col="label")

    isot_full = pd.DataFrame(
        {
            "id": [f"isot_full_{k:06d}" for k in df["row_key"]],
            "text": df["full_text"].to_numpy(),
            "label": df["label"].astype("int64").to_numpy(),
            "source_dataset": "isot_full",
            "split": df["split"].to_numpy(),
            "cluster_id": df["cluster_id"].to_numpy(),
            "view_role": "primary_full",
            "publisher": df["publisher"].to_numpy(),
            "source_domain": df["source_domain"].to_numpy(),
            "source_split": df["source_split"].to_numpy(),
            "language": df["language"].to_numpy(),
            "content_type": df["content_type"].to_numpy(),
        }
    )[CANONICAL_COLUMNS]

    isot_title = pd.DataFrame(
        {
            "id": [f"isot_title_only_{k:06d}" for k in df["row_key"]],
            "text": df["title_text"].to_numpy(),
            "label": df["label"].astype("int64").to_numpy(),
            "source_dataset": "isot_title_only",
            "split": df["split"].to_numpy(),
            "cluster_id": df["cluster_id"].to_numpy(),
            "view_role": "control_title",
            "publisher": df["publisher"].to_numpy(),
            "source_domain": df["source_domain"].to_numpy(),
            "source_split": df["source_split"].to_numpy(),
            "language": df["language"].to_numpy(),
            "content_type": "headline",
        }
    )[CANONICAL_COLUMNS]

    assert_isot_1to1_alignment(isot_full, isot_title, stage="post_isot_clustering")

    stats = {
        "raw_rows": n_raw,
        "invalid_or_empty": n_invalid,
        "label_conflicts": n_conflict,
        "near_duplicates_dropped": n_near_dups_dropped,
        "multi_doc_clusters": c_summary["multi_doc_clusters"],
        "train_overlap_removed": 0,
        "near_duplicate_train_leak_removed": 0,
        "final_rows": len(df),
    }
    log.info(
        "  [ISOT] %s valid → %s label-conflict rows dropped → %s near-duplicates dropped → %s unique clusters",
        f"{n_input:,}",
        f"{n_conflict:,}",
        f"{n_near_dups_dropped:,}",
        f"{len(df):,}",
    )
    return isot_full, isot_title, stats


def finalize_ood_dataset(
    raw_df: pd.DataFrame,
    source_name: str,
    train_fingerprints: Set[str],
    train_near_dup_index: Optional[NearDuplicateLeakageIndex] = None,
) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """
    Clean, cluster near-duplicates, drop label-conflicting clusters, remove any row
    that overlaps with the training set (`train_fingerprints`), and enforce `CANONICAL_COLUMNS`.
    """
    n_raw = len(raw_df)
    df = raw_df.copy()
    df["text"] = df["text"].fillna("").astype(str).map(normalize_whitespace)
    df["label"] = pd.to_numeric(df["label"], errors="coerce")

    valid_mask = (df["text"].str.len() >= MIN_TEXT_CHARS) & df["label"].isin([LABEL_REAL, LABEL_FAKE])
    n_invalid = int((~valid_mask).sum())
    df = df[valid_mask].reset_index(drop=True)
    df["label"] = df["label"].astype("int64")

    cids, c_summary = cluster_near_duplicates_minhash(
        df["text"].tolist(),
        num_perm=64,
        jaccard_threshold=0.85,
        shingle_k=4,
        prefix_words=18,
        id_prefix=source_name,
    )
    df["cluster_id"] = cids

    # Drop label-conflicting clusters
    conflict_mask = df.groupby("cluster_id")["label"].transform("nunique") > 1
    n_conflict = int(conflict_mask.sum())
    df = df[~conflict_mask].copy()

    # Keep 1 canonical document per cluster
    n_pre_dedup = len(df)
    df = df.drop_duplicates(subset=["cluster_id"], keep="first").reset_index(drop=True)
    n_near_dups = n_pre_dedup - len(df)

    # Remove any OOD test row whose normalized text key matches an ISOT training article or title
    df["_key"] = df["text"].map(dedup_key)
    leak_mask = df["_key"].isin(train_fingerprints)
    n_leak = int(leak_mask.sum())
    df = df[~leak_mask].drop(columns=["_key"]).reset_index(drop=True)

    # Remove cross-dataset near-duplicates against ISOT training full texts and titles
    n_near_dup_leak = 0
    if train_near_dup_index is not None and len(df):
        matches = train_near_dup_index.find_matches(df["text"].tolist())
        near_dup_mask = np.array([bool(m) for m in matches], dtype=bool)
        n_near_dup_leak = int(near_dup_mask.sum())
        df = df[~near_dup_mask].reset_index(drop=True)

    df["id"] = [f"{source_name}_{i:06d}" for i in range(len(df))]
    df["source_dataset"] = source_name
    df["split"] = "test"
    df["view_role"] = "ood_eval"

    for meta_col, default_val in [
        ("publisher", "unknown"),
        ("source_domain", "unknown"),
        ("source_split", "test"),
        ("language", "en"),
        ("content_type", "article"),
    ]:
        if meta_col not in df.columns:
            df[meta_col] = default_val
        df[meta_col] = df[meta_col].fillna(default_val).astype(str)

    stats = {
        "raw_rows": n_raw,
        "invalid_or_empty": n_invalid,
        "label_conflicts": n_conflict,
        "near_duplicates_dropped": n_near_dups,
        "multi_doc_clusters": c_summary["multi_doc_clusters"],
        "train_overlap_removed": n_leak,
        "near_duplicate_train_leak_removed": n_near_dup_leak,
        "final_rows": len(df),
    }
    return df[CANONICAL_COLUMNS], stats



def assert_no_cross_dataset_near_duplicate_leakage(
    index: NearDuplicateLeakageIndex,
    datasets: Dict[str, pd.DataFrame],
) -> None:
    """Fail if any OOD row still matches an ISOT training near-duplicate."""
    remaining: Dict[str, int] = {}
    for name, df in datasets.items():
        if name.startswith("isot"):
            continue
        matches = index.find_matches(df["text"].tolist())
        n = int(sum(bool(m) for m in matches))
        if n:
            remaining[name] = n
    if remaining:
        raise AssertionError(f"Cross-dataset near-duplicate leakage remains: {remaining}")


def build_and_export_phase1_datasets(
    force_rebuild: bool = False,
) -> Tuple[Dict[str, pd.DataFrame], pd.DataFrame, Dict[str, dict]]:
    """Run loaders, near-dedup, group-split, verify zero leakage, and export versioned Parquets."""
    t0 = time.perf_counter()
    all_names = ["isot_full", "isot_title_only", *OOD_LOADER_REGISTRY.keys()]
    manifest_path = DATA_DIR / "phase1_manifest.json"
    unified_path = DATA_DIR / "phase1_unified_all.parquet"
    expected_files = [DATA_DIR / f"phase1_{n}.parquet" for n in all_names] + [unified_path]

    cache_valid = not force_rebuild and manifest_path.exists() and all(p.exists() for p in expected_files)
    manifest: Dict[str, object] = {}
    if cache_valid:
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            cache_valid = (
                manifest.get("pipeline_version") == PIPELINE_VERSION
                and manifest.get("config_hash") == CONFIG_HASH
                and manifest.get("schema") == CANONICAL_COLUMNS
                and manifest.get("isot_double_counted_in_unified") is False
                and isinstance(manifest.get("cleaning_stats"), dict)
            )
            if cache_valid:
                expected_hashes = manifest.get("file_sha256", {})
                for p in expected_files:
                    if expected_hashes.get(p.name) != sha256_file(p):
                        log.warning("Cache checksum mismatch for %s; rebuilding.", p.name)
                        cache_valid = False
                        break
        except Exception as exc:
            log.warning("Could not validate cached Phase 1 manifest (%s); rebuilding.", exc)
            cache_valid = False

    if cache_valid:
        datasets = {n: pd.read_parquet(DATA_DIR / f"phase1_{n}.parquet") for n in all_names}
        unified_primary = pd.read_parquet(unified_path)
        assert_isot_1to1_alignment(datasets["isot_full"], datasets["isot_title_only"], stage="cached_parquet")
        if (unified_primary["view_role"] == "control_title").any():
            raise AssertionError("Cached unified table contains title-control rows!")
        if not unified_primary["id"].is_unique:
            raise AssertionError("Cached unified table contains duplicate IDs!")
        log.info(
            "✔ Loaded verified Phase 1 Parquet datasets from %s in %.1fs "
            "(set force_rebuild=True to re-run raw loaders)",
            DATA_DIR,
            time.perf_counter() - t0,
        )
        return datasets, unified_primary, manifest["cleaning_stats"]

    raw_isot = load_isot_raw_articles(RAW_DIR)
    isot_full, isot_title, isot_stats = prepare_isot_aligned_views(raw_isot)

    train_mask = isot_full["split"] == "train"
    train_fingerprints: Set[str] = set(isot_full.loc[train_mask, "text"].map(dedup_key)) | set(
        isot_title.loc[train_mask, "text"].map(dedup_key)
    )

    # Cross-dataset near-duplicate index built ONLY from ISOT training full texts and titles.
    train_near_dup_index = NearDuplicateLeakageIndex(
        threshold=CROSS_DATASET_NEAR_DUP_THRESHOLD,
        num_perm=64,
        shingle_k=4,
        max_tokens=240,
    )
    train_near_dup_index.add_texts(isot_full.loc[train_mask, "text"].tolist(), kind="full")
    train_near_dup_index.add_texts(isot_title.loc[train_mask, "text"].tolist(), kind="title")

    datasets: Dict[str, pd.DataFrame] = {
        "isot_full": isot_full,
        "isot_title_only": isot_title,
    }
    clean_stats: Dict[str, dict] = {
        "isot_full": isot_stats.copy(),
        "isot_title_only": isot_stats.copy(),
    }

    total_cross_near_dups = 0
    for ood_name, loader_fn in OOD_LOADER_REGISTRY.items():
        raw_ood = loader_fn(RAW_DIR)
        clean_ood, st = finalize_ood_dataset(
            raw_ood,
            ood_name,
            train_fingerprints,
            train_near_dup_index,
        )
        total_cross_near_dups += int(st.get("near_duplicate_train_leak_removed", 0))
        datasets[ood_name] = clean_ood
        clean_stats[ood_name] = st
        log.info(
            "  [%s] %s raw → %s clean OOD test rows (conflicts=%d, near_dups=%d, exact_train_leak=%d, near_dup_train_leak=%d)",
            ood_name,
            f"{st['raw_rows']:,}",
            f"{st['final_rows']:,}",
            st["label_conflicts"],
            st["near_duplicates_dropped"],
            st["train_overlap_removed"],
            st["near_duplicate_train_leak_removed"],
        )

    assert_isot_1to1_alignment(datasets["isot_full"], datasets["isot_title_only"], stage="final_export")
    assert_no_cross_dataset_near_duplicate_leakage(train_near_dup_index, datasets)

    primary_frames = [d for name, d in datasets.items() if name != "isot_title_only"]
    unified_primary = pd.concat(primary_frames, ignore_index=True)
    assert unified_primary["id"].is_unique, "Duplicate IDs detected in unified primary table!"
    assert not (unified_primary["view_role"] == "control_title").any(), "Title-control rows leaked into unified table!"

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for name, d in datasets.items():
        d.to_parquet(DATA_DIR / f"phase1_{name}.parquet", index=False)
    unified_primary.to_parquet(unified_path, index=False)

    file_sha256 = {p.name: sha256_file(p) for p in expected_files}
    row_counts = {name: int(len(d)) for name, d in datasets.items()}
    label_counts = {
        name: {str(int(k)): int(v) for k, v in d["label"].value_counts().sort_index().items()}
        for name, d in datasets.items()
    }
    split_counts = {
        name: {str(k): int(v) for k, v in d["split"].value_counts().items()}
        for name, d in datasets.items()
    }

    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "pipeline_version": PIPELINE_VERSION,
        "config_hash": CONFIG_HASH,
        "seed": SEED,
        "schema": CANONICAL_COLUMNS,
        "isot_double_counted_in_unified": False,
        "unified_primary_rows": int(len(unified_primary)),
        "source_split_policy": (
            "official_test_only_for_LIAR_and_TuringBench"
            if OOD_OFFICIAL_TEST_ONLY
            else "all_available_splits"
        ),
        "cross_dataset_near_duplicate_removed": int(total_cross_near_dups),
        "file_sha256": file_sha256,
        "row_counts": row_counts,
        "label_counts": label_counts,
        "split_counts": split_counts,
        "package_versions": get_package_versions(),
        "cleaning_stats": clean_stats,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    log.info("✔ Phase 1 data preparation & Parquet export completed in %.1fs", time.perf_counter() - t0)
    log.info("  Cross-dataset near-duplicate rows removed: %d", total_cross_near_dups)
    return datasets, unified_primary, clean_stats

DATASETS, UNIFIED_PRIMARY, CLEAN_STATS = build_and_export_phase1_datasets()

# Prepare train/val/test views & strict test-only evaluation suites
ID_FULL_TRAIN  = DATASETS["isot_full"][DATASETS["isot_full"]["split"] == "train"].reset_index(drop=True)
ID_FULL_VAL    = DATASETS["isot_full"][DATASETS["isot_full"]["split"] == "val"].reset_index(drop=True)
ID_FULL_TEST   = DATASETS["isot_full"][DATASETS["isot_full"]["split"] == "test"].reset_index(drop=True)

ID_TITLE_TRAIN = DATASETS["isot_title_only"][DATASETS["isot_title_only"]["split"] == "train"].reset_index(drop=True)
ID_TITLE_VAL   = DATASETS["isot_title_only"][DATASETS["isot_title_only"]["split"] == "val"].reset_index(drop=True)
ID_TITLE_TEST  = DATASETS["isot_title_only"][DATASETS["isot_title_only"]["split"] == "test"].reset_index(drop=True)

# Explicitly filter every OOD DataFrame to `split == "test"`
OOD_EVAL_SUITES: Dict[str, pd.DataFrame] = {
    f"OOD_{name}": DATASETS[name][DATASETS[name]["split"] == "test"].reset_index(drop=True)
    for name in OOD_LOADER_REGISTRY
}

# Master Evaluation Suite: includes BOTH `ID_isot_full_test` AND `ID_isot_title_test`
# so every model (full-text and title-only control) is evaluated on both ID views + all 5 OOD sets!
MASTER_EVAL_SUITES: Dict[str, pd.DataFrame] = {
    "ID_isot_full_test":  ID_FULL_TEST,
    "ID_isot_title_test": ID_TITLE_TEST,
    **OOD_EVAL_SUITES,
}

print("\nPhase 1 Cleaning & Near-Deduplication Summary:")
print(pd.DataFrame(CLEAN_STATS).T.to_string())
print(f"\nUnified Primary Corpus (`phase1_unified_all.parquet`, no ISOT double-count): {len(UNIFIED_PRIMARY):,} rows")

# ## Cell 5 — Master Evaluation Framework (CUDA-Synchronized Latency, Bootstrap CIs & Confusion Matrices)
# * **Leakage Gate (`assert_no_train_eval_leakage`)**: Verifies before any evaluation run that every evaluation DataFrame has `split == "test"` and zero cluster or normalized-text overlap with the training set.
# * **CUDA-Synchronized Multi-Repeat Latency (`measure_inference_latency`)**:
#   * Computes full predictions once outside the timed loop, then performs `warmup_runs` untimed passes and `n_repeats` timed passes on the same randomized timed slice, wrapped with explicit `torch.cuda.synchronize()` before and after each pass.
#   * Uses 5 timed repeats on GPU and reports both **median ms/claim** and **p95 ms/claim**.
# * **Rich Classification Metrics (`compute_classification_metrics`)**:
#   * Computes **Accuracy**, **Balanced Accuracy** (critical for class-imbalanced OOD sets like `CoAID` and `FakeNewsNet`), **Macro-F1**, **Bootstrap 95% CI for Macro-F1**, per-class F1 (`F1_Real`, `F1_Fake`), and the full $2\times 2$ **Confusion Matrix** (`TN`, `FP`, `FN`, `TP`).


# ===== code cell 4 =====
# ============================================================================
# Cell 5 — Master Evaluation Framework (CUDA Latency, Bootstrap CIs, CMs)
# ============================================================================

BENCHMARK_REGISTRY: List[Dict[str, object]] = []
MODEL_PREDICTIONS_CACHE: Dict[str, Dict[str, np.ndarray]] = {}
MODEL_PROBS_CACHE: Dict[str, Dict[str, np.ndarray]] = {}

SUITE_DISPLAY_META: Dict[str, Tuple[str, str]] = {
    "ID_isot_full_test":       ("ID (Full Text)", "ISOT Holdout Test (Title + Body)"),
    "ID_isot_title_test":      ("ID (Title Only)", "ISOT Holdout Test (Title Only)"),
    "OOD_fakenewsnet":         ("OOD (Headlines)", "FakeNewsNet (Short Headlines)"),
    "OOD_polyglot_fake_facts": ("OOD (Publisher)", "PolyglotFakeFacts (English Translated Only)"),
    "OOD_coaid":               ("OOD (Healthcare)", "CoAID (COVID-19 News & Claims)"),
    "OOD_turingbench":         ("OOD (AI Text)", "TuringBench (GPT-3 vs. Human)"),
    "OOD_liar":                ("OOD (Short Claims)", "LIAR (PolitiFact Short Claims)"),
}


def assert_no_train_eval_leakage(
    train_df: pd.DataFrame,
    eval_suites: Dict[str, pd.DataFrame],
) -> None:
    """
    Strictly assert that:
      1. Every row in every evaluation suite has `split == "test"`.
      2. No evaluation `cluster_id` appears in `train_df["cluster_id"]`.
      3. No normalized evaluation text appears in `train_df["text"]`.
    """
    train_clusters = set(train_df["cluster_id"].unique())
    train_keys = set(train_df["text"].map(dedup_key))

    for suite_name, edf in eval_suites.items():
        non_test = int((edf["split"] != "test").sum())
        if non_test > 0:
            raise AssertionError(f"[{suite_name}] Contains {non_test} rows where split != 'test'!")
        c_overlap = train_clusters & set(edf["cluster_id"].unique())
        if c_overlap:
            raise AssertionError(f"[{suite_name}] Cluster leakage with train set: {len(c_overlap)} shared clusters!")
        # For `ID_isot_title_test` when `train_df` is `ID_FULL_TRAIN` (or vice versa), cluster check above
        # already guarantees zero article overlap; also check normalized text overlap:
        t_overlap = train_keys & set(edf["text"].map(dedup_key))
        if t_overlap:
            raise AssertionError(f"[{suite_name}] Exact normalized text leakage with train set: {len(t_overlap)} rows!")


# Run the leakage assertion immediately across both training sets and all 7 evaluation suites
assert_no_train_eval_leakage(ID_FULL_TRAIN, MASTER_EVAL_SUITES)
assert_no_train_eval_leakage(ID_TITLE_TRAIN, MASTER_EVAL_SUITES)
print("✔ Pre-evaluation leakage gate passed: 0 train/test cluster or text overlaps across all 7 suites.")


def bootstrap_macro_f1_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_boot: int = 200,
    seed: int = SEED,
) -> Tuple[float, float]:
    """Compute non-parametric 95% bootstrap confidence interval for Macro-F1."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    scores = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        scores[b] = f1_score(y_true[idx], y_pred[idx], average="macro", zero_division=0)
    low, high = np.percentile(scores, [2.5, 97.5])
    return float(low), float(high)


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    compute_ci: bool = True,
) -> Dict[str, Union[float, int]]:
    """
    Compute Accuracy, Balanced Accuracy, Macro-F1 (with 95% Bootstrap CI),
    per-class F1, and Confusion Matrix counts (`tn`, `fp`, `fn`, `tp`).
    """
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)

    acc = float(accuracy_score(y_true, y_pred))
    bal_acc = float(balanced_accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    f1_real = float(f1_score(y_true, y_pred, pos_label=0, average="binary", zero_division=0))
    f1_fake = float(f1_score(y_true, y_pred, pos_label=1, average="binary", zero_division=0))
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    ci_low, ci_high = bootstrap_macro_f1_ci(y_true, y_pred) if compute_ci else (macro_f1, macro_f1)
    return {
        "accuracy": acc,
        "balanced_accuracy": bal_acc,
        "macro_f1": macro_f1,
        "macro_f1_ci_low": ci_low,
        "macro_f1_ci_high": ci_high,
        "f1_real": f1_real,
        "f1_fake": f1_fake,
        "pred_fake_rate": float(np.mean(y_pred == 1)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def measure_inference_latency(
    predict_fn: Callable[[List[str]], np.ndarray],
    texts: List[str],
    *,
    warmup_runs: int = 1 if torch.cuda.is_available() else 0,
    n_repeats: int = 5 if torch.cuda.is_available() else 1,
    max_timed_samples: int = 2048 if torch.cuda.is_available() else 256,
) -> Tuple[np.ndarray, float, float]:
    """
    Measure per-claim latency on one fixed randomized slice.
    Full predictions are computed once outside the timed loop; all timed repeats
    use the same slice, so median/p95 are comparable.
    """
    if not texts:
        return np.array([], dtype=np.int64), 0.0, 0.0

    n_timed = min(len(texts), max_timed_samples)
    if n_timed < len(texts):
        rng = np.random.default_rng(SEED)
        timed_idx = np.sort(rng.choice(len(texts), size=n_timed, replace=False))
        timed_texts = [texts[int(i)] for i in timed_idx]
    else:
        timed_texts = list(texts)

    warmup_texts = timed_texts[: min(128, len(timed_texts))]
    for _ in range(warmup_runs):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        if warmup_texts:
            _ = predict_fn(warmup_texts)
        if torch.cuda.is_available():
            torch.cuda.synchronize()

    # Full predictions are needed for metrics; keep them outside the timed section.
    full_preds = np.asarray(predict_fn(texts), dtype=np.int64)

    per_claim_ms_runs: List[float] = []
    for _ in range(n_repeats):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        _ = np.asarray(predict_fn(timed_texts), dtype=np.int64)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        per_claim_ms_runs.append(elapsed_ms / max(len(timed_texts), 1))

    median_ms = float(np.median(per_claim_ms_runs))
    p95_ms = float(np.percentile(per_claim_ms_runs, 95))
    return full_preds, median_ms, p95_ms


def hf_compute_metrics(eval_pred) -> Dict[str, float]:
    """Hugging Face Trainer callback optimizing validation `macro_f1`."""
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    m = compute_classification_metrics(labels, preds, compute_ci=False)
    return {
        "accuracy": m["accuracy"],
        "balanced_accuracy": m["balanced_accuracy"],
        "macro_f1": m["macro_f1"],
        "f1_real": m["f1_real"],
        "f1_fake": m["f1_fake"],
    }


def evaluate_model_across_suites(
    model_name: str,
    predict_fn: Callable[[List[str]], np.ndarray],
    *,
    prob_fn: Optional[Callable[[List[str]], np.ndarray]] = None,
    eval_suites: Dict[str, pd.DataFrame] = MASTER_EVAL_SUITES,
    n_latency_repeats: int = 5 if torch.cuda.is_available() else 1,
    register: bool = True,
) -> pd.DataFrame:
    """
    Evaluate `model_name` across all 7 test suites (`ID_isot_full_test`, `ID_isot_title_test`,
    and all 5 OOD test sets) with CUDA-synchronized latency, bootstrap CIs, and confusion matrices.
    """
    if register:
        BENCHMARK_REGISTRY[:] = [r for r in BENCHMARK_REGISTRY if r["model"] != model_name]
        MODEL_PREDICTIONS_CACHE[model_name] = {}
        MODEL_PROBS_CACHE[model_name] = {}

    is_title_control = "title_only" in model_name.lower()
    rows: List[Dict[str, object]] = []
    print(f"\n{'─' * 124}")
    print(f"Evaluating Model: {model_name}")
    print(f"{'─' * 124}")
    print(
        f"{'SuiteKey':<24} | {'Rows':>6} | {'Acc %':>6} | {'BalAcc%':>7} | "
        f"{'Macro-F1 (95% CI)':<21} | {'F1(R)':>6} | {'F1(F)':>6} | "
        f"{'Confusion [TN,FP;FN,TP]':<24} | {'Med/p95 ms':>12}"
    )
    print(f"{'─' * 124}")

    for suite_key, df in eval_suites.items():
        if (df["split"] != "test").any():
            raise AssertionError(f"Suite {suite_key} contains non-test rows!")
        texts = df["text"].astype(str).tolist()
        y_true = df["label"].to_numpy(dtype=np.int64)

        y_pred, med_ms, p95_ms = measure_inference_latency(
            predict_fn, texts, n_repeats=n_latency_repeats
        )
        m = compute_classification_metrics(y_true, y_pred, compute_ci=True)
        regime, desc = SUITE_DISPLAY_META.get(suite_key, ("OOD", suite_key))

        cm_str = f"[{m['tn']:>5},{m['fp']:>5}; {m['fn']:>5},{m['tp']:>5}]"
        ci_str = f"{m['macro_f1']:.4f} ({m['macro_f1_ci_low']:.3f}-{m['macro_f1_ci_high']:.3f})"

        row = {
            "model": model_name,
            "dataset_key": suite_key,
            "id_baseline_key": "ID_isot_title_test" if is_title_control else "ID_isot_full_test",
            "regime": regime,
            "dataset_description": desc,
            "num_samples": int(len(df)),
            "accuracy": m["accuracy"],
            "balanced_accuracy": m["balanced_accuracy"],
            "macro_f1": m["macro_f1"],
            "macro_f1_ci_low": m["macro_f1_ci_low"],
            "macro_f1_ci_high": m["macro_f1_ci_high"],
            "f1_real": m["f1_real"],
            "f1_fake": m["f1_fake"],
            "pred_fake_rate": m["pred_fake_rate"],
            "tn": m["tn"],
            "fp": m["fp"],
            "fn": m["fn"],
            "tp": m["tp"],
            "latency_median_ms": med_ms,
            "latency_p95_ms": p95_ms,
        }
        rows.append(row)
        if register:
            BENCHMARK_REGISTRY.append(row)
            MODEL_PREDICTIONS_CACHE[model_name][suite_key] = y_pred
            if prob_fn is not None and torch.cuda.is_available():
                MODEL_PROBS_CACHE[model_name][suite_key] = np.asarray(prob_fn(texts), dtype=np.float32)

        print(
            f"{suite_key:<24} | {len(df):>6,} | {m['accuracy']*100:>5.1f}% | {m['balanced_accuracy']*100:>6.1f}% | "
            f"{ci_str:<21} | {m['f1_real']:>6.3f} | {m['f1_fake']:>6.3f} | "
            f"{cm_str:<24} | {med_ms:>5.3f}/{p95_ms:<5.3f}"
        )

    res_df = pd.DataFrame(rows)
    id_full_f1  = res_df.loc[res_df["dataset_key"] == "ID_isot_full_test", "macro_f1"].values[0]
    id_title_f1 = res_df.loc[res_df["dataset_key"] == "ID_isot_title_test", "macro_f1"].values[0]
    ood_mean_f1 = res_df.loc[res_df["dataset_key"].str.startswith("OOD_"), "macro_f1"].mean()
    baseline_f1 = id_title_f1 if is_title_control else id_full_f1
    baseline_label = "ID(Title)" if is_title_control else "ID(Full)"
    print(f"{'─' * 124}")
    print(
        f"Summary → ID(Full) F1: {id_full_f1:.4f} | ID(Title) F1: {id_title_f1:.4f} | "
        f"Mean OOD F1: {ood_mean_f1:.4f} | Drop vs {baseline_label}: {baseline_f1 - ood_mean_f1:+.4f}"
    )
    return res_df

# ## Cell 6 — Model A: TF-IDF + Logistic Regression (Main & Title-Only Control) + Feature Error Analysis
# 1. **Majority-Class and Length-Only Baselines:** A majority-class baseline and a length-only logistic-regression baseline are evaluated across the same seven suites.
# 2. **Cross-Evaluated Control Matrix:**
#    * Trains `TF-IDF + LR (isot_full)` on `ID_FULL_TRAIN` and evaluates it on **both** `ID_isot_full_test` and `ID_isot_title_test`, plus all 5 OOD datasets.
#    * Trains `TF-IDF + LR (isot_title_only Control)` on `ID_TITLE_TRAIN` and evaluates it on **both** `ID_isot_full_test` and `ID_isot_title_test`, plus all 5 OOD datasets.
# 3. **Dynamic Length-Bias Analysis:** Computes all comparisons and conclusions dynamically from actual variables (`fnn_full_f1`, `fnn_title_f1`, `id_full_on_title`, `id_title_on_title`) — no hardcoded numbers.
# 4. **Saved TF-IDF Artifacts:** The full-text and title-only vectorizers/classifiers are exported to the artifacts directory.
# 5. **Top TF-IDF Feature Attribution for False Positives & False Negatives:**
#    * Extracts the highest-weighted active n-gram contributions ($x_i \cdot w_i$) driving **False Positives** (Real news misclassified as Fake) and **False Negatives** (Fake news misclassified as Real) across OOD datasets.


# ===== code cell 5 =====
# ============================================================================
# Cell 6 — Baselines, TF-IDF + LR (Main & Title-Only Control), Artifacts & Errors
# ============================================================================
import joblib

def train_tfidf_logreg(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    max_features: int = 50_000,
    ngram_range: Tuple[int, int] = (1, 2),
    C: float = 1.0,
) -> Tuple[TfidfVectorizer, LogisticRegression]:
    """Fit sublinear TF-IDF + balanced LogisticRegression strictly on `train_df`."""
    vec = TfidfVectorizer(
        max_features=max_features,
        ngram_range=ngram_range,
        sublinear_tf=True,
        strip_accents="unicode",
        min_df=2,
        max_df=0.95,
    )
    X_tr = vec.fit_transform(train_df["text"].astype(str))
    y_tr = train_df["label"].to_numpy(dtype=np.int64)

    clf = LogisticRegression(
        C=C,
        max_iter=1000,
        class_weight="balanced",
        random_state=SEED,
    )
    clf.fit(X_tr, y_tr)

    X_va = vec.transform(val_df["text"].astype(str))
    val_m = compute_classification_metrics(val_df["label"].to_numpy(), clf.predict(X_va), compute_ci=False)
    print(
        f"  Validation → Acc: {val_m['accuracy']*100:.2f}% | BalAcc: {val_m['balanced_accuracy']*100:.2f}% | "
        f"Macro-F1: {val_m['macro_f1']:.4f} | Vocab: {len(vec.vocabulary_):,}"
    )
    return vec, clf



# --- 6.0 Majority-Class and Length-Only Baselines ---------------------------
def _length_features(texts: Sequence[str]) -> np.ndarray:
    rows = []
    for text in texts:
        s = str(text)
        rows.append([np.log1p(len(s)), np.log1p(len(s.split()))])
    return np.asarray(rows, dtype=np.float64)


majority_label = int(pd.Series(ID_FULL_TRAIN["label"]).mode().iloc[0])
majority_predict = lambda texts: np.full(len(texts), majority_label, dtype=np.int64)
majority_prob = lambda texts: np.full(len(texts), float(majority_label), dtype=np.float64)
eval_majority = evaluate_model_across_suites(
    model_name="Majority-class baseline",
    predict_fn=majority_predict,
    prob_fn=majority_prob,
    eval_suites=MASTER_EVAL_SUITES,
)

length_clf = LogisticRegression(
    C=1.0,
    max_iter=1000,
    class_weight="balanced",
    random_state=SEED,
)
length_clf.fit(
    _length_features(ID_FULL_TRAIN["text"].astype(str)),
    ID_FULL_TRAIN["label"].to_numpy(dtype=np.int64),
)
length_predict = lambda texts: length_clf.predict(_length_features(texts)).astype(np.int64)
length_prob = lambda texts: length_clf.predict_proba(_length_features(texts))[:, 1]
eval_length = evaluate_model_across_suites(
    model_name="Length-only baseline",
    predict_fn=length_predict,
    prob_fn=length_prob,
    eval_suites=MASTER_EVAL_SUITES,
)


# --- 6.1 Train & Evaluate Model A1 (`isot_full`) ----------------------------
print("▶ Training Model A1: TF-IDF + Logistic Regression on `isot_full` (Full Articles)...")
tfidf_vec_full, lr_clf_full = train_tfidf_logreg(ID_FULL_TRAIN, ID_FULL_VAL)

eval_tfidf_full = evaluate_model_across_suites(
    model_name="TF-IDF + LR (isot_full)",
    predict_fn=lambda texts: lr_clf_full.predict(tfidf_vec_full.transform(texts)),
    prob_fn=lambda texts: lr_clf_full.predict_proba(tfidf_vec_full.transform(texts))[:, 1],
    eval_suites=MASTER_EVAL_SUITES,
)

# --- 6.2 Train & Evaluate Model A2 (`isot_title_only` Control) --------------
print("\n▶ Training Model A2 (Length-Bias Control): TF-IDF + Logistic Regression on `isot_title_only`...")
tfidf_vec_title, lr_clf_title = train_tfidf_logreg(ID_TITLE_TRAIN, ID_TITLE_VAL)

eval_tfidf_title = evaluate_model_across_suites(
    model_name="TF-IDF + LR (isot_title_only Control)",
    predict_fn=lambda texts: lr_clf_title.predict(tfidf_vec_title.transform(texts)),
    prob_fn=lambda texts: lr_clf_title.predict_proba(tfidf_vec_title.transform(texts))[:, 1],
    eval_suites=MASTER_EVAL_SUITES,
)

# --- 6.3 Save TF-IDF Artifacts ----------------------------------------------
TFIDF_FULL_PATH = ARTIFACTS_DIR / "tfidf_full.joblib"
TFIDF_TITLE_PATH = ARTIFACTS_DIR / "tfidf_title_only.joblib"
joblib.dump({"vectorizer": tfidf_vec_full, "classifier": lr_clf_full}, TFIDF_FULL_PATH)
joblib.dump({"vectorizer": tfidf_vec_title, "classifier": lr_clf_title}, TFIDF_TITLE_PATH)
print(f"✔ Saved TF-IDF artifacts to {TFIDF_FULL_PATH} and {TFIDF_TITLE_PATH}")

# --- 6.4 Dynamic 2x2 Title-Control & FakeNewsNet Diagnostic -----------------
def _lookup_metric(df: pd.DataFrame, suite: str, col: str = "macro_f1") -> float:
    return float(df.loc[df["dataset_key"] == suite, col].values[0])


id_full_on_full   = _lookup_metric(eval_tfidf_full, "ID_isot_full_test")
id_full_on_title  = _lookup_metric(eval_tfidf_full, "ID_isot_title_test")
id_title_on_full  = _lookup_metric(eval_tfidf_title, "ID_isot_full_test")
id_title_on_title = _lookup_metric(eval_tfidf_title, "ID_isot_title_test")

fnn_full_f1  = _lookup_metric(eval_tfidf_full, "OOD_fakenewsnet")
fnn_title_f1 = _lookup_metric(eval_tfidf_title, "OOD_fakenewsnet")
liar_full_f1  = _lookup_metric(eval_tfidf_full, "OOD_liar")
liar_title_f1 = _lookup_metric(eval_tfidf_title, "OOD_liar")

print("\n" + "=" * 108)
print("DYNAMIC 2x2 LENGTH-BIAS CONTROL ANALYSIS (Computed Live from Evaluation Results)")
print("=" * 108)
print(
    f"  1. In-Distribution Cross-Evaluation:\n"
    f"     • `isot_full` model       → on ID Full Text: {id_full_on_full:.4f} Macro-F1 | on ID Titles Only: {id_full_on_title:.4f} Macro-F1 (Δ = {id_full_on_title - id_full_on_full:+.4f})\n"
    f"     • `isot_title_only` model → on ID Full Text: {id_title_on_full:.4f} Macro-F1 | on ID Titles Only: {id_title_on_title:.4f} Macro-F1 (Δ = {id_title_on_title - id_title_on_full:+.4f})\n"
    f"  2. OOD Short-Text Transfer (FakeNewsNet Headlines & LIAR Short Claims):\n"
    f"     • OOD_fakenewsnet : Full-Text Model = {fnn_full_f1:.4f} vs. Title-Only Control = {fnn_title_f1:.4f} (Δ = {fnn_title_f1 - fnn_full_f1:+.4f})\n"
    f"     • OOD_liar        : Full-Text Model = {liar_full_f1:.4f} vs. Title-Only Control = {liar_title_f1:.4f} (Δ = {liar_title_f1 - liar_full_f1:+.4f})\n"
    f"  3. Conclusion: Even when sequence length is matched on `isot_title_only` (achieving {id_title_on_title:.4f} ID Macro-F1\n"
    f"     on ISOT headlines), OOD Macro-F1 on FakeNewsNet is {fnn_title_f1:.4f} (drop of {id_title_on_title - fnn_title_f1:+.4f}), proving that\n"
    f"     static lexical classifiers fail due to publisher/topic shift rather than text length alone."
)


# --- 6.5 Top TF-IDF Features Driving False Positives & False Negatives ------
def analyze_tfidf_error_features(
    vec: TfidfVectorizer,
    clf: LogisticRegression,
    eval_suites: Dict[str, pd.DataFrame],
    top_k: int = 10,
) -> pd.DataFrame:
    """
    For each evaluation suite, identify the top n-gram features contributing the most
    log-odds mass (`mean(X_err[:, j]) * coef[j]`) toward:
      • False Positives (True label = 0 Real, Predicted = 1 Fake, positive weights `w_j > 0`)
      • False Negatives (True label = 1 Fake, Predicted = 0 Real, negative weights `w_j < 0`)
    """
    vocab_inv = np.array(vec.get_feature_names_out())
    weights = clf.coef_[0]  # shape (V,), positive => pushes toward Fake (1), negative => pushes toward Real (0)
    records = []

    for suite_key, df in eval_suites.items():
        X = vec.transform(df["text"].astype(str))
        y_true = df["label"].to_numpy(dtype=np.int64)
        y_pred = clf.predict(X)

        fp_mask = (y_true == 0) & (y_pred == 1)
        fn_mask = (y_true == 1) & (y_pred == 0)

        if np.any(fp_mask):
            mean_tfidf_fp = np.asarray(X[fp_mask].mean(axis=0)).ravel()
            fp_contrib = mean_tfidf_fp * np.maximum(weights, 0.0)
            top_fp_idx = np.argsort(fp_contrib)[::-1][:top_k]
            top_fp_terms = [f"{vocab_inv[i]} (+{fp_contrib[i]:.3f})" for i in top_fp_idx if fp_contrib[i] > 0]
        else:
            top_fp_terms = ["none"]

        if np.any(fn_mask):
            mean_tfidf_fn = np.asarray(X[fn_mask].mean(axis=0)).ravel()
            fn_contrib = mean_tfidf_fn * np.maximum(-weights, 0.0)
            top_fn_idx = np.argsort(fn_contrib)[::-1][:top_k]
            top_fn_terms = [f"{vocab_inv[i]} (-{fn_contrib[i]:.3f})" for i in top_fn_idx if fn_contrib[i] > 0]
        else:
            top_fn_terms = ["none"]

        records.append(
            {
                "dataset_key": suite_key,
                "fp_count": int(fp_mask.sum()),
                "top_fp_features (Real -> pred Fake)": ", ".join(top_fp_terms[:6]),
                "fn_count": int(fn_mask.sum()),
                "top_fn_features (Fake -> pred Real)": ", ".join(top_fn_terms[:6]),
            }
        )
    return pd.DataFrame(records)


TFIDF_ERROR_FEATURES_DF = analyze_tfidf_error_features(tfidf_vec_full, lr_clf_full, MASTER_EVAL_SUITES)
print("\n" + "=" * 108)
print("TOP TF-IDF N-GRAM FEATURES DRIVING FALSE POSITIVES & FALSE NEGATIVES (`TF-IDF + LR (isot_full)`)")
print("=" * 108)
print(TFIDF_ERROR_FEATURES_DF.to_string(index=False))
TFIDF_ERROR_FEATURES_DF.to_csv(DATA_DIR / "phase1_tfidf_error_features.csv", index=False)

# ## Cell 7 — Model B: PyTorch BiLSTM Training & Evaluation
# * Builds a word-level vocabulary (`MAX_VOCAB_SIZE = 30,000`, `min_freq = 2`) strictly on `ID_FULL_TRAIN`.
# * Trains a 2-layer Bidirectional LSTM with `pack_padded_sequence` and concatenated **Masked Mean + Max Pooling** (`512`-d representation) using mixed precision (`torch.amp.autocast`), gradient clipping (`max_norm = 1.0`), and class-balanced `BCEWithLogitsLoss`.
# * Restores the best validation Macro-F1 checkpoint and evaluates across all 7 suites (`ID_isot_full_test`, `ID_isot_title_test`, and all 5 OOD datasets) with CUDA-synchronized latency measurement.


# ===== code cell 6 =====
# ============================================================================
# Cell 7 — Model B: PyTorch BiLSTM Training & Evaluation
# ============================================================================

TOKEN_PATTERN = re.compile(r"[A-Za-z0-9']+|[!?.,;:]")
PAD_IDX, UNK_IDX = 0, 1


class WordVocabulary:
    """Word-level vocabulary built strictly on the training split."""

    def __init__(self, max_vocab_size: int = 30_000, min_freq: int = 2):
        self.max_vocab_size = max_vocab_size
        self.min_freq = min_freq
        self.stoi: Dict[str, int] = {"<pad>": PAD_IDX, "<unk>": UNK_IDX}

    @staticmethod
    def tokenize(text: str) -> List[str]:
        return TOKEN_PATTERN.findall(text.lower())

    def fit(self, texts: List[str]) -> "WordVocabulary":
        counts: Counter = Counter()
        for t in texts:
            counts.update(self.tokenize(t))
        for token, freq in counts.most_common(self.max_vocab_size - 2):
            if freq < self.min_freq:
                break
            self.stoi[token] = len(self.stoi)
        return self

    def encode(self, text: str, max_len: int = 256) -> Tuple[List[int], int]:
        tokens = self.tokenize(text)[:max_len]
        if not tokens:
            return [UNK_IDX], 1
        ids = [self.stoi.get(tok, UNK_IDX) for tok in tokens]
        return ids, len(ids)

    def __len__(self) -> int:
        return len(self.stoi)


class SequenceDataset(Dataset):
    """Pre-tokenized sequence dataset for fast DataLoader iteration."""

    def __init__(self, texts: List[str], labels: Optional[np.ndarray], vocab: WordVocabulary, max_len: int = 256):
        self.encoded: List[Tuple[List[int], int]] = [vocab.encode(str(t), max_len=max_len) for t in texts]
        self.labels = None if labels is None else np.asarray(labels, dtype=np.int64)

    def __len__(self) -> int:
        return len(self.encoded)

    def __getitem__(self, idx: int):
        ids, length = self.encoded[idx]
        label = 0 if self.labels is None else int(self.labels[idx])
        return ids, length, label


def pad_collate_fn(batch) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    ids_list, lengths, labels = zip(*batch)
    max_len = max(lengths)
    padded = torch.full((len(ids_list), max_len), PAD_IDX, dtype=torch.long)
    for i, seq in enumerate(ids_list):
        padded[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
    return (
        padded,
        torch.tensor(lengths, dtype=torch.long),
        torch.tensor(labels, dtype=torch.long),
    )


class BiLSTMClassifier(nn.Module):
    """2-Layer BiLSTM with packed sequences and concatenated masked Mean + Max pooling."""

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 128,
        hidden_dim: int = 128,
        num_layers: int = 2,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=PAD_IDX)
        self.embed_drop = nn.Dropout(dropout)
        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        pooled_dim = hidden_dim * 4
        self.norm = nn.LayerNorm(pooled_dim)
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(pooled_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, input_ids: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        emb = self.embed_drop(self.embedding(input_ids))
        packed = pack_padded_sequence(emb, lengths.cpu(), batch_first=True, enforce_sorted=False)
        packed_out, _ = self.lstm(packed)
        out, _ = pad_packed_sequence(packed_out, batch_first=True, total_length=input_ids.size(1))

        max_t = input_ids.size(1)
        mask = (
            torch.arange(max_t, device=input_ids.device).unsqueeze(0)
            < lengths.to(input_ids.device).unsqueeze(1)
        ).unsqueeze(-1)

        masked_sum = (out * mask).sum(dim=1)
        lengths_clamped = lengths.to(input_ids.device).unsqueeze(1).clamp(min=1).to(out.dtype)
        mean_pool = masked_sum / lengths_clamped

        masked_for_max = out.masked_fill(~mask, -1e4)
        max_pool = masked_for_max.max(dim=1).values

        features = self.norm(torch.cat([mean_pool, max_pool], dim=1))
        return self.classifier(features).squeeze(-1)


@torch.no_grad()
def predict_bilstm_probs(
    model: nn.Module,
    vocab: WordVocabulary,
    texts: List[str],
    max_len: int = 256 if torch.cuda.is_available() else 48,
    batch_size: int = 256 if torch.cuda.is_available() else 1024,
    device: torch.device = DEVICE,
) -> np.ndarray:
    """Return P(label=1 Fake) probabilities for `texts` on `device`."""
    model.eval()
    ds = SequenceDataset(texts, labels=None, vocab=vocab, max_len=max_len)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=pad_collate_fn)
    probs: List[np.ndarray] = []
    use_amp = device.type == "cuda"
    for input_ids, lengths, _ in loader:
        input_ids = input_ids.to(device, non_blocking=True)
        lengths = lengths.to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            logits = model(input_ids, lengths)
            batch_probs = torch.sigmoid(logits).float().cpu().numpy()
        probs.append(batch_probs)
    return np.concatenate(probs, axis=0)


def train_bilstm_model(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    max_vocab_size: int = 30_000,
    max_len: int = 256 if torch.cuda.is_available() else 48,
    batch_size: int = 128 if torch.cuda.is_available() else 512,
    epochs: int = 5 if torch.cuda.is_available() else 2,
    lr: float = 2e-3 if torch.cuda.is_available() else 4e-3,
    device: torch.device = DEVICE,
    force_retrain: bool = False,
) -> Tuple[BiLSTMClassifier, WordVocabulary]:
    set_all_seeds(SEED)
    if device.type == "cpu":
        torch.set_num_threads(max(1, os.cpu_count() or 4))

    ckpt_path = ARTIFACTS_DIR / "bilstm_isot_full_v2.pt"
    val_texts = val_df["text"].astype(str).tolist()
    val_labels = val_df["label"].to_numpy(dtype=np.int64)

    if not force_retrain and ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
        vocab = WordVocabulary(max_vocab_size=max_vocab_size, min_freq=2)
        vocab.stoi = ckpt["vocab_stoi"]
        model = BiLSTMClassifier(vocab_size=len(vocab), embed_dim=128, hidden_dim=128, num_layers=2, dropout=0.3).to(device)
        model.load_state_dict(ckpt["model_state_dict"])
        val_probs = predict_bilstm_probs(model, vocab, val_texts, max_len=max_len, batch_size=batch_size * 2, device=device)
        val_preds = (val_probs >= 0.5).astype(np.int64)
        val_m = compute_classification_metrics(val_labels, val_preds, compute_ci=False)
        print(
            f"▶ Loaded cached BiLSTM checkpoint from `{ckpt_path.name}` (Vocab: {len(vocab):,} tokens)\n"
            f"  Validation → Acc: {val_m['accuracy']*100:.2f}% | BalAcc: {val_m['balanced_accuracy']*100:.2f}% | "
            f"Macro-F1: {val_m['macro_f1']:.4f}"
        )
        return model, vocab

    print(f"▶ Building BiLSTM vocabulary from `ID_FULL_TRAIN` ({len(train_df):,} articles)...")
    vocab = WordVocabulary(max_vocab_size=max_vocab_size, min_freq=2).fit(train_df["text"].astype(str).tolist())
    print(f"  Vocabulary size: {len(vocab):,} tokens")

    train_ds = SequenceDataset(train_df["text"].tolist(), train_df["label"].to_numpy(), vocab, max_len=max_len)
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=pad_collate_fn,
        pin_memory=(device.type == "cuda"),
        generator=torch.Generator().manual_seed(SEED),
    )

    model = BiLSTMClassifier(vocab_size=len(vocab), embed_dim=128, hidden_dim=128, num_layers=2, dropout=0.3).to(device)

    num_pos = float((train_df["label"] == 1).sum())
    num_neg = float((train_df["label"] == 0).sum())
    pos_weight = torch.tensor([num_neg / max(num_pos, 1.0)], dtype=torch.float32, device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs * len(train_loader))
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)

    best_val_f1 = -1.0
    best_state_dict = None

    print(f"▶ Training BiLSTM on {device} for {epochs} epochs (batch_size={batch_size}, max_len={max_len}, AMP={use_amp})...")
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        t_ep = time.perf_counter()

        for input_ids, lengths, labels in train_loader:
            input_ids = input_ids.to(device, non_blocking=True)
            lengths = lengths.to(device, non_blocking=True)
            labels_flt = labels.to(device, dtype=torch.float32, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                logits = model(input_ids, lengths)
                loss = criterion(logits, labels_flt)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            running_loss += float(loss.item()) * len(labels)

        avg_loss = running_loss / len(train_ds)
        val_probs = predict_bilstm_probs(model, vocab, val_texts, max_len=max_len, batch_size=batch_size * 2, device=device)
        val_preds = (val_probs >= 0.5).astype(np.int64)
        val_m = compute_classification_metrics(val_labels, val_preds, compute_ci=False)
        elapsed = time.perf_counter() - t_ep

        is_best = val_m["macro_f1"] > best_val_f1
        if is_best:
            best_val_f1 = val_m["macro_f1"]
            best_state_dict = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        print(
            f"  Epoch {epoch}/{epochs} ({elapsed:5.1f}s) | Loss: {avg_loss:.4f} | "
            f"Val Acc: {val_m['accuracy']*100:.2f}% | Val Macro-F1: {val_m['macro_f1']:.4f} {'★' if is_best else ''}"
        )

    if best_state_dict is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state_dict.items()})
    torch.save({"model_state_dict": best_state_dict, "vocab_stoi": vocab.stoi}, ckpt_path)
    return model, vocab


bilstm_model, bilstm_vocab = train_bilstm_model(ID_FULL_TRAIN, ID_FULL_VAL, force_retrain=torch.cuda.is_available())

eval_bilstm = evaluate_model_across_suites(
    model_name="BiLSTM (isot_full)",
    predict_fn=lambda texts: (predict_bilstm_probs(bilstm_model, bilstm_vocab, texts) >= 0.5).astype(np.int64),
    prob_fn=lambda texts: predict_bilstm_probs(bilstm_model, bilstm_vocab, texts),
    eval_suites=MASTER_EVAL_SUITES,
)

# ## Cell 8 — Model C: Hugging Face `bert-base-cased` Fine-Tuning & Evaluation
# * Fine-tunes `bert-base-cased` on `ID_FULL_TRAIN` using the Hugging Face `Trainer` API.
# * **A100 Configuration & `warmup_steps` Fix:**
#   * Uses `per_device_train_batch_size = 64` on A100 GPUs, with additional `32` / `16` / `8` tiers for smaller GPUs; `per_device_eval_batch_size` is tiered similarly. `fp16 = torch.cuda.is_available()`.
#   * Uses a 384-subword-token limit, approximating the 256-word BiLSTM regime, and computes explicit integer `warmup_steps` (6% of total training steps) instead of deprecated `warmup_ratio`.
#   * Evaluates the best validation Macro-F1 checkpoint across all 7 test suites (`ID_isot_full_test`, `ID_isot_title_test`, and all 5 OOD datasets) with CUDA-synchronized latency.


# ===== code cell 7 =====
# ============================================================================
# Cell 8 — Model C: Hugging Face `bert-base-cased` Fine-Tuning & Evaluation
# ============================================================================
import math
import datasets as hf_datasets
import transformers
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
)

BERT_CHECKPOINT = "bert-base-cased"
# 384 subword tokens approximates the 256-word BiLSTM regime more closely than 256 subwords.
BERT_MAX_LENGTH = 384

if torch.cuda.is_available():
    _vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    if _vram_gb >= 35:
        BERT_TRAIN_BATCH_SIZE, BERT_EVAL_BATCH_SIZE = 64, 128
    elif _vram_gb >= 16:
        BERT_TRAIN_BATCH_SIZE, BERT_EVAL_BATCH_SIZE = 32, 64
    elif _vram_gb >= 10:
        BERT_TRAIN_BATCH_SIZE, BERT_EVAL_BATCH_SIZE = 16, 32
    else:
        BERT_TRAIN_BATCH_SIZE, BERT_EVAL_BATCH_SIZE = 8, 16
    BERT_EPOCHS = 2
else:
    BERT_TRAIN_BATCH_SIZE, BERT_EVAL_BATCH_SIZE = 16, 32
    BERT_EPOCHS = 1

total_train_steps = math.ceil(len(ID_FULL_TRAIN) / BERT_TRAIN_BATCH_SIZE) * BERT_EPOCHS
WARMUP_STEPS = max(10, int(0.06 * total_train_steps))

print(
    f"▶ Initializing `{BERT_CHECKPOINT}` (train_batch_size={BERT_TRAIN_BATCH_SIZE}, "
    f"epochs={BERT_EPOCHS}, warmup_steps={WARMUP_STEPS}, fp16={torch.cuda.is_available()})..."
)
transformers.set_seed(SEED)
bert_tokenizer = AutoTokenizer.from_pretrained(BERT_CHECKPOINT)


def df_to_tokenized_hf_dataset(df: pd.DataFrame, include_labels: bool = True) -> hf_datasets.Dataset:
    cols = ["text", "label"] if include_labels else ["text"]
    ds = hf_datasets.Dataset.from_pandas(df[cols], preserve_index=False)

    def _tok(batch):
        return bert_tokenizer(
            batch["text"],
            truncation=True,
            max_length=BERT_MAX_LENGTH,
            padding=False,
        )

    ds = ds.map(_tok, batched=True, batch_size=2000, remove_columns=["text"], desc="Tokenizing")
    if include_labels:
        ds = ds.rename_column("label", "labels")
    return ds


hf_train_ds = df_to_tokenized_hf_dataset(ID_FULL_TRAIN, include_labels=True)
hf_val_ds   = df_to_tokenized_hf_dataset(ID_FULL_VAL, include_labels=True)

data_collator = DataCollatorWithPadding(
    tokenizer=bert_tokenizer,
    pad_to_multiple_of=8 if torch.cuda.is_available() else None,
)

bert_model = AutoModelForSequenceClassification.from_pretrained(
    BERT_CHECKPOINT,
    num_labels=2,
    id2label={0: "REAL", 1: "FAKE"},
    label2id={"REAL": 0, "FAKE": 1},
).to(DEVICE)

ta_sig = inspect.signature(TrainingArguments.__init__).parameters
eval_strategy_kw = {"eval_strategy": "epoch"} if "eval_strategy" in ta_sig else {"evaluation_strategy": "epoch"}

bert_output_dir = ARTIFACTS_DIR / "bert_base_cased_isot_full"
training_args = TrainingArguments(
    output_dir=str(bert_output_dir),
    num_train_epochs=BERT_EPOCHS,
    per_device_train_batch_size=BERT_TRAIN_BATCH_SIZE,
    per_device_eval_batch_size=BERT_EVAL_BATCH_SIZE,
    learning_rate=2e-5,
    weight_decay=0.01,
    warmup_steps=WARMUP_STEPS,
    fp16=torch.cuda.is_available(),
    tf32=IS_AMPERE_OR_NEWER if "tf32" in ta_sig else False,
    save_strategy="epoch",
    save_total_limit=1,
    load_best_model_at_end=True,
    metric_for_best_model="macro_f1",
    greater_is_better=True,
    logging_steps=50,
    dataloader_num_workers=2 if IN_COLAB else 0,
    dataloader_pin_memory=torch.cuda.is_available(),
    report_to="none",
    seed=SEED,
    data_seed=SEED,
    **eval_strategy_kw,
)

trainer_kwargs = dict(
    model=bert_model,
    args=training_args,
    train_dataset=hf_train_ds,
    eval_dataset=hf_val_ds,
    data_collator=data_collator,
    compute_metrics=hf_compute_metrics,
    callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
)
if "processing_class" in inspect.signature(Trainer.__init__).parameters:
    trainer_kwargs["processing_class"] = bert_tokenizer
else:
    trainer_kwargs["tokenizer"] = bert_tokenizer

bert_trainer = Trainer(**trainer_kwargs)

print(f"▶ Fine-tuning `{BERT_CHECKPOINT}` on `ID_FULL_TRAIN` ({len(hf_train_ds):,} articles)...")
bert_trainer.train()
BERT_SAVE_DIR = bert_output_dir / "best_model"
bert_trainer.save_model(str(BERT_SAVE_DIR))
bert_tokenizer.save_pretrained(str(BERT_SAVE_DIR))
print(f"✔ Saved BERT model and tokenizer to {BERT_SAVE_DIR}")


@torch.no_grad()
def predict_bert_probs(texts: List[str], batch_size: int = BERT_EVAL_BATCH_SIZE) -> np.ndarray:
    """Batched GPU inference returning P(label=1 Fake) for `bert-base-cased`."""
    bert_model.eval()
    bert_model.to(DEVICE)
    all_probs: List[np.ndarray] = []
    use_amp = DEVICE.type == "cuda"

    for start in range(0, len(texts), batch_size):
        batch_texts = texts[start : start + batch_size]
        enc = bert_tokenizer(
            batch_texts,
            truncation=True,
            max_length=BERT_MAX_LENGTH,
            padding=True,
            pad_to_multiple_of=8 if use_amp else None,
            return_tensors="pt",
        )
        enc = {k: v.to(DEVICE, non_blocking=True) for k, v in enc.items()}
        with torch.amp.autocast(device_type=DEVICE.type, enabled=use_amp):
            logits = bert_model(**enc).logits
            probs = torch.softmax(logits, dim=-1)[:, 1].float().cpu().numpy()
        all_probs.append(probs)

    return np.concatenate(all_probs, axis=0)


eval_bert = evaluate_model_across_suites(
    model_name="BERT (bert-base-cased, isot_full)",
    predict_fn=lambda texts: (predict_bert_probs(texts) >= 0.5).astype(np.int64),
    prob_fn=predict_bert_probs,
    eval_suites=MASTER_EVAL_SUITES,
)

# ## Cell 9 — Final Benchmark Pivot Tables, Dynamic Generalization Drop & Publisher/Domain Error Analysis
# * Builds the **Macro-F1**, **Balanced Accuracy (%)**, and **Accuracy (%)** Pivot Tables across all 7 evaluation suites (`ID_isot_full_test`, `ID_isot_title_test`, and all 5 OOD datasets).
# * Computes the **Generalization Drop (ID - OOD)** dynamically from the live evaluation tables, using the ID full-text baseline for full models and the ID title baseline for the title-only control.
# * Uses preserved metadata to generate a **Granular Error Breakdown by Publisher / Source Domain / LIAR 6-Way Class**, plus row-level predictions, threshold analysis, and length/language/content-type subgroup errors.


# ===== code cell 8 =====
# ============================================================================
# Cell 9 — Final Benchmark Pivot Tables, Dynamic Drops & Publisher Breakdown
# ============================================================================
try:
    from IPython.display import display
except ImportError:
    display = print

if not BENCHMARK_REGISTRY:
    raise RuntimeError("BENCHMARK_REGISTRY is empty — run the model evaluation cells first.")

report_df = pd.DataFrame(BENCHMARK_REGISTRY)

suite_order = [
    "ID_isot_full_test",
    "ID_isot_title_test",
    "OOD_fakenewsnet",
    "OOD_polyglot_fake_facts",
    "OOD_coaid",
    "OOD_turingbench",
    "OOD_liar",
]
report_df["dataset_key"] = pd.Categorical(report_df["dataset_key"], categories=suite_order, ordered=True)
report_df = report_df.sort_values(["model", "dataset_key"]).reset_index(drop=True)

ood_cols = [c for c in suite_order if c.startswith("OOD_")]

# --- 9.1 Macro-F1 Pivot Table (Primary Rubric Metric) -----------------------
macro_f1_pivot = report_df.pivot(index="model", columns="dataset_key", values="macro_f1")
macro_f1_pivot["Mean_OOD_Macro_F1"] = macro_f1_pivot[ood_cols].mean(axis=1)
macro_f1_pivot["Drop_vs_ID_Full"]   = macro_f1_pivot["ID_isot_full_test"] - macro_f1_pivot["Mean_OOD_Macro_F1"]
macro_f1_pivot["Drop_vs_ID_Title"]  = macro_f1_pivot["ID_isot_title_test"] - macro_f1_pivot["Mean_OOD_Macro_F1"]

_f1_index = pd.Index(macro_f1_pivot.index.astype(str))
_f1_is_title = _f1_index.str.contains("title_only", case=False, regex=False)
_f1_baseline_keys = np.where(_f1_is_title, "ID_isot_title_test", "ID_isot_full_test")
_f1_baseline = np.array(
    [macro_f1_pivot.loc[m, k] for m, k in zip(_f1_index, _f1_baseline_keys)],
    dtype=float,
)
macro_f1_pivot["Baseline_ID_View"] = _f1_baseline_keys
macro_f1_pivot["Drop_vs_Baseline"] = _f1_baseline - macro_f1_pivot["Mean_OOD_Macro_F1"].to_numpy()

# --- 9.2 Balanced Accuracy (%) Pivot Table ----------------------------------
bal_acc_pivot = report_df.pivot(index="model", columns="dataset_key", values="balanced_accuracy") * 100.0
bal_acc_pivot["Mean_OOD_BalAcc_%"] = bal_acc_pivot[ood_cols].mean(axis=1)
bal_acc_pivot["Drop_vs_ID_Full_%"] = bal_acc_pivot["ID_isot_full_test"] - bal_acc_pivot["Mean_OOD_BalAcc_%"]
_bal_index = pd.Index(bal_acc_pivot.index.astype(str))
_bal_is_title = _bal_index.str.contains("title_only", case=False, regex=False)
_bal_baseline_keys = np.where(_bal_is_title, "ID_isot_title_test", "ID_isot_full_test")
_bal_baseline = np.array(
    [bal_acc_pivot.loc[m, k] for m, k in zip(_bal_index, _bal_baseline_keys)],
    dtype=float,
)
bal_acc_pivot["Baseline_ID_View"] = _bal_baseline_keys
bal_acc_pivot["Drop_vs_Baseline_%"] = _bal_baseline - bal_acc_pivot["Mean_OOD_BalAcc_%"].to_numpy()

# --- 9.2b Accuracy (%) Pivot Table ------------------------------------------
acc_pivot = report_df.pivot(index="model", columns="dataset_key", values="accuracy") * 100.0
acc_pivot["Mean_OOD_Acc_%"] = acc_pivot[ood_cols].mean(axis=1)
_acc_index = pd.Index(acc_pivot.index.astype(str))
_acc_is_title = _acc_index.str.contains("title_only", case=False, regex=False)
_acc_baseline_keys = np.where(_acc_is_title, "ID_isot_title_test", "ID_isot_full_test")
_acc_baseline = np.array(
    [acc_pivot.loc[m, k] for m, k in zip(_acc_index, _acc_baseline_keys)],
    dtype=float,
)
acc_pivot["Baseline_ID_View"] = _acc_baseline_keys
acc_pivot["Drop_vs_Baseline_%"] = _acc_baseline - acc_pivot["Mean_OOD_Acc_%"].to_numpy()

print("\n" + "=" * 124)
print("PHASE 1 MASTER BENCHMARK — MACRO-F1 PIVOT TABLE (In-Distribution Full & Title Views vs. 5 OOD Benchmarks)")
print("=" * 124)
display(macro_f1_pivot.round(4))

print("\n" + "=" * 124)
print("PHASE 1 MASTER BENCHMARK — BALANCED ACCURACY (%) PIVOT TABLE")
print("=" * 124)
display(bal_acc_pivot.round(2))

print("\n" + "=" * 124)
print("PHASE 1 MASTER BENCHMARK — ACCURACY (%) PIVOT TABLE")
print("=" * 124)
display(acc_pivot.round(2))

# --- 9.3 Granular Benchmark Table with Confusion Matrices & Latency ---------
granular_view = report_df.assign(
    acc_pct=(report_df["accuracy"] * 100.0).round(2),
    bal_acc_pct=(report_df["balanced_accuracy"] * 100.0).round(2),
    macro_f1=report_df["macro_f1"].round(4),
    ci_95=report_df.apply(lambda r: f"[{r['macro_f1_ci_low']:.3f}, {r['macro_f1_ci_high']:.3f}]", axis=1),
    f1_real=report_df["f1_real"].round(4),
    f1_fake=report_df["f1_fake"].round(4),
    confusion_tn_fp_fn_tp=report_df.apply(lambda r: f"TN={r['tn']} FP={r['fp']} FN={r['fn']} TP={r['tp']}", axis=1),
    med_ms=report_df["latency_median_ms"].round(3),
    p95_ms=report_df["latency_p95_ms"].round(3),
)[
    [
        "model", "dataset_key", "num_samples", "acc_pct", "bal_acc_pct",
        "macro_f1", "ci_95", "f1_real", "f1_fake", "confusion_tn_fp_fn_tp", "med_ms", "p95_ms",
    ]
]
print("\n" + "=" * 124)
print("GRANULAR BENCHMARK TABLE (Accuracy, Balanced Accuracy, Macro-F1 + 95% CI, Confusion Counts & Latency)")
print("=" * 124)
display(granular_view)


# --- 9.4 Error Breakdown by Publisher / Source Domain & LIAR 6-Way Class ----
def compute_publisher_error_breakdown(
    model_name: str,
    eval_suites: Dict[str, pd.DataFrame],
    top_n_domains: int = 4,
) -> pd.DataFrame:
    """
    Group errors by `source_domain` / `publisher` using the preserved metadata columns
    to reveal which specific publishers and sub-domains suffer the highest error rates.
    """
    preds_map = MODEL_PREDICTIONS_CACHE.get(model_name, {})
    rows = []
    for suite_key, df in eval_suites.items():
        if suite_key not in preds_map:
            continue
        sub = df.copy()
        sub["pred"] = preds_map[suite_key]
        sub["is_error"] = (sub["pred"] != sub["label"]).astype(int)
        sub["is_fp"] = ((sub["label"] == 0) & (sub["pred"] == 1)).astype(int)
        sub["is_fn"] = ((sub["label"] == 1) & (sub["pred"] == 0)).astype(int)

        grp = (
            sub.groupby("source_domain", observed=True)
            .agg(
                total=("id", "count"),
                errors=("is_error", "sum"),
                fp=("is_fp", "sum"),
                fn=("is_fn", "sum"),
                true_fake_rate=("label", "mean"),
            )
            .reset_index()
        )
        grp = grp[grp["total"] >= 20].copy()
        grp["error_rate_%"] = (100.0 * grp["errors"] / grp["total"]).round(1)
        grp["true_fake_%"] = (100.0 * grp["true_fake_rate"]).round(1)
        grp = grp.sort_values(["errors", "error_rate_%"], ascending=False).head(top_n_domains)
        grp.insert(0, "dataset_key", suite_key)
        rows.append(grp[["dataset_key", "source_domain", "total", "errors", "error_rate_%", "fp", "fn", "true_fake_%"]])

    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()



def export_row_level_predictions() -> pd.DataFrame:
    """Export one row per model/suite example with prediction and probability."""
    frames: List[pd.DataFrame] = []
    metadata_cols = [
        "id", "source_dataset", "label", "split", "publisher", "source_domain",
        "source_split", "language", "content_type", "view_role",
    ]
    for model_name, suite_map in MODEL_PREDICTIONS_CACHE.items():
        for suite_key, preds in suite_map.items():
            df = MASTER_EVAL_SUITES.get(suite_key)
            if df is None:
                continue
            preds = np.asarray(preds, dtype=np.int64).ravel()
            if len(preds) != len(df):
                continue
            out = df[metadata_cols].copy()
            out.insert(0, "model", model_name)
            out.insert(1, "dataset_key", suite_key)
            out["prediction"] = preds
            probs = MODEL_PROBS_CACHE.get(model_name, {}).get(suite_key)
            if probs is not None and len(np.asarray(probs).ravel()) == len(df):
                out["probability_fake"] = np.asarray(probs, dtype=np.float64).ravel()
            else:
                out["probability_fake"] = np.nan
            frames.append(out)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def compute_threshold_analysis() -> pd.DataFrame:
    """Macro-F1 as a function of decision threshold for every model/suite with probabilities."""
    rows: List[Dict[str, object]] = []
    grid = np.round(np.arange(0.05, 0.96, 0.05), 2)
    for model_name, suite_map in MODEL_PROBS_CACHE.items():
        for suite_key, probs in suite_map.items():
            df = MASTER_EVAL_SUITES.get(suite_key)
            if df is None:
                continue
            y_true = df["label"].to_numpy(dtype=np.int64)
            probs = np.asarray(probs, dtype=np.float64).ravel()
            if len(probs) != len(y_true):
                continue
            for threshold in grid:
                y_pred = (probs >= float(threshold)).astype(np.int64)
                rows.append(
                    {
                        "model": model_name,
                        "dataset_key": suite_key,
                        "threshold": float(threshold),
                        "accuracy": float(accuracy_score(y_true, y_pred)),
                        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
                        "pred_fake_rate": float(np.mean(y_pred == 1)),
                    }
                )
    return pd.DataFrame(rows)


def _length_bucket(text: str) -> str:
    n = len(str(text).split())
    if n < 8:
        return "<8 words"
    if n < 16:
        return "8-15 words"
    if n < 32:
        return "16-31 words"
    if n < 64:
        return "32-63 words"
    if n < 128:
        return "64-127 words"
    return ">=128 words"


def compute_subgroup_error_breakdown() -> pd.DataFrame:
    """Error rates by length bucket, language, and content type for every model/suite."""
    rows: List[pd.DataFrame] = []
    for model_name, suite_map in MODEL_PREDICTIONS_CACHE.items():
        for suite_key, preds in suite_map.items():
            df = MASTER_EVAL_SUITES.get(suite_key)
            if df is None:
                continue
            preds = np.asarray(preds, dtype=np.int64).ravel()
            if len(preds) != len(df):
                continue
            sub = df.copy()
            sub["pred"] = preds
            sub["is_error"] = (sub["pred"] != sub["label"]).astype(int)
            sub["length_bucket"] = sub["text"].map(_length_bucket)
            for subgroup_type, col in (
                ("length_bucket", "length_bucket"),
                ("language", "language"),
                ("content_type", "content_type"),
            ):
                if col not in sub.columns:
                    continue
                grp = (
                    sub.groupby(col, observed=True)
                    .agg(
                        total=("id", "count"),
                        errors=("is_error", "sum"),
                        true_fake_rate=("label", "mean"),
                    )
                    .reset_index()
                )
                grp = grp[grp["total"] >= 5].copy()
                if grp.empty:
                    continue
                grp["error_rate_%"] = (100.0 * grp["errors"] / grp["total"]).round(1)
                grp["true_fake_%"] = (100.0 * grp["true_fake_rate"]).round(1)
                grp.insert(0, "model", model_name)
                grp.insert(1, "dataset_key", suite_key)
                grp.insert(2, "subgroup_type", subgroup_type)
                grp = grp.rename(columns={col: "subgroup"})
                rows.append(
                    grp[
                        [
                            "model", "dataset_key", "subgroup_type", "subgroup",
                            "total", "errors", "error_rate_%", "true_fake_%",
                        ]
                    ]
                )
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


ROW_LEVEL_PREDICTIONS_DF = export_row_level_predictions()
if len(ROW_LEVEL_PREDICTIONS_DF):
    ROW_LEVEL_PREDICTIONS_DF.to_parquet(DATA_DIR / "phase1_row_level_predictions.parquet", index=False)
    print(f"✔ Saved row-level predictions: {len(ROW_LEVEL_PREDICTIONS_DF):,} rows")
else:
    print("No row-level predictions were available to export.")

THRESHOLD_DF = compute_threshold_analysis()


primary_model_for_errors = (
    "BERT (bert-base-cased, isot_full)"
    if "BERT (bert-base-cased, isot_full)" in MODEL_PREDICTIONS_CACHE
    else next(iter(MODEL_PREDICTIONS_CACHE.keys()))
)
PUBLISHER_ERRORS_DF = compute_publisher_error_breakdown(primary_model_for_errors, MASTER_EVAL_SUITES)

print("\n" + "=" * 124)
print(f"ERROR BREAKDOWN BY SOURCE DOMAIN / PUBLISHER (Model: {primary_model_for_errors})")
print("=" * 124)
display(PUBLISHER_ERRORS_DF)

if len(THRESHOLD_DF):
    THRESHOLD_BEST_DF = (
        THRESHOLD_DF.sort_values("macro_f1", ascending=False)
        .groupby(["model", "dataset_key"], as_index=False)
        .head(1)
        .sort_values(["model", "dataset_key"])
    )
    print("\n" + "=" * 124)
    print("BEST THRESHOLD PER MODEL/SUITE (selected on the evaluation suite itself)")
    print("=" * 124)
    display(THRESHOLD_BEST_DF.round(4))
else:
    THRESHOLD_BEST_DF = pd.DataFrame()
    print("\nNo cached probabilities; threshold analysis skipped.")

SUBGROUP_DF = compute_subgroup_error_breakdown()
if len(SUBGROUP_DF):
    print("\n" + "=" * 124)
    print(f"SUBGROUP ERROR BREAKDOWN (Model: {primary_model_for_errors}; first 30 rows)")
    print("=" * 124)
    display(SUBGROUP_DF[SUBGROUP_DF["model"] == primary_model_for_errors].head(30))
else:
    print("\nNo subgroup breakdown available.")

# LIAR 6-way PolitiFact class error breakdown (leveraging preserved `source_split` metadata)
if primary_model_for_errors in MODEL_PREDICTIONS_CACHE and "OOD_liar" in MODEL_PREDICTIONS_CACHE[primary_model_for_errors]:
    liar_eval = MASTER_EVAL_SUITES["OOD_liar"].copy()
    liar_eval["pred"] = MODEL_PREDICTIONS_CACHE[primary_model_for_errors]["OOD_liar"]
    liar_eval["six_way_label"] = liar_eval["source_split"].str.split(":", n=1).str[-1]
    liar_eval["correct"] = (liar_eval["pred"] == liar_eval["label"]).astype(int)
    liar_6way = (
        liar_eval.groupby(["six_way_label", "label"], observed=True)
        .agg(rows=("id", "count"), accuracy_pct=("correct", lambda s: round(100.0 * s.mean(), 1)), pred_fake_pct=("pred", lambda s: round(100.0 * s.mean(), 1)))
        .reset_index()
        .rename(columns={"label": "binary_target (1=Fake,0=Real)"})
    )
    print("\n" + "=" * 124)
    print(f"LIAR 6-WAY POLITIFACT CLASS BREAKDOWN (Model: {primary_model_for_errors})")
    print("=" * 124)
    display(liar_6way)

# --- 9.5 Export Benchmark Reports to Disk for Phase 2 Comparison ------------
report_csv = DATA_DIR / "phase1_baseline_benchmark_report.csv"
report_parquet = DATA_DIR / "phase1_baseline_benchmark_report.parquet"
errors_csv = DATA_DIR / "phase1_publisher_error_breakdown.csv"
metrics_json = DATA_DIR / "phase1_metrics.json"
threshold_csv = DATA_DIR / "phase1_threshold_analysis.csv"
threshold_best_csv = DATA_DIR / "phase1_threshold_best.csv"
subgroup_csv = DATA_DIR / "phase1_subgroup_error_breakdown.csv"

report_df.to_csv(report_csv, index=False)
report_df.to_parquet(report_parquet, index=False)
report_df.to_json(metrics_json, orient="records", indent=2)
PUBLISHER_ERRORS_DF.to_csv(errors_csv, index=False)
if len(THRESHOLD_DF):
    THRESHOLD_DF.to_csv(threshold_csv, index=False)
    THRESHOLD_BEST_DF.to_csv(threshold_best_csv, index=False)
if len(SUBGROUP_DF):
    SUBGROUP_DF.to_csv(subgroup_csv, index=False)

print("\n" + "=" * 124)
print("DYNAMIC EXECUTIVE SUMMARY (Computed from Live Benchmark Variables)")
print("=" * 124)
for m_name, row in macro_f1_pivot.iterrows():
    print(
        f"  • {m_name:<38}: "
        f"ID(Full)={row['ID_isot_full_test']:.4f}, ID(Title)={row['ID_isot_title_test']:.4f} → "
        f"Mean OOD Macro-F1={row['Mean_OOD_Macro_F1']:.4f} "
        f"[CoAID={row['OOD_coaid']:.4f}, TuringBench={row['OOD_turingbench']:.4f}, "
        f"Polyglot(EN)={row['OOD_polyglot_fake_facts']:.4f}, LIAR={row['OOD_liar']:.4f}, "
        f"FakeNewsNet={row['OOD_fakenewsnet']:.4f}] "
        f"(Baseline={row['Baseline_ID_View']}, Drop [ID-OOD]={row['Drop_vs_Baseline']:+.4f})"
    )
print(f"\n✔ Saved benchmark artifacts to {DATA_DIR} (report, metrics, predictions, thresholds, subgroups).")

# ## Cell 10 **—** Export All Phase 1 Outputs & Trained Models to Google Drive


# ===== code cell 9 =====
# ============================================================================
# Cell 10 — Export All Phase 1 Outputs & Trained Models to Google Drive
# ============================================================================
import shutil
from pathlib import Path
from google.colab import drive

# 1. Mount Google Drive
drive.mount("/content/drive")

SRC_DIR = Path("/content/data")
DRIVE_DEST = Path("/content/drive/MyDrive/FactChecking_RAG_Phase1_Outputs")
DRIVE_DEST.mkdir(parents=True, exist_ok=True)

# 2. Copy all Phase 1 Parquet datasets, JSON manifests, and CSV error/metric reports
copied_files = 0
for pattern in ("phase1_*.parquet", "phase1_*.csv", "phase1_*.json"):
    for src_file in sorted(SRC_DIR.glob(pattern)):
        shutil.copy2(src_file, DRIVE_DEST / src_file.name)
        copied_files += 1
        print(f"✔ Copied {src_file.name} ({src_file.stat().st_size / 1e6:.2f} MB)")

# 3. Copy final trained model artifacts (excluding bulky intermediate BERT trainer checkpoints)
models_src = SRC_DIR / "phase1_models"
models_dst = DRIVE_DEST / "phase1_models"
models_dst.mkdir(parents=True, exist_ok=True)

for item in sorted(models_src.iterdir()):
    if item.is_file():
        shutil.copy2(item, models_dst / item.name)
        copied_files += 1
        print(f"✔ Copied phase1_models/{item.name} ({item.stat().st_size / 1e6:.2f} MB)")
    elif item.name == "bert_base_cased_isot_full":
        best_model_src = item / "best_model"
        best_model_dst = models_dst / "bert_base_cased_isot_full" / "best_model"
        if best_model_src.exists():
            shutil.copytree(best_model_src, best_model_dst, dirs_exist_ok=True)
            copied_files += 1
            print("✔ Copied phase1_models/bert_base_cased_isot_full/best_model/")

print(f"\n✔ Done! Exported {copied_files} artifacts/folders to Google Drive: {DRIVE_DEST}")