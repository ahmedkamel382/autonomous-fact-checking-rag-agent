"""Compare two BM25 pickles written by v6 Cell 5 (build_hybrid_index) by CONTENT, not bytes.

Safety: pickles can run code. This script loads them ONLY with a restricted Unpickler
(rank_bm25.BM25Okapi, builtins/collections basics, numpy array/scalar/dtype rebuild).
Any other class -> stops with exit 3 and prints the class name.

Usage (from Phase2_Work):
  .venv\\Scripts\\python.exe -B -I bm25_content_compare.py A.pkl B.pkl [--out logs\\x.json]
Exit: 0 content identical (and probe rankings identical), 1 content differs, 2 input problem, 3 unsafe pickle.
Read-only: nothing is written except the optional --out JSON.
"""
import argparse, collections, hashlib, io, json, math, pickle, re, sys, time
from pathlib import Path

ALLOWED = {
    ("rank_bm25", "BM25Okapi"),
    ("builtins", "dict"), ("builtins", "list"), ("builtins", "tuple"), ("builtins", "set"),
    ("builtins", "frozenset"), ("builtins", "str"), ("builtins", "int"), ("builtins", "float"),
    ("builtins", "bool"), ("builtins", "bytes"), ("builtins", "bytearray"), ("builtins", "complex"),
    ("collections", "OrderedDict"), ("collections", "defaultdict"), ("collections", "Counter"),
    ("numpy", "ndarray"), ("numpy", "dtype"),
    ("numpy.core.multiarray", "_reconstruct"), ("numpy.core.multiarray", "scalar"),
    ("numpy._core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "scalar"),
}

class UnsafePickle(Exception):
    pass

class RestrictedUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) in ALLOWED:
            return super().find_class(module, name)
        raise UnsafePickle(f"{module}.{name}")

# Same regex as v6 Cell 5 bm25_tokenize (copied, not imported; the notebook is not executed).
def bm25_tokenize(text):
    return re.findall(r"\$?\d+(?:[.,]\d+)*%?|covid-19|sars-cov-2|[a-z0-9]+(?:-[a-z0-9]+)*", (text or "").lower())

# Neutral probes: not taken from claims_v1, fever_ext or the audit sheets (checked separately).
PROBES = [
    "Eiffel Tower construction 1889",
    "insulin discovery Banting",
    "Apollo 11 moon landing",
    "World Health Organization headquarters Geneva",
    "Python programming language creator",
]

def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()

def load(p):
    with open(p, "rb") as f:
        head = f.read(2)
        f.seek(0)
        return RestrictedUnpickler(f).load(), head[1] if head[:1] == b"\x80" else None

def plain(o):
    """JSON round trip -> same values, no shared objects (removes pickle memo effects)."""
    return json.loads(json.dumps(o, ensure_ascii=False))

def bm25_state(b):
    d = dict(vars(b))
    d.pop("tokenizer", None)
    return d

def first_diff(a, b, path="$", limit=1):
    if type(a) != type(b):
        return f"{path}: type {type(a).__name__} vs {type(b).__name__}"
    if isinstance(a, dict):
        if list(a.keys()) != list(b.keys()):
            ka, kb = set(a), set(b)
            if ka != kb:
                return f"{path}: keys only-A {sorted(ka-kb)[:5]} only-B {sorted(kb-ka)[:5]}"
            return f"{path}: same keys, different order"
        for k in a:
            r = first_diff(a[k], b[k], f"{path}.{k}")
            if r:
                return r
        return None
    if isinstance(a, (list, tuple)):
        if len(a) != len(b):
            return f"{path}: length {len(a)} vs {len(b)}"
        for i, (x, y) in enumerate(zip(a, b)):
            r = first_diff(x, y, f"{path}[{i}]")
            if r:
                return r
        return None
    if isinstance(a, float) and isinstance(b, float):
        if a == b or (math.isnan(a) and math.isnan(b)):
            return None
        return f"{path}: {a!r} vs {b!r}"
    return None if a == b else f"{path}: {str(a)[:80]!r} vs {str(b)[:80]!r}"

def topk(art, q, k=50):
    s = art["bm25"].get_scores(bm25_tokenize(q))
    idx = sorted(range(len(s)), key=lambda i: (-float(s[i]), i))[:k]
    return [(art["chunk_ids"][i], float(s[i])) for i in idx]

def sharing_profile(art):
    """How many distinct str objects back the chunk metadata values (pickle memo depends on this)."""
    ids, n = set(), 0
    for c in art["chunks"]:
        for v in (c.get("metadata") or {}).values():
            if isinstance(v, str):
                ids.add(id(v)); n += 1
    return {"metadata_str_values": n, "distinct_str_objects": len(ids)}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a"); ap.add_argument("b"); ap.add_argument("--out")
    a_ = ap.parse_args()
    pa, pb = Path(a_.a), Path(a_.b)
    for p in (pa, pb):
        if not p.is_file():
            print(f"INPUT PROBLEM: {p} not found"); return 2
    rep = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "a": str(pa), "b": str(pb)}
    try:
        A, protA = load(pa); B, protB = load(pb)
    except UnsafePickle as e:
        print(f"STOP: pickle wants class {e} which is not allowed. Not loaded further."); return 3
    rep["files"] = {"a": {"bytes": pa.stat().st_size, "sha256": sha_file(pa), "protocol": protA},
                    "b": {"bytes": pb.stat().st_size, "sha256": sha_file(pb), "protocol": protB}}
    chk = collections.OrderedDict()
    chk["top_keys"] = (list(A) == list(B), list(A))
    chk["chunker"] = (A["chunker"] == B["chunker"], [A["chunker"], B["chunker"]])
    chk["embedding_model"] = (A["embedding_model"] == B["embedding_model"], [A["embedding_model"], B["embedding_model"]])
    chk["chunk_ids"] = (A["chunk_ids"] == B["chunk_ids"], first_diff(A["chunk_ids"], B["chunk_ids"], "chunk_ids") or f"{len(A['chunk_ids'])} ids identical in order")
    nd = sum(1 for x, y in zip(A["chunks"], B["chunks"]) if x != y) + abs(len(A["chunks"]) - len(B["chunks"]))
    chk["chunks"] = (nd == 0, first_diff(A["chunks"], B["chunks"], "chunks") or f"{len(A['chunks'])} chunk dicts identical", f"{nd} differing")
    sa, sb = bm25_state(A["bm25"]), bm25_state(B["bm25"])
    chk["bm25_attributes"] = (list(sa) == list(sb), list(sa))
    for k in ["k1", "b", "epsilon", "corpus_size", "avgdl", "average_idf"]:
        if k in sa or k in sb:
            chk[f"bm25.{k}"] = (sa.get(k) == sb.get(k), [sa.get(k), sb.get(k)])
    for k in ["doc_len", "doc_freqs", "idf"]:
        chk[f"bm25.{k}"] = (sa.get(k) == sb.get(k), first_diff(sa.get(k), sb.get(k), f"bm25.{k}") or f"identical ({len(sa.get(k) or [])} entries)")
    other = [k for k in sa if k not in {"k1", "b", "epsilon", "corpus_size", "avgdl", "average_idf", "doc_len", "doc_freqs", "idf"}]
    for k in other:
        chk[f"bm25.{k}"] = (sa.get(k) == sb.get(k), first_diff(sa.get(k), sb.get(k), f"bm25.{k}") or "identical")
    content_equal = all(v[0] for v in chk.values())
    rep["checks"] = {k: {"equal": v[0], "detail": v[1:]} for k, v in chk.items()}

    probes = {}
    for q in PROBES:
        ta, tb = topk(A, q), topk(B, q)
        ids_a, ids_b = [i for i, _ in ta], [i for i, _ in tb]
        probes[q] = {"tokens": bm25_tokenize(q), "identical_ids_and_order": ids_a == ids_b,
                     "overlap_at_50": len(set(ids_a) & set(ids_b)),
                     "max_abs_score_diff": max(abs(x[1] - y[1]) for x, y in zip(ta, tb)) if ids_a == ids_b else None,
                     "top5_a": ta[:5], "top5_b": tb[:5]}
    rep["probes"] = probes
    probes_equal = all(p["identical_ids_and_order"] and p["max_abs_score_diff"] == 0.0 for p in probes.values())

    # Why bytes differ: re-pickle the loaded objects; then re-pickle a copy with no shared objects.
    def ph(o):
        return hashlib.sha256(pickle.dumps(o, protocol=pickle.HIGHEST_PROTOCOL)).hexdigest()
    def canon(art):
        return {"bm25_state": plain({k: v for k, v in bm25_state(art["bm25"]).items()}),
                "chunk_ids": list(art["chunk_ids"]), "chunks": plain(art["chunks"]),
                "chunker": art["chunker"], "embedding_model": art["embedding_model"]}
    rep["serialization"] = {
        "repickle_loaded_a_equals_file_a": ph(A) == rep["files"]["a"]["sha256"],
        "repickle_loaded_b_equals_file_b": ph(B) == rep["files"]["b"]["sha256"],
        "repickle_loaded_a_sha256": ph(A), "repickle_loaded_b_sha256": ph(B),
        "canonical_no_sharing_sha256_a": ph(canon(A)), "canonical_no_sharing_sha256_b": ph(canon(B)),
        "sharing_a": sharing_profile(A), "sharing_b": sharing_profile(B),
    }
    s = rep["serialization"]
    s["canonical_equal"] = s["canonical_no_sharing_sha256_a"] == s["canonical_no_sharing_sha256_b"]
    rep["result"] = {"content_equal": content_equal, "probe_rankings_equal": probes_equal,
                     "file_bytes_equal": rep["files"]["a"]["sha256"] == rep["files"]["b"]["sha256"]}

    print(f"A {pa.name}: {rep['files']['a']['bytes']:,} B sha256 {rep['files']['a']['sha256'][:16]} protocol {protA}")
    print(f"B {pb}: {rep['files']['b']['bytes']:,} B sha256 {rep['files']['b']['sha256'][:16]} protocol {protB}")
    for k, v in chk.items():
        print(f"[{'OK ' if v[0] else 'DIFF'}] {k}: {str(v[1:])[:160]}")
    for q, p in probes.items():
        print(f"[{'OK ' if p['identical_ids_and_order'] else 'DIFF'}] probe '{q}': overlap@50={p['overlap_at_50']} same order={p['identical_ids_and_order']} max|dscore|={p['max_abs_score_diff']}")
    print("serialization:", json.dumps({k: v for k, v in s.items() if not k.endswith("sha256")}))
    print("canonical sha A", s["canonical_no_sharing_sha256_a"][:16], "B", s["canonical_no_sharing_sha256_b"][:16])
    print("RESULT:", rep["result"])
    if a_.out:
        Path(a_.out).write_text(json.dumps(rep, indent=1, ensure_ascii=False), encoding="utf-8")
        print("written", a_.out)
    return 0 if (content_equal and probes_equal) else 1

if __name__ == "__main__":
    sys.exit(main())
