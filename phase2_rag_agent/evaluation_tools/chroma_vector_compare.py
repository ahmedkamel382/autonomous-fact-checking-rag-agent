"""Compare the C1 Chroma collection of two stores (e.g. original v6 vs a local rebuild).

Never opens the given stores directly: copies chroma.sqlite3 + the collection's vector segment
folder into a fresh index_compare/_open_copy_<ts>/<side>/ and opens the COPY.
Source SHA-256 is checked before and after. Chroma's index_metadata.pickle is scanned with
pickletools first and must reference no classes (it is plain data); otherwise STOP (exit 3).

Usage (from Phase2_Work):
  set HF_HOME=%CD%\\.cache\\huggingface & set HF_HUB_OFFLINE=1 & set ANONYMIZED_TELEMETRY=False
  .venv\\Scripts\\python.exe -B -I chroma_vector_compare.py --a index_compare\\v6_original\\chroma_db --b demo_bundle\\chroma_db --out logs\\x.json
Exit 0 vectors identical and dense rankings identical, 1 differences found, 2 input problem, 3 unsafe pickle.
"""
import argparse, hashlib, json, os, pickletools, shutil, sqlite3, sys, time
from pathlib import Path

COLL = "kb_v1_c1_baai_bge_small_en_v1_5"
BGE_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "  # v6 Cell 5
PROBES = ["Eiffel Tower construction 1889", "insulin discovery Banting", "Apollo 11 moon landing",
          "World Health Organization headquarters Geneva", "Python programming language creator"]
HERE = Path(__file__).resolve().parent

def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()

def vector_segment(store):
    c = sqlite3.connect(f"file:{(store / 'chroma.sqlite3').as_posix()}?mode=ro&immutable=1", uri=True)
    r = c.execute("select s.id from collections c join segments s on s.collection=c.id "
                  "where c.name=? and s.scope='VECTOR'", (COLL,)).fetchone()
    c.close()
    return r[0] if r else None

def pickle_globals(p):
    found = []
    with open(p, "rb") as f:
        for op, arg, _ in pickletools.genops(f):
            if op.name in ("GLOBAL", "STACK_GLOBAL", "INST", "OBJ", "REDUCE", "NEWOBJ", "NEWOBJ_EX"):
                found.append(op.name if arg is None else f"{op.name}:{arg}")
    return found

def copy_store(store, seg, dst):
    files = [store / "chroma.sqlite3"] + sorted((store / seg).glob("*"))
    before = {str(f.relative_to(store)): sha(f) for f in files}
    (dst / seg).mkdir(parents=True)
    for f in files:
        shutil.copyfile(f, dst / f.relative_to(store))
    copied = {k: sha(dst / k) for k in before}
    assert copied == before, "copy hash mismatch"
    return before

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True); ap.add_argument("--b", required=True); ap.add_argument("--out")
    args = ap.parse_args()
    A, B = Path(args.a), Path(args.b)
    segs = {}
    for side, st in (("a", A), ("b", B)):
        if not (st / "chroma.sqlite3").is_file():
            print(f"INPUT PROBLEM: {st}/chroma.sqlite3 missing"); return 2
        seg = vector_segment(st)
        if not seg or not (st / seg / "data_level0.bin").is_file():
            print(f"INPUT PROBLEM: {side}: vector segment {seg} for {COLL} missing"); return 2
        g = pickle_globals(st / seg / "index_metadata.pickle")
        if g:
            print(f"STOP: {st/seg}/index_metadata.pickle references {g[:5]}; not opened."); return 3
        segs[side] = seg
    ts = time.strftime("%Y%m%d_%H%M%S")
    base = HERE / "index_compare" / f"_open_copy_{ts}"
    src_hash = {"a": copy_store(A, segs["a"], base / "a"), "b": copy_store(B, segs["b"], base / "b")}

    import numpy as np, chromadb
    from chromadb.config import Settings
    from sentence_transformers import SentenceTransformer
    data = {}
    for side in ("a", "b"):
        cl = chromadb.PersistentClient(path=str(base / side), settings=Settings(anonymized_telemetry=False))
        col = cl.get_collection(COLL)
        got = col.get(include=["embeddings", "documents"])
        data[side] = {"col": col, "meta": col.metadata, "count": col.count(), "ids": list(got["ids"]),
                      "emb": np.asarray(got["embeddings"], dtype=np.float32), "docs": got["documents"]}
    rep = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "a": str(A), "b": str(B), "segments": segs,
           "copies": str(base), "collection": COLL}
    da, db = data["a"], data["b"]
    ia = {i: k for k, i in enumerate(da["ids"])}; ib = {i: k for k, i in enumerate(db["ids"])}
    same_set = set(ia) == set(ib)
    common = sorted(set(ia) & set(ib))
    Ea = da["emb"][[ia[i] for i in common]]; Eb = db["emb"][[ib[i] for i in common]]
    diff = np.abs(Ea - Eb)
    def mhash(E):
        return hashlib.sha256(np.ascontiguousarray(E.astype("<f4")).tobytes()).hexdigest()
    docs_equal = all(da["docs"][ia[i]] == db["docs"][ib[i]] for i in common)
    rep["vectors"] = {
        "count_a": da["count"], "count_b": db["count"], "dim": int(Ea.shape[1]),
        "metadata_a": da["meta"], "metadata_b": db["meta"],
        "id_sets_equal": same_set, "only_a": len(set(ia) - set(ib)), "only_b": len(set(ib) - set(ia)),
        "get_order_equal": da["ids"] == db["ids"], "documents_equal": docs_equal,
        "max_abs_embedding_diff": float(diff.max()), "mean_abs_embedding_diff": float(diff.mean()),
        "rows_bitwise_equal": int((diff == 0).all(axis=1).sum()),
        "matrix_sha256_sorted_a": mhash(Ea), "matrix_sha256_sorted_b": mhash(Eb),
        "min_cosine_between_versions": float((Ea * Eb).sum(axis=1).min()),
    }
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    model = SentenceTransformer("BAAI/bge-small-en-v1.5", device="cuda" if __import__("torch").cuda.is_available() else "cpu")
    Q = np.asarray(model.encode([BGE_QUERY_INSTRUCTION + q for q in PROBES], normalize_embeddings=True,
                                convert_to_numpy=True), dtype=np.float32)
    probes = {}
    for qi, q in enumerate(PROBES):
        res = {}
        for side in ("a", "b"):
            r = data[side]["col"].query(query_embeddings=[Q[qi].tolist()], n_results=50, include=["distances"])
            res[side] = r["ids"][0]
            E = data[side]["emb"]; ids = data[side]["ids"]
            sc = E @ Q[qi]
            order = np.argsort(-sc, kind="stable")[:50]
            res[side + "_exact"] = [ids[k] for k in order]
        def ov(x, y, k):
            return len(set(res[x][:k]) & set(res[y][:k]))
        probes[q] = {
            "hnsw_a_vs_b": {f"@{k}": ov("a", "b", k) for k in (5, 10, 50)},
            "hnsw_identical_order_50": res["a"] == res["b"],
            "exact_a_vs_b": {f"@{k}": ov("a_exact", "b_exact", k) for k in (5, 10, 50)},
            "hnsw_vs_exact_a": {f"@{k}": ov("a", "a_exact", k) for k in (5, 10, 50)},
            "hnsw_vs_exact_b": {f"@{k}": ov("b", "b_exact", k) for k in (5, 10, 50)},
            "top5_a": res["a"][:5], "top5_b": res["b"][:5],
        }
    rep["probes"] = probes
    after = {"a": {k: sha(A / k) for k in src_hash["a"]}, "b": {k: sha(B / k) for k in src_hash["b"]}}
    rep["sources_unchanged"] = after == src_hash
    rep["source_sha256"] = src_hash
    v = rep["vectors"]
    print(f"A {A}: segment {segs['a']} count {v['count_a']} | B {B}: segment {segs['b']} count {v['count_b']}")
    print(f"metadata A {v['metadata_a']} | B {v['metadata_b']}")
    print(f"id sets equal {v['id_sets_equal']} (only A {v['only_a']}, only B {v['only_b']}), get() order equal {v['get_order_equal']}, documents equal {v['documents_equal']}")
    print(f"max |emb diff| {v['max_abs_embedding_diff']:.3e} mean {v['mean_abs_embedding_diff']:.3e} rows bitwise equal {v['rows_bitwise_equal']}/{len(common)} min cosine {v['min_cosine_between_versions']:.6f}")
    print(f"sorted matrix sha A {v['matrix_sha256_sorted_a'][:16]} B {v['matrix_sha256_sorted_b'][:16]}")
    for q, p in probes.items():
        print(f"probe '{q}': HNSW A vs B {p['hnsw_a_vs_b']} same order {p['hnsw_identical_order_50']} | exact A vs B {p['exact_a_vs_b']} | HNSW vs exact A {p['hnsw_vs_exact_a']} B {p['hnsw_vs_exact_b']}")
    print("sources unchanged:", rep["sources_unchanged"])
    if args.out:
        Path(args.out).write_text(json.dumps(rep, indent=1, default=str), encoding="utf-8"); print("written", args.out)
    identical = v["max_abs_embedding_diff"] == 0 and same_set and all(p["hnsw_identical_order_50"] for p in probes.values())
    return 0 if identical else 1

if __name__ == "__main__":
    sys.exit(main())
