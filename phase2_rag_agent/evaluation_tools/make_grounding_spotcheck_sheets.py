#!/usr/bin/env python3
"""Prepare 100 blinded A0 answers per pool. Seed 42 for selection, 43 for row order.
Real inputs require the manifest of a completed run. Do not distribute the coordinator key.
The test option only reads an existing export. It never invokes any model.
"""
import hashlib
from preflight_check import SUITES
from verify_bundle_manifest import sha256
import argparse
import csv
import json
import random
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
SEED = 42
RATER_COLS = ["item_id", "claim_text", "agent_verdict", "agent_summary", "n_citations", "cited_doc_ids",
              "cited_titles", "faithful", "supported_citations", "note"]
KEY_COLS = ["item_id", "claim_id", "source_suite", "agent_verdict", "n_citations", "llm_judge_faithful",
            "llm_judge_citation_supported_count", "llm_judge_total_citations_checked", "item_sha256"]


def read_jsonl(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def item_digest(r):
    return hashlib.sha256(json.dumps([str(r[k]) for k in RATER_COLS[:7]],ensure_ascii=False).encode()).hexdigest()

def require(ok,msg):
    if not ok:sys.exit(msg)

def unique(path):
    rows=read_jsonl(path)
    d={r["claim_id"]:r for r in rows}
    require(len(rows)==len(d) and all(d),"Empty or duplicate IDs")
    return d

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for option in ["traces","claims","out-dir"]:
        ap.add_argument("--"+option,type=Path,required=True)
    ap.add_argument("--tag",required=True,choices=("fever","test"))
    ap.add_argument("--sample",default="stratified",choices=["stratified"])
    ap.add_argument("--manifest",type=Path)
    args=ap.parse_args()
    files=(args.claims,args.traces,args.out_dir)
    dummy=any("DUMMY" in str(p).upper() or p.resolve().is_relative_to(HERE/"_selftest") for p in files)
    fever=args.tag=="fever"
    if dummy:
        require(all("DUMMY" in str(p).upper() and p.resolve().is_relative_to(HERE/"_selftest") for p in files),"Keep all DUMMY inputs and outputs in _selftest")
    else:
        require(args.manifest,"Missing official run manifest")
        m=json.loads(args.manifest.read_bytes())
        require(m.get("config_hash")=="e80c1b57dd848ae1" and m.get("pipeline_version")=="2.5.0" and
                m.get("eval_split_executed")==("dev" if fever else "test") and m.get("RUN_TEST_SPLIT") is (not fever)
                and m.get("active_llm")=="qwen2.5:7b" and m.get("seed")==42 and
                hashlib.sha256(json.dumps(m.get("config"),sort_keys=True).encode()).hexdigest()[:16]==m["config_hash"],"Run identity/split mismatch")
        for path,key in [(args.traces,"reports/phase2_"+("fever_" if fever else "")+"traces.jsonl"),
                         (args.claims,("fever_ext_" if fever else "")+"claims_v1.jsonl")]:
            require(m["artifact_sha256"].get(key)==sha256(path),"Input digest mismatch "+key)
    prefix="DUMMY_" if dummy else ""
    require(not args.out_dir.exists() or not any(args.out_dir.iterdir()),"Use an empty new output folder")
    traces,claims=unique(args.traces),unique(args.claims)
    target={k for k,c in claims.items() if c.get("split","dev" if dummy else None)==("dev" if fever else "test")}
    require(len(traces)==(150 if fever else 350) and target==traces.keys(),"Incomplete or wrong split. Check claims and A0 trace IDs.")
    groups={}
    for cid,t in traces.items():
        c=claims[cid]
        suite=t.get("source_suite")
        require(suite==c.get("source_suite",suite if dummy else None) and (suite=="fever" if fever else suite in SUITES),"Suite mismatch")
        require(t.get("verdict") in ("Real","Fake","Not Enough Info") and str(t.get("summary") or "").strip()
            and str(c.get("claim_text") or "").strip() and not t.get("errors") and not t.get("error") and not t.get("schema_failure") and t.get("ne_reason") not in ("schema_failure","node_exception"),"Incomplete A0 response")
        require(isinstance(t.get("citations"),list) and all(isinstance(x,dict) and x.get("doc_id") for x in t["citations"]),"Invalid citation")
        groups.setdefault(c.get("audited_label") if fever else suite,[]).append(cid)
    require({g:len(v) for g,v in groups.items()}==({g:50 for g in ("real","fake","nei")} if fever else {g:70 for g in SUITES}),"Pool composition differs from protocol")
    ids=[]
    rng=random.Random(SEED)
    for g in sorted(groups):ids+=rng.sample(sorted(groups[g]),100//len(groups))
    ids+=rng.sample(sorted(set(traces)-set(ids)),100-len(ids))
    require(len(set(ids))==100,"Invalid sample")
    order = list(range(len(ids)))
    random.Random(SEED + 1).shuffle(order)
    rater_rows, key_rows = [], []
    for k, idx in enumerate(order, 1):
        cid = ids[idx]
        t, c = traces[cid], claims[cid]
        cits = [x for x in t.get("citations", []) if isinstance(x, dict)]
        judge = t.get("judge") or {}
        item = f"G{args.tag[0].upper()}{k:03d}"
        rater_rows.append({
            "item_id": item, "claim_text": c.get("claim_text", ""), "agent_verdict": t.get("verdict", ""),
            "agent_summary": t.get("summary", ""), "n_citations": len(cits),
            "cited_doc_ids": "; ".join(x.get("doc_id", "") for x in cits),
            "cited_titles": "; ".join(x.get("title", "") for x in cits),
            "faithful": "", "supported_citations": "", "note": ""})
        key_rows.append({
            "item_sha256":item_digest(rater_rows[-1]), "item_id": item, "claim_id": cid, "source_suite": t.get("source_suite", ""),
            "agent_verdict": t.get("verdict", ""), "n_citations": len(cits),
            "llm_judge_faithful": judge.get("faithful", ""),
            "llm_judge_citation_supported_count": judge.get("citation_supported_count", ""),
            "llm_judge_total_citations_checked": judge.get("total_citations_checked", "")})

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, rows, cols in ((f"{prefix}grounding_{args.tag}_RATER1.csv", rater_rows, RATER_COLS),
                             (f"{prefix}grounding_{args.tag}_RATER2.csv", rater_rows, RATER_COLS),
                             (f"{prefix}grounding_{args.tag}_KEY_coordinator_only.csv", key_rows, KEY_COLS)):
        with open(args.out_dir / name, "x", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            w.writerows(rows)
        print(f"Wrote {args.out_dir / name}")
    with open(args.out_dir / f"{prefix}grounding_{args.tag}_adjudication_TEMPLATE.csv", "x", newline="", encoding="utf-8") as f:
        f.write("item_id,adjudicated_faithful,adjudicated_supported_citations\r\n")

    mix = Counter(r["source_suite"] for r in key_rows)
    verdicts = Counter(r["agent_verdict"] for r in key_rows)
    print(f"Items: {len(key_rows)} | suites: {dict(mix)} | A0 verdicts: {dict(verdicts)}")
    if args.tag == "fever":
        labels = Counter(claims[r["claim_id"]].get("audited_label", "?") for r in key_rows)
        print(f"Gold FEVER class mix of the sample (coordinator info only): {dict(labels)}")


if __name__ == "__main__":
    main()
