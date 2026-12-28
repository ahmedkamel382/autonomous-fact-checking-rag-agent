#!/usr/bin/env python3
"""Agreement and results for the grounding spot-check (two raters + optional adjudication). Stdlib only.

    python -B grounding_kappa.py --r1 grounding_fever_RATER1.csv --r2 grounding_fever_RATER2.csv ^
        --key grounding_fever_KEY_coordinator_only.csv [--adjudication grounding_fever_adjudication.csv]

Prints
  * validation problems (unknown/missing items, faithful not yes/no, supported_citations not an
    integer in 0..n_citations) -> exit 2
  * Cohen's kappa + percent agreement for `faithful` (yes/no), and for "all citations supported"
    (supported_citations == n_citations, items with >= 1 citation); undefined kappa is reported as
    undefined (both raters used one value throughout)
  * mean absolute difference of per-item citation precision
  * every disagreement (for the adjudicator)
  * human faithfulness and pooled citation precision per rater and for the consensus (agreed items +
    adjudicated items; computed only when no disagreement is left open), next to the LLM judge's values
    on the same items (the notebook's Faithfulness / Citation Precision gates use the LLM judge)
There is no κ gate defined for the grounding spot-check in the package; 0.75 (the label-audit gate)
is printed for reference only. Exit 0 = valid input (whatever the agreement), 1 = open disagreements, 2 = invalid input.
"""

import argparse
import csv
import sys
from pathlib import Path
from make_grounding_spotcheck_sheets import item_digest, RATER_COLS, HERE

YES, NO = "yes", "no"


def read(p):
    with open(p, newline="", encoding="utf-8-sig") as f:
        reader=csv.DictReader(f,strict=True)
        rows=list(reader)
        data={r["item_id"].strip(): r for r in rows}
        if len(data)!=len(rows) or "" in data or not reader.fieldnames or len(set(reader.fieldnames))!=len(reader.fieldnames) or any(None in r or None in r.values() for r in rows):
            raise ValueError("duplicate or blank item ID, duplicate header or malformed CSV")
        return data


def kappa(pairs, cats):
    n = len(pairs)
    if not n:
        return None
    po = sum(a == b for a, b in pairs) / n
    pe = sum((sum(a == c for a, _ in pairs) / n) * (sum(b == c for _, b in pairs) / n) for c in cats)
    return None if abs(1 - pe) < 1e-12 else (po - pe) / (1 - pe)


def fk(k):
    return "undefined" if k is None else f"{k:.4f}"


def parse(r, ncit, who, item, problems):
    f = (r.get("faithful") or "").strip().lower()
    f = {"y": YES, "true": YES, "1": YES, "n": NO, "false": NO, "0": NO}.get(f, f)
    if f not in (YES, NO):
        problems.append(f"{who} {item}: faithful={r.get('faithful')!r} (use yes/no)")
    s = (r.get("supported_citations") or "").strip()
    if ncit == 0:
        if s not in ("", "0"):
            problems.append(f"{who} {item}: supported_citations={s!r} but there are no citations")
        s = None
    else:
        try:
            s = int(s)
            if not 0 <= s <= ncit:
                raise ValueError
        except ValueError:
            problems.append(f"{who} {item}: supported_citations={r.get('supported_citations')!r} "
                            f"(integer 0..{ncit})")
            s = None
    return f, s


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--r1", required=True)
    ap.add_argument("--r2", required=True)
    ap.add_argument("--key", required=True)
    ap.add_argument("--adjudication")
    args = ap.parse_args()
    r1, r2, key = read(args.r1), read(args.r2), read(args.key)
    if any("DUMMY" in p.upper() for p in (args.r1, args.r2, args.key)):
        print("*** DUMMY SELF-TEST DATA - NOT REAL RATINGS - NOT FOR ANY REPORT ***")
    problems = []
    paths=[Path(x).resolve() for x in (args.r1,args.r2,args.key,args.adjudication) if x]
    dummy=any("DUMMY" in str(x).upper() or x.is_relative_to(HERE/"_selftest") for x in paths)
    if dummy and not all("DUMMY" in str(x).upper() and x.is_relative_to(HERE/"_selftest") for x in paths):
        raise ValueError("mixed DUMMY and real inputs")
    if paths[0]==paths[1] or len(key)!=100 or len({r["claim_id"] for r in key.values()})!=100:
        raise ValueError("use two returns and a unique 100-item coordinator key")
    for name, d in (("rater1", r1), ("rater2", r2)):
        if set(d) != set(key):
            problems.append(f"{name}: items differ from the key (missing {sorted(set(key) - set(d))[:5]}, "
                            f"extra {sorted(set(d) - set(key))[:5]})")
    items = sorted(set(key) & set(r1) & set(r2))
    rows = []
    for it in items:
        n = int(key[it]["n_citations"] or 0)
        if n<0 or any(r1[it][k]!=r2[it][k] for k in RATER_COLS[:7]) or any(r1[it][k]!=key[it][k] for k in ["agent_verdict","n_citations"]):
            problems.append(it+": fixed fields differ")
        if (not dummy or "item_sha256" in key[it]) and item_digest(r1[it])!=key[it].get("item_sha256"):
            problems.append(it+": item changed from original")
        f1, s1 = parse(r1[it], n, "rater1", it, problems)
        f2, s2 = parse(r2[it], n, "rater2", it, problems)
        rows.append((it, n, f1, s1, f2, s2))
    adj = {}
    if args.adjudication:
        for it, r in read(args.adjudication).items():
            if it not in key:
                problems.append(f"adjudication: unknown item {it}")
                continue
            n = int(key[it]["n_citations"] or 0)
            fa, sa = parse({"faithful": r.get("adjudicated_faithful"),
                            "supported_citations": r.get("adjudicated_supported_citations")}, n, "adjudication", it, problems)
            adj[it] = (fa, sa)
    if set(adj)-{i for i,n,a,b,c,d in rows if (a,b)!=(c,d)}:
        problems.append("adjudicate only disagreements")
    if problems:
        print("INVALID INPUT:")
        for p in problems[:40]:
            print(f"  - {p}")
        return 2

    fpairs = [(f1, f2) for _, _, f1, _, f2, _ in rows]
    cit = [(n, s1, s2) for _, n, _, s1, _, s2 in rows if n > 0]
    allsup = [(s1 == n, s2 == n) for n, s1, s2 in cit]
    print(f"Items: {len(rows)} ({len(cit)} with >= 1 citation)")
    ag = sum(a == b for a, b in fpairs) / len(fpairs) if fpairs else 0
    print(f"faithful            kappa={fk(kappa(fpairs, (YES, NO)))}  agreement={ag * 100:.1f}%  "
          f"yes: r1={sum(a == YES for a, _ in fpairs)} r2={sum(b == YES for _, b in fpairs)}")
    if allsup:
        ag2 = sum(a == b for a, b in allsup) / len(allsup)
        print(f"all-cited-supported kappa={fk(kappa(allsup, (True, False)))}  agreement={ag2 * 100:.1f}%")
        mad = sum(abs(s1 / n - s2 / n) for n, s1, s2 in cit) / len(cit)
        print(f"citation precision  mean |r1 - r2| per item = {mad:.4f}")
    print("(reference only: the label audit uses kappa >= 0.75; no grounding gate is defined)")

    dis = [(it, n, f1, s1, f2, s2) for it, n, f1, s1, f2, s2 in rows if f1 != f2 or s1 != s2]
    open_ = [d for d in dis if d[0] not in adj]
    print(f"\nDisagreements ({len(dis)}; {len(dis) - len(open_)} adjudicated):")
    for it, n, f1, s1, f2, s2 in dis:
        tag = "adjudicated" if it in adj else "OPEN"
        print(f"  - {it} | faithful r1={f1} r2={f2} | supported r1={s1} r2={s2} of {n} | {tag}")

    def summarize(label, getter):
        fs = [getter(r)[0] for r in rows]
        sup = sum(getter(r)[1] or 0 for r in rows if r[1] > 0)
        tot = sum(r[1] for r in rows if r[1] > 0)
        print(f"  {label:14s} faithfulness={sum(f == YES for f in fs) / len(fs):.4f}  "
              f"citation precision={sup / tot if tot else float('nan'):.4f}  ({sup}/{tot} citations)")

    print("\nResults on these items:")
    summarize("rater 1", lambda r: (r[2], r[3]))
    summarize("rater 2", lambda r: (r[4], r[5]))
    if not open_:
        summarize("consensus", lambda r: adj.get(r[0], (r[2], r[3])))
    else:
        print(f"  consensus      not computed: {len(open_)} disagreement(s) still open")
    jf = [str(key[r[0]].get("llm_judge_faithful", "")).strip().lower() for r in rows]
    jf_ok = [x for x in jf if x in ("true", "false")]
    js = sum(int(float(key[r[0]].get("llm_judge_citation_supported_count") or 0)) for r in rows)
    jt = sum(int(float(key[r[0]].get("llm_judge_total_citations_checked") or 0)) for r in rows)
    if jf_ok:
        print(f"  LLM judge      faithfulness={sum(x == 'true' for x in jf_ok) / len(jf_ok):.4f}  "
              f"citation precision={js / jt if jt else float('nan'):.4f}  ({js}/{jt})  [notebook gate metric]")
    return 1 if open_ else 0

if __name__ == "__main__":
    try:sys.exit(main())
    except (OSError,KeyError,ValueError,csv.Error,TypeError) as e:print("INVALID INPUT",e);sys.exit(2)
