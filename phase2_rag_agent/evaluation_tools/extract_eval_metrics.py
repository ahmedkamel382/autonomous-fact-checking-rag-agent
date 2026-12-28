#!/usr/bin/env python3
"""Extract the headline Phase 2 metrics from a saved run folder (standard library only, read-only).

A "run folder" is a local copy of FactChecking_RAG_Phase2_Outputs (or the /content/phase2_rag_agent
working root) containing at least:
    reports/phase2_fever_ablation_report.csv   reports/phase2_fever_mcnemar_tests.csv
    reports/phase2_ablation_report.csv         reports/phase2_mcnemar_tests.csv
    eval_runs/v2_5/*_fever_dev.jsonl           eval_runs/v2_5/*_dev.jsonl   (or *_test.jsonl)
File names may carry a prefix (e.g. DUMMY_phase2_...), so self-test files can be named DUMMY_*.

Usage
  python -B extract_eval_metrics.py --run-dir D:\\rescore_download --label rescore
  python -B extract_eval_metrics.py --run-dir D:\\rescore_download --label rescore ^
         --fill-template dev_rescore_report_TEMPLATE.md --out dev_rescore_report_FILLED.md
  Optional independent cross-check (recomputes point Macro-F1 and McNemar from the JSONL):
         --claims claims_v1.jsonl --fever-claims fever_ext_claims_v1.jsonl ^
         --audit claims_audit_sheet_completed.csv

What it prints / writes
  * FEVER and OOD tables for the 8 systems (Macro-F1 + CI, Fake-F1, NEI recall, false-NEI, recall@5,
    citation precision, faithfulness, p95), McNemar rows, the 9 minimum gates and 9 stretch targets
    for A0 on FEVER, eval_runs completeness (rows per file, corrupted rows).
  * <out-json> with every value (default: metrics_<label>.json next to this script).
  * With --fill-template: a copy of the template in which every `pending<!--key-->` cell is replaced
    by the value of `key`. The template itself is never modified.
Exit code 0 = extracted; 1 = a required file is missing or a cross-check disagrees.
The numbers are only as good as the run that produced them: a local run is NOT for the report.
"""

import argparse
import csv
import json
import math
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SYSTEMS = ["Baseline_ZeroShot_Qwen25_7B", "Baseline_Oracle_Qwen25_7B", "A0_Full_Agent", "A1_Dense_Only",
           "A2_No_Reranker", "A3_No_Grader", "A4_No_Rewrite", "A5_No_Memory"]
SHORT = {"Baseline_ZeroShot_Qwen25_7B": "ZeroShot", "Baseline_Oracle_Qwen25_7B": "Oracle", "A0_Full_Agent": "A0",
         "A1_Dense_Only": "A1", "A2_No_Reranker": "A2", "A3_No_Grader": "A3", "A4_No_Rewrite": "A4",
         "A5_No_Memory": "A5"}
LABELS3 = ["Real", "Fake", "Not Enough Info"]
MAP3 = {"real": "Real", "fake": "Fake", "nei": "Not Enough Info"}
# (name, column, minimum gate, stretch target, direction) - from the notebook intro table (Cell 0 sec. 3)
GATES = [
    ("3-class Macro-F1", "macro_f1_3class", 0.55, 0.65, ">="),
    ("Fake-class F1", "f1_fake", 0.60, 0.72, ">="),
    ("NEI Recall", "nei_recall", 0.65, 0.80, ">="),
    ("False-NEI Rate", "false_nei_rate", 0.25, 0.15, "<="),
    ("Citation Precision", "citation_precision", 0.75, 0.90, ">="),
    ("Faithfulness", "faithfulness", 0.80, 0.90, ">="),
    ("Retrieval Recall@5", "recall@5", 0.70, 0.85, ">="),
    ("p95 Latency (ms)", "p95_latency_ms", 30000.0, 15000.0, "<="),
    ("External API Cost ($)", "api_cost_usd", 0.0, 0.0, "=="),
]
TABLE_COLS = ["macro_f1_3class", "macro_f1_ci95", "f1_fake", "nei_recall", "false_nei_rate", "recall@5",
              "citation_precision", "faithfulness", "p95_latency_ms", "n_scored"]


def find_one(folder, suffix, required=True):
    if not folder.exists():
        if required:
            raise FileNotFoundError(f"folder not found: {folder}")
        return None
    hits = sorted(p for p in folder.iterdir() if p.is_file() and p.name.endswith(suffix)
                  and not (suffix=="claims_v1.jsonl" and p.name.endswith("fever_ext_claims_v1.jsonl"))
                  and not (suffix.startswith("phase2_ablation") and "fever" in p.name)
                  and not (suffix.startswith("phase2_mcnemar") and "fever" in p.name))
    if len(hits) > 1:
        raise RuntimeError(f"more than one file ends with {suffix} in {folder}: {[h.name for h in hits]}")
    if not hits:
        if required:
            raise FileNotFoundError(f"no file ending with {suffix} in {folder}")
        return None
    return hits[0]


def num(x):
    try:
        v = float(x)
        return None if math.isnan(v) else v
    except (TypeError, ValueError):
        return x if x not in ("", None) else None


def read_csv(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return [{k: num(v) if k not in ("system", "comparison", "macro_f1_ci95", "f1_fake_ci95", "split")
                 else v for k, v in r.items()} for r in csv.DictReader(f)]


def passes(v, thr, op):
    if v is None or isinstance(v, str):
        return False
    return {"<=": v <= thr, ">=": v >= thr, "==": v == thr}[op]


# ---------------------------------------------------------------- independent recomputation
def f1_per_label(y_true, y_pred, label):
    tp = sum(1 for t, p in zip(y_true, y_pred) if t == label and p == label)
    fp = sum(1 for t, p in zip(y_true, y_pred) if t != label and p == label)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t == label and p != label)
    return 0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn)


def macro_f1(y_true, y_pred):
    return sum(f1_per_label(y_true, y_pred, l) for l in LABELS3) / 3.0


def mcnemar(n10, n01):
    """Same settings as the notebook: exact binomial if discordant < 25, else chi2 with correction."""
    d = n10 + n01
    if d == 0:
        return 0.0, 1.0, True
    if d < 25:
        k = min(n10, n01)
        p = min(1.0, 2.0 * sum(math.comb(d, i) for i in range(k + 1)) / 2.0 ** d)
        return float(k), p, True
    stat = (abs(n10 - n01) - 1.0) ** 2 / d
    return stat, math.erfc(math.sqrt(stat / 2.0)), False


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def corrupted(rec):
    return bool(rec.get("schema_failure")) or rec.get("ne_reason") in ("schema_failure", "node_exception") \
        or bool(rec.get("errors"))


def gt_map(claims, audit_rows=None):
    """Mirror of Cell 3 merge + Cell 9 resolve_ground_truth_labels (labels only)."""
    audited = {c["claim_id"]: str(c.get("audited_label", "")).lower() for c in claims}
    if audit_rows is not None:
        for r in audit_rows:
            a = (r.get("annotator_a_label") or "").strip().lower()
            b = (r.get("annotator_b_label") or "").strip().lower()
            if not a or not b:
                continue
            adj = (r.get("adjudicated_label") or "").strip().lower()
            final = adj if adj in MAP3 else (a if a == b else "pending_audit")
            if final in MAP3 and r["claim_id"] in audited:
                audited[r["claim_id"]] = final
    out, provisional = {}, 0
    for c in claims:
        lab = MAP3.get(audited[c["claim_id"]])
        if lab:
            out[c["claim_id"]] = lab
        elif not c.get("kb_answerable", True):
            out[c["claim_id"]] = "Not Enough Info"
        elif not c.get("is_style_robustness_only") and c.get("original_label") in ("real", "fake"):
            out[c["claim_id"]] = "Real" if c["original_label"] == "real" else "Fake"
            provisional += 1
    return out, provisional


def recompute(eval_dir, split, claims, audit_rows):
    claims = [c for c in claims if split == "fever_dev" or c.get("split") == split]
    gt, provisional = gt_map(claims, audit_rows)
    preds = {}
    for s in SYSTEMS:
        p = find_one(eval_dir, f"{s}_{split}.jsonl", required=False)
        if p:
            preds[s] = {r["claim_id"]: r["verdict"] for r in load_jsonl(p) if not corrupted(r)}
    res = {"provisional_labels": provisional, "systems": {}, "mcnemar": {}}
    ids = [c["claim_id"] for c in claims if c["claim_id"] in gt]
    for s, pm in preds.items():
        sc = [i for i in ids if i in pm]
        res["systems"][s] = {"n_scored": len(sc), "macro_f1_3class": round(macro_f1([gt[i] for i in sc], [pm[i] for i in sc]), 4)}
    if "A0_Full_Agent" in preds:
        a0 = preds["A0_Full_Agent"]
        sc = [i for i in ids if i in a0]
        for s, pm in preds.items():
            if s == "A0_Full_Agent":
                continue
            n10 = sum(1 for i in sc if a0[i] == gt[i] and pm.get(i, "Not Enough Info") != gt[i])
            n01 = sum(1 for i in sc if a0[i] != gt[i] and pm.get(i, "Not Enough Info") == gt[i])
            stat, p, exact = mcnemar(n10, n01)
            res["mcnemar"][f"A0 vs {s}"] = {"n10_a_better": n10, "n01_b_better": n01,
                                             "statistic": round(stat, 4), "p_value": round(p, 6), "exact": exact}
    return res


# ---------------------------------------------------------------- main
def suite_block(reports, eval_dir, prefix_fever, split):
    abl_suffix = "phase2_fever_ablation_report.csv" if prefix_fever else "phase2_ablation_report.csv"
    mc_suffix = "phase2_fever_mcnemar_tests.csv" if prefix_fever else "phase2_mcnemar_tests.csv"
    rows = {r["system"]: r for r in read_csv(find_one(reports, abl_suffix))}
    mc_path = find_one(reports, mc_suffix, required=False)
    mc = {r["comparison"]: r for r in read_csv(mc_path)} if mc_path else {}
    completeness = {}
    for s in SYSTEMS:
        p = find_one(eval_dir, f"{s}_{split}.jsonl", required=False)
        if p is None:
            completeness[s] = None
            continue
        recs = load_jsonl(p)
        completeness[s] = {"rows": len(recs), "unique_ids": len({r["claim_id"] for r in recs}),
                           "corrupted": sum(1 for r in recs if corrupted(r))}
    return {"systems": rows, "mcnemar": mc, "eval_files": completeness}


def fmt(v, nd=4):
    if v is None:
        return "n/a"
    if isinstance(v, str):
        return v
    if abs(v) >= 1000:
        return f"{v:.1f}"
    if v != 0 and abs(v) < 1e-4:
        return f"{v:.2e}"
    return f"{v:.{nd}f}".rstrip("0").rstrip(".") if nd > 4 else f"{v:.{nd}f}"


def flatten(d, prefix=""):
    out = {}
    for k, v in d.items():
        key = f"{prefix}.{k}" if prefix else str(k)
        if isinstance(v, dict):
            out.update(flatten(v, key))
        else:
            out[key] = v
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True, type=Path)
    ap.add_argument("--reports", type=Path, help="default: <run-dir>/reports")
    ap.add_argument("--eval-dir", type=Path, help="default: <run-dir>/eval_runs/v2_5")
    ap.add_argument("--split", default="dev", choices=("dev", "test"), help="OOD split of this run")
    ap.add_argument("--label", default="rescore")
    ap.add_argument("--out-json", type=Path)
    ap.add_argument("--fill-template", type=Path)
    ap.add_argument("--out", type=Path, help="filled report path (required with --fill-template)")
    ap.add_argument("--claims", type=Path, help="claims_v1.jsonl, for the independent cross-check")
    ap.add_argument("--fever-claims", type=Path, help="fever_ext_claims_v1.jsonl, for the cross-check")
    ap.add_argument("--audit", type=Path, help="claims_audit_sheet_completed.csv applied as in Cell 3")
    args = ap.parse_args()

    reports = args.reports or args.run_dir / "reports"
    eval_dir = args.eval_dir or args.run_dir / "eval_runs" / "v2_5"
    problems = []
    try:
        fever = suite_block(reports, eval_dir, True, "fever_dev")
        ood = suite_block(reports, eval_dir, False, args.split)
    except (FileNotFoundError, RuntimeError) as exc:
        print(f"ERROR: {exc}")
        return 1

    if "DUMMY" in str(args.run_dir).upper():
        print("*** DUMMY SELF-TEST RUN FOLDER - NOT REAL RESULTS - NOT FOR ANY REPORT ***\n")

    def table(title, blk):
        print(f"\n== {title}")
        print(f"{'system':10s} " + " ".join(f"{c[:14]:>15s}" for c in TABLE_COLS))
        for s in SYSTEMS:
            r = blk["systems"].get(s)
            if r:
                print(f"{SHORT[s]:10s} " + " ".join(f"{(fmt(r.get(c), 0) if c == 'n_scored' else fmt(r.get(c))):>15s}" for c in TABLE_COLS))
        for comp, r in blk["mcnemar"].items():
            print(f"  McNemar {comp:38s} n10={fmt(r.get('n10_a_better'),0)} n01={fmt(r.get('n01_b_better'),0)} "
                  f"stat={fmt(r.get('statistic'))} p={fmt(r.get('p_value'),6)}")
        bad = {s: c for s, c in blk["eval_files"].items() if c is None or c["corrupted"] or c["rows"] != c["unique_ids"]}
        print("  eval_runs files: " + ("all 8 present, no corrupted or duplicate rows" if not bad else f"PROBLEMS {bad}"))

    table("Gold FEVER (150) - external validation", fever)
    table(f"Phase 1 OOD {args.split}", ood)

    a0 = fever["systems"].get("A0_Full_Agent", {})
    gate_rows, n_min, n_str = [], 0, 0
    print("\n== A0 on Gold FEVER: minimum gates and stretch targets")
    for name, col, g, st, op in GATES:
        v = a0.get(col)
        pm, ps = passes(v, g, op), passes(v, st, op)
        n_min += pm
        n_str += ps
        gate_rows.append({"name": name, "value": v, "min": g, "stretch": st, "op": op, "min_pass": pm, "stretch_pass": ps})
        print(f"  {name:24s} {fmt(v):>10s}   min {op}{g:<8g} {'PASS' if pm else 'FAIL'}   stretch {op}{st:<8g} {'PASS' if ps else 'miss'}")
    print(f"  => {n_min}/9 minimum gates, {n_str}/9 stretch targets")

    result = {
        "label": args.label, "run_dir": str(args.run_dir), "ood_split": args.split,
        "fever": {SHORT[s]: v for s, v in fever["systems"].items() if s in SHORT},
        "fever_mcnemar": {k.replace("A0 vs ", "A0_vs_").replace("Baseline_", "").replace("_Qwen25_7B", ""): v
                          for k, v in fever["mcnemar"].items()},
        "ood": {SHORT[s]: v for s, v in ood["systems"].items() if s in SHORT},
        "ood_mcnemar": {k.replace("A0 vs ", "A0_vs_").replace("Baseline_", "").replace("_Qwen25_7B", ""): v
                        for k, v in ood["mcnemar"].items()},
        "gates": {"min_passed": n_min, "stretch_passed": n_str, "rows": gate_rows},
        "eval_files": {"fever": fever["eval_files"], "ood": ood["eval_files"]},
    }

    # independent cross-check
    if args.fever_claims or args.claims:
        print("\n== Independent recomputation from eval_runs JSONL (point estimates; local check, not for the report)")
        audit_rows = None
        if args.audit:
            with open(args.audit, newline="", encoding="utf-8-sig") as f:
                audit_rows = list(csv.DictReader(f))
        for tag, path, split, blk in (("fever", args.fever_claims, "fever_dev", fever),
                                      ("ood", args.claims, args.split, ood)):
            if not path:
                continue
            rc = recompute(eval_dir, split, load_jsonl(path), audit_rows if tag == "ood" else None)
            result[f"crosscheck_{tag}"] = rc
            if tag == "ood":
                print(f"  OOD {split}: provisional (unaudited) labels still used for {rc['provisional_labels']} claims"
                      + ("  <-- the audit sheet was not applied to all claims" if rc["provisional_labels"] else ""))
                if rc["provisional_labels"] and args.audit:
                    problems.append(f"{rc['provisional_labels']} OOD claims still provisional after applying the audit")
            for s, v in rc["systems"].items():
                rep = blk["systems"].get(s, {})
                ok = rep.get("macro_f1_3class") is not None and abs(rep["macro_f1_3class"] - v["macro_f1_3class"]) < 1e-4 \
                    and int(rep.get("n_scored") or -1) in (-1, v["n_scored"])
                print(f"  {tag:5s} {SHORT[s]:9s} recomputed Macro-F1={v['macro_f1_3class']:.4f} n={v['n_scored']:3d}  "
                      f"report={fmt(rep.get('macro_f1_3class'))}  {'OK' if ok else 'MISMATCH'}")
                if not ok:
                    problems.append(f"{tag} {s} Macro-F1 recomputed {v['macro_f1_3class']} vs report {rep.get('macro_f1_3class')}")
            for comp, v in rc["mcnemar"].items():
                rep = blk["mcnemar"].get(comp, {})
                ok = rep.get("n10_a_better") == v["n10_a_better"] and rep.get("n01_b_better") == v["n01_b_better"] \
                    and rep.get("p_value") is not None and abs(rep["p_value"] - v["p_value"]) < 1e-5
                print(f"  {tag:5s} McNemar {comp:34s} recomputed n10={v['n10_a_better']} n01={v['n01_b_better']} "
                      f"p={v['p_value']:.6f}  {'OK' if ok else 'MISMATCH'}")
                if not ok:
                    problems.append(f"{tag} McNemar {comp} differs from the report")

    out_json = args.out_json or HERE / f"metrics_{args.label}.json"
    paths=[out_json]+([args.out] if args.out else [])
    if any(x.exists() for x in paths) or len({x.resolve() for x in paths})!=len(paths):
        print("STOP: choose fresh, separate output paths");return 2
    if any(x and ("DUMMY" in str(x).upper() or x.resolve().is_relative_to(HERE/"_selftest")) for x in [args.run_dir,args.claims,args.fever_claims,args.audit,args.reports,args.eval_dir]):
        if not all(p.resolve().is_relative_to(HERE/"_selftest") and "DUMMY" in str(p).upper() for p in paths):
            print("STOP: all synthetic output stays in a DUMMY directory within _selftest");return 2
    if problems:
        print("STOP: no output written. Cross-check discrepancies:",*problems,sep="\n");return 1
    with out_json.open("x",encoding="utf8") as f:json.dump(result,f,indent=2,default=str)
    print(f"\nWrote {out_json}")

    if args.fill_template:
        if not args.out:
            print("ERROR: --out is required with --fill-template")
            return 1
        if args.out.resolve() == args.fill_template.resolve():
            print("ERROR: refusing to overwrite the template")
            return 1
        flat = {k: v for k, v in flatten(result).items()}
        text = args.fill_template.read_text(encoding="utf-8")
        missing = set()

        def sub(m):
            key = m.group(1)
            if key not in flat or flat[key] is None:
                missing.add(key)
                return m.group(0)
            v = flat[key]
            if isinstance(v, (bool, str)):
                return str(v)
            if key.endswith(("n10_a_better", "n01_b_better", "n_scored", "min_passed", "stretch_passed",
                             "provisional_labels")):
                return str(int(v))
            if "p_value" in key:
                return "< 1e-6 (printed 0.000000)" if v < 1e-6 else fmt(v, 6)
            return fmt(v)
        text = re.sub(r"pending<!--([^>]+?)-->", sub, text)
        text = text.replace("{{LABEL}}", args.label).replace("{{RUN_DIR}}", str(args.run_dir))
        with args.out.open("x",encoding="utf8") as f:f.write(text)
        print(f"Wrote {args.out}" + (f" ({len(missing)} cells left pending: {sorted(missing)[:8]})" if missing else ""))

    if problems:
        print("\nCROSS-CHECK PROBLEMS:")
        for p in problems:
            print(f"  - {p}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
