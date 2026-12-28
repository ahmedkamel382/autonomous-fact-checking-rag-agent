#!/usr/bin/env python3
"""Build a DUMMY run folder to test extract_eval_metrics.py. NOT REAL RESULTS.

Predictions are synthetic. They are constructed so that the test is not circular:
  * A0's DUMMY predictions reproduce the 3x3 confusion matrices printed in the saved v6 output
    (Gold FEVER and provisional OOD dev), so a correct Macro-F1 implementation must return
    0.8095 and 0.1511 for A0 from the JSONL alone;
  * every other system reproduces the McNemar discordant counts (n10, n01) printed in the saved
    v6 output, so a correct McNemar implementation must return the saved p-values.
The DUMMY report CSVs carry the v6 values for A0 and the McNemar rows; for the other systems
Macro-F1 is whatever these synthetic predictions give (it is NOT the v6 value).
All files have DUMMY in their names; claim IDs of the 25 synthetic NEI claims contain DUMMY.
Writes only to _selftest/DUMMY_rescore_run/.
"""

import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from extract_eval_metrics import macro_f1, f1_per_label  # noqa: E402

PKG = HERE.parent.parent / "Phase2_Human_Audit_Package"
OUT = HERE / "DUMMY_rescore_run"
R, F, N = "Real", "Fake", "Not Enough Info"
L3 = [R, F, N]

# saved v6 output, Cell 9 (rows = true, cols = predicted)
CM_FEVER_A0 = [[41, 0, 9], [2, 37, 11], [4, 3, 43]]
CM_OOD_A0 = [[4, 1, 58], [1, 0, 36], [0, 1, 24]]
V6_FEVER = {  # system: (mf1, ci, fake_f1, nei_rec, false_nei, r5, cit_prec, faith, p95)
    "Baseline_ZeroShot_Qwen25_7B": (0.4463, "[0.3788, 0.5142]", 0.5938, 0.06, 0.03, 0.00, None, None, 2018.4),
    "Baseline_Oracle_Qwen25_7B": (0.8197, "[0.7493, 0.8848]", 0.8624, 0.94, 0.14, 1.00, None, None, 2452.4),
    "A0_Full_Agent": (0.8095, "[0.7395, 0.8676]", 0.8222, 0.86, 0.20, 0.98, 0.8230, 0.9400, 14739.4),
    "A1_Dense_Only": (0.7580, "[0.6876, 0.8178]", 0.7674, 0.86, 0.28, 0.96, 0.8857, 0.9533, 13036.0),
    "A2_No_Reranker": (0.7567, "[0.6827, 0.8174]", 0.7865, 0.86, 0.26, 0.96, 0.8679, 0.9733, 15155.5),
    "A3_No_Grader": (0.7405, "[0.6676, 0.8059]", 0.7321, 0.60, 0.14, 0.99, 0.4729, 0.8933, 5655.6),
    "A4_No_Rewrite": (0.7900, "[0.7216, 0.8474]", 0.7857, 0.94, 0.27, 0.99, 0.8909, 0.9533, 7297.2),
    "A5_No_Memory": (0.7707, "[0.6955, 0.8294]", 0.7816, 0.84, 0.25, 0.98, 0.8348, 0.9667, 16125.0),
}
V6_OOD = {
    "Baseline_ZeroShot_Qwen25_7B": (0.4105, "[0.3114, 0.4984]", 0.4299, 0.16, 0.07, 0.00, None, None, 2327.7),
    "Baseline_Oracle_Qwen25_7B": (0.2729, "[0.1964, 0.3475]", 0.3793, 0.96, 0.78, 1.00, None, None, 2702.2),
    "A0_Full_Agent": (0.1511, "[0.1036, 0.2016]", 0.0000, 0.96, 0.94, 0.40, 0.7692, 0.984, 19413.3),
    "A1_Dense_Only": (0.1540, "[0.1047, 0.2028]", 0.0000, 1.00, 0.96, 0.36, 0.8571, 0.992, 17534.3),
    "A2_No_Reranker": (0.1839, "[0.1284, 0.2400]", 0.0000, 1.00, 0.91, 0.40, 0.9000, 0.984, 19294.9),
    "A3_No_Grader": (0.2353, "[0.1619, 0.3145]", 0.1277, 0.80, 0.82, 0.45, 0.1013, 0.824, 6185.6),
    "A4_No_Rewrite": (0.1745, "[0.1191, 0.2318]", 0.0000, 1.00, 0.93, 0.45, 0.7143, 0.992, 4195.0),
    "A5_No_Memory": (0.1648, "[0.1100, 0.2213]", 0.0000, 1.00, 0.94, 0.37, 0.7143, 0.992, 19921.9),
}
MC_FEVER = {"Baseline_ZeroShot_Qwen25_7B": (54, 11, 27.1385, 0.0), "Baseline_Oracle_Qwen25_7B": (13, 16, 0.1379, 0.710347),
            "A1_Dense_Only": (11, 3, 3.0, 0.057373), "A2_No_Reranker": (12, 4, 4.0, 0.076813),
            "A3_No_Grader": (18, 8, 3.1154, 0.077556), "A4_No_Rewrite": (8, 5, 5.0, 0.581055),
            "A5_No_Memory": (8, 2, 2.0, 0.109375)}
MC_OOD = {"Baseline_ZeroShot_Qwen25_7B": (20, 50, 12.0143, 0.000528), "Baseline_Oracle_Qwen25_7B": (3, 12, 3.0, 0.035156),
          "A1_Dense_Only": (1, 2, 1.0, 1.0), "A2_No_Reranker": (1, 5, 1.0, 0.21875),
          "A3_No_Grader": (4, 9, 4.0, 0.266846), "A4_No_Rewrite": (0, 3, 0.0, 0.25),
          "A5_No_Memory": (0, 2, 0.0, 0.5)}


def wrong(t):
    return N if t != N else R


def from_cm(cm, ids):
    truth, pred, i = {}, {}, 0
    for ti, row in enumerate(cm):
        for pi, n in enumerate(row):
            for _ in range(n):
                truth[ids[i]], pred[ids[i]] = L3[ti], L3[pi]
                i += 1
    return truth, pred


def system_from_counts(truth, a0, n10, n01):
    """Prediction set whose correctness differs from A0 on exactly n10 + n01 claims."""
    pred = {}
    a0_right = [c for c in truth if a0[c] == truth[c]]
    a0_wrong = [c for c in truth if a0[c] != truth[c]]
    assert n10 <= len(a0_right) and n01 <= len(a0_wrong)
    flip_wrong, flip_right = set(a0_right[:n10]), set(a0_wrong[:n01])
    for c in truth:
        if c in flip_wrong:
            pred[c] = wrong(truth[c])
        elif c in flip_right:
            pred[c] = truth[c]
        else:
            pred[c] = a0[c] if a0[c] == truth[c] else wrong(truth[c])
    return pred


def rec(cid, verdict, kb_answerable=True):
    return {"claim_id": cid, "verdict": verdict, "kb_answerable": kb_answerable, "schema_failure": False,
            "ne_reason": None, "errors": [], "DUMMY": True}


def write_suite(tag, split, truth, a0, v6, mc, extra_ids=()):
    eval_dir = OUT / "eval_runs" / "v2_5"
    eval_dir.mkdir(parents=True, exist_ok=True)
    preds = {"A0_Full_Agent": a0}
    for s, (n10, n01, _, _) in mc.items():
        preds[s] = system_from_counts(truth, a0, n10, n01)
    rows = []
    for s, p in preds.items():
        with open(eval_dir / f"DUMMY_{s}_{split}.jsonl", "w", encoding="utf-8") as f:
            for cid in list(truth) + list(extra_ids):
                f.write(json.dumps(rec(cid, p.get(cid, N))) + "\n")
        ids = list(truth)
        yt, yp = [truth[c] for c in ids], [p[c] for c in ids]
        mf1, ci, ff1, nr, fn, r5, cp, fa, p95 = v6[s]
        if s != "A0_Full_Agent":  # synthetic predictions: report what they actually give
            mf1, ff1, ci = round(macro_f1(yt, yp), 4), round(f1_per_label(yt, yp, F), 4), "[DUMMY]"
        rows.append({"system": s, "split": split, "n_scored": len(ids), "recall@5": r5, "macro_f1_3class": mf1,
                     "macro_f1_ci95": ci, "f1_fake": ff1, "nei_recall": nr, "false_nei_rate": fn,
                     "citation_precision": "" if cp is None else cp, "faithfulness": "" if fa is None else fa,
                     "p95_latency_ms": p95, "api_cost_usd": 0.0, "schema_failure_rate": 0.0})
    rep = OUT / "reports"
    rep.mkdir(parents=True, exist_ok=True)
    name = "phase2_fever_" if tag == "fever" else "phase2_"
    with open(rep / f"DUMMY_{name}ablation_report.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(rep / f"DUMMY_{name}mcnemar_tests.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["comparison", "n10_a_better", "n01_b_better", "statistic", "p_value", "exact", "significant_p05"])
        for s, (n10, n01, st, p) in mc.items():
            w.writerow([f"A0 vs {s}", n10, n01, st, p, (n10 + n01) < 25, p < 0.05])


def main():
    # Gold FEVER: 150 synthetic claim IDs, 50 per class
    fever_ids = [f"FEVER_DUMMY_{i:03d}" for i in range(150)]
    truth, a0 = from_cm(CM_FEVER_A0, fever_ids)
    write_suite("fever", "fever_dev", truth, a0, V6_FEVER, MC_FEVER)
    with open(OUT / "DUMMY_fever_ext_claims_v1.jsonl", "w", encoding="utf-8") as f:
        for c in fever_ids:
            f.write(json.dumps({"claim_id": c, "source_suite": "fever", "split": "dev",
                                "audited_label": {R: "real", F: "fake", N: "nei"}[truth[c]],
                                "kb_answerable": truth[c] != N, "is_style_robustness_only": False,
                                "original_label": "DUMMY"}) + "\n")

    # OOD dev: the 125 dev claim IDs of the audit master + 25 synthetic NEI claims
    with open(PKG / "claims_audit_sheet_for_annotation.csv", newline="", encoding="utf-8-sig") as f:
        dev = [r for r in csv.DictReader(f) if r["split"] == "dev"]
    scored = [r["claim_id"] for r in dev if r["source_suite"] != "turingbench"]   # 100 provisional
    style = [r["claim_id"] for r in dev if r["source_suite"] == "turingbench"]    # 25, not scored before audit
    nei_ids = [f"NEI_DUMMY_{i:02d}" for i in range(25)]
    truth, a0 = from_cm(CM_OOD_A0, scored + nei_ids)  # 63 real + 37 fake = 100 answerable, 25 NEI
    for c in style:
        a0[c] = N
    write_suite("ood", "dev", truth, a0, V6_OOD, MC_OOD, extra_ids=style)
    suite = {r["claim_id"]: r["source_suite"] for r in dev}
    with open(OUT / "DUMMY_claims_v1.jsonl", "w", encoding="utf-8") as f:
        for c in scored + style + nei_ids:
            f.write(json.dumps({
                "claim_id": c, "split": "dev", "source_suite": suite.get(c, "fakenewsnet"),
                "audited_label": "nei" if c in nei_ids else "pending_audit",
                "kb_answerable": c not in nei_ids, "is_style_robustness_only": c in style,
                "original_label": "real" if truth.get(c) == R else ("fake" if truth.get(c) == F else "DUMMY")}) + "\n")
    print(f"DUMMY run folder written to {OUT}")


if __name__ == "__main__":
    main()
