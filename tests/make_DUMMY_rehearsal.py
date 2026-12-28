"""DUMMY test data for check_rehearsal.py - never a reported number.

Derives, from the saved v6 notebook outputs, what a correct rehearsal would print
(kb_v1 + eval_runs restored, KB loaded not rebuilt, every system resumed 150/150 in 0.00 min)
and a broken one (audit file restored, KB rebuilt, C4 index, floor -4.48, a live system, A0 changed).
Writes into _selftest/DUMMY_rehearsal/:
  DUMMY_rehearsal_PASS.ipynb, DUMMY_rehearsal_FAIL.ipynb, DUMMY_metrics_PASS.json, DUMMY_metrics_FAIL.json
"""
import copy
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
sys.path.insert(0, str(WORK))
import check_rehearsal as cr  # noqa: E402

SRC = WORK / "02_phase2_rag_agent_v6.ipynb"
OUT = HERE / "DUMMY_rehearsal"
OUT.mkdir(exist_ok=True)
SPLIT = {"SUITE B": "fever_dev", "SUITE A": "dev"}


def text_of(cell):
    return "".join("".join(o.get("text", "")) for o in cell.get("outputs", []) if o.get("output_type") == "stream")


def set_text(cell, text):
    cell["outputs"] = [{"output_type": "stream", "name": "stdout", "text": text.splitlines(keepends=True)}]


def pass_variant(nb):
    nb = copy.deepcopy(nb)
    for c in nb["cells"]:
        if c.get("cell_type") != "code":
            continue
        t = text_of(c)
        if "[DRIVE RESTORE] Restored prior" in t:
            t = "\n".join(ln for ln in t.splitlines() if "Skipping legacy" not in ln) + "\n"
            t = re.sub(r"\[DRIVE RESTORE\] Restored prior v2\.5\.0 session artifacts: \[.*\]",
                       "[DRIVE RESTORE] Restored prior v2.5.0 session artifacts: ['claims_v1.jsonl', 'claims_v1_manifest.json', "
                       "'claims_audit_sheet.csv', 'source_row_id_blocklist.json', 'evidence_removed_exclusions.json', "
                       "'fever_ext_claims_v1.jsonl', 'fever_ext_manifest.json', 'raw_cache/', 'eval_runs/v2_5/', 'kb_v1/ (3477 docs)']", t)
            set_text(c, t)
        elif "[KB_V1 READY]" in t:
            ready = [ln for ln in t.splitlines() if "[KB_V1 READY]" in ln][-1]
            set_text(c, "[KB] Loading frozen v2.5.0 kb_v1 from /content/phase2_rag_agent/kb_v1/documents.jsonl ...\n" + ready + "\n")
        elif "[DONE:" in t:
            lines = []
            for ln in t.splitlines():
                if ln.startswith("[RESUME]"):
                    continue
                m = re.match(r"\[DONE:(SUITE [AB]).*?:(\w+)\s*\]\s+[\d.]+ min", ln)
                if m:
                    lines.append(f"[RESUME] {m.group(2)} ({SPLIT[m.group(1)]}): found 150/150 clean completed claims.")
                    ln = re.sub(r"\]\s+[\d.]+ min", "]  0.00 min", ln, count=1)
                lines.append(ln)
            set_text(c, "\n".join(lines) + "\n")
    return nb


def fail_variant(nb):
    nb = copy.deepcopy(nb)
    for c in nb["cells"]:
        if c.get("cell_type") != "code":
            continue
        t = text_of(c)
        if "[DRIVE RESTORE] Restored prior" in t:
            t = t.replace("'claims_audit_sheet.csv',", "'claims_audit_sheet.csv', 'claims_audit_sheet_completed.csv',")
        if "[KB_V1 READY]" in t:
            t = "[KB:WIKI Stage 1A] Full exact/seed articles:   0%|  | 0/146\n" + t
        t = t.replace("[LOCKED INDEX] kb_v1_c1_baai_bge_small_en_v1_5 | chunks=25,020 | max_tok=323 | sha256=cacc75fde9ee0257",
                      "[LOCKED INDEX] kb_v1_c4_baai_bge_small_en_v1_5 | chunks=31,002 | max_tok=350 | sha256=0123456789abcdef")
        t = t.replace("fast_fail_floor=-4.50", "fast_fail_floor=-4.48")
        if "[DONE:" in t:
            t = t.replace("A0_Full_Agent           0.8095 [0.7395, 0.8676]", "A0_Full_Agent           0.8000 [0.7395, 0.8676]")
            t = re.sub(r"(\[DONE:SUITE A[^\]]*:A3_No_Grader\s*\])\s+0\.00 min", r"\1  3.10 min", t, count=1)
        if t != text_of(c):
            set_text(c, t)
    return nb


def metrics_from_reference(ref_rows, ref_mcs):
    d = {"label": "DUMMY", "fever": {}, "ood": {}, "fever_mcnemar": {}, "ood_mcnemar": {},
         "gates": {"min_passed": 9, "stretch_passed": 7}, "crosscheck_ood": {"provisional_labels": 100}}
    for (suite, s), r in ref_rows.items():
        d[suite][cr.SHORT[s]] = {"system": s, "macro_f1_3class": float(r["macro_f1"]), "macro_f1_ci95": r["ci"],
                                 "f1_fake": float(r["f1_fake"]), "nei_recall": float(r["nei_recall"]),
                                 "false_nei_rate": float(r["false_nei"]), "p95_latency_ms": float(r["p95"])}
    for (suite, s), (n10, n01, stat, p) in ref_mcs.items():
        key = f"A0_vs_{'ZeroShot' if 'ZeroShot' in s else 'Oracle' if 'Oracle' in s else s}"
        d[f"{suite}_mcnemar"][key] = {"n10_a_better": float(n10), "n01_b_better": float(n01),
                                      "statistic": float(stat), "p_value": float(p)}
    return d


nb = json.loads(SRC.read_text(encoding="utf-8"))
passed = pass_variant(nb)
(OUT / "DUMMY_rehearsal_PASS.ipynb").write_text(json.dumps(passed), encoding="utf-8")
(OUT / "DUMMY_rehearsal_FAIL.ipynb").write_text(json.dumps(fail_variant(passed)), encoding="utf-8")
rows, mcs = cr.parse_results("\n".join(c["text"] for c in cr.cell_texts(SRC)))
m = metrics_from_reference(rows, mcs)
(OUT / "DUMMY_metrics_PASS.json").write_text(json.dumps(m, indent=1), encoding="utf-8")
m["fever"]["A0"]["macro_f1_3class"] = 0.8000
m["ood_mcnemar"]["A0_vs_ZeroShot"]["n01_b_better"] = 49.0
m["gates"]["min_passed"] = 8
(OUT / "DUMMY_metrics_FAIL.json").write_text(json.dumps(m, indent=1), encoding="utf-8")
print("wrote", sorted(p.name for p in OUT.iterdir()))
