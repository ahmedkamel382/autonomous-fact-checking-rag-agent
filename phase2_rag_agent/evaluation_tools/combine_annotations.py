#!/usr/bin/env python3
"""Coordinator-only helper: combine the annotators' returned CSVs (package v3).

Standard library only. Run it from the package folder.

1) Pilot (after A and B return their pilot files):
   python combine_annotations.py pilot --a A_pilot.csv --b B_pilot.csv --out pilot_completed.csv
   python compute_kappa.py --csv pilot_completed.csv --pilot --expect 25

2) Full set (after A and B return the 400-claim files; the pilot labels are reused):
   python combine_annotations.py full \
       --a A_pilot.csv A_main_400.csv --b B_pilot.csv B_main_400.csv \
       --out claims_audit_sheet_completed.csv
   python compute_kappa.py --csv claims_audit_sheet_completed.csv --expect 425
   After adjudication, re-run with  --adjudication adjudication.csv
   (columns: claim_id, adjudicated_label, adjudicated_gold_doc_ids).

Gold-evidence workaround for the frozen notebook merge:
For rows where A and B AGREE, `adjudicated_label` is left blank and A's
`gold_doc_ids` are copied into `adjudicated_gold_doc_ids`. The notebook reads
`adjudicated_gold_doc_ids` first; when that cell is empty pandas returns NaN and
the agreed row would otherwise get no gold evidence at all.
"""

import argparse
import csv
import sys
from pathlib import Path

LABELS = ("real", "fake", "nei")
HERE = Path(__file__).resolve().parent
MASTER = HERE / "claims_audit_sheet_for_annotation.csv"
FIXED = ("claim_id", "source_suite", "split", "claim_text", "entities", "is_style_robustness_only")


def read(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def load_annotator(paths, who, master_by_id):
    out = {}
    for p in paths:
        for r in read(p):
            cid = (r.get("claim_id") or "").strip()
            if cid not in master_by_id:
                sys.exit(f"{who}: {p}: claim_id {cid!r} is not in the 425-claim sheet")
            if cid in out:
                sys.exit(f"{who}: claim {cid} appears twice across {', '.join(map(str, paths))}")
            m = master_by_id[cid]
            for col in FIXED:
                if col in r and (r[col] or "").strip() != (m[col] or "").strip():
                    sys.exit(f"{who}: {p}: column {col!r} was edited for {cid}; only label, "
                             "gold_doc_ids and rationale may be changed")
            lab = (r.get("label") or "").strip().lower()
            if lab not in LABELS:
                sys.exit(f"{who}: {p}: claim {cid} has label {r.get('label')!r}; use real, fake or nei")
            out[cid] = {
                "label": lab,
                "gold": ";".join(g.strip() for g in (r.get("gold_doc_ids") or "").split(";") if g.strip()),
                "rationale": (r.get("rationale") or "").strip(),
            }
    return out


def write(path, rows, cols):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("pilot", "full"))
    ap.add_argument("--a", nargs="+", required=True, type=Path, help="Annotator A file(s)")
    ap.add_argument("--b", nargs="+", required=True, type=Path, help="Annotator B file(s)")
    ap.add_argument("--adjudication", type=Path, default=None)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()

    master = read(MASTER)
    cols = list(master[0].keys())
    by_id = {r["claim_id"]: r for r in master}
    a = load_annotator(args.a, "Annotator A", by_id)
    b = load_annotator(args.b, "Annotator B", by_id)
    if set(a) != set(b):
        sys.exit(f"A and B labelled different claims: only A={sorted(set(a) - set(b))[:10]} "
                 f"only B={sorted(set(b) - set(a))[:10]}")
    if args.mode == "full" and len(a) != len(master):
        missing = [c for c in by_id if c not in a]
        sys.exit(f"Full mode needs all {len(master)} claims; {len(missing)} missing, e.g. {missing[:10]}")

    adj = {}
    if args.adjudication:
        for r in read(args.adjudication):
            cid = (r.get("claim_id") or "").strip()
            lab = (r.get("adjudicated_label") or "").strip().lower()
            if cid not in a:
                sys.exit(f"Adjudication: unknown claim_id {cid!r}")
            if lab not in LABELS:
                sys.exit(f"Adjudication: claim {cid} has label {r.get('adjudicated_label')!r}")
            if a[cid]["label"] == b[cid]["label"]:
                sys.exit(f"Adjudication: claim {cid} is not a disagreement; do not adjudicate agreed rows")
            adj[cid] = (lab, (r.get("adjudicated_gold_doc_ids") or "").strip())

    rows, pending = [], []
    for m in master:
        cid = m["claim_id"]
        if cid not in a:
            continue
        row = dict(m)
        row.update({
            "annotator_a_label": a[cid]["label"], "annotator_a_gold_doc_ids": a[cid]["gold"],
            "annotator_a_rationale": a[cid]["rationale"],
            "annotator_b_label": b[cid]["label"], "annotator_b_gold_doc_ids": b[cid]["gold"],
            "annotator_b_rationale": b[cid]["rationale"],
            "adjudicated_label": "", "adjudicated_gold_doc_ids": "",
        })
        if a[cid]["label"] == b[cid]["label"]:
            row["adjudicated_gold_doc_ids"] = a[cid]["gold"]      # workaround, label stays blank
        elif cid in adj:
            row["adjudicated_label"], row["adjudicated_gold_doc_ids"] = adj[cid]
        else:
            pending.append(cid)
        rows.append(row)

    write(args.out, rows, cols)
    agree = sum(1 for r in rows if r["annotator_a_label"] == r["annotator_b_label"])
    print(f"Wrote {args.out} with {len(rows)} rows ({agree} agreed, {len(rows) - agree} disagreements).")
    if pending:
        print(f"{len(pending)} disagreements still need adjudication: {', '.join(pending)}")
        if args.mode == "full":
            print("Do NOT run the notebook merge yet; unadjudicated disagreements stay 'pending_audit'.")


if __name__ == "__main__":
    main()
