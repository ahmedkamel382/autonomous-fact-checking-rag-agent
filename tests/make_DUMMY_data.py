#!/usr/bin/env python3
"""Build DUMMY annotator files to test the coordinator scripts. NOT REAL LABELS.

Every label here is drawn by a seeded random generator. Nothing in this folder
may be used for any reported number, sent to the team, or uploaded to Drive.
Every file written has "DUMMY" in its name, and every rationale starts with
"DUMMY".

Reads (never writes) the package:
  ..\\..\\Phase2_Human_Audit_Package\\team_send\\annotator_A_pilot_25.csv  (and B, fallback, main_400)
  ..\\..\\Phase2_Human_Audit_Package\\team_send\\kb_lookup_bundle.zip       (doc_id list only)

Writes only inside this _selftest folder:
  DUMMY_returned\\                          passing scenario (pilot passes, fallback fails, full passes)
  DUMMY_returned_FAIL_all_nei_liar\\        both annotators label every liar claim nei -> undefined kappa
  DUMMY_returned_FAIL_invalid_label\\       B wrote "true" instead of real/fake/nei
  DUMMY_returned_FAIL_missing_row\\         A's 400-claim file lacks one claim
  DUMMY_returned_FAIL_open_disagreement\\   no adjudication file -> disagreements left open
Then, after run_full_audit_check.bat has built the passing sheet, run
  python make_DUMMY_data.py --craft-completed
to write hand-broken completed sheets that only preflight_check.py can catch.

Standard library only. Run from anywhere:  python -B make_DUMMY_data.py
"""

import argparse
import csv
import json
import random
import shutil
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
PKG = HERE.parent.parent / "Phase2_Human_Audit_Package"
TEAM = PKG / "team_send"
SEED = 20261218
LABELS = ("real", "fake", "nei")


def read(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def write(path, rows, cols):
    assert "DUMMY" in path.name, f"refusing to write a non-DUMMY file name: {path}"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def kb_doc_ids():
    bundle = TEAM / "kb_lookup_bundle.zip"
    ids = []
    with zipfile.ZipFile(bundle) as z:
        name = next(n for n in z.namelist() if n.endswith("kb_v1/documents.jsonl"))
        for line in z.open(name):
            ids.append(json.loads(line)["doc_id"])
    return ids


def fill(rows, labels, rng, doc_ids, who):
    """Return copies of the blank annotator rows with DUMMY labels filled in."""
    out = []
    for r, lab in zip(rows, labels):
        r = dict(r)
        r["label"] = lab
        n_docs = 2 if lab in ("real", "fake") else rng.choice((0, 1))
        r["gold_doc_ids"] = ";".join(rng.sample(doc_ids, n_docs))
        r["rationale"] = f"DUMMY {who} random label for script testing - not a real annotation"
        out.append(r)
    return out


def draw_a(rows, rng):
    # nei-heavy mix, roughly what the strict two-source rule is expected to produce
    return [rng.choices(LABELS, weights=(25, 20, 55))[0] for _ in rows]


def draw_b(a_labels, rng, flip_rate):
    out = []
    for lab in a_labels:
        if rng.random() < flip_rate:
            out.append(rng.choice([x for x in LABELS if x != lab]))
        else:
            out.append(lab)
    return out


def scenario(folder, files, rng, doc_ids, flip_main=0.06, mutate=None, adjudicate=True):
    """files: dict kind -> (A blank rows, B blank rows, cols)."""
    folder.mkdir(parents=True, exist_ok=True)
    produced = {}
    for kind, (a_rows, b_rows, cols) in files.items():
        a_lab = draw_a(a_rows, rng)
        flip = {"pilot": 0.04, "fallback": 0.60, "main_400": flip_main}[kind]
        b_lab = draw_b(a_lab, rng, flip)
        if mutate:
            a_lab, b_lab = mutate(kind, a_rows, a_lab, b_lab)
        a_out = fill(a_rows, a_lab, rng, doc_ids, "A")
        b_out = fill(b_rows, b_lab, rng, doc_ids, "B")
        produced[kind] = (a_out, b_out)
        n = "25" if kind in ("pilot", "fallback") else "400"
        base = kind if kind != "main_400" else "main"
        write(folder / f"DUMMY_annotator_A_{base}_{n}.csv", a_out, cols)
        write(folder / f"DUMMY_annotator_B_{base}_{n}.csv", b_out, cols)
    if adjudicate:
        adj = []
        for kind in ("pilot", "main_400"):
            if kind not in produced:
                continue
            for a, b in zip(*produced[kind]):
                if a["label"] != b["label"]:
                    lab = rng.choice((a["label"], b["label"]))
                    gold = a["gold_doc_ids"] if lab == a["label"] else b["gold_doc_ids"]
                    adj.append({"claim_id": a["claim_id"], "adjudicated_label": lab,
                                "adjudicated_gold_doc_ids": gold})
        write(folder / "DUMMY_adjudication.csv", adj,
              ["claim_id", "adjudicated_label", "adjudicated_gold_doc_ids"])
    return produced


def build_returned():
    rng = random.Random(SEED)
    doc_ids = kb_doc_ids()
    sheets = {}
    for kind, a_name, b_name in (
        ("pilot", "annotator_A_pilot_25.csv", "annotator_B_pilot_25.csv"),
        ("fallback", "after_pilot/annotator_A_fallback_25.csv", "after_pilot/annotator_B_fallback_25.csv"),
        ("main_400", "after_pilot/annotator_A_main_400.csv", "after_pilot/annotator_B_main_400.csv"),
    ):
        a = read(TEAM / a_name)
        b = read(TEAM / b_name)
        assert [r["claim_id"] for r in a] == [r["claim_id"] for r in b], kind
        sheets[kind] = (a, b, list(a[0].keys()))

    # 1) passing scenario
    scenario(HERE / "DUMMY_returned", sheets, rng, doc_ids)

    full_only = {k: sheets[k] for k in ("pilot", "main_400")}

    # 2) every liar claim labelled nei by both annotators -> kappa undefined in that suite
    def all_nei_liar(kind, a_rows, a_lab, b_lab):
        for i, r in enumerate(a_rows):
            if r["source_suite"] == "liar":
                a_lab[i] = b_lab[i] = "nei"
        return a_lab, b_lab
    scenario(HERE / "DUMMY_returned_FAIL_all_nei_liar", full_only, rng, doc_ids, mutate=all_nei_liar)

    # 3) invalid label written by B
    def invalid(kind, a_rows, a_lab, b_lab):
        if kind == "main_400":
            b_lab[7] = "true"
        return a_lab, b_lab
    scenario(HERE / "DUMMY_returned_FAIL_invalid_label", full_only, rng, doc_ids, mutate=invalid,
             adjudicate=False)

    # 4) A's 400-claim file is missing one row
    d = HERE / "DUMMY_returned_FAIL_missing_row"
    scenario(d, full_only, rng, doc_ids)
    p = d / "DUMMY_annotator_A_main_400.csv"
    rows = read(p)
    dropped = rows.pop(123)["claim_id"]
    write(p, rows, list(rows[0].keys()))
    print(f"missing_row scenario: dropped {dropped} from {p.name}")

    # 5) no adjudication -> open disagreements
    scenario(HERE / "DUMMY_returned_FAIL_open_disagreement", full_only, rng, doc_ids, adjudicate=False)
    print("DUMMY returned files written under", HERE)


def craft_completed():
    """Hand-break the passing DUMMY completed sheet in ways combine_annotations.py would never produce."""
    src = HERE / "DUMMY_returned" / "DUMMY_out" / "DUMMY_claims_audit_sheet_completed.csv"
    if not src.exists():
        sys.exit(f"Run run_full_audit_check.bat on DUMMY_returned first; missing {src}")
    rows = read(src)
    cols = list(rows[0].keys())
    out = HERE / "DUMMY_crafted"

    r = [dict(x) for x in rows]
    r[10]["annotator_b_label"] = "Real "  # still valid after strip/lower -> must PASS that check
    r[11]["annotator_a_label"] = "maybe"
    write(out / "DUMMY_completed_FAIL_invalid_label.csv", r, cols)

    r = [dict(x) for x in rows]
    gone = r.pop(200)["claim_id"]
    write(out / "DUMMY_completed_FAIL_missing_row.csv", r, cols)

    r = [dict(x) for x in rows]
    r.append(dict(r[5]))
    write(out / "DUMMY_completed_FAIL_duplicate_row.csv", r, cols)

    r = [dict(x) for x in rows]
    blanked = 0
    for x in r:  # simulate building the sheet by hand, without combine_annotations.py
        if x["annotator_a_label"] == x["annotator_b_label"] and x["annotator_a_gold_doc_ids"]:
            x["adjudicated_gold_doc_ids"] = ""
            blanked += 1
    write(out / "DUMMY_completed_FAIL_agreed_rows_no_gold.csv", r, cols)

    r = [dict(x) for x in rows]
    for x in r:
        if x["annotator_a_label"] != x["annotator_b_label"]:
            x["adjudicated_label"] = ""
            break
    write(out / "DUMMY_completed_FAIL_unadjudicated.csv", r, cols)

    r = [dict(x) for x in rows]
    for x in r:
        if x["adjudicated_gold_doc_ids"]:
            x["adjudicated_gold_doc_ids"] += ";doc_wiki_DUMMYnotinkb"
            break
    write(out / "DUMMY_completed_FAIL_unknown_doc_id.csv", r, cols)

    print(f"crafted sheets in {out} (missing row {gone}; {blanked} agreed rows blanked)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--craft-completed", action="store_true")
    args = ap.parse_args()
    if not PKG.exists():
        sys.exit(f"Package folder not found: {PKG}")
    craft_completed() if args.craft_completed else build_returned()
