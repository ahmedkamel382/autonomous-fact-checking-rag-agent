#!/usr/bin/env python3
"""DUMMY inputs and DUMMY ratings to test the grounding spot-check scripts. NOT REAL RATINGS.

step 1 (default): write DUMMY traces / claims / notebook-style spot-check CSV to _selftest/DUMMY_grounding/
step 2 (--rate):  fill the two DUMMY rater sheets with seeded random answers (+ one invalid copy) and a
                  DUMMY adjudication file resolving every disagreement.
"""

import argparse
import csv
import json
import random
from pathlib import Path

D = Path(__file__).resolve().parent / "DUMMY_grounding"
LAB = ["real"] * 50 + ["fake"] * 50 + ["nei"] * 50


def build():
    rng = random.Random(7)
    D.mkdir(parents=True, exist_ok=True)
    with open(D / "DUMMY_fever_claims.jsonl", "w", encoding="utf-8") as fc, \
            open(D / "DUMMY_fever_traces.jsonl", "w", encoding="utf-8") as ft:
        for i, lab in enumerate(LAB):
            cid = f"FEVER_DUMMY_{i:03d}"
            fc.write(json.dumps({"claim_id": cid, "claim_text": f"DUMMY claim number {i}.", "audited_label": lab}) + "\n")
            v = {"real": "Real", "fake": "Fake", "nei": "Not Enough Info"}[lab] if rng.random() < .8 else "Not Enough Info"
            n = 0 if v == "Not Enough Info" else rng.randint(1, 4)
            cits = [{"chunk_id": f"doc_DUMMY_{i}_{k}::c0", "doc_id": f"doc_DUMMY_{i}_{k}", "title": f"DUMMY title {k}"} for k in range(n)]
            ft.write(json.dumps({"claim_id": cid, "source_suite": "fever", "verdict": v, "summary": "DUMMY summary",
                                 "citations": cits, "judge": {"faithful": rng.random() < .9,
                                 "citation_supported_count": rng.randint(0, n), "total_citations_checked": n}}) + "\n")
    with open(D / "DUMMY_human_grounding_spotcheck_fever_100.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["claim_id", "source_suite", "verdict"])
        for i in range(100):  # the notebook takes the first 100 records
            w.writerow([f"FEVER_DUMMY_{i:03d}", "fever", ""])
    print("DUMMY grounding inputs written to", D)


def rate():
    rng = random.Random(11)
    out = D / "out"
    r1 = list(csv.DictReader(open(out / "DUMMY_grounding_fever_RATER1.csv", encoding="utf-8")))
    cols = list(r1[0].keys())
    a, b = [], []
    for r in r1:
        n = int(r["n_citations"])
        x = dict(r, faithful="yes" if rng.random() < .85 else "no",
                 supported_citations="" if n == 0 else str(rng.randint(max(0, n - 1), n)), note="DUMMY")
        y = dict(x)
        if rng.random() < .08:
            y["faithful"] = "no" if x["faithful"] == "yes" else "yes"
        if n and rng.random() < .08:
            y["supported_citations"] = str(max(0, int(x["supported_citations"]) - 1))
        a.append(x)
        b.append(y)
    for name, rows in (("DUMMY_RATED_fever_RATER1.csv", a), ("DUMMY_RATED_fever_RATER2.csv", b)):
        with open(out / name, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            w.writerows(rows)
    bad = [dict(r) for r in b]
    bad[3]["faithful"] = "maybe"
    with open(out / "DUMMY_RATED_fever_RATER2_INVALID.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(bad)
    with open(out / "DUMMY_grounding_fever_adjudication.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["item_id", "adjudicated_faithful", "adjudicated_supported_citations"])
        for x, y in zip(a, b):
            if x["faithful"] != y["faithful"] or x["supported_citations"] != y["supported_citations"]:
                w.writerow([x["item_id"], x["faithful"], x["supported_citations"]])
    print("DUMMY ratings written to", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rate", action="store_true")
    rate() if ap.parse_args().rate else build()
