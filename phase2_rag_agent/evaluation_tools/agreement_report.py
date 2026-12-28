"""Agreement report for two annotator CSVs (pilot or main). INFORMATIONAL ONLY.

It does NOT replace the frozen gate. The official gate is Cohen's kappa >= 0.75 overall and per
suite (compute_kappa.py / notebook Cell 3 compute_cohens_kappa). This script adds, next to kappa:
  - percent agreement
  - Gwet's AC1 (stays meaningful when almost every claim is 'nei', where kappa is undefined or near 0)
  - label mix per annotator
so the team and the project owner can see WHY a kappa gate fails under the strict two-source rule.

Standard library only. Reads files, writes nothing unless --out is given.
Usage (from Phase2_Work):
  project_python.bat agreement_report.py returned\\annotator_A_pilot_25.csv returned\\annotator_B_pilot_25.csv [--out logs\\agreement_pilot.json]
Exit: 0 report produced, 2 input problem.
"""
import argparse, csv, json, sys
from collections import Counter, defaultdict

LABELS = ("real", "fake", "nei")


def load(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    out = {}
    for r in rows:
        cid = (r.get("claim_id") or "").strip()
        lab = (r.get("label") or "").strip().lower()
        if not cid:
            raise ValueError(f"{path}: row without claim_id")
        if lab not in LABELS:
            raise ValueError(f"{path}: {cid} has label {lab!r} (must be real/fake/nei)")
        if cid in out:
            raise ValueError(f"{path}: duplicate {cid}")
        out[cid] = (lab, (r.get("source_suite") or "").strip().lower())
    return out


def cohen(a, b):
    n = len(a)
    if n == 0:
        return None
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb[k] for k in LABELS) / (n * n)
    if pe == 1:
        return None  # undefined (both used one identical label); sklearn gives NaN
    return (po - pe) / (1 - pe)


def gwet_ac1(a, b, q=len(LABELS)):
    n = len(a)
    if n == 0:
        return None
    pa = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pi = {k: (ca[k] + cb[k]) / (2 * n) for k in LABELS}
    pe = sum(p * (1 - p) for p in pi.values()) / (q - 1)
    return (pa - pe) / (1 - pe)


def block(a, b):
    n = len(a)
    k = cohen(a, b)
    return {
        "n": n,
        "percent_agreement": round(sum(x == y for x, y in zip(a, b)) / n, 4) if n else None,
        "cohen_kappa": None if k is None else round(k, 4),
        "cohen_kappa_status": "undefined (fails the frozen gate)" if k is None else ("passes 0.75" if k >= 0.75 else "below 0.75"),
        "gwet_ac1": None if n == 0 else round(gwet_ac1(a, b), 4),
        "labels_A": dict(Counter(a)),
        "labels_B": dict(Counter(b)),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("a_csv"); ap.add_argument("b_csv"); ap.add_argument("--out")
    args = ap.parse_args()
    try:
        A, B = load(args.a_csv), load(args.b_csv)
    except (OSError, ValueError) as e:
        print("STOP:", e); return 2
    if set(A) != set(B):
        print("STOP: the two files do not contain the same claim_ids"); return 2
    ids = sorted(A)
    suites = defaultdict(list)
    for c in ids:
        suites[A[c][1] or B[c][1]].append(c)
    report = {"scope": "INFORMATIONAL - the official gate is Cohen's kappa >= 0.75 (frozen notebook)",
              "overall": block([A[c][0] for c in ids], [B[c][0] for c in ids]),
              "per_suite": {s: block([A[c][0] for c in cs], [B[c][0] for c in cs]) for s, cs in sorted(suites.items())},
              "disagreements": [{"claim_id": c, "suite": A[c][1], "A": A[c][0], "B": B[c][0]} for c in ids if A[c][0] != B[c][0]]}
    o = report["overall"]
    print(f"OVERALL n={o['n']}  agreement={o['percent_agreement']}  kappa={o['cohen_kappa']} ({o['cohen_kappa_status']})  AC1={o['gwet_ac1']}")
    print(f"  labels A={o['labels_A']}  B={o['labels_B']}")
    for s, r in report["per_suite"].items():
        print(f"  {s:22s} n={r['n']:3d} agree={r['percent_agreement']} kappa={r['cohen_kappa']} AC1={r['gwet_ac1']}")
    print(f"Disagreements: {len(report['disagreements'])}")
    for d in report["disagreements"]:
        print(f"  {d['claim_id']} ({d['suite']}): A={d['A']} B={d['B']}")
    print("NOTE: informational only. Do not use AC1 to pass the gate without a written exception from the project owner.")
    if args.out:
        with open(args.out, "x", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
