#!/usr/bin/env python3
"""Cohen's kappa for blind annotation: overall and per OOD suite (package v3).

Default mode (strict, used for the full 425-claim merge): overall AND every
suite must reach --min-kappa. Strict mode mirrors the notebook merge
(`merge_human_audit_annotations`, sklearn `cohen_kappa_score`):
  * a suite where both annotators used one single identical label has an
    undefined kappa (sklearn returns NaN) and therefore FAILS, exactly as it
    would in the notebook;
  * any filled label that is not real/fake/nei FAILS (the notebook would treat
    it as an extra class instead of skipping it).

--pilot mode: only overall kappa gates; per-suite kappa is printed for
information only because 5 claims per suite is statistically unreliable.
Every disagreeing claim_id is listed for manual review.

Percent agreement and label counts are printed next to every kappa so that a
low kappa caused by a very skewed label mix (e.g. almost all `nei`) is visible.
They are reported for information only; the gate is kappa.

Usage:
  python compute_kappa.py --csv pilot_completed.csv --pilot --expect 25
  python compute_kappa.py --csv claims_audit_sheet_completed.csv --expect 425

Requires columns: claim_id, source_suite, annotator_a_label, annotator_b_label.
Exit code 1 if the active gate fails.
"""

import argparse
import csv
import sys
from collections import Counter

LABELS = ("real", "fake", "nei")
SUITES = ("fakenewsnet", "polyglot_fake_facts", "coaid", "turingbench", "liar")


def cohen_kappa(pairs):
    """Unweighted Cohen's kappa. Returns None when undefined (no rows, or both
    raters used one identical label everywhere, where sklearn gives NaN)."""
    n = len(pairs)
    if n == 0:
        return None
    po = sum(1 for a, b in pairs if a == b) / n
    pa = {lab: sum(1 for a, _ in pairs if a == lab) / n for lab in LABELS}
    pb = {lab: sum(1 for _, b in pairs if b == lab) / n for lab in LABELS}
    pe = sum(pa[lab] * pb[lab] for lab in LABELS)
    if abs(1.0 - pe) < 1e-12:
        return None
    return (po - pe) / (1.0 - pe)


def agreement(pairs):
    return None if not pairs else sum(1 for a, b in pairs if a == b) / len(pairs)


def fmt(x, pct=False):
    if x is None:
        return "undefined"
    return f"{x * 100:5.1f}%" if pct else f"{x:.4f}"


def mix(pairs):
    c = Counter(a for a, _ in pairs) + Counter(b for _, b in pairs)
    return " ".join(f"{lab}={c.get(lab, 0)}" for lab in LABELS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--min-kappa", type=float, default=0.75)
    ap.add_argument("--expect", type=int, default=None,
                    help="Expected number of labelled rows; a different count fails the gate")
    ap.add_argument("--pilot", action="store_true", help="Gate on overall kappa only")
    args = ap.parse_args()

    groups = {s: [] for s in SUITES}
    all_pairs, disagreements, invalid, unknown_suite = [], [], [], []
    blank = 0
    with open(args.csv, newline="", encoding="utf-8-sig") as f:
        for idx, row in enumerate(csv.DictReader(f), 1):
            a = (row.get("annotator_a_label") or "").strip().lower()
            b = (row.get("annotator_b_label") or "").strip().lower()
            suite = (row.get("source_suite") or "").strip().lower()
            cid = (row.get("claim_id") or f"row_{idx}").strip()
            if not a or not b:
                blank += 1
                continue
            if a not in LABELS or b not in LABELS:
                invalid.append((cid, a, b))
                continue
            if suite not in groups:
                unknown_suite.append((cid, suite))
                continue
            all_pairs.append((a, b))
            groups[suite].append((a, b))
            if a != b:
                disagreements.append((cid, suite, a, b))

    problems = []
    print(f"Labelled rows used: {len(all_pairs)}  (blank: {blank}, invalid label: {len(invalid)}, "
          f"unknown suite: {len(unknown_suite)})")
    for cid, a, b in invalid:
        print(f"  INVALID LABEL  {cid}: A={a!r} B={b!r}  (allowed: real, fake, nei)")
    for cid, suite in unknown_suite:
        print(f"  UNKNOWN SUITE  {cid}: {suite!r}")
    if invalid:
        problems.append("invalid labels")
    if unknown_suite:
        problems.append("unknown suite names")
    if args.expect is not None and len(all_pairs) != args.expect:
        print(f"ERROR: expected {args.expect} labelled rows, got {len(all_pairs)}")
        problems.append("row count")

    overall = cohen_kappa(all_pairs)
    print(f"\n{'':19s}   n   kappa      agreement  label mix (A+B)")
    print(f"{'overall':19s} {len(all_pairs):3d}  {fmt(overall):9s}  {fmt(agreement(all_pairs), True):9s}  {mix(all_pairs)}")
    per_suite = {}
    for suite in SUITES:
        pairs = groups[suite]
        k = cohen_kappa(pairs)
        per_suite[suite] = k
        print(f"{suite:19s} {len(pairs):3d}  {fmt(k):9s}  {fmt(agreement(pairs), True):9s}  {mix(pairs)}")

    print(f"\nDisagreeing claims ({len(disagreements)}):")
    if not disagreements:
        print("  none")
    for cid, suite, a, b in disagreements:
        print(f"  - {cid} | {suite} | A={a} | B={b}")

    if args.pilot:
        print("\nPILOT MODE: per-suite kappa on 5 claims is statistically unreliable;")
        print("it is reported for information only and does NOT gate the pilot.")
        if overall is None or overall < args.min_kappa:
            problems.append("overall")
        if problems:
            print(f"\nGATE FAILED (pilot: overall kappa >= {args.min_kappa}): {', '.join(problems)}")
            return 1
        print(f"\nGATE PASSED (pilot: overall kappa >= {args.min_kappa})")
        return 0

    if overall is None or overall < args.min_kappa:
        problems.append("overall")
    for name, k in per_suite.items():
        if k is None:
            print(f"NOTE: kappa for {name} is undefined (no rows, or both annotators used one identical "
                  "label throughout). The notebook merge returns NaN here and fails, so this fails too.")
            problems.append(name)
        elif k < args.min_kappa:
            problems.append(name)
    if problems:
        print(f"\nGATE FAILED (strict: kappa >= {args.min_kappa}): {', '.join(problems)}")
        return 1
    print(f"\nGATE PASSED (strict: overall and all 5 suites >= {args.min_kappa})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
