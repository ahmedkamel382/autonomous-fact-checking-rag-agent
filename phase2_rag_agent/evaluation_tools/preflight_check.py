#!/usr/bin/env python3
"""Read-only preflight for claims_audit_sheet_completed.csv (standard library only).

Run this before the sheet goes anywhere near the notebook. It never writes a file.

    python -B preflight_check.py --csv audit_out\\full_<timestamp>\\claims_audit_sheet_completed.csv

Checks (each FAIL is listed with its reason; exit code 0 = PASS, 1 = FAIL, 2 = cannot read):
  1. exactly 425 data rows, same columns as the master sheet
  2. every claim_id of claims_audit_sheet_for_annotation.csv present exactly once, no extra IDs
  3. fixed columns (suite, split, claim text, entities, style flag) unchanged vs the master
  4. annotator_a_label / annotator_b_label filled and in {real, fake, nei};
     adjudicated_label blank or in {real, fake, nei}
  5. every A/B disagreement has an adjudicated_label (no open disagreements)
  6. agreed rows have a blank adjudicated_label (combine_annotations.py never fills it there)
  7. agreed rows: adjudicated_gold_doc_ids holds A's gold_doc_ids (the copy that stops the
     frozen merge from losing gold evidence); FAIL if A listed IDs but the cell is empty
  8. gold doc IDs exist in kb_v1 (read from kb_lookup_bundle.zip; a skipped check fails sign-off)
  9. strict Cohen's kappa A vs B: overall AND each of the 5 suites >= 0.75;
     undefined kappa (one identical label everywhere, or no rows) = FAIL, like sklearn NaN
Information printed (not gates): percent agreement, label mix, final-label counts,
adjudicated vs double-checked counts taken from the CSV (the frozen merge marks every row
'adjudicated'), a *candidate* one-source
bucket (final nei with exactly one gold ID) per suite — confirm it from the rationales.
"""

import argparse
import csv
import json
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

LABELS = ("real", "fake", "nei")
SUITES = ("fakenewsnet", "polyglot_fake_facts", "coaid", "turingbench", "liar")
FIXED = ("source_suite", "split", "claim_text", "entities", "is_style_robustness_only")
HERE = Path(__file__).resolve().parent
PKG = HERE.parent / "Phase2_Human_Audit_Package"
DEFAULT_MASTER = PKG / "claims_audit_sheet_for_annotation.csv"
DEFAULT_KB_ZIP = PKG / "team_send" / "kb_lookup_bundle.zip"
EXPECTED_ROWS = 425


def norm(x):
    return (x or "").strip()


def lab(x):
    return norm(x).lower()


def ids(x):
    return [g.strip() for g in norm(x).split(";") if g.strip()]


def evidence_error(label, gold):
    # Necessary conditions only. Humans check syndication, datelines and study independence.
    if len(gold) != len(set(gold)):
        return "duplicate evidence ID"
    if label in ("real","fake"):
        sources = {"wikimedia" if g.startswith(("doc_wiki_","doc_wikinews_")) else g for g in gold}
        if len(sources) < 2:
            return "needs two potentially independent sources (Wikimedia counts once)"
    return None


def cohen_kappa(pairs):
    """Unweighted kappa; None when undefined (sklearn would return NaN)."""
    n = len(pairs)
    if n == 0:
        return None
    po = sum(a == b for a, b in pairs) / n
    pe = sum((sum(a == l for a, _ in pairs) / n) * (sum(b == l for _, b in pairs) / n) for l in LABELS)
    if abs(1.0 - pe) < 1e-12:
        return None
    return (po - pe) / (1.0 - pe)


def load_kb_ids(zip_path):
    with zipfile.ZipFile(zip_path) as z:
        name = next(n for n in z.namelist() if n.endswith("kb_v1/documents.jsonl"))
        return {json.loads(line)["doc_id"] for line in z.open(name)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", required=True, type=Path)
    ap.add_argument("--master", type=Path, default=DEFAULT_MASTER)
    ap.add_argument("--kb-zip", type=Path, default=DEFAULT_KB_ZIP)
    ap.add_argument("--no-kb", action="store_true", help="skip the doc-ID existence check")
    ap.add_argument("--min-kappa", type=float, default=0.75)
    args = ap.parse_args()

    fails, warns = [], []

    def fail(msg):
        fails.append(msg)

    try:
        with open(args.master, newline="", encoding="utf-8-sig") as f:
            mreader = csv.DictReader(f)
            mcols = list(mreader.fieldnames or [])
            master = list(mreader)
        with open(args.csv, newline="", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            cols = list(reader.fieldnames or [])
            rows = list(reader)
    except (OSError, UnicodeDecodeError, csv.Error) as exc:
        print(f"CANNOT READ: {exc}")
        return 2

    print(f"Preflight (read-only) for: {args.csv}")
    if "DUMMY" in args.csv.name.upper():
        print("*** DUMMY SELF-TEST FILE - NOT REAL LABELS - NOT FOR ANY REPORT ***")
    print(f"Master: {args.master}  ({len(master)} claims)\n")

    # 1. rows and columns
    if len(rows) != EXPECTED_ROWS:
        fail(f"row count is {len(rows)}, expected {EXPECTED_ROWS}")
    if args.min_kappa < 0.75 or not 0.75 <= args.min_kappa <= 1:
        fail("invalid strict threshold")
    if len(master)!=425 or len({r["claim_id"] for r in master})!=425:
        fail("invalid master")
    if any(None in r or None in r.values() for r in rows):
        fail("malformed CSV row")
    if cols != mcols:
        missing = [c for c in mcols if c not in cols]
        extra = [c for c in cols if c not in mcols]
        fail(f"columns differ from the master (missing={missing}, extra={extra}, or a different order)")

    # 2. claim IDs exactly once
    m_by_id = {norm(r["claim_id"]): r for r in master}
    counts = Counter(norm(r.get("claim_id")) for r in rows)
    dups = sorted(c for c, n in counts.items() if n > 1)
    absent = [c for c in m_by_id if c not in counts]
    unknown = sorted(c for c in counts if c not in m_by_id)
    if dups:
        fail(f"{len(dups)} claim_id(s) appear more than once: {dups[:10]}")
    if absent:
        fail(f"{len(absent)} master claim_id(s) missing: {absent[:10]}")
    if unknown:
        fail(f"{len(unknown)} claim_id(s) not in the master: {unknown[:10]}")

    # 3-7. per-row checks
    edited, bad_label, open_dis, agreed_adj, lost_gold, thin_gold = [], [], [], [], [], []
    pairs_all, pairs_suite = [], defaultdict(list)
    final_counts = defaultdict(Counter)
    one_source = Counter()
    n_adjudicated = n_double = 0
    all_gold = set()
    for r in rows:
        cid = norm(r.get("claim_id"))
        if any(norm(r.get(f"annotator_{who}_rationale")).upper().startswith("DUMMY") for who in "ab") and not args.csv.resolve().is_relative_to(HERE/"_selftest"):
            fail("DUMMY rationale outside _selftest")
        if r.get("claim_id") != cid:fail("noncanonical claim ID")
        for key in ["annotator_a_label","annotator_b_label","adjudicated_label"]:
            if r.get(key) != lab(r.get(key)):fail(f"{cid} noncanonical {key}")
        m = m_by_id.get(cid)
        if m:
            for c in FIXED:
                if norm(r.get(c)) != norm(m.get(c)):
                    edited.append(f"{cid}:{c}")
        a, b, adj = lab(r.get("annotator_a_label")), lab(r.get("annotator_b_label")), lab(r.get("adjudicated_label"))
        suite = lab(r.get("source_suite"))
        if a not in LABELS or b not in LABELS or (adj and adj not in LABELS):
            bad_label.append(f"{cid}: A={norm(r.get('annotator_a_label'))!r} B={norm(r.get('annotator_b_label'))!r} "
                             f"adj={norm(r.get('adjudicated_label'))!r}")
            continue
        pairs_all.append((a, b))
        pairs_suite[suite].append((a, b))
        a_gold = ids(r.get("annotator_a_gold_doc_ids"))
        adj_gold = ids(r.get("adjudicated_gold_doc_ids"))
        all_gold.update(adj_gold)
        all_gold.update(a_gold)
        all_gold.update(ids(r.get("annotator_b_gold_doc_ids")))
        for person, label, gold in (("a",a,a_gold),("b",b,ids(r.get("annotator_b_gold_doc_ids")))):
            if not norm(r.get(f"annotator_{person}_rationale")):
                fail(f"{cid} {person}: missing rationale")
            reason=evidence_error(label,gold)
            if reason:fail(f"{cid} {person}: {reason}")
        if a == b:
            n_double += 1
            final = a
            if adj:
                agreed_adj.append(cid)
            if adj_gold != a_gold:
                lost_gold.append(cid)
        else:
            if not adj:
                open_dis.append(cid)
                continue
            n_adjudicated += 1
            final = adj
        final_counts[suite][final] += 1
        gold_used = adj_gold
        if evidence_error(final,gold_used):
            thin_gold.append(cid)
        if final == "nei" and len(gold_used) == 1:
            one_source[suite] += 1

    if edited:
        fail(f"{len(edited)} fixed cell(s) differ from the master: {edited[:10]}")
    if bad_label:
        fail(f"{len(bad_label)} row(s) with a missing or invalid label: {bad_label[:5]}")
    if open_dis:
        fail(f"{len(open_dis)} disagreement(s) without adjudicated_label: {open_dis[:15]}")
    if agreed_adj:
        fail(f"{len(agreed_adj)} agreed row(s) have an adjudicated_label (hand edit?): {agreed_adj[:10]}")
    if lost_gold:
        fail(f"{len(lost_gold)} agreed row(s) lack A's gold IDs in adjudicated_gold_doc_ids - "
             f"rebuild the sheet with combine_annotations.py: {lost_gold[:10]}")
    if thin_gold:
        fail(f"{len(thin_gold)} final rows have invalid or insufficient distinct evidence. Verify "
                     f"two independent sources - Adjudicator to look: {thin_gold[:15]}")

    # 8. doc IDs exist
    if args.no_kb:
        fail("KB verification required for sign-off (--no-kb cannot pass)")
    elif not args.kb_zip.exists():
        fail(f"KB missing: {args.kb_zip}")
    else:
        kb = load_kb_ids(args.kb_zip)
        if len(kb)!=3477:fail("expected 3477 KB IDs")
        missing_docs = sorted(g for g in all_gold if g not in kb)
        if missing_docs:
            fail(f"{len(missing_docs)} gold doc ID(s) not in kb_v1 (typo?): {missing_docs[:10]}")
        else:
            print(f"Doc IDs: all {len(all_gold)} distinct gold doc IDs exist in kb_v1 ({len(kb)} docs).")

    # 9. strict kappa
    print(f"\n{'':19s}   n   kappa      agree    A+B label mix          final labels")
    k_all = cohen_kappa(pairs_all)

    def line(name, pairs, k, fc):
        agree = sum(a == b for a, b in pairs) / len(pairs) if pairs else None
        mix = Counter(a for a, _ in pairs) + Counter(b for _, b in pairs)
        ks = "undefined" if k is None else f"{k:.4f}"
        ag = "  -  " if agree is None else f"{agree * 100:5.1f}%"
        mx = " ".join(f"{l}={mix.get(l, 0)}" for l in LABELS)
        fx = " ".join(f"{l}={fc.get(l, 0)}" for l in LABELS)
        print(f"{name:19s} {len(pairs):3d}  {ks:9s}  {ag}   {mx:22s} {fx}")

    total_final = sum((final_counts[s] for s in final_counts), Counter())
    line("overall", pairs_all, k_all, total_final)
    if k_all is None or k_all < args.min_kappa:
        fail(f"overall kappa {'undefined' if k_all is None else f'{k_all:.4f}'} < {args.min_kappa}")
    for s in SUITES:
        k = cohen_kappa(pairs_suite[s])
        line(s, pairs_suite[s], k, final_counts[s])
        if k is None:
            fail(f"kappa for {s} is undefined (no rows, or both annotators used one identical label "
                 f"throughout) - the notebook merge gets NaN here and fails")
        elif k < args.min_kappa:
            fail(f"kappa for {s} = {k:.4f} < {args.min_kappa}")
    other = sorted(set(pairs_suite) - set(SUITES))
    if other:
        fail(f"unknown suite name(s): {other}")

    print(f"\nFrom the CSV (use these, not the notebook's audit_status): "
          f"{n_double} double-checked (A=B), {n_adjudicated} adjudicated, {len(open_dis)} open.")
    print("Candidate one-source bucket (final nei with exactly 1 gold doc ID; confirm from rationales): "
          + ", ".join(f"{s}={one_source.get(s, 0)}" for s in SUITES) + f", total={sum(one_source.values())}")

    for w in warns:
        print(f"WARN: {w}")
    if fails:
        print(f"\nPREFLIGHT: FAIL ({len(fails)} problem(s))")
        for i, f_ in enumerate(fails, 1):
            print(f"  {i}. {f_}")
        print("Do NOT upload this sheet or run the notebook merge.")
        return 1
    print("\nPREFLIGHT: PASS - sheet is structurally valid and strict kappa passes overall and in all 5 suites. Humans must verify independence and one-source counts.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
