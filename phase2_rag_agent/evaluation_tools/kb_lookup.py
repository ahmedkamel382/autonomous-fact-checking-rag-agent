#!/usr/bin/env python3
"""Read-only kb_v1 search helper for blind human annotation.

Never prints original_label, audited_label, gold_evidence_ids, Phase 1 predictions,
agent verdicts, or raw source text. Only KB document metadata/text and a whitelisted
subset of claim fields are shown.

Keep kb_lookup_bundle.zip in the same folder as this script (or pass --zip).

Examples:
  python kb_lookup.py --zip kb_lookup_bundle.zip --claim-id C0011 --top 5
  python kb_lookup.py --zip kb_lookup_bundle.zip --claim "your own search words" --top 10
  python kb_lookup.py --zip kb_lookup_bundle.zip --doc-id doc_pubmed_32191675
  python kb_lookup.py --zip kb_lookup_bundle.zip --interactive

--doc-id prints the FULL stored text of one KB document. Read the full text
before deciding; a search snippet is never enough. KB documents are stored
capped at 15,000 characters; evidence beyond that point is not in kb_v1.
"""

import argparse
import json
import math
import re
import sys
import zipfile
from collections import Counter
from pathlib import Path

BUNDLE_NAME = "kb_lookup_bundle.zip"
DOC_TEXT_CAP = 15000


def default_zip():
    """Find kb_lookup_bundle.zip in the current folder, then beside this script."""
    for folder in (Path.cwd(), Path(__file__).resolve().parent):
        candidate = folder / BUNDLE_NAME
        if candidate.exists():
            return candidate
    return Path(BUNDLE_NAME)
PREFIX = "FactChecking_RAG_Phase2_Outputs/"
DOCS_PATH = PREFIX + "kb_v1/documents.jsonl"
CLAIMS_PATH = PREFIX + "claims_v1.jsonl"
BLIND_CLAIMS_PATH = PREFIX + "claims_v1_blind.jsonl"

# Whitelist: no label, prediction, rationale, or raw source fields.
SAFE_CLAIM_FIELDS = (
    "claim_id", "claim_text", "source_suite", "entities", "split", "is_style_robustness_only",
)
SAFE_DOC_FIELDS = ("doc_id", "title", "doc_type", "publisher", "publish_date", "url")

STOP = set(
    "a an the and or of to in on for with by from at is are was were be been being "
    "that this these those it its as has have had will would could should may might "
    "not no into about after before between during over under than then so such".split()
)
TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokens(text):
    return [w for w in TOKEN_RE.findall(text.lower()) if len(w) > 2 and w not in STOP]


class KBIndex:
    def __init__(self, zip_path):
        self.zip = zipfile.ZipFile(zip_path, "r")
        self.docs = []
        for line in self.zip.open(DOCS_PATH):
            if line.strip():
                self.docs.append(json.loads(line))
        if not self.docs:
            raise RuntimeError("kb_v1 documents.jsonl is empty")
        self.tfs = []
        self.lengths = []
        self.df = Counter()
        for d in self.docs:
            c = Counter(tokens((d.get("title") or "") + " " + (d.get("text") or "")))
            self.tfs.append(c)
            self.lengths.append(sum(c.values()))
            self.df.update(c.keys())
        self.n = len(self.docs)
        self.avgdl = sum(self.lengths) / self.n

    def search(self, query, top=5):
        q = tokens(query)
        if not q:
            return []
        scored = []
        k1, b = 1.5, 0.75
        for i, tf in enumerate(self.tfs):
            score = 0.0
            dl = max(1, self.lengths[i])
            for w in q:
                f = tf.get(w, 0)
                if not f:
                    continue
                idf = math.log(1.0 + (self.n - self.df[w] + 0.5) / (self.df[w] + 0.5))
                score += idf * (f * (k1 + 1)) / (f + k1 * (1 - b + b * dl / self.avgdl))
            if score > 0:
                scored.append((score, i))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [(s, self.docs[i]) for s, i in scored[:top]]

    def claim(self, claim_id):
        names = set(self.zip.namelist())
        # The shipped bundle contains a blind claims file; the full archive does not,
        # so fall back to claims_v1.jsonl but still print only SAFE_CLAIM_FIELDS.
        path = BLIND_CLAIMS_PATH if BLIND_CLAIMS_PATH in names else CLAIMS_PATH
        for line in self.zip.open(path):
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec.get("claim_id") == claim_id:
                return {k: rec.get(k) for k in SAFE_CLAIM_FIELDS}
        return None

    def doc(self, doc_id):
        for d in self.docs:
            if d.get("doc_id") == doc_id:
                return d
        return None

    def close(self):
        self.zip.close()


def collapse(text):
    return re.sub(r"\s+", " ", text or "").strip()


def snippet(text, query, width=320):
    t = collapse(text)
    toks = tokens(query)
    pos = -1
    for w in toks:
        pos = t.lower().find(w)
        if pos >= 0:
            break
    if pos < 0:
        return t[:width] + ("..." if len(t) > width else "")
    start = max(0, pos - width // 3)
    end = min(len(t), start + width)
    return ("..." if start > 0 else "") + t[start:end] + ("..." if end < len(t) else "")


def print_results(query, results):
    print("READ-ONLY kb_v1 VIEW — no labels, no predictions, no agent outputs.\n")
    print("QUERY: " + collapse(query)[:300] + "\n")
    if not results:
        print("No KB documents matched the query terms.\n")
        return
    for rank, (score, doc) in enumerate(results, 1):
        print(f"[{rank}] score={score:.3f}")
        for key in SAFE_DOC_FIELDS:
            value = doc.get(key)
            if value not in (None, ""):
                print(f"    {key}: {value}")
        print("    text: " + snippet(doc.get("text"), query) + "\n")


def print_full_doc(doc):
    print("READ-ONLY kb_v1 DOCUMENT — full stored text.\n")
    for key in SAFE_DOC_FIELDS:
        value = doc.get(key)
        if value not in (None, ""):
            print(f"{key}: {value}")
    text = doc.get("text") or ""
    print(f"length: {len(text):,} characters")
    if len(text) >= DOC_TEXT_CAP:
        print("note: stored text reached the 15,000-character cap; anything after this point is not in kb_v1.")
    print("\n" + text.strip() + "\n")


def main():
    ap = argparse.ArgumentParser(description="Read-only kb_v1 search for blind annotation")
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--claim", help="Search using a claim string")
    group.add_argument("--claim-id", help="Load a claim by ID (safe fields only) and search it")
    group.add_argument("--doc-id", help="Print the full stored text of one KB document")
    group.add_argument("--interactive", action="store_true", help="Prompt loop")
    ap.add_argument("--top", type=int, default=5, help="Number of documents (default 5)")
    ap.add_argument("--zip", type=Path, default=None,
                    help="Path to kb_lookup_bundle.zip (default: current folder, then script folder)")
    args = ap.parse_args()
    if args.zip is None:
        args.zip = default_zip()
    if not args.zip.exists():
        sys.exit(f"KB bundle not found: {args.zip}. Put {BUNDLE_NAME} next to kb_lookup.py "
                 f"or pass --zip <path to {BUNDLE_NAME}>.")

    idx = KBIndex(args.zip)
    try:
        if args.doc_id:
            doc = idx.doc(args.doc_id.strip())
            if doc is None:
                sys.exit(f"Document ID not found in kb_v1: {args.doc_id}")
            print_full_doc(doc)
        elif args.interactive:
            print(f"KB ready: {idx.n} documents. Type a claim or 'quit'.\n")
            while True:
                try:
                    q = input("claim> ").strip()
                except EOFError:
                    break
                if q.lower() in ("quit", "exit", "q", ""):
                    break
                print_results(q, idx.search(q, args.top))
        else:
            query = args.claim
            if args.claim_id:
                rec = idx.claim(args.claim_id)
                if rec is None:
                    sys.exit(f"Claim ID not found: {args.claim_id}")
                print("SAFE CLAIM FIELDS ONLY:")
                for key in SAFE_CLAIM_FIELDS:
                    print(f"    {key}: {rec.get(key)}")
                print()
                query = rec.get("claim_text") or ""
            print_results(query, idx.search(query, args.top))
    finally:
        idx.close()


if __name__ == "__main__":
    main()
