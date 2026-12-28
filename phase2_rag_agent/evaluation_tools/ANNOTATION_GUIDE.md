# Annotation Guide — Phase 2 OOD Claim Audit (package v3)

**FINAL DECISION (14 December 2026): strict ≥2 independent sources, exactly as in `Phase2_RAG_Plan.pdf` §5.3.** Applies to the 425 non-synthetic OOD claims only. The FEVER external gold set is not re-audited.

## 1. Task

Assign a claim-level label to each of the 425 non-synthetic Phase 1 OOD claims, using **only the frozen `kb_v1`** as evidence. You are verifying a *claim*, not an article. Phase 1 article-level labels, LIAR's six-way ratings, Polyglot polarity, and TuringBench's machine-vs-human label are all withheld and must not be used.

The team has three members: **Annotator A** and **Annotator B** work independently and blind to each other, to the Phase 1 labels, and to all agent outputs. The **Adjudicator** (third member) resolves disagreements only after both annotators have submitted their files; they do not see either annotator's labels before that point.

## 2. Labels

| Label | Rule |
|---|---|
| `real` | **At least two independent authoritative `kb_v1` sources** directly support the core proposition. |
| `fake` | **At least two independent authoritative `kb_v1` sources** directly contradict the core proposition. |
| `nei` | **Only one source exists**, or no document directly supports/contradicts the claim, or evidence is tangential, or sources conflict, or the claim is subjective, private, future-dated, or otherwise unsettled by `kb_v1`. |

> **One source = `nei`.** A single Wikipedia article, PubMed record, or official page is not sufficient, however authoritative. Keep searching for a genuinely independent second source before accepting `nei`; if none exists in the frozen KB, `nei` is the correct label.

`nei` is a legitimate answer, not a failure to find an answer. When in doubt, write `nei` with a specific rationale rather than guessing.

## 3. What counts as an independent source in `kb_v1`

Independence means **different publishers, organisations, or primary studies** (`ONE_SOURCE_DECISION.md`). In this KB that works out as follows. Use the `doc_id` prefix to tell the types apart.

| Documents | How many sources? |
|---|---|
| Any number of Wikipedia articles (`doc_wiki_…`) | **One source in total.** Different articles are still one publisher (Wikipedia). |
| Wikipedia + Wikinews (`doc_wikinews_…`) | **One source in total.** Same organisation (Wikimedia). |
| Two chunks or passages of one document | One source. |
| PubMed records (`doc_pubmed_…`, publisher shown as `PubMed / <journal>`) | **Each separate study or review counts on its own.** PubMed is only the index. Two different studies = two sources. A review that merely restates another study already counted is not a second source. |
| News records (`doc_hfnews_…`, publisher shown as `CNN/DailyMail Open News`) | That publisher field is the **dataset name**, not the outlet. Read the dateline at the start of the text, e.g. `(CNN)` or `(Reuters)`. Different outlets = separate sources. The same outlet twice, or a wire story republished by another outlet, = one source. |
| A Wikipedia article + a PubMed study, or + a news outlet | Two sources. |

## 4. Decision procedure

1. **Isolate the core proposition.** Strip opinion, attribution, and emotional wording.
2. **Search `kb_v1`** (keep `kb_lookup_bundle.zip` beside `kb_lookup.py`):
   `python kb_lookup.py --zip kb_lookup_bundle.zip --claim-id <ID> --top 5`
   You may also search with your own words: `--claim "your search words" --top 10`. The helper only reads KB documents; it never shows labels or predictions.
3. **Read the strongest documents in full:**
   `python kb_lookup.py --zip kb_lookup_bundle.zip --doc-id <doc_id>`
   Never decide from a title or a search snippet. Stored documents are capped at 15,000 characters; if the tool says a document reached the cap, anything after that point is not in `kb_v1` and cannot be used.
4. **Count independent sources** using §3. Two independent sources that each directly state or strictly entail the proposition (or its negation) → `real`/`fake`. One or none → `nei`.
5. **Record:** the deciding `doc_id`s (semicolon-separated, strongest first) and a 1–2 sentence rationale. For `nei`, state exactly what is missing, e.g. "only one source found: <doc_id>; no independent second source in kb_v1".

## 5. Worked examples

All examples below are **invented claims that are not in the 425-claim set**, so they illustrate the rule without hinting at any answer. Document IDs written as `doc_…_X` / `doc_…_Y` are placeholders.

| Claim | Evidence found | Label | Why |
|---|---|---|---|
| A new bridge in City Q opened in 2015. | `doc_wiki_X` (Wikipedia) and `doc_hfnews_Y` with a `(Reuters)` dateline both state the 2015 opening. | `real` | Two different publishers directly support it. |
| A new bridge in City Q opened in 2005. | The same two documents both state 2015. | `fake` | Two independent sources directly contradict the year. |
| A new bridge in City Q opened in 2015. | Two different Wikipedia articles (`doc_wiki_X`, `doc_wiki_Z`) state it; nothing else. | `nei` | Two Wikipedia articles are one publisher → one source. |
| A drug reduced symptoms in adults. | `doc_pubmed_X` (journal A) and `doc_pubmed_Y` (journal B, a different trial) both report the benefit. | `real` | Two separate studies. |
| The Eiffel Tower was completed in 1889. | `doc_wiki_72cc396134fc` (Eiffel Tower) states it; `doc_wiki_aac35da9c1d0` (Bertrand Russell) says he climbed the tower in 1889 soon after it was completed. No other publisher states it. | `nei` | Real KB documents, but both are Wikipedia → one source. (This example is outside the claim set.) |

### Typical `nei` patterns (no claim IDs on purpose)

- A quotation or private remark attributed to a celebrity that no KB document records.
- A specific local event (a single accident, a local weather event) with no KB report.
- A claim whose subject is an unresolved pronoun ("…and **he** is not one of them") or depends on missing article context. The claim text is frozen and cannot be edited; if the proposition cannot be pinned down, it is unsettled → `nei`.
- Machine-generated or vague text with no checkable proposition (common in TuringBench).
- A precise ranking or statistic ("the poorest district in the state") that no source states directly.

## 6. Common mistakes

- Using outside knowledge, even when you are certain the claim is true or false.
- Labelling from style, headline, publisher, or the author's identity. Style is not truth.
- Marking `real`/`fake` from a single source, including a single authoritative one.
- Counting two Wikipedia articles, two chunks of one document, or a republished wire story as two sources.
- Taking the `CNN/DailyMail Open News` publisher field as the outlet instead of reading the dateline.
- Deciding from the search snippet instead of reading the document with `--doc-id`.
- Using TuringBench's authorship label as a truth label. It is not.
- Marking `nei` reflexively when two genuinely independent sources do exist.

## 7. Filling your sheet

Annotators fill **only** three columns in their **own** file: `label`, `gold_doc_ids`, `rationale`. Do not edit any other column (the coordinator's script rejects edited rows) and do not rename the file.

- `label`: `real`, `fake`, or `nei`, lowercase.
- `gold_doc_ids`: semicolon-separated `doc_id`s that decide the case; for `nei`, list the one source you found, if any.
- `rationale`: 1–2 sentences; for `nei`, state what is missing.

The coordinator then combines both files with `combine_annotations.py`, which copies A's label into `annotator_a_label`, B's into `annotator_b_label`, and so on. The Adjudicator later fills `adjudicated_label` and `adjudicated_gold_doc_ids` for disagreements only.

## 8. Agreement gates

| Stage | Gate |
|---|---|
| 25-claim pilot | Overall κ ≥ 0.75 **plus** manual review of every disagreement. Per-suite κ is information only at 5 claims per suite. |
| Full 425-claim set | κ ≥ 0.75 **overall and in each of the five suites** (strict). |

`compute_kappa.py` also prints percent agreement and the label mix. These are for information only; the gate is κ.
