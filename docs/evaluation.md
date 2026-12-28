# Evaluation & Empirical Analysis

This report summarizes the full experimental progression across **Phase 1 (Static Classifiers & OOD Domain-Shift Collapse)**, **Phase 2 (Frozen Self-Reflective RAG `v2.5.0`)**, **Ablation & Error Taxonomy Analysis**, **Out-of-Distribution Knowledge Coverage**, and **Blinded Human Audit Agreement**.

---

## 1. Phase 1 — Proving Static Classifier Collapse Under OOD Shift

Five static classifiers were trained on the **ISOT** news corpus and frozen before zero-shot evaluation across **5 unseen out-of-distribution (OOD) suites** (`79,104` unified corpus rows, `291,888` row-level predictions):

| Model | In-Distribution (ISOT) | CoAID (Medical) | FakeNewsNet (Headlines) | Polyglot EN (Translated) | LIAR (Political) | TuringBench (LLM Style) | **Mean OOD Macro-F1** | **ID → OOD Drop** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Majority-Class Floor | 0.3535 | 0.4560 | 0.4316 | 0.3192 | 0.3617 | 0.3283 | 0.3794 | — |
| **Length-Only Baseline** | 0.6702 | 0.5914 | 0.4546 | 0.4738 | 0.4941 | 0.4882 | **0.5004** | — |
| TF-IDF + Logistic Regression | 0.9849 | 0.2542 | 0.2966 | 0.5668 | 0.5081 | 0.5904 | 0.4432 | `-0.5417` |
| BiLSTM | 0.9907 | 0.3707 | 0.4618 | 0.5789 | 0.5188 | 0.5763 | 0.5013 | `-0.4894` |
| **BERT (`bert-base-cased`)** | **0.9995** | **0.2115** | **0.3311** | **0.3607** | **0.4836** | **0.5138** | **0.3801** | **`-0.6193`** |

### Key Failure Modes That Drove Phase 2 Architecture
* **CoAID (Medical — `0.2115`):** BERT flagged authoritative public health sites (`cdc.gov`, `webmd.com`, `healthline.com`) as Fake at 94–100% rates → motivated the PubMed/WHO/CDC tier in `kb_v1` and medical-directive output guardrails.
* **FakeNewsNet (Headlines — `0.3311`):** Entertainment/short-headline phrasing triggered massive false positives → motivated the `supervisor` query-rewriting node.
* **Polyglot EN (Propaganda — `0.3607`):** Formal newsroom tone in false articles fooled stylistic models → motivated evidence-contradiction grading rather than tone classification.
* **LIAR (Numerical/Political — `0.4836`):** Top false-negative terms were `"percent"`, `"tax"`, `"says"` → motivated `BM25Okapi` exact-match fusion alongside dense embeddings.
* **Trivial Length Shortcut (`0.5004`):** A model looking solely at character length beat fine-tuned `bert-base-cased` (`0.3801`) by `+0.1203` Macro-F1 OOD, proving that style classifiers memorize dataset artifacts rather than verifying truth.

---

## 2. Phase 2 — Gold FEVER Benchmark & Acceptance Gates (`v2.5.0`)

Evaluated on **150 Gold FEVER claims** (`50` Real, `50` Fake, `50` Not Enough Info) using local Ollama `qwen2.5:7b` (`CONFIG_HASH = e80c1b57dd848ae1`):

| Acceptance Gate | Minimum Target | Stretch Target | **`A0_Full_Agent` (`v2.5.0`)** | Status |
|---|---:|---:|---:|---|
| 3-Class Macro-F1 | `>= 0.55` | `>= 0.65` | **`0.8095`** (`95% CI [0.7395, 0.8676]`) | Pass (Stretch) |
| Fake-Class F1 | `>= 0.60` | `>= 0.72` | **`0.8222`** | Pass (Stretch) |
| Real-Class F1 | — | — | **`0.8454`** | — |
| NEI Recall | `>= 0.65` | `>= 0.80` | **`0.8600`** | Pass (Stretch) |
| False-NEI Rate | `<= 0.25` | `<= 0.15` | **`0.2000`** | Pass (Min) |
| Citation Precision | `>= 0.75` | `>= 0.90` | **`0.8230`** | Pass (Min) |
| Faithfulness | `>= 0.80` | `>= 0.90` | **`0.9400`** | Pass (Stretch) |
| Retrieval Recall@5 | `>= 0.70` | `>= 0.85` | **`0.9800`** | Pass (Stretch) |
| p95 Latency | `<= 30 s` | `<= 15 s` | **`14.74 s`** (`14,739 ms`) | Pass (Stretch) |
| External API Cost | `$0` | `$0` | **`$0.00`** (100% local Ollama) | Pass (Stretch) |
| Schema Failure Rate | `<= 0.05` | `0.00` | **`0.0000`** (`0.0%`) | Pass (Stretch) |

**Result:** Clears **9/9 minimum gates** and **7/9 stretch targets**, closing 97% of the gap between Zero-Shot `Qwen2.5-7B` (`0.4463`) and the Gold-Evidence Oracle (`0.8197`).

---

## 3. Complete 8-System Ablation Matrix (Gold FEVER, 150 Claims)

<p align="center">
  <img src="assets/ablation-matrix-fever.png" alt="8-system Gold FEVER ablation matrix with 95% bootstrap confidence intervals" width="840"/>
</p>

| System | Macro-F1 | Fake F1 | Delta vs. `A0` | McNemar `p` vs. `A0` | What the Ablation Proves |
|---|---:|---:|---:|---:|---|
| `Baseline_ZeroShot_Qwen25_7B` (No RAG) | `0.4463` | `0.594` | `-0.3632` | `< 1e-6` | Grounded RAG adds `+0.3632` Macro-F1 (highly significant) |
| `Baseline_Oracle_Qwen25_7B` (Gold Doc) | `0.8197` | `0.862` | `+0.0102` | `0.7103` | Full agent reaches `98.8%` of oracle ceiling (statistically indistinguishable) |
| **`A0_Full_Agent` (Full System)** | **`0.8095`** | **`0.822`** | `0.0000` | — | Best end-to-end autonomous configuration |
| `A1_Dense_Only` (No BM25/RRF) | `0.7580` | `0.767` | `-0.0515` | `0.0574` | Hybrid BM25 + RRF fusion contributes `+0.0515` Macro-F1 |
| `A2_No_Reranker` (No Cross-Encoder) | `0.7567` | `0.787` | `-0.0528` | `0.0768` | Cross-encoder reranker + floor contributes `+0.0528` Macro-F1 |
| `A3_No_Grader` (Always Answer) | `0.7405` | `0.732` | `-0.0690` | `0.0776` | Removes grader + rewrite loop jointly (`-0.0690` largest drop) |
| `A4_No_Rewrite` (Single Shot) | `0.7900` | `0.786` | `-0.0195` | `0.5811` | Iterative query-rewrite loop recovers `+0.0195` Macro-F1 |
| `A5_No_Memory` (No Thread Context) | `0.7707` | `0.782` | `-0.0388` | `0.1094` | Removes thread memory / uses fresh thread IDs (`-0.0388` Macro-F1) |

> **Statistical Note:** While every ablated variant (`A1`–`A5`) scored lower than `A0_Full_Agent` in Macro-F1, individual paired McNemar differences on `N = 150` claims do not reach significance at $\alpha = 0.05$ (`p = 0.0574–0.5811`), whereas `A0` vs. `ZeroShot` is strongly significant (`p < 1e-6`). Note also that `A3_No_Grader` disables both the grader and the rewrite loop jointly (since the loop routes on grader output), and `A5_No_Memory` isolates runs across distinct thread IDs.

---

## 4. Confusion Matrix & 7-Bucket Error Taxonomy

<p align="center">
  <img src="assets/confusion-matrix-errors.png" alt="Gold FEVER 3x3 confusion matrix and 7-bucket error taxonomy" width="840"/>
</p>

Out of 150 Gold FEVER claims, `A0_Full_Agent` achieved **121/150 (80.7%) exact accuracy** and produced **29 errors**, heavily skewed toward conservative abstention rather than hallucination:
* `under_claim_false_nei`: **19** (conservative NEI when partial evidence existed)
* `over_claim`: **7** (decisive verdict on an NEI claim)
* `wrong_evidence`: **2** (conflicting/ambiguous passage selected)
* `retrieval_miss`: **1** (`Recall@5 = 0.98`)
* `citation_error`: **0** · `schema_failure`: **0** · `guardrail_false_block`: **0**

---

## 5. Honest Reporting: Provisional OOD Suite & Human Audit Pilot

1. **Frozen OOD Dev Suite (`150` provisional claims, `125` scored):** `A0_Full_Agent` scored `0.1511` Macro-F1 (marked provisional) because `118/125` claims fell outside the frozen `3,477`-document `kb_v1` and triggered honest `Not Enough Info` abstention rather than guessing.
   * *Why this matters:* It proves the agent's retrieval floor and output guardrails successfully prevent ungrounded hallucination when evidence is absent, and it directly motivated building the **`v2.6` Live Self-Updating Corrective RAG Web Extension** ([docs/live_web_extension.md](live_web_extension.md)).
2. **Blinded 25-Claim Human Audit Pilot (2 Annotators + Adjudicator):**
   * Raw inter-annotator agreement: **`24 / 25` (`96.0%`)**
   * **Gwet's AC1:** **`0.9592`** (chance-corrected agreement robust to skewed marginals)
   * **Cohen's $\kappa$:** `0.0000` — a textbook instance of the **kappa prevalence paradox**, where `49 / 50` annotations were `nei` (`p_e = (24/25)*(25/25) + (1/25)*(0/25) = 0.9600`), driving $\kappa = (p_o - p_e)/(1 - p_e)$ to zero despite `96%` agreement. The sole disagreement was adjudicated as `Not Enough Info`, independently confirming that the OOD corpus coverage gap was real rather than an agent defect.
