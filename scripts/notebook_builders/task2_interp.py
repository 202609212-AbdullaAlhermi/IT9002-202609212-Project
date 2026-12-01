# Interpretation paragraphs for notebooks/STUDENTID_Task2.ipynb, written after looking at the real outputs.

INTERP["windows"] = r"""
**Interpretation (`results/task2_window_choice.csv`).**
* Contracts have a median of 6,642 word-pieces (up to 78,958), so each needs many windows.
* **256 / 128** leaves only 1.7 % of gold spans longer than a window, and **95.7 %** fit inside one (128-token windows: 80 %;
  384 and 510: 98–99.5 %). Epoch time is almost the same for 256–510 (0.70–0.77 min); memory grows from 3.2 to 4.7 GB.
* We start with 256 / 128 (fixed in the design); tokens of longer spans are still covered by averaged window probabilities.
  §5.2 tests 384 / 192 on validation.
"""

INTERP["labels"] = r"""
**Interpretation.** 910 of the 4,670 neighbouring same-category span pairs (19.5 %) touch or overlap, so BEGIN targets are needed
(Figure 19: only the BEGIN row shows where the second *Audit Rights* clause starts). Only 0.43 % of the INSIDE targets in
training are positive: the model is pulled strongly towards "never inside".
"""

INTERP["oracle"] = r"""
**Interpretation (`results/task2_oracle.json`).** Decoding the gold labels with INSIDE + BEGIN gives macro-F1 **0.998** at IoU 0.5
on test (0.995 exact): the format and the evaluation code are essentially lossless. With INSIDE only the ceiling falls to
**0.932** (0.870 exact), because touching clauses merge; BEGIN markers are worth about 0.07 before any training.
"""

INTERP["baseline"] = r"""
**Interpretation (`results/task2_f2_baseline_search.csv`, Figure 20, `results/task2_segment_oracle.json`).**
* A perfect classifier on these segments would still reach only macro-F1 **0.859** on test (merged neighbours, segment edges).
* Chosen by validation macro-F2: **C = 10, no class weights, threshold 0.1** (F2 0.430, recall 0.453); 0.05 and 0.03 score lower,
  so the optimum is not on the grid's edge.
* Recall first moved the threshold down from the F1-era choice (C = 30, threshold 0.2: F2 0.408, recall 0.398): positive segments
  are rare, so their probabilities are small. Balanced weights reach only F2 0.39 (too many false positives).
"""

INTERP["tagger_training"] = r"""
**Interpretation (Figure 21, `results/task2_f2_search.csv`, `results/task2_f2_choice.json`).**
* **Variant (seed 42, 4 epochs, validation macro-F2):** plain BCE 0.459 > focal 0.446 > positive-weighted BCE 0.433, which has the
  highest recall (0.674) but precision 0.196 — too many false spans even for a recall-first score.
* **Epochs:** plain BCE was best at its last epoch, so the rule re-trained it for 8: F2 **0.520** (P 0.490, R 0.537), adopted.
  Seed 42 is again best at its last epoch, but the rule extends only once (a limitation).
* **Seeds:** 43 and 44 give **0.506 ± 0.013** macro-F2 (macro-F1 0.489 ± 0.013).
* **Cost:** about 7 min per run (8 × 791 steps); the whole plan 1,770 s of GPU time.
"""

INTERP["thresholds"] = r"""
**Interpretation (`results/task2_f2_threshold_search.csv`, Figure 22, `results/task2_f2_thresholds.json`).**
* Tuning raises validation macro-F2 from 0.520 to **0.569**: **θ_inside = 0.3**, min_tokens = 10 (drops spurious fragments);
  θ_begin makes no difference (BEGIN probabilities are almost always near 0 or 1).
* **Recall first matters here:** the F1-era θ_inside was 0.6; on this model 0.6 gives P 0.640 / R 0.519, 0.3 gives **P 0.529 /
  R 0.586** — 7 points more recall for 11 points less precision.
* θ 0.2–0.4 are within 0.002; below 0.2 precision collapses (0.42 at 0.1).
* **Per-category thresholds not adopted:** split-half check helps one way (0.600 → 0.613), hurts the other (0.522 → 0.506).
"""

INTERP["window_sensitivity"] = r"""
**Interpretation (`results/task2_f2_window_comparison.csv`; validation only).** 384/192 fits more spans completely (98.4 % vs
95.7 %) at the same training time (409 vs 400 s), but with its own tuned thresholds it is **lower: macro-F2 0.527 vs 0.569**
(recall 0.543 vs 0.586), about three times the seed std (0.013; one seed per window). **256/128 stays the test model**, which
fits §8.1: only 8 of 700 missed test spans are longer than a window.
"""

INTERP["test"] = r"""
**Interpretation of the test results (each model scored once; `results/task2_test_summary.csv`).**
* **Tagger macro-F2 0.568** [0.534, 0.596] (F1 0.550, P 0.529, R 0.584) vs **0.409** [0.386, 0.441] for the baseline; paired
  bootstrap **+0.159 F2 [+0.117, +0.183]**, +0.161 F1 [+0.118, +0.188] → **objective O4 (first part) met**.
* **Recall first vs the earlier F1-tuned models:** tagger recall 0.495 → **0.584**, precision 0.599 → 0.529, F2 0.504 → 0.568,
  F1 0.523 → 0.550; the baseline gains recall (0.366 → 0.429) and F2 (0.375 → 0.409) but loses a little F1 (0.394 → 0.388).
* **Far below the ceilings** (0.998, 0.859); exact boundaries are harder (0.373); no span in the 9 clause-free contracts.
* **Per category (Figure 23):** Governing Law 0.91, Expiration Date 0.82 vs Competitive Restriction Exception 0.25, Change Of
  Control 0.31; the tagger beats the baseline in 23 of 27 categories.
* **Subgroups:** short contracts 0.68 vs long 0.54; rare categories 0.56 (baseline 0.30).

**What we learned → next step.** The tagger clearly beats the baseline but its macro recall is only 0.584, so §7 relates this to
the CUAD paper and §8 looks for the causes.
"""

INTERP["recall_ceiling"] = r"""
**Interpretation (`results/task2_f2_recall_ceiling.json`; validation only).** At θ_inside 0.3 the CUAD-style curve reaches at most
**65.6 %** recall; θ 0.1 would give only **68.1 %**, because **17.7 %** of gold spans have no token above 0.1 — the model is
confidently wrong about them, and no threshold can recover them.
"""

INTERP["published"] = r"""
**Interpretation (`results/task2_cuad_comparison.csv`).** Our CUAD-style AUPR is **58.7 %** (baseline 44.6 %), numerically above
every model in the paper's Table 2 (best RoBERTa-large 48.2 %, DeBERTa-xlarge 47.8 %). **This does not mean it is better:**
* **Different recall ranges:** the QA models output many candidates, so their sweep reaches 80 % recall (DeBERTa-xlarge: 44.0 %
  precision there); our curve stops at **65.7 %** (baseline 55.4 %) and our P@80 %R is 0. Our AUPR is high because precision is
  high on the part we cover (Figure 24).
* **Different categories (27 vs 41) and models** (windowed Legal-BERT-base tagger vs extractive QA up to DeBERTa-xlarge).
* **Per category (ranks only):** Spearman **0.67** over 27 categories; the same ones are easy (Governing Law, Expiration Date) and
  hard (Competitive Restriction Exception, Change Of Control, Rofr/Rofo/Rofn), so much difficulty lies in the clauses.
"""

INTERP["curves_pr"] = r"""
**Interpretation (Figure 24).** Test (left): the tagger stays above 80 % precision up to about 55 % recall and ends at 66 %; the
baseline falls earlier and ends at 55 %; the paper's points at 80 % / 90 % recall lie beyond both curves. Validation (right):
lowering θ_inside from 0.8 to 0.2 raises recall from 0.49 to 0.60 while precision falls from 0.70 to 0.50; F2 peaks at 0.3.
"""

INTERP["taxonomy"] = r"""
**Interpretation (`results/task2_error_taxonomy.csv`, Figure 25).**
* **700 missed gold spans:** 359 simply missed, **196 merged** (annotators often mark each sentence separately), 66 wrong
  category, 48 too short, 21 too long, 10 split — including the 8 spans longer than a window (3 missed, 3 too short, 2 split).
* **825 extra predictions:** **569 spurious** (some are genuine but unannotated clauses, §8.2), 132 boundary/split/merge
  counterparts, 124 wrong category.
* **The recall-first trade-off:** vs the F1-tuned tagger, misses fell 464 → 359, but spurious spans rose 310 → 569 and merges
  157 → 196 (a lower threshold joins neighbouring clauses).
* The baseline misses more (516) and makes more spurious predictions (807).
"""

INTERP["examples"] = r"""
**Interpretation of the ten examples.**
* **Found exactly:** *Governing Law* (F2 0.91), *Renewal Term* (0.71), *Liquidated Damages* (0.64), the first *Insurance* clause and
  two of four *Exclusivity* clauses (0.99, 0.96) — formulaic wording.
* **Missed because the label depends on the legal role, not on cue words:** the *Competitive Restriction Exception* (reads as an
  exclusivity grant), "will not sublicense" (*Non-Transferable License*), "will not impair [its] rights" (*Covenant Not To Sue*),
  a bullet list of return windows (*Warranty Duration*), two "shall not … without consent" *Exclusivity* clauses.
* **Annotation granularity:** three separately annotated *Insurance* sentences are predicted as one span (IoU 0.40).
* **"False positives" that are genuine clauses:** an unannotated "no worker's compensation insurance" sentence (0.82), a
  post-termination reimbursement clause; two capitalised statutory non-renewal notices are real false positives.
"""

INTERP["errors"] = r"""
**Causes of the five errors (checked by reading the excerpts).**
1. **Missed (License Grant):** "The NFLA agrees to license such rights to the Company." — a one-line recital without "hereby grants".
2. **Boundary too short (Minimum Commitment):** the prediction stops at a blank line: 142 of 285 characters, IoU 0.498.
3. **Split (Minimum Commitment):** a royalty *table* is predicted as two low-confidence pieces (0.45, 0.37); numbers carry no cue words.
4. **Wrong category (License Grant for Minimum Commitment):** "Licensed Products" pulls a short span (0.38); the right span is also found.
5. **Merged (Insurance):** separately annotated sub-clauses predicted as one span (0.96); BEGIN did not fire at the numbers.

**What we learned → next step.** Misses come from annotation granularity, tables and missing context, not the format (oracle
0.998), so Part F2 (§12) tests whether a second model can order the review list better.
"""

INTERP["demo"] = r"""
The demo finds all five clauses of a made-up text in under a second, including the double label *License Grant* +
*Non-Transferable License* on one sentence. On the real test contract each extraction is checked against the lawyers' spans, so
the demo shows both hits and misses; on a contract with none of the 27 types it returns nothing.
"""

INTERP["conclusion"] = r"""
* **Built:** clause extraction as multi-label sequence labelling (INSIDE + BEGIN, ceiling 0.998), a TF-IDF segment baseline
  (ceiling 0.859) and a Legal-BERT tagger, every choice made by validation macro-F2.
* **Result:** macro-F2 **0.568** at IoU 0.5 on the 102 test contracts (recall 0.584, macro-F1 0.550) vs 0.409 for the baseline
  (+0.159 [+0.117, +0.183], O4 met), with no false alarms on clause-free contracts.
* **Limitations:** annotation granularity (exact-boundary F1 0.37); 27 of 41 categories; English, US, SEC-filed contracts; rare
  categories have 5–27 test spans; recall capped near 66 % (17.7 % of validation gold spans get no probability above 0.1);
  recall first nearly doubles spurious spans (310 → 569); the epoch rule extends only once.
* **Future work:** an extractive-QA head with n-best answers (higher recall); a learned span-merging rule; longer training.
"""

INTERP["evaluation"] = r"""
**Summary.** Tagger macro-F2 0.568 (F1 0.550, recall 0.584) vs baseline 0.409 (+0.159 [+0.117, +0.183]); far below the format
ceiling (0.998), so the remaining errors come from the model and the annotation conventions.
"""

INTERP["pipeline"] = r"""
**Interpretation — PART F2 (`results/pipeline_rank_validation_grid.csv`, `results/pipeline_rank_results.json`).**
* **The verifier does not improve the ranking:** validation span-level AP is highest for the extractor alone (a = 1: 0.871;
  a = 0.75: 0.852; a = 0: 0.709), so the rule chose **a = 1**. On test: AP **0.857**, 84.6 % of the top-5 spans per contract
  correct; recall and F2 unchanged by construction.
* **Why:** the classifier is *more* accurate on correctly located spans (macro-F1 0.958 on 853) than on all gold texts (0.871 on
  1,457) — the spans the tagger finds are the easy ones; the hard ones are missed, and re-ranking cannot recover them.
* **Multi-category spans:** 129 of 225 found; the verifier gives 49 of them p < 0.5 — another reason not to remove spans.
* **Cost:** 0.072 s per contract on the GPU, about **$0.016 per 1,000 contracts** (AWS g6.xlarge, read 2026-10-22).
* **What it adds is the flag:** 7.7 % of test spans are flagged as unusual and listed first (proxy-evaluated only, Part F1); in
  the demo contract none of the 5 spans is flagged.
"""
