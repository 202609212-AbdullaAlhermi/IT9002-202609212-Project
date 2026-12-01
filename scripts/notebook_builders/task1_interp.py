# Interpretation paragraphs for notebooks/STUDENTID_Task1.ipynb (design v2), written after looking at the real outputs.
# Every number quoted here was read from the executed notebook / results files.

INTERP["leakage"] = r"""
**Interpretation (`results/leakage_check.csv`).** With a random clause-level split, **48 %** of held-out clauses have their most
similar training clause in the *same contract* (contract-level split: 0 %), and the same default model scores **0.791** instead
of **0.765** macro-F1 — about 0.03 comes from recognising the contract, not the clause type. So we split by contract (also for
Task 2); §4.7 repeats the check with the tuned model.
"""

INTERP["hypotheses"] = r"""
**Interpretation (`results/confusion_hypotheses.csv`, Figure 2).** All nine hypothesised pairs are more similar than the new class's
median (strongest: Non-Transferable License vs License Grant 0.774 vs 0.428; Competitive Restriction Exception vs Exclusivity /
Non-Compete 0.701 / 0.699). The data also suggest unplanned neighbours: Liquidated Damages is closest to Post-Termination Services
(0.610, not Cap On Liability 0.492). These are class *averages*; §4.4 tests real confusions.
"""

INTERP["curation"] = r"""
**Interpretation.** Of CUAD's 13,823 spans, 9,825 are genuine clause categories; the iterative ≥ 60 rule leaves 27 classes
(8,993 Task 2 annotations), 7,830 single-label clauses, and **7,785 Task 1 clauses** after removing 45 validation/test duplicates
of training texts. The rebuild matches all four frozen files exactly. *Honesty note:* the ≥ 60 rule counted clauses in **all**
contracts, test included — class sizes only, no model output.
"""

INTERP["ambiguous"] = r"""
**Why these 557 clauses are held out, and how they are used.** Each was labelled with **two or more** kept categories (510 two,
45 three, 2 four), so a single-label model cannot be scored fairly on them. They are kept for the error analysis (is the
prediction *one of* the valid labels? 190 validation/test clauses), the Part F anomaly study and Task 2. The largest overlap,
**License Grant + Non-Transferable License (163)**, exceeds the 96 single-label Non-Transferable License clauses; Exclusivity +
License Grant (69) and Anti-Assignment + Change Of Control (22) mirror the hypotheses of §2.2.
"""

INTERP["labels"] = r"""
**Interpretation.** Imbalance is **10.7 : 1** (Cap On Liability 650 vs Non-Disparagement 61). Three classes have fewer than 15 test
clauses — **Source Code Escrow (4), Joint Ip Ownership (10), Non-Disparagement (12)** — so their F1 moves in large steps; a
robustness macro-F1 over the other 24 classes is reported. The test split (CUAD's official contracts) differs more from train
than validation does; macro-F1 is insensitive to such shifts in class frequency.
"""

INTERP["length"] = r"""
**Interpretation.** Clauses are short (median 41 words, 95 % ≤ 129) compared with whole contracts (median about 5,000 words), so a
clause fits a transformer window (§3.5). Medians differ by class (27–30 words for Termination For Convenience, Governing Law,
Expiration Date; about 55 for Post-Termination Services), so length alone is weak evidence of the type.
"""

INTERP["study"] = r"""
**Interpretation (all numbers from `results/preprocessing_study.csv`).**
* **No cleaning step reliably helps:** raw text scores **0.757**; no option gains the pre-declared +0.003 (largest: Unicode
  +0.0018), and every CI includes 0. Lower-casing (−0.003), numbers → `num` (−0.004), stemming (−0.004) and lemmatisation
  (−0.009) are rejected — they merge distinctions such as the defined term "Term" vs "term".
* **Stop words:** full NLTK list −0.003 (CI −0.023 to +0.010), legal-aware list **+0.0008 (CI −0.014 to +0.020)**: within noise,
  so the tie-break kept the smallest vocabulary (full list). For legal text that list is the wrong default: it drops negations
  (*not, no, nor*), time and conditions (*until, before, after*), scope (*any, all, each, only*) and modals (*will, should,
  can*); the **legal-aware list** keeps these 46 words and is the domain-appropriate choice. **No final model uses the study's
  word pipeline** (3.8): LogReg and LinearSVC use character 3–6-grams after section-reference replacement, Complement NB keeps
  all stop words.
* **Known limitation of step 3:** in "Sections 4.1 and 4.2" only the first reference becomes `secref`
  (`results/section_ref_lists.json`: 99 train, 15 validation, 19 test clauses); fixing it would change already-tested models.
* **Overall:** the selected pipeline scores 0.754 (−0.003, CI [−0.024, +0.011]); word pairs were worse (−0.015, −0.025). Gains
  must come from the representation and the classifier (3.7, §4). Several 20-class dry-run findings did not replicate.
* **Follow-up:** because a greedy study is path-dependent, §4 re-tests the stop-word step in the tuned grid (validation only):
  keeping stop words is better for every word model (LinearSVC 0.783 vs 0.775, LogReg 0.779 vs 0.771, NB 0.712 vs 0.683).
"""

INTERP["transformer"] = r"""
**Interpretation (`results/token_lengths.json`).** The 99th percentiles are 312 (Legal-BERT) and 314 (BERT-base) tokens, so
`max_length` = **320** for both; under 1 % of clauses are truncated (0.94 % train, 0.49 % validation, 0.55 % test). Total token
counts are close (BERT-base +1.9 %), but Legal-BERT keeps legal terms whole ("licensee", "indemnify") where BERT-base splits them
("li ##cens ##or") — so the ablation changes corpus **and** vocabulary together.
"""

INTERP["task2prep"] = r"""
**Interpretation (`results/task2_input_stats.json`).** Contracts have a median of 33,143 characters (up to 338,211), about 6,600
Legal-BERT tokens (up to 78,958), so 256/128 sliding windows are unavoidable (**42,168 windows** in total). Normalisation would
break the labels: NFKC changes the length of 39 contracts and whitespace collapsing 505 of 510, shifting every later offset — so
Task 2 keeps the raw text and maps word-pieces through the tokenizer's offsets.
"""

INTERP["search"] = r"""
**What the search showed (5,776 configurations, `results/classical_search.csv`).**
* **The linear models lead:** best validation macro-F1 LogReg **0.793**, LinearSVC **0.788**, Complement NB 0.712.
* **Character n-grams won** for both linear models (0.793 / 0.788 vs 0.779 / 0.783 for the best word settings).
* **Balanced class weights mattered more than any cleaning step:** all ten best linear configurations use them (best unweighted:
  0.780 / 0.778).
* **Little else mattered:** `min_df`, `max_df`, `max_features`, `sublinear_tf` move the best score by ≤ 0.01; word pairs helped
  only NB (0.712 vs 0.659); no selected value is on a grid edge.
* **Flat top:** the ten best configurations lie within 0.005 (SVC) and 0.012 (LogReg), so picking the maximum is optimistic
  (winner's curse).
"""

INTERP["valconf"] = r"""
**Interpretation (`results/top_confusions_validation.csv`, `results/confusion_hypotheses_check.csv`).**
* **Most frequent validation confusions** of LogReg: Exclusivity → License Grant and Post-Termination Services → Revenue/Profit
  Sharing (6 each), Non-Transferable License → Anti-Assignment (5).
* **Supported hypotheses:** Non-Transferable License ↔ Anti-Assignment (5 + 3; only 4 of 13 correct) and Competitive Restriction
  Exception → Exclusivity (3 of 11) — the two weakest new classes (recall 0.31 and 0.27).
* **Not observed:** five other pairs (0 confusions; recall 0.73–0.94), weak evidence with 7–16 clauses per class.
* **Unexpected:** confusions between *old* classes (Renewal Term → Expiration Date), so 27 classes are harder overall.
"""

INTERP["test"] = r"""
**Interpretation of the test results (each model scored once; `results/test_eval_log.csv`).**
* **O2 met:** the best TF-IDF model beats the majority baseline (0.006) by **0.788**.
* **LogReg 0.794** [0.752, 0.824] and **LinearSVC 0.786** [0.750, 0.817] are tied (+0.008 [−0.011, +0.024]); LogReg is "best"
  because it was best on *validation* (the rule), and it gives probabilities. Complement NB: 0.713.
* The 24-class robustness numbers agree (0.796, 0.790); validation and test agree for LogReg (0.793 vs 0.794).
* Accuracy (0.829) exceeds macro-F1 because large classes are easier — why macro-F1 is primary.
"""

INTERP["best"] = r"""
**Interpretation of the best classical model (LogReg on character n-grams).**
* **Easy classes have distinctive words:** Governing Law 0.994, No-Solicit Of Employees 0.968; seven classes ≥ 0.91.
* **Six classes below 0.70 recall** (Exclusivity, Liquidated Damages 0.57; Non-Disparagement 0.58; Competitive Restriction
  Exception 0.65; Change Of Control 0.67; Non-Transferable License 0.68).
* **Test confusions repeat validation:** Exclusivity → License Grant (7) / Non-Compete (6), Change Of Control → Anti-Assignment
  (6); Liquidated Damages → Post-Termination Services (5) confirms the data-driven neighbour of §2.2.
* **Rare classes are unmeasured:** all 4 Source Code Escrow clauses come from one contract (no CI possible); Joint Ip
  Ownership F1 0.769 has CI 0.33–1.00 (Figure 10).
* **Interpretable features:** fragments of legal cue words (`assign`, `audit`, `liab`, `escrow`); the word model also shows party
  names (*Sparkling*, *MBE*) — partial memorising that the contract split keeps out of the test score.
"""

INTERP["leakbest"] = r"""
**Interpretation (`results/leakage_check_best_classical.csv`).** For the tuned pipeline a clause-level split gives 0.799 ± 0.016
vs 0.786 ± 0.012 contract-level: still **+0.013** optimistic (half the default model's +0.026), confirming the contract split.
"""

INTERP["sofar"] = r"""
* **Result:** tuned TF-IDF + linear models reach about **0.79 test macro-F1** (LogReg 0.794 [0.752, 0.824]) vs 0.006 for the
  majority baseline.
* **What mattered:** character n-grams and balanced class weights (3.7, 4.3), not text cleaning (3.3).
* **Errors** sit between classes with overlapping legal meaning (Exclusivity / License Grant / Non-Compete, Change Of Control /
  Anti-Assignment); several such clauses genuinely carry two labels (2.6).
* **Honesty notes:** whole-corpus class counts for the ≥ 60 rule; an archived 20-class dry run (D7); multi-label clauses held out;
  US, SEC-filed, English contracts only.

**What we learned → next step.** Bag-of-words models plateau near 0.79 and confuse functionally similar clauses, so §5 tests a
fine-tuned transformer on the same split.
"""

INTERP["featuredec"] = r"""
**Interpretation (`results/feature_decisions.csv`, Figure 7).**
* **Character n-grams vs words: +0.020** unweighted (0.774 vs 0.754) and the best cell with balanced weights (**0.787, +0.033, CI
  +0.001 to +0.066** — the only change in §3 whose CI excludes 0), at 12× the vocabulary (110,858 vs 9,149).
* **Balanced weights interact with the features:** slightly worse for words (−0.007), better for characters (0.774 → 0.787).
* **The sample clause shows why:** redacted text leaves the word model 8 tokens, the character model 237 pieces.
* §4 tunes both decisions with the classifiers; the selected linear models use both.
"""

INTERP["curves"] = r"""
**Interpretation of the curves (Figure 13).**
* **Warm-up:** the loss stays near 3.3 (ln 27, uniform guessing) for about half an epoch, then drops steeply.
* **Legal-BERT:** training loss 1.78 → 0.09, validation loss flat after epoch 2; validation macro-F1 0.730 → 0.795 → 0.817 →
  **0.851** → 0.841, so epoch 4 is selected (first sign of over-fitting at 5).
* **BERT-base learns more slowly** (0.564 after epoch 1) and is still improving at epoch 5 (0.836), checked in §5.9.
"""

INTERP["lrseeds"] = r"""
**Interpretation (Figure 14, seed table, `results/transformer_choice.json`).**
* **Learning rate:** both models are best at **5e-5** (Legal-BERT 0.839 / 0.834 / **0.851**, BERT-base 0.760 / 0.797 / **0.836** at
  2e-5 / 3e-5 / 5e-5); the edge is checked in §5.9.
* **Seeds:** **0.848 ± 0.004** (Legal-BERT) vs **0.826 ± 0.009** (BERT-base); every Legal-BERT seed beats every BERT-base seed.
  The test run (seed 42) is the best seed, so its validation score is slightly optimistic.
* **Class-weighted loss not adopted:** +0.0004 (0.849 ± 0.012), far below the seed spread and less stable.
"""

INTERP["results5"] = r"""
**Interpretation of the results (each model scored on test once; `results/test_eval_log.csv`).**
* **Legal-BERT: test macro-F1 0.871** [0.836, 0.896] (robust-24 0.866, accuracy 0.891).
* **O3 / H1 supported:** +0.077 [+0.047, +0.110] over the best classical model (0.794); no resample favoured it.
* **Ablation — legal pre-training helps:** Legal-BERT − BERT-base **+0.045** [+0.018, +0.064] (validation: +0.022 on 3-seed
  means) with everything else identical; even BERT-base beats LogReg (+0.032 [+0.007, +0.064]).
* **Caveat:** corpus and vocabulary change together; token counts are almost equal (69.3 vs 70.6), and an EDGAR overlap with
  CUAD cannot be checked.
* **Budget:** about 95 s per 5-epoch run (3.7 GB), 21.0 min for the 13-run plan; 109.5 M parameters; inference about 1,030
  clauses/s on the GPU, 19/s on the CPU.
"""

INTERP["perclass"] = r"""
**Interpretation of the per-class analysis (`results/per_class_f1_models.csv`).**
* **Legal-BERT beats the best classical model on 23 of 27 classes**, most on concept-defined classes: Warranty Duration and Volume
  Restriction (+0.22), **Exclusivity (+0.19; F1 0.549 → 0.738)**, Liquidated Damages (+0.18).
* **New classes:** best for Competitive Restriction Exception (0.757), Liquidated Damages (0.810), Non-Disparagement (0.857);
  Source Code Escrow 1.000 rests on one contract. The classical model wins No-Solicit Of Employees (0.968 vs 0.882).
* **Non-Transferable License stays hardest** (F1 0.611, recall 0.58): 6 of 19 predicted as Anti-Assignment; typical examples are
  multi-label and held out (2.6).
* **O5 (recall ≥ 0.70 for every class): NOT MET** — Non-Transferable License (0.58) and Change Of Control (0.63); BERT-base misses
  on 5 classes, the classical model on 6.
* **Class size matters less** (Spearman size vs F1: 0.25 vs 0.44 classical, Figure 16).
"""

INTERP["sensitivity"] = r"""
**Interpretation (`results/transformer_lr_sensitivity.csv`, `results/transformer_epoch_sensitivity.json`).**
* **Not above the grid:** 7e-5 / 1e-4 give 0.850 / 0.840 (Legal-BERT) and 0.830 / 0.820 (BERT-base), both below 5e-5.
* **More epochs barely help BERT-base:** 0.838 after 8 epochs vs 0.836; the validation gap shrinks only from 0.015 to 0.014.

**What we learned → next step.** Legal-BERT is the best Task 1 model (0.871) and legal pre-training adds +0.045, so §6 checks the
recipe against a published number.
"""

INTERP["ledgar_compare"] = r"""
**Interpretation (`results/ledgar_comparison.csv`, `results/ledgar_results.json`, Figure 30).**
* **Published result reproduced:** **88.65 µ-F1 / 82.68 m-F1** vs **88.2 / 83.0** (LexGLUE Table 3, p. 4317); both published values
  lie inside our 95 % CIs ([88.0, 89.3], [81.4, 83.8]); validation 88.5 ± 0.1 / 81.9 ± 0.2 vs 88.5 ± 0.0 / 82.2 ± 0.3.
* **TF-IDF + SVM:** 88.09 / 82.84 vs 87.2 / 82.4 (our grid may simply be better).
* **Fine-tuning hardly helps on LEDGAR:** −0.16 m-F1 points [−1.15, +1.26], as in the paper.
* **Differences:** ≤ 10 vs 20 epochs (likely costs a few tenths of m-F1), 3 vs 5 seeds, AdamW defaults, bf16, RTX 5080 (5.8 min
  per epoch, 3.0 h total vs 21 min per epoch), current HF data copy, max length 512. Metrics, labels, split and reporting rule
  are identical.
"""

INTERP["ledgar_relate"] = r"""
**Interpretation — relating LEDGAR to CUAD (`results/ledgar_vs_cuad.csv`).** The numbers can be explained, not compared:
* **Different labels and sizes:** 27 clause *types* vs 100 provision *topics* with near-duplicate names; 5,315 vs 60,000 training
  clauses; contract vs chronological split. Micro-F1 is similar (89.1 vs 88.6), macro-F1 not (87.1 vs 82.7).
* **The informative contrast is the gap to TF-IDF:** **+7.7 points** on CUAD, about 0 on LEDGAR.
* **Learning-curve check (validation, one seed):** with 5,000 LEDGAR provisions Legal-BERT leads by **+2.25 µ-F1 / +3.61 m-F1**,
  with 60,000 by +0.16 / +0.28 — pre-training pays off when data are scarce; CUAD's functional categories plausibly explain the rest.
* **Same checkpoint and protocol; different hyper-parameters** (paper set-up on LEDGAR, our §5 recipe on CUAD).

**What we learned → next step.** Our recipe reproduces the published LEDGAR result, so §7 puts every Task 1 model in one table.
"""

INTERP["eval_table"] = r"""
**Interpretation (`results/task1_comparison_table.csv`, `results/task1_paired_bootstraps.csv`, Figure 31).**
* **Ranking (test macro-F1):** Legal-BERT **0.871** > LoRA 0.829 (Part F3) > BERT-base 0.826 > LogReg 0.794 ≈ LinearSVC 0.786 >
  ComplementNB 0.713 > Qwen2.5-3B 0.556 > Qwen2.5-1.5B 0.451 > majority 0.005; robust-24 gives the same order.
* **Key paired differences all exclude 0:** Legal-BERT − LogReg +0.077; LogReg − majority +0.788; Legal-BERT − BERT-base +0.045;
  Legal-BERT − LLMs +0.420 / +0.314; 3B − 1.5B +0.106.
* **Cost per 1,000 clauses:** classical about $0.00001 (< 1 ms), transformers $0.0002 (6 ms), LLMs $0.008–0.015 (126–190 ms);
  model selection took 3,433 s (classical grid) and 1,262 s (transformer plan).
* **Risk classes:** Legal-BERT has the best recall for Cap On Liability (0.948) and Liquidated Damages (0.810), but only 0.633 for
  **Change Of Control** (LogReg 0.673, Qwen2.5-1.5B 0.714) — its weak spot.
* **Confusion matrices:** clean diagonals for trained models; "column smears" for the LLMs (one label predicted for many classes).
"""

INTERP["eval_ablation"] = r"""
**Interpretation.** Legal pre-training adds **+0.045** [+0.018, +0.064] test macro-F1 (robust-24 +0.036; validation 3-seed means
0.848 vs 0.826). It is not a learning-rate artefact (both peak at 5e-5), not under-training of BERT-base (8 epochs: gap 0.015 →
0.014) and not sequence length (69.3 vs 70.6 tokens). Corpus and vocabulary change together, so this is the effect of legal
pre-training as a package.
"""

INTERP["eval_errors"] = r"""
**Interpretation (`results/error_examples_task1.csv`, `results/error_patterns_task1.json`, `results/ambiguous_check.csv`).**
* **158 of 1,444 test clauses wrong (10.9 %)**, mostly with lower confidence (0.80 vs 0.97; 51 % of errors but 7 % of correct
  predictions below 0.9), so routing low-confidence clauses to a human would catch half the errors; two of the six sampled
  errors still have confidence ≥ 0.99.
* **The six sampled errors:** two overlapping legal functions, two with the deciding context outside the span, one multi-label
  clause, one 11-word annotation fragment — mostly how the data are cut and labelled.
* **Functional neighbours dominate:** Change Of Control → Anti-Assignment (10, 20 %), Non-Transferable License → Anti-Assignment
  (6, 32 %), Exclusivity → License Grant (6), mirroring the multi-label combinations (163, 69, 22). Only one §2.2 hypothesis
  is confirmed on Legal-BERT's errors.
* **Length and contracts:** error rate 12.1 % / 9.5 % / 11.2 % (short / medium / long); the 5 worst of 53 contracts hold 42 % of
  the errors, hence the contract bootstrap.
* **Multi-label clauses:** Legal-BERT predicts one of the valid labels for **93.0 %** (test split 91.8 %).

**What we learned → next step.** Most errors sit between clause types that do the same legal job and many are confident, so Part
F1 (§8) flags clauses that read unusually for their type.
"""

INTERP["eval_published"] = r"""
**Interpretation (`results/published_comparisons.csv`).**
* **Task 1 — LEDGAR (identical dataset and rule):** 88.65 / 82.68 vs the paper's 88.2 / 83.0 (Legal-BERT) and 88.09 / 82.84 vs
  87.2 / 82.4 (TF-IDF + SVM); reproduced within our CIs. Differences: epochs, seeds, bf16, optimiser details, hardware.
* **Task 2 — CUAD paper (equivalent, not identical):** same test contracts and matching rule, but 27 vs 41 categories and a tagger
  vs QA. Our AUPR (58.7 %) exceeds the paper's best (48.2 %), but our curve stops at 66 % recall and our P@80 %R is 0 vs 44.0 %,
  so **we do not claim to beat the paper**; difficulty ranks agree moderately (Spearman 0.67).
"""

INTERP["eval_limitations"] = r"""
* **Data and coverage:** English, US, SEC-filed contracts of mostly large companies; no claim of transfer to other jurisdictions,
  languages or small-business contracts. Even within CUAD the licence and franchise families are weaker (§7.8).
* **Privacy:** public filings naming companies and signatories, used as distributed (CC BY 4.0); no new personal data; raw data
  not redistributed.
* **Over-reliance:** decision support, not legal advice. The classifier is wrong on 1 clause in 9, sometimes with confidence
  ≥ 0.99; the extractor misses about 4 in 10 clauses (macro recall 0.58; maximum recall 66 %). Show outputs with confidence.
* **Annotation and rare classes:** spans range from 9-word fragments to sections; 557 multi-label clauses are held out; exact-
  boundary F1 in Task 2 is 0.37; Source Code Escrow (4), Joint Ip Ownership (10) and Non-Disparagement (12) have very wide CIs.
* **Licences and compute:** CUAD and LEDGAR CC BY 4.0; Legal-BERT CC BY-SA 4.0; bert-base and Qwen2.5-1.5B Apache-2.0;
  **Qwen2.5-3B Qwen Research Licence** (research only); Llama not used. About 5.0 GPU hours and 1.3 CPU hours are logged
  (`results/compute_budget.csv`; LEDGAR 3.0 h); energy not estimated.

**Honesty-log items:** (1) the ≥ 60 class rule used whole-corpus counts (sizes only); (2) **D7:** an archived 20-class dry run with
test evaluations preceded approval — never reported, test log reset, every v2 choice re-made on v2 validation; (3) Legal-BERT's
EDGAR pre-training may include CUAD boilerplate (cannot be checked; same for Qwen); (4) Task 1 is single-label; (5) the LLMs are
small, a lower bound; (6) Task 2 is an equivalent, not a replication, of CUAD's QA set-up; (7) anomaly flags have no ground truth.

**Future work:** calibrated abstention (half the errors have confidence < 0.9); multi-label Task 1; retrieval prompting (v4,
0.694 validation) as a pre-declared model; domain-adaptive pre-training; more jurisdictions; a span-ranking extractor to raise
Task 2 recall beyond 66 %; active learning on Change Of Control / Anti-Assignment.
"""

INTERP["eval_subgroups"] = r"""
**Interpretation (`results/subgroups_task1.csv`).**
* **Clause length:** Legal-BERT accuracy is stable (0.879 / 0.905 / 0.888) and beats LogReg in every tercile; short clauses are
  hardest (macro-F1 0.822 vs 0.743).
* **Contract family:** strongest on services (0.947) and development / distribution (0.928); weakest on **licence / IP (0.795)**
  and **franchise (0.789, only 2 test contracts)**, where the gap to TF-IDF is also smallest (+0.016, +0.023).
* **Implication:** reviewers of licence or franchise agreements should expect more errors than the overall 89 % accuracy.
"""

INTERP["anomaly_results"] = r"""
**Interpretation — PART F1 (`results/anomaly_validation.csv`, `results/anomaly_test.csv`, Figure 32). Proxy-evaluated only, not
human-validated.**
* **Choice on validation:** the **fine-tuned Legal-BERT embedding kNN** is the best "unusual wording" scorer (mean AUROC 0.976;
  Mahalanobis 0.958, TF-IDF kNN 0.913, non-fine-tuned kNN 0.848); the doubt score 1 − p(type) (0.987) was not eligible.
* **P1 injected wrong-type pairs (test):** AUROC **0.988** [0.982, 0.992] random, **0.964** [0.955, 0.973] hard; 92 % / 79 % flagged
  at the 5 % operating point, but **7.6 %** of genuine test clauses are flagged (thresholds transfer only approximately).
* **P2 the classifier's own errors:** AUROC 0.867 [0.840, 0.892]; 25 % of 158 errors flagged vs 1.8 % of correct predictions.
* **P3 multi-type clauses:** AUROC 0.714 [0.684, 0.745]; 18 % flagged.
* **Honest reading:** the doubt score is at least as good on every proxy (all are about the *type*), and without fine-tuning the
  kNN falls to 0.882 / 0.823 (P3 0.430, length-driven). The headline score is partly inherited type information; whether its
  flags match what a lawyer finds "unusual" is **not assessed** (blind review not filled).
"""

INTERP["anomaly_inspection"] = r"""
**Length check:** the headline score is almost independent of length (Spearman 0.10); 34 of 110 flagged test clauses have a normal
length. **Blind review:** `results/anomaly_review_sheet.csv` (30 flagged + 30 random, shuffled, key separate) has **not** been
filled, so the human part of O6 is **not assessed**. **Responsible use:** a flag directs attention; "unusual" does not mean wrong
or risky, and 7.6 % of genuine clauses are flagged.
"""

INTERP["lora"] = r"""
**Interpretation — PART F3 (`results/lora_vs_full.csv`, `results/lora_results.json`, Figure 33).**
* **Saves:** **0.61 M trained parameters (0.56 %)** instead of 109.5 M; **11.4 vs 17.4 s per epoch (−34 %)**; **2.3 vs 3.7 GB** GPU
  memory (−37 %); **3.2 MB vs 439 MB** saved weights.
* **Costs:** test macro-F1 **0.829** [0.796, 0.862] vs **0.871**; paired **+0.042** [+0.014, +0.061] for full fine-tuning
  (validation 0.821 ± 0.011 vs 0.848 ± 0.004); still above LogReg and BERT-base; slightly slower at batch 1 (7.9 vs 5.8 ms).
* **Why:** the best rate was the grid's top (1e-3) and every run peaked in its last epoch, suggesting under-training (checked below).
* **Trade-off:** full fine-tuning is cheap here (94 s); LoRA pays off with many tasks, larger models or small GPUs.
"""

INTERP["lora_sensitivity"] = r"""
**Interpretation (`results/lora_sensitivity.csv`).** Not mainly under-training: 10 epochs at 1e-3 peak at 0.826 (epoch 7) vs 0.830
for the tested run, and lr 3e-3 diverges (0.006). The remaining gap looks like a **capacity limit** of LoRA r16 on query/value
(0.56 % of weights, feed-forward frozen); more target modules or a higher rank would be next (not done).
"""

INTERP["demo_task1"] = r"""
Both models give the obvious type to the first three clauses (probabilities ≥ 0.97) and read them as typical; the fragment
"South Dakota" is uncertain for both and is flagged as unusual. A reviewer gets two opinions on the type and a warning when a
clause does not look like its type (flags proxy-evaluated only).
"""
