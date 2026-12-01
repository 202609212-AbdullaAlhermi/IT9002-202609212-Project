# Interpretation texts for notebooks/STUDENTID_LLM.ipynb, written after the cells were run; every number is read from results/.

INTERP["models"] = r"""
**What we use.** Qwen2.5-1.5B-Instruct (1.54 B parameters, Apache-2.0) and Qwen2.5-3B-Instruct (3.09 B, Qwen Research Licence:
research or evaluation use only, attribution above). Both read 32,768 tokens, far more than our longest prompt (about 2,400),
so nothing is cut. They share one family and tokenizer, so the comparison isolates **model size**, not two families as planned
with Llama (deviation D3). The 3B licence would rule it out for a commercial product without a separate licence.
"""

INTERP["validation"] = r"""
**Interpretation (`results/llm_validation_summary.csv`, Figure 26).**
* **Size matters most:** the 3B model wins with every prompt (v1 0.522 vs 0.438, v2 0.563 vs 0.441, v3 0.417 vs 0.330).
* **v2 (descriptions) is best for both models and is chosen for test**; gain over names only: +0.004 (1.5B), +0.041 (3B).
* **The fixed few-shot block v3 hurts** (−0.11 and −0.15 vs v2): answers collapse onto a few labels (3B: *Non-Compete* for 417
  of 1,026 clauses). §6.2 shows the problem is the fixed block, not examples as such.
* **Longer prompts cost time:** 216 → 663 → 1,895 prompt tokens; 0.016 → 0.035 → 0.107 s (1.5B), 0.028 → 0.069 → 0.200 s (3B).
* **Invalid outputs are rare** (0.6 % and 4.3 % with v2) and always name *no* label, e.g. "Non-Solicitation Of Employees".
"""

INTERP["constrained"] = r"""
**Interpretation (`results/llm_constrained_validation.csv`; validation only, not used for any choice).** Forcing one of the 27
labels changes almost nothing (0.441 → 0.439 for 1.5B, 0.563 → 0.568 for 3B; replacing only the invalid answers: 0.440 and 0.571),
and agrees with the free answer on 98 % of valid answers. **Invalid outputs explain less than 0.01 of the ≈ 0.3 gap to
fine-tuning:** the models do not know CUAD's categories; they are not failing to format a correct answer.
"""

INTERP["test"] = r"""
**Interpretation (`results/llm_test_comparison.csv`, `results/llm_paired_bootstrap.csv`).**
* **Test macro-F1:** **0.451** [0.407, 0.475] (1.5B, v2) and **0.556** [0.518, 0.587] (3B, v2), close to validation (0.441,
  0.563), so the prompt choice did not over-fit. Invalid answers 0.6 % and 5.1 %.
* **Fine-tuning is far better:** Legal-BERT (0.871) leads by **+0.420** [+0.386, +0.467] and **+0.314** [+0.274, +0.351]; even
  TF-IDF + LogReg (0.794) beats the 3B model by +0.238 [+0.195, +0.281].
* **Size helps:** 3B − 1.5B = **+0.106** [+0.081, +0.144]. All intervals exclude 0; the 24-class robustness number agrees
  (0.431 and 0.550 vs 0.866).

**What we learned → next step.** Prompted small models are far below fine-tuning, so §8 looks at which classes cause this and
§9 at whether they at least win on cost or speed.
"""

INTERP["perclass"] = r"""
**Interpretation (`results/llm_per_class.csv`, Figures 27–28).**
* **Handled well:** classes whose names say what the clause says — *Governing Law* (3B: 0.98), *Audit Rights* and *Insurance*
  (0.92), *Renewal Term* (0.88), *Expiration Date* (0.81), within about 0.1 of Legal-BERT.
* **Not handled:** classes defined by CUAD's conventions — *Competitive Restriction Exception* 0.00 (labelled as the restriction
  itself), *Post-Termination Services* 0.08, *Volume Restriction* 0.20, *Rofr/Rofo/Rofn* 0.23, *Non-Transferable License* 0.17
  (111 predictions for 19 true clauses).
* **Plausible readings of the label name:** a time limit for claims answered as *Warranty Duration* (21 of 115 caps); a
  no-solicit clause as *Non-Compete*. A fine-tuned model learns CUAD's conventions from 5,315 examples; a prompt has one line each.
* **Descriptions help most for jargon** (3B, validation: *Rofr/Rofo/Rofn* 0.17 → 0.40, *Covenant Not To Sue* 0.00 → 0.27). The 1.5B
  model uses *Liquidated Damages* and *Exclusivity* as catch-alls (106 and 115 predictions for 21 and 44 true clauses).
"""

INTERP["cost"] = r"""
**Interpretation (`results/llm_cost.json`, Figure 29).** Measured time × the stated hourly price:
* **Latency (batch 1, median):** TF-IDF 0.5 ms (CPU), Legal-BERT 5.8 ms, Qwen 1.5B 126 ms, Qwen 3B 190 ms. The LLMs read a
  ~730-token prompt and *generate* the answer; Legal-BERT reads the clause once.
* **Throughput (batched):** about 4,800, 1,000, 28 and 15 clauses per second. **Peak GPU memory:** 0.6 GB vs 7.0 and 11.2 GB.
* **Cost per 1,000 clauses (batched):** $0.00001, $0.0002, $0.008, $0.015 (batch 1: $0.00003, $0.0013, $0.028, $0.043). Tiny in
  absolute terms, but the 3B model costs about 70× Legal-BERT per clause; in exchange the LLMs need no training (Legal-BERT: 94 s).
* **Caveat:** AWS on-demand prices (g6.xlarge L4 / c7i.xlarge, us-east-1, read 2026-10-22) applied to RTX 5080 timings; an L4 is
  likely slower, so true cloud costs would be higher for all GPU models. API fee 0 (local models).

**What we learned → next step.** The prompted models are less accurate, slower and dearer per clause; their one advantage, no
labelled data, is weighed in §10.
"""

INTERP["discussion"] = r"""
On our task the fine-tuned Legal-BERT is better (0.871 vs 0.556 macro-F1), faster (6 vs 190 ms per clause) and cheaper. A
prompted model is still the better choice when:
1. **No labelled data exist yet** — it gives 0.56 macro-F1 and above 0.8 F1 on self-explanatory classes on day one (with a few
   labelled examples retrieved into the prompt, 0.694 on validation, §6.2); Legal-BERT needed 5,315 expert-labelled clauses.
2. **The label set changes** — a new category is one prompt line, not re-annotation and re-training.
3. **Volume is low** — for a few hundred clauses the cost difference is fractions of a cent and no pipeline is needed.
4. **Explanations are wanted** — it can quote the deciding phrase (not evaluated here).
5. **Annotation is being bootstrapped** — its suggestions can pre-label clauses for a human to correct.

Otherwise fine-tuning wins: where a missed risk clause is costly, the ≈ 0.3 lower macro-F1 of the prompted models is decisive.
"""

INTERP["conclusion"] = r"""
* **Result:** prompted without training, Qwen2.5-1.5B and -3B reach **0.451** and **0.556** test macro-F1 vs **0.871** for the
  fine-tuned Legal-BERT and 0.794 for TF-IDF + LogReg (all CIs clear of 0). Descriptions were the best prompt; a fixed few-shot
  block made both models worse.
* **Why the gap:** not formatting (constraining the output changes macro-F1 by < 0.01) but CUAD-specific definitions that names
  and one-line descriptions do not convey.
* **Limitations:** small models only, so a **lower bound** for prompting; one model family (D3); one label order and one example
  per class in v3; prices assumed for a different GPU; the 3B model's research-only licence.
* **Future work:** test the retrieval prompt v4 as a pre-declared model on fresh data, larger models, two-step prompting, and
  LoRA instruction tuning of a small LLM.
"""

INTERP["retrieval"] = r"""
**Interpretation (`results/llm_retrieval_v4_validation.csv`; validation only, analysis).**
* v2 descriptions + the **3 most similar training clauses** give Qwen2.5-3B **0.694** validation macro-F1: +0.131 over v2 and
  +0.277 over v3, with 0.1 % invalid answers and a shorter prompt than v3 (926 vs 1,961 tokens).
* The model largely copies the nearest neighbour's label (82 % of clauses); when the true label is among the three neighbours
  (82.5 %) it is right 89 % of the time, otherwise 9 %.
* Retrieval alone (no LLM) gives **0.655** (nearest label) and **0.661** (majority of 3), i.e. about **75 %** of the gain; the LLM
  adds +0.033 by choosing among the neighbours' labels. So v4 shows the value of labelled examples more than LLM understanding.
* **As decided before this analysis, the tested model stays v2**; v4 was not run on test.
"""
