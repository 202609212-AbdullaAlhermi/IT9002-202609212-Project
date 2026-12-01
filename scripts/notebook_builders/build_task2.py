"""Generate notebooks/STUDENTID_Task2.ipynb (Task 2: clause extraction, Option A sequence labelling).

    python scripts/notebook_builders/build_task2.py      (outputs are cleared; execute the notebook afterwards)
"""
from pathlib import Path

import sys
import nbformat as nbf
sys.path.insert(0, str(Path(__file__).parent))
from colab_cell import COLAB_MD, COLAB_CODE  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "notebooks" / "STUDENTID_Task2.ipynb"
INTERP = {}
interp_file = Path(__file__).with_name("task2_interp.py")
if interp_file.exists():
    exec(interp_file.read_text(encoding="utf-8"), {"INTERP": INTERP})
cells = []


def md(s):
    cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))


def code(s):
    cells.append(nbf.v4.new_code_cell(s.strip("\n")))


def interp(key, default="*Interpretation is written after the cell above has been run.*"):
    md(INTERP.get(key, default))


# =====================================================================================
md(r"""
# IT9002 Natural Language Processing — Individual Project
## Notebook 2 of 3: Task 2 — Clause extraction from whole contracts (Option A, sequence labelling)

**Dataset:** CUAD v1 — https://www.atticusprojectai.org/cuad (data and code: https://github.com/TheAtticusProject/cuad),
CC BY 4.0. Student details: setup cell (`project_info.json`).

| Section | Content |
|---|---|
| 1 | Purpose, link to Task 1, selection criterion |
| 2 | Data format: windows, token labels, decoder, **oracle check** (Part A preprocessing) |
| 3 | Evaluation code and its tests |
| 4–5 | Baseline (TF-IDF segments) and main model (Legal-BERT tagger) |
| 6–8 | Test evaluation (O4), CUAD-paper comparison, error analysis (Part C) |
| 9–11 | DEMO, conclusion, evaluation summary |
| 12 | PART F2 pipeline |

### How to run
*Run All*. Heavy steps have switches (`RETRAIN`, `RUN_SEARCH`); with `False` the saved results of the real run
are used, and without `models/` the saved predictions are shown.
""")

md(COLAB_MD)
code(COLAB_CODE)

md(r"""
## 0. Setup
""")

code(r'''
import sys, os, json, platform, subprocess, importlib, re, time, warnings, contextlib, io
from pathlib import Path
IN_COLAB = "google.colab" in sys.modules or os.environ.get("IT9002_SIMULATE_COLAB") == "1"
ROOT = next(d for d in [Path.cwd(), *Path.cwd().parents] if (d / "project_info.json").exists())
os.chdir(ROOT); sys.path.insert(0, str(ROOT))

from src import common as C, task2_data as D, span_metrics as M, task2_baseline as B, plotting as PL
for mod in (C, D, M, B, PL):
    importlib.reload(mod)
C.quiet()
import numpy as np, pandas as pd, torch, transformers, sklearn
import matplotlib.pyplot as plt
from transformers import AutoTokenizer
C.set_seed(42); PL.setup_style()
INFO = C.load_project_info()
C.register_needs_models()
print(f"Student: {INFO['STUDENT_NAME']} | ID: {INFO['STUDENT_ID']} | {INFO['COURSE_CODE']} {INFO['COURSE_NAME']}")
print("Dataset:", INFO["DATASET_URL"], "|", INFO["DATASET_CODE_URL"])
print(f"Python {platform.python_version()} | torch {torch.__version__} | transformers {transformers.__version__} | "
      f"scikit-learn {sklearn.__version__} | GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'}")

C.ensure_data(INFO["GITHUB_URL"])
cs, spans = C.load_contract_split(), C.load_task2_spans()
CATS = sorted(spans.category.unique()); K = len(CATS); CIDX = {c: i for i, c in enumerate(CATS)}
SPLIT = {s: list(cs[cs.split == s].contract) for s in ["train", "validation", "test"]}
TEXT = {c: C.load_contract_text(c) for c in cs.contract}
text_of = lambda c, s, e: TEXT[c][s:e]
CKPT = "nlpaueb/legal-bert-base-uncased"
tok = AutoTokenizer.from_pretrained(CKPT)
corpus = D.load_corpus(tok, ROOT / "models" / "task2_cache" / "corpus_legalbert.pkl", list(cs.contract), C.load_contract_text)
print(f"{len(cs)} contracts | {len(spans):,} (span, category) annotations | {K} categories | fast tokenizer: {tok.is_fast}")
''')

# =====================================================================================
md(r"""
## 1. Purpose and link to Task 1
**Task 1** labels a clause that has already been found; **Task 2** finds the clauses of each type in a whole contract. Task 2
uses the **same corpus, 27 categories and contract split** as Task 1, keeps the multi-category clauses (extraction is
multi-label) and is scored on **all 102 official CUAD test contracts**, including 9 with no clause of the 27 types. Part F
chains the two: extract → confirm the type → flag unusual wording.

**Selection criterion (recall first).** For a reviewer a *missed* clause may never be read, while a *false flag* is dismissed in
seconds. So every Task 2 choice (baseline settings, loss, epochs, window, decoding thresholds) is made on **validation** with
**macro-F2 at IoU 0.5** (F-beta with β = 2, which treats recall as twice as important as precision), ties → higher recall. P, R, F1, F2
and CUAD's AUPR and precision at 80 % / 90 % recall are all reported.

Task 2 is **Option A** of the brief; the approved proposal named Option D (topic modelling) — changed after the tutor's
feedback (deviation D2).
""")

# =====================================================================================
md(r"""
## 2. Data in the required format

### 2.1 Contracts and gold spans
Each annotation is a character range in the original contract; the cell checks that every range reproduces its text exactly.
""")

code(r'''
assert all(TEXT[r.contract][r.start:r.end] == r.text for r in spans.itertuples()), "an offset does not match the text"
print(f"All {len(spans):,} gold spans match the contract text at their character offsets.")
summary = pd.DataFrame({
    "contracts": cs.split.value_counts(),
    "contracts with >= 1 span": spans.groupby("split").contract.nunique(),
    "annotations": spans.split.value_counts(),
    "distinct spans": spans.drop_duplicates(["contract", "start", "end"]).groupby("split").size(),
    "multi-category annotations": spans[spans.n_categories_on_span > 1].split.value_counts(),
}).loc[["train", "validation", "test"]]
summary.loc["total"] = summary.sum()
display(summary)
SPAN_FREE_TEST = sorted(set(SPLIT["test"]) - set(spans[spans.split == "test"].contract))
print(f"Test contracts without any span of the 27 categories: {len(SPAN_FREE_TEST)}")
span_chars = spans.end - spans.start
print(f"Span length in characters: median {span_chars.median():.0f}, 95th percentile {span_chars.quantile(.95):.0f}, max {span_chars.max():,}")
''')

md(r"""
### 2.2 Tokenisation and sliding windows
The fast tokenizer gives each word-piece its character range (offset mapping), so labels are placed without changing the text.
That is why Task 2 does **no text cleaning**: the gold labels are character ranges marked by lawyers on the original filing, and
any normalisation would shift them (Task 1 §3.6); lower-casing happens inside the tokenizer. Contracts exceed the 512-token
limit, so they are cut into overlapping windows; four window / stride settings are compared below.
""")

code(r'''
ntok = pd.Series({c: len(v["ids"]) for c, v in corpus.items()})
print(f"Word-piece tokens per contract: median {ntok.median():,.0f}, 95th percentile {ntok.quantile(.95):,.0f}, max {ntok.max():,}")
span_tok = []
for r in spans.drop_duplicates(["contract", "start", "end"]).itertuples():
    rng = D.span_token_range(corpus[r.contract]["offsets"], r.start, r.end)
    span_tok.append((r.contract, rng[0], rng[1]))
span_tok = pd.DataFrame(span_tok, columns=["contract", "t0", "t1"]); span_tok["n"] = span_tok.t1 - span_tok.t0 + 1
bench = json.load(open(C.RESULTS_DIR / "task2_benchmark.json"))
rows = []
for win, stride in [(128, 64), (256, 128), (384, 192), (510, 255)]:
    n_win = {s: sum(len(D.make_windows(ntok[c], win, stride)) for c in SPLIT[s]) for s in SPLIT}
    inside = []   # a span is inside a window iff the last window starting at or before its first token ends after it
    for c, g in span_tok.groupby("contract", sort=False):
        w = np.array(D.make_windows(int(ntok[c]), win, stride))
        i = np.searchsorted(w[:, 0], g.t0.values, side="right") - 1
        inside.append((i >= 0) & (g.t1.values < w[np.maximum(i, 0), 1]))
    share_in = np.concatenate(inside).mean()
    b = bench[f"{win}/{stride}"]
    rows.append({"window/stride": f"{win}/{stride}", **{f"windows {s}": n_win[s] for s in SPLIT},
                 "spans longer than a window %": 100 * (span_tok.n > win).mean(),
                 "spans fully inside >= 1 window %": 100 * share_in,
                 "ms per step (batch 16)": b["ms_per_step_batch16"], "projected minutes per epoch": b["projected_epoch_minutes"],
                 "peak GPU GB": b["peak_gpu_mem_gb"]})
win_tab = pd.DataFrame(rows).set_index("window/stride")
win_tab.to_csv(C.RESULTS_DIR / "task2_window_choice.csv")
display(win_tab.round(2))
print(f"Gold span length in word-pieces: median {span_tok.n.median():.0f}, 95th percentile {span_tok.n.quantile(.95):.0f}, max {span_tok.n.max():,}")
''')

interp("windows")

md(r"""
### 2.3 Label format: INSIDE and BEGIN for each category (54 targets per token)
Per word-piece and category: **INSIDE** (overlaps a gold span of that category) and **BEGIN** (first word-piece of such a span);
several can be "yes" at once (multi-label); [CLS], [SEP] and padding are masked. BEGIN is needed because same-category clauses
often **touch**; with INSIDE only they would merge into one.
""")

code(r'''
d = spans.drop_duplicates(["contract", "category", "start", "end"]).sort_values(["contract", "category", "start"])
d["prev_end"] = d.groupby(["contract", "category"]).end.shift()
nb = d.dropna(subset=["prev_end"])
touch = (nb.start - nb.prev_end) <= 1
print(f"Neighbouring same-category span pairs: {len(nb):,}; touching or overlapping (gap <= 1 character): {touch.sum():,} "
      f"({100 * touch.mean():.1f} %)")

LABELS = {c: D.token_labels(corpus[c]["offsets"], [(CIDX[r.category], r.start, r.end) for r in spans[spans.contract == c].itertuples()], K)
          for c in cs.contract}
pos_share = np.concatenate([LABELS[c] for c in SPLIT["train"]])[:, :K].mean()
print(f"Share of (token, category) INSIDE targets that are positive in train: {100 * pos_share:.2f} % -> heavy imbalance")

ex = nb[touch].iloc[0]
c0, cat0 = ex.contract, ex.category
s0, e0 = int(ex.prev_end) - 160, int(ex.start) + 160
offs = corpus[c0]["offsets"]; tsel = np.flatnonzero((offs[:, 1] > s0) & (offs[:, 0] < e0))
toks = tok.convert_ids_to_tokens([corpus[c0]["ids"][i] for i in tsel])
used = [k for k in range(K) if LABELS[c0][tsel, k].any()]
print(f"\nContract: {c0[:70]}\nCategory with two touching spans: {cat0}\nExcerpt: {TEXT[c0][s0:e0]!r}")
mat = np.vstack([LABELS[c0][tsel][:, used].T, LABELS[c0][tsel][:, [K + k for k in used]].T])
fig, ax = plt.subplots(figsize=(13, 0.5 * len(mat) + 2))
ax.imshow(mat, aspect="auto", cmap=PL.BLUES, vmin=0, vmax=1)
ax.set_yticks(range(len(mat))); ax.set_yticklabels([f"INSIDE {CATS[k]}" for k in used] + [f"BEGIN {CATS[k]}" for k in used], fontsize=8)
step = max(1, len(toks) // 40)
ax.set_xticks(range(0, len(toks), step)); ax.set_xticklabels(toks[::step], rotation=70, fontsize=7); ax.grid(False)
ax.set_title(f"Figure 19. Token-label matrix for a contract excerpt with two touching '{cat0}' spans", fontsize=11)
PL.savefig(fig, 19, "t2_label_matrix"); plt.show()
''')

interp("labels")

md(r"""
### 2.4 Decoder: from per-token probabilities back to character spans
`D.decode`, per category: a span **starts** where INSIDE ≥ θ_inside after an outside token, or where BEGIN ≥ θ_begin; it
**continues** while INSIDE ≥ θ_inside. Confidence = mean INSIDE probability; spans shorter than `min_tokens` are dropped.
Overlapping windows are averaged per token first. Thresholds are tuned on validation (§5.1).
""")

md(r"""
### 2.5 ORACLE CHECK: is the label format lossless enough? (before any training)
The **gold** token labels are decoded and scored against the gold spans (with and without BEGIN): the ceiling of the
formulation, and a test of the evaluation code (a perfect prediction must score close to 1).
""")

code(r'''
SNAPS = {c: (lambda o: (lambda s, e: D.span_token_range(o, s, e)))(corpus[c]["offsets"]) for c in cs.contract}

def spans_df(rows):
    return pd.DataFrame(rows, columns=["contract", "category", "start", "end", "confidence"])

def decode_contracts(probs_of, contracts, ti=0.5, tb=0.5, mt=1, use_begin=True):
    rows = []
    for c in contracts:
        for k, s, e, conf in D.decode(probs_of(c), corpus[c]["offsets"], K, ti, tb, mt, use_begin):
            rows.append((c, CATS[k], s, e, conf))
    return spans_df(rows)

oracle = {}
for split in ["validation", "test"]:
    gold = spans[spans.split == split]
    for use_begin in [True, False]:
        pred = decode_contracts(lambda c: LABELS[c].astype(np.float32), SPLIT[split], use_begin=use_begin)
        for mode in ["iou", "exact"]:
            s = M.summarise(M.count_table(gold, pred, SPLIT[split], CATS, mode=mode, snaps=SNAPS), CATS)
            oracle[f"{split} | {'INSIDE+BEGIN' if use_begin else 'INSIDE only'} | {'IoU>=0.5' if mode == 'iou' else 'exact'}"] = \
                {"macro_f1": s["macro_f1"], "micro_f1": s["micro_f1"]}
oracle_tab = pd.DataFrame(oracle).T
json.dump(oracle, open(C.RESULTS_DIR / "task2_oracle.json", "w"), indent=2)
display(oracle_tab.round(4))
''')

interp("oracle")

# =====================================================================================
md(r"""
## 3. Evaluation code (`src/span_metrics.py`)
**Our entity-level metrics (primary).** Per (contract, category), predictions are matched **one-to-one** to gold spans in order
of confidence; a pair matches at **IoU ≥ 0.5** (character Jaccard, CUAD's threshold) or, strictly, on **exactly the same
word-pieces**. Unmatched predictions are false positives (also in contracts without that category), unmatched gold spans false
negatives. Reported: P, R, F1 and **F2**, micro and **macro over the 27 categories**; choices use **macro-F2 at IoU 0.5** (§1).

**CUAD-style metrics** replicate the official `evaluate.py`: word-set Jaccard ≥ 0.5 on span texts; a gold span is found if *any*
prediction matches; counts pooled; the confidence threshold is swept; **AUPR** and **precision at 80 % / 90 % recall** are read
from the (monotone) curve. **Differences from CUAD:** one-to-one matching at a tuned threshold vs a sweep; character IoU vs word
Jaccard (both computed); 27 vs 41 categories; mean INSIDE probability vs a QA answer probability as confidence.

**Uncertainty:** contract-level bootstrap (1,000 resamples). Unit tests below check metrics and decoder.
""")

code(r'''
sys.path.insert(0, str(ROOT / "tests"))
import test_task2
importlib.reload(test_task2)
for name in [n for n in dir(test_task2) if n.startswith("test_")]:
    getattr(test_task2, name)()
    print("passed:", name)
BASE, TAG = "t2_tfidf_segments_f2", "t2_legalbert_tagger_f2"
def pick(df, f2="val_macro_f2", rec="val_macro_recall", then=()):
    """Selection rule of Task 2: highest validation macro-F2 @ IoU 0.5, ties -> higher macro recall (then `then`)."""
    cols = [f2, rec] + [c for c, _ in then]
    return df.sort_values(cols, ascending=[False, False] + [asc for _, asc in then]).iloc[0]
''')

# =====================================================================================
md(r"""
## 4. Baseline: TF-IDF segment classifier (`t2_tfidf_segments_f2`)
*Because the oracle check (§2.5) shows the label format loses almost nothing (0.998), every gap from here on comes from the models.*

Contracts are cut into **segments** (`src/task2_baseline.py`: line breaks, sentence ends, inline enumerations); a segment is
positive for a category if ≥ 50 % of its characters lie in a gold span of it. One TF-IDF (word 1–2-grams) feeds 27 binary
Logistic Regressions; neighbouring positive segments are merged into one span. C, class weights and the threshold are chosen on
**validation** by macro-F2 (grid down to 0.03, extended automatically if the optimum is on its edge). The **oracle ceiling**
(perfect segment classification) shows what the segmentation itself costs.
""")

code(r'''
SEGS = {c: B.segment(TEXT[c]) for c in cs.contract}
seg_len = pd.Series([e - s for c in SEGS for s, e in SEGS[c]])
print({s: f"{sum(len(SEGS[c]) for c in SPLIT[s]):,} segments" for s in SPLIT},
      f"| segment length median {seg_len.median():.0f} chars, 95th percentile {seg_len.quantile(.95):.0f}")
SEG_Y = {c: B.segment_labels(SEGS[c], [(CIDX[r.category], r.start, r.end) for r in spans[spans.contract == c].itertuples()], K)
         for c in cs.contract}
seg_oracle = {}
for split in ["validation", "test"]:
    rows = [(c, CATS[k], s, e, conf) for c in SPLIT[split]
            for k, s, e, conf in B.merge_segments(SEGS[c], SEG_Y[c], SEG_Y[c].astype(float))]
    sm = M.summarise(M.count_table(spans[spans.split == split], spans_df(rows), SPLIT[split], CATS), CATS)
    seg_oracle[split] = {"macro_f1": sm["macro_f1"], "micro_f1": sm["micro_f1"]}
json.dump(seg_oracle, open(C.RESULTS_DIR / "task2_segment_oracle.json", "w"), indent=2)
print("Segmentation ORACLE ceiling (macro-F1 / micro-F1 at IoU 0.5):",
      {k: (round(v["macro_f1"], 4), round(v["micro_f1"], 4)) for k, v in seg_oracle.items()})
''')

code(r'''
RUN_SEARCH = False      # True re-runs scripts/t2_baseline_search.py (about 4 min on the CPU)
if RUN_SEARCH:
    subprocess.run([sys.executable, "scripts/t2_baseline_search.py"], check=True)
bsearch = pd.read_csv(C.RESULTS_DIR / "task2_f2_baseline_search.csv", keep_default_na=False)
bchoice = json.load(open(C.RESULTS_DIR / "task2_f2_baseline_choice.json"))
print(f"{len(bsearch)} settings searched on validation; selected by macro-F2: C = {bchoice['C']:g}, class_weight = "
      f"{bchoice['class_weight']}, threshold = {bchoice['threshold']} -> F2 {bchoice['val_macro_f2']:.4f}, F1 {bchoice['val_macro_f1']:.4f}, "
      f"P {bchoice['val_macro_precision']:.3f}, R {bchoice['val_macro_recall']:.3f} (thresholds tried: {bchoice['thresholds_tried']})")
display(bsearch.sort_values(["val_macro_f2", "val_macro_recall"], ascending=False).head(5)
        [["C", "class_weight", "threshold", "val_macro_f2", "val_macro_f1", "val_macro_precision", "val_macro_recall"]].round(4))
fig, axes = plt.subplots(1, 2, figsize=(12, 3.8), sharey=True)
for ax, w in zip(axes, ["None", "balanced"]):
    g = bsearch[bsearch.class_weight == w].sort_values("threshold")
    for k, (Cval, gg) in enumerate(g.groupby("C")):
        ax.plot(gg.threshold, gg.val_macro_f2, "o-", markersize=4, linewidth=1.6,
                color=[PL.AQUA, PL.BLUE, PL.VIOLET, PL.ORANGE, PL.RED, PL.GREEN][k], label=f"C = {Cval:g}")
    ax.set_title("no class weights" if w == "None" else "balanced class weights"); ax.set_xlabel("decision threshold")
    ax.legend(fontsize=7.5)
axes[0].set_ylabel("validation macro-F2 @ IoU 0.5")
fig.suptitle("Figure 20. TF-IDF segment baseline: validation macro-F2 over C, class weights and threshold", fontweight="bold", y=1.03)
PL.savefig(fig, 20, "t2_baseline_search"); plt.show()
''')

code(r'''
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from joblib import Parallel, delayed

def seg_matrix(contracts):
    texts, index = [], []
    for c in contracts:
        texts += [TEXT[c][s:e] for s, e in SEGS[c]]; index += [(c, s, e) for s, e in SEGS[c]]
    return texts, index

tf_cfg = {**bchoice["tfidf"], "ngram_range": tuple(bchoice["tfidf"]["ngram_range"])}
tr_text, _ = seg_matrix(SPLIT["train"])
Ytr = np.vstack([SEG_Y[c] for c in SPLIT["train"]])
with C.timer(BASE, "train_final", notes="TF-IDF + 27 one-vs-rest LogReg, recall-first (macro-F2) config, train segments"):
    bvec = TfidfVectorizer(**tf_cfg).fit(tr_text)
    Xtr = bvec.transform(tr_text)
    bmodels = Parallel(n_jobs=14)(delayed(lambda k: LogisticRegression(C=bchoice["C"], class_weight=bchoice["class_weight"],
                                                                       solver="liblinear", max_iter=2000).fit(Xtr, Ytr[:, k]))(k)
                                  for k in range(K))

def baseline_predict(contracts, threshold):
    texts, index = seg_matrix(contracts)
    X = bvec.transform(texts)
    P = np.column_stack([m.predict_proba(X)[:, 1] for m in bmodels])
    rows, pos = [], 0
    for c in contracts:
        n = len(SEGS[c]); p = P[pos:pos + n]; pos += n
        rows += [(c, CATS[k], s, e, conf) for k, s, e, conf in B.merge_segments(SEGS[c], p >= threshold, p)]
    return spans_df(rows), P

bval_pred, _ = baseline_predict(SPLIT["validation"], bchoice["threshold"])
bval = M.summarise(M.count_table(spans[spans.split == "validation"], bval_pred, SPLIT["validation"], CATS), CATS)
print(f"Baseline validation macro-F2 @ IoU 0.5 after refit: {bval['macro_f2']:.4f} (search: {bchoice['val_macro_f2']:.4f})")
assert abs(bval["macro_f2"] - bchoice["val_macro_f2"]) < 1e-9
''')

interp("baseline")

# =====================================================================================
md(r"""
## 5. Main model: Legal-BERT token tagger
*Because the baseline is capped by its segmentation (0.859 even with a perfect classifier, §4), the main model labels
word-pieces directly.*

**Model.** `nlpaueb/legal-bert-base-uncased` + **54 sigmoid outputs** (INSIDE + BEGIN × 27); AdamW lr 5e-5, batch 16, 4 epochs, bf16.

**Imbalance.** (1) every window with a gold span + a random 20 % of span-free windows, re-drawn each epoch; (2) the **loss**,
chosen on validation among plain BCE, positive-weighted BCE (`clip(sqrt(neg/pos), 1, 30)`) and focal loss (γ = 2).

**Rules fixed before training** (validation macro-F2 at IoU 0.5, default thresholds 0.5 / 0.5 / 1, ties → higher recall): best
epoch per variant (seed 42) → best variant → if its best epoch is the last, re-train for 8 epochs and adopt if better → seeds 43
and 44 repeat the recipe (mean ± std) → **the test model is seed 42**.
""")

code(r'''
RETRAIN = False     # True runs: python scripts/train_task2.py --plan, then --window384  (about 40 min on an RTX 5080)
if RETRAIN:
    subprocess.run([sys.executable, "scripts/train_task2.py", "--plan"], check=True)
    subprocess.run([sys.executable, "scripts/train_task2.py", "--window384"], check=True)
b256 = bench["256/128"]
print(f"Benchmark (window 256 / stride 128): {b256['ms_per_step_batch16']:.0f} ms per step, {b256['windows_per_epoch']:,} windows "
      f"per epoch -> {b256['projected_epoch_minutes']:.1f} min per epoch; whole plan projected "
      f"{bench['projection_256_128']['projected_training_hours'] * 60:.0f} min (training steps only) -> no cuts needed.")
tsearch = pd.read_csv(C.RESULTS_DIR / "task2_f2_search.csv")
tlog = pd.read_csv(C.RESULTS_DIR / "task2_f2_log.csv")
tchoice = json.load(open(C.RESULTS_DIR / "task2_f2_choice.json"))
display(tsearch[["run_id", "variant", "seed", "epochs", "best_epoch", "val_macro_f2", "val_macro_f1", "val_macro_precision",
                 "val_macro_recall", "run_seconds"]].round(4))
print(f"Chosen variant: {tchoice['variant']}, {tchoice['epochs']} epochs (8-epoch rule: {tchoice['epoch_extension']}); "
      f"validation macro-F2 over seeds 42-44: {tchoice['val_macro_f2_mean']:.4f} ± {tchoice['val_macro_f2_std']:.4f} "
      f"(macro-F1 {tchoice['val_macro_f1_mean']:.4f} ± {tchoice['val_macro_f1_std']:.4f}); test model: {tchoice['test_run']}")
''')

code(r'''
fig, axes = plt.subplots(1, 2, figsize=(13, 4))
vcol = {"bce_plain": PL.BLUE, "bce_posw": PL.ORANGE, "focal": PL.AQUA}
ts = tsearch.set_index("run_id")
for rid in tsearch.run_id:
    var, seed, n_ep = ts.loc[rid, "variant"], ts.loc[rid, "seed"], int(ts.loc[rid, "epochs"])
    st = tlog[(tlog.run_id == rid) & (tlog.kind == "step")]; ep = tlog[(tlog.run_id == rid) & (tlog.kind == "epoch")]
    spe = ts.loc[rid, "steps_per_epoch"]
    col = PL.VIOLET if n_ep == 8 else vcol[var]
    ls = "-" if seed == 42 else "--"
    if seed == 42:
        axes[0].plot(st.step / spe, st.train_loss.rolling(10, min_periods=1).mean(), ls, color=col, linewidth=1.6,
                     label=f"{var}, {n_ep} epochs")
    axes[1].plot(ep.epoch, ep.val_macro_f2, ls, marker="o", markersize=4, color=col, linewidth=2 if seed == 42 else 1.2,
                 alpha=1 if seed == 42 else 0.55, label=f"{var}, {n_ep} epochs, seed {seed}")
axes[0].set_yscale("log"); axes[0].set_xlabel("epoch"); axes[0].set_ylabel("training loss (10-point moving mean)")
axes[0].set_title("Training loss (seed 42)"); axes[0].legend(fontsize=8)
axes[1].set_xlabel("epoch"); axes[1].set_ylabel("validation macro-F2 @ IoU 0.5 (default thresholds)")
axes[1].set_title("Validation score per epoch"); axes[1].legend(fontsize=7.5)
fig.suptitle("Figure 21. Legal-BERT tagger: training loss and validation macro-F2 per epoch for the three loss variants and extra seeds",
             fontweight="bold", y=1.03, fontsize=11)
PL.savefig(fig, 21, "t2_tagger_curves"); plt.show()
''')

interp("tagger_training")

md(r"""
### 5.1 Decoding thresholds (validation only)
*Because §5 compared runs at fixed default thresholds, the chosen run's decoder is tuned next.* Grid: θ_inside 0.1–0.8 (low
values favour recall), θ_begin {0.3, 0.5, 0.7}, `min_tokens` {1, 3, 5, 10}; best **validation macro-F2** (ties → higher recall,
then fewer `min_tokens`). **Per-category thresholds** are adopted only if they help on held-out validation contracts in both
directions of a split-half check.
""")

code(r'''
%%needs_models models/task2
TEST_RUN = tchoice["test_run"]
RUN_DIR = ROOT / "models" / "task2" / TEST_RUN
def load_probs(run_dir, split="validation"):
    z = np.load(run_dir / f"{'val' if split == 'validation' else split}_probs.npz")
    return {c: z[f"c{i}"].astype(np.float32) for i, c in enumerate(SPLIT[split])}
VPROBS = load_probs(RUN_DIR)
gold_val = spans[spans.split == "validation"]
TI_GRID = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
def threshold_grid(probs):
    rows = []
    for ti in TI_GRID:
        for tb in [0.3, 0.5, 0.7]:
            for mt in [1, 3, 5, 10]:
                sm = M.summarise(M.count_table(gold_val, decode_contracts(probs.get, SPLIT["validation"], ti, tb, mt), SPLIT["validation"], CATS), CATS)
                rows.append({"theta_inside": ti, "theta_begin": tb, "min_tokens": mt, "val_macro_f2": sm["macro_f2"], "val_macro_f1": sm["macro_f1"],
                             "val_macro_precision": sm["macro_precision"], "val_macro_recall": sm["macro_recall"], "val_micro_f1": sm["micro_f1"]})
    return pd.DataFrame(rows)
grid = threshold_grid(VPROBS); grid.to_csv(C.RESULTS_DIR / "task2_f2_threshold_search.csv", index=False)
best_t = pick(grid, then=[("min_tokens", True)])
TH = {"theta_inside": float(best_t.theta_inside), "theta_begin": float(best_t.theta_begin), "min_tokens": int(best_t.min_tokens)}
d0 = grid[(grid.theta_inside == 0.5) & (grid.theta_begin == 0.5) & (grid.min_tokens == 1)].iloc[0]
print(f"Selected thresholds: {TH} -> validation F2 {best_t.val_macro_f2:.4f}, F1 {best_t.val_macro_f1:.4f}, "
      f"P {best_t.val_macro_precision:.3f}, R {best_t.val_macro_recall:.3f} (defaults 0.5/0.5/1: F2 {d0.val_macro_f2:.4f})")
display(grid.sort_values(["val_macro_f2", "val_macro_recall"], ascending=False).head(5).round(4))
pivot = grid[grid.min_tokens == TH["min_tokens"]].pivot_table(index="theta_begin", columns="theta_inside", values="val_macro_f2")
fig, ax = plt.subplots(figsize=(8.5, 2.8))
im = ax.imshow(pivot.values, cmap=PL.BLUES, aspect="auto")
ax.set_xticks(range(pivot.shape[1])); ax.set_xticklabels(pivot.columns); ax.set_yticks(range(pivot.shape[0])); ax.set_yticklabels(pivot.index)
for i in range(pivot.shape[0]):
    for j in range(pivot.shape[1]):
        ax.text(j, i, f"{pivot.values[i, j]:.3f}", ha="center", va="center", fontsize=8,
                color="white" if pivot.values[i, j] > pivot.values.mean() else PL.INK)
ax.set_xlabel("theta_inside"); ax.set_ylabel("theta_begin"); ax.grid(False); fig.colorbar(im, ax=ax, fraction=0.03)
ax.set_title(f"Figure 22. Validation macro-F2 @ IoU 0.5 of the tagger by decoding thresholds (min_tokens = {TH['min_tokens']})", fontsize=11)
PL.savefig(fig, 22, "t2_threshold_grid"); plt.show()
''')

code(r'''
%%needs_models models/task2
# Split-half check for per-category inside thresholds (validation only, macro-F2)
rng = np.random.default_rng(42)
vc = np.array(SPLIT["validation"]); perm = rng.permutation(len(vc)); halves = [list(vc[perm[:len(vc) // 2]]), list(vc[perm[len(vc) // 2:]])]
def decode_cat(contracts, k, t):
    return [(c, CATS[k], s, e, conf) for c in contracts
            for _, s, e, conf in D.decode(np.c_[VPROBS[c][:, [k]], VPROBS[c][:, [K + k]]], corpus[c]["offsets"], 1, t,
                                          TH["theta_begin"], TH["min_tokens"])]
def macro_f2_with(contracts, ti_map):
    rows = [r for k in range(K) for r in decode_cat(contracts, k, ti_map[k])]
    return M.summarise(M.count_table(gold_val[gold_val.contract.isin(contracts)], spans_df(rows), contracts, CATS), CATS)["macro_f2"]
def cat_f2(contracts, k, t):
    cnt = M.count_table(gold_val[gold_val.contract.isin(contracts) & (gold_val.category == CATS[k])], spans_df(decode_cat(contracts, k, t)),
                        contracts, [CATS[k]])
    p_, r_, _ = M.prf(cnt.tp.sum(), cnt.fp.sum(), cnt.fn.sum())
    return M.fbeta(p_, r_)
check = []
for a, b in [(0, 1), (1, 0)]:
    n_k = {k: (gold_val[gold_val.contract.isin(halves[a])].category == CATS[k]).sum() for k in range(K)}
    tuned = {k: (max(TI_GRID, key=lambda t: cat_f2(halves[a], k, t)) if n_k[k] >= 10 else TH["theta_inside"]) for k in range(K)}
    check.append({"tuned on half": a, "scored on half": b, "global macro-F2": macro_f2_with(halves[b], {j: TH["theta_inside"] for j in range(K)}),
                  "per-category macro-F2": macro_f2_with(halves[b], tuned), "categories with >= 10 spans (tuned)": int(sum(v >= 10 for v in n_k.values()))})
check = pd.DataFrame(check); display(check.round(4))
USE_PER_CAT = bool((check["per-category macro-F2"] > check["global macro-F2"]).all())
json.dump({**TH, "criterion": "validation macro-F2 @ IoU 0.5, ties -> higher recall", "per_category_split_half": check.to_dict(orient="records"),
           "use_per_category": USE_PER_CAT}, open(C.RESULTS_DIR / "task2_f2_thresholds.json", "w"), indent=2, default=float)
print("Per-category thresholds adopted:", USE_PER_CAT, "(only if they help on the held-out half in BOTH directions)")
''')

interp("thresholds")

md(r"""
### 5.2 Window size (validation only)
*Because longer windows fit more gold spans completely (§2.2),* the chosen recipe is also trained with **384/192 windows**
(seed 42). Each window gets its own tuned thresholds; the higher **validation macro-F2** becomes the test model.
""")

code(r'''
%%needs_models models/task2
wsearch = pd.read_csv(C.RESULTS_DIR / "task2_f2_window_search.csv")
W384_RUN = wsearch.run_id.iloc[0]
ts = pd.concat([tsearch, wsearch]).set_index("run_id")
wchoice = pd.read_csv(C.RESULTS_DIR / "task2_window_choice.csv").set_index("window/stride")
cand = {"256/128": (TEST_RUN, VPROBS, grid), "384/192": (W384_RUN, load_probs(ROOT / "models" / "task2" / W384_RUN), None)}
rows = []
for label, (run, probs, g) in cand.items():
    g = threshold_grid(probs) if g is None else g
    b = pick(g, then=[("min_tokens", True)])
    rows.append({"window/stride": label, "run": run, "best epoch": int(ts.loc[run, "best_epoch"]), "val macro-F2 (tuned)": b.val_macro_f2,
                 "val macro-F1 (tuned)": b.val_macro_f1, "val macro P": b.val_macro_precision, "val macro R": b.val_macro_recall,
                 "thresholds (theta_i, theta_b, min_tokens)": (float(b.theta_inside), float(b.theta_begin), int(b.min_tokens)),
                 "gold spans fully inside >= 1 window %": float(wchoice.loc[label, "spans fully inside >= 1 window %"]),
                 "training seconds": float(ts.loc[run, "run_seconds"])})
wtab = pd.DataFrame(rows); wtab.to_csv(C.RESULTS_DIR / "task2_f2_window_comparison.csv", index=False)
display(wtab.round(4))
win = pick(wtab.rename(columns={"val macro-F2 (tuned)": "f2", "val macro R": "r"}), f2="f2", rec="r")
TEST_RUN = win.run
WINDOW, STRIDE = (256, 128) if win["window/stride"] == "256/128" else (384, 192)
if TEST_RUN != tchoice["test_run"]:
    RUN_DIR = ROOT / "models" / "task2" / TEST_RUN; VPROBS = load_probs(RUN_DIR)
ti, tb, mt = win["thresholds (theta_i, theta_b, min_tokens)"]
TH = {"theta_inside": ti, "theta_begin": tb, "min_tokens": mt}
FINAL = {"test_run": TEST_RUN, "window": WINDOW, "stride": STRIDE, **TH, "variant": tchoice["variant"], "epochs": tchoice["epochs"],
         "criterion": "validation macro-F2 @ IoU 0.5, ties -> higher recall"}
json.dump(FINAL, open(C.RESULTS_DIR / "task2_f2_final_choice.json", "w"), indent=2, default=float)
print(f"Chosen window: {WINDOW}/{STRIDE} -> test model {TEST_RUN} with thresholds {TH}")
''')

interp("window_sensitivity")

# =====================================================================================
md(r"""
## 6. Test evaluation (once per model)
Both models are applied to the **102 official test contracts** with the settings fixed on validation and scored once each
(`C.test_once_spans`, which refuses a second evaluation).

*Note on the selection criterion.* An earlier version tuned every Task 2 choice by macro-F1. To match the stated cost (a missed
clause costs more than a false flag), the criterion was changed to macro-F2 and **every choice was re-made on validation
only**; the models here are new runs (`t2_tfidf_segments_f2`, `t2_legalbert_tagger_f2`). The earlier F1-tuned test rows remain
in `results/test_eval_log.csv` and are not used for any choice.
""")

code(r'''
%%needs_models models/task2
gold_test = spans[spans.split == "test"]
btest_pred, _ = baseline_predict(SPLIT["test"], bchoice["threshold"])
tp_file = RUN_DIR / "test_probs.npz"
if not tp_file.exists() and (RUN_DIR / "best").exists():
    subprocess.run([sys.executable, "scripts/train_task2.py", "--predict", TEST_RUN, "--split", "test"], check=True)
if tp_file.exists():
    TPROBS = load_probs(RUN_DIR, "test")
    ttest_pred = decode_contracts(TPROBS.get, SPLIT["test"], TH["theta_inside"], TH["theta_begin"], TH["min_tokens"])
else:
    print("Tagger weights and cached probabilities not found: loading the saved test spans instead.")
    TPROBS = None
    ttest_pred = pd.read_csv(C.RESULTS_DIR / "task2" / f"{TAG}_test_spans.csv")

def full_metrics(pred, probs=None, seg_pos=None):
    out = {}
    cnt = M.count_table(gold_test, pred, SPLIT["test"], CATS)
    s = M.summarise(cnt, CATS); se = M.summarise(M.count_table(gold_test, pred, SPLIT["test"], CATS, mode="exact", snaps=SNAPS), CATS)
    out.update({k: s[k] for k in ["macro_f2", "macro_f1", "micro_f2", "micro_f1", "macro_precision", "macro_recall", "micro_precision", "micro_recall"]})
    out.update({"exact_macro_f1": se["macro_f1"], "exact_micro_f1": se["micro_f1"]})
    pred_in = []
    for c in SPLIT["test"]:
        P = np.zeros((len(corpus[c]["offsets"]), K), dtype=bool)
        for r in pred[pred.contract == c].itertuples():
            rng_ = D.span_token_range(corpus[c]["offsets"], r.start, r.end)
            if rng_:
                P[rng_[0]:rng_[1] + 1, CIDX[r.category]] = True
        pred_in.append(P)
    out.update(M.token_f1(pred_in, [LABELS[c][:, :K] for c in SPLIT["test"]]))
    keys = [(c, k) for c in SPLIT["test"] for k in CATS]
    cur = M.cuad_curve(gold_test, pred, text_of, keys)
    out.update({"cuad_micro_aupr": cur["aupr"], "cuad_prec_at_80_recall": cur["prec_at_80_recall"],
                "cuad_prec_at_90_recall": cur["prec_at_90_recall"]})
    per_cat_aupr = {k: M.cuad_curve(gold_test[gold_test.category == k], pred[pred.category == k], text_of,
                                    [(c, k) for c in SPLIT["test"]])["aupr"] for k in CATS}
    out["cuad_macro_aupr"] = float(np.mean(list(per_cat_aupr.values())))
    free = pred[pred.contract.isin(SPAN_FREE_TEST)]
    out.update({"fp_in_span_free_contracts": int(len(free)), "span_free_contracts_with_any_prediction": int(free.contract.nunique())})
    return out, cnt, s, cur, per_cat_aupr

RES, CNT, SUMM, CURVE, PCAUPR = {}, {}, {}, {}, {}
for name, pred in [(BASE, btest_pred), (TAG, ttest_pred)]:
    RES[name], CNT[name], SUMM[name], CURVE[name], PCAUPR[name] = full_metrics(pred)
cfg_b = {**bchoice, "segmenter": "src/task2_baseline.py"}
cfg_t = {**FINAL, "base_checkpoint": CKPT}
for name, cfg, pred in [(BASE, cfg_b, btest_pred), (TAG, cfg_t, ttest_pred)]:
    C.test_once_spans(name, cfg, RES[name], pred, note=f"selection by validation macro-F2; test macro-F2@IoU0.5 = {RES[name]['macro_f2']:.4f}")
''')

code(r'''
%%needs_models models/task2
t0 = time.perf_counter(); baseline_predict(SPLIT["test"], bchoice["threshold"]); b_inf = time.perf_counter() - t0
run = ts.loc[TEST_RUN]
tagger_inf = json.load(open(RUN_DIR / "test_predict_seconds.json")) if (RUN_DIR / "test_predict_seconds.json").exists() else None
budget = pd.read_csv(C.RESULTS_DIR / "compute_budget.csv")
new_rows = []
if not ((budget.model == TAG) & (budget.stage == "train_final")).any():
    new_rows.append({"model": TAG, "stage": "train_final", "seconds": round(float(run.run_seconds), 2),
                     "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
                     "notes": f"{int(run.epochs)} epochs x {int(run.steps_per_epoch)} steps (batch 16, window {WINDOW}) incl. validation decoding; "
                              f"peak {run.peak_gpu_mem_gb:.1f} GB"})
    if tagger_inf:
        new_rows.append({"model": TAG, "stage": "inference_test_gpu", "seconds": round(tagger_inf["seconds"], 2),
                         "device": torch.cuda.get_device_name(0), "notes": f"{tagger_inf['contracts']} test contracts, all windows, bf16"})
    new_rows.append({"model": BASE, "stage": "inference_test_cpu", "seconds": round(b_inf, 2), "device": "CPU",
                     "notes": f"{len(SPLIT['test'])} test contracts: segmentation + TF-IDF + 27 LogReg + merging"})
    budget = pd.concat([budget, pd.DataFrame([{**r, "timestamp": pd.Timestamp.now().isoformat(timespec="seconds")} for r in new_rows])],
                       ignore_index=True)
    budget.to_csv(C.RESULTS_DIR / "compute_budget.csv", index=False)
bt = budget[budget.model.isin([TAG, BASE, "t2f2_window_sensitivity", "t2f2_tfidf_segments"])].drop_duplicates(["model", "stage"])
display(bt[["model", "stage", "seconds", "device", "notes"]])
plan_s = pd.read_csv(C.RESULTS_DIR / "task2_f2_search.csv").run_seconds
print(f"Whole tagger plan (3 variants, 8-epoch run, seeds 43/44): {plan_s.sum():,.0f} s GPU = sum of the {len(plan_s)} per-run "
      "times in results/task2_f2_search.csv")
if tagger_inf:
    print(f"Tagger inference: {tagger_inf['seconds_per_contract']:.3f} s per contract on the GPU -> "
          f"{tagger_inf['seconds_per_contract'] * 1000 / 60:.1f} min per 1,000 contracts; "
          f"baseline: {b_inf / len(SPLIT['test']):.3f} s per contract on the CPU (this re-run)")
''')

code(r'''
%%needs_models models/task2
ci = {n: M.bootstrap_macro_f1(CNT[n], CATS) for n in CNT}
ci2 = {n: M.bootstrap_macro_f1(CNT[n], CATS, beta=2) for n in CNT}
pb = M.paired_bootstrap_macro_f1(CNT[TAG], CNT[BASE], CATS)
pb2 = M.paired_bootstrap_macro_f1(CNT[TAG], CNT[BASE], CATS, beta=2)
oracle_test = oracle["test | INSIDE+BEGIN | IoU>=0.5"]["macro_f1"]
rows = []
for label, n in [("TF-IDF segment baseline", BASE), ("Legal-BERT tagger", TAG)]:
    r = RES[n]
    rows.append({"model": label, "macro-F2 @ IoU0.5": r["macro_f2"], "F2 95% CI": f"[{ci2[n]['ci_low']:.3f}, {ci2[n]['ci_high']:.3f}]",
                 "macro-F1 @ IoU0.5": r["macro_f1"], "95% CI": f"[{ci[n]['ci_low']:.3f}, {ci[n]['ci_high']:.3f}]",
                 "micro-F1 @ IoU0.5": r["micro_f1"], "macro P": r["macro_precision"], "macro R": r["macro_recall"],
                 "exact macro-F1": r["exact_macro_f1"], "token micro-F1": r["token_micro_f1"],
                 "CUAD-style AUPR (micro)": r["cuad_micro_aupr"], "P@80%R": r["cuad_prec_at_80_recall"], "P@90%R": r["cuad_prec_at_90_recall"],
                 "CUAD-style macro AUPR": r["cuad_macro_aupr"], "FP in 9 span-free contracts": r["fp_in_span_free_contracts"]})
rows.append({"model": "oracle ceilings (gold labels)", "macro-F1 @ IoU0.5": oracle_test,
             "95% CI": f"segments: {seg_oracle['test']['macro_f1']:.3f}"})
t2_table = pd.DataFrame(rows)
t2_table.to_csv(C.RESULTS_DIR / "task2_test_summary.csv", index=False)
display(t2_table.round(4))
print(f"Tagger - baseline: macro-F2 {pb2['diff']:+.4f} [{pb2['ci_low']:+.4f}, {pb2['ci_high']:+.4f}]; "
      f"macro-F1 {pb['diff']:+.4f} [{pb['ci_low']:+.4f}, {pb['ci_high']:+.4f}] -> objective O4 (stated with macro-F1): "
      f"{'MET (CI above 0)' if pb['ci_low'] > 0 else 'NOT met'} (the CUAD comparison is in section 7)")
json.dump({"models": {"baseline": BASE, "tagger": TAG}, "ci": ci, "ci_f2": ci2, "paired_tagger_vs_baseline": pb,
           "paired_tagger_vs_baseline_f2": pb2, "oracle_test_macro_f1": oracle_test, "segment_oracle_test": seg_oracle["test"]},
          open(C.RESULTS_DIR / "task2_test_comparison.json", "w"), indent=2)
''')

code(r'''
%%needs_models models/task2
def per_cat_ci(cnt, n_boot=1000, seed=42, beta=2.0):
    contracts = cnt.contract.unique()
    cube = (cnt.set_index(["contract", "category"])[["tp", "fp", "fn"]]
            .reindex(pd.MultiIndex.from_product([contracts, CATS])).fillna(0).to_numpy().reshape(len(contracts), K, 3))
    rng_ = np.random.default_rng(seed); boots = []
    for _ in range(n_boot):
        s = cube[rng_.integers(0, len(contracts), len(contracts))].sum(0)
        tp, fp, fn = s[:, 0], s[:, 1], s[:, 2]
        p = np.divide(tp, tp + fp, out=np.zeros(K), where=tp + fp > 0); r = np.divide(tp, tp + fn, out=np.zeros(K), where=tp + fn > 0)
        b2 = beta * beta
        f = np.divide((1 + b2) * p * r, b2 * p + r, out=np.zeros(K), where=p + r > 0)
        boots.append(np.where(tp + fn > 0, f, np.nan))
    b = np.array(boots)
    return np.nanpercentile(b, 2.5, axis=0), np.nanpercentile(b, 97.5, axis=0)
pt, pbs = SUMM[TAG]["per_category"], SUMM[BASE]["per_category"]
pc = pd.DataFrame({"gold test spans": pt.gold, "train spans": spans[spans.split == "train"].category.value_counts().reindex(CATS),
                   "baseline F2": pbs.f2, "tagger F2": pt.f2, "tagger F1": pt.f1, "tagger P": pt.precision, "tagger R": pt.recall,
                   "tagger CUAD AUPR": pd.Series(PCAUPR[TAG])})
lo, hi = per_cat_ci(CNT[TAG])
pc["tagger F2 95% CI"] = [f"[{l:.2f}, {h:.2f}]" for l, h in zip(lo, hi)]
pc = pc.sort_values("tagger F2")
pc.to_csv(C.RESULTS_DIR / "task2_per_category.csv")
print("The 5 hardest and 5 easiest categories for the tagger (all 27: results/task2_per_category.csv)")
display(pd.concat([pc.head(5), pc.tail(5)]).round(3))
fig, ax = plt.subplots(figsize=(10, 9))
yy = np.arange(len(pc))
ax.hlines(yy, pc[["baseline F2", "tagger F2"]].min(axis=1), pc[["baseline F2", "tagger F2"]].max(axis=1), color="#cfcdc6", linewidth=2)
ax.scatter(pc["baseline F2"], yy, color=PL.AQUA, marker="D", s=40, label="TF-IDF segment baseline", zorder=3)
ax.scatter(pc["tagger F2"], yy, color=PL.BLUE, s=46, label="Legal-BERT tagger", zorder=3)
ax.set_yticks(yy); ax.set_yticklabels([f"{c} (n={int(n)})" for c, n in zip(pc.index, pc["gold test spans"])], fontsize=8.5)
ax.set_xlabel("Test entity F2 @ IoU 0.5"); ax.legend(loc="lower right"); ax.grid(axis="y", visible=False)
ax.set_title("Figure 23. Task 2 per-category test F2: TF-IDF segment baseline vs Legal-BERT tagger", fontsize=11)
PL.savefig(fig, 23, "t2_per_category_f1"); plt.show()
''')

code(r'''
%%needs_models models/task2
L = pd.Series({c: len(TEXT[c]) for c in SPLIT["test"]})
terc = pd.qcut(L, 3, labels=["short", "medium", "long"])
sub = []
for name in CNT:
    for t in ["short", "medium", "long"]:
        cc = list(L[terc == t].index)
        s = M.summarise(CNT[name][CNT[name].contract.isin(cc)], CATS)
        sub.append({"model": name, "subgroup": f"contract length: {t} ({L[terc == t].min():,}-{L[terc == t].max():,} chars, {len(cc)} contracts)",
                    "macro_f2": s["macro_f2"], "macro_f1": s["macro_f1"]})
    freq = spans[spans.split == "train"].category.value_counts().reindex(CATS)
    ft = pd.qcut(freq.rank(method="first"), 3, labels=["rare", "medium", "frequent"])
    per = SUMM[name]["per_category"]
    for t in ["rare", "medium", "frequent"]:
        cats_t = list(ft[ft == t].index)
        sub.append({"model": name, "subgroup": f"category frequency: {t} ({freq[cats_t].min()}-{freq[cats_t].max()} train spans)",
                    "macro_f2": float(per.loc[cats_t, "f2"].mean()), "macro_f1": float(per.loc[cats_t, "f1"].mean())})
sub = pd.DataFrame(sub); sub.to_csv(C.RESULTS_DIR / "task2_subgroups.csv", index=False)
display(sub.pivot_table(index="subgroup", columns="model", values="macro_f2").round(3))
''')

interp("test")

# =====================================================================================
md(r"""
## 7. Published comparison: the CUAD paper
The CUAD paper (Hendrycks et al., 2021) reports results on the same official test contracts; its numbers are typed from Table 2
(p. 6). Per-category AUPR appears only as a bar chart (Figure 4, p. 7), so per-category comparison is by **rank only**.
""")

md(r"""
### 7.1 Why recall stops where it does (validation)
The CUAD-style sweep ranks the *decoded* spans, so its curve ends at their recall; the cell measures how far a lower θ_inside
could push that ceiling.
""")

code(r'''
%%needs_models models/task2
val_keys = [(c, k) for c in SPLIT["validation"] for k in CATS]
ceil = []
for ti in sorted({0.1, TH["theta_inside"]}):
    pv = decode_contracts(VPROBS.get, SPLIT["validation"], ti, TH["theta_begin"], TH["min_tokens"])
    cur = M.cuad_curve(gold_val, pv, text_of, val_keys)
    ceil.append({"theta_inside": ti, "validation CUAD-style max recall": max(r for r in cur["recalls"] if r == r), "validation AUPR": cur["aupr"]})
mx = np.array([float(VPROBS[r.contract][rr[0]:rr[1] + 1, CIDX[r.category]].max()) for r in gold_val.itertuples()
               if (rr := D.span_token_range(corpus[r.contract]["offsets"], r.start, r.end))])
ceil = pd.DataFrame(ceil)
display(ceil.round(3))
print(f"Validation gold spans whose highest INSIDE probability stays below 0.1: {(mx < 0.1).mean():.1%}; "
      f"below the chosen theta_inside {TH['theta_inside']}: {(mx < TH['theta_inside']).mean():.1%}")
json.dump({"ceiling": ceil.to_dict(orient="records"), "share_gold_peak_below_0.1": float((mx < 0.1).mean()),
           "share_gold_peak_below_theta": float((mx < TH["theta_inside"]).mean())},
          open(C.RESULTS_DIR / "task2_f2_recall_ceiling.json", "w"), indent=2, default=float)
''')

interp("recall_ceiling")

code(r'''
%%needs_models models/task2
paper = pd.DataFrame([("BERT-base", 32.4, 8.2, 0.0), ("RoBERTa-base", 42.6, 31.1, 0.0),
                      ("RoBERTa-base + Contracts Pretraining", 45.2, 34.1, 0.0), ("RoBERTa-large", 48.2, 38.1, 0.0),
                      ("DeBERTa-xlarge (best in paper)", 47.8, 44.0, 17.8)],
                     columns=["model", "AUPR %", "P@80%R %", "P@90%R %"]).assign(source="CUAD paper, Table 2 p. 6 (41 categories)")
ours = pd.DataFrame([(lab, 100 * RES[n]["cuad_micro_aupr"], 100 * RES[n]["cuad_prec_at_80_recall"], 100 * RES[n]["cuad_prec_at_90_recall"])
                     for lab, n in [("TF-IDF segment baseline (ours)", BASE), ("Legal-BERT tagger (ours)", TAG)]],
                    columns=["model", "AUPR %", "P@80%R %", "P@90%R %"]).assign(source="ours, CUAD-style evaluation (27 categories)")
cmp = pd.concat([paper, ours], ignore_index=True)
cmp["max recall reached %"] = [np.nan] * len(paper) + [100 * max(r for r in CURVE[n]["recalls"] if r == r)
                                                       for n in [BASE, TAG]]
cmp.to_csv(C.RESULTS_DIR / "task2_cuad_comparison.csv", index=False)
display(cmp.round(1))
print("Our CUAD-style curves stop at the recall reached by the decoded spans (last column); the paper's QA models produce "
      "n-best candidate answers and reach higher recall. Not like-for-like: 27 vs 41 categories, windowed tagger vs extractive QA.")

paper_order = ["Covenant Not To Sue", "Ip Ownership Assignment", "Rofr/Rofo/Rofn", "Most Favored Nation", "Post-Termination Services",
               "Change Of Control", "Warranty Duration", "Competitive Restriction Exception", "Affiliate License-Licensor",
               "Unlimited/All-You-Can-Eat-License", "Non-Compete", "Joint Ip Ownership", "Minimum Commitment", "Non-Disparagement",
               "Affiliate License-Licensee", "Liquidated Damages", "Volume Restriction", "Third Party Beneficiary", "Uncapped Liability",
               "Non-Transferable License", "No-Solicit Of Customers", "Notice Period To Terminate Renewal", "Termination For Convenience",
               "Effective Date", "Revenue/Profit Sharing", "Audit Rights", "Renewal Term", "Exclusivity", "Irrevocable Or Perpetual License",
               "Source Code Escrow", "Insurance", "License Grant", "Cap On Liability", "No-Solicit Of Employees", "Anti-Assignment",
               "Expiration Date", "Agreement Date", "Parties", "Document Name", "Governing Law"]
shared = [c for c in paper_order if c in CATS]
from scipy.stats import spearmanr
paper_rank = pd.Series(range(len(shared)), index=shared)
our_aupr = pd.Series(PCAUPR[TAG])[shared]
rho = spearmanr(paper_rank, our_aupr).correlation
print(f"{len(shared)} of our 27 categories appear in the paper's Figure 4. Spearman rank correlation between the paper's "
      f"category order and our tagger's per-category AUPR: {rho:.2f}")
json.dump({"shared_categories": len(shared), "spearman_rank_vs_paper_figure4": rho}, open(C.RESULTS_DIR / "task2_cuad_rank.json", "w"), indent=2)
''')

code(r'''
%%needs_models models/task2
fig, axes = plt.subplots(1, 2, figsize=(13, 4.3))
for name, col, lab in [(BASE, PL.AQUA, "TF-IDF segment baseline"), (TAG, PL.BLUE, f"Legal-BERT tagger (theta_i {TH['theta_inside']})")]:
    cur = CURVE[name]
    axes[0].plot(np.array(cur["recalls"]) * 100, np.array(cur["precisions"]) * 100, "-", color=col, linewidth=2,
                 label=f"{lab}: AUPR {100 * cur['aupr']:.1f}")
for _, r in paper.iterrows():
    if r["model"].startswith(("RoBERTa-large", "DeBERTa")):
        axes[0].scatter([80, 90], [r["P@80%R %"], r["P@90%R %"]], marker="x", s=40, color=PL.INK_2)
        axes[0].annotate(r["model"].split(" (")[0] + " (paper)", (80, r["P@80%R %"]), textcoords="offset points", xytext=(-5, 4),
                         ha="right", fontsize=7)
axes[0].axvline(80, color=PL.INK_2, linestyle=":", linewidth=1)
axes[0].set_xlabel("recall (%)"); axes[0].set_ylabel("precision (%)"); axes[0].legend(fontsize=7.5, loc="lower left")
axes[0].set_title("Test, CUAD-style sweep (x = paper's P@80/90%R, 41 categories)", fontsize=10)
gs = grid[(grid.theta_begin == TH["theta_begin"]) & (grid.min_tokens == TH["min_tokens"])].sort_values("theta_inside") \
    if TEST_RUN == tchoice["test_run"] else threshold_grid(VPROBS).query("theta_begin == @TH['theta_begin'] and min_tokens == @TH['min_tokens']")
axes[1].plot(gs.theta_inside, gs.val_macro_precision, "s-", color=PL.ORANGE, label="macro precision")
axes[1].plot(gs.theta_inside, gs.val_macro_recall, "o-", color=PL.BLUE, label="macro recall")
axes[1].plot(gs.theta_inside, gs.val_macro_f2, "^-", color=PL.VIOLET, label="macro-F2 (selection criterion)")
axes[1].axvline(TH["theta_inside"], color=PL.VIOLET, linestyle=":", linewidth=1)
axes[1].set_xlabel("theta_inside"); axes[1].set_ylabel("validation score (IoU 0.5)"); axes[1].legend(fontsize=8)
axes[1].set_title("Validation: precision, recall and F2 vs the inside threshold", fontsize=10)
fig.subplots_adjust(wspace=0.28)
fig.suptitle("Figure 24. Precision-recall trade-off of the Task 2 models", fontweight="bold", y=1.03)
PL.savefig(fig, 24, "t2_precision_recall"); plt.show()
''')

interp("curves_pr")

interp("published")

# =====================================================================================
md(r"""
## 8. Representative outputs and error analysis
*Because §6 shows a macro recall of 0.584 and §7 a CUAD-style curve that stops at 65.7 % recall, this section asks where the
misses and the false spans come from.*
### 8.1 Error taxonomy over the whole test set (tagger)
Every unmatched gold span and prediction gets one cause: **missed** (no same-category prediction overlaps), **boundary too
short / too long** (overlap but IoU < 0.5), **split** (several predictions cover it), **merged** (one prediction covers several
gold spans), **wrong category** (another category's prediction matches at IoU ≥ 0.5), **spurious** (overlaps no gold span),
**multi-category span partly found**. The marker **(long span > window)** keeps the cause and flags a gold span longer than one
window; each gold span is counted once.
""")

code(r'''
%%needs_models models/task2
from src.task2_errors import error_taxonomy
taxonomy = lambda pred, name: error_taxonomy(pred, gold_test, SPLIT["test"], CATS, lambda c: corpus[c]["offsets"], WINDOW,
                                             SPAN_FREE_TEST, name)
ERR = pd.concat([taxonomy(btest_pred, BASE), taxonomy(ttest_pred, TAG)], ignore_index=True)
ERR.to_csv(C.RESULTS_DIR / "task2_error_taxonomy.csv", index=False)
tax = ERR.groupby(["model", "kind", "cause"]).size().unstack(0).fillna(0).astype(int)
display(tax)
fn_t = ERR[(ERR.model == TAG) & (ERR.kind == "false negative")]
long_fn = fn_t[fn_t.cause.str.endswith("(long span > window)")]
by_cause = ", ".join(f"{c.replace(' (long span > window)', '')} {n}" for c, n in long_fn.cause.value_counts().items())
print(f"Tagger: {len(fn_t)} missed gold spans; {len(long_fn)} of them are longer than one {WINDOW}-token window ({by_cause})")
tt = ERR[ERR.model == TAG].groupby(["kind", "cause"]).size().sort_values()
fig, ax = plt.subplots(figsize=(9, 4.5))
ax.barh([f"{k}: {c}" for k, c in tt.index], tt.values, color=[PL.ORANGE if k == "false positive" else PL.BLUE for k, _ in tt.index])
for i, v in enumerate(tt.values):
    ax.text(v + 1, i, str(v), va="center", fontsize=8)
ax.set_xlabel("number of errors on the test set"); ax.grid(axis="y", visible=False)
ax.set_title("Figure 25. Error taxonomy of the Legal-BERT tagger on the 102 test contracts (blue = missed gold, orange = extra predictions)", fontsize=10)
PL.savefig(fig, 25, "t2_error_taxonomy"); plt.show()
ptax = (ERR[ERR.model == TAG].assign(cause=lambda d: d.kind.map({"false negative": "FN", "false positive": "FP"}) + ": " + d.cause)
        .pivot_table(index="category", columns="cause", values="start", aggfunc="count", fill_value=0))
ptax["total errors"] = ptax.sum(axis=1)
ptax = ptax.sort_values("total errors", ascending=False)
ptax.to_csv(C.RESULTS_DIR / "task2_error_taxonomy_per_category.csv")
print("Per-category error counts of the tagger: results/task2_error_taxonomy_per_category.csv")
''')

interp("taxonomy")

md(r"""
### 8.2 Representative outputs: gold vs predicted spans
**How the ten are picked (rule fixed before reading them).** The 27 categories are sorted by the tagger's test F2 (§6) and 10
are taken at evenly spaced ranks (hardest → easiest); for each, one test contract containing it is drawn with seed 42 (the
project seed, used for every sample). Shown: its gold spans and the predictions, with confidence and IoU.
""")

code(r'''
%%needs_models models/task2
def one_line(c, s_, e_, n=90):
    return re.sub(r"\s+", " ", TEXT[c][s_:e_]).strip()[:n]
rng_ = np.random.default_rng(42)
by_f2 = pd.read_csv(C.RESULTS_DIR / "task2_per_category.csv", index_col=0)["tagger F2"].sort_values()
cats_show = [by_f2.index[i] for i in np.linspace(0, len(by_f2) - 1, 10).round().astype(int)]
rows, spans_shown = [], []
for k in cats_show:
    cands = sorted(gold_test[gold_test.category == k].contract.unique())
    c = cands[rng_.integers(len(cands))]
    g = gold_test[(gold_test.contract == c) & (gold_test.category == k)]
    pr = ttest_pred[(ttest_pred.contract == c) & (ttest_pred.category == k)]
    ious = [max([M.char_iou((r.start, r.end), (x.start, x.end)) for x in g.itertuples()], default=0) for r in pr.itertuples()]
    found = sum(any(M.char_iou((x.start, x.end), (r.start, r.end)) >= 0.5 for r in pr.itertuples()) for x in g.itertuples())
    rows.append({"category": k, "test F2": round(by_f2[k], 2), "contract": c[:28], "gold spans": len(g), "found (IoU >= 0.5)": found,
                 "predictions": len(pr), "best IoU per prediction": ", ".join(f"{v:.2f}" for v in ious) or "none",
                 "first gold span": one_line(c, g.start.iloc[0], g.end.iloc[0])})
    spans_shown += [{"category": k, "contract": c, "kind": "gold", "start": r.start, "end": r.end, "confidence": None,
                     "text": one_line(c, r.start, r.end, 2000)} for r in g.itertuples()]
    spans_shown += [{"category": k, "contract": c, "kind": "predicted", "start": r.start, "end": r.end, "confidence": round(r.confidence, 2),
                     "text": one_line(c, r.start, r.end, 2000)} for r in pr.itertuples()]
pd.DataFrame(spans_shown).to_csv(C.RESULTS_DIR / "task2_examples_spans.csv", index=False)
with pd.option_context("display.max_colwidth", 90):
    display(pd.DataFrame(rows))
print("Full gold and predicted texts of the ten examples: results/task2_examples_spans.csv")
''')

interp("examples")

md(r"""
### 8.3 Five incorrect or low-quality outputs of the best model, with their causes
**How the five are picked (rule fixed before reading them).** Population: the tagger's errors above. One error per main type
(missed, boundary too short, split, wrong category, merged; plus a spurious span in a span-free contract if one exists — here
none): the middle one after sorting that type by (category, position). Causes were checked by reading the excerpts.
""")

code(r'''
%%needs_models models/task2
tag_err = ERR[ERR.model == TAG]
picks = []
for kind, cause in [("false negative", "missed"), ("false negative", "boundary too short"), ("false negative", "split"),
                    ("false positive", "wrong category"), ("false positive", "spurious (span-free contract)"),
                    ("false negative", "merged")]:
    cand = tag_err[(tag_err.kind == kind) & tag_err.cause.str.startswith(cause)]
    if len(cand):
        picks.append(cand.sort_values(["category", "start"]).iloc[len(cand) // 2])
for i, r in enumerate(picks, 1):
    c, k = r.contract, r.category
    print(f"--- Error {i}: {r.kind}, cause = {r.cause}, category = {k}, contract = {c[:60]}")
    lo_, hi_ = max(0, int(r.start) - 120), int(r.end) + 120
    print(f"  excerpt: {TEXT[c][lo_:hi_][:600]!r}")
    g = gold_test[(gold_test.contract == c) & (gold_test.start < hi_) & (gold_test.end > lo_)]
    for x in g.itertuples():
        print(f"  gold   : {x.category} [{x.start}-{x.end}] {TEXT[c][x.start:x.end][:200]!r}")
    p = ttest_pred[(ttest_pred.contract == c) & (ttest_pred.start < hi_) & (ttest_pred.end > lo_)]
    for x in p.itertuples():
        print(f"  pred   : {x.category} [{x.start}-{x.end}] conf {x.confidence:.2f} {TEXT[c][x.start:x.end][:200]!r}")
# The cause of each error, checked by reading the excerpts above (interpretation below); saved for the report's table
VERIFIED = {"missed": "A one-line recital in the preamble (\"The NFLA agrees to license such rights to the Company.\") without the "
                      "\"hereby grants\" wording of operative grants.",
            "boundary too short": "The prediction stops at the blank line after \"are:\" and misses the second sentence: 142 of 285 "
                                  "characters, IoU 0.498, just under 0.5.",
            "split": "A royalty table is predicted as two low-confidence pieces without its heading; rows of numbers carry little "
                     "clause wording.",
            "wrong category": "The end of a minimum-supply sentence mentions \"Licensed Products\", which pulls a short span towards "
                              "License Grant; the correct Minimum Commitment span is also predicted.",
            "merged": "The annotators highlighted each insurance sub-clause separately; the tagger predicts one long span from the "
                      "section start because BEGIN did not fire at the sub-clause numbers."}
rows = []
for i, r in enumerate(picks, 1):
    key = next(k for k in VERIFIED if r.cause.startswith(k))
    span = re.sub(r"\s+", " ", TEXT[r.contract][int(r.start):int(r.end)]).strip()
    rows.append({"error": i, "category": r.category, "error type": f"{r.kind}: {r.cause}", "contract": r.contract,
                 "start": int(r.start), "end": int(r.end), "excerpt": span[:297] + ("..." if len(span) > 300 else span[297:]),
                 "verified cause": VERIFIED[key]})
pd.DataFrame(rows).to_csv(C.RESULTS_DIR / "task2_error_examples.csv", index=False)
print(f"saved {len(rows)} examples -> results/task2_error_examples.csv")
''')

interp("errors")

code(r'''
%%needs_models models/task2
free = ttest_pred[ttest_pred.contract.isin(SPAN_FREE_TEST)]
print(f"Span-free test contracts: {len(SPAN_FREE_TEST)}; the tagger predicts nothing in {len(SPAN_FREE_TEST) - free.contract.nunique()} of them "
      f"and {len(free)} spurious spans in the other {free.contract.nunique()} (categories: {free.category.value_counts().to_dict()})")
''')


# =====================================================================================
md(r"""
## 9. DEMO — extract clauses from any contract text
`extract_clauses(text_or_title)` runs the saved tagger on **any pasted contract text** (or a CUAD title) with the tuned
thresholds and lists the clauses found. Without the model weights it shows the saved output of the real run.
""")

code(r'''
FINAL = json.load(open(C.RESULTS_DIR / "task2_f2_final_choice.json"))
RUN_DIR = ROOT / "models" / "task2" / FINAL["test_run"]
TH = {k: FINAL[k] for k in ["theta_inside", "theta_begin", "min_tokens"]}
WINDOW, STRIDE = FINAL["window"], FINAL["stride"]
ttest_pred = pd.read_csv(C.RESULTS_DIR / "task2" / "t2_legalbert_tagger_f2_test_spans.csv")
''')

code(r'''
_DEMO = {}
def extract_clauses(text_or_title, max_chars=220, show=True):
    if text_or_title in TEXT:
        title, text = text_or_title, TEXT[text_or_title]
    else:
        title, text = None, text_or_title
    t0 = time.perf_counter()
    if (RUN_DIR / "best").exists():
        if "model" not in _DEMO:
            from transformers import AutoModelForTokenClassification
            _DEMO["model"] = AutoModelForTokenClassification.from_pretrained(RUN_DIR / "best").to("cuda" if torch.cuda.is_available() else "cpu").eval()
        model = _DEMO["model"]; dev = next(model.parameters()).device
        ids, offs = D.tokenize_contract(text, tok)
        wins = D.make_windows(len(ids), WINDOW, STRIDE); probs = []
        with torch.no_grad():
            for s, e in wins:
                x = torch.tensor([[tok.cls_token_id] + ids[s:e] + [tok.sep_token_id]], device=dev)
                with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                    p = torch.sigmoid(model(input_ids=x).logits.float())[0, 1:-1].cpu().numpy()
                probs.append(p)
        P = D.average_window_probs(len(ids), wins, probs, 2 * K)
        found = [(CATS[k], int(s), int(e), float(conf)) for k, s, e, conf in D.decode(P, offs, K, TH["theta_inside"], TH["theta_begin"], TH["min_tokens"])]
        src = "live model"
        C.demo_cache_put("task2", text, found)
    elif title is not None and title in set(ttest_pred.contract):
        found = [(r.category, r.start, r.end, r.confidence) for r in ttest_pred[ttest_pred.contract == title].itertuples()]
        src = "SAVED test predictions of the real run (model weights not available)"
    elif C.demo_cache_get("task2", text) is not None:
        found = [tuple(f) for f in C.demo_cache_get("task2", text)]
        src = "SAVED output of the live model from the real run (model weights not available)"
    else:
        print("Model weights not available and the text is not a CUAD test contract: nothing to show."); return [], "none"
    found = sorted(found, key=lambda x: x[1])
    if show:
        print(f"{len(found)} clauses found in {time.perf_counter() - t0:.1f} s ({src}); {len(text):,} characters")
        for cat, s, e, conf in found:
            print(f"  [{cat}] conf {conf:.2f}: {text[s:e][:max_chars]!r}")
    return found, src

sample = ("This Agreement shall be governed by and construed in accordance with the laws of the State of New York. "
          "Neither party may assign this Agreement without the prior written consent of the other party. "
          "In no event shall either party's aggregate liability under this Agreement exceed the fees paid in the twelve months "
          "preceding the claim. Licensor hereby grants to Licensee a non-exclusive, non-transferable license to use the Software.")
_ = extract_clauses(sample)
''')

code(r'''
# Demo contract, fixed rule: the test contract under 40,000 characters with the most distinct gold clause types
gold_t = spans[spans.split == "test"]
n_types = gold_t.groupby("contract").category.nunique()
cands = [c for c in SPLIT["test"] if len(TEXT[c]) < 40_000 and c in n_types.index]
demo_c = min(cands, key=lambda c: (-n_types[c], len(TEXT[c])))
gold_c = gold_t[gold_t.contract == demo_c]
found, src = extract_clauses(demo_c, show=False)
match = lambda k, s, e: any(M.char_iou((s, e), (a, b)) >= 0.5 for a, b in zip(gold_c[gold_c.category == k].start, gold_c[gold_c.category == k].end))
rows = [{"type": k, "confidence": round(conf, 2), "excerpt": re.sub(r"\s+", " ", TEXT[demo_c][s:e]).strip()[:110] + "...",
         "matches a gold span (IoU >= 0.5)": "yes" if match(k, s, e) else "no"} for k, s, e, conf in found]
print(f"Test contract: {demo_c[:80]} ({len(TEXT[demo_c]):,} characters; {len(gold_c)} gold spans of {gold_c.category.nunique()} types)")
print(f"{len(found)} clauses extracted ({src}); {sum(r['matches a gold span (IoU >= 0.5)'] == 'yes' for r in rows)} of them match a gold span")
with pd.option_context("display.max_colwidth", 120):
    display(pd.DataFrame(rows).head(12))
print(f"(first 12 of {len(rows)} extractions shown)")
missed = sorted(set(gold_c.category) - {r["type"] for r in rows if r["matches a gold span (IoU >= 0.5)"] == "yes"})
print("Gold types without a matching extraction:", ", ".join(missed) if missed else "none")
empty_c = min(SPLIT["test"], key=lambda c: len(TEXT[c]))
print(f"A contract with none of the 27 types ({empty_c[:45]}..., {len(gold_t[gold_t.contract == empty_c])} gold spans): "
      f"{len(extract_clauses(empty_c, show=False)[0])} clauses returned")
''')

interp("demo")

md(r"""
## 10. Conclusion and limitations of Task 2
""")
interp("conclusion")

# =====================================================================================
md(r"""
## 11. Evaluation summary (Part C)
**Metrics and the cost of errors** (§1, §3; full justification for both tasks in `STUDENTID_Task1.ipynb` §7.1): a clause not
found may never be read, a spurious span costs seconds, so every choice uses **macro-F2 at IoU 0.5** over the 27 categories;
macro-F1, exact-match F1 and CUAD's **AUPR and precision at 80 % / 90 % recall** are reported alongside.

**Small ablation — INSIDE-only vs INSIDE+BEGIN labels** (oracle, §2.5): ceiling 0.998 with BEGIN, 0.932 without.
""")

code(r'''
%%needs_models models/task2
oracle_all = json.load(open(C.RESULTS_DIR / "task2_oracle.json"))
T2_SUM = pd.DataFrame([
    {"model": lab, "macro-F2 @ IoU0.5": RES[n]["macro_f2"], "macro-F1 @ IoU0.5": RES[n]["macro_f1"], "macro P": RES[n]["macro_precision"],
     "macro R": RES[n]["macro_recall"], "exact macro-F1": RES[n]["exact_macro_f1"], "CUAD-style AUPR": RES[n]["cuad_micro_aupr"],
     "max recall": max(r for r in CURVE[n]["recalls"] if r == r)}
    for lab, n in [("TF-IDF segment baseline", BASE), ("Legal-BERT tagger (main result)", TAG)]] + [
    {"model": "oracle ceiling, INSIDE+BEGIN (gold labels)", "macro-F1 @ IoU0.5": oracle_all["test | INSIDE+BEGIN | IoU>=0.5"]["macro_f1"]},
    {"model": "oracle ceiling, INSIDE only (gold labels)", "macro-F1 @ IoU0.5": oracle_all["test | INSIDE only | IoU>=0.5"]["macro_f1"]}])
display(T2_SUM.round(3))
T2_SUM.to_csv(C.RESULTS_DIR / "task2_evaluation_summary.csv", index=False)
print("Error analysis: section 8.1 (taxonomy, Figure 25), 8.2 (ten examples), 8.3 (five concrete errors with causes). "
      "Subgroups: section 6 (results/task2_subgroups.csv). Published comparison: section 7 (not like-for-like).")
''')

interp("evaluation")

# =====================================================================================
md(r"""
## 12. PART F — EXTRA CHALLENGING WORK: F2 cross-task pipeline (extract → verify → flag → review list)
*Because §8 found many spans under a wrong category or in an unusual form, we test whether the Task 1 classifier and the Part F1
anomaly flag can order the review list better.*

1. **extract** — the tagger proposes spans with a category and confidence *q*;
2. **verify** — the Task 1 Legal-BERT gives *p* = p(category | span text); combined score **q^a · p^(1−a)** (a = 1: extractor
   alone). It only **orders** the list: **no span is removed**, so recall and F2 equal the extractor's by construction;
3. **flag** — the Part F1 anomaly scorer marks unusual spans; 4. **review list** — unusual first, then by combined score.

**Rule fixed before choosing (validation only):** a ∈ {0, 0.25, 0.5, 0.75, 1} maximises **span-level average precision** of the
combined score (correct = a same-category gold span at IoU ≥ 0.5); ties → larger a. Evaluated **once on test**
(`pipeline_rank_verify`).
""")

code(r'''
%%needs_models models/legalbert_lr5e-05_s42/best models/task2
from transformers import AutoModelForSequenceClassification
from src.preprocess import preprocess_for_transformer
from src.finetune import RECIPE as FT
from src import anomaly as AN
importlib.reload(AN)
CLS_DIR = ROOT / "models" / "legalbert_lr5e-05_s42" / "best"
cls_tok = AutoTokenizer.from_pretrained(CLS_DIR)
cls = AutoModelForSequenceClassification.from_pretrained(CLS_DIR).to("cuda").eval()
assert [cls.config.id2label[i] for i in range(K)] == CATS
def verify(texts):
    """Task 1 Legal-BERT on span texts -> (softmax probabilities, mean-pooled last-layer embeddings)."""
    P, E = [], []
    with torch.no_grad():
        for i in range(0, len(texts), 64):
            enc = cls_tok([preprocess_for_transformer(t) for t in texts[i:i + 64]], truncation=True, max_length=FT["max_length"],
                          padding=True, return_tensors="pt").to("cuda")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = cls(**enc, output_hidden_states=True)
            m = enc["attention_mask"].unsqueeze(-1).float(); h = out.hidden_states[-1].float()
            P.append(torch.softmax(out.logits.float(), -1).cpu().numpy()); E.append(((h * m).sum(1) / m.sum(1)).cpu().numpy())
    return np.concatenate(P), np.concatenate(E)

an_choice = json.load(open(C.RESULTS_DIR / "anomaly_choice.json"))
assert an_choice["headline"] == "legalbert_ft_knn", "the pipeline implements the embedding-kNN headline scorer"
FE = np.load(ROOT / "models" / "anomaly_cache" / "features.npz")
t1 = C.load_clauses()
KNN = AN.KNNScorer(FE["emb_ft"][(t1.split == "train").values], t1[t1.split == "train"].category.values, CATS)
vmask = (t1.split == "validation").values
AN_THR = AN.thresholds_at(KNN.score(FE["emb_ft"][vmask], t1[vmask].category.values), t1[vmask].category.values, CATS, 0.05)

def enrich(pred):
    """Add q, p(category | span text) and the anomaly score (against the predicted category) to each predicted span."""
    t0 = time.perf_counter()
    texts = [TEXT[r.contract][r.start:r.end] for r in pred.itertuples()]
    P, E = verify(texts) if len(texts) else (np.zeros((0, K)), np.zeros((0, 768)))
    out = pred.assign(q=pred.confidence.values, p=P[np.arange(len(pred)), [CIDX[c] for c in pred.category]],
                      top_category=[CATS[i] for i in P.argmax(1)],
                      anomaly=KNN.score(E, pred.category.values) if len(pred) else [])
    out["unusual"] = AN.flagged(out.anomaly.values, out.category.values, AN_THR)
    return out, time.perf_counter() - t0
torch.cuda.synchronize()
VE, v_sec = enrich(decode_contracts(VPROBS.get, SPLIT["validation"], TH["theta_inside"], TH["theta_begin"], TH["min_tokens"]))
from sklearn.metrics import average_precision_score
def correct(E_, gold):
    """1 if the extracted span matches a same-category gold span at IoU >= 0.5, else 0."""
    g = {key: list(zip(d.start, d.end)) for key, d in gold.groupby(["contract", "category"])}
    return np.array([int(any(M.char_iou((r.start, r.end), x) >= 0.5 for x in g.get((r.contract, r.category), []))) for r in E_.itertuples()])
VE["correct"] = correct(VE, gold_val)
grid_p = pd.DataFrame([{"a": a, "val span-level AP": average_precision_score(VE.correct, VE.q ** a * VE.p ** (1 - a))}
                       for a in [0, 0.25, 0.5, 0.75, 1.0]])
grid_p.to_csv(C.RESULTS_DIR / "pipeline_rank_validation_grid.csv", index=False)
best_p = grid_p.sort_values(["val span-level AP", "a"], ascending=[False, False]).iloc[0]
A_ = float(best_p.a)
print(f"{len(VE)} validation spans ({VE.correct.mean():.1%} correct). Chosen a = {A_}: span-level AP {best_p['val span-level AP']:.4f} "
      f"(extractor alone, a = 1: {grid_p.set_index('a').loc[1.0, 'val span-level AP']:.4f})")
display(grid_p.round(4))
json.dump({"a": A_, "rule": "max validation span-level AP of q^a * p^(1-a); ties -> larger a; no span removed",
           "val_span_ap": float(best_p["val span-level AP"]), "val_span_ap_extractor_alone": float(grid_p.set_index("a").loc[1.0, "val span-level AP"]),
           "anomaly_scorer": an_choice["headline"]}, open(C.RESULTS_DIR / "pipeline_rank_choice.json", "w"), indent=2)
''')

code(r'''
%%needs_models models/legalbert_lr5e-05_s42/best models/task2
# TEST (once): the chosen ranking of the review list vs the extractor's own confidence (a = 1); no span is removed
torch.cuda.synchronize(); TE, t_sec = enrich(ttest_pred)
TE["correct"] = correct(TE, gold_test)
TE["score"] = TE.q ** A_ * TE.p ** (1 - A_)
ap_rank, ap_ext = average_precision_score(TE.correct, TE.score), average_precision_score(TE.correct, TE.q)
def top_k_precision(E_, col, k=5):
    return float(np.mean([g.sort_values(col, ascending=False).head(k).correct.mean() for _, g in E_.groupby("contract")]))
res_rank = {"span_ap_ranked": ap_rank, "span_ap_extractor_alone": ap_ext, "a": A_,
            "precision_top5_per_contract_ranked": top_k_precision(TE, "score"), "precision_top5_per_contract_extractor": top_k_precision(TE, "q"),
            "spans": int(len(TE)), "share_correct": float(TE.correct.mean()), "macro_f2_unchanged": RES[TAG]["macro_f2"]}
C.test_once_scores("pipeline_rank_verify", {"a": A_, "extractor": TEST_RUN, "verifier": "legalbert_lr5e-05_s42", "thresholds_extractor": TH},
                   res_rank, TE[["contract", "category", "start", "end", "q", "p", "score", "correct"]].reset_index(drop=True),
                   {"macro_f1": ap_rank, "accuracy": ap_ext, "weighted_f1": res_rank["precision_top5_per_contract_ranked"]},
                   reason="Part F2 ranking: macro_f1 column = span-level AP of the combined score, accuracy column = AP of the extractor's "
                          "confidence alone, weighted_f1 column = precision in the top 5 spans per contract (ranked)")
json.dump(res_rank, open(C.RESULTS_DIR / "pipeline_rank_results.json", "w"), indent=2)
RR = json.load(open(C.RESULTS_DIR / "pipeline_rank_results.json"))
PCMP = pd.DataFrame([{"ranking of the review list": "extractor confidence q (a = 1)", "span-level AP": RR["span_ap_extractor_alone"],
                      "precision in top 5 per contract": RR["precision_top5_per_contract_extractor"]},
                     {"ranking of the review list": f"q^a * p^(1-a), a = {RR['a']} (chosen on validation)", "span-level AP": RR["span_ap_ranked"],
                      "precision in top 5 per contract": RR["precision_top5_per_contract_ranked"]}])
display(PCMP.round(4))
print(f"{RR['spans']} test spans, {RR['share_correct']:.1%} correct. Recall and macro-F2 are unchanged by construction "
      f"(no span removed): macro-F2 @ IoU0.5 = {RR['macro_f2_unchanged']:.4f}")
PCMP.to_csv(C.RESULTS_DIR / "pipeline_test_comparison.csv", index=False)

gt1 = gold_test[gold_test.n_categories_on_span == 1].reset_index(drop=True)
Pg, _ = verify([TEXT[r.contract][r.start:r.end] for r in gt1.itertuples()])
gold_pred = [CATS[i] for i in Pg.argmax(1)]
loc = []
for r in TE.itertuples():
    g = gt1[(gt1.contract == r.contract) & (gt1.category == r.category)]
    if len(g) and max(M.char_iou((r.start, r.end), (a, b)) for a, b in zip(g.start, g.end)) >= 0.5:
        loc.append((r.category, r.top_category))
loc = pd.DataFrame(loc, columns=["true", "pred"])
from sklearn.metrics import f1_score as _f1
EP = pd.DataFrame([{"input to the Task 1 classifier": "gold clause texts (single-category test spans)", "spans": len(gt1),
                    "macro-F1": _f1(gt1.category, gold_pred, labels=CATS, average="macro", zero_division=0),
                    "accuracy": float(np.mean(np.array(gold_pred) == gt1.category.values))},
                   {"input to the Task 1 classifier": "correctly located predicted spans (IoU >= 0.5)", "spans": len(loc),
                    "macro-F1": _f1(loc.true, loc.pred, labels=CATS, average="macro", zero_division=0),
                    "accuracy": float((loc.true == loc.pred).mean())}])
display(EP.round(4))
gm = gold_test[gold_test.n_categories_on_span > 1]
hurt, matched = 0, 0
for r in gm.itertuples():
    cand = TE[(TE.contract == r.contract) & (TE.category == r.category)]
    hit = [(M.char_iou((c.start, c.end), (r.start, r.end)), c) for c in cand.itertuples()]
    hit = [c for iou, c in hit if iou >= 0.5]
    if hit:
        matched += 1
        hurt += int(all(c.p < 0.5 for c in hit))
print(f"Multi-category gold (span, category) annotations in test: {len(gm)}; found by the extractor: {matched}; "
      f"of these, the single-label verifier gives the annotated category p < 0.5 for {hurt} (they are ranked lower, not removed)")
lat = (json.load(open(RUN_DIR / "test_predict_seconds.json"))["seconds"] + t_sec) / len(SPLIT["test"])
prices = json.load(open(C.RESULTS_DIR / "llm_price_sources.json"))["primary"]
cost = lat * 1000 / 3600 * prices["g6.xlarge"]["usd_per_hour"]
print(f"End-to-end latency per contract on the GPU: extractor {json.load(open(RUN_DIR / 'test_predict_seconds.json'))['seconds'] / len(SPLIT['test']):.3f} s "
      f"+ verify/flag {t_sec / len(SPLIT['test']):.3f} s = {lat:.3f} s -> cost per 1,000 contracts ${cost:.4f} (AWS g6.xlarge price, read 2026-10-22)")
json.dump({"test": res_rank, "error_propagation": EP.to_dict(orient="records"),
           "multi_category": {"annotations": int(len(gm)), "found": matched, "verifier_p_below_0.5": hurt},
           "latency_seconds_per_contract": lat, "cost_per_1000_contracts_usd": cost, "flagged_share_of_spans": float(TE.unusual.mean())},
          open(C.RESULTS_DIR / "pipeline_results.json", "w"), indent=2, default=float)
''')

interp("pipeline")

md(r"""
### 12.1 DEMO — the review list for one unseen test contract
Without `models/` the saved review list of the real run is shown (`results/task2_review_demo.csv`).
""")

code(r'''
%%needs_models models/legalbert_lr5e-05_s42/best models/task2 --saved=results/task2_review_demo.csv
lens = pd.Series({c: len(TEXT[c]) for c in SPLIT["test"]})
demo_c = lens.sort_values().index[len(lens) // 2]          # the median-length test contract (never used for any choice)
t0 = time.perf_counter()
dp = decode_contracts(TPROBS.get, [demo_c], TH["theta_inside"], TH["theta_begin"], TH["min_tokens"]) if TPROBS is not None else ttest_pred[ttest_pred.contract == demo_c]
de, _ = enrich(dp)
de = de.assign(combined=de.q ** A_ * de.p ** (1 - A_))
review = de.sort_values(["unusual", "combined"], ascending=[False, False])
gold_c = gold_test[gold_test.contract == demo_c]
review = review.assign(clause=[TEXT[demo_c][s:e][:140].replace("\n", " ") + "..." for s, e in zip(review.start, review.end)],
                       in_gold=[any(M.char_iou((s, e), (a, b)) >= 0.5 for a, b in zip(gold_c[gold_c.category == k].start, gold_c[gold_c.category == k].end))
                                for s, e, k in zip(review.start, review.end, review.category)])
print(f"Contract: {demo_c[:90]} ({len(TEXT[demo_c]):,} characters); {len(dp)} extracted spans (none removed), "
      f"{int(review.unusual.sum())} flagged unusual; built in {time.perf_counter() - t0:.2f} s (probabilities cached)")
pd.set_option("display.max_colwidth", 150)
display(review[["category", "clause", "q", "p", "combined", "unusual", "in_gold"]].round(3))
review[["category", "clause", "q", "p", "combined", "unusual", "in_gold"]].round(3).to_csv(
    C.RESULTS_DIR / "task2_review_demo.csv", index=False)
print(f"Gold annotations in this contract: {len(gold_c)} (categories: {sorted(gold_c.category.unique())})")
''')

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                  "language_info": {"name": "python"}, "colab": {"provenance": []}}
nbf.write(nb, OUT)
print("wrote", OUT, len(cells), "cells")
