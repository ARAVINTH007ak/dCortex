# Decision Memo — Flight Ops Delay-Note Classifier

## Model Choice

**Chosen: `microsoft/deberta-v3-small` (141.9M parameters)**

DeBERTa-v3-small was chosen over other candidates for three reasons:

1. **Better attention on short text.** DeBERTa uses disentangled attention — it encodes word content and position separately. For ops notes that average 10–15 tokens, this matters more than on long documents because positional context carries more relative weight per token.
2. **Fits on free GPU.** At 141.9M parameters, it trains in under 5 minutes on a Colab T4 with batch size 16. The assignment limit of ~150M parameters is met exactly.
3. **Better than MiniLM on ambiguous short text.** MiniLM (33M) is faster but loses capacity on classes like SE and OD that have thin training data and no dominant keyword signal. DeBERTa's extra capacity helps here.

**Rejected alternatives:**
- `MiniLM-L12-H384-uncased` (33M): Faster, but likely to collapse SE (48 train examples) and OD (131) into adjacent classes due to limited capacity.
- `distilbert-base-uncased` (66M): Good general model, but no meaningful advantage over DeBERTa for short-text classification at this dataset size.
- `bert-tiny` (4M): Too small. Would fail on terse notes like "Mech." that need contextual weight to separate from adjacent mechanical/operational classes.

**Baseline:** TF-IDF (unigram + bigram, sublinear TF, 50k features) + Logistic Regression (`class_weight="balanced"`, C=1.0). Chosen because it is fast, interpretable, and competitive on domain-specific short text where bigrams like "ground stop", "knock-on delay", "reserve enroute" are strong label signals. Zero-shot ruled out — assignment prohibits frozen LLM APIs at inference.

---

## What I Noticed About the Data

Observations from manually reading the data and running exploratory analysis — not from the README:

1. **~23% of training notes contain their own label acronym verbatim.** Notes labeled ATC frequently say "ATC reroute"; notes labeled WX say "convective wx at ATL"; notes labeled OD start with "OD:". Both the baseline and transformer scored 100% on test.csv in the first run by keyword matching, not semantic understanding. I stripped label tokens from all notes before training to force real learning.

2. **Train and test share 123 verbatim notes (946 training rows).** The synthetic generator uses a finite template vocabulary and independently generates train and test with different seeds — causing the same phrases to appear in both. I removed all 946 affected training rows. Without this, test.csv accuracy is inflated regardless of model quality.

3. **SE is dangerously thin and latency-sensitive.** Only 48 training examples and 10 test examples for Security. Any unlucky validation split produces zero SE F1. Class weighting (inverse frequency) was applied to compensate. Even so, SE F1 is 0.46 on test.csv — the weakest class by far.

4. **CR and LI share the same routing vocabulary.** Notes like "inbound crew delayed from ATL" (CR) and "inbound aircraft late from ATL" (LI) differ by one word. Short notes that drop the distinguishing noun — "reserve enroute, ETD +45" — are genuinely ambiguous. I expected this to be the most common confusion pair and the hard set confirms it.

5. **Note length is bimodal and extreme.** Most notes are 4–15 tokens ("Mech.", "WX hold SEA"). A smaller cluster runs 25–50 tokens. MAX_LEN=128 covers everything, but the median note is under 15 tokens — meaning most of each input is padding. Truncation is not a concern; padding efficiency is.

---

## Evaluation Choices

**Primary metric: Macro-F1** (unweighted average of per-class F1).

Accuracy is misleading on this dataset. A model that always predicts WX gets ~17% accuracy and looks like it is learning. Macro-F1 gives equal weight to SE (1.9% of data) and WX (17%), which is the right choice in an operations context — missing a security delay is not less costly than missing a weather delay.

**Macro-F1 vs accuracy gap** reveals minority class degradation. Our transformer shows a meaningful gap (accuracy=96.5%, macro-F1=0.919) driven almost entirely by SE (F1=0.46). The baseline shows a tighter gap (accuracy=99.5%, macro-F1=0.992) because its bigram features happen to fire cleanly on the test distribution.

**hard.csv is the honest benchmark.** test.csv accuracy reflects how well models learn synthetic templates, not how well they generalise to real ops notes. hard.csv contains genuinely ambiguous multi-cause notes and is the only evaluation that tests contextual understanding.

Per-class F1 and a normalized confusion matrix are reported for every evaluation run. These are the most actionable outputs — they show exactly which class to fix next.

---

## What I Tried That Did Not Work

**First training run produced 100% test accuracy on both models.** Initial assumption was the model had learned well. On inspection, ~23% of training notes contained their own label acronym (e.g., ATC-labeled notes said "ATC reroute"), and 946 training rows appeared verbatim in test.csv. Both effects inflated accuracy to 100% without real generalisation. Fixing both — stripping label tokens and removing train/test overlap — dropped test accuracy to 96.5% (transformer) and 99.5% (baseline). These are the real numbers.

---

## What I Am Uncertain About

1. **Whether the hard.csv primary_label is reliable ground truth.** The README explicitly says "do not treat it as ground truth." For notes like "inbound late from JFK, crew now timing out" the correct label depends on which cause the dispatcher considered primary — and two annotators might disagree. Hard set accuracy numbers should be read as directional, not absolute.

2. **Whether class weighting helps SE or just shifts confusion elsewhere.** Upweighting SE by ~13× relative to WX forces attention on security tokens — but may cause false positives on notes mentioning "hold" or "bag" in non-security contexts. No ablation was run due to time budget. SE F1 of 0.46 with weighting vs. likely 0.0 without is the only data point I have.

3. **The baseline outperforming the transformer on this dataset is expected — and tells us something useful.** TF-IDF+LR scores higher than DeBERTa on both test.csv (0.992 vs 0.919) and hard.csv (0.347 vs 0.116). This is not a surprise: the synthetic generator uses consistent vocabulary per class, making bigrams like "knock-on delay" and "ground stop" near-perfect label signals. A weighted keyword counter should win here. The more interesting question is what happens on real ops data, where vocabulary overlaps across classes, the same phrase means different things in context, and terse notes like "Mech." lack any keyword signal at all. That is where contextual understanding matters and where I would expect the transformer to pull ahead. The gap reversing on real data is the hypothesis — I just do not have the data to test it.

---

## Deployment at 100 req/s

Current median CPU latency: **240ms at batch=1**. At 100 req/s that requires 24 CPUs with zero overhead — not feasible as-is.

**Sketch:**

1. **ONNX export + INT8 quantization.** Export with `optimum` and apply dynamic INT8 quantization. Typically halves latency to ~120ms and halves memory footprint. 100 req/s then needs ~12 CPU cores.
2. **Micro-batching.** Group requests arriving within a 20ms window into batches of 8–16. At batch=16, throughput increases ~6–8× (amortised tokeniser overhead). This brings the effective cost to ~2–3 cores for 100 req/s.
3. **Serving layer.** FastAPI + Uvicorn with one worker per CPU core. Inference is CPU-bound so thread-pool, not async. Keep TF-IDF+LR baseline behind a feature flag — it serves at <1ms and needs no special hardware if the transformer is unavailable.
4. **Monitoring.** Log top-1 softmax confidence per request. Alert if rolling median confidence drops below 0.6 — this signals vocabulary shift (new airline codes, new jargon). Retrain monthly on accumulated production logs with human spot-check on low-confidence predictions.

---

## What I Would Do With Another Week

Prioritised:

1. **Real data.** The biggest limitation is synthetic training data with templated vocabulary. Even 500 real annotated ops notes would likely improve hard set accuracy more than any modelling change.
2. **Multi-label framing for hard cases.** Re-collect labels on hard.csv allowing up to 2 labels per note. Train a sigmoid output head instead of softmax. Report both primary-label accuracy and top-2 coverage. This directly addresses the most fundamental limitation of the current framing.
3. **Label quality pass.** Run TF-IDF+LR on train.csv and manually review the 120 highest-confidence disagreements with the training label. Correcting even 50 mislabelled rows is likely worth 1–2 macro-F1 points.
4. **Ensemble baseline + transformer.** Weighted average of TF-IDF+LR and DeBERTa softmax outputs. Simple, often +1–2 F1 on minority classes where the n-gram model is already confident.
5. **Bootstrap confidence intervals.** 1,000 bootstrap resamples of test.csv to get 95% CI on macro-F1. Needed before claiming the transformer is meaningfully different from the baseline on this dataset size.

---

## AI Tool Usage Note

Used Claude Code to scaffold the full pipeline — trainer, metrics, plots, and evaluation scripts. It initially suggested comparing raw notes for train/test overlap, which produced 669 removed rows instead of the correct 946 (cleaned notes matched differently than raw notes). Traced the issue to the order of `clean_text` application before vs after overlap detection, and fixed by comparing raw notes from disk rather than the already-cleaned dataframe.
