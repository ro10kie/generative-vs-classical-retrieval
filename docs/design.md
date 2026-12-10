# Design

Status: both milestones are built. Every design choice lists its options, their trade-offs and a recommendation; the chosen option and the rejected ones stay in this file.

## 1. Question

At real e-commerce scale, what does semantic-ID generative retrieval gain and cost compared with well-tuned classical methods?

The project has two milestones:

- **M1 (sections 2 to 7):** a classical multi-stage pipeline on OTTO: a baseline ladder from popularity to a GBDT re-ranker, a two-tower retriever, a C++ online retrieval path, and a real-time session-feature path.
- **M2 (section 8):** semantic-ID generative retrieval on Amazon Reviews 2023, compared against a classical ladder built on the same data.

## 2. Scope of M1

In scope:

- Data conversion and a local validation split that matches the competition protocol.
- Baseline ladder: popularity -> co-visitation (+ rules) -> co-visitation + GBDT re-ranker -> two-tower.
- Two-tower retrieval with ablations of its training objective, an ANN index, and its marginal gain as an extra candidate source.
- An offline feature-delay study: recommendation quality versus session-feature delay.
- A C++ online retrieval path with a load test, an offline/online parity test and one profiled optimisation.
- A Kafka + Flink path that maintains session features in an online store, read by the C++ service.

Out of scope: online GBDT re-ranking (first optional stretch); feature stores; neural ranking models and multi-task learning (OTTO has no item or user features); a from-scratch ANN index; Kubernetes or multi-node deployment; UI; A/B simulation; counterfactual evaluation.

## 3. Data

OTTO session dataset (https://github.com/otto-de/recsys-dataset), CC-BY 4.0.

| Split | Sessions | Items | Events | Clicks | Carts | Orders |
|---|---|---|---|---|---|---|
| Train | 12,899,779 | 1,855,603 | 216,716,096 | 194,720,954 | 16,896,191 | 5,098,951 |
| Test | 1,671,803 | 1,019,357 | 13,851,293 | 12,340,303 | 1,155,698 | 355,292 |

Figures from the dataset README (read 2026-11-30); they are re-counted by the data pipeline.

## 4. Evaluation protocol

*Decisions in this section were made on 2026-11-30. No number is reported before the code that implements this section is confirmed line by line.*

Rules that apply throughout:

1. Time-based split only; features use only data from before the prediction time.
2. Full-catalog Recall@K and NDCG@K; no sampled negatives.
3. One fixed baseline ladder in one results table.
4. At least 3 random seeds for neural models; mean and spread reported.
5. The OTTO test labels are public. They are never used for tuning (section 4.5).

References read for this section: `src/testset.py`, `src/labels.py` and `src/evaluate.py` of otto-de/recsys-dataset (commit `f404284`, MIT), and `src/preprocessing.py`, `src/shared/evaluate.py`, `src/sasrec/dataset.py` and `configs/` of otto-de/TRON (commit `8fb625f`).

### 4.1 Local validation split

The organizers' `testset.py` procedure, applied to the training file:

1. `split_ts = max_ts - D days`, where `max_ts` is the largest event timestamp in train.
2. A session whose **first** event is after `split_ts` goes to validation. Every other session is cut to its events before `split_ts` and kept for training if at least 2 events remain.
3. Validation events whose item never appears in the cut training sessions are removed; validation sessions with fewer than 2 events left are dropped.
4. Each validation session is truncated at a random index drawn uniformly from `[1, n-1]` (`n` = its event count, fixed seed). The events before the cut are visible; the events after it produce the labels (4.2).

**Decision 4.1-a: window length `D` = 7 days.** The Kaggle test set is one week following four weeks of train, so validation mirrors it with one week after three. Rejected: the script's default of 2 days (smaller and faster, but a different shape from the test week).

**Decision 4.1-b: implementation = a vectorised polars implementation**, tested for exact agreement with the organizers' unmodified `labels.py`, `evaluate.py` and split functions on synthetic and sampled sessions. Rejected: running their scripts as they are (a pandas loop that takes hours on 217M events and would run again on every change).

### 4.2 Labels and metric

For a session truncated after its first `k` events, with later events `e_k ... e_{n-1}`:

- clicks label: the item of the first click among the later events (none if there is no later click);
- carts label: the set of all items carted among the later events;
- orders label: the set of all items ordered among the later events.

Metric (identical to `evaluate.py`): for each event type, Recall@20 = sum over sessions of |top-20 predictions ∩ label| / sum over sessions of min(20, |label|), over the sessions that have that label. Score = 0.10 R_clicks + 0.30 R_carts + 0.60 R_orders. Secondary: NDCG@20 per event type, binary relevance, ideal DCG over min(20, |label|) items. Every item in the catalog can be predicted, including items already in the session.

**Decision 4.2-a: the item-0 quirk is reproduced.** In `labels.py` and `evaluate.py`, a click label is tested for truth, so a session whose next click is item `0` counts as having no click label. Reproducing it lets the implementation be tested for exact agreement with the reference, and local scores mean what the organizers' tool reports. The number of affected sessions is counted and reported once. Rejected: treating item 0 like any other item.

**Decision 4.2-b: development subsample.** Every reported number uses the full validation set. A fixed 10% subsample, selected by a hash of the session id, may be used for quick development runs; its numbers are never reported. Rejected: the full set for every run (slower iteration, no gain in what is reported).

### 4.3 What data a prediction may use

Nothing after the truncation point of the session being predicted is ever used. Item and co-occurrence statistics are computed from the cut training sessions plus visible events of evaluation sessions, never from label events.

**Decision 4.3-a: visible events of other evaluation sessions = option (a).** Published co-visitation and GBDT solutions count the visible part of every test session in their statistics. That is allowed by the competition, but a statistic built this way can include events that happened after another session's truncation time.

- (a, chosen) **Competition setting** for the Kaggle ladder (popularity, co-visitation, GBDT): statistics may use the visible events of all evaluation sessions, identically in validation and in the Kaggle submission, so validation mirrors what is submitted. The final GBDT configuration is evaluated once more in the strict setting (b), and the gap is reported. The two-tower, the C++ service and the streaming path always use the strict setting, because an online system cannot see the future.
- (b, rejected) **Strict setting everywhere**: only the cut training sessions and the session's own visible events. Cleaner, but the Kaggle scores are then not comparable with the published methods they reproduce.

**Decision 4.3-b: refit before held-out evaluation.** For Kaggle submissions and test-week evaluations, the configuration frozen on validation is refit on the full four training weeks with no further tuning. Rejected: using the validation-period model as it is (it would ignore the most recent week of data).

### 4.4 The organizers' click-only Recall@20 protocol

From the TRON code (the published numbers come from it), not only from the paper's text:

- Train: every training session reduced to its click events. Test: every session of the full test week (`otto-recsys-test.jsonl`) reduced to its click events.
- The paper's text mentions minimum item support 5 and minimum session length 2, but the OTTO path of `preprocessing.py` applies neither filter, and it does not remove test items that are unseen in train. The earlier note in this repository that said otherwise came from the paper's text alone.
- Every position of a test session is evaluated: for the first `t` clicks, the target is click `t+1`. A session contributes one prediction per click after the first.
- Only the last `max_session_length + 1` clicks of a session are used: 51 for TRON and SASRec, 201 for GRU4Rec+ (`configs/`).
- Recall@20 is the fraction of evaluated positions whose target is in the top 20 over the full catalog; MRR@20 likewise. Items already in the session may be predicted.

**Decision 4.4-a: session window = the last 51 clicks**, as for TRON (0.472) and SASRec; the stretch target is TRON. Rejected: the last 201 clicks as for GRU4Rec+, and reporting both.

### 4.5 Use of held-out data with public labels

The OTTO test labels have been public since 2023. They are never used for tuning, model selection or feature design; all of that happens on the local validation split cut from train.

The test week is used in exactly two ways:

1. **Kaggle late submissions**, at most 5 per day. Each is logged in `WORKLOG.md` (date, commit, method, public and private score).
2. **The organizers' click-only Recall@20 yardstick.** Their published baselines (GRU4Rec+ 0.443, TRON 0.472) are reported on the test week, so a comparable number needs it.
   - The test week is evaluated only for the final configuration of each ladder rung, with all of its seeds together, after that configuration has been frozen on validation.
   - Ablations and every other comparison are reported on validation only.
   - Each test-week evaluation is logged in `WORKLOG.md` (date, commit, configuration, result).
   - The two-tower rung was scored once, on 2026-12-02, with the configuration frozen then (0.4103). The configuration frozen on 2026-12-04 (6.1-f, adopted) is not scored there, and the test-week command refuses once a rung has a test-week result.

Rejected: evaluating every final model on the test week. With many ablation variants this becomes repeated looks at the test set, which is model selection on test data in practice.

### 4.6 Click recall by kind of target (added 2026-12-03)

An error analysis on the click-only protocol (4.4), not a new metric: the same targets and the same predictions, split by where the target stands among the session's own clicks. For a target with context `c_1 ... c_t` (the clicks before it inside the 51-click window):

- **last**: the target is `c_t`, the item clicked just before it;
- **earlier**: the target is among `c_1 ... c_{t-1}` and is not `c_t`;
- **new**: the target is not among the context clicks.

`repeat` is last and earlier together. Three top-20 lists are scored on each kind:

- the **model's** predictions. Over all targets this is the protocol's Recall@20, and every run checks that the two agree;
- **history**: the distinct context items, most recent first. It cannot find a new target;
- **history, then model**: the history list, followed by the model's predictions that are not already in it, cut to 20.

The two history lists are reference lines. They show how much of the recall a model is missing sits on targets that a rule looking only at the session would find. They are not rungs of the ladder, and no Recall@20 reported for a model uses them.

The same three recalls are also reported by number of context clicks (1, 2, 3-5, 6-10, 11-20, 21 or more). Validation only; implemented in `gvcr.click_slices`, run by `scripts/run_click_slices.py` for every seed of a configuration.

**Decision 4.6-a: a seeded sample on the local CPU.** 20,000 validation sessions, exact search (`[click_slices]` in `configs/m1.toml`). With these values the sample is the HNSW comparison's (6.3), so the seed-0 model's recall over all kinds must equal that run's exact recall. The spread between seeds reported with the breakdown is measured on this one sample and leaves out the sample's own error, which is larger: the seed-0 model scores 0.4075 over all targets of the sample (`results/m1/valid/ann-b8e696ea6d.json`) and 0.4005 over the whole validation week (`two_tower-bd89483d8b-seed0.json`). Rejected for now: computing the breakdown inside the validation job on the GPU, over all 10.9 million targets. That has no sampling error and needs no separate step, but it has not been run at that size, and each trial of it is a paid GPU job.

**Outcome (2026-12-03; README, "Where the recall is lost"; `results/m1/valid/click_slices-6fc903d320-seed*.json`, commit `1116021`).** A third of the targets (33.3%) are repeat targets: 14.8% the click just before, 18.5% an earlier one. On them the frozen configuration (as frozen on 2026-12-02) finds 0.6943 ± 0.0036 over its three seeds (0.7695 on the click just before, 0.6340 on earlier ones), where the history list finds 0.9952; on new items it finds 0.2644 ± 0.0009. Its recall on repeat targets falls with the length of the context, from 0.930 with one context click to 0.557 with 21 or more. History, then model reaches 0.4809 on the sample against 0.4077 for the model alone (0.4008 over the whole validation week). The recall the frozen model is missing against the published single-model numbers therefore sits largely on targets that are already in the session. The cause is not established (6.1-e). Update (2026-12-03): with a session's own targets left out of its in-batch negatives, recall on repeat targets rises to 0.8636, which closes more than half of the gap to the history list, and on new items to 0.2878 (6.1-f, outcome).

## 5. Architecture

### 5.1 Offline pipeline

```
download_data.sh -> raw JSON lines -> gvcr.prepare: Parquet event tables
                                           |-> gvcr.split: validation split (section 4.1)
statistics data (section 4.3) -> gvcr.covisit: three co-visitation matrices
evaluation sessions' visible events -> gvcr.rules: 20 items per session and type
                                           |-> gvcr.metrics: Recall@20 / NDCG@20 (validation)
                                           |-> gvcr.submission: Kaggle file (held-out, section 4.5)
```

Every run is configured by `configs/m1.toml` and recorded by `gvcr.provenance`. Scripts in `scripts/` and notebooks in `notebooks/` are two front ends to the same functions.

**Co-visitation + rules** reproduce the published notebook "Candidate ReRank Model - [LB 0.575]" (version 5). Its parameters are in `configs/m1.toml`. Three deliberate differences:

- **Deterministic ties.** The notebook keeps whichever duplicate pair a GPU merge returns first and sorts equal weights in no defined order. Here the most recent occurrence of a pair is kept and equal weights are ordered by item id. Rejected: copying the notebook's order exactly, which is not defined.
- **float64 weight sums** instead of float32, so chunked and in-memory builds agree and ties do not depend on summation order.
- **Padding.** The notebook intends to fill short lists with the evaluation week's most popular items, but its padding lists are empty (a type comparison bug). Padding is applied as intended; `rules.pad = false` reproduces what the notebook ran. Validation scores: 0.5647 padded, 0.5646 not padded.

- 5.2 Two-tower retriever and ANN index: described with their design choices in 6.1 to 6.3b.
- 5.3 C++ online retrieval path.
- 5.4 Streaming session-feature path (Kafka, Flink, online store).

## 6. Design choices

Each entry: options, trade-offs, recommendation, decision.

### 6.0 GBDT re-ranker (decided 2026-12-01)

- **Training and validation scheme: 5-fold cross-validation over the validation-week sessions.** Features use the three cut training weeks and the visible part of the validation sessions (decision 4.3-a). Sessions are split into 5 folds; each fold is scored by the model trained on the other four, so every validation session gets an out-of-fold score and the result sits in the same table as the other rungs. For a Kaggle submission one model is trained on all validation sessions and applied to the test sessions with features recomputed on all four training weeks plus the visible test events (4.3-b). Rejected: a second time window (labels from week 3, features from weeks 1-2, validation on week 4); stricter in time, but twice the data preparation and a week's gap between training and validation data.
- **Candidates: 80 per session and kind** (clicks; carts and orders share one set) from session history, the rules' lists, the three co-visitation matrices kept wide (40 items per source item; their first 15/20 rows are the rules' matrices) and the most popular items. Candidate recall (the best Recall@20 score a perfect ranker could reach) is reported with every run. Changed on 2026-12-01 from 50 candidates over the rules' matrices: on the development subsample the reachable score rose from 0.588 to 0.602 (wide matrices) and 0.619 (80 candidates); full validation: 0.624.
- **Features:** session (length, unique items, counts per event type, duration); session x item (in history, counts per type, recency, the rules' weighted score and rank); item (popularity per type in the last week and over the training period, conversion ratios); co-visitation (summed weights from the history items in each matrix). Only events a prediction may use (section 4.3).
- **Model: LightGBM `lambdarank`, grouped by session, one model per event type.** Sessions without a positive candidate are dropped from training and negatives are subsampled. Rejected: a binary objective (simpler, usually slightly worse for ranking).
- **Compute:** code developed on the development subsample on the laptop; full feature builds and training on Modal CPU containers (no GPU).
- **Features that grow with the amount of data** (item counts, co-visitation weights) are shares of all events of that type or ratios to the session's strongest candidate, because the ranker is trained on three-week statistics and applied to four-week ones.
- **Strict-setting check (4.3-a):** the frozen GBDT configuration is run once more with statistics from the training weeks only (this week's popularity from the last 7 training days; each session still sees its own visible events). Result on validation: 0.5728 strict versus 0.5770 competition; the gap is mostly in clicks (0.5255 versus 0.5366).

### 6.1 Two-tower retriever: session tower and objective (decided 2026-12-01)

OTTO has no item or user features, so the item tower is an item-id embedding table (1.86M items) and the session tower encodes the session's clicks. Training data and evaluation follow the organizers' click-only protocol (section 4.4): sessions reduced to clicks, last 51 clicks, every position after the first predicts the next click. Validation uses the cut training weeks for training and the validation week for scoring; the test week is scored once per final configuration (section 4.5).

**6.1-a Session tower: one-layer GRU (decided).** It must also run in the C++ online path (checkpoint 4), so its cost there matters. Rejected: the mean-pooling tower (weakest; loses order) and the two-layer Transformer (best chance at 0.47, but checkpoint 4 would need an inference runtime or hand-written attention).

| Option | Fit for the 0.44 / 0.47 targets | C++ serving (checkpoint 4) |
|---|---|---|
| Recency-weighted mean of item embeddings + small MLP | Weakest; order inside the session is lost beyond the weights | Trivial: lookups, a weighted sum, two small matrix products |
| **GRU, one layer (recommended)** | GRU4Rec+ reaches 0.443 with a weaker objective; with sampled softmax, logQ and mixed negatives it should clear 0.44 | One GRU cell per event, about 100 lines with a small matrix library; the state can be updated incrementally per event, which also suits the streaming path |
| Two-layer Transformer (SASRec / TRON style) | Most likely to reach 0.47 (TRON 0.472) | Self-attention over the whole window per request; needs an inference runtime (for example ONNX Runtime) or a hand-written attention kernel |

**Outcome (2026-12-02).** The expectation in the table did not hold: the frozen GRU configuration reaches 0.4103 on the test week, below 0.44. The expectation compared against GRU4Rec+'s 0.443 without allowing for its evaluation on the last 201 clicks instead of 51. The GRU is kept: a Transformer would change the C++ path and the per-session state that the streaming path maintains (an incrementally updated hidden state against the raw click window), its gain is uncertain (SASRec, also a Transformer, has 0.307 in the same table), and the test week has been used for this rung's final configuration, so a model changed after seeing that number would not get a second test-week evaluation (section 4.5).

**Correction (2026-12-03).** The window difference named above was never measured, and nothing shows that it accounts for the gap. The reference repository (otto-de/TRON at `8fb625f`) has one GRU4Rec configuration for OTTO, `configs/standard/gru4rec_otto.json`. Its README says the folder holds the configurations of all the paper's experiments but does not map files to table rows, so taking this file as the one behind 0.443 is an inference. It describes a one-layer GRU with hidden size 100, trained for one epoch in file order: session-parallel batches of 32 clicks with the state carried from step to step and detached (`src/gru4rec/`), Adagrad at 0.2, BPR-max with penalty 0.5 over 2,048 uniform negatives and the other 31 clicks of the step, dot-product scores with an item bias, sessions cut to their last 201 clicks. That model is smaller than the one here and sees the data once, but it takes far more update steps, each on 32 clicks against a batch of 512 sessions here. "A weaker objective" in the table was an assumption: the configuration already mixes uniform and in-batch negatives, and BPR-max was never compared with the sampled softmax used here. The two recipes differ in the loss, the score (a cosine over a fixed temperature without an item bias, against a dot product with one), the optimizer, the batch size and number of updates, shuffled epochs against one pass in file order, the window, and which items serve as negatives (6.1-e), among other things. None of these differences has been tested here. Where the frozen model loses recall is measured by the breakdown of section 4.6. Tested since (2026-12-03): which items serve as negatives (6.1-f, outcome).

**Changed 2026-12-04.** The streaming path keeps each session's raw click window, not an incrementally updated hidden state (6.5-a): a state carried across a whole session is not the served model's input for the 23.0% of clicks that come after their session's first 51.

**6.1-b Objective variants (the ablation).** Softmax over the next item with three switches, each ablated at 3 seeds on validation:

1. in-batch sampled softmax: the other positives in the batch are the negatives;
2. + logQ correction: subtract log of each candidate's sampling probability (its share of training clicks) from its logit, removing the popularity bias of in-batch negatives;
3. + mixed negatives: add uniformly sampled catalogue items as extra negatives, so rarely clicked items also appear as negatives;
4. both 2 and 3: the final configuration if the ablation agrees (decided).

**6.1-c Final configuration after the ablation: variant 4, both switches (decided 2026-12-01).** The ablation (validation, 3 seeds each; result files `results/m1/valid/two_tower-*.json`, the numbers in `WORKLOG.md`) shows that mixed negatives give most of the gain and that logQ adds a gain on top of them no larger than the spread between seeds, with a lower MRR. Variant 4 stays the final configuration: the downstream steps (the click-only yardstick, the candidate source) are judged on Recall@20, where the two are level, and switching on a difference of the size of seed noise would be choosing on validation noise. Rejected: variant 3 (mixed negatives without logQ): one component fewer and a higher MRR, at a Recall@20 level with variant 4. Changes made later to close the gap to the 0.44 target start from variant 4; the configuration is frozen before the test-week evaluation.

**6.1-d Frozen configuration (decided 2026-12-02): variant 4 with 32,768 uniform negatives, 3 epochs, temperature 0.05.** Single-variable runs on seed 0 (numbers in `WORKLOG.md`): temperature 0.1 and 0.03 and 8 epochs were worse; 32,768 uniform negatives instead of 8,192 was better by about three times the seed spread, at 1.35 times the training time. Rejected: freezing at 8,192 (cheaper to retrain, lower recall). The 32,768 setting is confirmed on seeds 1 and 2 on validation with the same frozen configuration; the gap to 0.44 is reported as it is. Changed 2026-12-04: the frozen configuration also leaves a session's own targets out of its in-batch negatives (6.1-f, adopted); the configuration described here is "the configuration frozen on 2026-12-02", and it is the one scored on the test week (4.5).

**6.1-e Known approximations and limits (found in review, 2026-12-02; not changed).**
- logQ uses P·p_i as each in-batch candidate's expected count, but candidates are deduplicated, so the probability of being in the batch is 1-(1-p_i)^P. For the few hundred most clicked items (P·p_i above about 1) this subtracts up to about 1.8 nat too much and lifts them at inference. Exact form: log(-expm1(P·log1p(-p_i))). Changing it means retraining every reported model; left as it is and named here. Corrected 2026-12-03: those two figures assumed 10,000 positions per batch. A batch of 512 sessions holds about 5,200 on average (6.2), which leaves fewer than a hundred items with P·p_i above 1 and at most about 1.2 nat.
- Targets with no click visible yet (feature-delay study) are scored with the empty-session vector, which training never fits (no target sits at position 0). Their share is reported with every delay.
- Checkpoint names key on the configuration, not on the code or data version; a change to the training code must change a setting or the names by hand, or an old checkpoint is resumed.
- A session's own targets are negatives (added 2026-12-03). Every distinct target item of a batch is a candidate for every position of the batch, so the other targets of a position's own session are always among its negatives. With logQ their logits are corrected like any in-batch candidate's, by -log(P·p_i), which assumes the item reached the batch by chance. Another target of the same session is in the batch whenever the position is, so for an item with P·p_i below 1, which is nearly every item, the correction makes it a stronger negative than it should be. The reference code builds a position's in-batch negatives from the clicks of the other sessions in the batch only (`reject_in_batch_items: true` in all twelve of its OTTO configurations; `sample_in_batch_negatives` in `src/shared/sample.py` drops the session's own positions from the pool, so the same item clicked by another session can still be drawn), and its TRON configuration, which samples batch-wise, also draws the uniform negatives outside the batch's input items (`dynamic_collate` in `src/sasrec/dataset.py`). All four ablation variants share the choice made here, so the ablation says nothing about it. The breakdown of section 4.6 on two models of the ablation (8,192 uniform negatives, seed 0) shows what logQ adds to it: without logQ the model finds 0.7119 of the repeat targets and 0.2409 of the new ones, with logQ 0.6791 and 0.2624. logQ therefore moves a few points of recall from repeat targets to new ones, and both models stay far below the history list's 0.9952 on repeat targets. Not measured: the effect of taking a session's own targets as negatives at all, which needs a training run. Section 4.6 measures where recall is lost, not why. Measured since (2026-12-03): 6.1-f, outcome.

**6.1-f A session's own targets as in-batch negatives (decided 2026-12-03: option B, by occurrence).** One change to the objective, for the cause named in 6.1-e, tested on validation against the frozen configuration (6.1-d). Only which in-batch candidates count as negatives for a position changes; the uniform negatives, the logQ formula, the batches and every other setting stay as frozen.

- **Setting** (as built on 2026-12-03; changed when it was adopted, below). `two_tower.reject_session_targets`, off by default; off is today's objective. It is not written into `configs/m1.toml` (absent means off) and `--set` accepts it as an optional key whose only allowed value is `true`, so a typed `False` (a string) cannot switch it on and an explicit `false` cannot give the frozen configuration a second hash; a checkpoint's stored training parameters are compared as `TowerParams`, so a checkpoint written before the setting existed reads as off. The frozen configuration's checkpoint names (`two_tower-train-53fd3d19fc-seed*`), its result hash (`bd89483d8b`), the breakdown's key (`6fc903d320`) and the parameter check in `load_tower` therefore stay as they are, and a test pins them. Switched on, it enters every key, so its runs get their own checkpoints and result files.
- **A cache key that does change.** The GBDT's cached two-tower top lists are keyed by, among other things, a digest of the source files they were computed with, `two_tower.py` included (`tower_topk_path`). Any edit to that file changes the key, whatever the setting: after this change `tower_topk-valid-1b7c329359` and `tower_topk-kaggle-47bc4b8fff` are no longer found, and a GBDT run with the two-tower source stops and asks for `scripts/run_two_tower.py topk`, which computes the lists again from the same checkpoints. The GBDT results already reported stay as they are. The lists behind the Kaggle submission are named in its local record (`data/submissions/gbdt-0848858-e2e9fd0d6a.json`, not committed); the validation result `gbdt-e2e9fd0d6a.json` was written before that record existed and does not name them.
- **How much it touches** (a one-off count on 200 random batches of 512 validation-week sessions, a lead and not a result; training sessions are longer, so their batches hold more positions): 92% of positions have at least one other target of their own session among the batch's candidates, about 12 on average; about 3% of those items are also a target of another session in the same batch.
- **The reference's rule**, read from otto-de/TRON at `8fb625f`: `dynamic_collate` (`src/sasrec/dataset.py`) pools the input clicks of every session in the batch, duplicates kept, and `sample_in_batch_negatives` (`src/shared/sample.py`) draws a session's in-batch negatives from that pool without the session's own positions. An item that the session clicked can still be drawn when another session clicked it too.

| Option | A position no longer gets as an in-batch negative | For | Against |
|---|---|---|---|
| A. By item | any other target of its own session, also when the same item is a target in another session | Simplest to state: no target of the session is ever its in-batch negative | Also drops the ~3% of those items that reached the batch through another session, which is the chance arrival logQ assumes; departs from the reference's rule there |
| **B. By occurrence (recommended)** | an item whose every occurrence among the batch's targets is in its own session; an item that is also a target in another session stays | The reference's rule applied to deduplicated candidates (the pool here is the batch's targets, there its input clicks; the two differ by each session's first and last click). Every remaining in-batch candidate reached the batch through another session, which is what the logQ correction assumes, so it removes the bias named in 6.1-e and nothing more | A little more to explain (counts per session and item); a session's own item stays a negative in the ~3% of cases |
| C. Reference-exact | as B, and each occurrence of an item in another session counts as a separate negative | Closest to the reference's sampling | Also changes the weight of every in-batch negative (duplicates count), a second change at the same time |

Not part of this change:
- Uniform negatives. They are drawn independently of the session, so their logQ correction is right as it is; on average about 0.2 of a position's own-session targets are among the 32,768 (12 × 32,768 / 1.86 million). The reference's batch-wise TRON configuration also rejects uniform draws that are input clicks of any session in the batch (`dynamic_collate`); matching that is a second change.
- The logQ count. Under A or B the remaining in-batch candidates come from P − n_s positions instead of P (n_s: the session's targets); the correction keeps log(P·p_i), off by log(P/(P − n_s)), under 0.01 nat for a session of up to 50 targets in a batch of about 5,200 positions.
- Correcting instead of excluding: keep a session's own targets as negatives but subtract nothing for them (they are in the batch with probability 1, not P·p_i). They would remain negatives, which is what this change removes. A candidate for later if excluding them moves recall from new items to repeat targets.

Expected effect (a guess, untested): recall on repeat targets rises; recall on new items may fall, because only uniform draws and, under B, other sessions' clicks still push a session's own items below a new target. The overall Recall@20 decides; the breakdown (4.6) is reported with it.

Evaluation, validation only. Seed 0 of the frozen configuration with the setting on, scored at delay 0 only (`delays_s` is a scoring setting, outside the checkpoint key, so other delays can be scored later from the same checkpoint), against the frozen configuration's seed 0: Recall@20 0.4005 over the validation week; on the breakdown's sample 0.6942 on repeat targets and 0.2641 on new ones (`click_slices-6fc903d320-seed0.json`). Seeds 1 and 2 follow only if seed 0 reaches 0.4029 or more at four decimals: 0.4005 plus the frozen configuration's range over its three seeds (0.3997-0.4021, so 0.0024). The test week is not scored again (4.5).

**Outcome (2026-12-03; README, two-tower table and "Where the recall is lost"; `results/m1/valid/two_tower-edfd70ab10-seed*.json` and `click_slices-acc2428476-seed*.json`, commit `fa1fb62`).** Seed 0 reached 0.4721, above the threshold of 0.4029, so seeds 1 and 2 were trained too. Over seeds 0-2 the frozen configuration with the setting on reaches 0.4720 ± 0.0006 (0.4713-0.4725) on the validation week, against 0.4008 ± 0.0012 without it; MRR 0.2323 against 0.1689. Training takes as long as before: 5,298 s for seed 0 on an L40S, against 5,271 s for the same settings without the switch (`two_tower-59edd59f1a-seed0.json`). On the breakdown's sample (4.6), mean over the three seeds against the frozen configuration's:

- repeat targets 0.8636 ± 0.0020 against 0.6943 (the click just before 0.9652 against 0.7695, an earlier one 0.7821 against 0.6340), which closes 56% of the gap to the history list's 0.9952: (0.8636 − 0.6943) / (0.9952 − 0.6943);
- new items 0.2878 ± 0.0006 against 0.2644;
- all targets 0.4797 ± 0.0005 against 0.4077. Of that gain of 0.0720, 0.0564 comes from repeat targets and 0.0156 from new items (each kind's share of the targets times its change in recall).

The expectation above did not hold for new items: their recall did not fall but rose, by 0.019-0.027 at every context length. Recall on repeat targets still falls with the length of the context, from 0.980 with one context click to 0.728 with 21 or more (frozen: 0.930 and 0.557; `by_context_clicks` in the result files, mean of the three seeds): the setting removes much of the shortfall on repeat targets, not all of it. The rest is not explained; the other candidate named in `WORKLOG.md` (2026-12-03, "where the two-tower loses click recall"), the limit of one query vector per position, is untested. The model alone now scores about what the frozen configuration reached with the history list in front of it (0.4797 against 0.4809 on the sample); with the history list in front of the new model, 0.4968.

Unchanged by this outcome (as of 2026-12-03; see Adopted, below): the frozen configuration (6.1-d) and the results computed from its models (the feature-delay study, the HNSW comparison, the GBDT's two-tower candidate source, the serving export), and the two-tower rung's test-week number, 0.4103 (4.5). The organizers' published numbers are on the test week, which is not scored for this setting, so this validation number is not compared with them.

**Adopted (decided 2026-12-04): the setting is part of the frozen configuration.** Rejected: keeping the configuration frozen on 2026-12-02, which loses 0.07 Recall@20 on validation for the sake of an unchanged downstream.
- `configs/m1.toml` sets `reject_session_targets = true`. The switch now takes `true` or `false`, and `false` is removed once the configuration is merged (`gvcr.config`), so switched off it has one hash whether written or not: with `--set two_tower.reject_session_targets=false` the configuration frozen on 2026-12-02 and everything built on it keep their keys (checkpoints `53fd3d19fc`, result `bd89483d8b`, breakdown `6fc903d320`, four-week models `2540ec4763`, GBDT `e2e9fd0d6a`), and the ablation variants set it off themselves. The frozen configuration's keys are those of the runs above (checkpoints `ecec1e59bf`, breakdown `acc2428476`; result `f5650a3345` with every delay); a test pins both sides.
- The test week is not scored again (4.5): 0.4103 stays the rung's test-week number and belongs to the configuration frozen on 2026-12-02. The test-week command now refuses once the rung has a test-week result.
- Computed again from the new models: the feature-delay study (6.3b), the HNSW comparison (6.3), the GBDT's two-tower candidate source on validation and in a Kaggle late submission (6.3b; a four-week seed-0 model, `f451f6b02e`), the serving export with its parity check, and the load test (6.4). The results of the configuration frozen on 2026-12-02 stay in their files and in `WORKLOG.md`.

**6.1-g The correction's form against its sources (noted 2026-12-07; not changed).** The objective corrects an in-batch candidate, the true item included, by the in-batch sampler alone (the log of P·p), and a uniform negative by the uniform sampler alone (the log of K/N). The derivation of sampled softmax corrects every candidate by its expected count under the whole sampler (TensorFlow, "What is Candidate Sampling"); mixed negative sampling (Yang et al. 2020, equation 5) corrects every negative by the mixture of the two samplers and leaves the true item uncorrected. Milestone 2's content two-tower, which takes its objective from this one, was trained with the mixture's form and with the full softmax alone on two categories of Amazon Reviews 2023, and neither changed its validation results (8.10, third outcome). That is no test on OTTO: the items here are id embeddings and the data differ. The objective here was not run again; the frozen configuration and its numbers stay.

### 6.2 Negative sampling (decided 2026-12-01)

- **Decided:** batches of 512 sessions (about 5,200 target positions on average, counted from the click sequences of the validation training weeks; this line said "about 10,000" until 2026-12-03, a figure that had not been counted); all in-batch positives as negatives; 8,192 uniform negatives shared by the batch (raised to 32,768 when the configuration was frozen, 6.1-d); a negative equal to the true next item is masked; logQ uses training click frequencies for in-batch negatives and the uniform rate for uniform ones; temperature fixed at 0.05.
- Rejected: per-position uniform negatives (more variety, much more memory); hard negatives from the co-visitation matrices (stronger signal, but couples the retriever to the baseline it should be compared with).
- Not considered when this was decided: taking a position's in-batch negatives from the other sessions only, as the reference code does (6.1-e; options and outcome in 6.1-f).

### 6.3 ANN index (decided 2026-12-01)

- Offline metrics use **exact** top-20 over the full catalogue on the GPU, so the reported recall does not depend on the index. Scores are computed in fp16 on the GPU (fp32 on the CPU). A check on the HNSW comparison's validation sample (`WORKLOG.md`, 2026-12-02) found fp16 and fp32 scoring giving the same Recall@20 to four decimals, so fp16 is kept for every evaluation.
- **hnswlib (decided)**: header-only C++, the same index file is built in Python and loaded by the C++ service; HNSW only. Its recall against exact search is reported.
- Rejected: Faiss: many index types (IVF, PQ, HNSW) and GPU search, but a heavier C++ build (BLAS, CMake) for the service.
- With the configuration frozen on 2026-12-04 (`results/m1/valid/ann-713af398c2.json`, commit `ac0f454`; README, HNSW table): on the sample of 4.6 the seed-0 model's exact recall is 0.4798 and HNSW at ef 64, the setting the service uses, finds 0.4607 (overlap with exact search 0.967); at ef 256, 0.4651. The index loses 0.019 against 0.010 for the model frozen on 2026-12-02 (0.3973 against 0.4075 at ef 64, overlap 0.975). Why the loss nearly doubled is not analysed; ef 64 is kept.

### 6.3b Two-tower as a candidate source and the feature-delay study (done 2026-12-02)

- The two-tower's top items for each validation session are added as a candidate source to the GBDT (section 6.0); reported: candidate recall and GBDT score with and without it.
  - As built: each session's top 40 items after its last visible click are stored (validation sessions from the seed-0 validation model, Kaggle test sessions from the seed-0 four-week model). With `gbdt.n_tower = 20` the first 20 that the regular cut did not keep are added after it, and every candidate carries the two-tower rank and cosine. The regular candidates and their features are unchanged.
  - Not separated: the gain from the two-tower items against the gain from having up to 100 candidates instead of 80.
- Delay study: drop the last N seconds of each validation session's visible clicks (N = 0, 1, 5, 30, 60, 300, 1800) and re-score the two-tower on the click protocol, giving recall against feature delay. This is the case for the streaming path (checkpoint 5).
  - As built: the three validation models of the configuration frozen on 2026-12-02; times compared in milliseconds.
- With the configuration frozen on 2026-12-04 (6.1-f, adopted; README tables):
  - Delay study (`two_tower-f5650a3345-seed*.json`): Recall@20 0.4720 at no delay, 0.4698 at 5 s, 0.4231 at 30 s (-0.0489, -10%), 0.3673 at 60 s (-0.1048, -22%), 0.2083 at 300 s; the model frozen on 2026-12-02 lost 0.0455 (11%) and 0.0919 (23%) at 30 and 60 s, so this model loses more recall in absolute terms and a little less relative to its own. MRR at 5 s is higher than at no delay in all three seeds (0.2342 against 0.2323), which the model frozen on 2026-12-02 does not show; not analysed.
  - Candidate source on validation (`gbdt-087b1fcd9e.json`): 0.5833 against 0.5809 with the two-tower model frozen on 2026-12-02 and 0.5770 without two-tower candidates; candidate recall 0.6337 against 0.6317 and 0.6244.
  - Kaggle late submission 4 (test candidates from a four-week seed-0 model, `two_tower-train-full_train-f451f6b02e-seed0`; `WORKLOG.md`, 2026-12-04): private 0.59417 against 0.59190 for submission 3 with the model frozen on 2026-12-02.

### 6.4 Checkpoint 4: the C++ online retrieval path (decided 2026-12-02: every recommendation)

What checkpoint 4 builds: a C++ service that takes a session's recent clicks, computes the session vector with the frozen two-tower model (GRU + projection, the same weights as offline), searches the HNSW index (section 6.3) and returns the top 20 items. Around it: a weight export from Python, an offline/online parity test, a load test reporting p50/p99 latency and throughput on named hardware, and one profiled optimisation against the measured baseline (target: halve p99 or double throughput). Memory: item vectors about 0.95 GB, HNSW index 1.46 GB, GRU weights under 1 MB.

**6.4-a Load-test hardware.** Server and load generator on the same machine, pinned to separate cores, so network noise stays out of the numbers. Prices are on-demand, checked 2026-12-02 on third-party price lists; to be confirmed on the provider's page before use. Load tests take a few hours in all.

| Option | Hardware | Price | For | Against |
|---|---|---|---|---|
| **AWS EC2 c7i.2xlarge (decided)** | 8 vCPU Intel Xeon (Sapphire Rapids), 16 GiB | about $0.36/h (us-east-1) | Named, widely known instance type; fixed CPU model; others can reproduce it | Needs an AWS account and a key pair (owner) |
| Hetzner Cloud CCX23 | 4 dedicated vCPU AMD EPYC, 16 GiB | about EUR 0.14/h | Cheapest; dedicated cores | Only 4 cores to share between server and load generator; less widely recognised |
| GCP c3-standard-8 | 8 vCPU Intel Xeon (Sapphire Rapids), 32 GiB | about $0.40/h (us-central1) | Named instance type | Needs a GCP account; a little dearer |
| Modal CPU container | varies by host; gVisor sandbox | about $0.51/h for 8 cores and 16 GB | No new account; inside the Modal budget | CPU model not fixed; the sandbox's network stack adds latency of its own; not "named hardware" |

**6.4-b Service interface.**
- **HTTP/1.1 with JSON, cpp-httplib (MIT, one header) (decided).** Small to read; load generator wrk2 (open-loop, so queueing delay is counted rather than hidden). Requests are batched inside the service: worker threads put requests on a queue, and one batch is computed for whatever has arrived, up to a size or wait limit.
- gRPC (Apache-2.0): typed, HTTP/2, the usual choice in production; a much larger build and more framework between the reader and the hot path. Load generator ghz.

**6.4-c Linear algebra.**
- **Eigen (MPL-2.0, header-only) (decided).** Batched GRU steps as matrix products; vectorised on x86 and ARM.
- Hand-written loops: everything visible, but slower until optimised, which would make the baseline artificially weak.
- A BLAS library (OpenBLAS, Apple Accelerate): fast, but a different library on each platform.

**6.4-d What a request carries (until the streaming path of checkpoint 5 supplies session state).**
- **The session's last clicks (up to 51 aids) (decided for the baseline).** The service is stateless and runs the GRU over the clicks on every request; parity with the offline model is direct.
- A session id and only the new click: the service keeps each session's GRU state and updates it in one step. Much less work per request, but state to manage; a candidate for the profiled optimisation, and the shape checkpoint 5 needs. (Changed 2026-12-04: not built; checkpoint 5 keeps the click window in the store and the service runs the GRU over it, 6.5-a.)

**6.4-e Weight export.** Raw little-endian float32 arrays plus a JSON manifest (names, shapes, model checkpoint, config hash), written by a Python script; the index file is hnswlib's own format, saved from Python and loaded by the C++ service.

**6.4-f The profiled optimisation (decided 2026-12-02: GRU without per-step packing).** Found on the first baseline (commit `4ea1c33`; c7i.2xlarge, Xeon Platinum 8488C; server on 6 logical CPUs with 64 HTTP threads and 6 batch workers, wrk2 on the other 2 with 64 connections; one request per session; it saturated at about 9,500 requests/s). `perf` at saturation, share of server CPU: HNSW search about 54% (inner products 39%, graph walk 14%); GRU about 32%, of which Eigen packing the weight matrices 20% and the arithmetic itself 8%; HTTP, JSON and kernel about 10%. Eigen's matrix product first copies its operands into blocked buffers (`gemm_pack_lhs` / `gemm_pack_rhs`; Eigen 3.4, `GeneralMatrixMatrix.h`), except that a product with a one-row result runs as a matrix-vector product without packing. Each GRU step was two such products, so every step with two or more sessions still running packed both weight matrices again, and a batch takes as many steps as its longest session (requests averaged 3.8 clicks, median 2, up to 51). Larger batches did not help: 64 connections give about 10 requests per worker (max batch 64 and 128 measured, no gain).

| Option | Change | Expected | Against |
|---|---|---|---|
| **GRU without per-step packing (recommended)** | Input-to-hidden products for all clicks of a batch as one matrix product before the time loop; hidden-to-hidden as a matrix product while many sessions are active, one vector-matrix product per session (no packing) when few remain | Removes most of the 20%: capacity up roughly 15-25%; p99 near the baseline's saturation (9,000/s) should fall by half or more | Does not double throughput; a threshold to choose |
| Stateful sessions (6.4-d) | Request carries a session id and the new click; the service keeps each session's GRU state | Removes nearly all GRU work (about 32%): capacity up to about 40% | Session store with eviction, a new API, a time-ordered replay for the load test and the parity test; overlaps with checkpoint 5, where session state comes from the streaming path |
| Lower HNSW ef (64 to 32) | Configuration only | HNSW about 40% cheaper (section 6.3: 36.8k to 61.6k queries/s batch) | Changes results: Recall@20 0.3973 to 0.3946, overlap with exact 0.975 to 0.953; a quality trade, not an optimisation |

No single option doubles throughput at the same quality: HNSW, the largest share, is untouched by the first two. The recommendation targets the largest share of work that produces nothing, keeps the stateless API and the parity test as they are, and leaves stateful sessions to checkpoint 5.

After the change (commit `0fce923`, the same setting, single runs): packing fell from about 20% to about 2% of server CPU (about 6% with `--gru-gemv-rows 1`, which keeps only the input half out of the loop), the GRU from about 32% to about 12%, and HNSW rose to about 67%. These single runs and the first baseline's are superseded by the protocol of 6.4-g: some of their slowest requests came from the listen-queue overflows described there.

**6.4-g Load-test protocol for the comparison (decided 2026-12-02, before these measurements).**
- What was wrong with the first runs. One run per rate; one request per session; and connection handling. cpp-httplib's listen queue of 5 overflowed when wrk2 opened its 64 connections at once and when they reconnected (the library closed every connection after 100 requests), and the dropped handshakes were retried a second later: the kernel logged `Possible SYN flooding on port 8080` at the start of both slow 8,000/s runs (p99 725 and 735 ms, against about 9 ms in four other runs), and counted 432 listen-queue overflows over the session. Fixed in `serve`: a listen queue of 1,024 and connections kept open for 1,000,000 requests. The result files also named the summarising laptop's commit rather than the server's build.
- Builds. The baseline is branch `serving-baseline`: `4ea1c33` with the HTTP front end, request validation and load-test harness of the optimised commit, so that the two differ in the GRU only. The optimised build is the main branch. Each image is built on the load-test host from `git archive <commit>`, with the commit recorded in the image and carried into the result files.
- Workloads. Main: one request after every click of the validation week, carrying the session's clicks so far (`requests-click.jsonl`: 100,000 clicks drawn uniformly, seed 0; mean 11.9 clicks, median 6, 90th percentile 35, 5.7% at the 51-click window). Live traffic arrives this way, and the click protocol (4.4) weights positions the same way. Comparison: one request per session where its visible part ends (`requests-session.jsonl`, the first runs' file; mean 3.8, median 2).
- Configurations. baseline; optimised with row-by-row state products below 8 running sessions (`--gru-gemv-rows 8`, the default); optimised without them (`--gru-gemv-rows 1`). All with 6 batch workers, max batch 32, max wait 200 µs and 64 HTTP threads; wrk2 with 2 threads and 64 connections; 60 s per rate, of which wrk2 records the last ~50 s; 15 s of warm-up at the first rate.
- Rounds. Three, on one machine, the configurations interleaved and their order rotated each round (`serving/loadtest/campaign.sh`); every run starts a fresh server.
- Rates. One grid per workload, fixed after a short scouting run (one round of 22 s per rate, base and opt only) that located where each configuration saturates; the scouting run is not reported. Click workload: 2,000 to 9,000/s in steps of 1,000 (base saturated near 5,100/s, opt near 9,300/s). Session workload: 6,000, 8,000, 9,000, 10,000, 11,000 and 12,000/s (base near 9,500/s, opt near 12,600/s). No listen-queue overflow or SYN retransmission occurred in the scouting run.
- The achieved rate is wrk2's: all responses over the whole run. wrk2 resets its latency histogram after a calibration period of 10 s plus 5 ms per connection of a thread (`CALIBRATE_DELAY_MS`, `src/wrk.c` at the pinned commit), so the percentiles cover the last ~50 s while the achieved rate also covers the first 10 s.
- wrk2 is patched (`serving/loadtest/wrk2-ae-timeout.patch`, added 2026-12-03 after the first campaign). Its event loop, asked to wait for a timer that was already overdue, waited one second less the time overdue (modulo a second) instead of not at all (`src/ae.c`, `aeProcessEvents`); the patch header describes the commonest case, a timer due earlier in the current second. At a thread's start nothing else wakes it, so in some runs all 32 connections of one wrk2 thread started about a second late and together, never sent the part of their schedule they missed (on average over the run about 0.46 s of the offered rate), and sent in lockstep for the rest of the run, which raised that thread's latency throughout. Such a run achieved 99.1-99.2% of a 60 s schedule, about 0.46 s (0.44-0.47) of the rate less than clean runs at the same rate; its p99 was 1.5 to 2.7 times that of the clean rounds, except close to saturation (1.3-1.4 times for opt-g1 at 8,000/s; lower than the clean rounds for the baseline at 5,000/s); and its two threads' calibration means (now in the result files) were 1.5 to 3.4 times apart, against at most 1.24 in clean runs. The report flags runs above 1.5, a threshold set after seeing these runs; it would miss a run in which both threads started late, but such a run would also fall about 0.9 s short and fail the 99% rule. This, and not a stall that leaves the percentiles alone, is what the scouting run's 97.9% of 8,000/s over 22 s was. It hit 15 of the first campaign's 84 runs below saturation, in all three builds; that campaign is a failed attempt (WORKLOG, 2026-12-03), and the reported campaign was run with the patched wrk2 on the same grids.
- Reported. Per configuration and rate: the median and range over the rounds of p50, p99, p99.9 and the achieved rate, and the TCP counters; runs with listen-queue overflows are flagged.
- Capacity at 10 ms: the highest grid rate at which all three rounds achieve at least 99% of the offered rate with p99 at most 10 ms.
- Target (checkpoint 4: halve p99 or double throughput), on the main workload: met if the optimised capacity at 10 ms is at least twice the baseline's, or if, at the highest grid rate the baseline sustains in all rounds (at least 99% of the offered rate achieved), the optimised median p99 is at most half the baseline's. On the session workload the earlier comparison point, 9,000/s, is kept.
- The row-by-row path stays only if `--gru-gemv-rows 8` beats `1` by more than the rounds' range near capacity; otherwise it is removed as code that does not pay for itself.
- Outcome (2026-12-03, patched wrk2; `results/m1/serving/model-53fd3d19fc/`, in the README until 2026-12-04). Click workload: capacity at 10 ms 3,000/s for the baseline and 8,000/s optimised (2.67×), and at 5,000/s, the highest rate the baseline sustains, median p99 91.1 ms against 5.0 ms: the target is met. The row-by-row path stays: without it capacity is 7,000/s, and at 7,000 and 8,000/s its p99 range lies above the optimised build's. Session workload: 8,000 against 11,000/s (1.38×), p99 at 9,000/s 21.1 against 5.4 ms. No run had listen-queue overflows, errors or threads out of step.
- Outcome with the model frozen on 2026-12-04 (6.1-f, adopted; measured 2026-12-04 on a new c7i.2xlarge, the same CPU model, with the same builds, request files and protocol; README, "Online retrieval path"; the campaign above is in `results/m1/serving/model-53fd3d19fc/`). Click workload: capacity at 10 ms 3,000/s for the baseline and at least 9,000/s optimised, the top of the grid (at least 3.0×); at 5,000/s, the highest rate the baseline sustains, median p99 24.5 ms against 4.7 ms: the target is met. The row-by-row path stays: without it capacity is 8,000/s, and at 8,000 and 9,000/s its p99 range lies above the optimised build's. Session workload: 9,000/s against at least 12,000/s, again the top of the grid. At the comparison rate fixed before, 9,000/s, p99 is 9.3 against 4.9 ms (0.53), which misses the p99 rule's 0.5; the capacity rule cannot be decided on this grid (doubling would need 18,000/s). In this campaign the baseline sustains 10,000/s on this workload, where p99 is 26.3 against 5.4 ms, a rate not fixed before and not used for the check. The baseline saturates higher than in the campaign of 2026-12-03 (click about 5,400/s against 5,070/s, session about 10,400/s against 9,400/s). The two campaigns differ in the model and in the instance (another c7i.2xlarge with the same CPU model and the same server binaries), and the two are not separated; HNSW search for this model is also faster on the M4 (6.3: about 49,600 against 36,800 batch queries/s at ef 64). Not profiled. No run had listen-queue overflows, errors or threads out of step.

Modal is not needed for this checkpoint: the model and index are built from existing checkpoints on the local CPU.

### 6.5 Checkpoint 5: the streaming session-feature path (decided 2026-12-04: every recommendation)

What checkpoint 5 builds: the training events replayed in time order into Kafka; a Flink job that keeps each session's recent clicks and writes them to an online store; the C++ service of 6.4 reading a session's clicks from that store instead of from the request. Measured: event-to-feature latency (p50, p99) at fixed offered rates, throughput over the full replay of 216,716,096 events, and parity with the offline pipeline. Only training events are replayed; the test week is not used.

Sizes (`results/m1/stream/replay.json`, from `scripts/stream_data.py replay` at commit 35c4902; first counted with a one-off query on the same file, which gave the same figures except the live sessions):
- 28 days of events: 89.6 events/s on average, 224/s in the busiest minute, 549 in the busiest second. Every option below keeps up with OTTO's own rate; the measurements are about latency at the rates of a larger shop and about where the path saturates.
- 12,899,779 sessions, lasting 2.15 days at the median and 21 days at the 90th percentile, so a session's state must survive long pauses and is never expired. 6.1% of sessions have more than 51 clicks, and 23.0% of all clicks come after their session's first 51. After the full replay the sessions' 51-click windows hold 150,028,885 clicks (11.6 per session), about 0.6 GB as 4-byte item ids.
- Between two consecutive clicks of a session: 59.9 s at the median; 0.28% of these gaps are at most 1 s, 3.1% at most 5 s, 8.2% at most 10 s (timestamps in milliseconds).
- Sessions with an event in the last 30 minutes, sampled every 6 hours (at 22:00, 04:00, 10:00 and 16:00 UTC, so not the day's true extremes): 39,450 at the median, from 2,462 to 81,788; in the last 24 hours: 1.24 million at the median, from 1.08 to 1.63 million. (The one-off query had sampled once a day at one hour: 33,000-40,000 and 1.2-1.6 million.)
- In file order a session's timestamps never decrease (checked by the script; 2,668,780 neighbouring events share one), so a replay in (time, session, position) order gives every session its offline order.

Versions and behaviour below were read on 2026-12-04 from the projects' own pages and source, named in each item.

**6.5-a What the stream keeps per session.**
- **The last 51 clicks (item ids, oldest first), with the session's click count and the time of its last click (recommended).** This is the served model's input (6.4-d), so the service runs the code path it already runs for a request that carries clicks, and parity with the offline windows is an exact comparison.
- The session's GRU state, updated by the stream one click at a time: the shape that 6.1-a, 6.4-d and 6.4-f expected for this checkpoint, and recommended against here. The served model reads a session's last 51 clicks. A state carried across the whole session is a different input for every click after the session's 51st, 23.0% of all clicks, and a GRU cannot drop its oldest click, so an exact window costs up to 51 steps per click. It would also put the model into the Flink job (a Python GRU; model versions tied to the stream). What it would save in the service is the GRU's share: about 12% of server CPU on the session workload (6.4-f; mean 3.8 clicks); on the click workload (mean 11.9 clicks), the one a streaming path serves, the share is larger and was not profiled.
- More features (counts by event type, carts, orders) for an online GBDT: online re-ranking is out of scope (the first optional stretch).

**6.5-b Online store.**

| Option | For | Against |
|---|---|---|
| **Valkey 9.2 (BSD-3-Clause; image `valkey/valkey`) (recommended)** | In memory; one key read per session; the open-source fork of Redis, so Redis clients work: "Anything that speaks the Redis 7.2 wire protocol works with Valkey 7.2 and later" (valkey.io/clients); a plain licence | Memory only (persistence is optional, and here a replay rebuilds the store); about 1.5-2.5 GB for 12.9 million keys (an estimate: the 0.6 GB of ids plus per-key overhead) |
| Redis 8.12 (image `redis`) | The same API and clients; the better-known name | Licensed "RSALv2 or SSPLv1 or AGPLv3" from 8.0 on (redis.io/legal/licenses); nothing here needs what it adds over Valkey |
| PostgreSQL, one row per session | Durable; inspectable with SQL; Flink SQL has a JDBC sink | The JDBC connector's newest release (4.1.0) supports Flink up to 2.2.x, not 2.3 (flink.apache.org/downloads); about 195 million upserts per replay; a read costs more than a key-value lookup |
| The service's own memory, fed from a compacted Kafka topic | No store process; reads in-process | The service then consumes the stream, every replica holds all sessions, and a restart replays the topic; not an online store in the sense of the plan |

Proposed value: one key per session, a byte string with the click count, the time of the last click and up to 51 little-endian int32 item ids, so one read returns everything the service needs.

**6.5-c Flink SQL versus the Flink Python API.** What decides it:
- No official Flink connector writes to Redis or Valkey (Flink 2.3 connector lists). Apache Bahir's Redis sink was retired with Bahir in 2024 and was built on `SinkFunction`, which Flink 2.0 removed.
- PyFlink has no sink written in Python: `sink_to` wraps Java sinks (`pyflink/datastream/connectors/base.py`, 2.3.0). A Python job writes to the store from its own function, with a client opened in `open()`. PyFlink functions have no hook at checkpoints (only `open` and `close`), so each write must be acknowledged before the function returns from its click: writes collected across clicks could be lost while a checkpoint already counts their clicks as done. One store round trip per click then bounds each worker's throughput. PyFlink's Async I/O (`AsyncDataStream`, since 2.2, process mode only) keeps in-flight writes in its checkpoints, but one session's writes can then land out of order unless each is conditional on the session's click count (6.5-d).
- PyFlink 2.3.0 supports Python 3.9-3.12 (installation page) and pins `pandas<2.3`, `pyarrow<21` and Apache Beam 2.54-2.61 (its PyPI metadata), which this repository's environment does not meet: the job needs an environment of its own. Wheels exist for macOS arm64 and Linux x86-64, not for Linux arm64. No released Flink supports Java 25 (Flink blog, 2026-11-18), the laptop's JDK.
- PyFlink runs Python functions in separate Python processes (the default; records cross in bundles of up to 1,000 records or 1,000 ms, `python.fn-execution.bundle.size` and `.time`: "Lower timeouts lead to lower tail latencies, but may affect throughput") or inside the JVM through PEMJA (`python.execution-mode: thread`, which supports process functions and keyed state; PyFlink execution-mode page).
- In SQL the window would be `ARRAY_AGG(aid) OVER (PARTITION BY session ORDER BY PROCTIME() ROWS BETWEEN 50 PRECEDING AND CURRENT ROW)`. Processing time, because with an event-time order the OVER operator emits a row only when the watermark passes it, which adds the watermark delay and waits for the slowest partition (`RowTimeRowsBoundedPrecedingFunction`, 2.3 source). The documentation lists neither ARRAY_AGG in OVER windows nor the order of its elements ("The ORDER BY clause is currently not supported"); the 2.3 source keeps insertion order (`ArrayAggFunction`), which a pilot would have to confirm.

| Option | What runs | For | Against |
|---|---|---|---|
| **PyFlink DataStream (recommended)** | Kafka source -> key by session -> a Python `KeyedProcessFunction` keeps the window in keyed state and writes it to the store | One job and one hop to the store; every step of the update is Python that can be read and stepped through, which matters for a core module (plan, section 9); its latency settings are documented | Every event crosses from the JVM to Python and every click waits for its store write, so throughput is the open question (a pilot measures process against thread mode); the store write is not a Flink sink; its own Python environment and image; on the laptop the image runs under x86-64 emulation, or the job runs natively on macOS with a JDK 17 or 21 |
| Flink SQL | Kafka source (JSON) -> OVER window with ARRAY_AGG -> `upsert-kafka` topic -> a Python bridge (confluent-kafka) writes the topic into the store | Only the JVM in the job; documented connectors only; little code | Two more hops (a topic and the bridge); the bridge is a second program with its own delivery questions; ARRAY_AGG in OVER windows and its element order are undocumented and would need a pilot; what runs (the OVER operator's state, the retraction of the row that leaves the window) is chosen by the planner |
| Flink SQL with a Python aggregate function (Table API) | As above, with a Python UDAF keeping the window | The order is under the job's control | Python workers again, and still the topic and the bridge |

**6.5-d How the job keeps the window, and delivery.**
- **The window lives in Flink keyed state, and every click writes the whole window to the store, acknowledged before the next click is processed; checkpoints every 60 s in Flink's default exactly-once mode (recommended).** The checkpoints keep the windows consistent with the Kafka offsets. The store writes lie outside them and are at-least-once: after a failure Flink restores the windows and offsets of the last checkpoint and processes the later events again; the store briefly goes back to older windows and ends with the same values, because each write replaces a whole window. State backend: RocksDB with incremental checkpoints (Flink's default, `hashmap`, keeps the 12.9 million windows on the heap and writes all of them out at every checkpoint).
- Checkpoints in at-least-once mode, without barrier alignment: rejected. The keyed function receives clicks from every source subtask, and without alignment its snapshot can hold clicks that are sent to it again after a restore ("On a restore, these records will occur as duplicates", Flink 2.3, stateful stream processing), so some windows would hold a click twice.
- Writes conditional on the click count (a server-side script keeps a window only if its count is above the stored one): the store never goes back after a restore, and writes may be sent asynchronously (6.5-c); one more piece of code, run in the store on every write. A fallback if synchronous writes make the job too slow.
- The window lives only in the store (a list push and trim on every click), without Flink state: fewer bytes per write, but after a failure the replayed events are pushed a second time and those windows stay wrong.
- Exactly-once into the store: there is no transactional sink for it; through a Kafka topic written in transactions, a window becomes visible only when the next checkpoint commits, up to the checkpoint interval plus the checkpoint's own duration.

**6.5-e Replay into Kafka.**
- Events in (time, session, position) order from a time-sorted Parquet file written once. Topics keyed by session, so a session's events stay in order within one partition; as many partitions as the job's parallelism. Value: JSON (`session`, `aid`, `ts`, `type` and the scheduled send time in microseconds; Kafka's record timestamp has milliseconds). The record timestamp stays the producer's clock: set to the 2022 event times, the default retention of 7 days (`retention.ms`) would soon delete the log. Rejected: a binary layout (smaller; a decoder of our own on each side).
- Producer: Python with confluent-kafka 2.16 (librdkafka), with `enable.idempotence=true`: without it, retries "may cause reordering" (librdkafka, CONFIGURATION.md), which would break a session's order. Open-loop: it sends on its schedule and never waits for the pipeline, so a slow pipeline shows up as latency and lag rather than as a slower sender (the reason for wrk2 in 6.4).
- **Throughput (recommended): one full replay, split at the local split's cut (section 4.1).** The events before the cut fill one topic, the validation week a second. The job starts on the first with an empty state and store. When it has processed that topic it stops with a savepoint, the store is snapshotted, and the windows at the cut are checked (6.5-g); the job then resumes from the savepoint on the second topic. Throughput = all events divided by the job's processing time on the two topics, the pause left out. The producer is not in the way, and the savepoint and snapshot become the latency runs' starting state without a second replay.
- **Latency (recommended): fixed offered rates on the validation week.** Each run restores the windows from that savepoint and the store from that snapshot, and reads a fresh topic into which the producer sends the validation week's events in time order at a constant rate. The source's own saved state (its topic and offsets) is left out of the restore, or a later run would re-read an earlier run's events. The store's automatic snapshots (`save`; by default after 60 s once 10,000 keys have changed) are switched off, so that none runs during a measurement. Rates and durations are fixed after a short scouting run, as in 6.4-g, starting at OTTO's own average (about 90/s).
- Rejected: event time divided by a speed-up factor; it keeps the data's daily rhythm, but the offered rate then changes with the hour and one percentile mixes rates. Also rejected: latency runs from an empty state, whose far smaller state is cheaper to read and update than the state in use.

**6.5-f What "event-to-feature latency" measures.**
- **From an event's scheduled send time to the store's acknowledgement of the write that contains it (recommended).** Measured on click events (the others do not change the window). The function adds each difference to a histogram and writes the histogram out every few seconds; producer, Kafka, Flink and the store run on one machine, so there is one clock. Included: producer batching, the broker, Flink's network buffers and Python bundles, the state update and the write. Not included: the service's read (6.5-h). A run counts only if the producer kept its schedule. Checkpoints run during the measurements, as in use; their barrier alignment may show in the highest percentiles.
- Flink's latency markers (`metrics.latency.interval`, off by default) carry the time a marker left the source and are "not accounting for the time user records spend in operators" (Flink 2.3 metrics page), so they leave out the Python function and the write; enabling them "can significantly impact the performance".
- A reader polling the store for each event: measures what a reader sees, but its polling interval and its load become part of the number.
- **Two configurations (recommended):** the defaults (network buffers flushed at least every 100 ms, `execution.buffer-timeout.interval`; Python bundles of 1,000 records or 1,000 ms; producer `linger.ms` 5) and low-latency settings fixed after the scouting run. The defaults show what an untuned job does, and the gap is part of the result. Alternative: the low-latency settings only.
- Reported per configuration and offered rate: p50, p99, p99.9 and the achieved rate, as the median and range of three interleaved rounds (as in 6.4-g), and the consumer lag over each run. (As run: the first grid did not record the consumer lag, and for this job it does not show a backlog until Flink's buffers are full; a backlog shows as latency that rises with the run's length and as clicks waiting between the job's vertices. See "Measured runs" below.)
- What a latency costs depends on what the request carries (6.5-h). The feature-delay study (6.3b: Recall@20 0.4720 with no delay, 0.4710 at 1 s, 0.4698 at 5 s) cut a session's clicks N seconds before the click being predicted, as for a request sent at the moment of that next click. A real request goes out right after a click. If it carries only the session id, any latency longer than the page load loses that click itself, which the study does not price. If it carries the click, a latency L loses an earlier click only when it came less than L before: 0.28% of the gaps between consecutive clicks are at most 1 s, 3.1% at most 5 s. Pricing a measured latency in recall exactly would need a variant of the delay study, with the cut at the triggering click's time minus L and that click kept: not planned (one Modal GPU run of seed 0 on the existing checkpoints, about $1-2, a guess), and not run (decided 2026-12-04).

**6.5-g Parity with the offline pipeline.**
- Store against Parquet, exact, every session: at the cut and after the full replay (6.5-e), each stored window equals the session's last 51 clicks before that time computed offline, with the same click count and last time. A new function computes these windows offline (with a time cut, and sessions with one click included, which `gvcr.click_protocol` leaves out), in the same click order.
- Recovery: a replay of the first week with the Flink task manager killed in the middle; Flink restores from its last checkpoint, and the comparison must pass at the end of the week.
- Service: for a sample of sessions, the answer through the store equals the answer for the same clicks sent in the request (identical lists); with the request's click (6.5-h), both when the store already holds that click and when it does not.

**6.5-h The service's read path.**
- What a request carries:
  - **The session id and the click that triggered the request, item and time (recommended).** The service appends that click to the stored window unless the window already ends with it (same item, same time). The stream then has to keep up only with the gaps between clicks (6.5-f), as with a page request that carries the item being viewed.
  - As built (2026-12-04): the click carries its position instead of its time, the session's click count with it included, and the service appends it only when the stored window counts fewer clicks. Item and time could not tell two clicks in the same millisecond apart (2,668,780 neighbouring events share a timestamp), and a stored window that already counts later clicks would have had the click appended again. When the stored window is newer than the click, the request is served from it as it is: the latest state, not the window at that click.
  - The session id only: everything comes from the stream, but the click that triggered the request is missing whenever the stream is slower than the page load.
- How the service reads:
  - **A new path, `POST /recommend/session`; each batch worker reads its batch's sessions with one multi-key read (one round trip per batch), then runs the GRU and the search as now (recommended).** C client hiredis 1.5.1 (BSD-3-Clause), one connection per batch worker. `POST /recommend` with clicks stays as it is, for the parity test and the load test of 6.4. A session the store does not have is served from the request's click alone, or as an empty click list.
  - redis-plus-plus 1.3.15 (Apache-2.0; a C++ layer over hiredis with a connection pool; its README says it works with Valkey): more convenient, one more dependency.
  - One read per request in the HTTP threads, before queueing: simplest, but up to 64 store connections and no batching of reads.
- Measured: the read time per batch inside the service (logged) and the parity test. No load-test campaign on the new path is planned; if one is wanted, one round of the 6.4 harness at a few rates, reported as indicative.

**6.5-i Hardware.**
- Development: the laptop (Apple M4, 16 GB) with Docker Desktop, on the 1% smoke sample (about 2.2 million events); Kafka and Valkey run natively, the Flink image with PyFlink under x86-64 emulation (untested).
- Measured runs on one machine (prices: on demand, us-east-1, instances.vantage.sh, read 2026-12-04; to be confirmed on AWS's page):

| Option | Hardware | Price | For | Against |
|---|---|---|---|---|
| **AWS EC2 c7i.4xlarge (recommended)** | 16 vCPU Intel Xeon (Sapphire Rapids), 32 GiB | about $0.71/h | Cores for Kafka, the Flink workers, the producer and the store during a run; the CPU family of 6.4's host | About twice the price of the 8-vCPU types |
| AWS EC2 m7i.2xlarge | 8 vCPU, 32 GiB | about $0.40/h | Enough memory | Everything shares 8 vCPU, so the throughput would partly measure the contention |
| AWS EC2 c7i.2xlarge (6.4's type) | 8 vCPU, 16 GiB | about $0.36/h | The type of 6.4 | Memory is tight (an estimate, not measured): Kafka, Flink with a few GB of state, its Python workers and the store (1.5-2.5 GB), and the service (2.4 GB of model and index) for the read measurement |
| The laptop | Apple M4, 10 cores, 16 GB | none | No spend | Shared with the desktop; Docker's VM inside 16 GB; PyFlink emulated |
| Modal CPU container | varies | inside the Modal limit | No AWS | No Docker inside; CPU model not fixed (6.4-a) |

Time on the host: one full replay, a week for the recovery test and the latency runs, about 7-14 hours including setup if the job processes 30,000-10,000 events/s (a guess; the pilot measures it), about $5-10 at the recommended type plus a 100 GB disk. Modal is not needed.

Changed 2026-12-05: the measured runs use an **AWS EC2 m7i.2xlarge** (8 vCPU, 32 GiB, about $0.40/h). The account may run at most 8 On-Demand standard vCPUs at once; two requests to raise this to 16 were refused (AWS: the current quota must first be used over a longer period). Of the options above, it is the one inside the quota with enough memory. What it changes: parity is unaffected; latency at rates well below saturation is set mostly by the bundle and buffer settings, but the grid's top rate is lower and Kafka, the producer and the store share cores with the Flink workers, which may raise the highest percentiles; the full replay's throughput is that of an 8-vCPU machine, reported with events per second per vCPU; the job runs 6 subtasks, leaving two vCPUs for the rest (as run: 8 subtasks, see "Measured runs" below); the read path's timing is measured on as many vCPUs as the load tests of 6.4 (c7i.2xlarge, the same CPU generation). Rejected: waiting for a larger quota (at the earliest after the next billing cycle).

**6.5-j Versions (defaults, not choices).** Flink 2.3.0, the latest stable release (`flink:2.3.0`, Java 17); PyFlink 2.3.0 on Python 3.12, in its own environment; Kafka connector 5.1.0-2.3 (for Flink 2.2 and 2.3); Kafka 4.4.0 (`apache/kafka:4.4.0`, KRaft only); Valkey 9.2.1; confluent-kafka 2.16.2; hiredis 1.5.1; all in one Docker Compose file with the C++ service. CVE-2026-114938 (Flink blog, 2026-11-18) is a JDK bug in the Base64 intrinsic on x86-64 CPUs with AVX-512 VBMI: the host's `/proc/cpuinfo` is checked for `avx512vbmi`; the Flink images were rebuilt with fixed JDKs on 2026-11-20 and are pulled fresh; Kafka's JDK is checked against the post's list of affected versions (17.0.6-17.0.21, 21-21.0.13 among them), and run with `-XX:-UseBASE64Intrinsics` if it is affected.

Pilot on the laptop (2026-12-04; Docker with 10 CPUs and 9.7 GB; the 1% smoke sample; numbers to plan the measured runs, not results; WORKLOG):
- Process mode kept. Thread mode was slower, not faster: its Python functions run inside the task manager's JVM and share one interpreter lock across the four subtasks. PyFlink 2.3.0's thread mode also failed on things process mode accepts (a `process_element` that returns None; the subtask index; an empty byte-array state), so the window is kept as pickled bytes and the latency statistics are keyed by a random writer id.
- The default bundle settings hold records for up to a second in each of the job's two Python operators (as measured later, about 2 s: see "Measured runs"); the low-latency settings (bundles of 100 records or 5 ms, network buffers flushed every 5 ms, producer `linger.ms` 1) brought the median latency from seconds to tens of milliseconds, at some cost in throughput. Both configurations stay in the plan (6.5-f).
- Throughput grew with parallelism (8 subtasks against 4), not linearly.
- Parity held exactly at the cut and at the end, also with the task manager killed mid-replay and the job restored from a checkpoint.


Measured runs (2026-12-05 and 06, the m7i.2xlarge of 6.5-i: Intel Xeon Platinum 8488C, `avx512vbmi` present; Flink image `aa819b6f06b5`, built from the `streaming/` of commit af55521; host scripts of af55521 for the full replay (`results/m1/stream/host.txt`), of e960339 for the recovery test and grid-1, and of the commit recorded with each later grid; the tables are in the README, from `results/m1/stream/`; the commands are in `streaming/README.md`):
- Parallelism, changed from 6 to 8 subtasks. A pilot on the host with the smoke sample gave 10,900 events/s with 4 subtasks, 13,800 with 6 and 16,700 with 8 (CPU about 86% busy at 8). In the throughput runs the producer has filled the topic before the job starts, and Kafka and the store take little CPU, so 8 subtasks were used for every measured run. Rejected: the planned 6, 17% slower in the pilot. In the latency runs the producer, Kafka and the store share the 8 vCPUs with the job.
- Full replay: 10,046 events/s before the cut (163,955,180 events in 4.5 hours) and 10,109 after it (52,760,916), about 1,260 per vCPU, from a filled topic with 8 partitions. That is 60% of the host pilot's rate on the smoke sample; the full state is about 100 times larger (11-13 million windows in RocksDB against about 130,000). Not profiled. At 10,000 events/s the job keeps up with OTTO's busiest second (549 events) about 18 times over.
- Parity at the cut (11,096,179 windows) and after the full replay (12,899,779): exact, every session.
- Recovery: the first week (53,160,879 events) with the task manager killed 1,500 s after the job started, while 38,083,816 events were past the committed offsets (the job may already have read up to one checkpoint interval of them). Flink recorded the failure within 20 s of the kill and restored checkpoint 25 a second later; the job then wrote 48,350,388 clicks for the week's 47,780,253, writing again the windows of the clicks after that checkpoint. The 5,344,296 windows at the end are exact.
- The service's store read (6.5-h; one round, indicative): one MGET per batch took 76-103 us at the median and 0.3-1.2 ms at p99 between 2,000 and 6,000 requests/s, with no failed read; the end-to-end p50 rose by 0.04-0.9 ms against the same windows sent in the request. Both saturate near 6,400 requests/s on these windows (33.5 clicks on average, against 11.9 in 6.4's click workload).
- Latency grid, fixed after a scouting run (one round of 30 s per rate from 90 to 11,000 events/s, both configurations; not reported): with the defaults the median stayed between 1.3 and 2.7 s up to 9,000/s, and the job fell behind at 11,000/s; with the low-latency settings it was 13 ms at 90/s, 17 ms at 1,000/s and 36 ms at 3,000/s, and the job fell behind from 5,000/s. Grid: 90, 1,000, 2,000, 3,000, 4,000, 6,000 and 9,000 events/s, both configurations, three interleaved rounds, 120 s measured after 20 s of warm-up (the script's default of 180 s would have made the grid about 4 hours).
- Latency, grid-1 (every run kept the producer's schedule; percentiles are upper edges of histogram buckets, at most about 4.4% above the value): with the defaults, the median was 1.8-2.3 s and p99 3.0-4.2 s at every rate from 90 to 6,000 events/s; at 9,000/s the median was 1.8 s, p99 7.1 s, and the last write came 6.0 s after the producer's last event. With the low-latency settings the median was 13 ms at 90/s, 17 ms at 1,000/s, 23 ms at 2,000/s and 36 ms at 3,000/s, p99 68-211 ms; at 4,000/s the median was 131 ms and p99 710 ms; at 6,000 and 9,000/s the job fell behind (median 13.5 s and 20.8 s). With the defaults, most of the latency is probably PyFlink's bundling: the bundle timer fires every `bundle.time` (1 s) but closes a bundle only if `bundle.time` has passed since the last close, which is stamped after the flush, so a bundle closed by time closes about every 2 s, in each of the job's two Python operators (`AbstractPythonFunctionOperator`, `AbstractExternalPythonFunctionOperator`, Flink release-2.3 branch; an inference, not measured). Two effects on grid-1 were not separated: the first checkpoint after the restore is a full one (incremental checkpoints, restored in Flink's default NO_CLAIM mode, `RecoveryClaimMode`) and is triggered at a random time within the first 60 s (`CheckpointCoordinatorConfiguration`), so it fell inside the measured window of some grid-1 runs and inside the warm-up of every later run; and the completion check reads the store's statistics once a second while a job that fell behind drains its backlog, which may lengthen the drain. All 51 runs of grid-1 to grid-3 had one writer per partition and counted exactly the clicks sent, so no run includes a restart.
- The plan (6.5-f) also reports the consumer lag over each run; grid-1 did not record it. The grid script now samples the source's unread Kafka records (`pendingRecords`, summed over subtasks) every 5 s from Flink's REST API, which refreshes metrics every 10 s.
- Near saturation, grid-2 repeated three points with 120 s of warm-up (three rounds), to tell a slow start after the restore from a job that cannot keep up. Latency was higher than in grid-1 at all three, so the backlog grows with time: defaults at 9,000/s, median 5.2 s against 1.8 s, last write 8.8 s after the producer's last event; low-latency at 4,000/s, 230 ms against 131 ms; low-latency at 6,000/s, 18.3 s against 13.5 s. At 9,000/s the defaults do not keep up, which grid-1's shorter runs did not show; the highest rate each configuration holds was not pinned down (between 6,000 and 9,000/s for the defaults, at most about 4,000/s for the low-latency settings; 6,000/s with the defaults and 3,000/s with the low-latency settings were measured only in grid-1's shorter runs). The job's full-replay rate of about 10,000 events/s came from a filled topic with no producer running.
- The consumer lag did not show these backlogs: the source's unread records stayed at 0 throughout at 9,000/s with the defaults and at 4,000/s with the low-latency settings, and at 6,000/s with the low-latency settings appeared only after 100 s or more of the 240 s send (1,566-12,468 at the producer's last event). Where the backlog waits, grid-3 (one round each, indicative; `FLINK_SAMPLES=1`, `streaming/bin/flink_sample.py`): the keyed window function (its Python update, its RocksDB state and one synchronous store write per click) was busy 100% of the time and the source chain (the Kafka source and the Python parse step) 14-26%; the clicks the source chain had sent and the window function had not read reached 45,494 with the defaults at 9,000/s and up to 91,630 with the low-latency settings at 6,000/s, roughly the click rate times the median latency. With one task manager the channels between the two are local, so these clicks wait in the source subtasks' output buffers and the receiving side holds no network buffers. The source reads Kafka at the offered rate until those buffers are full: with the defaults they were at most 75% used and the source was never backpressured; with the low-latency settings they were full after about a minute (a usage above 1 counts overdraft buffers: Flink's `LocalBufferPool` and `OutputBufferPoolUsageGauge`, release-2.3 branch), the source was then backpressured for up to 60% of the time, and only then did unread records build up in Kafka. For this job the consumer lag is therefore no test of keeping up. Neither is the time from the producer's last event to the job's last write, which grows with the latency whether or not the job keeps up (8.8 s with the defaults at 9,000/s in grid-2, below that row's p99 of 10.9 s). A backlog shows as latency that rises with the run's length (grid-1 against grid-2) and as clicks in flight that grow over a run (grid-3: with the defaults at 9,000/s, from 706 clicks 35 s into the send to 45,494 at its end, 240 s). Busy and backpressured ratios are Flink's own averages over the preceding 60 s (`TimerGauge`, same branch); `in_flight_max` and the output pool's largest use are over all samples of a run, the ratios over the measured window. Which part of the keyed function costs most was not profiled.

Tests (defaults): the window update, the replay order and the parity check as Python unit tests in CI, without Flink; the service's store read and its merge of the request's click in the existing C++ CI job, against a Valkey container; the whole path on the smoke sample with Docker Compose, run on the laptop and on the host before the measurements, not in CI.

## 7. Rejected alternatives

Each rejected option is recorded with its decision, next to the option that was chosen and with the reason: in sections 4 to 6 for M1 and in section 8 for M2.

## 8. Milestone 2: semantic-ID generative retrieval on Amazon Reviews 2023

*Status: the options of 8.3 and 8.4 were decided on 2026-12-06, every recommendation as it stands below; the other options of each entry are the rejected ones. 8.4-a and the two harness details at the end of 8.3-f were settled the same day, with the harness. One point is left open on purpose: the history cap for Home_and_Kitchen (8.3-b). 8.7 lists the choices that are laid out later, each before the checkpoint that needs it. The LLM arm was dropped from the scope on 2026-12-10 (8.1).*

Read for this section on 2026-12-06: the dataset's site (amazon-reviews-2023.github.io) and its Hugging Face repository `McAuley-Lab/Amazon-Reviews-2023` at commit `2b6d039`; `benchmark_scripts/kcore_filtering.py`, `benchmark_scripts/timestamp_split.py` and `seq_rec_results/dataset/process_amazon_2023.py` of hyp1231/AmazonReviews2023 at `b18fdf5` (MIT); the dataset paper (arXiv 2403.03952 v2); SpecGR (arXiv 2410.02939 v2) and `configs/`, `dataset/process_datasets.py`, `dataloader.py`, `evaluator.py`, `models/genrec/TIGER/tokenizer.py` and `SpecGR_Aux/train.py` of Jamesding000/SpecGR at `f0ded88` (no licence: read, not copied); `recbole/properties/` and `recbole/data/dataloader/general_dataloader.py` of RecBole 1.2.1; and the papers named where they are cited.

### 8.1 Question and scope

M2's part of the question: on one dataset and one protocol, what a semantic-ID generative retriever gains and costs against a tuned classical ladder: recall over all targets, recall on items unseen in training, and the cost of decoding against two-tower + ANN retrieval.

M1's numbers do not carry over. OTTO has no item content, which semantic IDs are computed from, so M2 runs on another dataset and builds the classical rungs it compares with on that dataset (8.4). M1's recall is not compared with M2's, and neither are M1's latency and throughput (8.6).

In scope:

- Data conversion and an evaluation harness on the dataset's official split (8.2, 8.3).
- The ladder (8.4) on Video_Games, then on Home_and_Kitchen with 3 seeds.
- The generative retriever: a semantic tokenizer (residual k-means over item text embeddings), a Transformer decoder written in this repository, and trie-constrained beam search with a KV cache.
- One profiled optimisation of decoding, and a latency and throughput comparison with two-tower + ANN retrieval (8.6).
- Ablations: an RQ-VAE tokenizer; image embeddings on Video_Games.

Out of scope: re-ranking stages (GBDT or neural) on Amazon; a streaming path or a C++ service for the generative model; tokenizers trained jointly with the recommender; a second retriever added to the generative model for unseen items (dense drafting or re-ranking, as in LIGER and SpecGR); multi-GPU training; images beyond one ablation; an LLM as the generator (below); review text and ratings as model inputs; categories other than the three of 8.2.

**Changed 2026-12-10: the LLM arm is dropped.** The scope first held an LLM arm on Video_Games: a small open LLM fine-tuned with LoRA to generate the same semantic IDs, compared with the decoder trained from scratch in quality, on unseen targets and in the cost of decoding. It is not built. The alternative rejected is to build it as planned; the reasons:

- It would have run on Video_Games alone (25,612 items). The question is asked at the scale of Home_and_Kitchen (763,636 items), where the ladder's table and the timing campaign are, and nothing in the plan took the arm there.
- The direction of its cost is known. The decoder of 12.5M parameters already costs $0.21 a million requests on the H100's container against $0.02 for the two-tower's exact scoring (the README's campaign table; 8.12-i). A backbone many times that size would move the figure further the same way and leave the conclusion where it is. This is reasoning from sizes, not a measurement.
- As specified, it was not aimed at what the ladder left open, the unseen targets (44.6% of the test cases, of which no reported list finds more than a random list would, 8.11-p). The decoder reaches the whole code of an unseen target in .01% of the unseen cases because it has never been asked to end on such a code (8.11-o); a model trained on the same rows to generate the same codes is in the same position, and the fourth code numbers an item within its group (8.8-b), so it cannot be read from the item's text. This is an expectation, not measured: whether a pretrained model's knowledge of text would help all the same is left open.

What is given up: no pretrained LLM is measured as the generator, in quality or in cost, and the write-up says so. Considered in its place and not taken: a validation-only analysis of lists that keep some of their 50 places for items near in text, for unseen targets; the reference lines of 8.11-p (the untrained text-neighbour list at .00805 in Recall@50 on unseen targets, the content two-tower without its prior at .00463) already bound what it would show. With this, nothing further is built in M2 after 8.12.

### 8.2 Data

Amazon Reviews 2023 (McAuley Lab). The dataset has no release number: files are taken from the Hugging Face repository at commit `2b6d039ed471f2ba5fd2acb718bf33b0a7e5598e` (2024-12-08), as plain files. The repository's loading script is not used: current versions of the `datasets` library refuse it, and it skips lines it cannot parse.

The interactions are the official 5-core benchmark with the timestamp split (`benchmark/5core/timestamp_w_his/<category>.{train,valid,test}.csv`; columns `user_id`, `parent_asin`, `rating`, `timestamp`, `history`). How it was made, read from the two scripts:

1. Per user, interactions are sorted by timestamp and only the first review of each item is kept, so a user-item pair occurs once.
2. Users and items with fewer than 5 interactions are removed, again and again, until none is left. This runs per category over the whole period, before any split.
3. Each interaction is assigned by its own timestamp `ts`: test if `ts >= 1658002729837`, otherwise valid if `ts >= 1628643414042`, otherwise train (2022-07-16 20:18:49 and 2021-08-11 00:56:54 UTC). The cut-offs are the same for every category.
4. A row's `history` is the items of all the user's earlier interactions, of any period, oldest first. Interactions of one user with the same timestamp keep the order of the raw file: the sort is stable and its key is the timestamp alone.

What follows from this:

- A user can have rows in all three files, and every validation and test row is a case of its own: a user with three test-period interactions gives three test cases, the later ones with the earlier ones in their history.
- The item set comes from all three periods. An item whose first interaction is after the first cut-off never occurs in training and is a target in validation or test.
- There is no rating filter: every review counts as an interaction, whatever its rating.

| Category | Role | Users | Items | Interactions | Train / valid / test rows | Benchmark files; metadata file |
|---|---|---|---|---|---|---|
| Video_Games | development | 94.8K | 25.6K | 814.6K | 736.8K / 34.5K / 43.2K | 0.11 GB; 0.44 GB |
| Home_and_Kitchen | headline | 2.9M | 763.6K | 28.2M | 21.4M / 3.3M / 3.6M | 4.7 GB; 11.8 GB |
| Electronics | fallback | 1.6M | 368.2K | 15.5M | 13.1M / 1.2M / 1.2M | 2.3 GB; 5.2 GB |

Counts are the site's 5-core tables and file sizes the Hugging Face file listing (uncompressed); the data pipeline counts the rows again. Electronics is used only if compute or time is short; a user report of negative timestamps in it is unanswered (issue 29 of the scripts' repository), so its timestamps are checked first.

Item content comes from the metadata files (`raw/meta_categories/meta_<category>.jsonl`, keyed by `parent_asin`). Only the title, features, description and categories are read, and the image URLs for the image ablation. The metadata is one crawl with a cut-off in September 2023 (dataset paper), not a record of what a product page said at the time of each case: an item's text is the same for every case and may be later than the case, and the dataset offers nothing earlier. The other fields are never model inputs. Some of them summarise behaviour up to the crawl (`average_rating`, `rating_number`, `bought_together`), and `price` and `details` are values of the crawl date. No source states how many items of a category have a title or a description; the pipeline counts it.

Terms. The maintainers assign the data no licence ("we are not in a position to assign a license to this dataset", Hugging Face discussion 1, 2024-03-08; made available primarily for research), and the question whether derived files may be redistributed has no answer. This repository therefore holds code and metrics only: no data files, item text, item embeddings or semantic-ID tables.

### 8.3 Evaluation protocol (decided 2026-12-06: every recommendation)

Rules that apply throughout:

1. Time-based split only; a prediction uses only data from before its time.
2. Full-catalogue Recall@K and NDCG@K; no sampled negatives.
3. One fixed ladder in one table (8.4).
4. At least 3 random seeds for neural models; mean and spread reported.
5. Results on targets unseen in training are reported separately from results on seen targets.
6. The test period is never used for tuning (8.3-i).

The published numbers this milestone is checked against (8.5) come from SpecGR's use of this split, so each entry says what SpecGR and the dataset authors' own code do. Of the two, only SpecGR uses these 5-core files: the dataset authors' sequential-recommendation experiments (their paper and `process_amazon_2023.py`) use the 0-core files of the same split, and drop targets and history items that have no metadata record.

Terms used below. A *training row* is a row of the training file (736.8K on Video_Games). A *training example* is a training row with a non-empty history (645.3K). A row's *position* is the number of its user's earlier rows, which is the length of its `history`. An item's *first interaction* is its earliest row in the category's three files.

**8.3-a Where the split comes from.**

- **The official files are the split (recommended).** They are downloaded and converted to one table of interactions per category: user, item, timestamp, the interaction's position in its user's sequence, and its period. Nothing is derived again from raw reviews. A check that runs on every category asserts, for every row, that the user's earlier interactions in that table are exactly the row's `history` column, that the row's timestamp lies in its file's period, and that no user-item pair occurs twice; row counts are compared with the site's tables.
- Deriving the split again from `5core/rating_only` with code of this repository, tested for exact agreement with the official files, as M1 did with the organizers' script (4.1-b). There the organizers published a script and no validation files; here the files exist, and a second implementation only adds a way to differ from them.
- Deriving it from the raw reviews, with a de-duplication and a 5-core filter of this repository. Needed only for a different protocol.

**8.3-b Evaluation cases and the history a model sees.**

- **Cases: every validation and test row with a non-empty history (recommended).** A row with an empty history is its user's first interaction and gives a model nothing to condition on. The dataset authors' code and SpecGR drop these rows, from training too. On Video_Games this leaves 645.3K training examples, 33.1K validation cases and 41.5K test cases (SpecGR, Table A2), which checkpoint 1 must reproduce. A fitted model's examples are the training examples, with the same history as a case. Rejected: keeping the empty-history rows and predicting them from popularity (cases that no published number includes).
- **History: the last 20 items before the case, oldest first, from any period (recommended).** SpecGR uses 20, after TIGER; the dataset authors' code uses 50. The cut is made first, on the official history; what a rung then does with a history item it has no parameters for is the rung's own matter (8.4). How many cases the cap cuts is counted per category and period. It is not negligible everywhere: by the size of the files, a test row holds about 9 history items on average on Video_Games but about 22 on Home_and_Kitchen, and a validation row about 9 and 14 (bytes per row, an estimate and not a count). The cap for Home_and_Kitchen is confirmed with the count in hand (8.7). Rejected for Video_Games: 50 (inputs up to 2.5 times as long for the generative model, and not the setting of the numbers in 8.5); a cap tuned per model (rungs would see different inputs).
- The history holds whatever the user did before the case, including interactions of the validation period and earlier ones of the test period. The user's side is fresh at prediction time while the model is not (8.3-c). A history item that is unseen in training has no trained id embedding and no statistics; a model that reads item content can still use it.

**8.3-c What a model is fitted on.**

- **(a) The training period only, no refit (recommended).** Parameters are fitted on training rows; validation cases choose hyperparameters and stopping points; the chosen model is tested as it is. SpecGR and the dataset authors' code do this (both select on validation NDCG@10). The same holds for whatever is fitted on items: a tokenizer's codebooks, and any normalisation or projection of item embeddings, are fitted on the items that have a training row and then applied to all items, as SpecGR's tokenizer is. A model is then between 11 and about 25 months old when it is tested: the cut-offs are in August 2021 and July 2022, and the data ends in September 2023. That age is a property of the protocol. Without a refit, every item whose first interaction is after the first cut-off stays unseen, and 60.3% of Video_Games' test cases target such an item (8.5).
- (b) Refit on training and validation rows with the frozen configuration before testing, as M1 did (4.3-b). Closer to a system that retrains: only items first seen in the test period would be unseen. The numbers of 8.5 would no longer apply, and every final model would be trained twice.
- (c) Both: (a) for the comparison with published numbers and (b) as a second table. It would show how much of the unseen-target problem is the model's age, at about twice the training cost of checkpoint 3.

**8.3-d The catalogue a model ranks.** A category's item set holds items of all three periods. Which of them are candidates:

- (a) All items, for validation and test cases alike. The simplest, and what a full ranking over the dataset's item vocabulary does (the dataset authors' code builds the vocabulary from all three files). Validation cases are then ranked against items that first occur in the test period.
- **(b) By period (recommended).** Validation cases rank the items whose first interaction is before the second cut-off; test cases rank every item. Model selection then never depends on which items appear in the test period. For test cases this is option (a). SpecGR numbers its items in this order (items with a training row, then items first seen in validation, then in test: `unseen_start_index` and `test_start_index` in its configurations; 22,976 and 24,070 of Video_Games' 25.6K items).
- (c) By the time of each case: the items whose first interaction is not later than the case. An item's first review is not the date it went on sale; the rule would admit an unseen target exactly at the case that targets it while leaving out other new items that have no review yet; and it needs a candidate mask per case. Rejected.

A rung that cannot score an item (an id-based model, for an item without training rows) ranks it below every item it can score.

Under every option the catalogue holds only items that pass the 5-core filter over the whole period, so each unseen item in it goes on to collect at least five interactions. A real catalogue also holds new items that nobody buys, and they would compete with these. The unseen items are few and draw most of the late cases. On Video_Games 2,636 of 25,612 items have no training row (SpecGR's `unseen_start_index`, and the item count of arXiv 2605.12617, Table 10; the pipeline counts both again), and they are the targets of 60.3% of the test cases. A list of 50 unseen items drawn at random therefore finds 50 / 2,636 = .019 of the unseen test cases; on validation, where the candidates of option (b) hold 1,094 unseen items, it finds 50 / 1,094 = .046. Results on unseen cases are to that extent optimistic for the rungs that can rank an unseen item, and every table of unseen cases carries this random line for its category (Video_Games' test cases: Recall@10 .0038, Recall@50 .0190, NDCG@50 .0049).

**8.3-e Seen and unseen targets.**

- **A case is *seen* when its target item has at least one training row, and *unseen* otherwise (recommended).** This is SpecGR's "in-sample" and "unseen": an item counts as in-sample when it occurs in the training file, also in a row that is later dropped for its empty history. Every results table reports all cases, seen cases and unseen cases, with the share of each. Without a refit (8.3-c), an item first seen in the validation period is unseen at test time.
- By the number of the target's training rows (0, 1 to 4, 5 to 19, 20 or more). Kept as an error analysis on validation before a configuration is frozen, together with the history's length and whether the history itself holds unseen items; not the split of the results tables.

What a rung may do with the knowledge that an item is new is a second choice:

- **No rung uses whether an item has training rows, its first-interaction time or its place in the item order: not as a feature, not as a prior, and not as a rule that reserves places in a list (recommended).** A rung reaches unseen items only through what it computes from their content. The reason is the catalogue (8.3-d): in it, "new" marks the items that are about to be popular, which no real catalogue tells. The one exception gains nothing: the rule of 8.3-d that an item a rung cannot score goes below those it can.
- Allowing such a rule, tuned on validation. Two rows of the published table have one (8.5): TIGER's prefix rule caps the share of unseen items in a list at a value tuned per dataset, and SpecGR's drafting has a draft size, tuned on validation, that sets how many unseen items can enter. A system that knows its listing dates could do the same. Here it would be rewarded far beyond what it could earn on a real catalogue, and the comparison between rungs would turn on it.

Amended (2026-12-07; 8.11-e): a rung may add to its score a term computed from an item's number of training rows by one formula for every item. It may not give items without rows a term, a rule or places of their own, beyond the exception of 8.3-d. The content two-tower's prior can only lower a new item, so the reason above stays met for it. The window's term of 8.11-j gives an item without rows the value of any item whose rows all lie in the window (reworded 2026-12-07 with 8.11-j; as first written this said that such a term can only lower a new item, which does not hold for that term). The content two-tower's score on Home_and_Kitchen has such a term, and its list on content alone is reported next to it; SASRec's and the decoder's have the term of 8.11-j, and their own lists are reported next to theirs. For the decoder, whose reported list is decoded with a wider beam than its runs were (8.11-d), the list next to it on the test period is that beam's without the term (decided 2026-12-09, 8.11-n); the run's own list of 50 beams is reported on validation.

**8.3-f Metrics.** A case has one target. Recall@K is the share of cases whose target is in the top K. NDCG@K is the mean over cases of 1/log2(1 + rank), counted as 0 when the target is not in the top K. Equal scores are ordered by the item's index in the catalogue table, so a ranking is the same on every run. A list shorter than K, as a beam search can return, is scored as it is.

Two details of the harness that implement this (confirmed 2026-12-06 with the harness): items are numbered in the order of the SHA-256 of their `parent_asin`, not of the `parent_asin` itself, because ASINs were handed out roughly in the order products were listed (on Video_Games the rank correlation of ASIN order with an item's first interaction is 0.95), so their order would carry when an item appeared into every tie (8.3-e); and a rung marks an item it leaves out of its list with a score of -inf, so a target it leaves out is a miss at every K instead of taking a place after the list.

- **K = 10 and 50 (recommended):** the values in SpecGR's tables and in the dataset authors' evaluation configuration (`topk: [10, 50]`). M1 used 20; nothing of M1 is compared with these numbers.
- **Models are selected on validation NDCG@10 over all validation cases (recommended),** as in SpecGR (`val_metric: ndcg_10`) and the dataset authors' RecBole configuration. Rejected: validation Recall@50, the metric of the checkpoint floors (8.5), which the published numbers were not selected on.
- **Predictions are scored as the model ranks them; history items are not removed (recommended).** A user-item pair occurs once, so a history item is never the target, and a rule could drop history items from every list. RecBole's full ranking for sequential models does not (its loader passes no history to mask), and neither does SpecGR's evaluator, so the published numbers are without such a rule. Rejected for the reported tables: removing history items for every rung, which would lift all rungs a little and move them away from the published numbers.

**8.3-g Interactions with the same timestamp.** When a user has two interactions with one timestamp, the official order puts the first of them (in raw-file order) into the history of the second, although it did not happen before it.

- **(a) Keep the official cases, and count (recommended).** The cases whose history holds an item with the case's own timestamp are counted per category and period and reported once. If they are more than 1% of a category's validation or test cases, that category's final table is also reported with those history items removed. The threshold is set here, before counting.
- (b) Remove same-timestamp items from every history. Strict, but the cases then differ from the official files and from the published numbers.
- (c) Drop the affected cases. Changes the test set.

**8.3-h What popularity and co-visitation may count.**

- **(a) Training rows only (recommended).** Both are computed once from all training rows, those with an empty history included, so every rung knows the data of the training period and nothing later (8.3-c). Neither can recommend an unseen item.
- (b) Everything before each case's time. What a table refreshed every day would know; but these two rungs could then recommend new items while no fitted model is refreshed, and it needs statistics at every point in time for millions of cases.

This entry follows 8.3-c: with a refit there, the statistics are refreshed at the same cut-off.

**8.3-i Use of the test period.** The test period (rows from the second cut-off on) is never used for tuning, model selection or feature design. It is evaluated only:

1. for a reference-size configuration fixed in advance, to read the pipeline against a published number (8.5): SASRec with RecBole's default sizes at checkpoint 1, and a generative model with the sizes of SpecGR's TIGER at checkpoint 2;
2. for the final configuration of each rung, with all of its seeds together, after it is frozen on validation.

Ablations, error analysis and every other comparison use validation only. Each evaluation is appended to `results/m2/heldout_log.jsonl` (date, commit, configuration, result); the command needs an explicit flag and, as M1's does (4.5), refuses to evaluate a configuration a second time unless its earlier result is marked void (below).

The order within a checkpoint that has a floor (8.5):

1. The cases and their unseen share are counted and compared with SpecGR's Table A2. No prediction is involved.
2. The reference-size configuration is written down and committed before anything is evaluated on the test period.
3. The rung is tuned on validation, its errors are analysed there, and its final configuration is frozen. As a rough check before the last step, its validation numbers on seen cases are set against the published test numbers on seen cases. Validation is nearer to the training period, so a clear shortfall is examined before the test period is touched. This is a rule of thumb, not a criterion: no validation numbers are published.
4. As the last step, the reference-size configuration and the final configuration are evaluated on the test period, once each.

The floor binds the rung's final configuration. The reference-size run binds nothing: it shows where an untuned configuration lands in this pipeline, which helps to read a final result that is far from the published number in either direction.

When a final configuration misses its floor, the pipeline is examined with the checks of 8.3-a and on validation.

- If a fault is found, it is fixed; the test-period results obtained before the fix stay in the log marked as void; the rungs it affects are selected again on validation and evaluated once more; the log names the fault.
- If no fault is found, the miss is the result. It is reported with the reference-size run and the differences listed in 8.5, and the configuration is not tuned further against the test period: as in 4.5, a model changed after its test evaluation gets no second one.

The first of these two rules holds for a pipeline fault found in any other way too, for example in review, whether or not the rung has a floor (added 2026-12-06): the fault is fixed, the affected test-period results are marked void with the fault named, the affected rungs are selected again on validation, and each is evaluated once more at a commit after the fix. Co-visitation's first test-period result on Video_Games was voided this way.

Home_and_Kitchen has no published number and so no floor; only evaluations of kind 2 are made there.

Added (2026-12-07; 8.11-e, 8.11-f; amended 2026-12-09 with 8.11-n, after 8.11-j had given SASRec and the decoder a term of their own): on Home_and_Kitchen the final step makes four more reads, each once and logged like the others: the untrained text-neighbour list as a reference line, which has no setting; and each trained rung's final models without what their reported list adds to their scores (the content two-tower on content alone; SASRec without the window's term; the decoder without it, at the beam width of its reported list). As first written this said two more reads and named the first two.

**8.3-j Seeds, a development subsample, and noise.**

- Three seeds for every neural rung; mean and standard deviation over seeds. What a seed covers for the generative rung (the tokenizer's k-means as well as the decoder, or the decoder alone) is decided with the tokenizer (8.7).
- Home_and_Kitchen has 3.3M validation rows. Quick development runs may use a fixed tenth of its validation cases, chosen by a hash of the user id; numbers from it are never reported (as in 4.2-b). Video_Games' validation cases are always used whole.
- Video_Games is small. With 41.5K test cases, a Recall@50 of 0.05 has a binomial standard error of about 0.001, 2% of its value, before allowing for the correlation between one user's cases and for the difference between seeds. Differences of a few percent between rungs on Video_Games are not findings, and the published numbers there come without a spread.

### 8.4 The ladder (decided 2026-12-06)

| Rung | Fitted on | An item is | Can it rank an unseen item? |
|---|---|---|---|
| Popularity | training rows | a count | no |
| Co-visitation | training rows | pair counts | no |
| SASRec, cross-entropy | training rows | an id embedding | no: the embedding of an item without training rows is never trained |
| Two-tower with a content tower | training rows | a vector computed from its text | yes |
| Semantic-ID generative retriever | training rows | a tuple of codes computed from its text | only where decoding reaches the codes of an unseen item (8.5) |

There is no re-ranking rung. M1's GBDT re-ranker sits after retrieval, and M2 compares retrievers.

On Home_and_Kitchen the content two-tower's score adds a term from the popularity rung's counts, and its list on content alone is reported next to it (8.11-e, decided 2026-12-07). Whether it ranks an unseen item is then read from that second list.

The rungs of checkpoint 1, as defaults. They are tuned on validation, and any of them can change without touching the protocol:

- **Popularity:** the most frequent items among the training rows of the last N days before the first cut-off; N is chosen on validation among 30, 90, 365 and the whole period.
- **Co-visitation:** one matrix. For items i and j at most w positions apart in a user's training sequence, with j after i, the pair (i, j) gets a weight that falls with the distance. A case's score for j is the sum of the weights from its history items, the recent ones counting more. The window w, the two decays and the number of neighbours kept per item are chosen on validation. M1's three matrices (5.1: clicks, carts and orders within 24 hours or 14 days) are specific to OTTO's event types and session times and are not reused.
- **SASRec:** a Transformer over the id embeddings of the history's items, trained on the training examples with cross-entropy over all items that have a training row. First with RecBole 1.2.1's default sizes (`SASRec.yaml`: 2 layers, 2 heads, hidden size 64, inner size 256, dropout 0.5) and Adam at 0.001, then tuned on validation over width, depth, dropout, learning rate and weight decay. Its loss at Home_and_Kitchen's size is a later choice (8.7).

These three rungs have nothing for a history item without training rows and skip it, after the history is cut (8.3-b).

**8.4-a When a rung has nothing to rank by (decided 2026-12-06: option b).** After the cut, 646 of Video_Games' 33,094 validation cases (2.0%) hold only history items without a training row, and 7,689 (23.2%) hold at least one; of its 41,465 test cases, 6,789 (16.4%) and 25,768 (62.1%) (counts without any prediction, 8.3-i step 1, by `gvcr.m2.harness.case_counts`). For the first kind SASRec has no input left and co-visitation no neighbours to add up. Co-visitation also reaches fewer than K items for some other cases, whose history items have few neighbours. Popularity is unaffected. What the two rungs rank then:

- (a) What the rung computes from nothing. Co-visitation scores the remaining items 0, so the rest of its list follows the item index; SASRec reads a single padding item, an input it never saw in training. Nothing outside the rung is used, but both rules are arbitrary, and the second depends on untrained behaviour.
- **(b) The popularity rung's list (recommended).** Co-visitation continues every list with popularity, as configured for that rung, after its items with a positive score; SASRec ranks by popularity a case none of whose history items has a training row. A deployed id-based retriever falls back the same way, and the two rungs are then not penalised against each other for an arbitrary rule. The rungs' numbers include popularity's on these cases; the error analysis on validation shows them apart (8.3-e: whether the history holds unseen items).
- (c) Every item scored equal, so the list follows the item index: neutral, and in effect a miss on every such case.

None of the three uses whether a target is new (8.3-e): the rule depends only on the case's history, which the rung sees.

### 8.5 Published numbers and how the planned methods differ

SpecGR (arXiv 2410.02939 v2) evaluates on this split, on Video_Games, Office_Products and Cell_Phones_and_Accessories. Its Video_Games numbers on the test period, single numbers without a spread (Tables 1 and 2; "seen" is its "in-sample"):

| Model | R@10 | N@10 | R@50 | N@50 | R@50, seen (39.7%) | N@50, seen | R@50, unseen (60.3%) | N@50, unseen |
|---|---|---|---|---|---|---|---|---|
| SASRec (ID) | .0186 | .0093 | .0477 | .0162 | not given | not given | not given | not given |
| UniSRec | .0225 | .0115 | .0621 | .0200 | .1386 | .0461 | .0118 | .0029 |
| Recformer | .0243 | .0111 | .0740 | .0218 | .1082 | .0333 | .0514 | .0142 |
| TIGER | .0222 | .0114 | .0584 | .0193 | .1472 | .0486 | none | none |
| TIGER with its prefix rule | .0226 | .0115 | .0611 | .0198 | .1447 | .0482 | .0061 | .0011 |
| LIGER | .0139 | .0068 | .0635 | .0172 | .0438 | .0160 | .0765 | .0179 |
| SpecGR with an auxiliary drafter | .0254 | .0128 | .0778 | .0239 | .1485 | .0457 | .0312 | .0096 |
| A list of unseen items drawn at random (computed here, 8.3-d) | .0023 | .0010 | .0114 | .0030 | 0 | 0 | .0190 | .0049 |

Its Table A2 for Video_Games: 25.6K items, 10.3% of them without a training row; 645.3K training examples, 33.1K validation cases (27.9% with an unseen target) and 41.5K test cases (60.3%). A tenth of the items draws three fifths of the test cases: the test period is mostly about products that appeared after the training cut-off.

TIGER's number over all cases is its number on seen cases times their share (.1472 × 0.397 = .0584): it finds no unseen target. With TIGER's prefix rule it finds .0061 of them at K = 50. The rule appends unseen items whose first three codes match a generated candidate's, up to a share of the list that is tuned per dataset. On unseen cases TIGER with that rule and UniSRec are below the random line of the last row; Recformer, LIGER and SpecGR are above it.

How SpecGR's numbers were made, from its repository, and from the paper where the repository does not say:

- **Protocol.** Trained on training rows only; selected on validation NDCG@10; rows with an empty history dropped; histories cut to the last 20 items; K = 10 and 50; no history items removed. The paper names one seed (42), for the training of its own model, and does not say how many runs are behind a baseline's row.
- **Item text.** Title, features, categories and description, cleaned to ASCII and encoded with sentence-t5-base (768 dimensions).
- **Tokenizer.** An RQ-VAE with 3 levels of 256 codes (144 for Video_Games) and an encoder of 2048, 1024, 512, 256 and 128 units, trained on the items with a training row for 10,000 epochs (Adagrad at 0.001, β = 0.25), then applied to all items. A fourth code numbers the items that share the first three, in item order; items are ordered by first interaction, so unseen items get the higher numbers.
- **TIGER.** A T5 encoder-decoder from a library: 4 + 4 layers, 4 heads, width 64 for Video_Games (128 for the other two categories), feed-forward 1,024, dropout 0.1. One input-output pair per training example: the codes of up to 20 history items in, the target's 4 codes out. AdamW at 0.001 with a cosine schedule, 10,000 warm-up steps, weight decay 0.05, 200,000 steps of 256 examples, about 79 passes over the 645.3K examples. These are the values of `configs/base.yaml` and `configs/Video_Games.yaml`; that this file produced the published Video_Games row is an inference. The paper's Table 2 gives TIGER 13.26M parameters, and a model of these sizes has about 1.9M, so that count at least belongs to a larger configuration.
- **Decoding.** Beam search with 50 beams, not constrained to valid codes; a beam that is no item's code is a miss.
- **SASRec.** Run in RecBole with, in the paper's words, thorough hyperparameter tuning; its configuration is not in the repository.
- **UniSRec.** By the paper, run in RecBole like the other baselines, with a configuration that is not published. The repository holds a UniSRec of its own, the drafter of SpecGR's auxiliary variant (`configs/base.yaml`: cross-entropy over the candidate items, 2 layers, hidden size 300 over the frozen text embeddings); in that script the test candidates are the items first seen before the test period, which puts targets first seen in the test period out of reach.

How the planned rungs differ from those:

| | SpecGR | Planned here |
|---|---|---|
| SASRec | RecBole, configuration unknown | written in this repository; default sizes, then tuned on validation; unseen items ranked last and skipped in histories; a history left empty is ranked by popularity (8.4-a) |
| Generative retriever: text encoder | sentence-t5-base | sentence-t5-base over SpecGR's item text (8.8-a) |
| Tokenizer | RQ-VAE, 3 levels of 256 (144) codes and a collision code numbered by first interaction | residual k-means, 3 levels of 144 codes, a collision code numbered by the item hash in two passes (8.8-b). Codebooks of 64 and 256 were planned for validation and were not tried (8.8-h, stage d; corrected 2026-12-07: this cell said they were); an RQ-VAE is checkpoint 4's ablation |
| Model | a library's T5 encoder-decoder, 4 + 4 layers, width 64 | an encoder-decoder of standard pre-LayerNorm Transformer layers written in this repository, SpecGR's sizes for the reference run, tuned on validation; kept at the best validation NDCG@10 (8.8-d) |
| Decoding | 50 beams, unconstrained, no KV cache | 50 beams constrained by a trie to the catalogue of 8.3-d, with a KV cache; nothing done for unseen items (8.8-e) |
| Runs behind a number | not stated | 3 seeds, mean and spread |
| Two-tower with a content tower (nearest published model: UniSRec) | a SASRec-style encoder over frozen text embeddings, cross-entropy over the candidate items | M1's GRU query tower and frozen objective (6.1, 6.2) with an MLP item tower over frozen sentence-t5 vectors (8.8-f) |

The two checkpoint floors compare like with like and are floors, not bands. Each binds its rung's final configuration (8.3-i):

- **Checkpoint 1.** After the test cases match Table A2, SASRec's Recall@50 and NDCG@50 over all test cases are no more than 10% below .0477 and .0162, that is at least .0429 and .0146. The published configuration is unknown and cannot be reproduced, so meeting the floor says that this pipeline reaches the published level, not that a method was reproduced, and the tuned rung may land above it. The reference-size run is SASRec with RecBole's default sizes.
- **Checkpoint 2.** On seen test cases, the generative retriever's Recall@50 and NDCG@50 are no more than 10% below TIGER's .1472 and .0486, that is at least .1325 and .0437. Seen cases, because the published TIGER finds nothing else; a model with constrained decoding may also find unseen targets, which would lift its number over all cases above .0584 for a reason that is not a fault. The reference-size run has the sizes of SpecGR's TIGER (sentence-t5-base, three codes of 144 and a collision code, width 64, 50 beams) with this repository's tokenizer, decoder and constrained decoding, so it is not a reproduction of SpecGR's run either.

A result more than 10% above a published number is reported together with the differences in the table above that could explain it.

Expectations. Each is a guess, with its evidence, and none has been tested here:

- Tuned SASRec on seen cases: a Recall@50 between .12 and .15. The published .0477 over all cases is .120 on seen cases if it finds no unseen target (.0477 / 0.397), and an id model cannot find one; TIGER and UniSRec reach .147 and .139 there; on other Amazon data a tuned SASRec is level with TIGER or well above it (below).
- The generative retriever on unseen cases: below the random line of .019, from constrained decoding alone. TIGER with its prefix rule finds .0061 of them, and SpecGR's own finding is that a generative model mostly produces the items it was trained on. A trie that holds the unseen items' codes makes them reachable, but nothing in training raises their probability.
- The content two-tower on unseen cases: above the generative retriever. Of the two text-based dense models in the table, one finds .0118 of them and the other .0514; only the second is above the random line. On Home_and_Kitchen this expectation is about the tower's list on content alone (8.11-e, 2026-12-07).

Other published points, as context and not as targets:

- No result on this split was found for Home_and_Kitchen (763.6K items). It is 2.9 times the largest Amazon catalogue found with TIGER next to a tuned SASRec (267,275 items, below), and 1.5 times the largest found with a TIGER-style model at all (495,063 items: arXiv 2610.32980 runs its own decoder-only models on Books of this dataset, with no SASRec next to them).
- Tuned SASRec against TIGER on categories of this dataset, under other splits:
  - arXiv 2508.14910, Table 11: ten categories of 77,551 to 267,275 items, 5-core, leave-last-out. Its SASRec++ is above TIGER on all ten in Recall@10, for example 3.53% against 1.13% on Automotive, the largest, and 3.84% against 1.63% on Beauty_and_Personal_Care. For its large datasets SASRec++ is trained with a sampled loss.
  - arXiv 2610.32980, Table 3: Beauty_and_Personal_Care (207,649 items), a global temporal split with each user's last interaction of a period as the target and the training catalogue as candidates, 3 seeds. TIGER and a SASRec trained with full cross-entropy are level: NDCG@10 .0110 against .0104, Recall@100 .0804 against .0787.
  - The two disagree on the same category. Which model is ahead there depends on the split and on how each was tuned.
- On Amazon 2014 Beauty, a SASRec trained with cross-entropy over the full catalogue reaches a Recall@10 of .0875 to .0937 in the released pipelines of six semantic-ID papers, against .0648 for TIGER's own number (arXiv 2611.40864, Table 1). arXiv 2508.14910 (Table 2) has 5.48% with binary cross-entropy and 8.70% with full cross-entropy on the same data.

### 8.6 Cost comparisons

One rule, fixed: latency, throughput and cost per request of the generative retriever and of the classical side are measured on the same hardware in the same campaign. M1's recorded numbers (OTTO's two-tower in a C++ service on a c7i.2xlarge, 6.4; the stream on an m7i.2xlarge, 6.5) are not the classical side of any M2 comparison: another dataset, catalogue, model and machine.

Checkpoint 4 measures decoding before and after its profiled optimisation (KV cache, batched beams), with identical outputs, and decoding against two-tower + ANN retrieval for the same cases. Cost per request is computed from the measured throughput and the hourly price of the hardware, with the price and the date it was read. The hardware, the batch sizes, whether the classical side is an ANN index on the CPU, exact scoring on the GPU, or both, and whether load is offered open-loop as in 6.4 are laid out before checkpoint 4 (8.7).

Published reference points. A 4.59M-parameter TIGER on one RTX A6000, in batches of 32 with 50 beams and catalogues of about 25K items, runs at 320 samples/s end to end over a test split, and at 424 with a KV cache; decoding alone, the KV-cache variant reaches 808 samples/s (arXiv 2605.12617, Tables 3 and 11 and Appendix C.3). On one H100, in batches of 128 with 100 beams and 207,649 items, TIGER with a KV cache decodes 521 users/s against 65,922 users/s for SASRec's exact scoring of its whole catalogue (arXiv 2610.32980, Table 3). Neither is a comparison with an ANN index.

### 8.7 Choices laid out later

Each before the checkpoint that needs it, with options, trade-offs and a recommendation:

- **Checkpoint 2** (laid out in 8.8 on 2026-12-06). The text encoder and the item text it reads, including whether the encoder was itself trained on this dataset or on text from after the cut-offs. The tokenizer's levels and codebook sizes, how colliding items are told apart, and how codes are assigned so that validation never depends on test-period items. What a seed covers. The decoder's architecture and size, and its training examples. The beam size, the trie, and what, if anything, is done for unseen items inside the scope of 8.1 and the rule of 8.3-e. The content tower, with the parts of M1's two-tower (6.1, 6.2) it rests on.
- **Checkpoint 3.** The history cap on Home_and_Kitchen, with the cut cases counted (8.3-b). SASRec's loss at 763.6K items (full softmax or sampled). How the 3.3M validation and 3.6M test rows are decoded at a cost the checkpoint can bear. How much is tuned again on Home_and_Kitchen.
- **Checkpoint 4** (laid out in 8.12 on 2026-12-09). The hardware and protocol of 8.6. The profiled optimisation. The RQ-VAE ablation. Where the images of the image ablation come from.
- **Checkpoint 5** (dropped on 2026-12-10 with the LLM arm, 8.1; not laid out). The LLM, how histories and semantic IDs are written into its input and output, and its LoRA settings.

### 8.8 Checkpoint 2: the generative retriever and the content tower (decided 2026-12-06: every recommendation)

Checkpoint 2 builds, on Video_Games, the text embeddings, the semantic tokenizer, the decoder with constrained beam search and a KV cache, and the content two-tower; its floor is in 8.5 (seen test cases: Recall@50 at least .1325, NDCG@50 at least .0437). Each entry below gives the options, their trade-offs and a recommendation, marked in bold; every recommendation was taken, and the other options are the rejected ones.

Read for this section on 2026-12-06: `configs/base.yaml`, `configs/Video_Games.yaml`, `models/genrec/TIGER/model.py`, `models/genrec/TIGER/tokenizer.py`, `models/genrec/genrec.py` and `dataset/process_datasets.py` of Jamesding000/SpecGR at `f0ded88` (no licence: read, not copied); the Sentence-T5 paper (arXiv 2108.08877, v1 of 19 August 2021, v3) and the files of `sentence-transformers/sentence-t5-base` at Hugging Face commit `fc5d462`; the dataset paper's first version (arXiv 2403.03952 v1, section 3.1) for the BLaIR encoder; and M1's two-tower (6.1, 6.2).

**What SpecGR's TIGER does, from its code.** Item text is the title, features, categories and description in that order, lists joined by commas and closed by a full stop, HTML tags and non-ASCII characters removed, encoded by sentence-t5-base (`process_datasets.py`). The tokenizer is fitted on the items with a training row and applied to all; a fourth code counts the items that share the first three, in item order, which in SpecGR is the order of first interaction (`tokenizer.py`). Each of the four code positions has its own block of the vocabulary. The input is a start token, the four codes of each of the last 20 history items and an end token, 82 positions, with no user token; the output is the target's four codes and an end token. The model is the transformers library's T5 encoder-decoder with 4 + 4 layers, width 64, 4 heads of 64 (so its attention is 256 wide), feed-forward 1,024, ReLU and dropout 0.1 (`model.py`, `configs/`). Decoding is a beam search with as many beams as list places (50), over the whole vocabulary, without a KV cache: the decoder runs over the whole prefix at every step, and a beam that is no item's code is a miss (`genrec.py`).

**8.8-a The text encoder and the item text.**

- **(a) sentence-t5-base over SpecGR's item text (recommended).** The encoder behind the published numbers, so the reference-size run and the floor compare like with like. A T5 encoder fine-tuned on 2 billion question-answer pairs "collected from web forums" and then on 275K NLI pairs (arXiv 2108.08877, section 4.1); the paper names no product or review data, and none of its training text can be later than its first version, 19 August 2021, eight days into the validation period and eleven months before the test period. 768 dimensions, unit length, inputs cut at 256 tokens (`max_seq_length`). Apache-2.0. About 224 MB to download, which needs the owner's go-ahead.
- (b) blair-roberta-base, the dataset authors' encoder: trained contrastively on pairs of a review and its item's metadata from this dataset, using only reviews before the first cut-off (arXiv 2403.03952 v1, 3.1). In-domain and free of later reviews, but what it learned from review text enters every item's vector, and review text is out of scope as a model input (8.1); it is not SpecGR's encoder.
- (c) A recent general-purpose encoder (for example bge-base-en-v1.5 or e5-base-v2): stronger on general benchmarks, but trained on web text collected after both cut-offs, which can hold the product pages and reviews of the evaluation periods; not SpecGR's encoder.

Under every option the text itself is the metadata crawl of September 2023 (8.2). On Video_Games 25,611 of 25,612 items have a title and 18,796 a description; of the 2,636 items without a training row, 720 have a description (`results/m2/dataset/Video_Games.json`).

**8.8-b The tokenizer.** Residual k-means (8.1), fitted on the vectors of the 22,976 items with a training row and then applied level by level to every item (8.3-c).

- Levels and codebook sizes: **(a) 3 levels of 144 codes, SpecGR's sizes for Video_Games, for the reference-size run (recommended); 64 and 256 are tried on validation once the decoder is tuned, if the budget allows**; (b) 3 levels of 256, SpecGR's size for its other categories.
- Colliding items: **(a) a fourth code that numbers the items sharing the first three (recommended)**, as SpecGR, but in the order of the item index (a hash, 8.3-f) and in two passes: first the items of the validation catalogue, then the items first seen in the test period, so that no code of a validation item depends on which items appear in the test period (8.3-d), and no code of the validation catalogue carries when its item appeared (8.3-e). An item first seen in the test period always takes the last collision codes of its group, which training targets have less often than the first ones, so the generative rung's numbers on unseen test targets include that effect, which 8.3-d makes unavoidable (noted 2026-12-07); (b) moving a colliding item to the nearest free cell of the last level: no fourth token, but an item's code then depends on which other items exist; (c) a fourth k-means level: does not make the codes unique.
- The fraction of colliding items and the size of the largest collision group are counted and reported with the tokenizer.

**8.8-c What a seed covers.** **(a) The tokenizer's k-means and the decoder (recommended)**: the spread over seeds then includes the variance of the codes, which belongs to the method, and every configuration trained with a seed uses that seed's tokenizer. (b) The decoder only, with one tokenizer for all seeds: a smaller spread that leaves out the codes' variance.

**8.8-d The decoder.** Written in this repository (CLAUDE.md, M2 rules).

- Architecture: **(a) encoder-decoder, as TIGER and SpecGR (recommended)**: a bidirectional encoder reads the history's codes and a decoder emits the target's codes through cross-attention; its KV cache holds each beam's self-attention keys and values, and the cross-attention keys and values are computed once per case and shared by its beams. (b) Decoder-only, one causal stack over the history's codes followed by the target's, as the TIGER-style models of arXiv 2610.32980: one cache, the prefix computed once per case, but not the model the floor comes from.
- Layers: **(a) a standard Transformer layer (recommended)**: pre-LayerNorm, learned absolute positions plus a learned embedding of each token's code position, ReLU feed-forward, dropout. Its layers can be tested against `torch.nn.TransformerEncoderLayer` and `TransformerDecoderLayer` given the same weights, as the checkpoint asks, and cached decoding against uncached. (b) T5's layer, as SpecGR's: RMS normalisation, relative position buckets, no biases; closer to SpecGR, but testable only against the transformers library, a further dependency.
- Size: the reference size is SpecGR's for Video_Games (4 + 4 layers, width 64, 4 heads of 64, feed-forward 1,024, dropout 0.1; about 1.9M parameters, 8.5). Tuned on validation in stages, as SASRec: width (64, 128, 256), depth (2, 4, 6), dropout, learning rate, weight decay.
- Examples and loss: one example per training example, the input and output as SpecGR's (above), cross-entropy over the output's codes with teacher forcing. Unlike SASRec the decoder reads history items without a training row too: every item has codes from its text.
- Training: **(a) SpecGR's optimiser (AdamW at 0.001, a cosine schedule with 10,000 warm-up steps, weight decay 0.05, batches of 256) for at most its 200,000 steps, with constrained beam search on validation every 10,000 steps; the step with the best validation NDCG@10 is kept, and training stops after 5 evaluations without a better one (recommended)**; (b) a fixed 200,000 steps, as SpecGR.

**8.8-e Decoding.**

- Beams: **(a) 50, SpecGR's, one per list place (recommended)**; more beams cost decoding time in proportion.
- Constraint: a trie over the period's catalogue (decided in 8.5): the 24,070 items of the validation catalogue for validation cases, all 25,612 for test cases (8.3-d). Every beam ends in an item, where SpecGR's unconstrained beams can end in no item.
- KV cache: written here and batched over cases and beams; its profiled optimisation is checkpoint 4's (8.6).
- Unseen items: **(a) nothing beyond the trie (recommended)**: their codes are in it and they compete on the model's probabilities. 8.3-e rules out the alternatives: TIGER's prefix rule, which caps the share of unseen items in a list, and beams reserved for unseen items.
- The list goes to the harness as the 50 items in the order of their beam scores, every other item at -inf (8.3-f). No change to the harness is needed.
- Expectation, a guess (8.5): on unseen cases below the random line (.019 on the test period).

**8.8-f The content tower.** On M1's two-tower (6.1, 6.2; CLAUDE.md, M2 rules), with the items represented by their text.

- Item tower: **(a) an MLP over the frozen sentence-t5 vector, the same input for every item (recommended)**: it reaches unseen items, and nothing on the item side tells a new item from an old one (8.3-e). (b) The text plus an id embedding for items with a training row: stronger on seen items, but the missing id part marks an item as new, which 8.3-e rules out. (c) Fine-tuning the text encoder: beyond this checkpoint's budget.
- Query tower: **(a) M1's one-layer GRU over the item-tower vectors of the history (recommended)**: M1's two-tower is the base; (b) a SASRec-style Transformer over them, as UniSRec: possibly stronger, but a second new part.
- Objective: M1's frozen configuration (6.1-d, 6.1-f): sampled softmax over cosine scores at temperature 0.05; in-batch negatives with logQ from training-row frequencies, the same user's other targets in the batch left out by occurrence; uniform negatives drawn from the items with a training row (8.3-c). On Video_Games M1's 32,768 uniform draws would exceed those 22,976 items, so every such item is taken once instead (a full softmax over them), not drawn with repetition.
- Variant of the objective (decided 2026-12-06): the full softmax alone (`in_batch = false`). Under the full softmax above, every in-batch candidate is also among the items taken once, so it counts twice in the softmax's denominator, once with its logQ correction, and the in-batch part adds nothing the full softmax lacks. The variant drops it: plain cross-entropy over the items with a training row, as SASRec's (8.4), with no logQ and no own-user rule (a user's other targets are ordinary negatives). Both objectives run with the same settings and seeds and are compared on validation NDCG@10. Outcome (3 seeds each): M1's objective .0201 ± .0006, the full softmax alone .0191 ± .0002; M1's objective is kept. Its tuning then varies one setting at a time from it, with 3 seeds each, because its spread over seeds is .0006: the temperature (0.03, 0.1), the learning rate (0.0003, 0.003), batches of 1,024, and the sizes (output 256 with a GRU of 512; output 64 with a GRU of 128) (`[content_tuning] b`). Outcome: temperature 0.1 is best (.0209 ± .0005), then batches of 1,024 (.0204 ± .0008); the others lie between .0193 and .0198. The best temperature being the largest tried, stage c tries 0.15 and 0.2, and 0.1 with batches of 1,024, 3 seeds each (`[content_tuning] c`); the final configuration is the best mean of three seeds. Outcome of stage c: temperature 0.15 .0178 ± .0006, 0.2 .0139 ± .0001, 0.1 with batches of 1,024 .0208 ± .0005. Frozen (2026-12-06): temperature 0.1 (`[content]`, configuration `bad7ade348`), .0209 ± .0005.
- Scoring: exact cosine against every item of the period's catalogue (ANN search is checkpoint 4's comparison).
- Training settings (set when the runs were added, not laid out above): M1's sizes (output 128, a GRU of 256), Adam at 0.001 and its number of positions per batch (6.2: about 5,200; here batches of 5,120 examples); an item tower of one hidden layer of 512; an evaluation on validation after every pass over the training examples, the pass with the best NDCG@10 kept, a stop after 5 passes without a better one or after 100 (`[content]` in `configs/m2.toml`).
- Expectation, a guess (8.5): above the generative retriever on unseen cases.

**8.8-g The reference-size run, the order of work, and the cost.**

- The reference-size configuration of 8.3-i (kind 1), written into `configs/m2.toml` and committed before anything is evaluated on the test period: sentence-t5-base over SpecGR's item text; residual k-means with 3 levels of 144 and the collision code; the encoder-decoder at SpecGR's Video_Games sizes and optimiser; 50 beams constrained by the trie; 3 seeds.
- Order: embeddings; tokenizer, with its collisions counted; the decoder with its tests; beam search with the trie and the KV cache, tested cached against uncached; a timing run; the reference-size runs; tuning on validation; the content tower; error analysis on validation (8.3-e); freezing; then, as the last step and on the owner's go-ahead, the test period: the reference-size and the final generative configuration and the final content tower, once each.
- Cost, a guess until the timing run: a decoder run of up to 200,000 steps with an evaluation every 10,000 is estimated at 40 to 60 minutes on one L4 (about $0.6 to $0.9); 3 reference seeds, about 15 tuning runs, 3 final seeds and about 10 content-tower runs come to $20 to $25 of the checkpoint's $60. The embeddings take minutes on one GPU or on the laptop's CPU.

**8.8-h Tuning the decoder (decided 2026-12-06, after the reference-size runs).** This revises the order of 8.8-d's tuning stages and adds a probe of the batch size.

What the reference-size runs show (`results/m2/valid/genret-ed41d308a5-seed*.json`, three seeds on an H100):

- Validation NDCG@10 rises while the cosine schedule lowers the learning rate, and is flat over the last 20,000 to 30,000 steps (seed 0: .01998, .01995 and .01998 at steps 180,000, 190,000 and 200,000). A best step near the end of the schedule is what the schedule produces; it is not evidence that more steps would help.
- After about 79 passes over the training examples, validation NDCG@10 has not turned down: no sign of overfitting at width 64, so the model's size is the first thing to vary.
- A step takes about as long on an H100, an H200 and a B200 (66 to 73 s for 4,000 steps with TF32, `results/m2/valid/genret-75d268a7c2-seed*.json`), although their matrix throughput differs by about a factor of two: the step time is set by fixed costs per step, not by the GPU's arithmetic. A wider model or a larger batch should add little time per step.
- An estimate, not a measurement: on seen cases SASRec's test numbers are 0.958 to 0.975 of its validation numbers (both of its configurations). If the generative retriever shifts the same way, its reference size lands at a Recall@50 of .131 to .132 and an NDCG@50 of .0438 to .0443 on seen test cases, at or just under the floor (.1325 and .0437).

Rejected: training longer (400,000 steps) as the first change. The curves above do not support it, it doubles the time of every run, and 8.8-d caps training at 200,000 steps. It is considered again only if the final configuration's validation NDCG@10 still rises over the last 20,000 steps of its schedule. Noted 2026-12-07: under a cosine decay to zero the last evaluations are nearly flat whatever the model could still learn, so this rule can hardly fire; a longer schedule was never run on Video_Games.

Stages, each with seed 0, the variants of a stage in parallel, every variant on top of `[genret_reference]` (`[genret_tuning]` in `configs/m2.toml`):

- **a.** Width 128 and 256, batches of 256. A batch probe at width 64: batches of 1,024, learning rate 0.002, 2,500 warm-up steps, 50,000 steps and an evaluation every 2,500 steps, so that the examples seen, the warm-up and the evaluations match the reference size. The learning rate follows the square root of the batch ratio, a common rule for Adam; whether it holds here is what the probe tests. AdamW's total weight decay over a run follows the sum of its learning rates, which the probe halves; stage c varies the weight decay. Rule, fixed before the run: the later stages use the probe's batch settings if its validation NDCG@10 is at least .0192 (the reference size's seed 0, .0200, less .0008, twice the spread over seeds); otherwise they keep batches of 256.
- **b.** Depth 2 and 6, at stage a's better width. As run (decided after stage a): width 128 at depths 4, 2 and 6 with the probe's batch settings, depth 4 being the base at those settings, and width 256 with dropout 0.2, because width 256 overfitted in stage a (best at step 130,000, then lower while its training loss kept falling).
- **c.** Dropout (0 and 0.2), learning rate (half and twice) and weight decay (0 and 0.1), one at a time from stage b's best, in parallel; then the best value of each together, in one run.
- **d.** Codebooks of 64 and 256 codes (8.8-b), if the error analysis of the reference size shows that a large share of the missed seen cases already have a list item with the target's first three codes, that is, that the misses happen at the collision code.
- **Final.** The best configuration with seeds 0, 1 and 2; the error analysis by slices; then freezing (8.8-g).

Outcome of stages a and b (decided 2026-12-06, after stage b; `results/m2/valid/genret-*-seed0.json`, `results/m2/slices/`). Stage a: width 128 .0224, width 256 .0217 (overfitted: best at step 130,000, then lower while its training loss kept falling), the probe .0207, which met its rule. Stage b: width 128 at depth 4 .0220, at depth 2 .0215, at depth 6 .0218 (best at step 30,000, stopped by patience), width 256 with dropout 0.2 .0223. These five lie within .0008 of each other, the spread below which two single-seed runs are not ranked, and the error analysis of width 128 and of width 256 shows the misses of the reference size unchanged: 48% to 49% of the missed seen cases have no listed item with the target's first code, and 4.5% to 4.8% miss at the collision code. Several changes in a row that do not move the metric end the tuning in favour of the error analysis, so:

- Stage c is not run. Rejected: running it as planned, seven more runs for differences that stage b suggests lie within the spread over seeds; regularisation brought width 256 level with width 128, not above it.
- Stage d is not run: its condition is not met (4.5% to 4.8% of the missed seen cases at the collision code).
- The final configuration is chosen between width 128 at depth 4 and width 256 with dropout 0.2, both with the probe's batch settings (`[genret_tuning] finalists`), by the mean validation NDCG@10 over seeds 0, 1 and 2. If the two lie within .0008, width 128 is chosen: it has half the parameters and is cheaper to decode (8.6).

Frozen (2026-12-06): width 128 at depth 4 with the probe's batch settings (`[genret]`, configuration `1464a50bb2`). Mean validation NDCG@10 over seeds 0 to 2: .0213 ± .0007, against .0216 ± .0007 for width 256 with dropout 0.2; on seen cases Recall@50 .1461 ± .0019 and NDCG@50 .0489 ± .0010, against .1444 ± .0031 and .0487 ± .0013.

Noise. The three reference seeds spread by .0004 (standard deviation) in validation NDCG@10. A difference under .0008 between two single-seed runs is not taken as a ranking: the close candidates get seeds 1 and 2 before one is chosen.

Cost. 8.8-g's guess assumed an L4. On the H100 a reference-size run takes 53 to 58 minutes, at about $4.5 an hour.

**8.8-i The vocabulary fault and the redo of the tuning (decided 2026-12-06).** Found by the review of the frozen code, before any test-period result of the generative retriever was written:

- The decoder sized its collision position by the largest collision code of every item, so by items first seen in the test period too, which are numbered after the validation catalogue (8.8-b): 55, 81 and 61 codes for seeds 0, 1 and 2, where the validation catalogue needs 33, 63 and 56. The embedding table is built first, so the size changed every later initial weight, and with it every generative model, its validation numbers and the selection made on them; the extra codes, never targets, added unused logits to every position's softmax. What reached the models is one integer per seed, nothing about which item a case's target is: its effect is that of another seed, but 8.3-d rules any such dependence out. Fixed: the collision position has a fixed number of codes, `collision_codes = 144`, the codebook's size, and one reserved code, so that the model's shape depends on the configuration only. Every item of the validation catalogue must fit (it needs at most 63 codes here); at test time an item whose collision code lies beyond reads as the reserved code in a history and cannot be listed (8.3-d), and the test record counts such items. A first fix sized the position by the codes the validation catalogue needs; that still tied the shape to items first seen in the validation period (for seed 1, 64 codes, against 50 if only the items with a training row were numbered), and was replaced before any run.
- In the same change: the end token of a history shorter than the cap had code position 0's level embedding instead of its own; the beam search reordered its caches after the last position; and the test step decoded 4,096 cases at once, which filled the laptop's memory. The test step now decodes the section's `eval_chunk` at a time and skips a configuration already evaluated in the same role at the same commit, so that a run stopped between the reference size and the final configuration can be completed; any other earlier evaluation is refused. Records made before the test period counted the tokenizer's statistics (largest group, largest collision code) over every item; they now count the validation catalogue only.
- The content two-tower normalised each item's add-one share for logQ over every item of the table, items first seen in the validation and test periods included; the shares now sum to one over the items with a training row (`logq_items = "trained"`). The shift was about 0.004 nats on every in-batch logit. Its test-period evaluation, made before the review reported, is voided for this fault (8.3-i); the decision to void it was taken before its numbers were read (they were displayed afterwards, when the log was listed to void it). Content checkpoints now keep the digest of the text vectors they were trained on, and loading or resuming with other vectors is refused.
- The text encoder pads a batch to its longest text, which moves a vector in its last float32 digits: with every item encoded in one call, about 80 vectors of the validation catalogue differed, by up to 1e-7, with and without the items first seen in the test period (no semantic ID changed). Each first period's items are now encoded in calls of their own, and the vectors were computed again.
- Accepted, not changed: the collision numbering of 8.8-b numbers the items with a training row and the items first seen in the validation period together, in the order of the item index, so about 3.5% of the training items get a collision code that depends on which items appear in the validation period. 8.8-b chose this so that no code tells a new item from an old one (8.3-e); numbering the items with a training row first would. The dependence is on the validation period only, never the test period, and its effect is that of another seed.

Decided: the tuning of both rungs is run again with the fixed code, by the same stages and rules (8.8-f, 8.8-h): the generative retriever's reference size, stages a and b and the finalists; the content two-tower's stages a, b and c. Both are then frozen again, and only then is the test period evaluated. The outcomes and freezing recorded in 8.8-f and 8.8-h come from the first tuning; they stay as its record, with its results in `results/m2/valid/` under their configuration hashes (without the new keys), and are superseded by the redo. The redo's outcomes, stage by stage (3 seeds each, validation NDCG@10): the content two-tower's stage a again kept M1's objective (.0198 ± .0006 against .0192 ± .0014 for the full softmax alone); its stage b ranked batches of 1,024 first (.0209 ± .0006), temperature 0.1 and an output of 256 second (.0204 ± .0006 and .0204 ± .0007), where the first tuning had temperature 0.1 first. Stage c therefore follows the same rule as the first tuning's, on the new ranking: beyond the best change (batches of 512 and 256), and the best change with each of the two tied second. In stage c, batches of 512 (.0198 ± .0003) and 256 (.0192 ± .0006) and both combinations (.0207 ± .0003 with temperature 0.1, .0200 ± .0006 with an output of 256) stayed below batches of 1,024 alone, the best mean of the redo. The generative retriever's redo, seed 0 unless stated: the reference size .0197 ± .0005 (three seeds, as in the first tuning); stage a, width 128 .0233, width 256 .0218 (overfitted again: best at step 110,000, stopped at 160,000), the probe .0207, which met its rule (at least .0200 − .0008, the new reference's seed 0); stage b, with the probe's batch settings, width 128 at depth 4 .0219, depth 2 .0212, depth 6 .0217, width 256 with dropout 0.2 .0220. The best single run is thus stage a's width 128 at batches of 256, .0013 above stage b's best, beyond the spread below which two single-seed runs are not ranked; in the first tuning it lay within it (.0224 against .0223). The finalists are therefore that run's configuration and stage b's two strongest, each with seeds 1 and 2; the final configuration is the best mean over seeds 0, 1 and 2, and within .0008 of that mean the one with fewer parameters, then the one with fewer training hours (batches of 1,024), a rule fixed before those seeds ran. Rejected: retraining only the configurations to be evaluated, with or without the other finalist (the tuning's decisions would rest on models that had read the integer above); keeping the trained models (against 8.3-d).

Outcome of the finalists (2026-12-07, `results/m2/valid/genret-{5372422da7,13a9051f7f,86c185bff3}-seed*.json`). Mean validation NDCG@10 over seeds 0 to 2: width 128 at batches of 256 .0221 ± .0010, width 128 at batches of 1,024 .0213 ± .0005, width 256 with dropout 0.2 at batches of 1,024 .0212 ± .0009. Width 128 at batches of 256 has the best mean; width 128 at batches of 1,024 lies .00078 below it, inside .0008, with the same parameters (3,856,581) and runs of 36 to 37 minutes against 56 to 65 on an H100; width 256 with dropout 0.2 lies .00091 below, outside. By the rule, the final configuration is width 128 at depth 4 with batches of 1,024 (configuration `13a9051f7f`), the configuration the first tuning froze. On seen cases its Recall@50 is .1443 ± .0009 and its NDCG@50 .0485 ± .0007, against .1446 ± .0036 and .0492 ± .0018 at batches of 256. Stage a's lead of width 128 at batches of 256 came mostly from its seed 0: seeds 1 and 2 gave .0216 and .0215, and its three seeds spread by .0010, twice the reference size's .0005. The final configuration's validation NDCG@10 is flat over the last 7,500 steps of its schedule (from step 42,500: seed 0 .0219 to .0215, seed 1 .0210 to .0210, seed 2 .0211 to .0208), so training longer is not taken up again (8.8-h).

Its error analysis (seed 0, `results/m2/slices/genret-13a9051f7f-seed0.json`) shows the misses of the reference size and of the first tuning unchanged. Of the seen cases missed at K = 50, 48.3% have no listed item with the target's first code, 34.1% share only the first code, 12.7% the first two, and 4.8% the first three, a miss at the collision code. Where no listed item has the target's first code, the model ranks that code 11th to 30th in 40.7% of the cases and lower in 50.4%, while the 50 listed items span a median of 15 first codes: the misses come from the model's ranking, not from the beam's pruning. (Noted 2026-12-07: this was inferred from where the model ranks the first code, with no run of more than 50 beams. Measured since: on Video_Games 100 beams add 1.0% to Recall@50 and 200 no more, so it holds there; on Home_and_Kitchen it does not, 8.10.) On seen cases Recall@50 rises with the size of the target's collision group: .128 for targets alone in their group, .150 for groups of 2 to 4, .171 for 5 to 19, .177 for 20 or more. By the target's training rows, Recall@50 is .0009 with none, .0046 with 1 to 4, .047 with 5 to 19 and .231 with 20 or more; the content two-tower's final configuration (seed 0, `results/m2/slices/content-ff8ebcd2df-seed0.json`) finds .054, .024, .043 and .221. The content two-tower's final configuration is batches of 1,024 at temperature 0.05 (`ff8ebcd2df`), the best mean of its redo.

Review before the test period (2026-12-07). A fresh review of the code to be run on the test period found no fault in the models or the selection, and these points, all handled before any test-period evaluation:

- The test step evaluated whatever `[genret]` and `[content]` held. Run before the freeze, it would have evaluated the reference size as the final configuration (the two sections were then equal) and refused the real final configuration afterwards, with no way to undo it (8.3-i). The test commands now take the validation hash of each role to be evaluated (`--expect reference=... --expect final=...`) and refuse anything else before any evaluation.
- Nothing tied a checkpoint file to the run that was validated. The test step now refuses a file whose digest differs from its validation record's, or that has no record.
- Tests were added: one that the test step decodes `eval_chunk` cases at a time, and one that trains both rungs with the item first seen in the test period present, absent, or with another text, and finds the decoder's shape, both rungs' weights, curves and validation metrics, and the validation catalogue's codes the same. Put back one at a time, the two faults of this section's first list (the collision position sized over every item, logQ's shares over every item) each make that test fail.
- Checked: content validation on the H100 scored all 25,612 items and masked those outside the validation catalogue. On an H100 with TF32, as in training, for both leaders of stage c (`ff8ebcd2df`, `db916bcf8c`), three seeds each (`scripts/m2_check_content_scoring.py`):
  - the vectors of every item are bitwise the same when the 1,542 items first seen in the test period are left out of the item table;
  - so are the scores of the first 4,096 validation cases;
  - so are the validation metrics over all 33,094 cases, whose NDCG@10 and Recall@50 also equal the training records'.
- Also guarded since: the expectation is required in the notebooks too (`EXPECT`); every seed with a validation record must be evaluated; and the generative step builds every model, and reads the commit once, before its first evaluation, so that a failure while the models load, or a commit during the run, cannot leave one role logged alone. A failure while the final configuration is being decoded still can; a run again at the same commit then completes it.
- 8.8-b is corrected above: items first seen in the test period take the last collision codes of their groups.

Frozen (2026-12-07): the generative retriever at width 128 and depth 4 with batches of 1,024 (`[genret]`, configuration `13a9051f7f`) and the content two-tower at batches of 1,024 and temperature 0.05 (`[content]`, configuration `ff8ebcd2df`), as chosen above. The redo's content stages ran on top of M1's configuration: with `--set batch_size=5120` they name the configurations they ran.

### 8.9 Checkpoint 3: Home_and_Kitchen (laid out 2026-12-07, before any of its data is read)

*Status: decided 2026-12-07, every recommendation, with 8.9-a decided as revised there and the history cap (8.9-b) confirmed with its count. 8.9-e (a) was withdrawn the same day, after its first runs (its outcome below, and 8.10).*

What carries over unchanged: the protocol of 8.3, the ladder of 8.4 with Video_Games' frozen configurations as the starting point, and 3 seeds for every neural rung. Home_and_Kitchen has no published number, so it has no floor and no reference-size runs: each rung's final configuration is evaluated on the test period once (8.3-i).

Its scale against Video_Games (8.2): 30 times the items (763.6K), 29 times the training rows (21.4M), and about 90 times the validation and test rows (3.3M and 3.6M). What that costs, scaled from Video_Games' runs. Every figure here is a guess until a timing run on Home_and_Kitchen replaces it:

- Text encoding: 25,612 items took 708 s on the laptop CPU, so 763.6K items would take about 6 hours there, and minutes on a GPU.
- Training the decoder: at width 128 with batches of 1,024, an H100 runs about 30 steps a second outside evaluations. One pass over about 18.7M training examples (Video_Games has 0.88 examples per training row) is about 18,300 steps, about 10 minutes. Video_Games' final configuration made about 79 passes; on Home_and_Kitchen that would be about 13 hours a run.
- Decoding: about 1,000 cases a second on an H100 (inferred from the run times of Video_Games' reference size and batch probe, which differ in their steps and share their 20 evaluations) and 350 to 430 on the laptop CPU (measured on the test period on 2026-12-07). All validation cases, about 3.2M, would then take about 55 minutes per model on an H100, and the test cases about an hour per seed; on the laptop CPU, two to three hours per seed.
- SASRec's full softmax: about 90% of Video_Games' items have a training row. At that share, the logits of a batch of 2,048 are about 5.6 GB in float32, and their gradient as much again.
- An H100 costs about $4.5 an hour on Modal, CPU and memory included.

If the timing run shows that the recommendations below do not fit the checkpoint's limit, the fallback category of 8.2, Electronics (368.2K items), is the alternative.

**8.9-a Where the data and the runs live.** When this was laid out, the laptop had 26 GiB of free disk; after a cleanup it has 61 GiB. Home_and_Kitchen's files take 16.5 GB (4.7 GB of split files, 11.8 GB of metadata). Its converted tables, its item text and 763.6K text vectors (2.3 GB in float32) come on top.

- **(a) On Modal (recommended).** A CPU container downloads the pinned files into the volume, converts them, runs the checks of 8.3-a and writes the item text. A GPU container encodes the text. Training and every evaluation run on GPUs, the test period's included. Result files and the held-out log are written here, as for M1's test-week evaluation (4.5). The laptop holds results only. Cost: CPU containers for the conversion and a short GPU job for the encoding.
- (b) On the laptop, deleting the raw files after conversion. The peak is about 20 GB, which leaves about 6 GB of free disk. The encoding takes about 6 hours, and test-period decoding two to three hours per seed and configuration.

Decided (2026-12-07): as Video_Games and M1 were run. The files are downloaded, converted, checked and counted on the laptop, which now has room for them. The text is encoded on the laptop CPU, the same path as Video_Games' vectors, in about 6 hours in the background. The tables and vectors are then uploaded to the volume. Training, and the evaluations during training, run on Modal GPUs. The test period is evaluated on a Modal GPU, as M1's test week was (4.5), since the laptop CPU would take two to three hours per seed and configuration. Result files and the held-out log are written here. A step that does not fit the laptop's 16 GB of memory runs in a Modal CPU container, as M1's click sequences and GBDT features did. Option (a) as written above, everything on Modal, is not taken: Video_Games' data path stays the one used.

Revised (2026-12-07), before any of the category's data was converted: the data steps run on Modal after all, as in (a). The conversion and the history check read whole files. On Video_Games their peak memory is 0.7 GB for 0.11 GB of split files, which scales to about 22 GB for Home_and_Kitchen's 4.7 GB, beyond the laptop's 16 GB; making them read in parts would be new code that the Modal container does not need. Encoding 763.6K items on the laptop CPU would take about 6 hours. A first reading of the network, about 1 MB/s, was low because the readings ran at the same time as the download; the download, stopped then, ran at about 8 MB/s on its own, so the download time was not a reason. A Modal CPU container with 16 cores and 128 GiB downloads the pinned files into the volume and runs the same preparation code (`scripts/m2_prepare.py --modal`). A Modal GPU encodes the text in float32 without TF32 (`scripts/m2_embed.py --modal`). Records are written here, and each read of the test period for counts is logged here.

Checked on Video_Games in a folder of its own on the volume (`scripts/m2_check_remote_data.py`, 2026-12-07):

- every check and count of the record equals the laptop's, and so do the contents of the three tables;
- the vectors encoded on an H100 differ from the laptop CPU's by at most 2.6e-7 (smallest cosine 0.99999988);
- every one of the 25,612 items gets the same semantic ID from the decoder's tokenizer, seed 0;
- the encoding took 33 s on the H100, against 708 s on the laptop CPU.

**8.9-b The history cap (8.3-b, left open).**

- **20 items, as on Video_Games and in SpecGR (recommended).** The rungs see the same input as on Video_Games. The decoder's encoder reads at most 80 codes per case.
- 50 items, as in the dataset authors' code. The decoder's encoder would read up to 200 codes. That costs about 2.5 times as much in its linear layers and about 6 times as much in attention, and decoding grows with it.

By the size of the files, a Home_and_Kitchen test row holds about 22 history items on average (8.3-b), so the cap cuts many more cases than on Video_Games. The count is made after the conversion, with no prediction involved (8.3-i, step 1). The cap is confirmed with that count in hand.

Counted (2026-12-07; `scripts/m2_history_lengths.py`, `results/m2/dataset/Home_and_Kitchen-history-lengths.json`). A case's whole history is its user's earlier rows:

| Period | Cases | Mean / median length | Cut at 20: cases; history items left out | Cut at 50: cases; history items left out |
|---|---|---|---|---|
| Training examples | 18,589,998 | 8.4 / 4 | 6.9%; 25.3% | 1.6%; 13.5% |
| Validation | 3,187,540 | 14.5 / 6 | 12.4%; 41.4% | 3.6%; 27.9% |
| Test | 3,505,061 | 22.4 / 8 | 23.6%; 52.8% | 9.4%; 32.9% |

On Video_Games (`results/m2/dataset/Video_Games-history-lengths.json`) a cap of 20 cuts 7.5%, 8.5% and 8.1% of the training examples, validation and test cases, and a cap of 50 cuts 1.9% of each.

Recommendation with the count in hand: 20.

- Every rung reads the same cut history, so the cut favours no rung.
- It is Video_Games' setting and that of the published numbers.
- A cap of 50 would multiply the decoder's cost per case within a checkpoint whose decoder runs are already capped.

What the cut costs each rung is not measured here.

Decided (2026-12-07): 20.

**8.9-c SASRec's loss at 763.6K items.**

- **(a) Full softmax over the items with a training row, as on Video_Games (recommended).** It is the same objective as the Video_Games rung, and the one that puts SASRec ahead in the comparisons of 8.5 (arXiv 2611.40864, and 2508.14910 Table 2). The logits and their gradient fit on an 80 GB H100. If memory or time requires, the loss is computed over chunks of the catalogue, with the same result.
- (b) Sampled softmax with a logQ correction, as in M1's two-tower. Cheaper per step, but a different objective from the Video_Games rung. arXiv 2508.14910 trains SASRec++ with a sampled loss on its large datasets.
- (c) Binary cross-entropy with one negative, RecBole's other loss. Rejected: it is the weakest in the comparisons above (5.48% against 8.70% on Amazon 2014 Beauty, arXiv 2508.14910 Table 2).

**8.9-d Evaluating 3.3M validation and 3.6M test rows.**

- **(a) Select on the fixed tenth, report on all cases (recommended).** During training, every rung is evaluated on the fixed tenth of the validation cases of 8.3-j, and its best pass or step is chosen there. The kept model is then scored once on all validation cases. Those are the reported validation numbers, the numbers the final configuration is chosen on, and the cases of the error analysis. The test period is scored on all its cases, on a GPU, once per final configuration, every seed together.
- (b) The same, but with validation reported on the tenth. This saves one full scoring per run, about 55 minutes for the decoder. But 8.3-j says numbers from the tenth are never reported.
- (c) Scoring the test period on a sample. Rejected: it changes the cases of 8.3-b.

**8.9-e What is tuned again.**

- **(a) Video_Games' frozen configurations, choosing again only what the scale forces (recommended).** These are chosen on the tenth, with seed 0, before the final runs with 3 seeds:
  - the decoder's training length, from one run's validation curve, with a cap of about 2 hours a run, against the 13 hours of 79 passes;
  - the tokenizer: 144 codes a level and a collision position of 144 codes are kept if the validation catalogue's largest collision group fits (8.8-i). Otherwise the codebook becomes 256, SpecGR's size for its larger categories, and the collision position grows to fit. This is counted before any training;
  - the content two-tower's 32,768 uniform negatives, which covered every item with a training row on Video_Games, are kept. On Home_and_Kitchen they are a sample of about 5% of those items;
  - SASRec keeps its frozen configuration.
- (b) As (a), and in addition one stage per rung, with seed 0 on the tenth, over the settings that moved validation most on Video_Games: SASRec's weight decay, the content two-tower's batch size and temperature, and the decoder's width. That is about 6 to 9 more runs.
- (c) The whole tuning of Video_Games again. Several times the checkpoint's limit.

Counted for the tokenizer (2026-12-07; `scripts/m2_genret.py codes`, `results/m2/codes/`), on the validation catalogue's 706,100 items, three levels:

| Codebook, seed | Items sharing their first three codes | Largest group | Items in groups of 20 or more |
|---|---|---|---|
| 144, seed 0 | 81.7% | 569 | 26.0% |
| 256, seed 0 | 66.5% | 508 | 12.4% |
| 256, seed 1 | 65.9% | 528 | 11.8% |
| 256, seed 2 | 66.3% | 421 | 12.6% |
| Video_Games, 144, seed 0 | 45.0% | 33 | 1.2% |

144 codes a level do not fit. By the rule of (a), the codebook becomes 256 and the collision position grows. Proposed: 1,024 collision codes, which hold every seed's largest group (528) with room. The cost is only a larger output at the last position.

The code space stays far more crowded than Video_Games':

- a tenth of the items sit in groups of 20 or more;
- inside a group, the collision code follows the item index and carries nothing from the text.

A fourth level of codes would shrink the groups. It would cost a fifth token per item (histories of 100 tokens, five decoding steps), and it would depart from the three levels of Video_Games and of SpecGR, so it is not proposed. The error analysis before freezing counts the misses at the collision code (8.8-h), as on Video_Games.

Decided (2026-12-07): three levels of 256 codes and 1,024 collision codes (`configs/m2_home_and_kitchen.toml`).

Timing runs (2026-12-07, seed 0, one H100 each, selecting on the tenth and scored on all validation cases; `results/m2/valid/`):

| Run | Training loop | Whole run, with loading and scoring all cases |
|---|---|---|
| SASRec, one epoch (`sasrec-43834a1617`) | 372 s | about 8.5 min |
| Content two-tower, one epoch (`content-78bf9b74c5`) | 125 s | about 4 min |
| Decoder, 2,000 steps and two evaluations on the tenth (`genret-a1881e9b87`) | 182 s | about 11.5 min |

- The decoder trains at about 30 steps a second and decodes about 5,500 cases a second. That is inferred from these runs, five times the guess above.
- Popularity and co-visitation, as frozen on Video_Games, take 2 to 4 minutes on validation (`popularity-1761a1f839`, `covisit-77c6f8498a`):
  - popularity: NDCG@10 .0027, Recall@50 .0151;
  - co-visitation: NDCG@10 .0036, Recall@50 .0111, below popularity's, which it is not on Video_Games.

Decided after the timing runs (2026-12-07):

- The decoder trains 150,000 steps, about 8 passes, with an evaluation on the tenth every 10,000. Each seed takes about 1.9 hours.
- SASRec trains at most 30 epochs with a patience of 3. An epoch here holds about 29 of Video_Games'.
- The content two-tower is unchanged.
- Beyond (a), and because the comparison is with tuned classical methods: popularity's window (its days grid) and then co-visitation (`[covisit_grid] home`, 8 settings) are chosen again on the tenth, by NDCG@10.

Outcome of that choice (2026-12-07, on the tenth, by NDCG@10; records tagged `-tenth` in `results/m2/valid/`). A first search used a tenth chosen by a hash of the user's index. That index numbers the users of all three periods, so the review before the training runs replaced it with a hash of the user's own id (8.3-j), and the search was run again. The values below are the second search's:

- Popularity: the last 365 days (.00296), against .00278 for 30 days, .00275 for Video_Games' 90 and .00166 for all training rows. The first search chose the same.
- Co-visitation, with that popularity list: the best of `home` was window 50, recency decay 0.3 and 200 neighbours (.00389). On `home` the recency decay of 0.3 was the grid's edge, so `home2` tried 0.6 and 1.0. Video_Games' configuration scored .00353.
- The chosen co-visitation configuration is window 20, recency decay 0.6 and 200 neighbours (.00398). With 500 neighbours it scores .00396, which the first search had ranked first by .00001; recency 1.0 scores .00335.

Outcome of (a) (2026-12-07; `results/m2/valid/{sasrec-88d6172ccd,content-69a7da1c2d,genret-56170c3a61}-seed*.json`; all validation cases, mean ± standard deviation over 3 seeds; popularity .0029 NDCG@10 and .0156 Recall@50, co-visitation .0041 and .0149):

| Rung | NDCG@10 | Recall@50 | Seen Recall@50 | Unseen Recall@50 |
|---|---|---|---|---|
| SASRec | .0027 ± .0001 | .0142 ± .0001 | .0166 | 0 |
| Content two-tower | .0028 ± .0001 | .0142 ± .0014 | .0166 | .0003 |
| Generative retriever | .0033 ± .0000 | .0153 ± .0002 | .0180 | .0001 |

- None of the three fits its training data past the targets' unigram (`WORKLOG.md`, 2026-12-07): SASRec's loss stays at 11.85 nats against an entropy of 11.92; the decoder ends at 12.5 nats an item with its validation curve still rising; the content two-tower's validation curve is flat from its first epoch.
- Two-epoch diagnostics: SASRec without weight decay and with dropout 0.2 reaches NDCG@10 .0033 and Recall@50 .0180, still rising (`sasrec-74c9edfb6b`). The content two-tower with every item with a training row as a candidate does not change (`content-7c6d4cd954`).

**(a) is withdrawn (2026-12-07).** It assumed that configurations tuned on a catalogue of 25.6K items hold on one of 763.6K, and nothing tested that before three seeds of every rung were run. The numbers above say what the assumption gives; they are not the ladder's results on Home_and_Kitchen. Every trained rung is tuned on Home_and_Kitchen itself (8.10). Rejected: keeping (a) and reporting the rungs as untuned (the milestone compares with tuned classical methods); moving the headline to Electronics to halve the cost (the data and the code for Home_and_Kitchen are in place, and the larger catalogue is the point of the milestone).

The order: the data on Modal, with its counts; the history cap and the tokenizer's sizes confirmed; a timing run of each neural rung on the tenth; the checkpoint's limit confirmed again with the owner, together with Modal's current ceiling (CLAUDE.md); then the runs.

### 8.10 The review of 2026-12-07 and what it changes

After (a) of 8.9-e failed, the design of milestone 2 and its finished work were read again, by two readers without context as well, and each point below was checked against the result files. What held: Video_Games' conversion and checks, the split and the catalogues, the use of the test period, every number in the README, and each frozen selection against its stated rule. What did not:

1. **Home_and_Kitchen was planned as a run of Video_Games' tuning, not as a tuning problem of its own** (8.9-e (a), withdrawn). The settings carried over without a test were not only the ones that failed first: also the model sizes, the three code levels (kept "to match Video_Games and SpecGR" in 8.9-e, although Home_and_Kitchen has no published number to match), the number of uniform negatives, the patience, and the history cap, whose effect on any rung is not measured (8.9-b).
2. **The tuning of the rungs was unequal on Video_Games.** 23 SASRec configurations, 13 content two-tower configurations with 3 seeds each, 8 decoder configurations. The decoder's learning rate on its own, its weight decay, its codebook size and its beam width were never varied (stages c and d of 8.8-h were not run). SASRec and the content two-tower take the best mean of three seeds; the decoder took the cheaper configuration within .0008 (8.8-h). The three rungs' validation NDCG@10 (.0214, .0213, .0209) lie within their spreads over seeds, so their order on Video_Games is not a finding.
3. **The content two-tower's objective departs from its sources.** M1's objective (6.1) corrects in-batch candidates by log(P·p), uniform ones by log(K/N), and the positive by log(P·p) alone. The derivation of sampled softmax (TensorFlow, "What is Candidate Sampling") corrects every candidate, the true one included, by its probability under the whole sampler; mixed negative sampling (Yang et al., WWW 2020 companion, equation 5) corrects every negative by the mixture of the two samplers and leaves the positive uncorrected. Under the objective here a rare item's positive gets a correction of up to about 6.8 nats on Home_and_Kitchen (an item with one training row) that the mixture would not give it. What this costs was measured since (the third outcome below): nothing that the runs show. M1's two-tower has the same objective.
4. **An untrained list does as well as the trained content two-tower where the README credits the tower.** On Video_Games' validation cases, the items nearest in frozen text vectors to the last history item reach a Recall@50 of .056 on unseen targets (the tower's seed 0: .054; its three seeds .066 ± .016), and .057 and .064 on targets with 1 to 4 and 5 to 19 training rows (the tower: .024 and .043); the tower is ahead only on targets with 20 or more rows (.221 against .063). The ladder has no such reference. (Recorded since: `results/m2/valid/text_neighbours-39e1aa5d9a.json`; the outcomes below.)
5. **Two README sentences say more than the evidence.** "On seen cases the generative retriever is ahead" rests on gaps of 3% and 5%, which 8.3-j calls no finding; on validation SASRec is level or ahead where every history item has a training row (Recall@50 .1073 against .1053), and the decoder is ahead only where the history holds items without one (.1100 against .0954), which is 62% of the test cases. "The best rung over all cases" follows from the test period's 60% of unseen cases under the no-refit protocol (8.3-c).
6. **The selection metric hardly sees unseen cases.** They are 27.9% of Video_Games' validation cases and 60.3% of its test cases; 14.9% and 44.6% on Home_and_Kitchen.
7. **Item text differs between new and old items.** Items without a training row have a description less often (Video_Games 27% against 79%; Home_and_Kitchen 24% against 57%) and features more often. A content model can read that difference; its part in the unseen-target results is not measured.
8. **Statements written as findings that were not tested**: the codebook sizes of 8.5's table and the beam's part in the decoder's misses (both corrected in place above), and the rule of 8.8-h on training longer.
9. **Checkpoint 3's plan could not pay for a tuned ladder.** Its spending limit and its two days were set before any timing run.

What changes:

- **Nothing tuned on one category is assumed on another.** Each trained rung's capacity, regularisation, optimiser settings, negatives, training length and patience are chosen on the category whose results are reported. Video_Games' values are starting points.
- **A pilot before a plan.** A configuration runs with seed 0 first; three seeds follow only when it is above popularity and co-visitation on the tenth and its best value does not lie on the edge of what was tried.
- **Equal effort and one rule.** The rungs get the same number of configurations per stage and the same selection rule, fixed before the runs; a run trains until its validation metric stops improving, and a cap on its time is reported where it binds.
- **Diagnostics first** (validation only): the untrained text-neighbour list as a recorded reference; the content two-tower's objective as it is, with in-batch candidates alone with and without logQ, with the mixture correction, and as the full softmax alone; the decoder scored with more beams. Their outcomes are added here.
- **Outcomes of the first two diagnostics (2026-12-07).**
  - The untrained text-neighbour list (`scripts/m2_baselines.py valid text_neighbours --slices`; all validation cases; `results/m2/valid/text_neighbours-{39e1aa5d9a,8595390267}.json`), next to the trained content two-tower's seed 0 (`results/m2/slices/`), Recall@50 by the target's training rows:

    | Target's training rows | Video_Games: untrained | trained | Home_and_Kitchen: untrained | trained |
    |---|---|---|---|---|
    | none (unseen) | .0559 | .0539 | .0093 | .0004 |
    | 1 to 4 | .0568 | .0237 | .0095 | .0001 |
    | 5 to 19 | .0639 | .0428 | .0102 | .0002 |
    | 20 or more | .0629 | .2210 | .0079 | .0253 |
    | all cases, NDCG@10 | .0100 | .0206 | .0018 | .0027 |

    The random line on unseen targets is .0457 on Video_Games and .0007 on Home_and_Kitchen. On both categories the frozen text vectors find rare and unseen targets, and the trained tower finds fewer of the targets it was trained on rarely; on Home_and_Kitchen it finds almost none of them and none of the unseen ones. Its failure there is in its training, not in what the text holds.
  - More beams (`scripts/m2_check_beams.py`; seed 0 of each category's decoder; the first 10 and 50 items of each list; all validation cases on Video_Games, the tenth on Home_and_Kitchen):

    | Beams | Video_Games: NDCG@10 | Recall@50 | Home_and_Kitchen: NDCG@10 | Recall@50 |
    |---|---|---|---|---|
    | 50 | .0219 | .1051 | .0033 | .0153 |
    | 100 | .0219 | .1062 | .0034 | .0176 |
    | 200 | .0219 | .1062 | .0034 | .0186 |

    On Video_Games the beam hardly prunes: 100 beams add 1.0% to Recall@50 and nothing to NDCG@10. On Home_and_Kitchen 100 beams add 15% to Recall@50 and 200 add 21%: with 706K items a search of 50 beams drops targets the model would list. The beam width is therefore a setting to choose on Home_and_Kitchen, together with what it costs to decode (8.6).
- **Outcome of the third diagnostic, the content two-tower's objective (2026-12-07).**
  - **The setting.** The objective takes a setting `logq` (`gvcr.m2.content`). Left out, it is the objective as frozen. `"mixture"` has the form of Yang et al.'s equation 5: the positive's logit is not corrected, and every other candidate, in-batch or uniform, has the log of one count subtracted. The paper does not give that count's scale. Here it is the number of times the item is expected in the whole candidate list, its chance of being one of the batch's distinct targets plus its expected number among the uniform draws: the scale under which the corrected negatives estimate the full softmax's sum over the other items. `"none"` applies no correction. `n_uniform = 0` leaves the batch's distinct targets as the only candidates. The sources do not agree on the positive: Yi et al. (2019) and the TensorFlow note correct it like any candidate, Yang et al. leave it uncorrected, and Khrylchenko et al. (RecSys 2025, arXiv 2507.09331v2, section 3.2) write that leaving it uncorrected does not follow from Bengio and Senécal's derivation and propose a third loss, which was not run here.
  - **The runs.** Validation only, at commit `80a8628`. Video_Games: 3 seeds of each variant, to their early stop. Home_and_Kitchen: seed 0 and two passes of each variant, selected on the tenth and scored on all validation cases; two passes with their evaluations take 166 to 251 s on an H100 for the sampled objectives and 1,225 s for the full softmax. Then each variant's seed 0 by the target's training rows.

        uv run python scripts/m2_content.py valid --seeds 0 1 2 --variants '[{"n_uniform": 0}, {"n_uniform": 0, "logq": "none"}, {"logq": "mixture"}, {"in_batch": false}]'
        uv run python scripts/m2_content.py valid --config configs/m2_home_and_kitchen.toml --seeds 0 --variants '[{"n_uniform": 0, "max_epochs": 2}, {"n_uniform": 0, "logq": "none", "max_epochs": 2}, {"logq": "mixture", "max_epochs": 2}, {"in_batch": false, "n_uniform": 1000000, "max_epochs": 2}]'
        uv run python scripts/m2_content.py slices --modal --seed 0 [--config configs/m2_home_and_kitchen.toml] --set KEY=VALUE ...

    On Video_Games the frozen configuration takes every item with a training row once (32,768 uniform candidates asked for, 22,976 such items), so the mixture there is close to the full softmax. As a correction of sampled candidates it is exercised on Home_and_Kitchen only (32,768 draws among 638,377 items).
  - **All validation cases** (`gvcr.m2.report.valid_table`; with three seeds, mean ± standard deviation):

    | Objective | Video_Games: NDCG@10 | Recall@50 | Recall@50, unseen | Home_and_Kitchen: NDCG@10 | Recall@50 | Recall@50, unseen |
    |---|---|---|---|---|---|---|
    | As frozen: in-batch and uniform candidates, each corrected by its own sampler | .0209 ± .0006 | .1182 ± .0012 | .0655 ± .0161 | .0028 ± .0001 (3 seeds, 6 to 18 passes) | .0142 ± .0014 | .0003 ± .0001 |
    | The same with every trained item in place of the draws (`7c6d4cd954`, an earlier diagnostic of two passes) | as frozen | | | .0026 | .0138 | .0003 |
    | Mixture | .0200 ± .0001 | .1154 ± .0038 | .0568 ± .0089 | .0027 | .0151 | .0005 |
    | Full softmax alone (`in_batch = false`) | .0203 ± .0006 | .1141 ± .0005 | .0629 ± .0082 | .0027 | .0154 | .0004 |
    | In-batch candidates alone, corrected | .0195 ± .0004 | .1119 ± .0003 | .0543 ± .0047 | .0024 | .0132 | .0003 |
    | In-batch candidates alone, no correction | .0121 ± .0004 | .0823 ± .0017 | .0723 ± .0009 | .0004 | .0032 | .0031 |

  - **Recall@50 by the target's training rows**, seed 0 (`results/m2/slices/`; the untrained list from the first outcome):

    | Objective | Video_Games: none | 1 to 4 | 5 to 19 | 20 or more | Home_and_Kitchen: none | 1 to 4 | 5 to 19 | 20 or more |
    |---|---|---|---|---|---|---|---|---|
    | Untrained text neighbours | .0559 | .0568 | .0639 | .0629 | .0093 | .0095 | .0102 | .0079 |
    | As frozen | .0539 | .0237 | .0428 | .2210 | .0004 | .0001 | .0002 | .0253 |
    | Mixture | .0646 | .0164 | .0451 | .2179 | .0005 | .0002 | .0003 | .0245 |
    | Full softmax alone | .0562 | .0185 | .0451 | .2140 | .0004 | .0002 | .0002 | .0251 |
    | In-batch candidates alone, corrected | .0551 | .0173 | .0371 | .2121 | .0003 | .0002 | .0001 | .0214 |
    | In-batch candidates alone, no correction | .0723 | .0684 | .0887 | .0917 | .0031 | .0039 | .0040 | .0029 |

  - **The form of the correction is not what holds the tower back.** On Video_Games the mixture and the full softmax alone are level with the frozen objective or below it. On Home_and_Kitchen the four objectives that correct for the sampling give the same numbers after two passes and the same breakdown. The departure of finding 3 is real, and it costs nothing these runs can show: the full softmax, which samples nothing, gives what the frozen objective gives.
  - **The mixture estimates the full softmax.** On Home_and_Kitchen its training loss after each pass is the full softmax's (12.44 and 12.24 nats against 12.43 and 12.24), in a fifth of the time.
  - **Every objective that keeps popularity finds popular targets and few others.** This holds on both categories, the full softmax included. Targets with 1 to 4 training rows are found less often than by the untrained list under each of them (Video_Games .016 to .024 against .057; Home_and_Kitchen .0001 to .0002 against .0095). The weakness of finding 4 on rare targets comes with fitting the next item's distribution, which is concentrated on few items, and not with how the candidates are sampled.
  - **On Home_and_Kitchen the tower does not reach what popularity alone gives a model with an embedding per item.** The full softmax's training loss is 12.24 nats after two passes: below a uniform guess over the 638,377 items (13.37), above SASRec's 11.85 and above the entropy of the training targets (11.92, an ad hoc count; `WORKLOG.md`). The frozen objective's loss was still falling at its 18th pass (7.88 after 8.24 at the first) with a flat validation curve. A reading, not a tested statement: an item's text says little about how often the item is bought, SASRec holds that in the item's embedding, and this tower has to compute it from the text, which it manages for Video_Games' 22,976 trained items and not, in these passes, for 638,377.
  - **Without a correction the tower ranks without popularity.** Its recall is about the same in all four groups. On Video_Games it is above the untrained list in every group (.068 to .092 against .056 to .064) and far below the frozen objective over all cases, where 41% of the targets have 20 or more rows. On Home_and_Kitchen, with 1,023 in-batch candidates and two passes, it is at a third to two fifths of the untrained list.
  - **Not shown by these runs:** more than two passes or other seeds on Home_and_Kitchen for the variants; an uncorrected objective with more candidates; the positive corrected by the mixture's count (the TensorFlow note's form); Khrylchenko et al.'s loss.
- **Open, to be laid out with options before the tuning runs** (laid out in 8.11): the tuning protocol's stages and search spaces for Home_and_Kitchen; for the content two-tower, whether popularity is learned from the text or supplied to the score from the training counts, whether supplying it agrees with 8.3-e, and with which candidates, capacity and training length an objective without a correction is trained; whether the untrained list enters the tables as a reference line; whether selection on Home_and_Kitchen weighs seen and unseen cases differently; the code levels and the history cap as settings to test.
- Video_Games' test period is not evaluated again (8.3-i): its numbers stay, the README's two sentences are reworded, and a changed objective is compared there on validation only.

### 8.11 The tuning protocol for Home_and_Kitchen (laid out 2026-12-07)

*Status: decided 2026-12-07, every recommendation: 8.11-a (a), 8.11-b (a), 8.11-e (a) with the amendment of 8.3-e as proposed there, and in 8.11-f the reference line under both tables and the history cap left unmeasured. Stage 0 and round A run first; Modal's ceiling is read again before round B. The two points that stage 0 left open (8.11-i) were decided on 2026-12-07: every trained rung may add the popularity rung's window counts at scoring ((a) there), and a content run keeps its 60 passes ((b) there, where (a) was recommended). How SASRec and the decoder take the window's term is 8.11-j, decided the same day with a rewording of 8.3-e. Round A's open point (8.11-k) was decided on 2026-12-08, before round B: the content two-tower's round B runs at both of its level rows, and the rule for configurations that do not differ (8.11-a) is amended. Round B's two open points (8.11-l) were decided on 2026-12-08: SASRec's best row is frozen and runs its seeds; for the decoder a run at width 512 was decided first and given up as a candidate once its 2,000 steps were timed, so that width 256 is its final configuration; one run at width 512 is made beside the final seeds as a third point of the width comparison, and a wider decoder at the final length is left as future work. The final configurations' seeds are in (8.11-m, 2026-12-09): the decoder decodes with 200 beams and takes the window's term at β 0.5, and the run at width 512 is behind both other widths; which lists count for the threshold of 8.11-a from here on is open. The error analysis of the final configurations is 8.11-o. What the final step reads is 8.11-n, decided 2026-12-09 with the threshold of 8.11-a from here on (.00023) and the rewording of 8.3-i; the final configurations are frozen in `configs/m2_home_and_kitchen.toml` the same day. The final step ran once on 2026-12-09 (8.11-p). The recommended option of each choice is in bold.*

This replaces (a) of 8.9-e and follows 8.10: every trained rung is tuned on Home_and_Kitchen itself, with the same effort and rules fixed before the runs, a pilot before a plan, and seed 0 before three seeds. Unchanged: the ladder of 8.4, the data, the history cap and the selection on the tenth of 8.9, and three seeds for every trained rung's final configuration. The protocol of 8.3 is unchanged except for two points that are put to decision here: what 8.3-e means for an item's count (8.11-e), and two more reads of the test period than 8.3-i names (8.11-f).

**Where the rungs stand** (all validation cases; 8.9-e, 8.10):

| | NDCG@10 | Recall@50 | What the runs so far show |
|---|---|---|---|
| Popularity, 365 days | .0029 | .0156 | chosen on the tenth among 4 windows |
| Co-visitation | .0041 | .0149 | chosen on the tenth among 12 settings |
| Untrained text neighbours | .0018 | .0086 | no setting |
| SASRec, Video_Games' configuration | .0027 ± .0001 | .0142 | with weight decay 3e-4 its loss stops at 11.85 nats from the second epoch; without it and with dropout 0.2 it reaches 11.42 in two epochs and NDCG@10 .0033, still rising |
| Content two-tower, Video_Games' configuration | .0028 ± .0001 | .0142 | finds popular targets and few others under every form of its correction |
| Generative retriever, Video_Games' sizes | .0033 ± .0000 | .0153 | NDCG@10 on the tenth between .0022 and .0026 for 70,000 steps, then rising to its last step of 150,000; 12.5 nats an item at the end; 4.2M parameters |

**Published configurations on large catalogues**, as context and not as targets. None is on this split or this category, and the largest catalogues are 267K items (SASRec next to TIGER) and 674K (SASRec alone), against 764K here. Read 2026-12-07 from the HTML full texts and from repository files at the commits named; the values were not checked against the PDFs.

- **SASRec.**
  - arXiv 2508.14910 v1 (77.6K to 267.3K items; §4.4.3, App. C.1): widths 128 and 256, 2 to 6 layers, dropout 0.4, Adam at 5e-4 with warm-up and cosine decay, 80,000 steps. On its larger datasets the loss is sampled: 30,000 random negatives at temperature 0.05. Its size study has 4 layers of width 128 as the best on Beauty_and_Personal_Care (207.6K items).
  - arXiv 2611.40864 (`reproduction/configs/beauty_setups.json` at `4b5f40b`; Amazon 2014 Beauty): width 128 or 256, 3 blocks, dropout 0.2, 5e-4, weight decay 0.
  - arXiv 2306.04039 v1 (Books, 674.0K items; Table 9): width 64, 4 blocks, dropout 0.5, a sampled softmax with 128 negatives.
  - None of the three names a weight decay above zero.
- **Semantic-ID generators.**
  - arXiv 2508.14910 v1 (§4.4.3, App. C.3): a T5-style model of width 128 at every catalogue size, whose decoder grows deeper with the catalogue (4 encoder and 8 decoder layers on Beauty_and_Personal_Care); AdamW at 5e-4, batches of 256, 80,000 steps; four code levels of 256 on its large categories. Its TIGER is far below its SASRec on all ten categories.
  - arXiv 2610.32980 v2 (207.6K and 495.1K items; §4.1.3, §4.1.4, §4.2.3): its own decoder-only model with four levels of 2,048 codes, 8 layers of width 640 (69M parameters), dropout 0.3, at most 30,000 steps, 10 beams for selection and 100 for testing. At 100 beams, 38% of the targets' prefixes survive the first level.
  - GRID (`configs/experiment/tiger_train_flat.yaml` at `2fe3475`; catalogues of about 18K items): 4 + 4 layers of width 128, three levels of 256 and a counter for duplicates, Adam at 0.001.
  - The two large-catalogue sources differ by a factor of five in width.
- **Text-based sequential models.** The dataset authors' UniSRec (`seq_rec_results/config/UniSRec.yaml` at `b18fdf5`; up to 179.1K items, on the split without the 5-core filter): a Transformer of 2 layers and width 300 over frozen text vectors through a mixture-of-experts adaptor, cross-entropy over all items on normalised vectors at temperature 0.07, no id embedding.

**What a short run can tell.** The first draft of this protocol screened 8 configurations a rung on short runs and trained the best 2 in full. The records already in `results/m2/valid/` say that such a screen does not rank (an ad hoc computation over those records, not a recorded result):

- **SASRec on Video_Games** (24 configurations, seed 0). The rank correlation between a configuration's best NDCG@10 in its first 3 epochs and its final value is −0.49. It is −0.25 after 10 epochs, +0.52 after 20 and +0.73 after 30; the median best epoch is 29. The configuration that ends best is 15th after 3 epochs. The fast starters are the weakly regularised runs, which end lowest.
- **The decoder on Video_Games** (17 runs). At a quarter of the schedule the correlation is +0.48 and the run that ends best is 11th; at half, +0.67 and 8th.
- **The decoder on Home_and_Kitchen.** At 50,000 steps its three seeds read .0026, .0026 and .0028: a short run ends inside the stretch where the first runs' curves are flat.
- What carries over is the mechanism, not the numbers: Video_Games is small and its SASRec overfits within 3 to 17 epochs, and no record tests a short decoder run with a schedule of its own.

So every configuration that is compared is trained in full, and that limits how many there are.

**8.11-a Selection and noise.**

- **(a) NDCG@10 over all validation cases, as on Video_Games (recommended).** Every stage's report shows seen and unseen cases next to it.
- (b) Seen and unseen cases weighted by their shares of the test period (55% and 45%). Rejected: it steers the tuning by a count of the test period.
- (c) Seen and unseen cases weighted equally. Rejected: the weight is arbitrary and is not the rule of Video_Games' rungs; unseen cases are 15% of the validation cases, so half of every choice would rest on them.

What (a) costs is stated with the results: unseen targets are 14.9% of the validation cases and 44.6% of the test cases, so a configuration chosen under (a) leans to seen targets (8.10, finding 6).

How it is applied:

- Within a run, the pass or step is kept on the tenth (8.9-d). Configurations are compared by their kept models' NDCG@10 over all validation cases, which every run scores once at its end. The two agree to within .0001 for the trained runs so far; co-visitation reads .0040 on the tenth and .0041 on all cases.
- A difference below .0003 is not counted as one, until the final configurations' seeds are in; from then on the threshold is twice the largest spread over seeds. Basis: the kept models' spread over seeds is at most .0001 so far, on runs that learned little, and a run's NDCG@10 moves by .0001 to .0003 from one evaluation to the next on a flat stretch.
  - Decided 2026-12-09 (8.11-m): the largest spread is taken over every reported list, the content two-tower's list on content alone included, which gives .00023. It is one number for every comparison of two configurations or two rungs. A difference between two lists of the same models, such as a list with and without its term, is also given seed by seed where it is below that number.
- Of configurations that do not differ, one is carried on by this order (amended 2026-12-08, before round B's runs):
  1. The rung's other reported list: the list on content alone for the content two-tower, the model's own list without the window's term for SASRec and the decoder. A configuration that is behind the best one there by the threshold or more is set aside.
  2. Of those left, the one whose pass (an epoch; 10,000 steps) takes less time, where the times differ by more than a tenth.
  3. Otherwise the one with the higher NDCG@10 over all validation cases.
  - As first fixed: "the one that trained in less time is carried on". A run's training time depends on the pass at which its patience ends, and on a flat stretch that pass is set by the movement between evaluations, not by the configuration. Round A's content rows 3 and 4 showed it (8.11-k).
  - Rejected as the measure of cost: the number of trained parameters. A decoder with four levels has fewer of them than one with three and takes a fifth longer a step (8.11-i).

**8.11-b Rounds, the same for every trained rung.**

- **(a) Six configurations a rung, each trained in full, in two rounds (recommended).**
  - *Stage 0, pilot.* What a rung's search has to know first (8.11-c to e). What each outcome changes is stated with it.
  - *Round A.* The configurations fixed below, seed 0.
  - *Round B.* Configurations around round A's best, by the rule stated for the rung, seed 0. Six in all with round A, plus the extra runs that the rung's rule names. The content two-tower has eight: round A left two of its rows level, and round B runs at both (8.11-k). The decoder keeps its six for the choice of its configuration: a seventh run, at width 512, is a point of the width comparison and no candidate (8.11-l).
  - *Final.* The best configuration of both rounds runs seeds 1 and 2. Its result is the mean and spread of three seeds.
  - *Trained in full* means until NDCG@10 on the tenth has not improved for the rung's patience, under a cap of 4 H100-hours of training a run, the same for every rung. The cap is written into the configuration as a number of epochs or steps, from measured times. A cap that binds is reported.
  - *The gate* is a stop, not a rule. After round B, a rung whose best configuration is not above popularity and co-visitation over all validation cases (.0029 and .0041) is reported before its final seeds run. The choice then is to extend its search or to freeze its best configuration, which runs three seeds like any final configuration. Under 8.11-e (b) the content two-tower's bar is the untrained text-neighbour list (.0018) instead.
  - Then the error analysis of 8.3-e on each final configuration, the freeze, a review of the code that reads the test period, and the test period once (8.3-i).
  - Each stage or round runs for the three rungs at once and is reported before the next starts.
- (b) Four configurations a rung, and the decoder's final configuration at the length of its search runs. For SASRec and the content two-tower: the first three rows of round A and the first of round B. For the decoder: rows 1, 3, 4 and 5. About $100 to $150 less (8.11-h), with a search that covers fewer settings of each rung and a decoder that trains half as long.

Rejected: screening on short runs (above); stages that differ from rung to rung, as on Video_Games (8.10, finding 2); a random search, which needs many more runs than six to do better than chosen ones; tuning on a sample of the training rows, because SASRec's fault in the first runs was a regularisation whose effect depends on the amount of data, and what a model can hold for 638K items is the open question for the other two.

**8.11-c SASRec.**

- Kept from Video_Games and not searched, each because it was not what failed and would cost a run of its own: the full softmax (8.9-c), Adam without a schedule, batches of 2,048, 2 heads, an inner size of four times the width.
- Patience 6, at most 30 epochs. A patience of 3 follows the movement between evaluations. With the first runs' movement (a standard deviation of .00009 to .00013) and a steady gain of .0001 an epoch, it stops a run early in 8% to 41% of simulated runs, and at half that gain in 77% to 96%; a patience of 6 does so in none, and in 2% to 17% (a simulation with independent noise, not a recorded result).
- Matrix products in TF32, as the other two rungs train.
- Stage 0: one epoch each at widths 128 and 256, for their times. An epoch at width 64 takes 372 s. The logits do not grow with the width; the products that make them do. If 30 epochs do not fit the cap at a width, its runs get the number that fits.
- Round A: half of the 2 × 2 × 2 grid over width, dropout and weight decay, with 2 layers and a learning rate of 0.001. Each setting's two values are compared over two runs each.

  | Width | Dropout | Weight decay |
  |---|---|---|
  | 128 | 0.2 | 0 |
  | 256 | 0.4 | 0 |
  | 128 | 0.4 | 1e-5 |
  | 256 | 0.2 | 1e-5 |

  - Why weight decay stays in. The value that stopped the first runs, 3e-4, is Video_Games'. It is L2 inside Adam's gradient: the penalty on an item's embedding does not shrink with the catalogue, while the item's part of each step's gradient does. 1e-5 is that value divided by the ratio of the two catalogues. On Video_Games weight decay was the setting that moved SASRec most (.0194 without it, .0214 with the frozen configuration's).
- Round B, at round A's best: a learning rate of 0.0005, the rate of two of the published configurations; 4 layers. One more run if a setting's two values differ by more than the threshold in round A: that setting one step further in the favoured direction (width 512; dropout 0.1 or 0.5; weight decay 1e-4).
- If stage 0's times show that the full softmax cannot finish these runs under the cap, the sampled loss of 8.9-c (b) comes back as a choice, laid out before it is used.

**8.11-d The generative retriever.** The first runs' configuration: three levels of 256 codes and 1,024 collision codes, 4 + 4 layers of width 128, dropout 0.1, AdamW at 0.002 with weight decay 0.05, batches of 1,024, a warm-up of 2,500 steps and a cosine decay to zero.

- **Its length is set by the cap, and convergence is not claimed.**
  - Video_Games' model made 79 passes. 79 passes here are about 13 hours of an H100 a run.
  - The search's runs train 150,000 steps, about 8 passes and the first runs' length, at which the three seeds' kept models differ by .0001 at most.
  - The final configuration trains for the cap: about 300,000 steps at the first runs' speed, fewer for a slower shape.
  - No run stops early. Under a decay to zero the last evaluations differ by less than the movement between them, so the patience equals the number of evaluations.
  - The rung's result is its result at 4 H100-hours of training a seed. Whether its curve was still rising, read from the final run against its 150,000-step run, is stated with it.
  - An assumption, not tested: the order of the configurations at 150,000 steps is their order at the cap.
- Stage 0:
  - the error analysis of the first runs' seed 0 on all validation cases: at which code its misses happen and in collision groups of which size (`scripts/m2_genret.py slices --modal`). It is reported and changes no row;
  - the tokenizer fitted with four levels for seeds 0 to 2. The collision position becomes the smallest power of two that is at least 1.5 times the largest group, as 1,024 is for three levels (8.9-e);
  - 2,000 steps each of a decoder of 8 layers, of four levels, of width 256, and of batches of 4,096, for their times. Each shape's final length is set from its time. If batches of 4,096 train at least 1.5 times as many examples a second, round B gets one more run: its best configuration at batches of 4,096 for the same number of passes, with the rate scaled by the square root of the batch ratio.
- Round A, optimisation and regularisation. The first runs, at 0.002 with both regularisers, are its reference:

  | | Learning rate | Weight decay and dropout | Why |
  |---|---|---|---|
  | 1 | 0.001 | 0.05 and 0.1 | the first runs' validation rose only once their rate had decayed |
  | 2 | 0.0005 | 0.05 and 0.1 | the published runs use 0.0005 to 0.001 |
  | 3 | 0.001 | neither | the model does not fit its training data: 12.5 nats an item, above the 11.9 of the targets' counts (an ad hoc count, 8.10) |

- Round B, shape, at round A's best:

  | | Change | Why |
  |---|---|---|
  | 4 | a decoder of 8 layers | arXiv 2508.14910: the decoder deepens with the catalogue |
  | 5 | four levels of 256 codes | both large-catalogue sources use four; here 66% of the items share their first three codes, and the collision code carries nothing from the text |
  | 6 | width 256 with a feed-forward size of 2,048 | 4.2M parameters for 706K items; the two sources' widths are 128 and 640 |

  One more run if round A's best rate is 0.0005, the lowest tried: 0.00025.
- The beam width is chosen for the final configuration's seed 0 among 50, 100 and 200; a list always holds 50 items. By NDCG@10; widths that do not differ by the threshold are ordered by Recall@50. Each width's decoding time is reported with it. 200 is the widest tried, because three seeds of the test period take about 2 hours of an H100 at 200 beams; if it is chosen, that it lies on the edge is stated.
  - How it is applied, with the window's term of 8.11-j (`gvcr.m2.runs.window_scores` with `beam_widths`, `best_width`; built 2026-12-08). On the cases the run selected on, each width is decoded once and takes the β that suits it, the smaller on a tie. The widths whose NDCG@10 is less than the threshold behind the best are ordered by their Recall@50, and of two that are level there too the narrower is kept. All validation cases are then decoded with that width.
  - A wider beam is a longer list. A list's first 50 items after the term are what every metric and the error analysis read: a target further down is a miss.
  - The other seeds are decoded with the width seed 0 chose and scored at its β. Seed 0's record is not replaced by another choice while another seed's record follows it.
  - A record keeps three lists when the width is not the run's: the run's own (its 50 beams, no term), which must repeat the run's record; the chosen width's without the term; and the chosen width's with it.
  - Reported with each width: the seconds of its beam search over the selection cases, and those of its whole scoring with the ranking at seven βs.
  - The threshold is 8.11-a's, which names two values: .0003, and from the time the final configurations' seeds are in, twice the largest spread over seeds. The scoring takes it as a setting (`--not-apart`, .0003 unless given), and which of the two holds for this choice is stated with the choice.
  - Chosen (2026-12-09, 8.11-m): 200 beams with β 0.5. That width has the highest NDCG@10 and the highest Recall@50 of the three, so the choice is the same under either value of the threshold. It is the widest tried.
- Not searched: the number of heads and their size, the codebook's size, how collisions are numbered (8.8-b), the warm-up.

**8.11-e The content two-tower: where popularity comes from.** 8.10's third outcome leaves this as the rung's open point. With a correction the tower's lists are at the popularity rung's level (.0028 against .0029) and it finds no rare or unseen target. Without one it ranks without popularity. A reading, not a tested statement: an item's text says little about how often the item is bought.

- **(a) The towers learn relevance alone; the score adds a prior from the popularity rung's counts; the list on content alone is reported next to it (recommended).**
  - Training: in-batch candidates alone, no correction, in large batches. With the repository's loss this equals, apart from rounding, the corrected in-batch softmax of the score "cosine over temperature plus the item's log share": the correction and the prior cancel, so the towers are asked for little that a count can give. (Not for nothing: the batch's distinct targets are the candidates, so for the few most frequent items the towers still learn part of their popularity.)
  - Scoring: cosine over temperature plus β times the log of the item's add-one share in the popularity rung's window. That window is 365 days; over all training rows the popularity list is the weakest of the four tried on the tenth (.0017 against .0030).
  - β is a scoring setting. Every pass is scored on the tenth at β = 0, 0.25, 0.5, 0.75, 1, 1.5 and 2, and the pass and β with the best NDCG@10 are kept. β is fixed for a configuration from its seed 0.
  - What it changes, stated plainly. β is chosen on validation cases that are 85% seen, so it will be large, and the tuned list will rank an unseen item below a seen one of equal relevance: at β = 1, by 3.0 nats against an item with 20 rows in the window, which is 0.15 in cosine at temperature 0.05. The rung of 8.4 that can rank an unseen item would then be tuned not to. That is why the same models' lists at β = 0 are reported next to it, on validation and on the test period: the expectation about unseen targets of 8.5 moves to that line.
  - It amends 8.3-e (below) and adds a read of the test period (8.11-f).
- (b) The same towers and training, scored on content alone. 8.3-e stays as it is written, and the rung keeps the place 8.4 gives it. A guess from Video_Games' breakdown, where this training reaches .068 to .092 in every group: the best trained rung on unseen targets, and below popularity over all validation cases, where a reader will ask why it was not combined with the counts.
- (c) Popularity learned from the text, as now and as UniSRec does: a larger item tower and more passes, with the mixture correction, which gives the full softmax's loss in a fifth of its time. Nothing in the runs so far says it works here (18 passes, a flat validation curve), and no published run of it above 180K items was found. It would need a table of its own, laid out before its runs.
- (d) An id embedding next to the text. Rejected: 8.3-e excludes an input that only trained items have, and the rung would become a second SASRec.

*The amendment of 8.3-e that (a) needs.* 8.3-e says that no rung uses whether an item has training rows, "not as a feature, not as a prior", and that "a rung reaches unseen items only through what it computes from their content". Under (a) an unseen item's score holds a term computed from its count. The popularity rung and SASRec are not precedents: both give an item without rows no score at all, by the exception of 8.3-d. Proposed text, to be confirmed or refused: "A rung may add to its score a term computed from an item's number of training rows by one formula for every item. It may not give items without rows a term, a rule or places of their own, beyond the exception of 8.3-d." The reason 8.3-e gives stays met: such a term can only lower a new item.

- Stage 0, under (a) or (b):
  - no training: the uncorrected checkpoints of 8.10 on both categories, and the untrained text-neighbour list, scored with the prior at every β on validation. If the uncorrected towers with the prior are not above the corrected tower (.0028 on Home_and_Kitchen), the choice among (a), (b) and (c) is put again with those numbers;
  - one run with batches of 16,384, to its stop. If at β = 0 it is below the untrained list in every group of training rows, as the run with 1,023 candidates was, round A is not run as written: the result is reported and the table laid out again.
- Round A, relevance alone, at most 60 passes with a patience of 10:

  | | Configuration |
  |---|---|
  | 1 | batches of 4,096 |
  | 2 | batches of 16,384 (stage 0's run) |
  | 3 | 16,384; the query is the GRU's output plus the tower vector of the last history item, the GRU's part starting at zero |
  | 4 | 16,384; towers twice as wide (output 256, GRU 512, item tower 1,024) |

  - Why row 3: the untrained list reads only the last history item and is ahead of every trained variant outside the targets with 20 or more rows.
- Round B, at round A's best: temperature 0.1, the direction Video_Games' tuning favoured; a learning rate of 0.003, for a run that makes 1,135 steps a pass. Round A's rows 3 and 4 are level, and each gets both changes: four runs (8.11-k).
- A patience of 5 followed the movement between passes in the first runs (`WORKLOG.md`, 2026-12-07), hence 10.
- Not searched: the query tower's kind (M1's GRU), the text encoder, the own-user rule.

**8.11-f Reference lines, the baselines, and what is not measured.**

- The untrained text-neighbour list.
  - **(a) A reference line under both of Home_and_Kitchen's tables, validation and test (recommended).** It has no setting, like the random line. Its test-period evaluation is one logged read, made with the final step. 8.3-i names two kinds of reads of a test period; this is a third and is confirmed here or not. Video_Games' test period stays closed (8.10), so its line is on validation only.
  - (b) On validation only, for both categories.
- Co-visitation's window. Its second search on the tenth followed the edge of the recency decay and not that of the window: the best of `home` had the larger window, 50, and `home2` kept 20 (8.9-e). Windows of 50 and 100 at the chosen recency decay are scored on the tenth before the gate is read, so that the bar the trained rungs are held to is itself tuned. A few minutes of a GPU.
- The history cap stays 20 (8.9-b).
  - **(a) What it costs is not measured, and is stated as a limit (recommended).** Every rung reads the same cut history. A measurement on one rung would say little about the others, costs a full run, and needs about 29 GB of host memory to build SASRec's inputs at a cap of 50 against the 32 GiB its container has.
  - (b) Measured once: SASRec's final configuration at a cap of 50, seed 0, on validation. About $15.
  - (c) The cap as a searched setting. Rejected: the decoder's attention costs about six times as much at 50 (8.9-b), and every rung would be tuned twice.

**8.11-g What it needs in the code.** Every new setting is optional, so that a configuration without it keeps its hash and the first runs' checkpoints are found by name.

- Built (2026-12-07):
  - SASRec: TF32 products as a setting.
  - The decoder (core module): a depth for the decoder apart from the encoder's (`dec_layers`).
  - The content tower (core module): the prior and β in its scoring (`prior_betas`), each β keeping its own best pass, a later seed reporting at the β its seed 0 kept (`prior_beta`), both lists in the error analysis; the query's sum with the last item's vector (`query_skip`).
  - Home_and_Kitchen's rounds as named lists of variants (`[rounds.*]`, `--round NAME`).
- Built (2026-12-08): the beam width as a scoring setting, outside the name of a checkpoint (8.11-d: `window_scores(..., beam_widths=...)`, `scripts/m2_genret.py window --beam-widths 50 100 200`). It is in the run functions: the search itself (`gvcr.m2.beam`) takes its width as an argument already and is as it was, so no core module changes. The remote scoring also keeps its record on the volume, so that a launcher that ended does not cost a second scoring.
- Built (2026-12-09), no core module changed:
  - The error analysis of the list a SASRec or decoder configuration reports (`sasrec_slices` with `beta`, `genret_slices` with `beta` and `beams`; `scripts/m2_sasrec.py slices --modal --window`, and the same for `m2_genret.py`): the weight, and the decoder's beam width, are read from seed 0's record, and an analysis is written only if it repeats the seed's own record of that list (`write_window_slices`). The decoder's beams are read part by part as they are decoded: the 200 beams of every validation case do not fit a container's memory at once.
  - The final step's lists (8.11-n): the content tower's prior, the window's term for SASRec and the decoder with the decoder's beam width, each list also without what it adds, and the untrained list as a reference line, every one an entry of the held-out log. The local test path of a content tower (`run_content_test`, used for Video_Games) still refuses a prior: no category is tested there with one.

**8.11-h What it costs.** Estimates, from the first runs' times and bill (an H100 at about $5 an hour all told; a SASRec run $9 to $15, a decoder run of 150,000 steps $10 to $15 and of the cap about $22, a content run $3 to $7). Each stage's actual cost is reported with its results.

| | Stage 0 | Round A | Round B | Final seeds | In all |
|---|---|---|---|---|---|
| SASRec | $4 | $36 to $60 | $18 to $45 | $18 to $30 | $76 to $139 |
| Generative retriever | $8 | $32 | $39 to $58 | $68 | $147 to $166 |
| Content two-tower | $5 | $9 to $21 | $6 to $14 | $6 to $14 | $26 to $54 |
| Co-visitation's window, error analyses, the test period | | | | | about $25 |
| | | | | | **$275 to $385** |

- The low end is runs that stop early with no extra run; the high end has every extra run the rules allow.
- The checkpoint has spent about $80 of its $150. With this protocol it ends between about $355 and $465.
- Modal's own ceiling leaves about $175 (an estimate), and checkpoints 4 and 5 are planned at $110. Neither this protocol nor option (b) of 8.11-b ($170 to $225) fits under the ceiling together with those two. Stage 0 and round A cost about $95 to $130. The ceiling is read again before round B. Read on 2026-12-07, during round A: it has been raised to $1,000 and leaves $537, so the rest of this protocol and the two later checkpoints fit under it.
- Wall-clock, with a rung's runs side by side: stage 0 about an hour; rounds A and B three to four hours each; the final seeds about four and a half; the last steps about two and a half. About 15 hours of running, and the reports between.

Rejected ways to make it cheaper: Electronics as the headline (8.9-e; the larger catalogue is the point of the milestone); two seeds; a decoder trained for less than the cap in its final runs under option (a), since it is the rung furthest from fitting.


**8.11-i Stage 0 (2026-12-07).** Validation only. Records: `results/m2/valid/`, `results/m2/slices/`, `results/m2/codes/`, `results/m2/prior/`.

- **Co-visitation's window** (the tenth, NDCG@10; `scripts/m2_baselines.py valid covisit --grid home3 --modal`): .00397 with a window of 50 and .00396 with 100, against .00398 for the chosen 20. The configuration stays, and so does the gate's bar.
- **SASRec's times**, one epoch each in TF32 (`--round pilot`):

  | Width | An epoch | 30 epochs | NDCG@10 and Recall@50 after one epoch, all validation cases |
  |---|---|---|---|
  | 128 | 272 s | 2.3 hours | .0031, .0171 |
  | 256 | 403 s | 3.4 hours | .0030, .0166 |

  Both widths fit the cap with 30 epochs, so round A runs as written. One epoch without weight decay is already above the first runs' final .0027.
- **The first decoder's misses** (seed 0, all validation cases; `results/m2/slices/genret-56170c3a61-seed0.json`). Of the seen cases it misses, 75.1% have no listed item with the target's first code, 18.5% none with its first two, 4.9% none with its first three, and 1.5% hold the three and not the item. Where the first code is not listed, the model ranks it 31st or lower of 256 in 73% of the cases. By the target's training rows its Recall@50 is .0001, .0002, .0003 and .0250. It misses at the first code, where a list is decided, and hardly at the collision code. That speaks against expecting much of four levels (row 5), which shorten the collision groups; the row stays as fixed, and round B is read with this in mind.
- **Four levels.** 30% of the validation catalogue's items share their first four codes, against 66% for three. The largest groups hold 214, 197 and 151 items (seeds 0 to 2), so the collision position gets 512 codes.
- **The decoder's times**, 2,000 steps with two evaluations on the tenth (`--round pilot`, `pilot_depth`, `pilot_levels`):

  | Shape | Seconds | Parameters | Steps under the cap (an estimate) |
  |---|---|---|---|
  | the first runs' | 182 | 4.2M | 300,000 |
  | width 256, feed-forward 2,048 | 205 | 12.5M | 260,000 |
  | four levels | 222 | 4.1M | 240,000 |
  | a decoder of 8 layers | 277 | 6.3M | 200,000 |
  | batches of 4,096 | 337, for four times the examples | 4.2M | |

  Batches of 4,096 train about 1.4 times as many examples a second, below the 1.5 that 8.11-d asks: no run at that batch size. (An evaluation on the tenth takes about 51 s and a step of the first shape 40 ms, from the first runs' two records: 2,000 steps with 2 evaluations in 182 s, 150,000 with 15 in 6,803 s.)
- **The prior, with nothing trained** (`scripts/m2_content.py prior --modal`; all validation cases; NDCG@10, Recall@50, and Recall@50 on unseen targets). The towers are the uncorrected ones of 8.10: Video_Games' seed 0 trained to its stop, Home_and_Kitchen's trained two passes with 1,023 candidates.

  | β | Video_Games: tower | untrained list | Home_and_Kitchen: tower | untrained list |
  |---|---|---|---|---|
  | 0 | .0125, .0832, .0723 | .0100, .0606, .0561 | .0004, .0032, .0031 | .0018, .0086, .0093 |
  | 0.25 | .0190, .1104, .0481 | .0150, .0878, .0284 | .0026, .0141, .0002 | .0033, .0161, .0007 |
  | 0.5 | .0234, .1252, .0255 | .0178, .1030, .0080 | .0034, .0191, .0000 | .0032, .0169, .0000 |
  | 0.75 | .0254, .1307, .0125 | .0182, .1067, .0018 | .0037, .0210, .0000 | .0031, .0175, .0000 |
  | 1 | .0258, .1323, .0074 | .0183, .1010, .0000 | .0038, .0214, .0000 | .0031, .0178, .0000 |
  | 1.5 | .0253, .1285, .0033 | .0176, .0924, .0000 | .0037, .0205, .0000 | .0032, .0178, .0000 |
  | 2 | .0240, .1211, .0003 | .0169, .0867, .0000 | .0035, .0196, .0000 | .0032, .0175, .0000 |

  - With the prior at β = 1 the uncorrected towers are above the corrected ones: .0258 against .0209 ± .0006 on Video_Games, where SASRec has .0214, and .0038 against .0028 on Home_and_Kitchen, where popularity has .0029 and co-visitation .0041. By the rule of 8.11-e the choice of (a) stands.
  - The best β is 1 for both towers, the value the training fits.
  - As stated in 8.11-e, the tuned list drops the unseen targets: at β = 1 their Recall@50 is .0074 on Video_Games and nothing on Home_and_Kitchen. The list at β = 0 keeps them.
  - The untrained list with the prior, which has no trained parameter, reaches .0183 on Video_Games and .0033 on Home_and_Kitchen.
- **How much of that is the window.** The same towers with the prior counted over all training rows (`--days 0`), each at its best β:

  | | No prior | Prior over all training rows | Prior over the popularity rung's window | The corrected tower |
  |---|---|---|---|---|
  | Video_Games (window: 90 days) | .0125 | .0198 (β 0.5) | .0258 (β 1) | .0209 ± .0006 |
  | Home_and_Kitchen (window: 365 days) | .0004 | .0034 (β 1) | .0038 (β 1) | .0028 |

  - On Video_Games a prior over all training rows only brings the uncorrected tower level with the corrected one. What lifts it above is that the counts are recent. On Home_and_Kitchen the supplied counts help by themselves, and their recency adds to it.
  - The corrected tower, SASRec and the decoder learn an item's frequency over the whole training period. The popularity rung's window is what tells that recent counts predict the next period better (.0030 against .0017 on the tenth for 365 days against all rows). A rung with the prior has that information and the other trained rungs do not.
  - **Whether the other trained rungs get the same counts: decided 2026-12-07, (a).** How SASRec's and the decoder's lists take the term is laid out in 8.11-j before it is built. Options:
    - **(a) Every trained rung may add the window's counts at scoring (recommended).** For SASRec and the decoder, whose scores already hold the whole period's frequency, the term is β times the difference of the two log shares, the window's less the whole period's, with β chosen on the tenth for the kept model, 0 included. It costs no training. It needs code for the two rungs' validation and test scoring.
    - (b) As decided so far: the content two-tower alone has the prior. The table above is reported next to its result, and the comparison with the other rungs is read with it.
    - (c) The content two-tower's prior over all training rows. No trained rung then has the window; the popularity rung keeps it.
- **The content two-tower's pilot** (`--round pilot`: relevance alone, batches of 16,384, the prior at seven βs after every pass; seed 0; `results/m2/valid/content-714ed97725-seed0.json`, `results/m2/slices/content-714ed97725-seed0.json`). It trained its 60 passes in 109 minutes on an H100 and was not stopped early. All validation cases, with Recall@50 by the target's training rows:

  | | NDCG@10 | Recall@50 | none | 1 to 4 | 5 to 19 | 20 or more |
  |---|---|---|---|---|---|---|
  | Share of the cases | | | 14.9% | 8.5% | 15.5% | 61.1% |
  | The pilot with the prior (β = 0.5, pass 35) | .0044 | .0238 | .0002 | .0013 | .0034 | .0378 |
  | The pilot on content alone (β = 0, pass 47) | .0020 | .0090 | .0049 | .0063 | .0069 | .0110 |
  | The untrained text-neighbour list | .0018 | .0086 | .0093 | .0095 | .0102 | .0079 |
  | The corrected tower of the first runs, seed 0 | .0027 | .0156 | .0004 | .0001 | .0002 | .0253 |
  | The first decoder, seed 0 | .0033 | .0153 | .0001 | .0002 | .0003 | .0250 |

  - With the prior it is the first trained list above co-visitation over all validation cases: .0044 against .0041 in NDCG@10, which is the threshold of 8.11-a and no more, and .0238 against .0149 in Recall@50 (popularity: .0029, .0156). Its gain is on targets with 20 or more training rows. It finds a few targets with fewer, and almost no unseen one (a random list of 50 unseen items finds .0007 of them).
  - The kept β is 0.5, where the towers trained with 1,023 candidates were best at 1. A reading, not a tested statement: an item is among the candidates of most batches once its share of the training targets is above one in the batch's positions, which is about 1,100 targets a pass at 16,384 positions and about 18,000 at 1,024. With the larger batches the towers learn part of the popularity of many more items themselves, as the note on the candidates in 8.11-e says.
  - On content alone it is level with the untrained list over all cases. It is below that list in the three groups with fewer than 20 training rows, unseen targets included, and above it only with 20 or more. The rule of 8.11-e asks for every group, so round A is run as written. In three groups of four, 60 passes of training on relevance alone have not made the towers rank a target better than the text vectors do untrained. Row 3 of round A is the row aimed at that.
  - The stop did not work as meant. Each β keeps its own best and any of them resets the patience; with seven βs the run never went ten passes without one of them improving, and it trained to its cap. On the tenth the kept β's value was .00442 at pass 18, .00446 at pass 30 and .00448 at pass 35. A replay of the recorded curve: a cap of 30 passes keeps .00446 in half the time; a patience of 10 read on the best value alone stops after pass 45 with the same kept pass.
  - The run cost about $9, against the $3 to $7 that 8.11-h takes for a content run.
  - **How long a content run trains: decided 2026-12-07, (b), the rule as it was.** The pilot's record is row 2 of round A. At about $9 a run and more for the slower rows, the rung is expected to cost $70 to $100 in all, against the $26 to $54 of 8.11-h.
    - **(a) At most 30 passes for every content run of rounds A and B and of the final seeds; the pilot's configuration is run again at 30 passes next to round A's rows, so that the four rows follow one rule (recommended).** About half the cost of a run. What it gives up, by the pilot's curve: .00002 of NDCG@10 on the tenth at the kept β, against a threshold of .0003. A guess: a row with smaller batches makes more steps a pass and needs fewer passes; nothing measured says what wider towers need.
    - (b) As decided: at most 60 passes with a patience of 10, which will rarely stop a run. A content run then costs about $9, more for the rows with smaller batches or wider towers, and the rung about twice what 8.11-h lists. The pilot's record stands as row 2.
    - (c) The patience is read on the best value alone, a change in the training loop (core module). By the replay it saves a quarter of a run.
- **What stage 0 changes in round A:** nothing in the three tables, which run as fixed. For the decoder's final configuration the steps under the cap are those of the table above. The two points it left open are decided above: every trained rung may add the window's counts at scoring, and a content run keeps its 60 passes.

**8.11-j The window's term for SASRec and the decoder (decided 2026-12-07: every recommendation).** 8.11-i decided that every trained rung may add the popularity rung's window counts at scoring. For the content two-tower that is the prior of 8.11-e. For the other two this says what is added, where, how β is chosen and what is compared. No number below comes from it.

- **The term.** For an item with c_w training rows in the window (365 days) and c_all in the whole training period, d = log((c_w + 1) / (c_all + 1)): the difference of the two add-one log shares, less a constant that moves no rank. The score is the model's score plus β·d.
  - Both models' scores are log-probabilities fitted to the whole period's targets. By Bayes' rule, P_new(item | history) is proportional to P_old(item | history) · P_new(item) / P_old(item) when P(history | item) is unchanged, so β = 1 is the correction for a changed item distribution, with the window's shares as the estimate of the new one.
  - With it the three trained rungs rank by the same kind of score: the content two-tower's is relevance plus β times the window's log share; SASRec's and the decoder's become, at β = 1, their own score less the whole period's log share plus the window's.
  - d is at most 0. It is 0 for an item whose rows all lie in the window, and it lowers an item the more of its rows are older.
- **β.** The content two-tower's grid: 0, 0.25, 0.5, 0.75, 1, 1.5 and 2. It is chosen on the tenth by NDCG@10 for the model a run kept, the smaller β on a tie. β = 0 is the model's own list, which stays the run's record. A configuration's β is fixed from its seed 0.
- **Where it enters.**
  - SASRec: added to the logits before the ranking. An item without training rows has no logit and stays unlisted (8.3-d).
  - The decoder:
    - **(a) Added to the scores of the items the beam search lists, before they are ranked and cut to 50 (recommended).** The search is unchanged. With 50 beams the term can only reorder a list; with 100 or 200 it can also change which 50 items the list holds. So for the final configuration's seed 0 the beam width and β are chosen together, on the tenth, from the three decodings of 8.11-d. In the rounds a row is decoded with 50 beams, as now.
    - (b) Inside the search: every prefix is also scored by the items below it. It can bring an item into the beam that the model alone would drop. It changes the search loop and its cache, and it is exact only for β = 1. Nothing measured says where the term would act: the first decoder's misses are at the first code (8.11-i), which holds thousands of items each.
- **What is compared in rounds A and B.**
  - **(a) Every kept model at its best β, the three rungs alike (recommended).** After a run ends, one scoring job: the tenth at the seven βs, then all validation cases at the β kept. The gate of 8.11-b reads these numbers, and each is reported next to the model's own. An estimate from the first runs' decoding speed: about $1 a model for the decoder and less for SASRec, about $10 for both rungs over the whole search.
  - (b) The rows of a round are compared at β = 0, and the term is chosen for a rung's final configuration only. A few dollars less. The content two-tower's rows would then be compared with their prior and the other rungs' rows without one.
- **An item without training rows, and what 8.3-e says.** The amendment of 8.3-e ends: "such a term can only lower a new item". That holds for the content two-tower's prior and not for d: an item without rows has d = 0, the term's highest value, as every item whose rows all lie in the window has. For SASRec nothing follows, since it lists no such item. In a decoder's list an unseen item moves up against older items, and in this catalogue an unseen item is one that is about to be bought (8.3-d).
  - **(a) The difference, as decided in 8.11-i (recommended).** 8.3-e's sentence is reworded to say so: the content two-tower's prior can only lower a new item, and the window's term gives an item without rows the value of any item whose rows all lie in the window. The decoder's results on unseen targets are reported at β = 0 next to its tuned list, as the content two-tower's are. An expectation, marked as a guess: the gain on unseen targets is small, because the first decoder's lists hold almost none of them (Recall@50 .0001, 8.11-i).
  - (b) The window's log share alone for every rung, which is the content two-tower's prior. 8.3-e stays as amended. SASRec's and the decoder's scores would then hold an item's frequency twice, once learned over the whole period and once added from the window.
- **What differs from the content two-tower, stated as a limit.** The content two-tower keeps a pass for every β. SASRec and the decoder choose β for the one model that their own list kept, because their runs are trained before the term exists. By the content pilot's curve the difference is small: at β = 0.5 the pass kept for β = 0 reads .00442 on the tenth and the best pass .00448.
- **Records and tables.** A run's validation record is unchanged. The term's scores are a record of their own (`results/m2/window/`), named by the run's hash, seed and window: the seven values on the tenth, the β kept, the metrics over all validation cases at it, and at β = 0 the same numbers as the run's record, which the job checks. The validation table shows both lines for every trained rung.
- **A first check, before round A's models are scored** (2026-12-07; `results/m2/window/`). Kept models that existed already were scored with the term: SASRec's two of stage 0, trained one epoch (`--round pilot`), and the first decoder (`56170c3a61`, seed 0). The first runs' SASRec cannot be named any more, since its section has changed. Whether the term helps these two rungs at all was a guess: the evidence was the content two-tower's, where the window added .0004 on Home_and_Kitchen and .0060 on Video_Games over a prior from all training rows.

  | Model | NDCG@10 on the tenth at β = 0, 0.25, 0.5, 0.75, 1, 1.5, 2 | β kept | All validation cases, NDCG@10 and Recall@50: its own list, with the term |
  |---|---|---|---|
  | SASRec, width 128, one epoch | .00309, .00303, .00292, .00279, .00269, .00244, .00218 | 0 | .0031, .0171 |
  | SASRec, width 256, one epoch | .00301, .00298, .00288, .00276, .00266, .00241, .00211 | 0 | .0030, .0166 |
  | The first decoder, 50 beams | .00328, .00363, .00383, .00388, .00387, .00368, .00345 | 0.75 | .0033, .0153; .0039, .0153 |

  - The guess was wrong for SASRec: for both models every positive weight is below β = 0, and the more the further. These are models of one epoch; round A's are scored when they end.
  - The term improves the order of the decoder's lists: NDCG@10 .0033 to .0039 over all validation cases. With 50 beams it cannot change which items a list holds, and Recall@50 does not move. Its Recall@50 on unseen targets stays .0001.
  - Each list at β = 0 repeats its run's record with a difference of 0 in every metric, scored on an H100 for runs of an H200 (SASRec) and an H100 (the decoder).
  - A SASRec scoring took about half an hour from its launch and the decoder's about three quarters, much of it waiting for a GPU while round A's ten runs held them. On round A's models (8.11-k) a scoring takes about 6 minutes for SASRec and about 11 for the decoder, which is the estimate above.
- **In the code.**
  - Built (2026-12-07): d as a function of the training rows (`gvcr.m2.runs.window_term`); the scoring job and its record (`gvcr.m2.runs.window_scores`, `scripts/m2_sasrec.py window`, `scripts/m2_genret.py window`). The decoder's listed items take the term through `gvcr.m2.harness.evaluate_offsets`, in the harness's form of a list (8.3-f): one decoding of the cases for every β, and no change to the search or to any core module. SASRec is scored once a β, because a case with nothing to read is ranked by popularity (8.4-a) and does not take the term. The term stays out of SASRec's own module, whose source is part of the digest an unfinished run is resumed under.
  - What a record is held to before it is written (`check_window_scores`), after a review of the first version found that none of it was: the run has finished; its validation record is here and describes the scored checkpoint (its digest); the list at β = 0 repeats that record in every metric of all, seen and unseen cases to within .00001; a seed other than 0 was scored at the β its seed 0 chose, which is read from seed 0's record and never typed.
  - Built (2026-12-09): for the final step, the two rungs' β, and the decoder's beam width, in the test path and in the held-out log's configuration, so that a list with the term is one evaluated configuration (8.11-g, 8.11-n); and the validation table's two lines for a rung from `results/m2/window/` (`gvcr.m2.report.valid_ladder`). The beam width's choice together with β is built (8.11-d).
  - Still to build: the notebooks' cells for the scoring, with the checkpoint's tables.

**8.11-k Round A (2026-12-08).** Validation only, seed 0, all validation cases; the pass, epoch or step of a run is kept on the tenth. Ten runs on H100s from commit `0435057` (`--round a`), and the content pilot of 8.11-i as the content rung's row 2. Records: `results/m2/valid/`, `results/m2/window/`, `results/m2/slices/`. Every list at β = 0 of a window record repeats its run's record with a difference of 0.

- **SASRec.** Every run was stopped by its patience of 6.

  | | Width | Dropout | Weight decay | Best epoch | Minutes | NDCG@10, Recall@50 | β | With the term |
  |---|---|---|---|---|---|---|---|---|
  | 1 | 128 | 0.2 | 0 | 3 of 9 | 50 | .00371, .0196 | 0.25 | .00370, .0198 |
  | 2 | 256 | 0.4 | 0 | 9 of 15 | 118 | .00314, .0170 | 0 | .00314, .0170 |
  | 3 | 128 | 0.4 | 1e-5 | 20 of 26 | 148 | .00359, .0193 | 0.25 | .00359, .0195 |
  | 4 | 256 | 0.2 | 1e-5 | 18 of 24 | 191 | .00401, .0207 | 0.25 | .00401, .0210 |

  - Row 4 is the best, and it is level with co-visitation (.00411) and not above it.
  - Each setting's two values over two runs each: dropout 0.2 is ahead of 0.4 by .0005 and weight decay 1e-5 of none by .0004, both more than the threshold; the widths do not differ (.0001).
  - Without weight decay the validation value falls from its third epoch (row 1) while the training loss goes on falling; with 1e-5 the loss settles and the value holds.
  - The window's term changes nothing for SASRec: where a β of 0.25 is kept, NDCG@10 over all cases moves by .00002 at most, down in one row and up in two, and Recall@50 rises by .0002. The first check's two models said the same (8.11-j).
- **The generative retriever.** 150,000 steps each, 50 beams; no run stops early.

  | | Learning rate | Weight decay and dropout | Last training loss | NDCG@10, Recall@50 | β | With the term |
  |---|---|---|---|---|---|---|
  | the first runs | 0.002 | 0.05 and 0.1 | 3.13 | .00326, .0153 | 0.75 | .00389, .0153 |
  | 1 | 0.001 | 0.05 and 0.1 | 3.14 | .00339, .0157 | 0.75 | .00395, .0157 |
  | 2 | 0.0005 | 0.05 and 0.1 | 3.15 | .00335, .0155 | 0.75 | .00388, .0155 |
  | 3 | 0.001 | neither | 2.89 | .00424, .0187 | 0.75 | .00454, .0187 |

  - The regularisers were what held it back, not the learning rate: without them the training loss is lower by a quarter of a nat and the list is ahead by .0009 before the term and .0006 with it. The two rates with the regularisers are level with the first runs.
  - Every curve is still rising at its end: the kept step is the last or the one before.
  - The term adds .0003 to row 3 and .0005 to .0006 to the others, by the order inside the list alone: with 50 beams Recall@50 cannot move. With it row 3 is above co-visitation by .0004.
  - By the target's training rows, row 3 with the term: Recall@50 .0000, .0001, .0005 and .0304. It finds targets with 20 or more training rows and no other, as before.
- **The content two-tower**, relevance alone with the prior of 8.11-e. Rows 1, 3 and 4 were stopped by the patience of 10, so the reading of 8.11-i, that it would rarely stop a run, was wrong.

  | | Configuration | Passes | Minutes | β | NDCG@10, Recall@50 | On content alone | Alone, Recall@50 by the target's training rows: none, 1 to 4, 5 to 19, 20 or more |
  |---|---|---|---|---|---|---|---|
  | 1 | batches of 4,096 | 58 | 88 | 0.75 | .00455, .0240 | .00102, .0059 | .0046, .0059, .0065, .0061 |
  | 2 | batches of 16,384 (the pilot) | 60 | 109 | 0.5 | .00442, .0238 | .00197, .0090 | .0049, .0063, .0069, .0110 |
  | 3 | 16,384; the query plus the last history item's vector | 45 | 70 | 0.5 | .00460, .0245 | .00220, .0101 | .0055, .0069, .0077, .0122 |
  | 4 | 16,384; towers twice as wide | 34 | 64 | 0.5 | .00459, .0242 | .00199, .0093 | .0048, .0065, .0072, .0113 |
  | | The untrained text-neighbour list | | | | | .00175, .0086 | .0093, .0095, .0102, .0079 |

  - With the prior the four rows lie within .0002 of each other, which is less than the threshold: by 8.11-a none is ahead. All four are above co-visitation, rows 3 and 4 by .0005.
  - With the prior every row finds targets with 20 or more training rows (.038 to .039) and almost no unseen one.
  - On content alone row 3 is the best in every group, and row 1, with the smaller batches, the weakest by far on targets with 20 or more rows. No row reaches the untrained list on a target with fewer than 20 rows: the query's sum with the last item's vector, the row aimed at that, closes about a seventh of the gap on unseen targets (.0055 against .0049 and .0093).
- **The rungs' best rows against the two baselines** (NDCG@10, Recall@50): popularity .0029, .0156; co-visitation .0041, .0149; SASRec .0040, .0210; the generative retriever .0045, .0187; the content two-tower .0046, .0242 to .0245 (rows 4 and 3). The gate of 8.11-b is read after round B.
- **What the rules of 8.11 give for round B.**
  - SASRec (8.11-c), at row 4: a learning rate of 0.0005; 4 layers; and one more run for each setting whose two values differ by more than the threshold, one step further: dropout 0.1, and weight decay 1e-4. Four runs. An epoch with 4 layers is timed first, so that its run gets the number of epochs that fits the cap.
    - Timed on 2026-12-08 (`--round pilot_layers`): 562 s on an H100, so the row with 4 layers gets 25 epochs, 3.9 hours.
    - Round A's runs with 2 layers took 470 to 477 s an epoch at width 256 and 331 to 341 s at width 128, on H100s. Stage 0's 403 s and 272 s (8.11-i) were measured on H200s, which Modal gave for the same request. At round A's times 30 epochs at width 256 are 3.9 to 4.0 hours, still inside the cap.
  - The generative retriever (8.11-d), at row 3: a decoder of 8 layers; four levels of 256 codes; width 256 with a feed-forward size of 2,048. Three runs. No run at a lower rate, since the best rate is not the lowest tried.
  - The content two-tower (8.11-e): temperature 0.1; a learning rate of 0.003. Each at both of its level rows, 3 and 4 (decided below): four runs.
  - **Which content row is carried on: decided 2026-12-08, (c), both.** With the prior the four rows do not differ, and 8.11-a as it then stood took the one that had trained in less time, row 4. What the records say of rows 3 and 4, read for this decision:

    | | Row 3 (the query plus the last item's vector) | Row 4 (towers twice as wide) |
    |---|---|---|
    | With the prior: NDCG@10, Recall@50 | .00460, .0245 | .00459, .0242 |
    | On content alone: NDCG@10; Recall@50 on unseen targets | .00220; .0055 | .00199; .0048 |
    | Mean of the passes from the 15th on, on the tenth: with the prior; on content alone | .00451; .00189 | .00457; .00189 |
    | Trained parameters; numbers in an item's vector | 0.79M; 128 | 2.36M; 256 |
    | Seconds a pass, in the same launch and code | 93 | 113 |
    | Passes and minutes to its stop | 45, 70 | 34, 64 |

    - With the prior the two rows are level in every group of the target's training rows and of the history's length: .0001 apart at most.
    - Both curves are flat from about their 15th pass, inside the movement between passes (a standard deviation of .00005 to .00006 with the prior). Row 4's last improvement at any β came at pass 24 and row 3's at pass 35, so their patience ended 11 passes apart. The 6 minutes are where the stop fell; a pass of row 4 takes a fifth longer. (The means over passes are an ad hoc computation over the two records' curves, not a recorded result.)
    - On content alone row 3's kept model is ahead in every group, by 7% to 26% in NDCG@10. Over all cases that is .0002, less than the threshold, and the two rows' passes have the same mean: row 3's kept pass is the highest of a curve that moves more between passes.
    - (a) Row 4, by the rule as it stood. Nothing in the protocol changes. The rung is then tuned further on the configuration with three times the parameters, picked by where its stop fell.
    - (b) Row 3, with the rule for configurations that do not differ amended (8.11-a): the quicker of two level configurations, a third of the other's size. Whether one of round B's changes suits the wide towers better is then not tried.
    - **(c) Both rows, each with round B's two changes, and the rule of 8.11-a amended before the results (recommended).**
      - Four runs in place of two: about $13 to $22 more and no more time.
      - The two architectures are compared under three settings, and each of round B's changes over two runs, as each of SASRec's settings was in round A.
      - It can show a difference of the threshold or more. If the rows are level under every setting it says so again, and the amended rule picks.
      - The rung then has eight configurations, against the decoder's six and SASRec's eight. The extra runs are on the classical side, whose under-tuning is the fault this comparison has most to avoid; the counts are reported with the results.
    - When this point was first laid out, (a) was the recommended option, because the rule was fixed before the runs. That weighs little here: the choice is between configurations that are level on the selection metric, so it cannot raise the number the rung reports; it gives no rung an advantage in the comparison; and it reads nothing of the test period.

**8.11-l Round B (2026-12-08).** Validation only, seed 0, all validation cases; the pass, epoch or step of a run is kept on the tenth. Eleven runs on H100s from commits `953bf52` and `84d6b2c` (`--round b`; single rows through `--variants`). Records: `results/m2/valid/`, `results/m2/window/`, `results/m2/slices/`. Every list at β = 0 of a window record repeats its run's record with a difference of 0, and every slices record repeats its run's metrics.

- **Interrupted runs.** Every container was stopped at 15:37 UTC, and the seven runs that had not finished went on from their checkpoints at 20:07 UTC. Two runs had been preempted before that and went on by themselves: the SASRec row with 4 layers after its epoch 4, and the content row with wide towers and temperature 0.1 after its pass 15. A resumed run's record lists its segments, all under one digest of the training code; its seconds are those of its last segment. The content run that was stopped after its pass 24 had saved pass 23: it ran pass 24 again and logged the loss it had logged the first time, 8.9720.
- **SASRec**, at round A's row 4 (width 256, dropout 0.2, weight decay 1e-5, a learning rate of 0.001, 2 layers). Every run was stopped by its patience, the row with 4 layers after 20 of its 25 epochs.

  | | Change from row A4 | Best epoch | NDCG@10, Recall@50 | β | With the term |
  |---|---|---|---|---|---|
  | A4 | none (round A's row 4) | 18 of 24 | .00401, .0207 | 0.25 | .00401, .0210 |
  | 1 | a learning rate of 0.0005 | 5 of 11 | .00405, .0212 | 0 | .00405, .0212 |
  | 2 | dropout 0.1 | 8 of 14 | .00406, .0212 | 0.25 | .00409, .0214 |
  | 3 | weight decay 1e-4 | 8 of 14 | .00324, .0174 | 0.25 | .00326, .0178 |
  | 4 | 4 layers, at most 25 epochs | 14 of 20 | .00383, .0204 | 0.25 | .00385, .0206 |

  - No change lifts it. A learning rate of 0.0005 and dropout 0.1 leave it within .0001 of row A4, 4 layers are .0002 below it, and ten times the weight decay costs .0008. With the term rows A4, 1 and 2 stand at .00401 to .00409: level with co-visitation (.00411) and not above it.
  - At a rate of 0.0005 the training loss goes on falling (10.95 after 11 epochs, where row A4 settles at 11.34) and the validation value falls from its fifth epoch, as it did without weight decay in round A: the lower rate fits the training rows more closely and ranks the validation cases no better.
  - The term changes little here too: a weight of 0.25 at most is kept, and NDCG@10 moves by .00003 at most.
  - An epoch takes 472 to 489 s with 2 layers and 557 s with 4.
- **The generative retriever**, at round A's row 3 (a learning rate of 0.001, neither regulariser; three levels, 4 + 4 layers of width 128). 150,000 steps each, 50 beams.

  | | Change from row A3 | Parameters | Seconds for 10,000 steps | Last training loss | NDCG@10, Recall@50 | β | With the term |
  |---|---|---|---|---|---|---|---|
  | A3 | none (round A's row 3) | 4.2M | 429 | 2.89 | .00424, .0187 | 0.75 | .00454, .0187 |
  | 4 | a decoder of 8 layers | 6.3M | 540 | 2.85 | .00443, .0195 | 0.5 | .00472, .0195 |
  | 5 | four levels of 256 codes and 512 collision codes | 4.1M | 466 | 2.42 | .00415, .0181 | 0.5 | .00451, .0181 |
  | 6 | width 256 with a feed-forward size of 2,048 | 12.5M | 532 | 2.81 | .00469, .0203 | 0.5 | .00494, .0203 |

  - Width is the change that counts: row 6 is ahead of row A3 by .00040 with the term and by .00044 without it. The deeper decoder adds .0002, less than the threshold. Four levels change nothing (.00451 against .00454), as the first decoder's misses led to expect (8.11-i).
  - The loss is a mean over an item's codes. Row 5's 2.42 is over five codes, 12.1 nats an item; the other rows' four codes come to 11.5 (A3), 11.4 (row 4) and 11.3 (row 6).
  - The kept step is 140,000 in rows 4 and 6 and the last in row 5. On the tenth the last three evaluations of row 6 read .00469, .00471 and .00471: with the rate decayed to zero the curve has flattened.
  - The term adds .00025 to .00036 at a weight of 0.5, by the order inside a list of 50. Recall@50 on unseen targets stays below .0001 in every row.
  - Row 6 with the term by the target's training rows (none, 1 to 4, 5 to 19, 20 or more), Recall@50: .0000, .0002, .0009 and .0329.
  - Each count of seconds holds one evaluation on the tenth for every 10,000 steps; rows 4 to 6 are timed over their last segments.
- **The content two-tower**, at round A's rows 3 and 4, relevance alone with the prior of 8.11-e. Every run was stopped by its patience.

  | | Configuration | Passes | Seconds a pass | β | NDCG@10, Recall@50 | On content alone | Alone, Recall@50 by the target's training rows: none, 1 to 4, 5 to 19, 20 or more |
  |---|---|---|---|---|---|---|---|
  | A3 | the query plus the last history item's vector | 45 | 93 | 0.5 | .00460, .0245 | .00220, .0101 | .0055, .0069, .0077, .0122 |
  | 1 | A3 with temperature 0.1 | 52 | 94 | 0.5 | .00456, .0244 | .00215, .0099 | .0053, .0066, .0072, .0122 |
  | 2 | A3 with a learning rate of 0.003 | 52 | 94 | 0.5 | .00445, .0238 | .00196, .0091 | .0049, .0064, .0070, .0111 |
  | A4 | towers twice as wide | 34 | 113 | 0.5 | .00459, .0242 | .00199, .0093 | .0048, .0065, .0072, .0113 |
  | 3 | A4 with temperature 0.1 | 40 | 115 | 0.5 | .00470, .0247 | .00200, .0094 | .0049, .0063, .0071, .0116 |
  | 4 | A4 with a learning rate of 0.003 | 28 | 113 | 0.5 | .00465, .0246 | .00184, .0089 | .0047, .0060, .0070, .0109 |

  - Neither change makes a difference at either row. With the prior the eight configurations of the two rounds lie between .00442 and .00470, inside the threshold.
  - The two architectures under three settings. With the prior the wide towers are level with the other row at the base and ahead by .0001 and .0002 under round B's two changes. On content alone the row with the last item's vector is ahead under all three, by .0001 to .0002. Neither reaches the threshold: the two rows are level again, as 8.11-k said this round might find.
  - Temperature 0.1 moves neither list. The higher learning rate lowers the list on content alone at both rows (.00196 against .00220, and .00184 against .00199).
  - With the prior every row finds targets with 20 or more training rows (Recall@50 .038 to .039) and almost no unseen one.
- **The baselines and each rung's best row by the target's training rows.** Popularity and co-visitation were scored again with their error analysis (`scripts/m2_baselines.py valid popularity --slices --modal`, and the same for `covisit`). Popularity repeats its record exactly. Co-visitation differs from its record in one case of 3,187,540, which moves into the first 50 (Recall@50 by 3e-7); the cause was not looked for, and the record now holds the later run.

  | | NDCG@10 | Recall@50 | Targets with 20 or more training rows: NDCG@10, Recall@50 | Recall@50 with 5 to 19 | with 1 to 4 | with none |
  |---|---|---|---|---|---|---|
  | Share of the cases | | | 61.1% | 15.5% | 8.5% | 14.9% |
  | Popularity | .00291 | .0156 | .00476, .0255 | .0000 | .0000 | .0000 |
  | Co-visitation | .00411 | .0149 | .00659, .0239 | .0016 | .0005 | .0000 |
  | SASRec, row 2 with the term | .00409 | .0214 | .00667, .0350 | .0005 | .0000 | .0000 |
  | The generative retriever, row 6 with the term | .00494 | .0203 | .00805, .0329 | .0009 | .0002 | .0000 |
  | The content two-tower, row A3 with the prior | .00460 | .0245 | .00740, .0388 | .0040 | .0017 | .0003 |
  | The same on content alone | .00220 | .0101 | .00296, .0122 | .0077 | .0069 | .0055 |
  | The untrained text-neighbour list | .00175 | .0086 | .00158, .0079 | .0102 | .0095 | .0093 |

  - On targets with 20 or more training rows SASRec is level with co-visitation in NDCG@10 and far ahead in Recall@50. What it lacks against co-visitation is on targets with fewer rows, a quarter of the cases: co-visitation finds a few of them and SASRec fewer, in every row of the two rounds (on targets with 5 to 19 rows its NDCG@10 is .0001 at most against co-visitation's .0005, and its Recall@50 .0001 to .0010 against .0016).
  - The generative retriever ranks frequent targets best (.00805) and holds fewer of them in its 50 items than SASRec and the content two-tower do.
  - Targets with fewer than 20 rows are reached a little by co-visitation and more by the lists that read the text. Unseen targets are found by the two lists without a count, and hardly by any other (.0003 at most).
- **Which configuration each rung carries on, by the order of 8.11-a.**
  - SASRec. Rows A4, 1, 2 and 4 do not differ from the highest (.00409, row 2); row 3 and round A's other rows do.
    1. Their own lists are within the threshold of the best (.00406): none is set aside.
    2. An epoch takes 472 to 477 s in rows A4, 1 and 2, and 557 s in row 4, which is set aside.
    3. The value decides: row 2, dropout 0.1.
  - The generative retriever. Row 6 (.00494) is ahead of rows A3 and 5 and of round A's other rows by the threshold or more, and of row 4 by .0002. Row 4's own list is .00026 behind row 6's, and 10,000 steps take 540 s against 532: neither sets it aside, and the value decides. Row 6, width 256.
  - The content two-tower. No configuration of the eight differs from the highest (.00470, row 3).
    1. On content alone the best is row A3 (.00220). Round A's row 1 (.00102) and round B's row 4 (.00184) are behind it by the threshold or more and are set aside.
    2. A pass takes 93 to 94 s in rows A3, 1 and 2. It takes more than a tenth longer in rows A4 and 3 (113 and 115 s) and in round A's row 2 (109 s, in a launch of its own), which are set aside.
    3. Of rows A3, 1 and 2 the value decides: row A3, .00460, which is .0001 below the highest.
- **The gate (8.11-b).** Against popularity (.00291) and co-visitation (.00411), each rung's best configuration: the generative retriever .00494 and the content two-tower .00460, both above the two by more than the threshold; SASRec .00409, above popularity and level with co-visitation. By the gate SASRec is reported before its final seeds run.
- **SASRec at the gate: decided 2026-12-08, (a).**
  - **(a) Its best configuration is frozen and runs its seeds with the other rungs' (recommended).** The rung is then reported as it stands: level with co-visitation in NDCG@10, ahead of it by .0065 in Recall@50, with the breakdown above.
    - Rows A4, 1 and 2 lie within .0001 of each other, reached by three ways of regularising as much or less; 4 layers are .0002 below, and more regularisation of either kind costs .0005 to .0008. That reads as a level the model reaches here, not as an optimum that the grid stepped over.
    - On the targets an item-id model reaches here, SASRec is not behind co-visitation; what it lacks is the targets with few rows, and no setting of the two rounds brought them within reach.
    - The rung has had eight fully trained configurations, as many as the content two-tower and two more than the decoder.
  - (b) Two more runs around the one setting with a large effect, weight decay: 3e-6 and 3e-5 at row 2. About $20 to $30 and two to three and a half hours before SASRec's final seeds. The tried values on either side are a factor of ten away (none: .0004 lower over round A's two pairs of runs; 1e-4: .0008 lower). Against expecting a gain of the threshold: a lower learning rate and a lower dropout, which also regularise less, land on the same value, and more regularisation of either kind costs .0005 to .0008.
  - (c) Another input for rare targets, for example the item's text. Outside the rung as 8.4 defines it: it would be a rung of its own, laid out apart.
- **The decoder's best shape lies on the edge of the range tried: decided 2026-12-08, first (a), then (b) once the 2,000 steps of (a) were timed.** Width is the one change of shape that counts, and 256 is the widest tried.
  - **(a) One more search run at width 512 with a feed-forward size of 4,096, timed first; the rung's final configuration is chosen after it (recommended).**
    - For SASRec the protocol names this step: a setting whose two values differ by more than the threshold goes one step further (8.11-c). For the decoder it names none, because its shape rows are in round B and nothing follows them. Co-visitation's grid was extended when its best lay on an edge (8.9-e), and once more for its window (8.11-f).
    - The rung then has seven configurations, against eight for each of the other two.
    - 2,000 steps are timed first. If 150,000 steps do not fit the cap of 4 hours, the run gets the steps that fit, as SASRec's row with 4 layers got its 25 epochs. A guess, from row 6's 532 s against row A3's 429 s: 10,000 steps take 700 to 1,200 s, so the run takes three to four hours under the cap and $15 to $22. The other two rungs' final seeds can run beside it; the decoder's wait for it.
    - What it costs beyond the run: a wider final model makes fewer steps under the cap in its final runs, and takes longer to decode, which checkpoint 4 measures.
  - (b) Width 256 is the final configuration, as the protocol stands, and the three rungs' final seeds start together. The rung's result is then stated with this limit: its best shape lies on the edge of the range, and a wider model was not tried.
  - **What the timing changed.** At width 512 the run took 155 s from step 1,000 to step 2,000, one evaluation on the tenth included (`--round pilot_width`; read from the run's logged lines, since its launcher ended before a record was written). With an evaluation of 54 to 80 s (width 256: 54 s), 10,000 steps with their evaluation take 830 to 1,060 s, 1.6 to 2 times row 6's 532 s. Under the cap of 4 hours width 512 then trains 130,000 to 170,000 steps, about the length of its search run, where width 256 trains 260,000. Option (a) was recommended before that number existed and took for granted that a wider final model could still train longer than its search run. It cannot under this cap: to become the final configuration, width 512 would have to be ahead by the threshold on half the steps.
  - **As decided, (b).** Width 256 is the final configuration, and the limit is stated with the rung's result: width was the one change of shape that counted, 256 is the widest decoder trained, and at the cap of this comparison a decoder of width 512 trains half as many steps.
  - **Future work.** A decoder of width 512 at the steps of width 256: 260,000 steps, about 8 H100-hours a seed, twice the cap that every rung of this comparison is held to. After the run at width 512 (8.11-m) it would also need a learning rate and a regularisation of its own: at the settings of width 256 the wider decoder is worse at equal steps.
  - **A third width after all (decided later the same day).** One run at width 512 with a feed-forward size of 4,096 for 150,000 steps, seed 0, beside the final seeds (`--round b_width`): with round A's row 3 (width 128) and round B's row 6 (width 256) it gives three widths at the same steps, the same learning rate and no regulariser, which says whether the gain from width goes on.
    - It is a point of that comparison and not a candidate. By its timing it takes 3.8 to 4.4 hours, at the cap or a little over it, which is reported with it; the final configuration is width 256, whose seeds are running.
    - If it is ahead of width 256 at 260,000 steps by the threshold, that is reported and decided apart.
    - About $20, and no more time than the final seeds take.
    - Result (8.11-m): at 150,000 steps width 512 is below both other widths, and far from width 256 at 260,000 steps. Nothing follows from it for the final configuration.
- **Fully trained configurations a rung**, the first runs with Video_Games' configurations not counted: SASRec 8, the generative retriever 6, the content two-tower 8. The decoder's run at width 512 comes on top, after its configuration was chosen.
- **What runs next.** The final seeds of the three rungs: seeds 1 and 2 of SASRec's row 2 and of the content two-tower's row A3, the latter at the β its seed 0 kept, 0.5 (`prior_beta`); and seeds 0, 1 and 2 of the decoder's row 6 at 260,000 steps (`--round final`). Beside them, the decoder's run at width 512 (`--round b_width`). SASRec's and the content two-tower's were launched while the decoder's point was still open: no rung's choice reads another rung's result.
- **What the final runs take from this round.** The decoder's final configuration trains for the cap (8.11-d). At width 256, 10,000 steps with their evaluation take 532 to 538 s (this round's last segment and the logged times before the stop), so 260,000 steps, 3.8 to 3.9 hours.

**8.11-m The final configurations' seeds (2026-12-09).** Validation only, all validation cases; the pass, epoch or step of a run is kept on the tenth. Three seeds of each rung's final configuration (8.11-l) and the decoder's run at width 512, on H100s: SASRec's and the content two-tower's seeds 1 and 2 from commit `554c305`, the decoder's three seeds from `202f135`, the run at width 512 from `29554eb`, the scorings of this stage from `e2b19c3`. Records: `results/m2/valid/`, `results/m2/window/`, `results/m2/slices/`. Every list at β = 0 of a window record repeats its run's record with a difference of 0, and the content two-tower's slices records repeat their runs' metrics.

- **Records written by a second launch.** The launchers of SASRec's and the content two-tower's seeds 1 and 2 ended before their runs did. The runs finished on Modal, and their records were written from the finished checkpoints by launching the same commands again (`gvcr.m2.launch.run_valid`). Such a record names the commit of the second launch, `e2b19c3`, where the training was launched from `554c305`, and its seconds are 0; the digest of the training code in its segments is that of its seed 0's record. Their times are read from the runs' logged lines: an epoch of SASRec's seed 2 takes 482 s, and a pass of the content two-tower's seeds 1 and 2 takes 93 to 94 s, so that the longest of these runs, SASRec's 28 epochs, took 3.75 hours.
- **The three rungs.** Mean and spread over the three seeds; the spread is the standard deviation with n − 1, as in the tables of `gvcr.m2.report`. The baselines and the untrained list have no seed.

  | | List | NDCG@10 of seeds 0, 1 and 2 | NDCG@10 | Recall@50 | NDCG@10 on seen targets | Recall@50 on unseen targets |
  |---|---|---|---|---|---|---|
  | Popularity | | | .00291 | .0156 | .00342 | .0000 |
  | Co-visitation | | | .00411 | .0149 | .00483 | .0000 |
  | SASRec | its own | .00406, .00413, .00413 | .00411 ± .00004 | .0213 ± .0002 | .00482 | .0000 |
  | SASRec | with the term at β 0.25 | .00409, .00412, .00413 | .00411 ± .00002 | .0216 ± .0002 | .00483 | .0000 |
  | The content two-tower | with the prior at β 0.5 | .00460, .00463, .00457 | .00460 ± .00003 | .0244 ± .0002 | .00540 | .0003 |
  | The content two-tower | on content alone | .00220, .00197, .00208 | .00208 ± .00011 | .0096 ± .0005 | .00231 | .0055 |
  | The generative retriever | its own, 50 beams | .00500, .00494, .00499 | .00498 ± .00003 | .0208 ± .0003 | .00585 | .0000 |
  | The generative retriever | 200 beams | .00514, .00508, .00508 | .00510 ± .00004 | .0242 ± .0002 | .00599 | .0000 |
  | The generative retriever | 200 beams with the term at β 0.5 | .00526, .00521, .00521 | .00523 ± .00003 | .0250 ± .0002 | .00614 | .0000 |
  | The untrained text-neighbour list | | | .00175 | .0086 | .00171 | .0093 |

  - In NDCG@10 the generative retriever is ahead of the content two-tower by .0006, the content two-tower of SASRec and of co-visitation by .0005, and SASRec is level with co-visitation. In Recall@50 the generative retriever and the content two-tower are close (.0250 and .0244, each with a spread of .0002) and ahead of SASRec (.0216), popularity (.0156) and co-visitation (.0149).
  - No reported list of a trained rung finds unseen targets, which are 14.9% of the validation cases and 44.6% of the test cases: the content two-tower's list with the prior finds .0003 of them, the others fewer. Its list on content alone finds .0055 and the untrained list .0093.
- **SASRec**, round B's row 2. The three seeds kept epochs 8 of 14, 9 of 15 and 22 of 28, each stopped by its patience. Seed 2's value on the tenth moves between .00399 and .00425 from its epoch 7 on, and its highest point came late; over all validation cases its kept model reads what seed 1's does. With the term at seed 0's β the three seeds read .00409 to .00413, and the term moves a seed by .00003 at most. The rung stays level with co-visitation in NDCG@10 and ahead of it by .0067 in Recall@50, as round B left it.
- **The content two-tower**, round A's row 3. The three seeds kept passes 32 of 45, 41 of 51 and 46 of 56 with the prior. On content alone the kept passes are 35, 3 and 20: on the tenth that list moves between .0015 and .0022 from one pass to the next from the first passes on, and its kept pass is the highest point of a level and uneven curve. Its spread over seeds, .00011, is the largest of any list here.
- **The generative retriever: its length.** Width 256, 260,000 steps.
  - The three seeds kept steps 230,000, 220,000 and 260,000. They trained 13,807, 14,461 and 14,538 s: 3.84, 4.02 and 4.04 hours. Seeds 1 and 2 are 0.4% and 1.0% over the cap of 4 hours: their 10,000 steps took 556 and 559 s, where seed 0's took 531 and round B's row 532 to 538, from which the 260,000 steps were set.
  - Against the run of 150,000 steps (round B's row 6, seed 0, 50 beams): .00500 against .00469 in NDCG@10 and .0209 against .0203 in Recall@50. The 110,000 further steps add .0003.
  - Seed 0's last four evaluations on the tenth read .00504, .00501, .00504 and .00504, while its training loss still falls (2.783 to 2.775): the curve is level at the end of a rate that decays to zero. Convergence is not claimed (8.11-d).
- **The generative retriever: its beam width (8.11-d).** Seed 0, on the cases the run selected on (315,164), each width at the β that suits it; one H100.

  | Beams | β | NDCG@10 | Recall@50 | Seconds of the beam search | Cases a second | Seconds of the whole scoring |
  |---|---|---|---|---|---|---|
  | 50 | 0.5 | .00516 | .0211 | 47 | 6,775 | 92 |
  | 100 | 0.25 | .00526 | .0240 | 88 | 3,599 | 131 |
  | 200 | 0.5 | .00527 | .0254 | 174 | 1,811 | 219 |

  - 200 beams with β 0.5 are chosen. That width has the highest NDCG@10 and the highest Recall@50, so the choice is the same under any threshold, and the open point of 8.11-d (which of 8.11-a's two values holds for it) does not bear on it.
  - 100 and 200 beams are level in NDCG@10 and differ in Recall@50 by .0014. 50 beams are .0001 behind in NDCG@10 and .0042 behind in Recall@50: with 706K items a search of 50 beams drops targets that the model would list, as the first decoder showed (8.10).
  - 200 is the widest tried, so the chosen width lies on the edge of the range (8.11-d). Its search takes 3.7 times as long as that of 50 beams.
  - The seconds are the scoring's own, with its batches (a batch shrinks as the beam widens); the comparison of decoding cost is checkpoint 4's, on its own protocol.
  - Over all validation cases, seed 0: its own list .00500 and .0209; 200 beams without the term .00514 and .0243; with the term .00526 and .0250. The wider beam adds .0001 to NDCG@10 and .0034 to Recall@50, and the term another .0001 and .0008: with 200 beams the term also changes which 50 items a list holds.
  - Seeds 1 and 2 are decoded with 200 beams and scored at β 0.5.
- **Three widths of the decoder at 150,000 steps**, seed 0, 50 beams: round A's row 3, round B's row 6 and the run of 8.11-l (`--round b_width`). The same learning rate, no regulariser.

  | Width, feed-forward size | Parameters | Seconds for 10,000 steps | Last training loss | NDCG@10, Recall@50 | β | With the term |
  |---|---|---|---|---|---|---|
  | 128, 1,024 | 4.2M | 429 | 2.89 | .00424, .0187 | 0.75 | .00454, .0187 |
  | 256, 2,048 | 12.5M | 532 | 2.81 | .00469, .0203 | 0.5 | .00494, .0203 |
  | 512, 4,096 | 41.8M | 928 | 2.84 | .00375, .0174 | 0.75 | .00427, .0174 |

  - The gain from width does not go on. Width 512 is below both other widths on both lists: by .0007 and .0003 with the term, and by .0009 and .0005 without it.
  - Its training loss lies between the other two. It fits the training rows better than width 128 and ranks the validation cases worse, and it fits them less well than width 256 at the same steps. A reading, not a tested statement: at this rate and without a regulariser a decoder of 41.8M parameters learns the training rows more slowly than one of 12.5M and carries less of what it learns over to the validation cases; round A took the regularisers out at width 128, where they held the model back.
  - One run with one seed at the settings of the other two rows: it is not a tuned decoder of width 512.
  - It took 13,918 s, 3.87 hours, for its 150,000 steps: inside the cap.
  - Against width 256 at 260,000 steps (8.11-l): .00375 against .00500 on their own lists, seed 0. It is not ahead, and nothing is to decide.
  - The future work of 8.11-l reads differently with it: a decoder of width 512 at 260,000 steps would also need a learning rate and a regularisation of its own.
- **The final configurations by the target's training rows**, means over the three seeds; the baselines and the untrained list as in 8.11-l.

  | | NDCG@10 | Recall@50 | Targets with 20 or more training rows: NDCG@10, Recall@50 | Recall@50 with 5 to 19 | with 1 to 4 | with none |
  |---|---|---|---|---|---|---|
  | Share of the cases | | | 61.1% | 15.5% | 8.5% | 14.9% |
  | Popularity | .00291 | .0156 | .00476, .0255 | .0000 | .0000 | .0000 |
  | Co-visitation | .00411 | .0149 | .00659, .0239 | .0016 | .0005 | .0000 |
  | SASRec with the term | .00411 | .0216 | .00672, .0351 | .0005 | .0000 | .0000 |
  | The generative retriever, 200 beams with the term | .00523 | .0250 | .00851, .0404 | .0015 | .0003 | .0000 |
  | The content two-tower with the prior | .00460 | .0244 | .00739, .0386 | .0041 | .0017 | .0003 |
  | The same on content alone | .00208 | .0096 | .00276, .0115 | .0076 | .0069 | .0055 |
  | The untrained text-neighbour list | .00175 | .0086 | .00158, .0079 | .0102 | .0095 | .0093 |

  - With 200 beams the generative retriever holds more of the frequent targets in its 50 items than any other list (.0404, against .0386 for the content two-tower and .0351 for SASRec), where its own list of 50 beams holds fewer than both (.0337). It also ranks them best (.00851).
  - On targets with fewer than 20 training rows it finds little (.0015 and .0003), less than the content two-tower with the prior (.0041 and .0017), and it finds no unseen target.
  - SASRec stands as in round B: level with co-visitation on frequent targets in NDCG@10, ahead in Recall@50, and behind it on targets with fewer rows.
- **The threshold from here on (8.11-a).** The final configurations' seeds are in, so a difference counts from twice the largest spread over seeds.
  - The spreads of NDCG@10 over all validation cases: SASRec .00004 on its own list and .00002 with the term; the content two-tower .00003 with the prior and .00011 on content alone; the generative retriever .00003 on its own list, .00004 at 200 beams and .00003 with the term.
  - The largest is the list on content alone: twice it is .00023. Without that list the largest is .00004, SASRec's own list and the generative retriever's at 200 beams, and twice it .00008.
  - 8.11-a did not say which lists count. Decided 2026-12-09: every reported list counts, so the threshold is .00023 from here on.
  - No choice of this stage turns on it: the beam width is the same under any threshold, the run at width 512 is behind, and the order of the rungs in the table above holds under either value.
  - Two differences between lists of the same models lie between the two values, and are given seed by seed: the term adds .00012, .00013 and .00014 to the decoder's NDCG@10 at 200 beams, and 200 beams add .00014, .00013 and .00009 to that of its own 50 beams. By the threshold neither counts as a difference between configurations; each has the same sign in all three seeds.
- **What is left before the test period** (8.11-b). The error analysis of 8.3-e on each final configuration, for the decoder at 200 beams with the term (8.11-g); the freeze; the prior, the two rungs' β and the decoder's beam width in the test paths and in the held-out log's configuration, and the untrained list as a logged read of the test period (8.11-g, 8.11-j); the validation table's lines from `results/m2/window/`; a review of the code that reads the test period; then the test period once (8.3-i).

**8.11-n The final step on Home_and_Kitchen: what is read, and where what a list adds comes from (laid out and decided 2026-12-09, before the freeze: (a) of each of its four points).** 8.3-i, 8.11-e, 8.11-f and 8.11-j say which lists are read on the test period. This says how each becomes one evaluated configuration. Nothing of the test period has been read.

- **What a list adds is read from seed 0's records, and named at the launch.** A frozen section names the model, whose hash names its checkpoints and its records as before. What its reported list adds to the model's scores is no key of the configuration: it is read from the validation records of the configuration's seed 0 (`gvcr.m2.runs.reported_scoring`).

  | Section | What its list adds | As its seed 0 chose (8.11-m) | Read from |
  |---|---|---|---|
  | `[sasrec]` | the window's term at a weight | 0.25 | seed 0's record with the term (`results/m2/window/`) |
  | `[genret]` | the term at a weight, on the items of a beam of a chosen width | 0.5 and 200 beams | the same |
  | `[content]` | the prior at a weight | 0.5 | seed 0's validation record: the β it kept |

  - Every listed seed must have been validated with it: a record with the term at that weight and width, of the checkpoint its validation record describes; for the content two-tower a record that reports at that β. Seed 0 of the content two-tower must be reported at the β it kept.
  - Where every trained rung has a term (the categories of 8.11-j), a rung whose seed 0 has no record with the term is refused: a missing file is not read as "no term".
  - The caller names what the lists add (`scripts/m2_test_remote.py --scoring JSON`, which the script prints with the plan), as it names every section's validation hash; anything else is refused before the launch is logged. The launch's log entry holds it.
  - The container has no validation record: it is sent what was read, and refuses what cannot be meant (a prior for another rung than the content two-tower, a β its run kept no pass for, a decoder's term without a beam width, another window) before any read (`well_formed_scoring`).
  - A content two-tower's later seeds are sent the β of their seed 0 in the same way, where they are launched (`gvcr.m2.launch.run_valid`), so seed 0 runs first.
- **The reads of the test period**, each once and each an entry of `results/m2/heldout_log.jsonl` with a configuration of its own (`gvcr.m2.runs.final_evaluations`):

  | Rung | Role in the log | The list |
  |---|---|---|
  | Popularity | final | the counts of the last 365 days of the training period |
  | Co-visitation | final | as frozen |
  | SASRec | final | the model's scores plus 0.25 times the window's term |
  | SASRec | without its term | the model's own scores |
  | The content two-tower | final | the pass kept at β 0.5, with the prior at 0.5 |
  | The content two-tower | without its term | the pass kept on content alone, without a prior |
  | The generative retriever | final | 200 beams; the listed items take 0.5 times the term before they are ranked, and the first 50 are the list |
  | The generative retriever | without its term | the same 200 beams without the term |
  | The untrained text-neighbour list | reference line | no setting |

  - A reported list's logged configuration is its validation configuration with what is added. The list without its term is logged with the same and a weight of 0. The two have different hashes, so that each is a configuration evaluated once (8.3-i), and the guard refuses a list without its term that is not of the models of the rung's reported list, in whichever order the two are logged.
  - SASRec's two lists are two scorings: a case with nothing to read is ranked by popularity and takes no term (8.4-a). The decoder is decoded once for both of its lists, 256 cases at a time. The content two-tower's two lists are two kept passes of one run (8.11-e).
  - The term and the prior are counted from the training rows, as on validation. The test period is loaded once, after every model and every count is built.
  - The lists without their term and the reference line are read only where 8.3-i allows them (`gvcr.m2.heldout.EXTRA_READS`: Home_and_Kitchen). Video_Games' test period stays closed to both.
  - A smoke run makes every one of these reads on its stand-in, whatever the stand-in's category, with what the stand-in's own seed 0 chose: its "test period" lies inside the real training period, its numbers are never reported, and the step can then be run end to end before the one real launch. It is the one case in which the caller need not name what the lists add.
- **Four points of it, decided 2026-12-09: (a) of each.**
  1. The decoder's list without the term.
     - **(a) The chosen width's beams without the term, from the one decoding (recommended).** It shows what the term does at the width that is reported, costs no second decoding, and is the list 8.11-j asks for next to the tuned one. On validation it is the middle decoder row of 8.11-m's table (.00510).
     - (b) The run's own 50 beams, the list of the run's validation record and what 8.3-e's "their own lists" says to the letter. A second decoding of the test cases, about 10 minutes of an H100 a seed, of a list that validation did not choose.
     - (c) Both: three decoder rows in the test table.
  2. Where the weight and the width are stated.
     - **(a) Read from seed 0's records and named by the caller at the launch (recommended).** One source for validation, for a smoke run and for the test period; nothing typed can differ from what was chosen; the launch command and the log state what is evaluated.
     - (b) Typed into the frozen section and held to seed 0's records. Built first and withdrawn after the review of the step: a smoke run's stand-in inherits the typed values, its own seed 0 chooses others, and the step would have been refused there, so that nothing would have run it end to end before the real launch.
  3. How the reads beyond a rung's reported list are logged.
     - **(a) One evaluation each, with a role of its own (recommended):** "without its term" and "reference line", next to "final" and "reference size". The guard of 8.3-i then holds each to one standing evaluation, as it holds the others.
     - (b) Inside the reported list's record, as a second block: one entry a rung, and a second list that the guard does not see.
  4. The wording of 8.3-i. Its paragraph of 2026-12-07 said "two more reads" and named the reference line and the content two-tower on content alone. SASRec's and the decoder's lists without the term rest on 8.3-e's amendment ("their own lists are reported next to theirs") and on 8.11-j, which were decided after it.
     - **(a) The paragraph names all four (recommended):** "On Home_and_Kitchen the final step makes four more reads, each once and logged like the others: the untrained text-neighbour list as a reference line, which has no setting; and each trained rung's final models without what their reported list adds to their scores (the content two-tower on content alone; SASRec without the window's term; the decoder without it, at the beam width of its reported list)." 8.3-i now reads so.
     - (b) The paragraph stays, and SASRec's and the decoder's lists without the term are read on validation only: the test table would show what a term adds for one of the three rungs that have one.
- **In the code (built 2026-12-09).** `gvcr.m2.runs`: `seed0_prior_beta`, `reported_scoring`, `planned_scoring`, `well_formed_scoring`, `final_evaluations`, `score_final_tests`, `score_launched_tests`; `gvcr.m2.launch.test_remote` with `expect_scoring`, and its resume, which records a launch as its log entry says; `gvcr.m2.heldout`: the two roles, where they are allowed, and `check_same_models`; `gvcr.m2.report.valid_ladder` and `test_ladder`: a row a list, the same rows in both tables. The steps before a read are as they were: the flag, a clean commit, no launch without an outcome, every section's validation hash named by the caller, the launch logged before the call (8.9-a).
  - In the tests every list of the final step, on a small split with all five rungs and two seeds of each trained one, is set against a scoring of the test cases written in the test from training rows alone. The fixture's content β keeps a pass that is neither the pass on content alone nor the pass the run would have kept by itself, and each trained rung has a matrix-product precision of its own.
  - 113 deliberate faults, each made alone in a copy of the code, were run against the tests: in the scoring of a list, in what is read from seed 0's records and held to the others', in what the scoring refuses, in the launch, the log and its guard, in the error analysis of 8.11-o and in the two tables. 112 fail a test. The other returns one of two values that the line before it has checked to be equal, and changes nothing.
  - A review of the step found no fault in a list, in the guards or in the log. It found the smoke run's refusal under 2 (b); that a content β was held to seed 0's record only when seed 0 was listed; that the guard did not tie a list without its term to the models of the reported one; that the validation table showed other lists than the test table under like labels; and tests that a wrong pass, a wrong weight or a wrong precision would have passed. Each is changed as described above.
- **Limits of the step as built.**
  - It evaluates the whole plan in one launch. After a fault in one rung, 8.3-i's second evaluation of that rung needs either every standing entry of the category voided or a launch of a part of the plan, which is not built.
  - The local test path of a content tower (`run_content_test`, used for Video_Games) still refuses a prior: no category is tested there with one.
  - Resuming a launch whose caller stopped asks Modal for the call's output without waiting. Modal answers an unfinished call with Python's built-in `TimeoutError`, which is read as "still runs" and logs nothing. A call whose own code raised a timeout error would read the same (the built-in one, or one of Modal's other than the two it raises for a call past its time limit or with expired output, which are logged as failed), and `--close` refuses a launch with a logged call: such a launch would block the category until it is closed by hand, and record nothing wrong. `uv run modal app list` shows whether its app has stopped.

**8.11-o The error analysis of the final configurations (2026-12-09).** Validation only, all validation cases, means over the three seeds. Each trained rung is analysed at the list it reports (8.11-m): SASRec with the window's term at 0.25; the generative retriever with 200 beams and the term at 0.5; the content two-tower with its prior at 0.5, and on content alone. Records: `results/m2/slices/` (`scripts/m2_sasrec.py slices --modal --window`, the same for `m2_genret.py`, from commit `2af8f5f`; the content two-tower's with 8.11-m). Each of the six new records repeats the metrics of its seed's record of that list with a difference of 0, three of them scored on an H200 where the list had been scored on an H100. The breakdown by the target's training rows is in 8.11-m.

- **By the length of the case's history**, NDCG@10. A history of more than 20 items is cut to its last 20 (8.9-b).

  | | 1 item | 2 to 4 | 5 to 9 | 10 to 20 | more than 20 |
  |---|---|---|---|---|---|
  | Share of the cases | 4.1% | 29.3% | 33.6% | 20.6% | 12.4% |
  | Popularity | .00274 | .00323 | .00312 | .00277 | .00184 |
  | Co-visitation | .00318 | .00412 | .00436 | .00413 | .00367 |
  | SASRec with the term | .00334 | .00423 | .00435 | .00419 | .00331 |
  | The generative retriever, 200 beams with the term | .00420 | .00531 | .00549 | .00540 | .00435 |
  | The content two-tower with the prior | .00391 | .00481 | .00487 | .00461 | .00358 |
  | The same on content alone | .00198 | .00227 | .00216 | .00197 | .00165 |
  | The untrained text-neighbour list | .00154 | .00162 | .00162 | .00177 | .00247 |

  - The order of the rungs is the same at every length: the generative retriever, the content two-tower, then SASRec and co-visitation together, then popularity. No rung's result rests on one length.
  - Every list that counts or is trained on the training rows is lowest on the users with more than 20 items, whose targets are less often the popular ones (popularity: .00184 against .00274 to .00323). Co-visitation loses least there, and SASRec is .0004 behind it on these cases and level with it on the others.
  - The untrained list is the one that gains with the length (.00247 on the cut histories).
- **By the history items without a training row**, NDCG@10.

  | | none | some | all |
  |---|---|---|---|
  | Share of the cases | 83.2% | 16.2% | 0.5% |
  | Popularity | .00313 | .00185 | .00106 |
  | Co-visitation | .00425 | .00349 | .00106 |
  | SASRec with the term | .00431 | .00321 | .00106 |
  | The generative retriever, 200 beams with the term | .00533 | .00480 | .00186 |
  | The content two-tower with the prior | .00471 | .00414 | .00204 |
  | The same on content alone | .00208 | .00208 | .00184 |
  | The untrained text-neighbour list | .00154 | .00280 | .00379 |

  - A history that holds new items costs SASRec 26% of its value (.00431 to .00321) and co-visitation 18%, and the two rungs that read codes or text 10% and 12% (.00533 to .00480, and .00471 to .00414).
  - When the history holds nothing but new items, popularity, co-visitation and SASRec give the same list, the popularity rung's (8.4-a). The two rungs that read content are ahead of it, and the untrained list is ahead of both: after a new item the next one is often a new item, which no reported list finds (8.11-m).
- **Where the generative retriever misses**, at 200 beams with the term. 97.1% of the seen cases are misses. By how many of the target's four codes the beam reaches, from the first:

  | | none | 1 | 2 | 3 | all 4: the beam holds the target |
  |---|---|---|---|---|---|
  | Seen cases | 51.8% | 31.1% | 8.9% | 2.7% | 5.6% |
  | Seen cases that are misses | 53.4% | 32.0% | 9.1% | 2.8% | 2.8% |
  | Unseen cases | 56.1% | 30.1% | 10.2% | 3.7% | 0.0% |

  - Most misses are decided at the first code: in half of the seen cases the beam of 200 holds no item with the target's first code, and in another third it holds the first code and not the second. The first decoder at 50 beams showed the same, with three quarters at the first code (8.11-i).
  - The search finds a seen target in 5.6% of the seen cases and the list of 50 holds it in 2.9%: 2.8% of the misses are targets that the beam held and the cut left out. A longer list would hold them; the beam's width is not what keeps them out.
  - Where the beam holds no item with the target's first code, the model itself ranks that code low before anything is decoded: at 31 or lower of 256 in 86.6% of these cases, and among its first ten in 1.0%. It is the model's ranking of the first code that misses, not the pruning of the search. A beam of 200 holds a median of 41 different first codes.
  - Collisions are not where it loses. Recall@50 on seen targets rises with the size of the target's collision group: .0208 for a target alone in its group, .0281 for groups of 2 to 4, .0319 for 5 to 19 and .0390 for 20 or more.
  - An unseen target's first code is among the model's first ten in 21.8% of the unseen cases, so the codes carry something of a new item's text. The whole code is reached in .01% of them: the model has never been asked to end on such a code.
- **What the analysis says about each rung's result.**
  - SASRec: level with co-visitation on every slice but two, behind it on targets with fewer than 20 training rows (8.11-m) and on histories of more than 20 items. Nothing here separates it from co-visitation in NDCG@10; its lead is in Recall@50.
  - The content two-tower with the prior: the rung that reaches rare targets most among the reported lists (.0041 and .0017 in Recall@50 on targets with 5 to 19 and 1 to 4 rows), and still a list of popular items. Its list on content alone is level across the slices and low.
  - The generative retriever: ahead on every slice of history, on frequent targets only. Its misses are a matter of the model's first code, which neither a wider beam nor another collision numbering reaches.

**8.11-p The test period (2026-12-09).** The final step of 8.11-n ran once: launch `Home_and_Kitchen-20261209T071801` from commit `4f2c12f`, scored on one H100 in 2 hours 16 minutes. 3,505,061 test cases over all 763,636 items; 1,941,464 have a target seen in training and 1,563,597 (44.6%) a target without a training row. Records: `results/m2/test/`, `results/m2/heldout_log.jsonl`; the README's table is made from them. Means over the three seeds ± their standard deviation.

| Rung | Role | Logged configuration | What the list adds | Recall@10 | NDCG@10 | Recall@50 | NDCG@50 | Recall@50, seen | Recall@50, unseen |
|---|---|---|---|---|---|---|---|---|---|
| Popularity | final | `5e1ff14918` | - | .00417 | .00210 | .01055 | .00346 | .01904 | 0 |
| Co-visitation | final | `39345ae13c` | - | .00473 | .00275 | .00989 | .00387 | .01785 | 0 |
| SASRec | final | `655a10aa2d` | the window's term at 0.25 | .00538 ± .00004 | .00279 ± .00002 | .01428 ± .00011 | .00469 ± .00003 | .02579 ± .00021 | 0 |
| SASRec | without its term | `9690c6da82` | no term | .00544 ± .00005 | .00283 ± .00003 | .01425 ± .00008 | .00472 ± .00003 | .02574 ± .00014 | 0 |
| The content two-tower | final | `b068421a19` | the prior at β 0.5 | .00643 ± .00001 | .00329 ± .00000 | .01671 ± .00012 | .00550 ± .00002 | .02999 ± .00021 | .00022 ± .00001 |
| The content two-tower | without its term | `f19011cc81` | no prior: the pass kept on content alone | .00307 ± .00011 | .00158 ± .00006 | .00767 ± .00026 | .00257 ± .00009 | .01011 ± .00050 | .00463 ± .00005 |
| The generative retriever | final | `b62d395118` | 200 beams, the window's term at 0.5 | .00658 ± .00006 | .00351 ± .00002 | .01692 ± .00008 | .00574 ± .00002 | .03054 ± .00014 | .00001 ± .00000 |
| The generative retriever | without its term | `5034cd99f2` | 200 beams, no term | .00652 ± .00006 | .00347 ± .00003 | .01658 ± .00008 | .00564 ± .00003 | .02992 ± .00014 | .00001 ± .00000 |
| The untrained text-neighbour list | reference line | `8595390267` | - | .00370 | .00170 | .00808 | .00265 | .00811 | .00805 |

- **The order of validation holds.** NDCG@10 on all cases: the generative retriever .00351, the content two-tower .00329, SASRec .00279, co-visitation .00275, popularity .00210.
- **The generative retriever against the content two-tower.** Ahead by .00022 in NDCG@10 on all cases, which is under the .00023 from which a difference between two configurations counts (8.11-a: twice the largest spread over seeds on validation, fixed before this read). Every seed of the one is above every seed of the other (the lowest minus the highest: +.00020). On validation the difference was .00063. On targets seen in training it is .00040 (.00634 against .00593), and in Recall@50 there .03054 against .02999. The two are one difference: neither list finds unseen targets, so the difference on all cases is the one on seen targets times their share of the cases (0.554). By the rule as fixed, for NDCG@10 over all cases, it is not counted. 8.11-a names no number for a slice: made the same way from the seen validation cases it is .00026 (twice the .00013 of the content two-tower on content alone), which the difference on seen targets exceeds. On validation that difference was .00074.
- **SASRec against co-visitation.** Level in NDCG@10 (+.00003 with the term, +.00008 without) and ahead in Recall@50 (.01428 against .00989), as on validation.
- **The window's term adds less than on validation.** SASRec: -.00004 in NDCG@10 (seed by seed -.00003, -.00006, -.00004) and +.00003 in Recall@50 (+.00006, -.00003, +.00005); on validation its two rows are .00411 and .00411 in NDCG@10, .02156 and .02132 in Recall@50. The generative retriever: +.00004 in NDCG@10 (+.00003, +.00005, +.00004) and +.00034 in Recall@50 (+.00037, +.00033, +.00033); on validation .00523 and .00510, .02497 and .02419. The weights were chosen on validation, and the window is the last 365 days of the training period: the test period starts 340 days after the validation period does, so the counts are that much older for its cases. That this is why the term adds less is a guess; it is not measured.
- **The prior of the content two-tower.** +.00171 in NDCG@10 on all cases (+.00164, +.00175, +.00173), and -.00441 in Recall@50 on unseen targets (.00022 against .00463).
- **Unseen targets are 44.6% of the test cases, and no reported list finds them.** Recall@50 on them: .00022 for the content two-tower, .00001 for the generative retriever, and 0 for SASRec, co-visitation and popularity, which cannot list an item without a training row. The content two-tower without its prior reaches .00463 and the list with nothing fitted .00805, where 50 unseen items drawn at random reach .00040. Both guesses of 8.5 for unseen targets hold: the generative retriever is below the random line, and the content two-tower is above the generative retriever, as reported and on content alone. The tower's reported list is itself below the random line, and the list with nothing fitted is above the tower on content alone.
- **Levels against validation.** The numbers over all cases are lower than on validation because 44.6% of the targets are unseen, against 14.9% there. On seen targets each rung's reported list is at or above its validation level in Recall@50: the generative retriever .03054 against .02934; the content two-tower .02999 against .02866; SASRec .02579 against .02533; co-visitation .01785 against .01748; popularity .01904 against .01830. The content two-tower on content alone (.01011 against .01033) and the list with nothing fitted (.00811 against .00846) are below theirs.
- **What stands behind the numbers.** Every record names the launch, its commit and its checkpoints, whose digests are those of the validation records; every record splits the cases into the same seen and unseen counts; read once after the launch through `gvcr.m2.modal_app.kept_scores`, the scores the container kept on the volume equal `metrics_per_seed` of the nine records (compared by hand; no script of the repository repeats it). No number of the test period is computed a second time by other code, because a configuration is read once (8.3-i). Before the launch the step's scoring ran on the smoke stand-in on CUDA and on the CPU with the same lists up to one case of 6,603 at a list's last place (a rehearsal by a script that is not kept in the repository; `WORKLOG.md`, the entry of the freeze), and in the tests each list is set against a scoring written by hand (8.11-n).

### 8.12 Checkpoint 4: the cost of decoding, and two ablations (laid out and decided 2026-12-09)

*Status: decided 2026-12-09, every recommendation: 8.12-b (c), 8.12-c (a), 8.12-d (c), 8.12-e (a) with half precision as one more row outside the claim, 8.12-f (a), and in 8.12-g the main images, CLIP ViT-B/32 and the two vectors side by side; the other options of each entry are the rejected ones. What is fixed with each decision is under its entry ("Fixed with it"). What was built and measured, and where it departs from this section, is in 8.12-i. The numbers of 8.12-a are a pilot's, taken to lay the options out: they are not results, and the campaign of 8.12-c replaces them.*

**8.12-a What is there, and what a pilot shows.**

- The search of checkpoint 2 (8.8-e, `gvcr.m2.beam`) already keeps a cache and batches its beams. The encoder runs once a case. The keys and values of the cross-attention are computed once a case and shared by its beams, which are the queries of one attention over the case's encoder output. Each beam keeps the keys and values of its own self-attention, reordered with the beams after every position. So "before" and "after" need a definition (8.12-e).
- A pilot (2026-12-09). A script outside the repository, not kept. 4,096 validation cases drawn with seed 0, histories of 8.6 items on average; seed 0 of the final decoder (12.5M parameters, 4 + 4 layers of width 256, codes of 256, 256, 256 and 1,025); one H100 with TF32 matrix products; two warm-up batches, then every batch timed with the device synchronised before and after. The median time of a batch, and cases a second over the sample:

  | | Beams | Batch 1 | Batch 32 | Batch 128 | Batch 256 | Batch 1,024 |
  |---|---|---|---|---|---|---|
  | The search as built | 50 | 17.3 ms, 57/s | 20.9 ms, 1,465/s | | 43.9 ms, 5,842/s | 148.1 ms, 6,898/s |
  | | 100 | | | 43.7 ms, 2,924/s | | |
  | | 200 | 19.5 ms, 49/s | 23.9 ms, 1,322/s | | 139.5 ms, 1,836/s | |
  | The same search without a cache | 50 | 21.1 ms, 47/s | 23.1 ms, 1,380/s | | | |
  | | 200 | 22.5 ms, 44/s | 58.0 ms, 548/s | | | |
  | The content two-tower, exact scoring | - | 0.92 ms, 1,087/s | 1.42 ms, 22,272/s | | 4.41 ms, 48,103/s | 14.5 ms, 70,759/s |

  - "Without a cache": the encoder's output is repeated for every beam, and at every position the decoder runs over the whole prefix. The two searches return the same items with the same scores for the 64 cases compared.
  - The two-tower's row: the query, one product with the 763,636 item vectors, the prior at β 0.5, and the first 50. The item vectors are computed once, as an index would hold them.
  - What a cache can save is bounded by the four code positions. Without it the decoder runs over 1 + 2 + 3 + 4 = 10 positions a beam, with it over 4, and the cross-attention's keys and values are computed for every beam where the search as built computes them once a case; the encoder's part is the same. The pilot, at batches of 32: 2.4 times at 200 beams and 1.06 times at 50 beams on the H100, where the fixed cost of a batch hides it; 3.6 and 3.1 times on the L4.
  - Where the search as built spends a batch: the decoder's layers 89% at 200 beams and batches of 256, 85% at 50 beams and 1,024, and 63% at 50 and 32; the encoder 3%, 7% and 15%; the trie and the top-k 3%, 2% and 9%; the head and its softmax 3%; reordering the cache 1% to 3%.
  - On the H100 a request alone takes 17 to 20 ms at either beam width, and a batch of 32 takes 21 to 24 ms: a fixed cost of the four positions' operations, not of their arithmetic.
  - On the H100, each at the batch size where it is fastest, the two-tower's exact scoring handles 10 times as many cases a second as the search at 50 beams, and 39 times as many as the search at 200 beams. A request alone takes 0.9 ms against 17 to 20 ms.
  - On an L4 (1,024 of the cases): a request alone takes 26 ms with the search as built, which reaches 1,313 cases a second at 50 beams (batches of 256) and 365 at 200 beams (batches of 32); the two-tower's exact scoring takes 2.7 ms alone and reaches 9,302 cases a second. The search is 5 times slower than on the H100 and the two-tower 8 times, in a container that costs 3.2 times less ($1.63 an hour with the same cores and memory): a request costs more on the L4 for both, and the two-tower's lead is 7.1 and 25.5 times where it is 10.3 and 38.5 on the H100.
- Prices (modal.com/pricing, read 2026-12-09; an hour is the printed second times 3,600): an H100 $4.29, an L40S $1.99, an A10 $0.99, an L4 $0.74 and a T4 $0.54 an hour; a physical core $0.047 and a GiB of memory $0.008 an hour. A container with an H100, 8 cores and 64 GiB is $5.18 an hour.
- Published points (8.6): 320 samples/s without a cache and 424 with one, at 50 beams and batches of 32 on an RTX A6000, for a 4.59M-parameter model and about 25K items; 521 users/s at 100 beams and batches of 128 on an H100 with 207,649 items, against 65,922 users/s for SASRec's exact scoring.

**8.12-b The hardware of the campaign.** 8.6's rule: both sides on the same hardware in the same campaign.

- (a) One H100 container (8 cores, 64 GiB) for everything: the decoder, the two-tower's exact scoring, and the ANN index on the container's cores. It is the GPU of every run of the milestone and of one published point.
- (b) One cheaper GPU, an L4, for everything. Closer to what retrieval is usually served on; further from the published points.
- **(c) The whole grid on the H100, and its headline rows again on an L4 (recommended).** In the pilot the two-tower's lead and what the cache buys both depend on the GPU (8.12-a), so one GPU class alone leaves open how far the comparison holds on another. The L4's rows cost about a dollar.
- Under each: the CPU model of a container is recorded with its rows. The ANN index runs on it, and Modal does not promise the same CPU under both GPUs.
- Fixed with it (decided: (c)):
  - The H100 container: one H100, 8 physical cores, 64 GiB. The L4 container: one L4 with the same cores and memory. No region is pinned.
  - The L4's rows: the three rungs of 8.12-e and the half-precision row at 50 and at 200 beams, and the two-tower's exact scoring, each at batches of 1 and 32 and at the largest size of the grid that fits its 24 GB; and the ANN index at the ef that 8.12-d's rule picks on the H100 container, on the L4 container's cores.
  - How the containers are requested, set when the harness was built (2026-12-09): the GPU as "H100!", since Modal may otherwise run an H100 request on an H200 (modal.com/docs/guide/gpu); the cores as a request and a limit of 8 each (`cpu=(8, 8)`), since a request alone may burst above it; the threads of "all the container's cores" as the CPUs the process may run on, which a Modal container with 8 cores shows as 8 with no cgroup limit; and hnswlib, built from source in the image, for x86-64-v3 (AVX2, FMA) instead of the image builder's own CPU (its `setup.py` uses -march=native), set through CXXFLAGS, which setuptools uses for C++. The record names the CPU's flags; the hosts of the rehearsal had AVX-512 as well, which this build does not use.
  - A batch size that does not fit a GPU's memory is recorded as not fitting. Without a cache the cross-attention's keys and values are held for every beam: 512 cases at 200 beams need about 69 GB for them alone, so that rung's largest batch at 200 beams is 128 on the H100.

**8.12-c The protocol.**

- What is offered:
  - **(a) Batches, one after another (recommended).** For each batch size, the time of each batch (median and 99th percentile) and the cases a second. Both published points are of this kind. It is not a serving measurement: no queue, no network, no arrivals, and the write-up says so.
  - (b) Requests arriving at a rate and batched as they arrive, as M1's service was loaded (6.4), so that latency includes waiting. It needs a serving loop for the decoder, which 8.1 leaves out of scope; a loop in Python around the search would measure Python.
- Under (a), fixed before the campaign:
  - Cases: 65,536 validation cases drawn with seed 0, the same for every row, with their histories as they are. A row times up to 256 batches of them, from the first case on: 256 requests at batch 1, all 65,536 cases in 128 batches at 512. No test-period row is read: timing needs no label.
  - The catalogue: the validation catalogue's 706,100 items for both sides, as validation scoring ranks (8.3-d).
  - The timed region is the same for every path: it starts with the batch's history item indices and lengths in host memory, and ends with the 50 item indices of every case's list in host memory. For the GPU paths it holds the copies to and from the device.
  - A request: a history of up to 20 items in, a list of 50 item indices out. For the decoder two lists: 200 beams with the window's term at 0.5 and the first 50 (the reported list; 8.11-d, 8.11-j), and 50 beams without a term (the run's own list, and the beam width of one published point).
  - Batch sizes 1, 8, 32, 128 and 512, and 2,048 for the two-tower; and the two published settings (50 beams at 32; 100 beams at 128), for context: the published models and catalogues are smaller than the final decoder and its catalogue (8.6).
  - A row: three warm-up batches, then each batch timed (`time.perf_counter`) with the device synchronised before the start and before the stop. The whole grid three times, in an order shuffled each time with a fixed seed; a row is reported as the median of its three with their range.
  - A row's numbers: the median time of a batch; the 99th percentile where the row has at least 100 batches, and otherwise the slowest batch, named as that; and the cases a second over its batches.
  - Precision as evaluated: float32 with TF32 matrix products.
  - Recorded with every row: the GPU, the CPU model and its cores, the PyTorch and CUDA versions, the commit, and the price with the date it was read.
- Cost a request: the container's price an hour over the cases an hour at the row's best batch size. For the ANN index, which uses no GPU, both at the container's price and at the price of its cores and memory alone.

**8.12-d The classical side.** The content two-tower's reported list (the prior at β 0.5), seed 0.

- (a) Exact scoring on the GPU: the query (a GRU over the history's item vectors), one product with the item vectors, the prior, the first 50. It is the list of the results table.
- (b) An ANN index on the container's cores: hnswlib's HNSW with M1's settings (6.3: M 32, efConstruction 200) over the catalogue's item vectors, with the prior as one more coordinate so that the inner product is the reported score. For each ef from 16 to 512: how much of the exact list it returns, Recall@50 and NDCG@10 on the sample's cases, the cases a second on all cores, and a request alone on one thread. The query is computed on the CPU too, so that this path uses no GPU.
- **(c) Both (recommended).** They answer different questions: what the same GPU does with a dense model, which is the published comparison, and what retrieval of this kind is usually served with, which is what "two-tower + ANN" names.
- Fixed with it (decided: (c)):
  - The item vectors of the validation catalogue's 706,100 items (8.12-c) are computed once from the text vectors by the item tower and held, as an index holds them: on the GPU for (a), in the index for (b). The prior's offsets are a vector beside them.
  - The index: built once in each container, with its build time and its size recorded; ef of 16, 32, 64, 128, 256 and 512. The reported score is an inner product over vectors that are not of one length once the prior's coordinate is added, which an HNSW graph serves less well than a cosine: how much of the exact list each ef returns is measured, not assumed. Found while building (2026-12-09): hnswlib searches with the larger of ef and the number of items asked for (`hnswalg.h`, `searchKnn`, hnswlib 0.8.0), so with lists of 50 an ef of 16 or 32 searches as 50; the record carries the ef in effect.
  - The ANN row that the cost comparison uses is fixed before it is measured: the smallest ef whose lists hold on average at least 95% of the exact lists' 50 items. Every ef is in the table. If no ef reaches it, the table says so and the row is the largest ef.
  - How much of the exact list an ef returns, and Recall@50 and NDCG@10 of each ef's lists and of the exact lists, are computed on the first 16,384 cases of the sample.
  - Threads: all of the container's cores for batches, for the query's GRU and for the index; one thread for a request alone.
- Changed 2026-12-09, after two probes, before any campaign (decided 2026-12-09: both of the two ways below are reported).
  - Why. The prior's coordinate makes the inner-product graph hard to search. Two probes, scripts outside the repository that are not kept, and not results: 4,096 validation cases drawn with seed 0, the content two-tower's seed 0 at β 0.5, the 706,100 items of the validation catalogue, one Modal container of 8 cores, hnswlib 0.8.0 with M 32 and efConstruction 200; the mean share of the exact lists' 50 items, and queries a second over all of them on 8 threads:
    - (i) the index of (b) as decided, inner product over [item vector, prior]: .125 at ef 64 (48.7K a second), .178 at 128, .239 at 256, .304 at 512 (8.0K), .377 at 1,024, .451 at 2,048 (2.3K);
    - (ii) the same vectors made of one length by one more coordinate (Bachrach et al., RecSys 2014, Theorem 1: an item [x, √(φ² − ‖x‖²)] with φ the largest ‖x‖, a query [q, 0]; then the nearest item by Euclidean distance has the largest inner product), in an L2 index: .450 at ef 64 (31.1K), .563 at 128, .679 at 256, .789 at 512 (6.2K), .884 at 1,024 (3.1K), .948 at 2,048 (1.6K to 1.9K), .981 at 4,096 (991);
    - (iii) an index of the item vectors alone (cosine), its first k′ re-ranked exactly by cosine plus the prior: at most .214 for k′ 100, .286 for 200, .394 for 500, .475 for 1,000;
    - (iv) two lists re-ranked exactly by cosine plus the prior: the A items of the highest prior (one static list) and the cosine index's first k′ (searched with ef = k′, the least hnswlib allows for k′ items): .891 for A 5,000 and k′ 100 (12.1K), .971 for 5,000 and 500 (4.4K), .965 for 20,000 and 100 (5.9K), .995 for 20,000 and 500 (3.2K); A 1,000 reaches .772 to .950, and k′ 1,000 adds little;
    - (v) exact scoring on the same 8 cores, no index: 19 cases a second at batches of 1 (52 ms), 471 at 32, 980 at 512.
    Morozov and Babenko (NeurIPS 2018, 3.3) argue that the reduction of (ii) is harmful to similarity graphs; on these vectors it is far ahead of (i).
  - (i) is given up: no ef up to 2,048 returns half of the exact list. It stays in the table as a failed attempt, one row at ef 2,048.
  - The two ways the campaign times on the CPU: (ii) at ef 512, 1,024, 2,048 and 4,096; and (iv) with A of 5,000 and 20,000 and k′ of 100 and 500, the cosine index searched with ef = k′. Both are built once a container, with their build times and sizes recorded.
  - The row that the cost comparison uses, fixed before it is measured: of the configurations of (ii) and (iv) whose lists hold on average at least 95% of the exact lists' 50 items on the first 16,384 cases of the sample, the one with the most cases a second on all threads. Every configuration is in the table; if none reaches 95%, the table says so and the row is the configuration with the highest share. An index built on 8 threads is not repeatable: hnswlib 0.8.0's `random_seed` seeds the generator of the levels drawn (`hnswalg.h:117`), but `add_items` hands rows to the threads from a shared counter (`ParallelFor`, `python_bindings/bindings.cpp:23`) and each insertion draws its level under that element's lock alone (`hnswalg.h:1186-1187`), so the order of insertion and which item draws which level follow the threads' timing (read in the 0.8.0 source). A rebuild moves a share by a few thousandths; the Euclidean index at ef 2,048 sat .003 to .005 above the line of .95 in the two runs, and the configuration chosen was the same.
  - One more row, for reference: exact scoring on the CPU with no index, at batches of 1, 32 and 512. It shows what the index saves on the same cores; it is not a candidate for the cost comparison's row.
  - The rule of the first list (the smallest ef of (b) with 95%) is replaced by this one.

**8.12-e Before and after.** The checkpoint's target is the throughput and latency of decoding before and after, with identical outputs.

- **(a) Three rungs (recommended).** (0) Without a cache, as in the pilot. (1) The search as built in checkpoint 2. (2) The search after what a profile of (1) shows worth changing. Before and after are (0) and (2), with (1) between them, so that what the cache and the batching bought and what this checkpoint adds are both stated.
- (b) Two rungs, (1) and (2): "before" is checkpoint 2's search. The step the checkpoint is named for was then taken before it began, and is not shown.
- (c) Rungs (0) and (1) only: nothing new is optimised. It is not what the checkpoint asks for.
- Identical outputs, under each: for every case compared, the same items in the same order as rung (1), and scores that differ by rounding at most; the largest difference is reported. A change that breaks this is not part of the claim. Reworded 2026-12-09 (decided 2026-12-09: "identical within rounding"): the claim is stated as follows, and a change is kept when it meets it.
  - The CUDA graph's replay and the search run directly return the same lists, bit for bit.
  - Between rungs, under float32 products: on how many cases the reported 50 items differ in order, on how many they differ as a set, and whether Recall@50 and NDCG@10 are the same. Under TF32 the same counts are given as they are.
  - What the probe of 2026-12-09 shows (a script outside the repository, 16,384 cases of the sample, an H100; not results): under float32, rung (2) against rung (1) at 50 beams and at 200 beams with the window's term: 60 and 73 cases differ in order, 2 and 2 as sets, and Recall@50 and NDCG@10 are the same to five decimals. Change 1 alone already differs in 67 and 713 of the beam search's outputs: it changes the shapes of the matrix products, and with them the order of a sum, and near-ties flip. Under TF32: 8,599 and 11,044 differ in order, 906 and 801 as sets; Recall@50 .02722 against .02728 at 200 beams, otherwise the same.
- How sensitive the lists are to TF32 (found 2026-12-09, same probe): the same search, rung (1), under TF32 and under float32 products returns lists that differ in order in 12,136 and 14,039 of the 16,384 cases and as sets in 1,756 and 1,530; Recall@50 moves by .00007 (.02209 against .02216, and .02722 against .02728) and NDCG@10 by .00002 at most. Checkpoint 3 scored every decoder list under TF32; these differences are well under the .00023 from which a difference between two configurations counts (8.11-a). They come from 16,384 sampled validation cases, not from all of them.
- What rung (2) may change, in the order the pilot suggests. Each is measured alone and kept if it gains more than a row's range over its repeats:
  1. The first position with one row a case. A case starts with one live beam, and the search carries `beams` rows from the start, so the layers run on rows whose score is -inf. With the cache every position costs about the same, so this is about a quarter of the layers' time.
  2. A profile inside the layers (self-attention, cross-attention, feed-forward, norms), which the pilot did not take, and what it shows.
  3. The fixed cost of a request alone: fewer and larger operations, or `torch.compile`, each measured for what it gives.
  4. The trie step at the collision position, where 1,025 codes a beam are scored and few are allowed. It is 3% of a large batch, so it comes last.
- A guess, with its evidence: the changes that keep the outputs identical gain 1.2 to 1.5 times at large batches (the first position is a quarter of 85% to 89% of the time; the rest is not profiled), and nothing changes the order of magnitude against the two-tower.
- Half precision:
  - **(a) One more row, outside the claim (recommended).** The search under bfloat16, with the share of cases whose list is identical and the lists' overlap. It is what a deployment would try first, and it is not "identical outputs".
  - (b) Not measured.
- Fixed with it (decided: (a), and half precision as one more row):
  - Where the rungs are. Rung (2) is `gvcr.m2.beam.beam_search`, the search that every scoring function calls. Rungs (0) and (1) are kept beside it as reference searches, rung (1) being that function as checkpoint 2 left it: the campaign and the tests call them, and no scoring function does. The three run in one process on the same cases, so that the campaign is one.
  - The check of identical outputs is part of the campaign's record: on the first 16,384 cases of the sample, at 50 and at 200 beams, each rung's items against rung (1)'s, with the number of cases compared, the number whose lists differ, and the largest difference between two scores. A case that differs is shown with the scores of the items that changed places, and the claim then says how many differ.
  - In the tests, on the small split, each rung returns rung (1)'s items in the same order at several beam widths, for a catalogue with collision groups and for one with fewer paths than beams.
  - Once rung (2) is the search, every list of 8.11 is produced by it. No record of 8.11 is made again: the check above is what says that its lists are the same.
  - Added 2026-12-09 (decided 2026-12-09, after the rehearsal of the harness): the check of identical outputs is made twice, with the campaign's TF32 products and with float32 products (matrix-product precision "highest"), and both are recorded. A list that differs under TF32 and not under float32 differs by the rounding of TF32. In the rehearsal on the smoke stand-in, rung (0) swapped near-tied neighbours against rung (1) in 113 of 256 cases on an L4 under TF32, by at most 0.0009 in a score, and in none on an H100.
  - The half-precision row: the model's layers under bfloat16; the log-probabilities are cast to float32 before they are added to a beam's score. Reported on the first 16,384 cases: the share of cases whose 50 items are identical to rung (2)'s, the mean share of the 50 items the two lists have in common, and Recall@50 and NDCG@10 of both.

**8.12-f The RQ-VAE ablation.** The tokenizer's other variant (8.1), against residual k-means with everything after it unchanged.

- **(a) Video_Games, SpecGR's published RQ-VAE configuration, three seeds (recommended).** Three levels of 144 codes, an encoder of 2048, 1024, 512, 256 and 128 units, Adagrad at 0.001, β 0.25, 10,000 epochs on the items with a training row, then applied to every item (8.5). Written here from the paper and from SpecGR's configuration and code, which are read again when it is built and not copied: the repository has no licence. The collision code, the frozen decoder configuration and the seeds are those of the k-means rows. Validation only: the table's metrics over all, seen and unseen cases, and the codes' own statistics (codes used a level, items sharing their first three codes, reconstruction error). A decoder run on Video_Games is 36 minutes of an H100: about $10 for the three.
- (b) (a), with the RQ-VAE's own settings tuned (epochs, learning rate). Fairer to the variant; more runs, and the ablation is then no longer of the tokenizer as published.
- (c) (a), and one seed on Home_and_Kitchen: four H100-hours (about $17 at the GPU's price) for one seed.
- Not claimed under (a): that an RQ-VAE tuned for this data would do the same.
- Fixed with it (decided: (a)). SpecGR's RQ-VAE as its configuration and code describe it (`models/genrec/TIGER/tokenizer.py` and `rqvae.py`, `configs/base.yaml` and `configs/Video_Games.yaml` at `f0ded88`, read again on 2026-12-09). Corrected 2026-12-09 (below the list): this first said "as its code has it", which the codebooks' start contradicts.
  - Input: the 768-dimensional text vectors as they are, with no PCA and no whitening, of the 22,976 items with a training row.
  - An encoder of 768, 2048, 1024, 512, 256 and 128 units with a ReLU after every layer but the last, and a decoder that mirrors it. No dropout and no normalisation layer.
  - Three levels of 144 codes over the 128-dimensional output and its residuals: the nearest code by squared distance, passed on with a straight-through estimator. The codebooks start from a k-means of the training items' encoder outputs, level by level on the residuals, before training; in training they follow an exponential moving average of what is assigned to them (decay 0.99) and take no gradient. A code that goes unused is not restarted.
  - Loss: the mean squared error of the reconstruction, plus 0.25 times the sum over the levels of the mean squared distance between a level's input and its code.
  - Adagrad at 0.001, shuffled batches of 2,048, 10,000 epochs. The network after the last epoch is used; nothing is selected.
  - Then every item is encoded and takes its three codes.
- The codebooks' start, corrected (2026-12-09, found while building; decided 2026-12-09 to keep the start as described above). SpecGR's code does not do what the list describes:
  - its `generate_codebook` writes scikit-learn's centroids, an array of codes by dimensions, into a codebook declared as dimensions by codes with a reshape (`.view`) and no transpose, so that the codebook's columns are a scramble of the centroids' values, not the centroids;
  - the same function writes the same scrambled values into the moving average of the assigned vectors and the k-means counts into the moving average of the counts, and its training step rewrites the codebook at every batch as the first divided by the smoothed second (the setting `rqvae_low_usage_threshold = -1` only skips the branch that resets rarely used codes). The values and counts do not fit each other, so after the first step the k-means start is all but gone.
  - What is built here (`gvcr.m2.tokenizer.RQVAE`) is the start the list describes: each level's codebook is the k-means of what the levels before leave of the training items' encoder outputs, and the moving averages start at the clusters' sums and counts, consistent with it. It is not that code's behaviour, and SpecGR's published numbers come from that code.
  - Also read from that code and kept here: a level's residual is taken from the code passed on by the straight-through estimator, so that only the first level's commitment term sends a gradient to the encoder; the moving average of the counts is smoothed additively (1e-5) before it divides; a batch's codes are chosen with the codebook as it was before that batch's update; the last batch of an epoch is smaller.
- What differs here from SpecGR's:
  - It is written in this repository, in PyTorch (`gvcr.m2.tokenizer`). The codebooks' k-means is this repository's own, where SpecGR calls scikit-learn's.
  - A run's seed sets the network's first weights, the k-means and the order of the batches (8.8-c). SpecGR's code sets no seed for it.
  - The collision code is the one of 8.8-b, by the item hash in two passes, where SpecGR numbers the items of a group in row order.
- The runs: Video_Games' frozen decoder configuration (8.8-h) with this tokenizer, seeds 0, 1 and 2. The k-means rows are the frozen configuration's validation records as they stand.
- Reported, validation only: the validation table's metrics over all, seen and unseen cases; and for both tokenizers the codes used at each level, the share of items alone with their first three codes, the largest group, and the mean squared error of an item's vector rebuilt from its codes.
- A test holds the fit to 8.3-c and 8.3-d: neither the fitted network nor a code of the validation catalogue changes when items first seen in the test period are added or removed.
- The RQ-VAE itself is 120,000 steps of a small network: minutes on the GPU that trains the decoder.
- Added 2026-12-09 (decided 2026-12-09, after the three runs): a control with one change, the restart of unused codes. In the runs the first level used 3 to 8 of its 144 codes.
  - SpecGR's code has such a restart, switched off in its published configuration (`rqvae_low_usage_threshold = -1`): at each training step, after the moving averages are updated, a code whose moving-average count is below 1 is "small"; when more small codes than the threshold exist, each small code is set to a vector drawn at random from the current batch's inputs to that level, its moving-average sum to the same vector and its count to 0.99 (`rqvae.py`, `QuantizationLayer.forward`, read again on 2026-12-09; described here, not copied).
  - The control: the same, with a threshold of 0 (any small code is restarted), the vectors drawn with the run's generator, and the moving-average sum set to the vector times 0.99, so that the sum and the count agree as they do at this RQ-VAE's start. Everything else is the published configuration of this section. A switch of the RQ-VAE's settings, off when absent, so that no configuration's hash changes.
  - The order: the tokenizer alone is fitted for seeds 0, 1 and 2 first, and the codes used at each level are read. If the first level still collapses, this is reported and no decoder is trained; otherwise the frozen decoder configuration is trained with seeds 0, 1 and 2, validation only.

**8.12-g The image ablation on Video_Games.**

- Where the images come from:
  - **(a) Each item's main image at the metadata's "large" address (recommended).** 25,611 of the 25,612 items have one (`meta_Video_Games.jsonl`: `images[].large`, the entry whose `variant` is MAIN; all on m.media-amazon.com). Corrected 2026-12-09: 25,609 items have a MAIN entry; 25,611 have an image of any variant, two of them without a MAIN entry and one item none at all. About 25.6K files, downloaded once at a slow rate and kept outside the repository like every data file; their size is a guess until the first are fetched, 1 to 1.5 GB at 40 to 60 KB a file. The item without an image gets a zero vector.
  - (b) The "hi_res" address where there is one (23,922 items): larger files, and 1,690 items without.
  - (c) No image ablation.
- The encoder: **(a) CLIP ViT-B/32 (recommended)**, pinned to a commit as the text encoder is: 512 dimensions, and loaded by the library that already loads the text encoder (to be confirmed from its documentation when it is built). (b) SigLIP base: newer, and another loading path. Whether either saw these product images in its own training is not known.
- How images enter: **(a) the text vector and the image vector, each normalised, side by side into the same residual k-means (recommended)**: one new set of codes, the decoder unchanged, three seeds, validation only, against the text-only rows. (b) Codes from the images alone, as a second arm. (c) Levels of their own for the image.
- Fixed with it (decided: the main images, CLIP ViT-B/32, side by side):
  - The download: by a function on Modal's CPUs to the volume, eight requests at a time, with retries that back off, under a plain client name. A manifest records each file's size and SHA-256 and every address that failed. An item whose image cannot be fetched or decoded gets a zero image vector; their number is reported.
  - The files are Amazon's. The dataset gives their addresses and assigns no licence (8.2). They are fetched for this ablation, stay on the volume, and are not committed or passed on.
  - The encoder: `openai/clip-vit-base-patch32` at Hugging Face commit `3d74acf`, the publisher's own repository (512 dimensions, images of 224 pixels in patches of 32, by its `config.json`). OpenAI's code repository is under the MIT licence, and its model card names research as the intended use and deployment as out of scope, which an offline ablation is not; the Hugging Face page states no licence (read 2026-12-09). `sentence-transformers/clip-ViT-B-32` names it as its source in its configuration. It is loaded with the transformers library, which the text encoder's library brings in; that it and Pillow are installed is checked when this is built.
  - An image vector: the model's image embedding of the picture, converted to RGB and prepared by the model's own processor, scaled to unit length.
  - The codes: the text vector and the image vector, each of unit length, side by side (1,280 dimensions) into the residual k-means of 8.8-b: fitted on the items with a training row, 3 levels of 144 codes, the collision code of 8.8-b.
  - The runs: Video_Games' frozen decoder configuration with these codes, seeds 0, 1 and 2, validation only, against the text-only rows as they stand. Reported with them: the codes' statistics as in 8.12-f, and how many items have no image vector.
  - What it does not cover: images in the content two-tower, and any other category (8.1). Like the text, the pictures are those of one crawl in 2023 and not a record of what a product showed at the time of an interaction (8.2).
- What it could be swapped for. 8.1 leaves a second retriever for unseen items out of scope and names the image ablation as what it could replace. Checkpoint 3 gives a reason to ask: no reported list finds unseen targets, which are 44.6% of the test cases, and the list with nothing fitted finds the most of them (8.11-p). Such an arm needs a decision under 8.3-e, which lets no rule reserve places for items without training rows, a new list on validation, and more than this checkpoint's day. It is named so that the choice is made knowingly. The recommendation is to keep the image ablation and to decide about that arm after checkpoint 4.

**8.12-h Order and cost.**

1. The timing harness with rungs (0) and (1) and the classical side. Its code is gone through before any of its numbers is reported.
2. The profile and rung (2).
3. The campaign: about an hour of an H100 container and half an hour of an L4, about $7.
4. The RQ-VAE and its three runs, about $10.
5. The images: the download, the encoder (minutes of a GPU) and three runs, about $11.
6. Notebook `m2_07` (the optimisation's steps and the two ablations; the campaign stays a script), the README, and the draft of `docs/m2-writeup.md`.

About $28 in all, before reruns.

Where things go:

- The campaign is a script (`scripts/m2_latency.py`) over a harness in the package (`gvcr.m2.latency`): the sample, a row's timing, the check of identical outputs, the ANN rows, and the functions that draw its figures. A record a container goes to `results/m2/latency/`, with every row, the hardware, the commit, and the prices with the date they were read.
- The README's tables of the campaign are made from those records by `scripts/make_results_table.py`, and two figures by `scripts/make_figures.py`: cases a second against batch size for the three rungs and the two-tower, and the cost of a million requests for each path on each GPU.
- The ablations' runs are validation records like every other (`results/m2/valid/`), each under a configuration section of its own, and rows of a table of their own in the README.
- The draft of `docs/m2-writeup.md`: the question in one sentence; the split and the protocol; the ladder on Home_and_Kitchen over all, seen and unseen targets; the error analysis; the cost of decoding against the two-tower, with a figure; the two ablations; what failed; what is not shown.

**8.12-i What was measured, and where it departs from this section (2026-12-09).** Validation cases only. Records: `results/m2/latency/` (the profiles, the comparisons of each step, the campaign's records), `results/m2/valid/` and `results/m2/codes/` (the ablations); the README's tables and figures are made from them.

- Rung 2 (8.12-e). Three changes, measured against rung 1 on an H100 at the commit of each, every comparison with the changes before it in place (`compare-*.json`), kept because each was faster by more than its spread at the batches it was aimed at: the first position on one row a case (1.25 times at the largest batches); with it, the self-attention over the cache computed directly (the two together 2.7 to 2.9 times there; 0.87 to 0.94 at batches of 1 and at 32 with 50 beams, 1.58 at 32 with 200 beams); the search replayed from a CUDA graph (`gvcr.m2.beam.GraphedSearch`; a request alone 2.3 to 2.6 ms against 11.0 to 11.4). The guess of this section, that the changes keeping the lists identical would gain 1.2 to 1.5 times at large batches, was wrong: from rung 1 to rung 2 replayed from its graph the gain at the largest batches is 2.9 to 3.5 times (both runs of the campaign), because most of a large batch went to one kernel that the profile inside the layers found; its other half, that nothing changes the order of magnitude against the two-tower, held. Not tried: the fourth change of the list, the trie's step, whose top-k is about 0.2 of a request's 2.5 ms after the third. `torch.compile` was not tried for the third: a CUDA graph replays the very kernels of the search run directly, so its lists are the search's own bit for bit, where a compiled search would fuse kernels and round otherwise. `beam_search` itself is the search of the first two changes; the graph is a way of running it, used by the campaign, and every scoring function still calls `beam_search`.
- Identical within rounding (8.12-e). Under float32 products the optimised search's reported 50 items differ from rung 1's in order on 60 and 73 of 16,384 cases and as sets on 2 and 2, with the same metrics (the probe, and the same counts in the rerun's H100 record). Under TF32, which the campaign and the ladder use, 8,599 and 11,044 differ in order and 906 and 801 as sets, with Recall@50 .02728 against .02722 at 200 beams with the term; one rung against itself under the two precisions differs in more still (probe only, 8.12-e). The CUDA graph's replay and the search run directly agree on every beam of every case under both precisions.
- The classical side (8.12-d). As changed: the inner-product index was given up; the cost row is the static list of 20,000 items and the cosine index's first 100, re-ranked exactly, chosen by the rule fixed beforehand.
- The campaign was run twice. The first run's records (launches `20261209T185600-02211d` and `20261209T201828-a78858`) give "unknown" as each container's CPU, which gVisor's `/proc/cpuinfo` reports for the model name and stepping, and count differences in the search's output rather than in the reported 50 items. The harness now records the CPU's vendor, family, model number, clock and instruction sets (`gvcr.m2.latency.cpu_identity`), and the reported lists' counts, and the campaign was run again; the first records stay. What the numbers name: an Intel family 6 model 143 is Sapphire Rapids (`INTEL_SAPPHIRERAPIDS_X`, `IFM(6, 0x8F)` in the Linux kernel's `arch/x86/include/asm/intel-family.h`, and `GenuineIntel-6-8F` in perf's `tools/perf/pmu-events/arch/x86/mapfile.csv`); an Intel family 6 model 85 is Skylake-SP with steppings 0 to 4 and Cascade Lake from 5 on in perf's map (`GenuineIntel-6-55-[01234]` and `-[56789ABCDEF]`), and since gVisor hides the stepping, the record's instruction sets are what is left to tell them apart (`avx512_vnni` came with Cascade Lake; this is not checked here against an Intel document); an AMD family 25 model 1 is Zen 3 in perf's map (`AuthenticAMD-25-...`, `amdzen3`), the EPYC 7003 line by AMD's naming, not checked here. Containers of one GPU type ran on different CPUs from one launch to the next: Modal does not keep a GPU type on one CPU, so each record names its own.
- The rerun makes the tables and figures: launches `20261209T221144-c7e8d1` on the H100 (from d4ffa97, 66 minutes) and `20261209T231827-33e178` on the L4 (from 5f86c91, 85 minutes; no file of the timing path changed between the two commits). Its H100 container had an Intel family 6 model 143 (Sapphire Rapids) with AVX-512, where the first run's listed AVX2 and FMA only; its L4 container an Intel family 6 model 85 with AVX-512 VNNI (Cascade Lake by the reading above), where the first run's harness looked only for AVX2, FMA and AVX-512F and found all three. `uv run python scripts/m2_latency.py runs` prints the two runs side by side from their records (`gvcr.m2.report.run_comparison_text`); every figure of this entry comes from its output, except the figures of the last item, which only the rerun recorded (`checks.decoder.reported` and `checks.decoder_float32.reported` in its records). Ratios are the rerun's cases a second over the first run's.
  - Equal in both runs, on both GPUs: every metric and count that both recorded for the decoder and for exact scoring (152 numbers each; the rerun recorded 64 more, its new counts). The records hold counts, metrics and a few differing cases as examples, not the full lists. Not equal: the index rows. Each run builds its indexes again on 8 threads, and such a build is not repeatable (above, 8.12-d): on the H100 the shares of the exact lists moved by at most .0037 (the Euclidean index at ef 512 .7981 against .8014, at ef 2,048 .9526 against .9553; the cost row .9655 against .9657), and on the L4 the cost row's Recall@50 was .02588 against .02600, at a share of .966071 against .966080.
  - H100, the GPU rows (the decoder and exact scoring): at the largest batch both ran, within 1.5% except rung 2 run directly at 50 beams and batches of 512 (1.043), rung 0 at 200 beams with the term at 128, the largest batch it fits (1.015), and the published setting, timed at 128 only (1.015 to 1.394, the largest for rung 2 run directly); at every batch both ran 1.006 to 1.779. A request alone run directly (rungs 0, 1 and 2) took 10.83 to 11.94 ms against 18.15 to 20.25, and from the CUDA graph 2.31 and 2.54 ms against 2.43 and 2.67: the optimisation's gain for a request alone (rung 1 over rung 2's graph) is 4.5 to 4.7 times in the one container and 7.2 to 7.5 in the other. Exact scoring on the GPU: 77,918 against 77,177 cases a second, a request alone 0.89 against 0.98 ms.
  - H100, the CPU rows: 54 of 66 (a configuration at a batch size) were 1.079 to 5.336 times faster, exact scoring of a request alone the most (5.336 in cases a second; its median 10.51 ms against 53.19); 12 were slower (0.536 to 0.989): the four re-ranking configurations at batches of 2,048 and on one thread, the two with the top 20,000 by prior at 512 (the two with the top 5,000 were faster there), and exact scoring at 32 and 512. The cost row is the same configuration in both runs, at 6,403 cases a second with batches of 128 against 7,678 with batches of 2,048.
  - L4: the GPU rows 0.941 to 1.011 at every batch both ran (0.966 to 0.995 at the largest); the CPU's seven rows 0.932 to 0.992, the cost row 7,721 against 8,286 cases a second; a request alone 2.61 and 3.22 ms from the graph against 2.61 and 3.21.
  - What the two runs show is that the host matters for what waits on the CPU (a request alone without the graph, the index) and hardly for the GPU's largest batches. Two runs cannot say which part of the host: the CPU's model, its clock, or other work on the same host.
  - The reported lists' counts, new in the rerun: under TF32 the L4 finds 9,018 and 11,269 cases differing in order and 937 and 839 as sets; under float32 60 and 74, and 2 and 5, and on the L4 rung (0) also differs from rung (1) under float32 (58 and 57 in order, 2 and 4 as sets), as the kernels for different shapes round differently. On the L4 under TF32, rung (1)'s reported list has Recall@50 .02728 against the H100's .02722.
- Prices: read 2026-12-09 from modal.com/pricing, per second as printed; a container with an H100, 8 cores and 64 GiB is $5.18 an hour, with an L4 $1.63.
- The RQ-VAE (8.12-f) as described, three seeds: its first level used 3 to 8 of 144 codes, and NDCG@10 was .0204 ± .0005 against .0213 ± .0005 for residual k-means. The control that restarts unused codes kept all 144 at every level and reached .0211 ± .0006. Images (8.12-g): .0191 ± .0002; 25,604 of 25,612 items had an image vector (3 without a main image, 5 whose address answered 404).
