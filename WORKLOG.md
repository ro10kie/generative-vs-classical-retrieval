# Worklog

Dated log of what was tried, what happened, what was found, what failed, technical decisions, and what is next. Newest entry first. Failed attempts stay in the log.

## 2026-12-01

**Tried.** Wrote the evaluation protocol and harness, converted the data, built the validation split, reproduced the published co-visitation + rules notebook ("Candidate ReRank Model - [LB 0.575]", version 5), and made the first Kaggle late submission. Moved all run logic into the package behind a configuration file (`configs/m1.toml`) and added experiment notebooks that call it.

**Found.**
- Correction to the 2026-11-30 entry: the organizers' published Recall@20 numbers come from the TRON code, whose OTTO path applies neither minimum item support 5 nor minimum session length 2 (those are in the paper's text only). It reduces sessions to clicks, keeps the last 51 clicks (201 for GRU4Rec+), and evaluates every position after the first click. `docs/design.md`, section 4.4.
- Data: counts match the dataset README exactly (train 216,716,096 events, 12,899,779 sessions, 1,855,603 items; full test week 13,851,293 events, 1,671,803 sessions). All timestamps are milliseconds. The Kaggle test sessions are prefixes of the full test-week sessions.
- Validation split (7 days, seed 42): 1,783,737 sessions, 7,579,188 visible events; 163,441,169 events left for training. No validation session has item 0 as its next click, so the item-0 quirk (decision 4.2-a) affects nothing here.
- The reproduced notebook's padding lists are always empty: it filters the integer `type` column with the strings `'clicks'` / `'orders'`. Padding as intended changes the validation score by +0.0001.
- Validation (full split, commit 8557950, Apple M4 / 16 GB, CPU only):

  | Rung | Recall@20 score | clicks | carts | orders |
  |---|---|---|---|---|
  | popularity | 0.0113 | 0.0136 | 0.0135 | 0.0099 |
  | co-visitation + rules, padded | 0.5647 | 0.5251 | 0.4075 | 0.6500 |
  | co-visitation + rules, not padded | 0.5646 | 0.5251 | 0.4073 | 0.6499 |

  The notebook reports a validation score of 0.5647 for the same method.
- Kaggle late submission 1 (2026-12-01, file from commit 5fa0f1d, co-visitation + rules padded, refit on all four training weeks): public 0.57549, private 0.57539. The notebook's public score is 0.575. As a post-competition late submission this is below that year's top-10% threshold (0.578). The first rows of the file match the notebook's printed submission exactly.
- Kaggle now reports 100 late submissions per day for this competition, not 5.

**Failed, then fixed.**
- NDCG renumbered positions after removing repeated predictions, which moved later hits up. Repeats now keep their slot and earn nothing.
- The buy2buy matrix gave every pair weight 1: a literal summed inside a polars `agg()` does not broadcast to the group length. Weights are now materialised per pair before summing. Caught by the transcription test.
- Co-visitation ranks overflowed Int16: popular items have more than 32,767 co-visited items before the top-k cut.
- Popularity results were keyed by the rule settings it does not use, so changing padding wrote it twice.

**Technical decisions.**
- Evaluation protocol decisions 4.1-a to 4.4-a (`docs/design.md`, section 4): 7-day window, a vectorised split and metric tested for exact agreement with the organizers' unmodified scripts, item-0 quirk reproduced, 10% development subsample never reported, competition setting for the Kaggle ladder with a strict-setting check of the final GBDT, refit on four weeks before held-out use, 51-click window for the organizers' protocol.
- Co-visitation reproduction (`docs/design.md`, section 5.1): deterministic tie-breaks, float64 weight sums, padding as intended with a switch to reproduce the notebook.
- Co-visitation runs on the laptop CPU in session chunks (peak memory 8.1 GB; three matrices in about 9 minutes on the validation data).
- Every result file records its configuration, seed, commit and environment; held-out reads and Kaggle submissions need an explicit `allow_heldout=True` and are logged in `results/m1/heldout_log.jsonl`.

**Next.** GBDT re-ranker over the co-visitation candidates (checkpoint 2).

## 2026-11-30

**Tried.** Set up the repository. Re-checked the external facts the project relies on.

**Found.**
- OTTO dataset README: train 12,899,779 sessions, 1,855,603 items, 216,716,096 events; data licensed CC-BY 4.0. The organizers' repository provides `src/testset.py` (cuts a truncated validation set from train sessions) and `src/evaluate.py` (competition metric), described in `KAGGLE.md`.
- Competition metric: Recall@20 per event type, weighted 0.10 clicks + 0.30 carts + 0.60 orders. The click label is the next click after the truncation point; cart and order labels are all carts and orders after it.
- Kaggle still accepts late submissions; limit 5 per day. Final private leaderboard: rank 1 0.60503, rank 50 0.58994, ranks 128-129 0.58318.
- The organizers' published Recall@20 baselines (SASRec 0.307, GRU4Rec+ 0.443, TRON 0.472; arXiv 2307.14906, Table 2) use a different protocol from the competition: click events only, minimum item support 5, minimum session length 2, the last week as the test set, all test events evaluated. Comparing against them needs a separate evaluation path that reproduces this protocol.

**Next.** Write the evaluation protocol (`docs/design.md`, section 4) and the data pipeline for checkpoint 1.
