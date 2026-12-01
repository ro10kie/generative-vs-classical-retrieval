# Worklog

Dated log of what was tried, what happened, what was found, what failed, technical decisions, and what is next. Newest entry first. Failed attempts stay in the log.

## 2026-11-30

**Tried.** Set up the repository. Re-checked the external facts the project relies on.

**Found.**
- OTTO dataset README: train 12,899,779 sessions, 1,855,603 items, 216,716,096 events; data licensed CC-BY 4.0. The organizers' repository provides `src/testset.py` (cuts a truncated validation set from train sessions) and `src/evaluate.py` (competition metric), described in `KAGGLE.md`.
- Competition metric: Recall@20 per event type, weighted 0.10 clicks + 0.30 carts + 0.60 orders. The click label is the next click after the truncation point; cart and order labels are all carts and orders after it.
- Kaggle still accepts late submissions; limit 5 per day. Final private leaderboard: rank 1 0.60503, rank 50 0.58994, ranks 128-129 0.58318.
- The organizers' published Recall@20 baselines (SASRec 0.307, GRU4Rec+ 0.443, TRON 0.472; arXiv 2307.14906, Table 2) use a different protocol from the competition: click events only, minimum item support 5, minimum session length 2, the last week as the test set, all test events evaluated. Comparing against them needs a separate evaluation path that reproduces this protocol.

**Next.** Write the evaluation protocol (`docs/design.md`, section 4) and the data pipeline for checkpoint 1.
