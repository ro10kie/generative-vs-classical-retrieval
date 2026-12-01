# Design

Status: skeleton. Sections marked *Pending* are filled in as the work reaches them. Every design choice lists its options, their trade-offs and a recommendation; the chosen option and the rejected ones stay in this file.

## 1. Question

At real e-commerce scale, what does semantic-ID generative retrieval gain and cost compared with well-tuned classical methods?

The project has two milestones:

- **M1 (this milestone):** a classical multi-stage pipeline on OTTO: a baseline ladder from popularity to a GBDT re-ranker, a two-tower retriever, a C++ online retrieval path, and a real-time session-feature path.
- **M2 (later):** semantic-ID generative retrieval on Amazon Reviews 2023, compared against the classical ladder.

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

*Pending: written and confirmed line by line before any number is reported.*

Rules that apply throughout:

1. Time-based split only; features use only data from before the prediction time.
2. Full-catalog Recall@K and NDCG@K; no sampled negatives.
3. One fixed baseline ladder in one results table.
4. At least 3 random seeds for neural models; mean and spread reported.
5. The OTTO test labels are public. They are never used for tuning.

To be specified here:

- 4.1 Local validation split (the organizers' `src/testset.py` protocol applied to the last part of train).
- 4.2 Labels and the competition metric: Recall@20 per event type, weighted 0.10 clicks + 0.30 carts + 0.60 orders.
- 4.3 Point-in-time feature construction.
- 4.4 Reproduction of the organizers' click-only protocol (click events only, minimum item support 5, minimum session length 2, last week as test) for comparison with their published Recall@20 baselines.

### 4.5 Use of held-out data with public labels

The OTTO test labels have been public since 2023. They are never used for tuning, model selection or feature design; all of that happens on the local validation split cut from train.

The test week is used in exactly two ways:

1. **Kaggle late submissions**, at most 5 per day. Each is logged in `WORKLOG.md` (date, commit, method, public and private score).
2. **The organizers' click-only Recall@20 yardstick.** Their published baselines (GRU4Rec+ 0.443, TRON 0.472) are reported on the test week, so a comparable number needs it.
   - The test week is evaluated only for the final configuration of each ladder rung, with all of its seeds together, after that configuration has been frozen on validation.
   - Ablations and every other comparison are reported on validation only.
   - Each test-week evaluation is logged in `WORKLOG.md` (date, commit, configuration, result).

Rejected: evaluating every final model on the test week. With many ablation variants this becomes repeated looks at the test set, which is model selection on test data in practice.

## 5. Architecture

*Pending.*

- 5.1 Offline pipeline: data conversion, candidate generation, re-ranking, evaluation.
- 5.2 Two-tower retriever and ANN index.
- 5.3 C++ online retrieval path.
- 5.4 Streaming session-feature path (Kafka, Flink, online store).

## 6. Design choices

Each entry: options, trade-offs, recommendation, decision.

- 6.1 Two-tower objective variants (in-batch sampled softmax, logQ popularity correction, mixed negatives). *Pending, before checkpoint 3.*
- 6.2 Negative sampling. *Pending, before checkpoint 3.*
- 6.3 ANN index type and library (hnswlib or Faiss). *Pending, before checkpoint 3.*
- 6.4 Cloud CPU instance for load tests. *Pending, before checkpoint 4.*
- 6.5 Online store for session features. *Pending, before checkpoint 5.*
- 6.6 Flink SQL versus the Flink Python API. *Pending, before checkpoint 5.*

## 7. Rejected alternatives

*Pending. Each rejected option is recorded here with the reason.*
