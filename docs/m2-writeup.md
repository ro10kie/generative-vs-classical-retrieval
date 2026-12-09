# Milestone 2: semantic-ID generative retrieval against a classical ladder (draft)

**Question.** On one dataset and one protocol, what does a semantic-ID generative retriever gain
and cost against a tuned classical ladder: in recall over all targets, in recall on items unseen
in training, and in the cost of decoding against a two-tower model with nearest-neighbour search?

*Draft of checkpoint 4. The section on the cost of decoding is filled from the campaign's records
once they are reported; every other number here comes from a record in `results/m2/` made by a
script of this repository, with its commit, configuration and seed. Design decisions and the
alternatives rejected are in [`design.md`](design.md), section 8; what was tried and what failed,
day by day, is in [`WORKLOG.md`](../WORKLOG.md).*

## Data and protocol

Amazon Reviews 2023 (McAuley Lab), as the dataset's authors publish it for benchmarks: the 5-core
files with a split by timestamp, pinned to one Hugging Face commit and converted without deriving
anything again from raw reviews. A case is a user's interaction in the validation or the test
period; its history is the user's earlier interactions, cut to the last 20. A model ranks the
whole catalogue: for validation cases the items first seen before the test period, for test cases
every item. Recall@K and NDCG@K are computed over that full ranking, with no sampled negatives.

Two categories. Video_Games (25,612 items) is where the pipeline was checked against published
numbers (SpecGR, arXiv 2410.02939): the test cases match its Table A2, a SASRec of RecBole's
default sizes lands within 10% of its SASRec, and the generative retriever at its TIGER's sizes
reaches the floor set from its TIGER on targets seen in training. Home_and_Kitchen (763,636 items,
21.4 million training rows) is the headline category: 3.19 million validation cases and 3.51
million test cases, of which 14.9% and 44.6% target an item with no training row ("unseen").

Every neural rung was tuned on validation only, three seeds a configuration. The test period was
read once a configuration, after it was frozen, and every read is logged
(`results/m2/heldout_log.jsonl`).

## The ladder on Home_and_Kitchen

Five rungs, from simple to elaborate: popularity in a window of 365 days; co-visitation;
SASRec trained with cross-entropy over the full catalogue; the content two-tower, M1's two-tower
with an item tower over each item's frozen text vector; and the generative retriever, an
encoder-decoder over semantic IDs (three levels of 256 codes from residual k-means of the text
vectors, and a fourth code that numbers the items sharing the first three) decoded by beam search
constrained by a trie of the catalogue. The README holds the full tables; in NDCG@10 on the test
period, means over three seeds:

| Rung | NDCG@10 | Recall@50 | Recall@50, seen targets | Recall@50, unseen targets |
|---|---|---|---|---|
| Popularity | .00210 | .01055 | .01904 | 0 |
| Co-visitation | .00275 | .00989 | .01785 | 0 |
| SASRec | .00279 | .01428 | .02579 | 0 |
| Content two-tower | .00329 | .01671 | .02999 | .00022 |
| Generative retriever | .00351 | .01692 | .03054 | .00001 |

(`results/m2/test/`, commit `4f2c12f`, one NVIDIA H100, PyTorch 2.15.0, CUDA 13.2; data at
Hugging Face commit `2b6d039`.)

- The order of validation holds. The generative retriever's lead over the content two-tower on
  all cases, .00022, is just under the .00023 from which this project counts a difference between
  two configurations (twice the largest spread over seeds on validation, fixed before the test
  period was read). On targets seen in training it is .00040, and every seed of the one is above
  every seed of the other.
- Neither of the two leading rungs finds unseen targets. Unseen targets are 44.6% of the test
  cases; the content two-tower reaches .00022 of them in Recall@50 and the generative retriever
  .00001, where a list of 50 unseen items drawn at random would reach .00040. The content
  two-tower without the popularity prior in its score reaches .00463, and the list of the items
  nearest in text to a case's last item, with nothing trained, .00805.
- Each trained rung's reported list adds a popularity term chosen on validation: for the content
  two-tower the log share of an item in the last 365 days of training, for SASRec and the
  generative retriever the ratio of that share to the whole period's. It is what pushes unseen
  items down in the content two-tower's list, and what lifts it from .00158 to .00329 in NDCG@10.

## Where the rungs lose

On validation (`docs/design.md`, 8.11-o), the order of the rungs is the same at every history
length and whether or not the history holds new items, so no rung's result rests on one slice.
The generative retriever's misses are decided at the first code: in half of the seen cases the
beam of 200 holds no item with the target's first code, and there the model ranks that code 31st
or lower of 256 in 87% of the cases before anything is decoded. A wider beam or another numbering
of colliding items does not reach these targets; the model's ranking of the first code would have
to change. Recall rises with the size of a target's collision group, so collisions are not where
it loses. An unseen target's first code is among the model's first ten in 22% of the unseen cases,
so the codes carry something of a new item's text, but the whole code is reached in .01% of them:
the model was never trained to end on a code with no training row.

## The cost of decoding

*Pending the campaign's records (`results/m2/latency/`, `scripts/m2_latency.py`): the three rungs
of the beam search and half precision against the content two-tower scored exactly on the same
GPU and served from a nearest-neighbour index on the CPU; requests a second and the cost of a
million requests on an H100 and an L4, at the prices of the day; the figures from
`scripts/make_figures.py`.*

What is already measured, on one H100 (Modal), with Home_and_Kitchen's decoder (seed 0, 12.5M
parameters, 4 + 4 layers of width 256, codes of 256, 256, 256 and 1,025), against the search as
checkpoint 2 left it (`results/m2/latency/compare-*.json`, `profile-*.json`):

- Where the time went. At the largest batches, 50 of 70 to 76 ms went to the self-attention over
  the cache: one query a row over at most four positions, which PyTorch's fused attention ran with
  a kernel made for long sequences. A request alone took 11 to 19 ms with the GPU busy 14% of it:
  the cost of launching a few hundred small kernels one by one.
- Three changes, each measured alone at its commit: the first position decoded with one row a
  case instead of one a beam (1.25 times faster at the largest batches); the self-attention over
  the cache computed directly (2.7 to 2.9 times at the largest batches, a little slower at small
  ones); and the search recorded once as a CUDA graph and replayed (a request alone 2.3 to 2.6 ms
  against 11.0 to 11.4, about 4.5 times faster; 3.0 to 3.3 times at batches of 32). The replay
  returns the search's own lists, bit for bit.
- Identical within rounding. Under float32 products, the reported lists of the optimised search
  differ from the original's in order in 60 and 73 of 16,384 cases (50 beams; 200 beams with the
  term) and as sets in 2 and 2, and Recall@50 and NDCG@10 are the same to five decimals: changing
  the shapes of the products changes the order of their sums, and near-ties flip.
- TF32 matters more than any of these changes. The same search under TF32 and under float32
  products returns lists that differ in order in 12,136 and 14,039 of the 16,384 cases, and as
  sets in 1,756 and 1,530; Recall@50 moves by .00007 and NDCG@10 by .00002. Every list of the
  ladder was scored under TF32; these differences are well under the .00023 that counts, and come
  from 16,384 sampled validation cases, not all of them.

## Two ablations of the tokenizer

On Video_Games, validation only, the frozen decoder configuration with three seeds
(`results/m2/valid/`; NDCG@10, mean ± standard deviation over seeds):

| Tokenizer | NDCG@10 | Recall@50 | Recall@50, seen | Codes used a level | Items alone with their codes |
|---|---|---|---|---|---|
| Residual k-means of text vectors (frozen) | .0213 ± .0005 | .1042 ± .0008 | .1443 | 144 / 144 / 144 | 54% |
| SpecGR's RQ-VAE | .0204 ± .0005 | .0991 ± .0012 | .1374 | 3–8 / 144 / 144 | 37% |
| Text and image vectors, residual k-means | .0191 ± .0002 | .0972 ± .0010 | | 144 / 144 / 144 | |

- The RQ-VAE, written here from SpecGR's configuration (an MLP encoder and decoder, three levels
  of 144 codes with a moving-average codebook, 10,000 epochs), collapsed its first level to 3 to 8
  of its 144 codes, and fell below residual k-means on every metric. SpecGR's own code starts its
  codebooks in a way that does not keep the k-means start it computes; the start here is the one
  its description gives (`docs/design.md`, 8.12-f). A control that restarts unused codes is being
  run. *(Its result goes here.)*
- Images did not help. Adding each item's CLIP ViT-B/32 image vector beside its text vector before
  residual k-means (25,604 of 25,612 items have one) lowered NDCG@10 from .0213 to .0191. The
  pictures are those of one crawl in 2023, and CLIP was not trained on these products to anyone's
  knowledge; the ablation does not say what a tuned image tower would do.

## What failed

- An HNSW index over the content two-tower's vectors with its popularity prior as one more
  coordinate, searched by inner product, returned less than half of the exact list's items at an
  ef of 2,048. The vectors were made of one length by one more coordinate (Bachrach et al., 2014)
  and searched by Euclidean distance instead, and a second way, the items of the highest prior and
  a cosine index's first items re-ranked exactly, was added.
- The first record of the CUDA graph's step checked identical lists under float32 products with a
  graph recorded under TF32; the check was void, and recordings are now made for each precision.
- A first probe of the search's consistency on 256 cases suggested that only the second change
  flipped near-ties; on 16,384 cases the first one already did.

## What is not shown

- No serving system: the campaign times batches one after another, with no queue, network or
  arrivals (`docs/design.md`, 8.12-c).
- No second retriever for unseen items, which no reported list finds; the project's scope leaves
  it out and names it as the next question.
- One seed of each model is timed; the cost is that of seed 0's checkpoints.
- No result on Electronics or any other category; images on Video_Games only.
- The LLM arm of the original plan (checkpoint 5) is not part of this draft.

## Reproducing

`README.md` gives the commands; every table above has a script behind it
(`scripts/make_results_table.py --milestone m2`), and notebooks `notebooks/m2_*.ipynb` run the
same package functions cell by cell.
