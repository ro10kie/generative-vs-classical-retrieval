# Milestone 2: semantic-ID generative retrieval against a classical ladder (draft)

**Question.** On one dataset and one protocol, what does a semantic-ID generative retriever gain
and cost against a tuned classical ladder: in recall over all targets, in recall on items unseen
in training, and in the cost of decoding against a two-tower model with nearest-neighbour search?

*Draft of checkpoint 4. Every number here comes from a record in `results/m2/` made by a script of
this repository, with its commit, configuration and seed. Design decisions and the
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
numbers (SpecGR, arXiv 2410.02939): the test cases match its Table A2; a SASRec of RecBole's
default sizes reaches a Recall@50 of .0542 and an NDCG@50 of .0174 on the test period, 14% and 8%
above SpecGR's SASRec (.0477 and .0162; the floor was no more than 10% below); and on targets seen
in training the generative retriever's final configuration reaches a Recall@50 of .1457 against
its TIGER's .1472 (the floor, again, 10% below). SpecGR's SASRec configuration is not published,
so a result above its number is not a failure (test records
`results/m2/test/Video_Games-sasrec-reference-a9b4095fb8-*.json`, commit 69494fe, and
`Video_Games-generative-final-07dda125af-*.json`, 2129d82, scored on a laptop CPU from checkpoints
trained on Modal: SASRec on an L4, the generative retriever on an H100). Home_and_Kitchen (763,636 items,
21.4 million training rows) is the headline category: 3.19 million validation cases and 3.51
million test cases, of which 14.9% and 44.6% target an item with no training row ("unseen").

Every neural rung was tuned on validation only, three seeds a configuration. The test period was
read once a configuration, after it was frozen, and every read is logged
(`results/m2/heldout_log.jsonl`).

## The ladder on Home_and_Kitchen

Five rungs: popularity in a window of 365 days; co-visitation;
SASRec trained with cross-entropy over the full catalogue; the content two-tower, M1's two-tower
with an item tower over each item's frozen text vector; and the generative retriever, an
encoder-decoder over semantic IDs (three levels of 256 codes from residual k-means of the text
vectors, and a fourth code that numbers the items sharing the first three) decoded by beam search
constrained by a trie of the catalogue. On the test period, means over three seeds (full tables in [`results.md`](results.md)):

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

On validation (`docs/design.md`, 8.11-o; for the generative retriever
`results/m2/slices/genret-ea6c24f00b-seed*-days365.json`, commit 2af8f5f, on an H100 and two
H200s), the order of the rungs is the same at every history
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

The campaign (`scripts/m2_latency.py`; records in `results/m2/latency/`) times, for the same
65,536 validation cases of Home_and_Kitchen, what a request costs from a history in host memory
to a list of 50 item indices in host memory: the beam search (seed 0's decoder, 12.5M
parameters, 4 + 4 layers of width 256, codes of 256, 256, 256 and 1,025) and the content
two-tower (seed 0). One container with an H100, 8 cores and 64 GiB times the full grid, one with
an L4 the headline rows. Batches run one after another; there is no queue, network or arrival
process. Each row is the median of three shuffled repeats.

| On the H100 | A request alone | Cases a second, best batch | $ a million requests |
|---|---|---|---|
| Beam search as checkpoint 2 left it, 200 beams + term | 11.4 ms | 1,891 | 0.76 |
| Optimised, from its CUDA graph, 200 beams + term | 2.5 ms | 6,696 | 0.21 |
| Optimised, from its CUDA graph, 50 beams | 2.3 ms | 19,777 | 0.07 |
| Content two-tower, exact on the GPU | 0.89 ms | 77,918 | 0.02 |
| Content two-tower, index on the CPU (8 threads) | 1.7 ms (2.2 on 1 thread) | 6,403 | 0.22 (0.04 for its cores alone) |

*Records `results/m2/latency/Home_and_Kitchen-H100-grid-20261209T221144-c7e8d1.json` (commit
d4ffa97) and `Home_and_Kitchen-L4-headline-20261209T231827-33e178.json` (5f86c91, the same timing
code), made by `scripts/m2_latency.py run` on Modal: an NVIDIA H100 80GB HBM3 with a GenuineIntel
CPU of family 6, model 143 (Sapphire Rapids; AVX-512); an NVIDIA L4 with a GenuineIntel CPU of
family 6, model 85 (AVX-512 with VNNI); 8 cores and 64 GiB each; PyTorch 2.15.0, CUDA 13.2, TF32
products; prices read from modal.com/pricing on 2026-12-09 (H100 container $5.18 an hour, L4
container $1.63). The best batch is the one with the most cases a second; the CPU row is the
rule's choice (below).*

![Cases a second by batch size on the H100](figures/m2-decoding-throughput.png)

- The reported list (200 beams and the window's term) costs almost twelve times what the two-tower's
  exact scoring costs on the same GPU, and a request alone takes almost three times as long.
  At 50 beams the gap is four times. On the L4 container the order is the same.
- On the H100 the optimisation divided the search's cost by 2.9 to 3.5 at the largest batches
  (from the search as checkpoint 2 left it to its CUDA graph) and by four and a half for a request
  alone; on the L4 by 2.0 to 2.2 and by 8 to 10 (26 to 27 ms against 2.6 to 3.2). The
  design guessed two things (`docs/design.md`, 8.12-e): that nothing would change the order of
  magnitude against the two-tower, which held, and that changes keeping the lists identical
  would gain only 1.2 to 1.5 times at large batches, which did not: the guess counted on the
  first position's waste and did not know where the rest of the time went.
- Serving the two-tower's reported score from an index is harder than its exact scoring
  suggests, because the score adds a popularity prior to a cosine: an index over the vectors
  with the prior as one more coordinate returned less than half of the exact lists' items. Two
  ways do better: the vectors made of one length by one more coordinate (Bachrach et al., 2014)
  in a Euclidean index (.953 of the exact lists at ef 2,048), and the 20,000 items of the highest
  prior with a cosine index's first 100, re-ranked exactly (.966, and the fastest of those above
  95%). On 8 CPU threads this serves 6,403 cases a second.

![The cost of a million requests on each GPU's container; the CPU path also at its cores and memory alone](figures/m2-cost-per-million.png)

What the optimisation consisted of, measured on an H100 against the search as checkpoint 2 left
it, each comparison with the changes before it in place (`results/m2/latency/compare-*.json`,
`profile-*.json`):

- Where the time went. At the largest batches, 50 of 70 to 76 ms went to the self-attention over
  the cache: one query a row over at most four positions, which PyTorch's fused attention ran with
  a kernel made for long sequences. A request alone took 14 to 19 ms in the profiles, with the GPU
  busy 13 to 15% of it: the cost of launching a few hundred small kernels one by one, which ties
  it to the container's host. Without the graph a request alone took 10.5 to 12.9 ms in four H100
  containers of the campaign and the step comparisons and 18.2 to 20.3 ms in two others; the two
  slow ones listed no AVX-512, but a profiling container that listed it took 17.0 to 21.2 ms, so
  the CPU's flags do not decide it. The replay from a CUDA graph took 2.3 to 2.8 ms in every H100
  container that timed it, 2.6 and 3.2 ms in both L4 containers.
- Three changes: the first position decoded with one row a case instead of one a beam (1.25
  times faster at the largest batches); with it, the self-attention over the cache computed
  directly (the two together 2.7 to 2.9 times at the largest batches, 0.87 to 0.94 at batches of 1
  and at 32 with 50 beams); and, with both, the search recorded
  once as a CUDA graph and replayed (a request alone 2.3 to 2.6 ms against 11.0 to 11.4; 3.0 to
  3.3 times at batches of 32). The replay returns the search's own lists, bit for bit.
- Identical within rounding. Under float32 products, the reported lists of the optimised search
  differ from the original's in order in 60 and 73 of 16,384 cases (50 beams; 200 beams with the
  term) and as sets in 2 and 2 on the H100, 60 and 74 and 2 and 5 on the L4; in a probe outside
  the repository on the H100, Recall@50 and NDCG@10 were the same to five decimals (the campaign
  records the counts under float32, not the metrics). Changing the shapes of the products changes
  the order of their sums, and near-ties flip.
- Under TF32 products, which every list of the ladder was scored with, the same comparison finds
  far more: 8,599 and 11,044 cases differing in order and 906 and 801 as sets on the H100; Recall@50 at 200 beams with the term is .02728 against .02722 and
  NDCG@10 the same. Both are well under the .00023 that counts, and come from 16,384 sampled
  validation cases, not all of them.
- Half precision (bfloat16) from the CUDA graph is another 1.3 to 1.7 times faster on the H100
  (1.3 to 1.9 on the L4), and its
  lists are not those of float32: no case keeps its 50 items in the same order, 96% of the items
  are in common, and Recall@50 is a little lower at 50 beams (.0216 against .0221).

## Two ablations of the tokenizer

On Video_Games, validation only, the frozen decoder configuration with three seeds
(`results/m2/valid/`; NDCG@10, mean ± standard deviation over seeds):

| Tokenizer | NDCG@10 | Recall@50 | Recall@50, seen | Codes used a level | Items alone with their codes |
|---|---|---|---|---|---|
| Residual k-means of text vectors (frozen) | .0213 ± .0005 | .1042 ± .0008 | .1443 | 144 / 144 / 144 | 54% |
| SpecGR's RQ-VAE | .0204 ± .0005 | .0991 ± .0012 | .1374 | 3–8 / 144 / 144 | 37% |
| SpecGR's RQ-VAE, unused codes restarted (control) | .0211 ± .0006 | .1024 ± .0015 | .1419 | 144 / 144 / 144 | 82% |
| Text and image vectors, residual k-means | .0191 ± .0002 | .0972 ± .0010 | .1348 | 144 / 144 / 144 | 50% |

(`results/m2/valid/genret-{13a9051f7f,b19022eaf1,70a98e207a,1028334d11}-seed{0,1,2}.json`, from
commits `66f4c57` and `9fb6320` (residual k-means, checkpoint 2), `da35cf6` (RQ-VAE), `3f1e50e`
(control) and `6bf3426` (images); each run on one NVIDIA H100 on Modal, PyTorch 2.15.0, CUDA 13.2;
the image vectors were made on an L4 (`results/m2/images/Video_Games-embed.json`, ee5026b).
These training records name the GPU, not the CPU; the tokenizers' statistics are in
`results/m2/codes/`.)

- The RQ-VAE, written here from SpecGR's configuration (an MLP encoder and decoder, three levels
  of 144 codes with a moving-average codebook, 10,000 epochs), collapsed its first level to 3 to 8
  of its 144 codes, and fell below residual k-means on every metric. SpecGR's own code starts its
  codebooks in a way that does not keep the k-means start it computes; the start here is the one
  its description gives (`docs/design.md`, 8.12-f). A control that changes one thing, restarting
  a code whose moving-average count falls below one, kept all 144 codes at every level and
  brought the RQ-VAE level with residual k-means (.0211 against .0213): the collapse, not the
  RQ-VAE as such, cost the difference.
- Images did not help. Adding each item's CLIP ViT-B/32 image vector beside its text vector before
  residual k-means (25,604 of 25,612 items have one) lowered NDCG@10 from .0213 to .0191. The
  pictures are those of one crawl in 2023, and whether CLIP saw these product pictures in its own
  training is not known; the ablation does not say what a tuned image tower would do.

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
- The design's guess that the optimisation would gain 1.2 to 1.5 times at large batches was wrong
  by a factor of about two: the profile found that most of a large batch went to one kernel, the
  self-attention over the cache, which the guess, made without a profile inside the layers, could
  not see.

## What is not shown

- No serving system: the campaign times batches one after another, with no queue, network or
  arrivals (`docs/design.md`, 8.12-c).
- No second retriever for unseen items, which no reported list finds; the project's scope leaves
  it out and names it as the next question.
- One seed of each model is timed; the cost is that of seed 0's checkpoints.
- The campaign was run twice, because the first run's records named no CPU and counted the
  search's output rather than the reported lists; the numbers here are the rerun's
  (`scripts/m2_latency.py runs` sets the two side by side). Every metric and count both runs
  recorded for the decoder and exact scoring is equal (the records hold no full lists); the HNSW indexes, rebuilt, moved their
  shares by at most .004. On the H100 the GPU's largest batches moved by at most 4.3% (outside the
  published setting), but what waits on the host moved more: a request alone run directly (rungs 0
  to 2) took 10.8 to 11.9 ms against 18.2 to 20.3, and the graph gained 4.5 to 4.7 times over
  rung 1 there and 7.2 to 7.5 in the first run, and the CPU rows ranged from 0.54 to 5.3 times. Two runs cannot tell
  the CPU's model from other work on the host.
- No result on Electronics or any other category; images on Video_Games only.
- No LLM as the generator: the arm planned for Video_Games alone was dropped (`docs/design.md`, 8.1, gives the reasons).

## Reproducing

`README.md` gives the commands; every table above has a script behind it
(`scripts/make_results_table.py --milestone m2`), and notebooks `notebooks/m2_*.ipynb` run the
same package functions cell by cell.
