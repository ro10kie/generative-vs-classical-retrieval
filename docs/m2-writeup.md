# Generative retrieval with semantic IDs against a classical ladder: a lead too small to count, at almost twelve times the decoding cost

*Part 2 of 2. Part 1 builds the classical side, end to end, on another dataset:
[`m1-writeup.md`](m1-writeup.md).*

**Question.** On one dataset and one protocol, what does a semantic-ID generative retriever gain
and cost against a tuned classical ladder: in recall over all targets, in recall on items unseen
in training, and in the cost of decoding against a two-tower model with nearest-neighbour search?

**In short.** On Amazon Reviews 2023, Home_and_Kitchen (763,636 items), on the test period:

- The generative retriever is first of five methods, .00351 in NDCG@10 against .00329 for the
  content two-tower. The lead, .00022, is just under the .00023 from which this project counts a
  difference.
- Neither finds items unseen in training, which are 44.6% of the test targets. A list of the
  items nearest in text to a user's last item, with nothing trained, finds more of them than any
  trained model.
- Decoding is what the lead costs. On an H100 a million requests cost $0.76 before the beam
  search was optimised and $0.21 after, against $0.02 for the two-tower's exact scoring.

The values are small throughout: each list is drawn from the whole catalogue for a later period,
and the unseen targets, which no trained model finds, are nearly half of the cases.

## How a generative retriever works

A classical retriever *scores* items. A two-tower model, for example, turns the user's history
into a vector and every item into a vector, and returns the items whose vectors lie nearest.

A generative retriever *writes the item out*. Every item first gets a **semantic ID**: a short
tuple of code numbers made from the item's text, so that items with similar text share their
leading codes. A Transformer then reads the user's history as a sequence of these codes and
generates the codes of the next item, one at a time, the way a language model generates words.

```
making the IDs (once)
  item text ─► text vector ─► residual k-means ─► three codes, plus a fourth
                                                  that tells apart items sharing all three

recommending
  the last 20 items, as codes ─► encoder ─► decoder writes code 1, 2, 3, 4 ─► one item
```

The parts, as built here:

- **The tokenizer.** Each item's title, features, categories and description are encoded by a
  frozen text model (sentence-t5-base). *Residual k-means* clusters those vectors into 256
  groups (144 on the smaller category), which gives the first code; clusters what is left over after subtracting the group's
  centre, which gives the second; and once more for the third. A fourth code numbers the items
  that share the first three.
- **The model.** An encoder-decoder Transformer (4 + 4 layers of width 256, 12.5M parameters)
  trained to generate the next item's four codes from the history.
- **The search.** A *beam search* keeps the best 50 or 200 partial IDs after each of the four
  steps. A *trie* of the catalogue's IDs forbids any code that leads to no item, so every
  finished beam is a real item. A *KV cache* keeps each layer's attention keys and values from
  the earlier steps, so that a step computes only the new position.

The idea's attraction is that an item nobody has interacted with still has text, and therefore
an ID. Whether the model can then recommend it is the second part of the question. Its price is
the search: four decoder steps over up to 200 beams, where a two-tower model needs one matrix
product.

**What it is compared with.** A *ladder* of four classical methods, each rung a step up in what
the model can read:

1. popularity in a window of 365 days;
2. co-visitation (items that occur in the same histories);
3. SASRec, a Transformer over item identifiers, trained with cross-entropy over the full
   catalogue;
4. the content two-tower: part 1's two-tower with an item tower over each item's frozen text
   vector, so that it too can read a new item's text.

Each trained model's reported list also adds a *popularity term* chosen on validation: for the
content two-tower the log share of an item in the last 365 days of training (its *prior*), for
SASRec and the generative retriever the ratio of that share to the whole period's. In the tables
below, "200 beams + popularity term" is the generative retriever's reported list.

Two more words. A *case* is one user interaction to be predicted. A configuration is *frozen*
when its values are fixed and recorded before it is scored on the test period.

Every number here comes from a record in `results/m2/` made by a script of the repository, with
its commit, configuration and seed, except where the text names another source: a published
paper, a guess written down in the design, one probe outside the repository. Design decisions and
the alternatives rejected are in [`design.md`](design.md), section 8; what was tried and what
failed, day by day, is in [`WORKLOG.md`](../WORKLOG.md).

## Data and protocol

Amazon Reviews 2023 (McAuley Lab), as the dataset's authors publish it for benchmarks: their
"5-core" files, already filtered to users and items with enough interactions, with a split by
timestamp. The files are pinned to one Hugging Face commit and converted without deriving
anything again from raw reviews.

A case is a user's interaction in the validation or the test period; its history is the user's
earlier interactions, cut to the last 20. A model ranks the whole catalogue: for validation cases
the items first seen before the test period, for test cases every item. Recall@K and NDCG@K are
computed over that full ranking, with no sampled negatives. This is a hard setting, and it is why
the numbers look small: the right item must come in the top 10 or 50 of the whole catalogue
(763,636 items in the headline category), for a period the model has not seen.

Two categories were used.

**Video_Games** (25,612 items) is where the pipeline was checked against published numbers
(SpecGR, arXiv 2410.02939), with a bar set beforehand: no more than 10% below the published
value.

- The test cases match SpecGR's Table A2.
- A SASRec of RecBole's default sizes reaches a Recall@50 of .0542 and an NDCG@50 of .0174 on the
  test period, 14% and 8% above SpecGR's SASRec (.0477 and .0162). SpecGR's SASRec configuration
  is not published, so a result above its number is not a failure.
- On targets seen in training, the generative retriever's final configuration reaches a Recall@50
  of .1457 against .1472 for SpecGR's TIGER, inside the bar.

**Home_and_Kitchen** (763,636 items, 21.4 million training rows) is the headline category: 3.19
million validation cases and 3.51 million test cases, of which 14.9% and 44.6% target an item
with no training row. These are the *unseen* targets.

Every neural model was tuned on validation only. Each frozen configuration and each ablation has
three seeds; many of the configurations tried on the way have one. The test period was read once
a configuration, after it was frozen. On Video_Games two results, co-visitation's and the content
two-tower's, were voided for a fault in the code and evaluated again after the fix. Every read
and both voids are logged (`results/m2/heldout_log.jsonl`).

*Video_Games test records: `results/m2/test/Video_Games-sasrec-reference-a9b4095fb8-*.json`
(commit 69494fe) and `Video_Games-generative-final-07dda125af-*.json` (2129d82), scored on a
laptop CPU from checkpoints trained on Modal: SASRec on an L4, the generative retriever on an
H100.*

## The ladder on Home_and_Kitchen

On the test period, means over three seeds for the three trained models (popularity and
co-visitation are fitted once; full tables in [`results.md`](results.md)):

| Method | NDCG@10 | Recall@50 | Recall@50, seen targets | Recall@50, unseen targets |
|---|---|---|---|---|
| Popularity | .00210 | .01055 | .01904 | 0 |
| Co-visitation | .00275 | .00989 | .01785 | 0 |
| SASRec | .00279 | .01428 | .02579 | 0 |
| Content two-tower | .00329 | .01671 | .02999 | .00022 |
| Generative retriever | .00351 | .01692 | .03054 | .00001 |

- **The order of validation holds.** The generative retriever's lead over the content two-tower
  on all cases, .00022, is just under the .00023 from which this project counts a difference
  between two configurations (twice the largest spread over seeds on validation, fixed before the
  test period was read). On targets seen in training it is .00040, and every seed of the one is
  above every seed of the other.
- **Neither of the two leading models finds unseen targets.** Unseen targets are 44.6% of the
  test cases; the content two-tower reaches .00022 of them in Recall@50 and the generative
  retriever .00001, where a list of 50 unseen items drawn at random would reach .00040. The
  content two-tower without the popularity prior in its score reaches .00463, and the list of the
  items nearest in text to a user's last item, with nothing trained, .00805.
- **In the two-tower, the popularity prior is what hides them.** It is what pushes unseen items
  down in the content two-tower's list, and also what lifts that list from .00158 to .00329 in
  NDCG@10: tuned on validation, where most targets are seen, it buys overall quality with the new
  items. The generative retriever does not find them with or without its term.

*`results/m2/test/`, commit `4f2c12f`, one NVIDIA H100, PyTorch 2.15.0, CUDA 13.2; data at
Hugging Face commit `2b6d039`.*

## Where the generative retriever loses

This analysis is on validation, over all validation cases, means over the three seeds.

**No result rests on one kind of user.** The generative retriever is first and the content
two-tower second at every history length, with SASRec and co-visitation close together behind
them and popularity last, and the same holds whether the history holds no new item or some. Only
where every item of the history is new (0.5% of the cases) is the content two-tower ahead (.00204
against .00186 in NDCG@10).

**The misses are decided at the first code.** For every case, count how many of the target's
four codes, from the first, some beam of the 200 reaches:

| Codes of the target the beam reaches | none | 1 | 2 | 3 | all 4 |
|---|---|---|---|---|---|
| Targets seen in training | 51.8% | 31.1% | 8.9% | 2.7% | 5.6% |
| Unseen targets | 56.1% | 30.1% | 10.2% | 3.7% | 0.0% |

In half of the seen cases the beam holds no item with even the target's first code. In those
cases the model ranks that code 31st or lower of 256 in 87% of the cases, before anything is
decoded. A wider beam does not reach these targets, and neither does another numbering of the
items that share three codes; the model's ranking of the first code would have to change.

**Collisions are not the problem.** Recall rises with the number of items that share a target's
first three codes, so the fourth code is not where the model loses.

**Unseen items: the right neighbourhood, never the item.** An unseen target's first code is
among the model's first ten in 22% of the unseen cases, so the codes do carry something of a new
item's text. But the whole ID is reached in .01% of them: the model was never trained to end on
an ID with no training row.

*`docs/design.md`, 8.11-o; for the generative retriever
`results/m2/slices/genret-ea6c24f00b-seed*-days365.json`, commit 2af8f5f, on an H100 and two
H200s.*

## What decoding costs

The timing campaign measures, for the same 65,536 validation cases of Home_and_Kitchen, what a
request costs from a history in host memory to a list of 50 item indices in host memory. It
times the beam search (seed 0's decoder, with codes of 256, 256, 256 and 1,025 values) and the
content two-tower (seed 0). Batches run one after another; there is no queue, network or arrival
process, so this is the cost of the computation, not of a serving system. Each row is the median
of three shuffled repeats.

Two versions of the search are timed. The *original* is the search as first completed, with its
KV cache. The *optimised* one is described below.

| On the H100 | A request alone | Cases a second, best batch | $ a million requests |
|---|---|---|---|
| Original search, 200 beams + popularity term | 11.4 ms | 1,891 | 0.76 |
| Optimised search, 200 beams + popularity term | 2.5 ms | 6,696 | 0.21 |
| Optimised search, 50 beams | 2.3 ms | 19,777 | 0.07 |
| Content two-tower, exact scoring on the GPU | 0.89 ms | 77,918 | 0.02 |
| Content two-tower, index on the CPU (8 threads) | 1.7 ms (2.2 on 1 thread) | 6,403 | 0.22 (0.04 for its cores alone) |

![Cases a second by batch size on the H100](figures/m2-decoding-throughput.png)

- **Against the two-tower.** The optimised search's reported list (200 beams and the popularity
  term) costs almost twelve times what the two-tower's exact scoring costs on the same GPU, and a
  request alone takes almost three times as long. At 50 beams the gap is four times. On the L4
  container the order by cost is the same, though a request alone at 50 beams takes 2.6 ms
  against the two-tower's 2.7.
- **What the optimisation bought.** On the H100 it divided the search's cost by 2.9 to 3.5 at the
  largest batches and by four and a half for a request alone; on the L4 by 2.0 to 2.2 and by 8 to
  10 (26 to 27 ms against 2.6 to 3.2).

![The cost of a million requests on each GPU's container; the CPU path also at its cores and memory alone](figures/m2-cost-per-million.png)

### Serving the two-tower from an index is harder than it looks

The two-tower's reported score adds a popularity prior to a cosine, and a nearest-neighbour index
is built for one or the other. An HNSW index over the vectors with the prior as one more
coordinate, searched by inner product, returned less than half of the exact lists' items. Two
ways do better:

- the vectors made of one length by one more coordinate (Bachrach et al., 2014) in a Euclidean
  index: .953 of the exact lists at an `ef` (the number of candidates a search keeps) of 2,048;
- the 20,000 items of the highest prior together with a cosine index's first 100, re-ranked
  exactly: .966, and the fastest of the configurations above 95%. This is the CPU row of the
  table. On 8 CPU threads it serves 6,403 cases a second.

### What the optimisation consisted of

Two terms first. A GPU program is a sequence of *kernels*, small routines launched one by one
from Python; a **CUDA graph** records such a sequence once and replays it with a single launch.
**TF32** is a faster, slightly less precise mode for matrix products on NVIDIA GPUs; every list
of the ladder was scored with it, and plain float32 is the reference it is compared with.

**Where the time went.** A profile of the original search showed two different problems.

- At the largest batches, 49 of 70 to 76 ms went to the self-attention over the cache: one query
  a row over at most four positions, which PyTorch's fused attention ran with a kernel made for
  long sequences.
- A request alone took 17 to 19 ms in the profile, with the GPU busy only 14 to 15% of it. The
  rest is the cost of launching a few hundred small kernels one by one.

**Three changes**, each measured with the ones before it in place:

1. The first position is decoded with one row a case instead of one a beam, since only one beam
   is alive there: 1.25 times faster at the largest batches.
2. The self-attention over the cache is computed directly. With the first change, 2.7 to 2.9
   times at the largest batches, but 0.87 to 0.94 (slower) at batches of 1 and at 32 with 50
   beams.
3. The search is recorded once as a CUDA graph and replayed: a request alone takes 2.3 to 2.6 ms
   against 11.0 to 11.4, and batches of 32 run 3.0 to 3.3 times faster. The replay returns the
   search's own lists, bit for bit.

**A guess that was wrong.** Before any of this, the design had written down two guesses
(`docs/design.md`, 8.12-e). That nothing would change the order of magnitude against the
two-tower held. That changes keeping the lists identical would gain only 1.2 to 1.5 times at
large batches did not: the guess counted on the waste at the first position and, made without a
profile inside the layers, could not see where the rest of the time went.

### Are the optimised lists the same lists?

Almost, and the difference is rounding.

- **Under float32**, the reported lists of the optimised search differ from the original's in
  order in 60 and 73 of 16,384 cases (50 beams; 200 beams with the popularity term) and as sets
  in 2 and 2 on the H100; 60 and 74, and 2 and 5, on the L4. Changing the shapes of the matrix
  products changes the order of their sums, and near-ties flip. In a probe outside the repository
  on the H100, Recall@50 and NDCG@10 were the same to five decimals (the campaign records the
  counts under float32, not the metrics).
- **Under TF32** the same comparison finds far more: 8,599 and 11,044 cases differing in order
  and 906 and 801 as sets on the H100. Recall@50 at 200 beams with the popularity term is .02728
  against .02722 and NDCG@10 the same. Both are well under the .00023 that counts, and come from
  16,384 sampled validation cases, not all of them.
- **Half precision** (bfloat16) from the CUDA graph is another 1.3 to 1.7 times faster on the
  H100 (1.3 to 1.9 on the L4), and its lists are not those of float32: no case keeps its 50 items
  in the same order, 96% of the items are in common at 50 beams (97% in the reported list), and
  Recall@50 is a little lower at 50 beams (.0216 against .0221).

### How much the host machine matters

A request alone is mostly kernel launches, which run on the CPU, so its time depends on the
machine the container lands on.

- Without the CUDA graph, a request alone took 10.5 to 12.9 ms in four H100 containers of the
  campaign and the step comparisons, and 18.2 to 20.3 ms in two others. The two slow ones listed
  no AVX-512, but a profiling container that listed it took 17.0 to 21.2 ms, so the CPU's flags
  do not decide it.
- The replay from a CUDA graph took 2.3 to 2.7 ms in every H100 container that timed it, and 2.6
  and 3.2 ms in both L4 containers: replayed from the graph, the spread between containers is
  small.
- The whole campaign was run twice, because the first run's records named no CPU and counted the
  search's output rather than the reported lists; the numbers here are the rerun's
  (`scripts/m2_latency.py runs` sets the two side by side). Every metric and count both runs
  recorded for the decoder and exact scoring is equal (the records hold no full lists); the HNSW
  indexes, rebuilt, moved their shares by at most .004.
- Between the two runs, on the H100, the GPU's largest batches moved by at most 4.3% (one extra
  row at 100 beams aside). What waits on the host moved more: a request alone without the graph
  took 10.8 to 11.9 ms against 18.2 to 20.3; the graph gained 4.5 to 4.7 times over the original
  search in the rerun and 7.2 to 7.5 in the first run; and the CPU rows ranged from 0.54 to 5.3
  times. Two runs cannot tell the CPU's model from other work on the host.

*One container with an H100 timed the full grid, one with an L4 the headline rows, 8 cores and
64 GiB each. Records `results/m2/latency/Home_and_Kitchen-H100-grid-20261209T221144-c7e8d1.json` (commit
d4ffa97) and `Home_and_Kitchen-L4-headline-20261209T231827-33e178.json` (5f86c91, the same timing
code), made by `scripts/m2_latency.py run` on Modal: an NVIDIA H100 80GB HBM3 with a GenuineIntel
CPU of family 6, model 143 (Sapphire Rapids; AVX-512); an NVIDIA L4 with a GenuineIntel CPU of
family 6, model 85 (AVX-512 with VNNI); PyTorch 2.15.0, CUDA 13.2, TF32 products; prices read
from modal.com/pricing on 2026-12-09 (H100 container $5.18 an hour, L4 container $1.63). The best
batch is the one with the most cases a second. The optimisation's steps and profiles are in
`results/m2/latency/compare-*.json` and `profile-*.json`, measured on an H100.*

## Two ablations of the tokenizer

Does the way the IDs are made matter? Two variants were tried on Video_Games, validation only,
with the frozen decoder configuration and three seeds. The first replaces residual k-means with
an *RQ-VAE*, the learned tokenizer of the published work: a small autoencoder whose bottleneck is
the same kind of residual code. The second adds each item's picture.

| Tokenizer | NDCG@10 | Recall@50 | Recall@50, seen | Codes used a level | Items alone with their codes |
|---|---|---|---|---|---|
| Residual k-means of text vectors (frozen) | .0213 ± .0005 | .1042 ± .0008 | .1443 | 144 / 144 / 144 | 54% |
| SpecGR's RQ-VAE | .0204 ± .0005 | .0991 ± .0012 | .1374 | 3–8 / 144 / 144 | 36% |
| SpecGR's RQ-VAE, unused codes restarted (control) | .0211 ± .0006 | .1024 ± .0015 | .1419 | 144 / 144 / 144 | 82% |
| Text and image vectors, residual k-means | .0191 ± .0002 | .0972 ± .0010 | .1348 | 144 / 144 / 144 | 50% |

(NDCG@10 and Recall@50: mean ± standard deviation over seeds.)

- **The RQ-VAE collapsed.** Written here from SpecGR's configuration (an MLP encoder and decoder,
  three levels of 144 codes with a moving-average codebook, 10,000 epochs), it used only 3 to 8
  of the 144 codes of its first level, and fell below residual k-means on every metric. SpecGR's
  own code starts its codebooks in a way that does not keep the k-means start it computes; the
  start here is the one its description gives (`docs/design.md`, 8.12-f).
- **The collapse, not the RQ-VAE as such, cost the difference.** A control that changes one
  thing, restarting a code whose moving-average count falls below one, kept all 144 codes at
  every level and brought the RQ-VAE level with residual k-means (.0211 against .0213).
- **Images did not help.** Adding each item's CLIP ViT-B/32 image vector beside its text vector
  before residual k-means (25,604 of 25,612 items have one) lowered NDCG@10 from .0213 to .0191.
  The pictures are those of one crawl in 2023, and whether CLIP saw these product pictures in its
  own training is not known; the ablation does not say what a tuned image tower would do.

*`results/m2/valid/genret-{13a9051f7f,b19022eaf1,70a98e207a,1028334d11}-seed{0,1,2}.json`, from
commits `66f4c57` and `9fb6320` (residual k-means), `da35cf6` (RQ-VAE), `3f1e50e` (control) and
`6bf3426` (images); each run on one NVIDIA H100 on Modal, PyTorch 2.15.0, CUDA 13.2; the image
vectors were made on an L4 (`results/m2/images/Video_Games-embed.json`, ee5026b). These training
records name the GPU, not the CPU; each carries its tokenizer's statistics, and
`results/m2/codes/` holds more for the frozen codes and the control.*

## What failed

- **The first index for the two-tower.** An HNSW index over the content two-tower's vectors with
  its popularity prior as one more coordinate, searched by inner product, returned less than half
  of the exact list's items at an `ef` of 2,048. The vectors were made of one length by one more
  coordinate (Bachrach et al., 2014) and searched by Euclidean distance instead, and a second
  way, the items of the highest prior and a cosine index's first items re-ranked exactly, was
  added.
- **A check that checked nothing.** The first record of the CUDA graph's step checked identical
  lists under float32 products with a graph recorded under TF32; the check was void, and
  recordings are now made for each precision.
- **The guess about the optimisation.** The design's guess that it would gain 1.2 to 1.5 times at
  large batches was wrong by a factor of about two: the profile found that most of a large batch
  went to one kernel, the self-attention over the cache.

## What the generative retriever gains and costs

The question, answered for this dataset and this protocol.

What it gains:

- **First place, by a margin that does not count.** .00351 against the content two-tower's .00329
  in NDCG@10 on the test period, a lead of .00022 where .00023 counts; on targets seen in
  training, .03054 against .02999 in Recall@50, with every seed above every seed of the other.
  Both are ahead of SASRec (.00279), which reads no text.
- **Nothing on unseen items.** .00001 in Recall@50 on unseen targets, below a random list of
  unseen items (.00040), the content two-tower (.00022) and the untrained text-neighbour list
  (.00805). The codes do carry something of a new item's text, but the decoder was never trained
  to end on an ID with no training row.

What it costs:

- **Decoding.** On an H100 a million requests cost $0.21 with the optimised search ($0.76 before
  the optimisation, $0.07 at 50 beams) against $0.02 for the two-tower's exact scoring, and a
  request alone takes 2.5 ms against 0.89. Served from a CPU index, the two-tower costs $0.22 on
  the same container and $0.04 for its cores alone.
- **Work inside the search.** The fall from $0.76 to $0.21 took three rewrites (the first
  position, the self-attention over the cache, the replay from a CUDA graph), and the lists then
  equal the original's within rounding, not bit for bit. The two-tower's exact scoring needed no
  such work; serving it from an index did.
- **A tokenizer that can fail without an error.** The RQ-VAE collapsed its first level and cost
  .0009 in NDCG@10 until its unused codes were restarted; residual k-means did not collapse.

So on Home_and_Kitchen the generative retriever is level with the content two-tower in what it
finds, no better on new items, and almost twelve times dearer to decode than exact scoring on the
same GPU. Part 1's costs of the classical side were measured on another dataset and other
hardware and are not set against these numbers.

## What is not shown

- No serving system: the campaign times batches one after another, with no queue, network or
  arrivals (`docs/design.md`, 8.12-c).
- No second retriever for unseen items, which no reported list finds; the project's scope leaves
  it out and names it as the next question.
- One seed of each model is timed; the cost is that of seed 0's checkpoints.
- No result on Electronics or any other category; images on Video_Games only.
- No LLM as the generator: the arm planned for Video_Games alone was dropped (`docs/design.md`,
  8.1, gives the reasons).

## Reproducing

`README.md` gives the commands for Video_Games; Home_and_Kitchen's runs use the same scripts
with `--config configs/m2_home_and_kitchen.toml`, and each script's docstring lists its own
commands (the timing campaign's are in `scripts/m2_latency.py`). Every table above has a script
behind it (`scripts/make_results_table.py --milestone m2`), and notebooks `notebooks/m2_*.ipynb`
run the same package functions cell by cell.
