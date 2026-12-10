# A classical recommender, end to end: what a tuned multi-stage pipeline gains and costs on OTTO

*Part 1 of 2. Part 2 sets a generative retriever against a classical ladder on another dataset:
[`m2-writeup.md`](m2-writeup.md).*

**Question.** At real e-commerce scale, what does semantic-ID generative retrieval gain and cost
compared with well-tuned classical methods?

**In short.** This part is the classical half of that comparison. On OTTO, a public dataset of
12.9 million shopping sessions:

- A co-visitation baseline, a GBDT re-ranker over it and 20 two-tower candidates a session reach
  0.5647, 0.5770 and 0.5833 on the competition metric (validation).
- The two-tower retriever missed its target on the test week (0.4103 against 0.44). Looking for
  the reason found a fault in how its training batches were built; removing it raised validation
  Recall@20 from 0.4008 to 0.4720.
- A C++ service answers with p99 at most 10 ms up to at least 9,000 requests per second on 3
  cores, from 3,000 before one profiled optimisation.
- A Kafka + Flink stream keeps each session's recent clicks exact, through a crash too, at about
  10,000 events per second on 8 vCPUs. A feature that is seconds late costs about 0.001 to
  0.002 of recall; one that is minutes late costs more than half.

## What was built

"Classical" here means the kind of system most shops run today: several simple stages, each with
its own data and its own tuning. Four parts were built.

- **A ladder of baselines.** Each rung adds one component to the one below it, so that the gain of
  every component can be read off: the most popular items; *co-visitation* (for every item, the
  items that most often occur in the same sessions) with hand-written ranking rules; a
  gradient-boosted tree model (GBDT) that re-ranks those candidates; and the same re-ranker with
  candidates from a neural retriever added.
- **A two-tower retriever.** One network turns a session into a vector, another turns an item
  into a vector, and the recommendation is the items whose vectors lie nearest the session's.
- **An online service** in C++ that computes the session vector and searches an index of the item
  vectors.
- **A stream** that keeps each session's recent clicks up to date, so that the service always
  sees the latest ones.

```
offline, scored on validation
  sessions ─► co-visitation + rules ─┐
                                     ├─► candidates ─► GBDT re-ranker ─► 20 items
  sessions ─► two-tower retriever ───┘
                     │ exported
                     ▼
online
  click ─► Kafka ─► Flink: last 51 clicks of each session ─► Valkey
                                                               │
  request ─► C++ service: session tower ─► HNSW index ─► 20 items
```

Two words recur below. A configuration is *frozen* when its values are fixed and recorded before
it is scored on held-out data; nothing is tuned afterwards. The *test week* is that held-out
data.

Every number comes from a script in the repository. Most are in result files in `results/m1/`
that record their configuration, seed and commit, and from which the tables of
[`results.md`](results.md) are generated; the others (Kaggle scores, small trial runs, one-off
checks) are logged in [`WORKLOG.md`](../WORKLOG.md), most with their commit; it is the dated log
of what was tried, including what failed. Design decisions and rejected alternatives are in
[`design.md`](design.md).

## Data and evaluation

OTTO's training data holds 216,716,096 events (clicks, carts and orders) over 28 days, from
12,899,779 sessions and 1,855,603 items. There is no item content and no user identity: a session
is all the model sees.

All model selection used a local validation split cut from the training data with the
organizers' own `testset.py` protocol: the last 7 days (seed 42; 1,783,737 sessions), each
session truncated at a random point, with the events after it as labels. The split, its labels
and the competition metric (Recall@20 per event type, weighted 0.10 clicks + 0.30 carts + 0.60
orders) are tested for exact agreement with unmodified copies of the organizers' scripts.

The two-tower retriever is also measured on the organizers' click-only protocol (from the code
of their TRON paper): every click after a session's first, predicted from the last 51 clicks
before it, with the exact top 20 over the full catalogue and no sampled negatives.

The test week's labels, public since 2023, were never used for tuning or model selection; only
for post-competition late submissions to Kaggle and one evaluation of a frozen two-tower
configuration, logged in `results/m1/heldout_log.jsonl`.

## The baseline ladder

On validation, competition metric:

| Rung | Score | Recall clicks | carts | orders |
|---|---|---|---|---|
| Popularity | 0.0113 | 0.0136 | 0.0135 | 0.0099 |
| Co-visitation + rules | 0.5647 | 0.5251 | 0.4075 | 0.6500 |
| + GBDT re-ranker | 0.5770 | 0.5366 | 0.4222 | 0.6612 |
| + 20 two-tower candidates per session | 0.5833 | 0.5508 | 0.4304 | 0.6651 |

Almost all of the score is already there at the co-visitation rung. The GBDT re-ranker
(LightGBM, 80 candidates per session and
event type from wider co-visitation matrices) adds 0.012; candidates from the two-tower retriever
add about 0.006 more.

**A reproduction that found a bug in the original.** The co-visitation rung reproduces a
published Kaggle notebook ("Candidate ReRank Model - [LB 0.575]"), which reports a validation
score of 0.5647. The notebook means to fill short lists with popular items, but its padding lists
turned out always to be empty, because it filters an integer column with strings. Run as the
notebook ran, without padding, the rung scores 0.5646 here; with padding as intended it scores
0.5647, the row above.

**On Kaggle.** As post-competition late submissions on Kaggle's private leaderboard, compared
with that year's thresholds (not competition ranks): co-visitation + rules 0.57539 (the
notebook's public score is 0.575), the GBDT re-ranker 0.58804, and the GBDT with two-tower
candidates 0.59417, between that year's scores at rank 50 (0.590) and rank 1 (0.605). The first
two reproduce published methods; the third adds this project's retriever. Every submission is
logged in the worklog.

**What did not help.** Three hyperparameter variants and a batch of six session and item features
did not beat the base ranker on the development subsample (whose numbers are not reported), and
the features were reverted.

*Measured on an Apple M4 laptop for the co-visitation rungs and on a Modal CPU container for the
GBDT; [`results.md`](results.md), "The baseline ladder"; commits 8557950, c96daa1 and c57ed73.*

## The two-tower retriever

The retriever encodes a session's last 51 clicks with a GRU and items with an embedding table.
It is trained to give the next click a higher score than a set of other items, the *negatives*.
Where the negatives come from decides most of the result, so the table adds them one step at a
time:

- *In-batch negatives* are free: the next clicks of the other sessions in the same training batch
  serve as negatives.
- They are biased, because a popular item turns up as a negative far more often than a rare one
  and is pushed down too hard. The *logQ correction* subtracts from each score the log of how
  often that item is drawn.
- *Uniform negatives* are items drawn at random from the whole catalogue, which the batch alone
  rarely contains.

On the click-only protocol (validation week, three seeds each):

| Configuration | Recall@20 (mean ± sd) |
|---|---|
| In-batch negatives only | 0.3030 ± 0.0008 |
| + logQ correction | 0.3662 ± 0.0004 |
| + 8,192 uniform negatives | 0.3942 ± 0.0014 |
| + 32,768 uniform negatives | 0.4008 ± 0.0012 |
| + a session's own targets left out of its in-batch negatives | 0.4720 ± 0.0006 |

The organizers' published baselines on their test week are SASRec 0.307, GRU4Rec+ 0.443 and TRON
0.472 (arXiv 2307.14906, Table 2). The validation numbers above are not on that week, and this
document does not compare them with those.

### A missed target, and the fault it uncovered

The plan set a target of 0.44 on the organizers' protocol, with 0.47 as a stretch. Before the
configuration was frozen, single-variable changes (temperature, more epochs, more uniform
negatives) had raised validation recall by less than 0.01 or lowered it. The configuration
frozen first (32,768 uniform negatives) reached 0.4008 on validation and **0.4103 on the test
week** (three seeds, sd 0.0007; the only test-week evaluation of a two-tower model on this
protocol in this project). The target was missed.

Instead of more tuning, recall was broken down by the kind of target. One third of click targets
repeat an item already among the session's last clicks. A list holding only those items, most
recent first, gets 99.5% of these right; the model got 69%. Losing to "show the items just
looked at" on a third of the cases pointed away from tuning and towards the training itself.

It was the batch. A training batch holds several positions of the same session, so a session's
own future clicks reached the loss as negatives through the other positions. The model learned
to push down exactly the items a session returns to. Leaving them out raised repeat recall from
0.69 to 0.86 and overall validation recall from 0.401 to 0.472, with new-item recall also higher
(0.264 to 0.288; these two on a 20,000-session sample). That is the last row of the table, and
the largest single gain in it.

This configuration was frozen on 2026-12-04. It was not scored on the test week on this
protocol: the one test-week evaluation had been made, and a model changed after seeing that
number does not get a second one. Its candidates did go into the last Kaggle submission above,
whose private score was 0.59417 against 0.59190 with the first configuration's candidates: a
reading of the test week all the same, through the re-ranker and on the competition metric.

### How much does freshness matter?

The model reads a session's latest clicks, so the question for the online system is what a late
click costs. It was measured by delaying the clicks: the query for a click at time T uses only
the clicks at or before T − d. Recall falls from 0.4720 with no delay to 0.4710 at 1 s and 0.4698
at 5 s, then to 0.4231 at 30 s and 0.3673 at 60 s (three seeds each). Seconds cost little; 30 s
costs a tenth of the recall, 60 s more than a fifth.

### The index

Comparing a session's vector with all 1.9 million item vectors is exact but slow, so the service
searches an HNSW index, a graph over the item vectors that finds near neighbours without visiting
them all. Its setting `ef` is how many candidates a search keeps: larger is more accurate and
slower. At the serving setting (hnswlib, M 32, ef 64), the index keeps an overlap of 0.967 with
the exact top 20 and loses 0.019 of recall on a 20,000-session sample (0.4607 against 0.4798),
at about 49,600 queries per second on the laptop.

*Models trained on Modal GPUs; recall by kind of target from `scripts/run_click_slices.py`; full
tables, seeds and commits in [`results.md`](results.md), "Two-tower retriever, organizers' click-only protocol".*

## The online service

A C++ service loads the exported session tower and the HNSW index and answers
`POST /recommend` with a session's clicks. Requests arriving on different HTTP threads are
gathered into batches, and batch workers run the GRU and the search. It returns the same lists
as the offline pipeline: session vectors within 3.7e-7 of PyTorch's and identical HNSW lists on
2,000 validation sessions.

The load test replays the validation week: one request after every click, carrying the session's
clicks so far. Two terms: *p99* is the latency that 99% of requests stay under, and the load
generator (wrk2) is *open-loop*, meaning it sends at a fixed rate whether or not earlier answers
have come back, so that time spent queueing is counted and not hidden.

Profiling the first version showed where the time went, and one optimisation followed: the
GRU's input projection is computed for all clicks of a batch in one matrix product, and the
recurrent products run row by row when few sessions are still running. It raised the highest
rate held with p99 at most 10 ms from 3,000 to at least 9,000 requests per second, the top of
the rates tried. At 5,000 per second, the highest rate the first version sustains, median p99
fell from 24.5 ms to 4.7 ms. The target set beforehand, to halve p99 or double throughput, is met
on both counts.

### A load-test campaign that had to be thrown away

The first full campaign was discarded. In 15 of its 84 runs below saturation, all 32 connections
of one wrk2 thread started about a second late, together, and stayed in lockstep, raising that
thread's latency throughout.

The cause was wrk2's event loop: asked to wait for a timer already overdue, it waited for the
rest of the second instead of not at all. wrk2 was patched, the report now flags runs whose
threads' calibration differs more than 1.5-fold, and the campaign was run again. Two earlier
faults, a listen queue of 5 and connections closed every 100 requests, had added one-second
latencies of their own; both were fixed in the server.

*Measured on one AWS EC2 c7i.2xlarge (Intel Xeon Platinum 8488C, 4 cores and 8 threads): the
server on 3 cores, wrk2 on the fourth, three interleaved rounds per build. Tables in
[`results.md`](results.md), "Online retrieval path (C++)".*

## Streaming session features

The last piece keeps each session's last 51 clicks current from a stream of events, so that a
request need not carry the session's clicks. The training events are replayed in time order into
Kafka; a PyFlink job keeps each session's window of clicks in keyed state (RocksDB, checkpoints
every 60 s) and writes the whole window to Valkey, an in-memory store, on every click; the C++
service reads a batch's windows with one multi-key read.

### Throughput

From a filled topic with 8 partitions and 8 subtasks, the job processed the 163,955,180 events
before the validation cut at 10,046 events per second and the 52,760,916 events of the
validation week at 10,109, about 1,260 per vCPU. OTTO's own busiest second holds 549 events.

That is 60% of the 16,700 per second of an earlier trial on a 1% sample, whose state was about a
hundred times smaller; the difference was not profiled.

### Exact, and still exact after a crash

After each part, every window in the store was compared with the session's last 51 clicks
computed offline from the same files, with the same click count and last-click time: 11,096,179
windows at the cut and 12,899,779 at the end, with no difference.

Then the job was broken on purpose. In a replay of the first week, the task manager was killed
1,500 s after the job started, with 38 million events not yet committed. Flink restored its last
checkpoint and processed the events since then again, writing those windows a second time (48.4
million writes for 47.8 million clicks). Because every write replaces a whole window, the
5,344,296 windows at the end were again exact.

### From event to feature: seconds by default, milliseconds when tuned

Each run restores the windows at the validation cut and sends the validation week's events at a
constant rate. Latency runs from an event's scheduled send time to the store's acknowledgement
of the write that holds it.

- **With Flink's and PyFlink's default settings**, the median was 1.8 to 2.3 s and p99 3.0 to
  4.2 s at every rate from 90 to 6,000 events per second. Most of that is probably PyFlink's
  bundling: a bundle is meant to close after 1,000 records or 1 s, but its once-a-second timer
  finds a full second passed only every other tick, so a record can wait about 2 s in each of the
  job's two Python operators (inferred from Flink's source, not measured).
- **With low-latency settings** (bundles of 100 records or 5 ms, network buffers flushed every
  5 ms and a producer that waits 1 ms), the median fell to 13 ms at 90 events per second and
  36 ms at 3,000, with p99 at most 211 ms up to that rate (274 ms in the worst single round).
  These settings cost throughput: they fell behind at 6,000 events per second.

### Where the job stops keeping up

Repeating the rates near saturation with two minutes of warm-up showed that the job does not
keep up there: latency rose with the length of the run. At 9,000 events per second the defaults'
median went from 1.8 s in the shorter runs to 5.2 s; at 4,000 the low-latency settings' went from
131 to 230 ms.

The highest rate each configuration holds was not pinned down: between 6,000 (held in the shorter
runs only) and 9,000 events per second for the defaults, about 4,000 or less for the low-latency
settings. Both are below the replay's 10,000, probably because the producer, Kafka and the store
now share the 8 vCPUs.

The usual alarm did not ring: Kafka's consumer lag did not show these backlogs. Sampling the job
showed why. The keyed window function (its Python update, its state and one store write per
click) was busy all the time while the source was busy 14 to 26%, and up to 91,630 clicks waited
in the source's output buffers. The source kept reading Kafka at the offered rate until those
buffers were full, which happened only with the low-latency settings. A backlog shows as latency
that rises with a run's length and as clicks waiting inside the job, not in the consumer lag.

![Event-to-feature latency against offered rate, and click recall against feature delay](figures/m1-stream-latency.png)

*Left: event-to-feature latency, median of three rounds of the shorter runs, with Flink's and
PyFlink's default settings and with low-latency settings (Python bundles of 100 records or 5 ms,
network buffers flushed every 5 ms, producer linger 1 ms). Where the job falls behind (the
defaults at 9,000 events per second, the low-latency settings from 4,000), the value grows with
the run's length. Right: the two-tower's click Recall@20 against feature delay (three seeds),
with the measured p99 of each configuration at OTTO's own average rate of about 90 events per
second. Drawn by `scripts/make_figures.py`.*

### What the latency costs in recall

Put the two halves together: the stream's latency, and the recall lost to a late click.

For a request that carries only a session id, any latency longer than the page load means the
request misses the very click that triggered it, and the delay study does not price that case.
The service is built for requests that carry their click ([`design.md`](design.md), 6.5-h).
Then a latency L loses only earlier clicks that came less than L before it, and those are rare:
0.28% of the gaps between a session's consecutive clicks are at most 1 s, 3.1% at most 5 s.

The delay study, which removes the clicks within d of the predicted click, only approximates
this case (an exact variant was not run). The defaults' p99 of 4.0 s at OTTO's rate lies between
the study's 1 s and 5 s points (0.4710 and 0.4698, against 0.4720), and the low-latency
settings' 0.12 s below its smallest delay. Seconds of latency cost little, while a delay of
minutes, as from a batch pipeline, costs more than half of the recall (0.2083 at 300 s, 0.1071
at 1,800 s).

### Reading the features back

On the same 100,000 sessions, with the window sent in the request or read from the store (one
round): between 2,000 and 6,000 requests per second, one read per batch took 76 to 103
microseconds at the median and 0.3 to 1.2 ms at p99, adding 0.04 to 0.9 ms to the end-to-end
median. Both saturated near 6,400 to 6,500 per second, lower than in the load test above because
these windows average 33.5 clicks against 11.9.

*Everything in this section ran in Docker Compose on one AWS EC2 m7i.2xlarge (8 vCPU, the same
CPU model, 32 GiB; a planned 16-vCPU machine was beyond the account's quota). Latency: three
interleaved rounds, 120 s measured after 20 s of warm-up; each figure is the median of the three
rounds. Tables in [`results.md`](results.md), "Streaming session features (Kafka + Flink)".*

## What the classical side gains and costs

What it gains:

- **Quality from a stack of simple parts.** Each rung of the ladder (0.5647, 0.5770, 0.5833 on
  validation) is a separate component with its own data pass and tuning.
- **A retriever that learns from sessions alone.** The two-tower reaches a click Recall@20 of
  0.4720 on validation. The largest single gain (0.401 to 0.472) came from fixing a fault in its
  training batches, found by breaking recall down by kind of target, not from tuning.
- **Cheap serving.** The C++ service answers with p99 at most 10 ms up to at least 9,000 requests
  per second on 3 cores, with the same lists as the offline pipeline.
- **Fresh features at little cost in recall.** At OTTO's rate the stream makes a click visible
  within seconds; for requests that carry their click, the delay study puts seconds at about 0.001
  to 0.002 of recall (an approximation).

What it costs:

- **Many moving parts.** Two feature pipelines (offline co-visitation and features; the stream
  for session windows), two trained models, an index and a service; the online parts each need a
  check against the offline result. Several of this project's failures gave plausible numbers and
  were found only by looking closer: padding lists that were always empty, a training batch that
  taught the model against a session's own targets, a load generator and HTTP defaults that added
  a second of latency.
- **A slow stage at the heart of the stream.** About 10,000 events per second on 8 vCPUs from a
  filled topic, with the keyed window function the bottleneck in the runs that sampled it; with
  the low-latency settings, which bring latency from seconds to tens of milliseconds, the job
  falls behind at about 4,000 events per second or less.
- **Retraining for new items.** The item tower is an embedding table: an item never seen in
  training has no vector until the model is trained again. This part did not measure how much
  that costs.

Part 2 runs on another dataset (Amazon Reviews 2023), so these recall numbers do not carry over;
the costs above are the classical side's as measured on OTTO.

## Limits

- One machine for each measurement; the streaming measurements share 8 vCPUs between Kafka, the
  producer, Flink and the store. The read-path timing and the sampling of where the backlog waits
  are one round each and indicative.
- The highest rate the stream holds was not pinned down for either configuration, and its
  bottleneck, the keyed window function, was not profiled. The first checkpoint after each restore
  is a full one and fell inside the measured window of some of the shorter runs; its effect on
  their tails was not separated.
- The two-tower configuration in use was not scored on the test week on the click-only protocol;
  its 0.4720 is a validation number.
- The throughput gap between the 1% trial and the full replay, the HNSW recall loss of the
  final model and its higher mean reciprocal rank at a 5 s delay were not analysed.
- Not built: online GBDT re-ranking, a feature store, neural ranking models, multi-node
  deployment.

## Reproducing

The README lists every command, in order, from the download to the tables; the C++ service and
the streaming path have their own instructions in `serving/README.md` and `streaming/README.md`.
