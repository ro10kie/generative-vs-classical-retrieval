# Worklog

Dated log of what was tried, what happened, what was found, what failed, technical decisions, and what is next. Newest entry first. Failed attempts stay in the log.

## 2026-12-10 (the two write-ups checked against the records, revised and renamed)

**Tried.** Every number of `docs/m1-writeup.md` and `docs/m2-writeup.md` was checked against the tables of `docs/results.md` and the records under `results/`. Both were then revised for readers outside the project (a summary of the findings at the top, how each system works, project-internal terms replaced or defined, hardware and commits in a note at the end of each section) and renamed `docs/m1-blog.md` and `docs/m2-blog.md`. The paths in earlier entries and in `docs/design.md` were updated to the new names.

**Found.**
- Milestone 1: no number differed from its record. Two statements were made exact: the reproduced notebook scores 0.5646 run as it ran, without padding, and 0.5647 with padding as intended; and the two-tower configuration frozen on 2026-12-04, never scored on the test week on the click-only protocol, did enter Kaggle late submission 4 (private 0.59417 against 0.59190 with the first configuration's candidates), a reading of the test week through the re-ranker.
- Milestone 2: five statements did not match the records and were set to them. Three seeds are those of each frozen configuration and each ablation; many configurations tried on the way have one. The order of the rungs by slice has one exception: where every item of the history is new (0.5% of the validation cases) the content two-tower is ahead of the generative retriever (.00204 against .00186 in NDCG@10). A request alone replayed from the CUDA graph took 2.3 to 2.7 ms on the H100 containers, not up to 2.8. The RQ-VAE's items alone with their codes are 36%, not 37% (0.365 rounded twice). In the corrected profile a request alone took 17 to 19 ms with the GPU busy 14 to 15%; the 14 ms came from the earlier profile whose kernel times were counted twice. The self-attention over the cache took 49 of 70 to 76 ms at the largest batches, not 50.
- Milestone 2: the write-up now says that two Video_Games test results were voided and evaluated again (they are in `results/m2/heldout_log.jsonl`).
- A new table in the blog post, from `results/m2/slices/genret-ea6c24f00b-seed*-days365.json` (means over the three seeds, equal to the table of `docs/design.md`, 8.11-o): how many of a target's four codes the beam of 200 reaches.

**Failed.** One statement of the milestone 2 write-up, a probe of the search's consistency on 256 cases, has no record in `results/`, this log or the design; it was removed.

## 2026-12-10 (milestone 2: the LLM arm dropped from the scope)

**Technical decisions.** The LLM arm, a small open LLM fine-tuned with LoRA to generate the same semantic IDs on Video_Games, is dropped (`docs/design.md`, 8.1). It would have run at 25,612 items where the question is asked at 763,636; the direction of its cost follows from the decoder's, which at 12.5M parameters costs $0.21 a million requests against $0.02 for the two-tower's exact scoring on the same container; and, trained on the same rows to generate the same codes, it was not aimed at the unseen targets that no reported list finds (an expectation, not measured). No pretrained LLM is measured as the generator, in quality or in cost. Considered in its place and not taken: a validation-only analysis of lists that keep some places for items near in text.

**Next.** Nothing further is built in milestone 2; `docs/m2-blog.md` stays a draft.

## 2026-12-09 (milestone 2, checkpoint 4: the optimised search, the campaign, the ablations)

Validation cases only; no row of the test period is read. Home_and_Kitchen's decoder and content two-tower are seed 0 of the frozen configurations (`ea6c24f00b`, `980021a9d4`); Video_Games' ablations train its frozen decoder configuration (`13a9051f7f`) with seeds 0 to 2. Everything on Modal, PyTorch 2.15.0, CUDA 13.2.

**Tried.**
- A profile of the search as checkpoint 2 left it (rung 1), then three changes to `gvcr.m2.beam`, each measured against rung 1 at its own commit on an H100 with the changes before it in place (`scripts/m2_latency.py profile`, `compare`; `results/m2/latency/profile-*`, `compare-*`): the first code position decoded with one row a case (686f460); the self-attention over the cache computed directly (d4aa5fa); the search recorded once as a CUDA graph and replayed (`GraphedSearch`, cbfbe61, with 04df940 and 45093e2).
- Probes, scripts outside the repository that are not kept: how well three ways of serving the content two-tower's score from an HNSW index return the exact lists (`docs/design.md`, 8.12-d); and how the search's lists change between rungs and between TF32 and float32 products (8.12-e).
- The timing campaign of 8.12, as changed by the decisions of 8.12-d and 8.12-e: the full grid on an H100 container (launch `20261209T185600-02211d` from 4a94fe1, 81 minutes) and the headline rows on an L4 container (`20261209T201828-a78858` from 03028c5, 68 minutes); then run again with the CPU's identity and the reported lists' counts recorded: `20261209T221144-c7e8d1` on the H100 (d4ffa97, 66 minutes) and `20261209T231827-33e178` on the L4 (5f86c91, 85 minutes). The rerun makes the tables and figures.
- The RQ-VAE of 8.12-f with three seeds, a control that restarts its unused codes, and the image ablation of 8.12-g: 25,604 main images downloaded (1.03 GB), encoded with CLIP ViT-B/32 at its pinned commit, three seeds.

**Found.**
- Rung 1 spent 50 of 70 to 76 ms of its largest batches in the self-attention over the cache (PyTorch's memory-efficient attention kernel, made for long sequences, on 25,600 rows of at most four positions), and a request alone was bound by launching kernels (the GPU busy 14% of it).
- Against rung 1 on an H100: the first change 1.25 times faster at the largest batches; the first two together 2.7 to 2.9 times there, 0.87 to 0.94 times at batches of 1 and at 32 with 50 beams, 1.58 at 32 with 200 beams; the CUDA graph a request alone in 2.3 to 2.6 ms against 11.0 to 11.4, 3.0 to 3.3 times at 32, 2.9 to 3.3 at the largest. The replay returns the search's own lists bit for bit. A fourth change, to the trie's step, was not tried: after the third, its top-k is about 0.2 of a request's 2.5 ms.
- Under float32 products the optimised search's reported 50 items differ from rung 1's in order on 60 and 73 of 16,384 cases (50 beams; 200 beams with the window's term) and as sets on 2 and 2, with the same Recall@50 and NDCG@10 to five decimals (probe; the campaign's records hold the counts, not float32 metrics). Changing the shapes of the products changes the order of their sums; the first change alone already flips 67 and 713 of the search's outputs (probe).
- TF32 moves the lists more than any change (probe): the same search under TF32 and under float32 products differs in order on 12,136 and 14,039 of the 16,384 cases and as sets on 1,756 and 1,530; Recall@50 moves by .00007 and NDCG@10 by .00002 at most. Checkpoint 3 scored every list under TF32; these are under the .00023 that counts (8.11-a).
- The inner-product index over [item, prior] returned at most .451 of the exact lists at ef 2,048 (probe), and .454 in the campaign. The same vectors made of one length by one more coordinate (Bachrach et al., RecSys 2014, Theorem 1, read in the paper) reach .955 at 2,048 (.953 in the rerun); the items of the highest prior and a cosine index's first k′ re-ranked exactly reach .891 to .995. The cost row chosen by the rule fixed beforehand: the top 20,000 by prior and the cosine index's first 100.
- First campaign, H100: rung 1 at 6,731 and 1,879 cases a second (50 beams; 200 beams with the term), rung 2 from its graph 19,528 and 6,642, a request alone 2.4 and 2.7 ms against 18.2 and 19.1; the two-tower's exact scoring 77,177 cases a second and 0.98 ms; the CPU row 7,678 cases a second on 8 threads. A million requests at the reported list cost $0.22 from the graph and $0.02 by exact scoring on the H100's container, $0.51 and $0.04 on the L4's.
- Rerun, set beside the first run by `scripts/m2_latency.py runs` (added for this). Every metric and count both runs recorded for the decoder and exact scoring is equal (152 numbers a GPU); the records hold counts and metrics, not the full lists. The indexes, built again on 8 threads, are not: hnswlib's seed seeds the generator of the levels; 8 threads take rows from a shared counter and draw from that one generator, each under its own element's lock alone, so the order of insertion and which item draws which level follow the threads' timing (`ParallelFor` in `bindings.cpp`, `addPoint` and `getRandomLevel` in `hnswalg.h`), and the shares moved by at most .0037. H100 (Intel family 6 model 143, AVX-512): rung 1 at 6,800 and 1,891 cases a second, rung 2 from its graph 19,777 and 6,696; the GPU rows at their largest batch within 1.5% except rung 2 run directly at 512 (1.043), rung 0 at 200 beams with the term at 128 (1.015) and the published setting at 128 (up to 1.394); a request alone run directly (rungs 0 to 2) 10.83 to 11.94 ms against 18.15 to 20.25, from the graph 2.31 and 2.54 against 2.43 and 2.67, so the optimisation gained 4.5 to 4.7 times for a request alone here (rung 1 over rung 2's graph) and 7.2 to 7.5 in the first run; exact scoring on the GPU 77,918 cases a second and 0.89 ms; 54 of the 66 CPU rows faster (1.079 to 5.336), 12 slower (0.536 to 0.989); the cost row the same configuration, 6,403 cases a second at batches of 128 against 7,678 at 2,048. L4 (Intel family 6 model 85, AVX-512 VNNI): the GPU rows 0.941 to 1.011 at every batch, the CPU rows 0.932 to 0.992. Two runs cannot separate the CPU's model from other work on the host. A million requests at the reported list cost $0.21 from the graph and $0.02 by exact scoring on the H100's container, $0.52 and $0.04 on the L4's.
- The reported lists' counts against rung 1 (16,384 cases; 50 beams, then 200 beams with the term): under TF32 8,599 and 11,044 differ in order and 906 and 801 as sets on the H100, 9,018 and 11,269 and 937 and 839 on the L4; under float32 60 and 73, 2 and 2 on the H100 (as the probe found) and 60 and 74, 2 and 5 on the L4, where rung 0 also differs from rung 1 under float32 (58 and 57, 2 and 4). The CUDA graph's replay and the search run directly agree on every beam under both precisions on both GPUs.
- The RQ-VAE as published collapsed its first level to 3 to 8 of 144 codes and lost to residual k-means (NDCG@10 .0204 ± .0005 against .0213 ± .0005); restarting unused codes kept all 144 and brought it level (.0211 ± .0006). Images beside the text lowered NDCG@10 to .0191 ± .0002 (the commit that recorded the image runs gave ± .0003; the table's .0002 is right).
- A Modal container runs in gVisor, whose `/proc/cpuinfo` gives "unknown" as the CPU's model name and stepping; the vendor, family and model number are there. Containers of one GPU type ran on different CPUs: in the rehearsal before the rerun the H100's was an Intel family 6 model 143 (Sapphire Rapids, by the Linux kernel's `intel-family.h` and perf's `mapfile.csv`) with AVX-512, the L4's an AMD family 25 model 1 (Zen 3 by perf's `mapfile.csv`) without; in the first campaign the H100's had no AVX-512 and the L4's had it.
- A recording of the CUDA graph holds 2.7 GB at 50 beams and batches of 512 and 12.0 GB at 200 beams (reserved memory, H100; a probe). The campaign records the peak memory allocated in each row: 5.99 and 11.52 GB for these two on the H100.

**Failed.**
- The first measure of the CUDA graph failed to record: the decoder's input was built with copies from the host (fixed in 04df940). Its next comparison checked float32 products with a graph recorded under TF32, which replays TF32 products: that check was void (fixed in 45093e2).
- The profiler first counted each kernel twice, then timed a profiled batch with its hooks attached; both corrected, the earlier records kept with the fault named.
- A rehearsal app that could not import the package restarted until it was stopped.
- The first campaign recorded "unknown" as each container's CPU and counted differences in the search's output rather than in the reported 50 items. The campaign is run again with the CPU's identity and both counts in its records (c709b0c); the first records stay in `results/m2/latency/`.

**Read for this** (third-party code and documentation): PyTorch 2.15.0's `torch.compile` and `torch.cuda.graph` docstrings; transformers 5.26.0's `modeling_clip.py`, `image_processing_pil_clip.py`, `modeling_utils.py` (`load_state_dict`) and `utils/import_utils.py`; hnswlib 0.8.0's `bindings.cpp` (a query that finds fewer than k items raises; `ParallelFor`) and `hnswalg.h` (`addPoint`, the seeded level generator), for whether a build on 8 threads repeats; SpecGR's `rqvae.py` (its unused-code restart); Bachrach et al. (RecSys 2014) and Morozov and Babenko (NeurIPS 2018) in full, Neyshabur and Srebro (ICML 2015, eq. 9); the Linux kernel's `arch/x86/include/asm/intel-family.h` and `tools/perf/pmu-events/arch/x86/mapfile.csv`; modal.com/docs/guide/gpu (an H100 request may run on an H200 unless pinned).

**Technical decisions** (8.12, decided 2026-12-09): the CPU side as two ways (the index of one length; the static list and cosine candidates re-ranked) with the inner-product index kept as a failed row and exact scoring on the CPU as a reference; "identical within rounding" as the claim of 8.12-e; rung 2 reported run directly and from its CUDA graph; the RQ-VAE control; the campaign run again.

**Next.** A review of the checkpoint's code, numbers and write-up; the notebooks on the stand-in.

## 2026-12-09 (milestone 2, checkpoint 4: the timing harness and the RQ-VAE)

Validation cases only; no row of the test period is read. `docs/design.md`, 8.12, holds what the campaign measures; no number of the campaign is measured yet.

**Tried.**
- The two reference searches of 8.12-e kept beside `gvcr.m2.beam.beam_search`: rung (1), the search as checkpoint 2 left it, and rung (0), the same search without a cache (the encoder's output repeated for every beam, the decoder run over the whole prefix at every position).
- The RQ-VAE of 8.12-f in `gvcr.m2.tokenizer`, and the two optional keys of a generative section that name its tokenizer and an image encoder; no frozen configuration's hash changes.
- The timing harness, `gvcr.m2.latency`, and `scripts/m2_latency.py`: a seeded sample of validation cases; the decoder's rungs, half precision, the content two-tower's exact scoring on the GPU, and an HNSW index on the CPU whose extra coordinate carries the prior; a row's timing, the grid in three shuffled repeats, the checks of identical lists and of the index's share of the exact lists; one Modal container per campaign, with the GPU pinned and the cores capped.
- The campaign on the smoke stand-in on the laptop's CPU, and in two Modal containers (an H100 and an L4) on the same stand-in, copied into the image: a rehearsal of the remote path. Its numbers are of tiny models and are not results.

**Found.**
- hnswlib searches with max(ef, k) (`hnswalg.h`, `searchKnn`, hnswlib 0.8.0): with lists of 50, an ef of 16 or 32 searches as 50. The record carries the ef that was in effect.
- On the stand-in the extra coordinate makes the inner-product graph hard to search: at ef 64 the index's lists hold 9% of the exact lists' items, at an ef as large as the catalogue all of them, and without the prior's coordinate 99% at ef 64. Whether the real vectors behave so is what the campaign measures (8.12-d).
- On the L4, rung (0) swapped 113 of 256 cases' near-tied neighbours against rung (1), by at most 0.0009 in a score: TF32 rounding of the stand-in's very flat scores. On the H100 and on the CPU, the three rungs returned the same lists.
- A Modal container with 8 cores requested and capped shows 8 CPUs to the process and names no cgroup limit; the harness takes the CPU affinity as its thread count.
- Modal may run an H100 request on an H200 unless the GPU is named "H100!" (modal.com/docs/guide/gpu); the campaign pins it.
- hnswlib is built from source in the image, by default with -march=native for the builder's CPU (its `setup.py`); it is now built for x86-64-v3. setuptools compiles C++ with CXXFLAGS, not CFLAGS (its `_distutils/compilers/C/unix.py`), so the target is set there; the compiled library was checked for AVX2 instructions with objdump in a container. The rehearsal's CPUs had AVX2, FMA and AVX-512.
- SpecGR's RQ-VAE code (models/genrec/TIGER/rqvae.py at f0ded88) starts its codebooks from k-means centroids reshaped with `.view(dim, K)` instead of transposed, and starts the moving averages at the centroids with full-data counts, so its k-means start does not survive the first update. The design text (8.12-f) says the codebooks start from the k-means; the RQ-VAE here does that, with moving averages consistent with it. Which of the two the ablation uses is open.
- 25,609 of Video_Games' 25,612 items have a main ("MAIN") image; 25,611 have any image (8.12-g said 25,611 have a main one).

**Failed.**
- The full test suite crashed (segmentation fault) once the ANN path set torch's thread count to 2 in a process with two OpenMP runtimes (macOS). The path now changes the thread count only when it differs, in a row's warm-up, and the tests run it on one thread.
- The first local smoke grid refused a published setting of 20 beams (a list shorter than 50); the stand-in's setting is now 60 beams.
- A review of the harness found that the image's CFLAGS never reached hnswlib's C++ compile (it would have been built for SSE only), and that the record's "torch_default" thread count was read after the ANN rows had changed it. Both fixed before any campaign.

**Read for this** (third-party code and documentation): SpecGR at f0ded88 (`models/genrec/TIGER/rqvae.py`, `tokenizer.py`, `configs/base.yaml`, `configs/Video_Games.yaml`; read, not copied); setuptools' `_distutils/compilers/C/unix.py`; hnswlib 0.8.0's `python_bindings/bindings.cpp`, `hnswlib/hnswalg.h`, `hnswlib/space_ip.h`, `setup.py`, `README.md`, `ALGO_PARAMS.md`, issues 74, 214, 579; the Modal 1.6.4 SDK (`app.py`, `_functions.py`, `_resources.py`, `volume.py`) and modal.com/docs/guide/resources, /gpu, /timeouts, /preemption, /volumes, and /pricing (read 2026-12-09).

**Technical decisions.** None beyond 8.12.

**Next.** The profile of rung (1) and rung (2); then the campaign.

## 2026-12-09 (milestone 2, checkpoint 4: a timing pilot and the choices)

Validation cases only. `docs/design.md`, 8.12, lays out the checkpoint's choices and holds what was decided; nothing of the checkpoint is built.

**Tried.** A timing pilot, by a script outside the repository that is not kept: 4,096 validation cases (seed 0) through seed 0 of the final decoder on one H100, and 1,024 of them on an L4. The search as built, the same search without a cache, and the content two-tower's exact scoring; and where the search spends a batch.

**Found.** Pilot numbers, to be replaced by the campaign's (8.12-a has the table).
- The search of checkpoint 2 already keeps a cache and batches its beams, so "before" needs a definition.
- H100: the search reaches 6,898 cases a second at 50 beams and 1,836 at 200; without a cache, at batches of 32, it is 1.06 and 2.4 times slower. The two-tower's exact scoring reaches 70,759 cases a second: 10 and 39 times the search. A request alone takes 17 to 20 ms for the search and 0.9 ms for the two-tower.
- L4: the search is 5 times slower than on the H100 and the two-tower 8 times, in a container at a third of the price; the cache buys 3.1 and 3.6 times there.
- 85% to 89% of a large batch is spent in the decoder's layers; the trie and the top-k take 2% to 3%.
- 25,611 of Video_Games' 25,612 items have a main image address in the metadata.

**Failed.** The pilot's first L4 run ran out of memory in a probe that decoded 1,024 cases at 200 beams at once; the probe was cut to 256 cases and the run repeated.

**Technical decisions** (8.12, 2026-12-09: the recommended option of each).
- Hardware: the whole grid on one H100 container, its headline rows again on an L4.
- Protocol: batches one after another (median, 99th percentile, cases a second), three repeats; 65,536 validation cases; the same timed region for every path.
- The classical side: the content two-tower's exact scoring on the GPU, and an HNSW index on the container's cores, with the row that the cost comparison uses fixed beforehand (the smallest ef that returns 95% of the exact list).
- Before and after: three rungs with identical lists (no cache; the search of checkpoint 2; the search after the profiled changes), and half precision as one more row outside that claim.
- The RQ-VAE ablation: Video_Games, SpecGR's published configuration written here, three seeds, validation only. Read from its code for it: the codebooks start from a k-means of the encoder's outputs and follow an exponential moving average; the loss is the reconstruction error plus 0.25 times the commitment term; the network after the last of 10,000 epochs is used.
- The image ablation: each item's main image from the address in the metadata, `openai/clip-vit-base-patch32` at commit `3d74acf`, and the text and image vectors side by side into the same residual k-means; three seeds, validation only.

**Next.** The timing harness.

## 2026-12-09 (milestone 2, checkpoint 3: the test period)

The final step on Home_and_Kitchen (`docs/design.md`, 8.3-i and 8.11-n), once: launch `Home_and_Kitchen-20261209T071801` from commit `4f2c12f`, scored on one NVIDIA H100 (Modal; PyTorch 2.15.0, CUDA 13.2) from 07:18 to 09:33 UTC. Data: Hugging Face commit `2b6d039`; seeds 0, 1, 2. 3,505,061 test cases over all 763,636 items; 1,563,597 of them (44.6%) have a target without a training row.

**Tried.** The nine evaluations of the plan, each read once and logged in `results/m2/heldout_log.jsonl` with a record in `results/m2/test/`. Means over the seeds ± their standard deviation; a rung's two lists are of the same three checkpoints, whose validation hashes are `42645f98a3` (SASRec), `980021a9d4` (content two-tower) and `ea6c24f00b` (generative retriever).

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

A list of 50 unseen items drawn at random reaches a Recall@50 of .00040 on unseen targets (8.3-d).

**Found.**
- **The order of validation holds.** NDCG@10 on all cases: the generative retriever .00351, the content two-tower .00329, SASRec .00279, co-visitation .00275, popularity .00210.
- **The generative retriever against the content two-tower.** Ahead by .00022 in NDCG@10 on all cases, which is under the .00023 from which a difference between two configurations counts (8.11-a: twice the largest spread over seeds on validation, fixed before this read). Every seed of the one is above every seed of the other (the lowest minus the highest: +.00020). On validation the difference was .00063. On targets seen in training it is .00040 (.00634 against .00593), and in Recall@50 there .03054 against .02999. The two are one difference: neither list finds unseen targets, so the difference on all cases is the one on seen targets times their share of the cases (0.554). By the rule as fixed, for NDCG@10 over all cases, it is not counted. 8.11-a names no number for a slice: made the same way from the seen validation cases it is .00026 (twice the .00013 of the content two-tower on content alone), which the difference on seen targets exceeds. On validation that difference was .00074.
- **SASRec against co-visitation.** Level in NDCG@10 (+.00003 with the term, +.00008 without) and ahead in Recall@50 (.01428 against .00989), as on validation.
- **The window's term adds less than on validation.** SASRec: -.00004 in NDCG@10 (seed by seed -.00003, -.00006, -.00004) and +.00003 in Recall@50 (+.00006, -.00003, +.00005); on validation its two rows are .00411 and .00411 in NDCG@10, .02156 and .02132 in Recall@50. The generative retriever: +.00004 in NDCG@10 (+.00003, +.00005, +.00004) and +.00034 in Recall@50 (+.00037, +.00033, +.00033); on validation .00523 and .00510, .02497 and .02419. The weights were chosen on validation, and the window is the last 365 days of the training period: the test period starts 340 days after the validation period does, so the counts are that much older for its cases. That this is why the term adds less is a guess; it is not measured.
- **The prior of the content two-tower.** +.00171 in NDCG@10 on all cases (+.00164, +.00175, +.00173), and -.00441 in Recall@50 on unseen targets (.00022 against .00463).
- **Unseen targets are 44.6% of the test cases, and no reported list finds them.** Recall@50 on them: .00022 for the content two-tower, .00001 for the generative retriever, and 0 for SASRec, co-visitation and popularity, which cannot list an item without a training row. The content two-tower without its prior reaches .00463 and the list with nothing fitted .00805, where 50 unseen items drawn at random reach .00040. Both guesses of 8.5 for unseen targets hold: the generative retriever is below the random line, and the content two-tower is above the generative retriever, as reported and on content alone. The tower's reported list is itself below the random line, and the list with nothing fitted is above the tower on content alone.
- **Levels against validation.** The numbers over all cases are lower than on validation because 44.6% of the targets are unseen, against 14.9% there. On seen targets each rung's reported list is at or above its validation level in Recall@50: the generative retriever .03054 against .02934; the content two-tower .02999 against .02866; SASRec .02579 against .02533; co-visitation .01785 against .01748; popularity .01904 against .01830. The content two-tower on content alone (.01011 against .01033) and the list with nothing fitted (.00811 against .00846) are below theirs.
- Read once after the launch through `gvcr.m2.modal_app.kept_scores`, the scores the container kept on the volume equal `metrics_per_seed` of the nine records (compared by hand; no script of the repository repeats it). Every record names the launch, its commit and its checkpoints, whose digests are those of the validation records.

**Failed.** Nothing in the step. No number of the test period is computed a second time by other code, because a configuration is read once (8.3-i): what stands behind the numbers is the scoring code as tested on small splits against scorings written by hand, and its agreement between CUDA and the CPU on the smoke stand-in (entry below).

**Technical decisions.** None.

**Next.** Checkpoint 4: the profiled optimisation of decoding and its cost against two-tower + ANN on the same hardware.

## 2026-12-09 (milestone 2, checkpoint 3: the freeze)

Validation only; nothing of the test period was read. What the final step reads: `docs/design.md`, 8.11-n.

**Tried.**
- The freeze: the three trained rungs' final configurations written into `[sasrec]`, `[content]` and `[genret]` of `configs/m2_home_and_kitchen.toml`.
- The validation table and the counts of Home_and_Kitchen written into the README by `scripts/make_results_table.py --milestone m2`, and the notebook of the category rewritten to walk through the checkpoint as it ran (rounds, final seeds, the window's term, the error analysis, the tables, the final step).
- The final step rehearsed on the smoke stand-in, whose "test period" lies inside the training period: all six M2 notebooks from top to bottom on the CPU, and the step's scoring (`score_launched_tests`, with the decoder's two lists from one decoding at 200 beams) in a Modal container on an L4, where no validation record is. The container rehearsal was a script outside the repository that mounted the stand-in and called the same function; it is not kept.

**Found.**
- A round's row is a set of overrides on top of its rung's section, so changing the sections would have changed what 16 of the 32 rows name. Each row now restates what it differs in, and a test holds the file to the records: every row names the record it wrote, and the frozen sections name the three final configurations with their three seeds (`tests/test_m2_home_config.py`).
- Read from the records, the final lists add a weight of 0.25 for SASRec, 0.5 for the content two-tower, and 0.5 on 200 beams for the decoder; the final step plans nine evaluations.
- No test-period evaluation so far had run on Modal: the Video_Games ones were scored on the laptop's CPU. On the stand-in the scoring on CUDA and on the CPU give the same lists up to one case of 6,603 at a list's last place (popularity, co-visitation and the decoder: identical; largest difference .00036, in the content tower's Recall@50 on 2,759 cases).
- Modal 1.6.4 answers a poll of an unfinished call (`FunctionCall.get(timeout=0)`) with Python's built-in `TimeoutError`, which its own `modal.exception.TimeoutError` does not derive from (`modal/_functions.py`, `poll_function`; confirmed on a running call). A call that has ended answers with its value, or with the exception it raised, also after its app has stopped.

**Failed.**
- The freeze was committed with two older tests failing, which described the sections as they were before it: the suite's result had been read through a pipe that hid its exit status. Fixed in the commit after it.
- `test_remote_resume` caught Modal's class only, so a resume asked while the container still scored would have logged the launch as failed, after which the scores it kept could not be recorded and a second launch would have been allowed. The test of it passed because its stand-in for Modal raised Modal's class. Now either error reads as "still runs" and logs nothing, and the stand-in raises what Modal raises.
- The notebook of the category held loops, which the notebook test refuses; its cells now name each call.

**Technical decisions** (8.11-n, 8.11-a, 8.3-i).
- The decoder's list without the term is its 200 beams without it; what a list adds is read from seed 0's records and named at the launch; each read of the test period is an entry of its own in the held-out log; 8.3-i names the four reads beyond a rung's reported list.
- From the final seeds on, a difference between two configurations counts from .00023, twice the largest spread over seeds of any reported list. A difference between two lists of the same models is also given seed by seed.

**Next.** The test period, once.

## 2026-12-09 (milestone 2, checkpoint 3: the error analysis and the final step's code)

Validation only; nothing of the test period was read. The error analysis: `docs/design.md`, 8.11-o. What the final step reads and how: 8.11-n.

**Tried.**
- The error analysis of each final configuration at the list it reports (`scripts/m2_sasrec.py slices --modal --window`, the same for `m2_genret.py`): SASRec with the window's term, the decoder with 200 beams and the term, three seeds each. The content two-tower's analysis existed already.
- The final step's code for those lists: each trained rung's list as reported and once more without what it adds, and the untrained text-neighbour list as a reference line, every one an entry of the held-out log (`gvcr.m2.runs.score_final_tests`, `gvcr.m2.launch.test_remote`).
- The validation table from the same lists (`gvcr.m2.report.valid_ladder`).

**Found.**
- **The order of the rungs holds on every slice of the cases' histories.** By the history's length and by whether it holds items without a training row, the generative retriever is ahead, then the content two-tower, then SASRec and co-visitation together. On histories of more than 20 items every counted or trained list is lowest, and co-visitation loses least (.00367 against SASRec's .00331).
- **The generative retriever misses at the first code, and the model misses it, not the search.** In half of the seen cases a beam of 200 holds no item with the target's first code; there the model ranks that code at 31 or lower of 256 in 87% of the cases before anything is decoded. 2.8% of its misses are targets that the beam held and the cut to 50 left out. Recall rises with the size of a target's collision group (.021 to .039): collisions are not where it loses.
- **New items in a history cost the rungs that read ids more.** With some history items without a training row SASRec loses 26% of its NDCG@10 and co-visitation 18%, the decoder 10% and the content two-tower 12%. The untrained list gains there (.0028 against .0015), and after a history of new items alone it is ahead of every reported list.
- An analysis of a list repeats the record of that list exactly, also on another GPU: six records, three of them scored on an H200 where the list had been scored on an H100, each with a difference of 0.
- On the final configurations' real records the checks of the final step pass: what each list adds is read as 0.25 for SASRec, 0.5 for the content two-tower and 0.5 with 200 beams for the decoder, and nine evaluations are planned.

**Failed.**
- **The first version of the final step typed the weights and the beam width into the configuration** and held them to seed 0's records. A smoke run's stand-in inherits the typed values while its own seed 0 chooses others, so the notebook's smoke run of the step would have been refused, and nothing would have run the step end to end before the real launch. Found before anything was frozen, when the step was read against the smoke run. What a list adds is now read from seed 0's records and named by the caller at the launch.
- **Tests that would have passed wrong code**, found by making faults in a copy of the code and running the tests against each. The fixture's content β kept the same pass as content alone, so a list taken from the wrong pass went unseen; its SASRec weight was 1, so a weight that was ignored went unseen; nothing asked which matrix-product precision a section was scored with. The fixture now has two seeds of each trained rung, a β whose pass is no other pass, a weight of 0.25 and a precision a rung, and 113 deliberate faults were run against the tests: all but one fail a test, and that one changes no value.
- **Two smaller faults of the first version**: a content β was held to seed 0's record only when seed 0 was among the listed seeds, and the guard of the held-out log did not tie a rung's list without its term to the models of its reported list.
- The decoder's error analysis kept every case's beam in memory at once. At 200 beams over 3.2M cases that is more than its container has; the beams are now read as they are decoded, part by part.
- One fault of the first run survived because the clause it removed could not change a result; the clause was removed from the code.

**Technical decisions** (8.11-n).
- What a reported list adds is never typed. It is read from the validation records of the configuration's seed 0, for all three trained rungs, and every listed seed must have been validated with it; a content two-tower's later seeds are sent their seed 0's β where they are launched.
- A list without its term is an evaluation of its own in the held-out log, of the models of the reported list and logged at a weight of 0.
- The decoder's list without the term is the chosen width's, from the same decoding. The run's own list of 50 beams is not read on the test period.
- A smoke run makes every read of the real step on its stand-in.
- The validation table and the test table have the same rows.

**Next.** The freeze: the final rows into the configuration's sections, with the rounds' rows restated so that they still name their records. Then the notebook's cells, the README's Home_and_Kitchen tables, and the test period once.

## 2026-12-09 (milestone 2, checkpoint 3: the final seeds, the beam width, a third width)

Validation only. Tables, the beam width's choice and the threshold from here on: `docs/design.md`, 8.11-m.

**Tried.**
- The final seeds of the three trained rungs on Home_and_Kitchen, on H100s: seeds 1 and 2 of SASRec's and of the content two-tower's final configurations, and seeds 0, 1 and 2 of the decoder at width 256 for 260,000 steps (`--round final`).
- One run of the decoder at width 512 for 150,000 steps (`--round b_width`), as a third width beside 128 and 256 at the same steps.
- The decoder's beam width as a scoring setting (`gvcr.m2.runs.window_scores` with `beam_widths`, `scripts/m2_genret.py window --beam-widths 50 100 200`). Seed 0 decodes the cases it selected on with each width, each width takes the weight of the window's term that suits it, and the width is chosen by NDCG@10 and then Recall@50; all validation cases are decoded with that width, and seeds 1 and 2 follow seed 0's width and weight. The search itself is unchanged.
- The window's term for SASRec's seeds 1 and 2, for the decoder's three seeds and for the run at width 512; the error analysis of the content two-tower's seeds 1 and 2.

**Found.**
- **The ladder on validation, three seeds.** NDCG@10 over all validation cases: popularity .00291, co-visitation .00411, SASRec .00411 ± .00002, the content two-tower with its prior .00460 ± .00003, the generative retriever .00523 ± .00003. Recall@50: .0156, .0149, .0216, .0244 and .0250.
- **SASRec is level with co-visitation**, as its search left it: its three seeds read .00409 to .00413 with the term. It is ahead by .0067 in Recall@50.
- **The decoder gains from its length.** At 260,000 steps seed 0 reads .00500 on its own list, against .00469 at 150,000 steps. Its last evaluations are level, at the end of a rate that decays to zero, while its training loss still falls: convergence is not claimed.
- **The decoder gains from a wider beam, mostly in Recall@50.** On the cases seed 0 selected on, 50, 100 and 200 beams read .00516, .00526 and .00527 in NDCG@10 and .0211, .0240 and .0254 in Recall@50, each at its best weight. 200 beams are chosen under any threshold; it is the widest tried. The search takes 3.7 times as long as with 50 beams (1,811 cases a second on an H100 against 6,775).
- **The gain from width does not go on.** At 150,000 steps width 512 reads .00427 with the term, below width 256 (.00494) and below width 128 (.00454). Its training loss lies between the two: it fits the training rows better than width 128 and ranks the validation cases worse. It is one run at the other rows' settings, not a tuned decoder of that width.
- **No reported list of a trained rung finds unseen targets**, which are 14.9% of the validation cases and 44.6% of the test cases. The content two-tower's list on content alone finds .0055 of them in 50 items and the untrained text-neighbour list .0093.
- **The list on content alone is the least stable over seeds** (.00220, .00197, .00208): on the tenth it moves between .0015 and .0022 from one pass to the next, and its kept pass is 35, 3 and 20 for the three seeds.
- A record written by a second launch, from a finished checkpoint, repeats what the run would have written: the content two-tower's slices records and every window record's list at a weight of 0 repeat their runs' metrics with a difference of 0.

**Failed.**
- **Two launchers ended before their runs did.** The runs of SASRec's and the content two-tower's seeds 1 and 2 finished on Modal, and their records were written by launching the commands again. Such a record names the second launch's commit and holds no training time; the times are read from the runs' logged lines.
- **A watch on two apps missed both of their ends.** It ended only when both had stopped, so the first end went unseen for 35 minutes; later the first app left the list of apps, a missing row was counted as a running app, and the second end went unseen for 40 minutes. Each app has its own watch now, and a missing row counts as stopped (scripts outside the repository).
- **Two of the decoder's three seeds ran over the cap**, by 0.4% and 1.0% (4.02 and 4.04 hours). The 260,000 steps were set from 532 to 538 s for 10,000 steps; seed 0 took 531 s and seeds 1 and 2 took 556 and 559 s on their containers.
- **The first version of the beam-width scoring**, found before it was used. Seed 0 could be scored again while another seed's record still followed its earlier choice; the threshold was a constant inside the function, where 8.11-a names two values; a width's seconds mixed the beam search with the ranking at seven weights; a later seed was not held to be given seed 0's width; a wrong argument was found only on the GPU, after the launch; and a scoring whose launcher had ended had to be made again. Each is now refused, a setting, timed apart, checked before the launch, or kept on the volume, with a test. The tests' first fixture listed the same first items at every width, so that deliberate faults in the choice went unseen; the fixture now has widths whose lists differ.

**Technical decisions** (8.11-m).
- The generative retriever decodes with 200 beams and takes the window's term at a weight of 0.5.
- No further run at width 512: it is behind both other widths at equal steps.
- From here on a difference counts from .00023, twice the spread of the list on content alone, which is the largest over seeds. Without that list it would be .00008; no choice so far turns on which of the two is used.

**Next.** The error analysis of each final configuration, the decoder's at 200 beams with the term; the freeze; the prior, the weights and the beam width in the test paths; the untrained list as a logged read of the test period; then the test period once.

## 2026-12-08 (milestone 2, checkpoint 3: round B)

Validation only, seed 0. Tables, the order that picks each rung's configuration, and the two points left to decide: `docs/design.md`, 8.11-l.

**Tried.**
- Round B of the three trained rungs on Home_and_Kitchen (`--round b`), eleven runs on H100s:
  - SASRec at round A's best row: a learning rate of 0.0005; dropout 0.1; weight decay 1e-4; 4 layers, with the 25 epochs that fit the cap after one epoch was timed at 562 s;
  - the generative retriever at round A's best row, 150,000 steps: a decoder of 8 layers; four levels; width 256;
  - the content two-tower at both of its level rows: temperature 0.1; a learning rate of 0.003.
- The window's term for the seven new SASRec and decoder models, and the error analysis of the four new content rows.
- The error analysis of popularity and co-visitation by the target's training rows, to see where SASRec stands against them.

**Found.**
- **SASRec stays where round A left it.** A learning rate of 0.0005 (.00405) and dropout 0.1 (.00406) are level with round A's best row (.00401); 4 layers read .00383, and weight decay 1e-4 costs .0008. With the term the best row reads .00409 and Recall@50 .0214: level with co-visitation (.00411, .0149), not above it. Every run was stopped by its patience, the row with 4 layers after 20 of the 25 epochs its cap allowed.
- **Where SASRec stands against co-visitation.** On targets with 20 or more training rows, 61% of the cases, it is level in NDCG@10 (.00667 against .00659) and ahead in Recall@50 (.0350 against .0239). On targets with fewer rows co-visitation finds a few and SASRec fewer, in every row of the two rounds (with 5 to 19 rows: Recall@50 .0016 against .0001 to .0010).
- **The generative retriever gains from width.** Width 256 reads .0047 and Recall@50 .0203, and .0049 with the term, against .0042 and .0045 for round A's best row. A decoder of 8 layers adds .0002, below the threshold; four levels add nothing. With the term its best row is above co-visitation by .0008.
- **The content two-tower does not move.** Temperature 0.1 and a learning rate of 0.003 leave both rows inside the threshold: with the prior the eight configurations of the two rounds lie between .0044 and .0047. Under round B's changes the wide towers are .0001 to .0002 ahead with the prior; the row with the last item's vector is .0001 to .0002 ahead on content alone under every setting. The order of 8.11-a carries round A's row 3 on.
- **By the target's training rows.** On targets with 20 or more rows NDCG@10 is .00476 for popularity, .00659 for co-visitation, .00667 for SASRec, .00740 for the content two-tower and .00805 for the generative retriever, each rung at its best row. The generative retriever holds fewer of these targets in its 50 items than SASRec and the content two-tower (Recall@50 .0329, .0350, .0388). Unseen targets are reached only by the content two-tower on content alone (.0055) and by the untrained text-neighbour list (.0093).
- **A resumed run repeats itself.** The content run that was stopped after its pass 24 ran that pass again from the checkpoint of pass 23 and logged the same loss.

**Failed.**
- **Every run stopped at once, and it went unnoticed for four hours.** All ten containers were stopped at 15:37 UTC (an account limit, lifted since). The launchers on the laptop wait for a run's result: they neither failed nor ended, so nothing reported it. The seven unfinished runs went on from their checkpoints at 20:07 UTC, after their apps were stopped by hand and launched again: the waiting calls did not start by themselves. Runs left to finish are now watched by a check that compares the running containers with the waiting launchers every five minutes (a script outside the repository).
- **The plan to run the decoder at width 512 before its final seeds.** It took for granted that a wider final model could train longer than its search run. Timed over 2,000 steps, 10,000 steps of width 512 with their evaluation take 830 to 1,060 s against 532 s for width 256: under the cap of 4 hours it trains 130,000 to 170,000 steps, where width 256 trains 260,000. The run was given up as a candidate after its timing.
- **Co-visitation's record does not repeat exactly.** Scored again for its error analysis, it differs from its first record in one case of 3,187,540 (Recall@50 by 3e-7). Popularity repeats exactly. The cause was not looked for.

**Technical decisions** (8.11-l).
- SASRec's best row is frozen and runs its seeds: no setting of the two rounds lifts it, and what it lacks against co-visitation is the targets with few training rows.
- The decoder's final configuration is round B's row with width 256, trained 260,000 steps, which is what the cap of 4 hours holds. Its limit is stated with its result: width was the one change of shape that counted, and 256 is the widest decoder trained.
- A wider decoder is left as future work: width 512 at the steps of width 256 takes about 8 H100-hours a seed, twice the cap every rung is held to.
- One run at width 512 for 150,000 steps is made beside the final seeds, as a third point of the width comparison (128, 256 and 512 at the same steps). It is no candidate: the final configuration stays width 256.
- The final seeds of the three rungs run side by side.

**Next.** The final seeds: 1 and 2 of SASRec's round B row 2 and of the content two-tower's round A row 3; 0, 1 and 2 of the decoder at width 256 and 260,000 steps; and the decoder's run at width 512. Then the beam width and the window's weight for the decoder's seed 0, the error analysis of each final configuration, and the freeze.

## 2026-12-08 (milestone 2, checkpoint 3: round A and the window's term)

Validation only, seed 0. Tables and what the rules give for round B: `docs/design.md`, 8.11-j and 8.11-k.

**Tried.**
- Round A of the three trained rungs on Home_and_Kitchen (`--round a`), ten runs side by side on H100s:
  - SASRec: half of the grid over width (128, 256), dropout (0.2, 0.4) and weight decay (0, 1e-5);
  - the generative retriever, 150,000 steps: learning rates of 0.001 and 0.0005 with both regularisers, and 0.001 with neither;
  - the content two-tower, relevance alone with the prior: batches of 4,096; the query plus the last history item's vector; towers twice as wide. The pilot of the entry below is its fourth row.
- The window's term for SASRec and the decoder (8.11-j): the log of an item's add-one count in the popularity rung's window over its add-one count in the training period, added to a kept model's scores at a weight chosen on the tenth (`scripts/m2_sasrec.py window`, `scripts/m2_genret.py window`). Scored first on three models that existed already, then on round A's seven.
- The error analysis of the three new content rows, for both of their lists.

**Found.**
- **SASRec.** The best row is width 256 with dropout 0.2 and weight decay 1e-5: NDCG@10 .0040, Recall@50 .0207, level with co-visitation (.0041, .0149). Dropout 0.2 is ahead of 0.4 by .0005 and weight decay 1e-5 of none by .0004; the widths do not differ. Without weight decay the validation value falls from the third epoch. All four runs were stopped by their patience.
- **The generative retriever.** Its regularisers held it back, not its learning rate: without weight decay and dropout NDCG@10 is .0042 and Recall@50 .0187, against .0034 and .0157 with them at either rate, and the training loss is lower by a quarter of a nat. Every curve is still rising at 150,000 steps.
- **The content two-tower.** With the prior its four rows lie between .0044 and .0046, within the threshold of each other, and all above co-visitation. On content alone the row with the query's sum is the best in every group of targets, and no row reaches the untrained text-neighbour list on targets with fewer than 20 training rows (unseen targets: .0055 at best against .0093).
- **The window's term helps the decoder and not SASRec.** The decoder's kept models all do best at a weight of 0.75: +.0003 for the best row (.0045, above co-visitation) and +.0005 to +.0006 for the others, by the order inside a list of 50. For SASRec a weight of 0.25 at most is kept and NDCG@10 moves by .00002 at most.
- Every list scored at a weight of 0 repeats its run's record exactly, also on an H100 for runs trained on an H200.

**Failed.**
- **The guess that the window's term would help SASRec.** It rested on the content two-tower, whose training leaves the item frequency out. For SASRec's one-epoch models every positive weight lowers NDCG@10, and for round A's models the term does nothing.
- **The first version of the term's scoring job**, as a review found: it scored a checkpoint whose run had not finished; it wrote a record whose run had no validation record here, without the check against that record; a later seed's weight was typed and not read from its seed 0; and a refused record stopped the other variants from being collected. Each is now refused or read from the record, with a test (`check_window_scores`). As first written the term also sat in SASRec's module, which changed the digest an unfinished SASRec run is resumed under; it is in the run functions now, and that module is as it was.
- **The reading of the content pilot's stop.** The entry below says a patience of 10 over seven weights will rarely stop a run. It stopped three of round A's three content runs, after 34, 45 and 58 passes.
- **The rule for configurations that do not differ**, which took the one that had trained in less time. The content two-tower's rows 3 and 4 are level with the prior over all cases and in every group. The rule took row 4, with three times the parameters, for 6 minutes: on two flat curves its last improvement came at pass 24 and row 3's at pass 35, while a pass of it takes 113 s against 93 s. A run's training time says where its patience ended, not what the configuration costs.

**Technical decisions** (8.11-j, decided as recommended).
- The decoder's listed items take the term before they are ranked and cut to 50; the search is unchanged.
- Every kept model of a round is compared at its best weight, with its own list next to it.
- The difference of the two log shares is kept, and 8.3-e's sentence on new items is reworded: that term gives an item without rows the value of any item whose rows all lie in the window.
- Configurations that do not differ are told apart by the rung's other reported list, then by the time of a pass, then by the value itself (8.11-a, amended before round B's runs).
- The content two-tower's round B runs at both of its level rows, 3 and 4, so that the two architectures are compared under three settings: eight configurations for that rung (8.11-k).

**Next.** Round B by the rules of 8.11: SASRec at its best row with a learning rate of 0.0005, with 4 layers, with dropout 0.1 and with weight decay 1e-4; the decoder at its best row with a decoder of 8 layers, with four levels and with width 256; the content two-tower with temperature 0.1 and with a learning rate of 0.003, at both of its level rows (8.11-k). An epoch of SASRec with 4 layers is timed first.

## 2026-12-07 (milestone 2, checkpoint 3: the tuning protocol and its stage 0)

Validation only. The protocol, its choices and stage 0's tables: `docs/design.md`, 8.11.

**Tried.**
- A tuning protocol for Home_and_Kitchen's three trained rungs, laid out with options, read against the repository's records, and changed before any run (8.11).
- What it needs in the code:
  - named rounds of variants on top of a rung's own section (`--round NAME`);
  - SASRec's matrix-product precision as a setting;
  - a depth for the decoder apart from the encoder's (`dec_layers`);
  - for the content two-tower, a prior at scoring with a weight β, each β keeping its own best pass (`prior_betas`), and a query that adds the last history item's vector (`query_skip`);
  - one scoring of the cases ranked for several item-only offsets (`gvcr.m2.harness.evaluate_offsets`).
- Stage 0:
  - co-visitation with windows of 50 and 100 at the chosen recency decay;
  - one epoch of SASRec at widths 128 and 256, for their times;
  - the error analysis of the first decoder's seed 0, the tokenizer fitted with four levels for three seeds, and 2,000 steps of four decoder variants, for their times;
  - the uncorrected content towers of the entry below and the untrained text-neighbour list, scored with the popularity rung's counts as a prior at seven weights, with nothing trained; the same towers with the prior counted over all training rows;
  - a content two-tower trained on relevance alone in batches of 16,384 with the prior at every weight after each pass, to its 60 passes, and its error analysis for both of its lists.

**Found.**
- **A short run does not rank configurations.** On Video_Games' 24 SASRec configurations the rank correlation between the best NDCG@10 of the first 3 epochs and the final value is −0.49, and +0.73 only at 30 epochs; the configuration that ends best is 15th after 3. For the decoder it is +0.48 at a quarter of the schedule. The protocol therefore trains every compared configuration in full, six a rung in two rounds (an ad hoc computation over `results/m2/valid/`).
- **Co-visitation** is not better with a wider window: .00397 and .00396 on the tenth against .00398.
- **SASRec** in TF32 takes 272 s an epoch at width 128 and 403 s at 256, less than the 372 s of width 64 without it. One epoch without weight decay gives NDCG@10 .0031 and .0030, above the first runs' final .0027.
- **The first decoder misses at the first code.** Of the seen cases it misses, 75% have no listed item with the target's first code and 1.5% fail only at the collision code. Like the content tower it finds targets with 20 or more training rows (Recall@50 .0250) and hardly any other (.0003 at most).
- **Four code levels** leave 30% of the items sharing their codes, against 66% for three, with groups of at most 214 items.
- **The decoder's variants** take 13% (width 256), 22% (four levels) and 52% (a decoder of 8 layers) longer for 2,000 steps with two evaluations. Batches of 4,096 train about 1.4 times as many examples a second.
- **A prior from the popularity rung's counts lifts the uncorrected content tower above every trained rung so far.**
  - Video_Games, seed 0: NDCG@10 .0258 at β = 1, against .0209 ± .0006 for the frozen tower and .0214 for SASRec.
  - Home_and_Kitchen, a tower of two passes with 1,023 candidates: .0038 and Recall@50 .0214, against .0028 for the corrected tower, .0029 and .0156 for popularity, .0041 and .0149 for co-visitation.
  - The untrained text-neighbour list with the prior: .0183 and .0033.
  - The best β is 1 in both, the value the training fits. At β = 1 the list finds no unseen target on Home_and_Kitchen and few on Video_Games (.0074 against .0723 at β = 0).
- **Much of that is the window.** With the prior counted over all training rows the Video_Games tower reaches .0198, level with the corrected tower; the 90-day window adds the rest. On Home_and_Kitchen all rows give .0034 and the 365-day window .0038. SASRec, the decoder and the corrected tower learn an item's frequency over the whole training period and do not have this.
- **The content pilot** (seed 0, 60 passes in 109 minutes on an H100; all validation cases).
  - With the prior at β = 0.5: NDCG@10 .0044 and Recall@50 .0238. It is the first trained list above co-visitation (.0041, .0149), in NDCG@10 by the threshold and no more. By the target's training rows (none, 1 to 4, 5 to 19, 20 or more) its Recall@50 is .0002, .0013, .0034 and .0378: the gain is on targets with 20 or more rows, where the corrected tower had .0253 and the first decoder .0250.
  - On content alone (β = 0): .0020 and .0090, level with the untrained text-neighbour list (.0018, .0086). By the same groups .0049, .0063, .0069 and .0110, against the untrained list's .0093, .0095, .0102 and .0079: below it on every target with fewer than 20 rows, above it with 20 or more.
  - The kept β is 0.5; the towers trained with 1,023 candidates were best at 1.

**Failed.**
- **The protocol's first draft** screened 8 configurations a rung on short runs and took 2 to the end. The records above say such a screen picks the wrong ones. It also had a decoder stage that its own patience and a time limit set only by the container's timeout would have cut, a prior counted over all training rows, which is the weakest popularity list, and a cost table whose low end alone was above what the usage ceiling leaves.
- **The first tests of the prior at the level of a run** used a window that made the prior flat, so no β changed a rank and ten deliberate faults passed. The tests now use a window that cuts the training rows and set every recorded number against a scoring written in the test.
- **The seeds' β.** As first written, a seed other than 0 reported at its own best β, so three seeds of one configuration could have mixed three weights. It is now refused without the β its seed 0 kept.
- **The content pilot's stop.** Each β keeps its own best pass and any of them resets the patience. With seven βs the run never went ten passes without one of them improving, so a patience of 10 did not end it and it trained to its cap of 60. On the tenth the kept β's value was .00442 at pass 18, .00446 at pass 30 and .00448 at pass 35. The run took 109 minutes, where the protocol's cost table assumed 35 to 85 for a content run.

**Technical decisions** (8.11, decided as recommended).
- Selection by NDCG@10 over all validation cases; a difference below .0003 is not counted.
- Six configurations a rung, trained in full in two rounds, under a cap of 4 H100-hours of training a run. For the decoder the cap sets the length and convergence is not claimed.
- The content two-tower learns relevance alone and adds the popularity rung's counts at scoring; its list on content alone is reported next to it. 8.3-e is amended for a term computed from an item's count by one formula.
- The untrained text-neighbour list is a reference line under both of Home_and_Kitchen's tables. What the history cap costs is not measured.
- M1's two-tower is not run again for the form of its correction (6.1-g).
- After stage 0 (8.11-i): every trained rung may add the popularity rung's window counts at scoring. For SASRec and the decoder, whose scores already hold the whole period's frequency, the term is β times the window's log share less the whole period's, with β chosen on the tenth and 0 included.
- A content run keeps its 60 passes and its patience of 10. The pilot's record is row 2 of round A.
- How the two rungs take the window's term (8.11-j): the decoder's listed items take it before they are ranked and cut to 50, with the search unchanged; every kept model of a round is compared at its best β on the tenth, and its own list is reported next to it; the difference of the log shares is kept, and 8.3-e's sentence on new items is reworded, since that term gives an item without rows its highest value.

**Next.** Round A of the three rungs (`--round a`). The window's term for SASRec's and the decoder's scoring, laid out and built before round A's results are compared.

## 2026-12-07 (milestone 2, checkpoint 3: three diagnostics after the review)

All on validation cases; nothing here reads a test period. Tables and commands: `docs/design.md`, 8.10.

**Tried.**
- The untrained text-neighbour list as a recorded reference: the catalogue ranked by the cosine of the frozen text vectors with the last history item, on both categories, with its breakdown (`scripts/m2_baselines.py valid text_neighbours --slices [--modal]`).
- Each category's decoder (seed 0) scored with 50, 100 and 200 beams (`scripts/m2_check_beams.py`).
- The content two-tower's objective with a setting for its correction (`logq`, `gvcr.m2.content`): left out, the objective as frozen; `"mixture"`, the form of Yang et al.'s equation 5; `"none"`, no correction; `n_uniform = 0`, the batch's distinct targets as the only candidates.
  - Four variants against the frozen objective: the mixture, the full softmax alone, in-batch candidates alone with the correction and without it.
  - Video_Games: 3 seeds each to their early stop. Home_and_Kitchen: seed 0, two passes each. Then each variant's seed 0 by the target's training rows (`scripts/m2_content.py slices --modal --set ...`).
- Tests of the objective: every variant against a candidate-by-candidate computation, its gradient against finite differences, single precision at shares near 1e-7, no random draw without uniform candidates. Eight deliberate faults put into the loss each make a test fail.

**Found.**
- **The untrained list** reaches about the same Recall@50 whatever the target's training rows: .056 to .064 on Video_Games, .008 to .010 on Home_and_Kitchen. The trained tower (seed 0) is ahead only on targets with 20 or more rows (Video_Games .221 against .063, Home_and_Kitchen .025 against .008); on targets with 1 to 4 rows it is behind (.024 against .057, .0001 against .0095).
- **Beams.** On Video_Games 100 beams add 1.0% to Recall@50 and nothing to NDCG@10. On Home_and_Kitchen (the tenth) Recall@50 is .0153 with 50 beams, .0176 with 100 and .0186 with 200.
- **The form of the correction does not matter.**
  - Video_Games, NDCG@10 over 3 seeds: frozen .0209 ± .0006, mixture .0200 ± .0001, full softmax alone .0203 ± .0006, in-batch candidates alone with the correction .0195 ± .0004.
  - Home_and_Kitchen after two passes (seed 0): mixture .0027, full softmax alone .0027, in-batch alone with the correction .0024; the frozen objective's three seeds end at .0028 ± .0001.
  - Each of them finds targets with 20 or more rows and few others, the full softmax included (Home_and_Kitchen: .0214 to .0253 with 20 or more rows, at most .0005 in every other group).
- **The mixture estimates the full softmax**: on Home_and_Kitchen the same training loss after each pass (12.44 and 12.24 nats against 12.43 and 12.24) in 251 s against 1,225 s.
- **Without a correction the tower ranks without popularity.** Recall@50 is about the same in every group. On Video_Games it is above the untrained list in every group (.068 to .092) and far below the frozen objective over all cases (NDCG@10 .0121 ± .0004). On Home_and_Kitchen, with 1,023 in-batch candidates and two passes, it is below the untrained list (.003 to .004).
- **On Home_and_Kitchen the tower's full-softmax loss (12.24 nats after two passes) is above SASRec's (11.85)** and above the entropy of the training targets (11.92, the ad hoc count of the entry below). A model with an embedding per item holds an item's popularity in it; this tower has to compute it from the item's text.
- **The sources do not agree on the positive.** Yi et al. (2019) and TensorFlow's note correct it like any candidate. Yang et al. leave it uncorrected and give no scale for the count they subtract from the negatives. Khrylchenko et al. (arXiv 2507.09331v2, section 3.2) write that leaving it uncorrected does not follow from Bengio and Senécal's derivation, and propose another loss (not run).

**Failed.**
- **The expectation behind the third diagnostic.** The comparison was run expecting that the objective's departure from its sources (8.10, finding 3) explained part of the tower's weakness on rare targets. It does not: the full softmax, which samples nothing, shows the same weakness on both categories.
- **The first tests of the new setting** compared values in double precision only. They passed with the positive's gradient cut, with a count that fails in single precision at shares below 1e-7, and with double-precision logits in training; none of these faults was in the code. The tests now cover them.
- **The setting as first written** accepted the default written out, under a second configuration hash, and accepted a correction together with `in_batch = false`, where it did nothing. Both are refused now.

**Technical decisions.**
- `logq` is left out for the frozen objective, its only spelling, so one objective has one configuration hash.
- The mixture's count is the number of times an item is expected in the whole candidate list. With the positive uncorrected, that is the scale under which the corrected negatives estimate the full softmax's sum.
- Video_Games' frozen content configuration stays as it is: no variant is above it on validation, and its test period is not evaluated again.

**Next.** The tuning protocol for Home_and_Kitchen, laid out in `docs/design.md` before any run. For the content two-tower its open point is no longer the correction: it is whether popularity is learned from the text or supplied to the score, and how an objective without a correction is trained at this size.

## 2026-12-07 (milestone 2, checkpoint 3: Home_and_Kitchen's data and first runs; a review of milestone 2)

**Tried.**
- Home_and_Kitchen's data steps on Modal (`docs/design.md` 8.9-a):
  - the four pinned files downloaded, converted, checked and counted in a CPU container with 128 GiB (`scripts/m2_prepare.py --modal`);
  - every item's text encoded with sentence-t5-base on an H100 in float32 (`scripts/m2_embed.py --modal`);
  - each seed's tokenizer fitted in a CPU container, its semantic IDs kept on the volume for training (`scripts/m2_genret.py codes --modal`).
- Before that, the same data path on Video_Games in a folder of its own on the volume, compared with the laptop's results (`scripts/m2_check_remote_data.py`).
- Counts for the choices of 8.9: how long the cases' histories are and what caps of 20 and 50 cut (`scripts/m2_history_lengths.py`); how 144 and 256 codes a level fill the code space.
- Timing runs of the three trained rungs (seed 0), and popularity and co-visitation with Video_Games' frozen configurations.
- Popularity's window and co-visitation's settings chosen again on a fixed tenth of the validation cases (`scripts/m2_baselines.py valid ... --grid ... --modal`).
- The three trained rungs with Video_Games' frozen configurations and the sizes the scale forces (8.9-e (a)), 3 seeds each on H100s, selecting on the tenth and scored on all validation cases:
  - SASRec, at most 30 epochs with a patience of 3;
  - the content two-tower;
  - the generative retriever with 256 codes a level and 1,024 collision codes, 150,000 steps.
- Diagnostics of 2 epochs, seed 0: SASRec without weight decay, and also with dropout 0.2; the content two-tower with every item with a training row as a candidate.
- The error analysis of the content two-tower's seed 0 on all validation cases (`scripts/m2_content.py slices --modal`), and a check that the stored item vectors are the encodings of their items' text (`scripts/m2_check_vectors.py`).
- A final test step scored on a Modal GPU, with its guards, log and results here (`scripts/m2_test_remote.py`). It was reviewed twice and has not been used: Home_and_Kitchen's test period has been read for counts only.
- A review of milestone 2's design and finished work by two readers without context, and checks of what they raised.

**Found.**
- **Data.** 28,202,600 rows (21,389,082 training, 3,261,194 validation, 3,552,324 test), 2,920,001 users, 763,636 items; the counts match the site's 5-core table.
  - Every check of 8.3-a passes on every row, and every case's history equals the official column.
  - 638,377 items have a training row. The validation catalogue holds 706,100 items, 67,723 of them without a training row.
  - 18,589,998 training examples; 3,187,540 validation cases, 14.9% with an unseen target; 3,505,061 test cases, 44.6%.
  - All but 30 items have a title, 52% a description, 85% features. Items without a training row have a description less often: 24% against 57% (Video_Games: 27% against 79%).
  - The conversion took about 7 minutes in the container. The encoding took 908 s on an H100; 56% of the texts are cut at 256 tokens.
- **The Modal data path on Video_Games** gives the laptop's record and tables exactly. Its vectors differ from the laptop CPU's by at most 2.6e-7, and no item's semantic ID changes (seed 0).
- **History lengths.** A test case's whole history holds 22.4 items on average (median 8); on Video_Games 9.5.

  | Period | Cut at 20: cases; history items left out | Cut at 50 |
  |---|---|---|
  | Training examples | 6.9%; 25.3% | 1.6%; 13.5% |
  | Validation | 12.4%; 41.4% | 3.6%; 27.9% |
  | Test | 23.6%; 52.8% | 9.4%; 32.9% |

- **Tokenizer** (validation catalogue, three levels). With 144 codes a level, 81.7% of the items share their first three codes with another and the largest group holds 569. With 256, 66% share and the largest groups hold 508, 528 and 421 (seeds 0 to 2); 12% of the items sit in groups of 20 or more. Video_Games with 144: 45.0%, 33 and 1.2%.
- **Timing** (one H100): a SASRec epoch 372 s; a content two-tower epoch 125 s; the decoder about 30 steps a second at batches of 1,024, and about 5,500 validation cases decoded a second (inferred from a run of 2,000 steps with two evaluations).
- **Baselines** (all 3,187,540 validation cases; NDCG@10, Recall@50).
  - With Video_Games' configurations: popularity .0027, .0151; co-visitation .0036, .0111.
  - Chosen again on the tenth: popularity over 365 days; co-visitation with window 20, recency decay 0.6 and 200 neighbours. On all cases: popularity .0029, .0156; co-visitation .0041, .0149.
- **The trained rungs with Video_Games' configurations** (all validation cases, mean ± standard deviation over 3 seeds):

  | Rung | NDCG@10 | Recall@50 | Seen Recall@50 | Unseen Recall@50 |
  |---|---|---|---|---|
  | SASRec | .0027 ± .0001 | .0142 ± .0001 | .0166 | 0 |
  | Content two-tower | .0028 ± .0001 | .0142 ± .0014 | .0166 | .0003 |
  | Generative retriever | .0033 ± .0000 | .0153 ± .0002 | .0180 | .0001 |

  None is above co-visitation, and only the generative retriever is above popularity in NDCG@10.
- **None of the three fits its training data past the targets' unigram.**
  - SASRec's training loss stays at 11.85 nats from its second epoch; the entropy of the training targets is 11.92 (an ad hoc count, not a recorded result).
  - The decoder's last training loss is 3.13 nats a code, 12.5 an item. Its validation NDCG@10 on the tenth still rises when its schedule ends (.0023 at step 10,000, .0033 at 150,000), and every seed's best step is its last.
  - The content two-tower's loss falls from 8.24 to 7.88 over 18 epochs while its validation NDCG@10 stays between .0021 and .0028.
- **SASRec's diagnostics** (2 epochs, seed 0). Without weight decay the loss reaches 11.56 (NDCG@10 .0028). With dropout 0.2 as well it reaches 11.42, and NDCG@10 .0033 and Recall@50 .0180, above popularity, still rising between the two epochs.
- **The content two-tower** finds almost only popular targets.
  - Recall@50 by the target's training rows (seed 0): .0004 with none, .0001 with 1 to 4, .0002 with 5 to 19, .0253 with 20 or more. On unseen targets it is below the random line (.0007).
  - With every item with a training row as a candidate, as on Video_Games, nothing changes (loss 8.04 after 2 epochs, NDCG@10 .0026).
  - The stored vectors are right: 50 items encoded again, one at a time, have a cosine of at least .9999998 with their stored rows.
  - Its three seeds stop after 18, 7 and 6 epochs with their best at 13, 2 and 1, while the loss falls every epoch: on the tenth, NDCG@10 moves by about a tenth of its value between epochs, and a patience of 5 follows that noise.
- **From the review, each checked against the result files.**
  - README's milestone-2 numbers and the frozen selections on Video_Games agree with the result files and the stated rules. No path was found by which a test-period row or item reaches training, a tokenizer, selection or a validation number.
  - On Video_Games' validation cases, ranking the catalogue by the cosine of the frozen text vectors with the last history item, with no training, gives a Recall@50 of .0559 on unseen targets, .0568 and .0639 on targets with 1 to 4 and 5 to 19 training rows, and .0629 with 20 or more (an ad hoc run through the harness, not a recorded result). The trained content two-tower's seed 0: .0539, .0237, .0428 and .2210. The tower adds nothing on unseen targets and loses on rare seen ones; its gain is on popular targets.
  - The content two-tower's objective, taken from M1's two-tower, corrects in-batch candidates by log(P·p), uniform ones by log(K/N), and the positive by log(P·p) alone. The derivation of sampled softmax (TensorFlow's "What is Candidate Sampling") corrects every candidate by its probability under the whole sampler. Mixed negative sampling (Yang et al., WWW 2020 companion, equation 5) corrects negatives by the mixture of the two samplers and leaves the positive uncorrected. What the difference costs is not measured.
  - Tuning on Video_Games covered 23 SASRec configurations, 13 content configurations with 3 seeds each, and 8 decoder configurations. For the decoder, the learning rate on its own, the weight decay, the codebook size and the beam width were never varied. SASRec and the content two-tower take the best mean of three seeds; the decoder took the cheaper configuration within .0008.
  - Video_Games' validation slices (seed 0, Recall@50): where every history item has a training row, SASRec .1073 and the decoder .1053; where some have none, .0954 and .1100.

**Failed.**
- **Video_Games' configurations on Home_and_Kitchen.** 8.9-e (a) assumed they would carry over and tested nothing before the three-seed runs. The numbers above are what that assumption gives; they are not the ladder's results.
- **Three seeds at once.** Every trained rung ran its three seeds before seed 0 had shown that the configuration learns.
- **Two tokenizer fits at once on the laptop** took 13 to 14 GB each and stopped the machine's work; they now run in Modal containers, and a seed's codes are kept.
- **The network reading.** A speed of about 1 MB/s was read while the download it competed with was running; alone the download ran at about 8 MB/s.
- **Runs that died with their caller.** The first encoding stopped when the local process ended; launches are now detached. A download in a container failed on a reset connection; a file is now tried up to five times.
- **Records from an uncommitted configuration.** The first baseline searches and final baseline runs were launched before their configuration was committed. They were run again, and every launch now refuses a dirty tree.
- **The tenth.** It was first chosen by a hash of the user's index, which numbers the users of all three periods; it is now chosen by the user's own id, and the baseline searches were run again.
- **The remote test step as first written** lost its scores if its caller stopped, and then allowed a second read of the test period. After two reviews the launch and its call are logged before the scoring, a launch without an outcome blocks any other, and a resume records the kept scores.
- **A commit with a failing test** (`342806c`): the command chain did not stop at the failure. Fixed in `cea7e14`; commits now run only after the suite passes.
- **A statement that was not true.** 8.5's table said codebooks of 64 and 256 had been tried on validation; they were not (8.8-h, stage d).

**Technical decisions** (`docs/design.md` 8.9).
- Home_and_Kitchen's data steps, tokenizer fits, training and scoring run on Modal; the laptop holds results and a copy of the tables.
- The history cap stays at 20. The tokenizer has 256 codes a level and 1,024 collision codes.
- Runs select on a fixed tenth of the validation cases, by the user's id, and are scored on all of them.
- 8.9-e (a) is withdrawn: every trained rung is tuned on Home_and_Kitchen itself, under a protocol laid out before more runs.

**Next.** The untrained text-neighbour list as a recorded reference on both categories' validation cases; a comparison of the content two-tower's objective (as it is, in-batch candidates alone with and without logQ, the mixture correction, the full softmax alone); the decoder scored with more beams; then the tuning protocol for Home_and_Kitchen.

## 2026-12-06 to 2026-12-07 (milestone 2, checkpoint 2: the tuning's redo)

**Tried.**
- Both rungs' tuning again with the fixed code (`docs/design.md` 8.8-i), by the same stages and rules, every run on an H100 and on the item text vectors encoded period by period:
  - the content two-tower's stages a, b and c, 3 seeds each;
  - the generative retriever's reference size (3 seeds), its stages a and b (seed 0), and three finalists with seeds 1 and 2. The finalists and the rule that chooses among them were fixed before seeds 1 and 2 ran.
- The error analysis on validation (8.3-e) of each rung's best configuration, seed 0.
- A check on an H100 of the content two-tower's validation scoring, with and without the items first seen in the test period in its item table (`scripts/m2_check_content_scoring.py`).
- Two tests:
  - that the test step decodes `eval_chunk` cases at a time;
  - that both rungs' weights, curves and validation metrics, and the decoder's shape and the validation catalogue's codes, stay the same when the item first seen in the test period is added, removed or given another text. Each of the two faults of 8.8-i's first list, put back, makes this test fail.

**Found.** Validation NDCG@10 throughout; mean ± standard deviation over 3 seeds unless a seed is named.
- **Content two-tower, stage a.** M1's objective .0198 ± .0006; the full softmax alone .0192 ± .0014.
- **Content two-tower, stage b**, one change at a time from M1's objective:

  | Change | NDCG@10 |
  |---|---|
  | batches of 1,024 | .0209 ± .0006 |
  | temperature 0.1 | .0204 ± .0006 |
  | an output of 256 | .0204 ± .0007 |
  | learning rate 0.003 | .0199 ± .0005 |
  | an output of 64 | .0194 ± .0015 |
  | learning rate 0.0003 | .0190 ± .0005 |
  | temperature 0.03 | .0187 ± .0008 |

  The first tuning had temperature 0.1 first (.0209 ± .0005) and batches of 1,024 second (.0204 ± .0008). The two swapped places within their spreads.
- **Content two-tower, stage c.** Batches of 512 .0198 ± .0003; batches of 256 .0192 ± .0006; batches of 1,024 with temperature 0.1 .0207 ± .0003; batches of 1,024 with an output of 256 .0200 ± .0006. Batches of 1,024 alone (`ff8ebcd2df`) remain the best mean.
- **Content two-tower, error analysis** (`ff8ebcd2df`, seed 0). Recall@50 by the target's training rows: .054 with none, .024 with 1 to 4, .043 with 5 to 19, .221 with 20 or more. Where every history item lacks a training row: .068.
- **Generative retriever, reference size.**
  - NDCG@10 .0197 ± .0005. On seen cases, Recall@50 .1373 ± .0013 and NDCG@50 .0454 ± .0007. On unseen cases, Recall@50 .0005.
  - These runs took 77 to 78 minutes on an H100, against 53 to 58 in the first tuning. They ran alongside stage a; the cause was not investigated.
- **Generative retriever, stage a** (seed 0). Width 128 .0233. Width 256 .0218 (best at step 110,000, stopped by patience at 160,000). The batch probe .0207, which met its rule.
- **Generative retriever, stage b** (seed 0, with the probe's batch settings). Width 128 at depth 4 .0219, at depth 2 .0212, at depth 6 .0217. Width 256 with dropout 0.2 .0220. Stage a's width 128 at batches of 256 was .0013 above the best of these, beyond the .0008 below which single-seed runs are not ranked. It therefore joined stage b's two strongest as a finalist.
- **Generative retriever, finalists.** Seen-case columns are Recall@50 and NDCG@50.

  | Configuration | NDCG@10 | Seen Recall@50 | Seen NDCG@50 |
  |---|---|---|---|
  | width 128, batches of 256 | .0221 ± .0010 | .1446 ± .0036 | .0492 ± .0018 |
  | width 128, batches of 1,024 | .0213 ± .0005 | .1443 ± .0009 | .0485 ± .0007 |
  | width 256 with dropout 0.2, batches of 1,024 | .0212 ± .0009 | .1445 ± .0012 | .0484 ± .0012 |

  - Width 128 at batches of 1,024 lies .00078 below the best mean, inside .0008. It has the same parameters (3,856,581) as the best and runs in 36 to 37 minutes against 56 to 65. The rule therefore chooses it (`13a9051f7f`), as the first tuning did.
  - The lead of batches of 256 came mostly from its seed 0. Its seeds 1 and 2 gave .0216 and .0215.
- **Generative retriever, error analysis of the chosen configuration** (seed 0).
  - Where its misses come from:
    - Of the seen cases missed at K = 50, 48.3% have no listed item with the target's first code, and 4.8% miss at the collision code.
    - Where the first code is not listed, the model ranks it 11th or lower in 91.1% of the cases. The list spans a median of 15 first codes.
  - Recall@50 by the target's training rows: .0009 with none, .0046 with 1 to 4, .047 with 5 to 19, .231 with 20 or more. Against the content two-tower above, the decoder is ahead only on targets with 5 or more rows.
  - Its validation NDCG@10 is flat over the last 7,500 steps of its schedule.
- **Content scoring on the GPU.** Run with TF32, as in training, for `ff8ebcd2df` and `db916bcf8c`, 3 seeds each, comparing with and without the 1,542 items first seen in the test period in the item table:
  - every item's vector is bitwise the same;
  - so are the scores of the first 4,096 validation cases;
  - so are the metrics over all cases, whose NDCG@10 and Recall@50 also equal the training records'.
- **CPU against GPU.** Validation metrics computed again on the laptop CPU (float32) differ from the H100 runs' own evaluation (TF32) by at most 4 cases of 33,094 in Recall@50. Earlier configurations show the same.

**Failed.**
- **What the test step evaluated.** The test step evaluated whatever `[genret]` and `[content]` held.
  - Run before the freeze, it would have evaluated the reference size as the final configuration, because the two sections were then equal. 8.3-i would then have refused the real final configuration.
  - Nothing was run. The test commands now take each role's validation hash (`--expect`) and refuse anything else before any evaluation.
  - They also refuse:
    - a checkpoint file whose digest differs from its validation record's;
    - a run that leaves out a seed with a validation record.
  - The notebooks' test cells take the same expectation (`EXPECT`).
  - The generative step builds every model, and reads the commit once, before its first evaluation.
- **Smoke run of the decoder notebook.** The notebooks' smoke run stopped at `m2_04`.
  - The smoke overlay's codebook has 8 codes a level, which leaves collision groups of up to 393 items in the stand-in data.
  - The overlay inherited the fixed 144 collision codes of 8.8-i. The second round of fixes introduced that fixed size, and the smoke run had not been repeated after it.
  - The overlay now sets 1,024 (`configs/m2_smoke.toml`). All five M2 notebooks then run top to bottom.
- **A misleading timestamp.** A record's `started_at` is the time the record is written (`gvcr.provenance.provenance`). For a run launched on Modal, that is after the run has ended, not when it started. Renamed `written_at` on 2026-12-07 (commit `a042c4d`); records written before keep the name `started_at` for the same time. Nor is a training record's `seconds_this_run` the run's length: it times only the training loop in the process that wrote the record, without data loading, only the last segment after a resume, and about zero when a finished checkpoint is scored again, which then overwrites the record.

**Technical decisions** (`docs/design.md` 8.8-i).
- The generative retriever's final configuration is width 128 at depth 4 with batches of 1,024 (`13a9051f7f`), by the rule fixed before its seeds 1 and 2 ran.
- The content two-tower's final configuration is batches of 1,024 at temperature 0.05 (`ff8ebcd2df`).

**Test-period evaluations** (2026-12-07, at commit `2129d82`, on the Apple M4 CPU, seeds 0 to 2, logged in `results/m2/heldout_log.jsonl`). Recall@50 and NDCG@50 over all 41,465 cases, then over the 16,463 seen and the 25,002 unseen cases:
- generative retriever, reference size (SpecGR's TIGER sizes), configuration `5668cf12d0` (validation `090cc1c777`): .0572 ± .0012, .0191 ± .0005; seen .1436 ± .0029, .0480 ± .0013; unseen .0003, .0001.
- generative retriever, final (width 128, batches of 1,024), configuration `07dda125af` (validation `13a9051f7f`): .0580 ± .0011, .0199 ± .0006; seen .1457 ± .0027, .0502 ± .0015; unseen .0002, .0000.
- content two-tower (rung `two_tower`), final (batches of 1,024), configuration `3ad6c1097b` (validation `ff8ebcd2df`): .0821 ± .0024, .0256 ± .0008; seen .1414 ± .0030, .0469 ± .0010; unseen .0430 ± .0055, .0116 ± .0020.
- Against SpecGR's TIGER (single numbers): on seen cases the final configuration is 1.0% below in Recall@50 and 3.2% above in NDCG@50, and the reference size 2.5% and 1.3% below. Checkpoint 2's floor (.1325 and .0437) is met.
- On unseen cases the decoder lists the target in 4 to 9 cases of 25,002 per seed (SpecGR's TIGER: none). The content two-tower reaches .0430, against .0190 for a random list of unseen items, .0118 for UniSRec and .0765 for LIGER.
- Over all cases the content two-tower is above the best row of SpecGR's Table 1 (SpecGR with an auxiliary drafter, .0778 and .0239); the differences listed in `docs/design.md` 8.5 apply.

**Next.** Checkpoint 3: Home_and_Kitchen, starting with a timing run.

## 2026-12-06 (milestone 2, checkpoint 2: text vectors, tokenizer, decoder, content tower; reference runs and tuning)

**Tried.**
- Encoded every item's text (SpecGR's fields and cleaning, `docs/design.md` 8.8-a) with sentence-t5-base at Hugging Face commit `fc5d462`, in float32, on the laptop CPU.
- Built the semantic tokenizer (residual k-means, 3 levels of 144 codes and a collision code numbered in two passes, 8.8-b), the encoder-decoder of pre-LayerNorm Transformer layers (8.8-d), the beam search constrained by a trie to the period's catalogue with a KV cache (8.8-e), the decoder's training loop, and the content two-tower on M1's two-tower (8.8-f). Tests: the encoder and decoder layers against PyTorch's Transformer layers given the same weights; decoding with and without the cache gives the same logits; enough beams give the exact ranking; lists stay inside the catalogue; training resumes exactly.
- Timing runs of 4,000 steps (with two evaluations) on an L4, an H100, an H200, a B200 and a B300.
- The reference-size configuration (SpecGR's TIGER sizes for Video_Games), 3 seeds on H100s.
- An error analysis of a trained decoder on validation (`scripts/m2_genret.py slices`): how many of the target's leading codes the list reaches, recall by the size of the target's collision group, and the rank the model gives the target's first code before decoding.
- Tuning stage a (8.8-h, seed 0): width 128 and 256, and a probe of batches of 1,024 at width 64 (learning rate 0.002, 2,500 warm-up steps, 50,000 steps, an evaluation every 2,500).
- Tuning stage b (seed 0, with the probe's batch settings): width 128 at depths 4, 2 and 6, and width 256 with dropout 0.2.
- The content two-tower with M1's objective and with the full softmax alone (`in_batch = false`, 8.8-f), 3 seeds each; then its stage b, seven settings varied one at a time from M1's objective, 3 seeds each; then its stage c, temperatures 0.15 and 0.2 and temperature 0.1 with batches of 1,024, 3 seeds each.
- The generative retriever's two finalists, width 128 at depth 4 and width 256 with dropout 0.2 (both with batches of 1,024), with seeds 1 and 2.

**Found.**
- Tokenizer, 3 levels of 144 codes (seed 0): 17,406 distinct prefixes for 25,612 items; 12,053 items (47%) share their first three codes with another; the largest group has 55. With 256 codes 34% and 37, with 64 codes 74% and 102. Only 353 items have a text vector identical to another item's: the sharing comes from the k-means levels, not from duplicate text.
- Timing (4,000 steps): H100 with TF32 69.9 s, B200 66.0, H200 72.6, B300 81.9; H100 in float32 81.9; L4 in float32 314.3. Steps of this model cost about the same on GPUs whose arithmetic differs by about two: fixed costs per step dominate.
- Reference size, 3 seeds (validation): NDCG@10 .0197 ± .0004 (SASRec .0194 ± .0002 at its reference size, .0214 frozen); on seen cases Recall@50 .1365 ± .0029 and NDCG@50 .0454; on unseen cases Recall@50 .0008 against a random line of .0457. 53 to 58 minutes a run on an H100.
- The reference curves rise while the cosine schedule lowers the learning rate and are flat over the last 20,000 to 30,000 steps; after about 79 passes over the training examples validation has not turned down.
- Error analysis of the reference size (seed 0, `results/m2/slices/genret-ed41d308a5-seed0.json`). Of the seen cases missed at K = 50, 49.7% have no listed item with the target's first code, 32.2% share only the first code, 13.4% the first two, and 4.6% the first three, a miss at the collision code. Where no listed item has the target's first code, the model ranks that code 11th to 30th in 41.7% of the cases and lower in 47.8%, while the 50 listed items span a median of 13 first codes: these misses come from the model's ranking, not from the beam's pruning. On seen cases Recall@50 rises with the size of the target's collision group: .119 for targets alone in their group, .142 for groups of 2 to 4, .170 for 5 to 19, .217 for 20 or more.
- Stage a, seed 0 (NDCG@10; Recall@50 and NDCG@50 on seen cases): width 128 .0224, .1492, .0504; width 256 .0217, .1415, .0484, best at step 130,000 and stopped by patience at 180,000 while its training loss kept falling (1.81 to 1.64); the batch probe .0207, .1387, .0466; the reference size's seed 0 .0200, .1393, .0462. The probe ran in 33 minutes against 53 to 58: a step of 1,024 examples costs about twice a step of 256, and the 20 evaluations take the same time.
- Width 128 misses in the same way as the reference size (48.5% of the seen misses at the first code, 4.5% at the collision code); its gains are largest on targets with 5 to 19 training rows (Recall@50 .032 to .051) and on histories of 10 or more items.
- Stage b, seed 0 (NDCG@10; Recall@50 on seen cases): width 128 at depth 4 .0220, .1475; at depth 2 .0215, .1407; at depth 6 .0218, .1429, best at step 30,000 and stopped by patience at 42,500; width 256 with dropout 0.2 .0223, .1472, against .0217 for width 256 with dropout 0.1 in stage a. The four lie within .0008 of each other, and of width 128 with batches of 256 (.0224). The error analysis of width 128 and of width 256 shows stage a's misses unchanged: 48% to 49% of the seen misses at the first code, 4.5% to 4.8% at the collision code.
- The content two-tower (NDCG@10, 3 seeds): M1's objective .0201 ± .0006, the full softmax alone .0191 ± .0002; on unseen cases Recall@50 .0583 and .0558, against a random line of .0457. In its stage b, temperature 0.1 is best (.0209 ± .0005, unseen Recall@50 .0669), then batches of 1,024 (.0204 ± .0008); temperature 0.03, the learning rates 0.0003 and 0.003, and outputs of 256 and of 64 lie between .0193 and .0198. A run takes 45 to 150 seconds on an H100.
- Content stage c (NDCG@10, 3 seeds): temperature 0.15 .0178 ± .0006, 0.2 .0139 ± .0001, 0.1 with batches of 1,024 .0208 ± .0005: temperature 0.1 is a peak. Against temperature 0.05 (seed 0), 0.1 finds more unseen targets (Recall@50 .071 against .051) and fewer with 5 to 19 training rows (.034 against .050).
- The finalists over seeds 0 to 2 (NDCG@10; Recall@50 and NDCG@50 on seen cases): width 128 .0213 ± .0007, .1461 ± .0019, .0489 ± .0010; width 256 with dropout 0.2 .0216 ± .0007, .1444 ± .0031, .0487 ± .0013. Within .0008 of each other, so width 128 is chosen by the rule of 8.8-h. The reference size: .0197 ± .0004, .1365 ± .0029, .0454 ± .0009; SASRec frozen .0214 ± .0001.
- By the target's training rows (Recall@50, seed 0 of each): the content two-tower finds .051 of the unseen targets and .023 of those with 1 to 4 rows, where the decoder finds .001 and .006 and SASRec none; the decoder at width 128 is ahead on targets with 5 to 19 rows (.051 against .050) and 20 or more (.235 against .217; SASRec .233).

**Failed.**
- The first reading of the reference curves took the best step at the end of the schedule as a sign that more steps would help, and proposed 400,000 steps. The curves are flat over the last 20,000 to 30,000 steps; the proposal was dropped (8.8-h).
- The sentence-t5-base files declare float16 (`torch_dtype`), and the installed transformers loads the model so: the first encoding run was stopped, and the encoder is now loaded in float32 explicitly, with the precision written into the vectors' record.
- A timing run on an H100 was started with the seed of a running L4 run of the same configuration, so both would have used one checkpoint file; the H100 run was stopped and started again with another seed, and timing runs use distinct seeds since.
- The decoder sized its collision-code position by the largest collision code of every item, items first seen in the test period included: 55, 81 and 61 codes for seeds 0, 1 and 2, where the validation catalogue needs 33, 63 and 56. Its shape, and through the embedding table every later initial weight, depended on those items, in every generative run of this checkpoint: the reference size, both tuning stages and the finalists. The dependence is one integer per seed and its effect that of another seed, but it is ruled out by 8.3-d. It was found after both rungs were frozen, while the test period was being evaluated; the generative evaluation was stopped before it wrote anything (it had also filled the laptop's 17 GB of memory and 11 GB of swap, decoding 4,096 cases at once). Fixed in `7332f15` and `d54d9dc` (8.8-i), with tests that the model does not change when later items are added.
- The content two-tower normalised its logQ add-one shares over every item of the table, items first seen in the validation and test periods included (about 0.004 nats on every in-batch logit). Its test-period evaluation had been logged; it was voided for this fault. The decision to void it was taken before its numbers were read; they were displayed afterwards, when the log was listed to void it.
- The end token of a history shorter than 20 items had the level embedding of code position 0 instead of its own.
- The first fix sized the collision position by the codes the validation catalogue needs, which still tied the decoder's shape to items first seen in the validation period; it was replaced before any run by a fixed size. Records made before the test period also carried the tokenizer's statistics over every item, the largest collision code among them; they now count the validation catalogue only.
- The text encoder padded each batch to its longest text, and every item was encoded in one call: 147 vectors of the validation catalogue moved, by up to 1.04e-7, when encoded apart from the items of later periods. No semantic ID of the catalogue changed for seeds 0 to 2. The vectors were computed again, each first period apart (`results/m2/embeddings/Video_Games.json`, commit `3ae376e`).
- Validation records took their code digest from the files on disk when the record was written, which can be long after launch. It was found before any record was affected (the files stayed unchanged until stage a's records were written); a launched run now records the digest of the code it was launched with.

**Technical decisions** (`docs/design.md`, 8.8-f and 8.8-h; `configs/m2.toml`).
- Tuning order: width, depth, then dropout, learning rate and weight decay; the codebook stage only if the misses happen at the collision code. The batch probe met its rule (.0207 against at least .0192): later stages use batches of 1,024 with the probe's learning rate, warm-up, steps and evaluations.
- The content two-tower: M1's sizes, learning rate and positions per batch (5,120 examples), an item tower with one hidden layer of 512, the best pass by validation NDCG@10 with a patience of 5. M1's objective is kept over the full softmax alone.

**Test-period evaluations** (logged in `results/m2/heldout_log.jsonl`; Recall@50 and NDCG@50 over all cases):
- content two-tower (rung `two_tower`), final, configuration `e7ff709715` (validation `bad7ade348`, temperature 0.1), seeds 0 to 2, 2026-12-06 at commit `9b24e76`: .0806 ± .0004, .0254 ± .0003. Voided for the logQ fault (8.8-i).

**Technical decisions, after the faults above** (`docs/design.md` 8.8-i).
- The decoder's collision position has a fixed 144 codes, the codebook's size, and one reserved code (`collision_codes = 144`); every item of the validation catalogue must fit, and at test time an item numbered beyond reads as the reserved code in a history and cannot be listed. The content two-tower's logQ shares sum to one over the items with a training row (`logq_items = "trained"`), and its checkpoints keep the digest of their text vectors.
- The test step decodes `eval_chunk` cases at a time and skips a configuration only when it was evaluated in the same role at the same commit.
- Accepted: the collision numbering of 8.8-b numbers the items with a training row and those first seen in the validation period together, so about 3.5% of the training items have a collision code that depends on the validation period's items; numbering the trained items first would tell new items from old (8.3-e).
- Both rungs' tuning is run again with the fixed code, by the same stages and rules; the first tuning's results stay under their own configuration hashes. The two sections frozen on 2026-12-06 return to their starting points until the redo freezes them again.

**Next.** The redo of both rungs' tuning (8.8-i); then freezing, and the test period as the last step: the generative retriever's reference size and final configuration and the content two-tower's final configuration, every seed.

## 2026-12-06 (milestone 2, checkpoint 1: Video_Games data, harness, popularity, co-visitation, SASRec)

**Tried.**
- Downloaded the four pinned Video_Games files (the split files and the metadata at Hugging Face commit `2b6d039`, each checked against its SHA-256) and converted the split files into interaction, item and user tables, with the checks of `docs/design.md` 8.3-a (`scripts/m2_download.py`, `scripts/m2_prepare.py`).
- Built the evaluation harness of 8.3 and the test-period guard of 8.3-i (`gvcr.m2.harness`, `gvcr.m2.heldout`) and checked them against 8.3, line by line, before any number was computed.
- On validation, chosen by NDCG@10: popularity over a window of 30, 90 or 365 days or the whole training period; co-visitation over 64 configurations, then 24 around the best; SASRec at the reference size (RecBole 1.2.1's defaults) with 3 seeds, then four tuning stages on seed 0 (width and dropout; learning rate and weight decay; depth, dropout, width and stronger decay around the best; one step beyond the best) and 4 finalists with 3 seeds. SASRec trained on Modal, one L4 per run. Error analysis on validation (8.3-e) before freezing, then each frozen configuration on the test period, once.

**Found.**
- The split files pass every check of 8.3-a, and the counts equal SpecGR's Table A2: 645,265 training examples, 33,094 validation cases (27.9% with an unseen target), 41,465 test cases (60.3%); 22,976 items have a training row and 24,070 are first seen before the test period, as in SpecGR's configuration files. Every case's history, 719,824 cases over the three periods, equals the last 20 items of the official files' history column (`history_check` in `results/m2/dataset/Video_Games.json`).
- The 20-item cap cuts 7.5% of the training examples and 8.5% and 8.1% of the validation and test cases. Same-timestamp cases: 61 training examples and none in validation or test, below 8.3-g's 1% threshold.
- 2.0% of the validation cases and 16.4% of the test cases hold only history items without a training row; 23.2% and 62.1% hold at least one (8.4-a).
- Item text: 25,611 of 25,612 items have a title and 18,796 a description. Of the 2,636 items without a training row, 720 (27%) have a description, against 79% of the others.
- ASINs were handed out roughly in listing order: an item's ASIN rank and its first interaction have a rank correlation of .95, and 73% of the last tenth of the ASIN order have no training row, none of the first half (`item_order` in `results/m2/dataset/Video_Games.json`); with items numbered by a hash, the correlation is -.007. Numbering items by ASIN would have carried newness into every tie.
- Validation (NDCG@10, Recall@50): popularity, 90 days, .0111 and .0649; co-visitation (window 20, no distance decay, recency decay 0.03, 200 neighbours) .0192 and .0709; SASRec at the reference size .0194 ± .0002 and .1028 ± .0014; SASRec frozen (weight decay 3e-4) .0214 ± .0001 and .1034 ± .0002.
- SASRec tuning: no width or dropout beat the reference size by more than seed noise: dropout 0.2 at widths 64 and 256 came within it (.0197 and .0195 against .0194 ± .0002), and the other three wider variants were .0007 to .0010 lower. Without weight decay, every run at learning rate 1e-3 peaked by epoch 17. Weight decay was the largest effect: 1e-4 to 3e-4 added .0010 to .0020 at every learning rate tried; at weight decay 1e-4, learning rate 3e-4 and three layers added up to .0005 more. The frozen configuration differs from the reference size only in its weight decay. One step beyond the best, learning rate 3e-3 or weight decay 1e-3, fell to .0186 and .0184. Co-visitation's two grid stages ended on a plateau: the best dozen configurations lie within .0002.
- Error analysis on validation (seed 0): weight decay moves SASRec's hits to popular targets. On targets with 20 or more training rows (41% of the cases) Recall@50 rises from .209 to .233; on targets with 1 to 4 rows it falls from .022 to 0, with 5 to 19 rows from .071 to .038. Selection on NDCG@10 over all cases rewards that. Every rung of this checkpoint scores 0 on unseen targets, and the cases whose history holds nothing a rung can read score as popularity (.0263 Recall@50) in all three.
- Test period (Recall@50 and NDCG@50 over all 41,465 cases): popularity .0351 and .0116; co-visitation .0389 and .0149; SASRec at the reference size .0542 ± .0012 and .0174 ± .0001; SASRec frozen .0550 ± .0007 and .0186 ± .0001. Checkpoint 1's floor (.0429 and .0146) is met. The frozen SASRec is 15% above SpecGR's SASRec (.0477 and .0162), and the reference size 14% and 8% above. The differences that could explain it are in the README (Milestone 2); the test period is not broken down further (8.3-i). On seen cases SASRec reaches a Recall@50 of .1385, level with SpecGR's UniSRec (.1386) and 6% below its TIGER (.1472).

**Test-period evaluations** (2026-12-06, at commit `69494fe` unless stated, logged in `results/m2/heldout_log.jsonl`; Recall@50 and NDCG@50 over all cases):
- popularity, final, configuration `752849e5f4`: .0351, .0116.
- co-visitation, final, configuration `d5bd604389`: .0389, .0149; voided for the scoring fault under Failed, and evaluated again at commit `fb557eb`: .0389, .0149 (Recall@50 .038900 before, .038924 after).
- SASRec, reference size (RecBole 1.2.1's defaults), configuration `a9b4095fb8`, seeds 0 to 2: .0542 ± .0012, .0174 ± .0001.
- SASRec, final (weight decay 3e-4), configuration `5184f3e778`, seeds 0 to 2: .0550 ± .0007, .0186 ± .0001.
- Also logged: seven reads of the test period for counts and checks without any prediction (8.3-i, step 1), two of them made while the code was being checked and logged afterwards.

**Failed.**
- The first harness rested on a wrong claim: that numbering items by ASIN says nothing about when an item first occurs (the correlation above). It also ranked a target that a rung leaves out of its list (-inf) after the list, by index, so a list shorter than K could score a hit; cast float64 scores to float32, which made near-ties equal; loaded the test period's rows into every Dataset; let a void record allow the same evaluation again with nothing changed; ignored the category in the test-period log; and passed missing or negative timestamps. All of these were found by reading the code against 8.3 before any number was computed; each is fixed and has a test.
- `results/m2/data/` matched the `.gitignore` pattern `data/`, which ignores a folder of that name at any depth; the counts moved to `results/m2/dataset/`.
- Two co-visitation results were written while code was being committed and were marked dirty; they were run again at a clean commit.
- SASRec's stage c: a Modal container was preempted and restarted with the same input, and could not resume, because its checkpoint was loaded onto the GPU, the CPU random-number state included, which `torch.set_rng_state` refuses. The launcher then stopped the stage's six other runs. Checkpoints now load to the CPU, a run records the epoch it resumed after, and the launcher waits for every run; the seven runs resumed from their checkpoints. Their first 7 to 17 epochs (`resumed_after_epoch` in their result files) ran at commit `cdc45d8`, the rest at `9d7ed78`, the commit their result files name; the two differ only in how a checkpoint is loaded. Since then a checkpoint records which training code trained each stretch of epochs, and an unfinished run is not resumed with other code.
- Co-visitation put items with a positive score ahead of the popularity fill by adding 1.0 to the score. At recency decay 0.03 a score from a history item eleven or more positions back is about 2e-17, below float64's resolution at 1.0, so such items tied and fell to the hash order instead of their score. Found after the test-period evaluation; the fill now lies below zero and the scores are kept as they are. Both grid stages were run again on validation with the fixed scorer: the frozen configuration stays the best (NDCG@10 .019161 before, .019172 after). Its test-period evaluation was voided for the fault and made again at commit `fb557eb`, by the procedure 8.3-i gives for a pipeline fault (8.3-i states it for a missed floor; co-visitation has none): Recall@50 .038900 before, .038924 after; NDCG@50 .014919 and .014920. The fix changed one more thing, which the void record does not name: sums that are equal in exact arithmetic but differ in the last bit used to tie (and the item index decided); now the last bit decides. Neither change moves a reported number at four decimals.

**Technical decisions** (`docs/design.md`, 8.3-f, 8.4-a; `configs/m2.toml`).
- Co-visitation and SASRec fall back on the popularity list when a case's history leaves them nothing to rank by (8.4-a, option b).
- Items are numbered by the SHA-256 of their ASIN; a score of -inf leaves an item out of a list, which is a miss at every K (8.3-f).
- The test period's rows are loaded only with `allow_heldout`. The guard keeps categories apart, allows reference-size evaluations only for SASRec and the generative model on Video_Games, and evaluates a voided configuration again only at another commit.
- Frozen: popularity over the last 90 days; co-visitation with window 20, no distance decay, recency decay 0.03 and 200 neighbours; SASRec with RecBole's defaults and weight decay 3e-4. SASRec's tuning stages vary the reference-size configuration, so they run the same after the freeze.

**Next.** Checkpoint 2 on Video_Games: the choices of 8.7 (text encoder, tokenizer, decoder, beam search, content tower), then the text embeddings, the semantic tokenizer, the decoder with constrained beam search, and the two-tower with a content tower.

## 2026-12-06 (milestone 2: the dataset's split, published numbers, evaluation protocol)

**Tried.** Read how Amazon Reviews 2023's official 5-core timestamp split is made (the benchmark scripts of hyp1231/AmazonReviews2023 at `b18fdf5`, the dataset's site and its Hugging Face repository at `2b6d039`), the published results on that split and the code behind them (SpecGR, arXiv 2410.02939 v2, and Jamesding000/SpecGR at `f0ded88`), and other published comparisons of semantic-ID models with a tuned SASRec. Laid out and decided milestone 2's evaluation protocol and ladder (`docs/design.md`, section 8). No data was downloaded and no code written; every number below is from a source, none from this repository.

**Found.**
- The split. The 5-core filter runs per category over the whole period before the split; each interaction is then assigned by its own timestamp (cut-offs 1628643414042 and 1658002729837 ms); every validation and test row is a case of its own; a row's history spans all periods; interactions with the same timestamp keep raw-file order. Validation and test therefore hold items that never occur in training.
- The dataset has no release number and no licence (the maintainers: "we are not in a position to assign a license to this dataset"). Its metadata is one crawl with a cut-off in September 2023.
- SpecGR on this split, Video_Games (Tables 1, 2 and A2): 41.5K test cases, 60.3% of them with a target unseen in training. Recall@50 / NDCG@50 over all cases: SASRec .0477 / .0162, TIGER .0584 / .0193. TIGER's number comes entirely from the 39.7% of cases with a seen target (.1472 / .0486 there); with its prefix rule for unseen items it finds .0061 / .0011 of the unseen ones.
- SpecGR's TIGER configuration is in its repository (sentence-t5-base; an RQ-VAE with 3 levels of 144 codes for Video_Games and a collision code; a T5 of 4 + 4 layers and width 64; 200,000 steps; 50 unconstrained beams). Its SASRec configuration is not (run in RecBole).
- On Video_Games 2,636 of 25,612 items have no training row and draw 60.3% of the test cases, because the filter saw the whole period: every unseen item of the catalogue goes on to be interacted with. A list of 50 unseen items drawn at random would find 50 / 2,636 = .019 of the unseen test cases, above the published .0061 (TIGER with its prefix rule) and .0118 (UniSRec).
- By the size of the split files, a test row holds about 9 history items on average on Video_Games and about 22 on Home_and_Kitchen (bytes per row; an estimate, not a count).
- Tuned SASRec against TIGER on categories of this dataset, under other splits: SASRec++ is above TIGER on all ten categories of arXiv 2508.14910's Table 11 (up to Automotive, 267,275 items: Recall@10 3.53% against 1.13%), while arXiv 2610.32980's Table 3 has the two level on Beauty_and_Personal_Care (207,649 items; NDCG@10 .0110 against .0104). No result on the official split was found for Home_and_Kitchen (763.6K items).
- Decoding cost in print: a 4.59M-parameter TIGER on one RTX A6000 at 50 beams runs at 320 samples/s end to end, 424 with a KV cache, and 808 for decoding alone (arXiv 2605.12617); on one H100 at 100 beams, 521 users/s against 65,922 users/s for SASRec's exact scoring of 207,649 items (arXiv 2610.32980).

**Failed.**
- A first reading of the literature had two errors, found by checking the summary against the papers: it took Table 3 of arXiv 2610.32980 to cover Books (495,063 items), where that paper has no SASRec, and it missed Table 11 of arXiv 2508.14910, which holds the numbers behind that paper's Figure 3.
- The first draft of the protocol inferred from the average number of interactions per user (8.6 and 9.7) that a history cap of 20 cuts few cases. The file sizes say otherwise for Home_and_Kitchen: rows late in a long sequence are many.
- The first draft put a test-period evaluation before tuning in one place and at the end of a checkpoint in another, and did not say which configuration a floor binds. 8.3-i now gives one order.
- The first draft called results on unseen targets optimistic "for every rung alike". Only the rungs that can rank an unseen item gain, and the random line above shows by how much a rule that merely favours new items would.

**Technical decisions** (`docs/design.md`, 8.3 and 8.4; the rejected options are there).
- The official split files are the split; they are converted and checked, not derived again.
- Cases are the validation and test rows with a non-empty history; a history is the last 20 items. The cap for Home_and_Kitchen is settled once the cut cases are counted.
- Models are fitted on the training period only and tested without a refit; popularity and co-visitation count training rows only.
- Validation cases rank the items first seen before the second cut-off; test cases rank every item.
- A case is seen when its target has a training row. No rung may use whether an item is new, as a feature, a prior or a rule that reserves list positions; every table of unseen cases carries the random line.
- Recall and NDCG at 10 and 50; selection on validation NDCG@10; history items are not removed from predictions.
- Same-timestamp interactions keep the official order and are counted; above 1% of a category's cases, its final table is also reported without them.
- The test period is evaluated for a reference-size configuration fixed in advance and for each rung's frozen final configuration, as a checkpoint's last step. A missed floor leads to a second evaluation only after a pipeline fault is found and fixed.
- The ladder: popularity, co-visitation, SASRec with cross-entropy, a two-tower with a content tower, the semantic-ID generative retriever; no re-ranking rung.
- Cost comparisons with the classical side are measured on the same hardware in the same campaign; milestone 1's recorded latency and throughput are not used for them.
- The repository holds code and metrics only: no data files, item text, embeddings or semantic-ID tables.

**Next.** Video_Games: the download and conversion of the split files, the checks of 8.3-a, the counts against SpecGR's Table A2, the evaluation harness, then popularity, co-visitation and SASRec.

## 2026-12-05 to 2026-12-06 (streaming path: measured runs)

**Tried.** The streaming path's measured runs on one AWS EC2 m7i.2xlarge (8 vCPU Intel Xeon Platinum 8488C, 32 GiB, Ubuntu 24.04; Docker Compose; Flink image `aa819b6f06b5` from the `streaming/` of commit af55521): a parallelism pilot on the smoke sample; the full replay in two parts with parity dumps at the cut and at the end; the recovery test on the first week with the task manager killed; the service's store read on the end state; a scouting run and a latency grid in both configurations; a repeat of the rates near saturation with a longer warm-up and the source's Kafka lag sampled; one round each with the job's vertices sampled, to see where a backlog waits. Commands: `streaming/README.md`, "Measured runs".

**Found.**
- Parallelism (smoke sample, on the host): 10,900 events/s with 4 subtasks, 13,800 with 6, 16,700 with 8.
- Full replay (`results/m1/stream/replay-full-1.jsonl`): 163,955,180 events before the cut at 10,046 events/s and 52,760,916 after it at 10,109, about 1,260 per vCPU, from filled topics.
- Parity (compared on the Apple M4 at commit e960339): exact at the cut (11,096,179 windows) and at the end (12,899,779).
- Recovery (`replay-week1-1.jsonl`, parity at commit 3163be1): the task manager killed 1,500 s after the job started, with 38,083,816 events past the committed offsets (up to one checkpoint interval of them may already have been read); Flink restored checkpoint 25; the job wrote 48,350,388 clicks for the week's 47,780,253; the 5,344,296 windows at the end are exact.
- Store read (one round, serving image of e960339): one MGET per batch 76-103 us at the median and 0.3-1.2 ms at p99 between 2,000 and 6,000 requests/s, no failed read; the end-to-end p50 0.04-0.9 ms above the same windows sent in the request; both saturate near 6,400 requests/s on windows of 33.5 clicks.
- Latency, grid-1 (three rounds, 120 s after 20 s of warm-up): defaults, median 1.8-2.3 s and p99 3.0-4.2 s from 90 to 6,000 events/s, at 9,000/s median 1.8 s and p99 7.1 s; low-latency settings, median 13 ms at 90/s to 36 ms at 3,000/s with p99 at most 211 ms, 131 ms at 4,000/s, behind at 6,000/s and above.
- grid-2 (three rounds, 120 s of warm-up): latency rose with time at all three rates near saturation (defaults at 9,000/s, median 5.2 s; low-latency at 4,000/s, 230 ms; at 6,000/s, 18.3 s), so the job does not keep up there.
- The source's Kafka lag stayed at 0 while the backlog grew, except with the low-latency settings at 6,000/s, where it appeared after 100 s or more. grid-3 (one round each): the keyed window function (its Python update, its state and one store write per click) was busy 100% of the time, the source chain 14-26%; up to 45,494 (defaults, 9,000/s) and 91,630 (low-latency, 6,000/s) clicks waited between them, in the source subtasks' output buffers (one task manager, local channels). The source is backpressured, and Kafka lag builds up, only once those buffers are full, which happened only with the low-latency settings.

**Failed.**
- Two requests to raise the account's vCPU quota from 8 to 16 were refused; the runs used the 8-vCPU m7i.2xlarge instead of the planned c7i.4xlarge.
- grid-1 did not record the consumer lag that the design lists for each latency run. It was added for grid-2, and does not show this job's backlog.
- The first reading of grid-1, that the high latency near saturation came from a slow start after the restore, was wrong: with a 120 s warm-up the latency was higher, not lower. grid-1's 120 s runs were too short to show that the defaults fall behind at 9,000 events/s.
- A rule that a run kept up when its last write came within p99.9 + 1 s of the producer's last event marked saturated runs as kept up, because that time grows with the latency. It was dropped; the figure plots every rate.
- Not separated in grid-1: the first checkpoint after the restore is a full one (NO_CLAIM restore of incremental checkpoints) and comes at a random time within the first 60 s, inside the measured window of some runs; and the completion check reads the store once a second while a job that fell behind drains.
- The service's store read sent a timed-out MGET once more on a new connection, doubling the wait before its 503: outside Windows hiredis 1.5.1 reports a reply timeout as an I/O error with the message of EAGAIN, not as a timeout. Fixed, with a test against a store that never answers.

**Technical decisions.**
- 8 subtasks and 8 partitions for every measured run (rejected: the planned 6, 17% slower in the pilot).
- Latency grid fixed after the scouting run: 90 to 9,000 events/s, 120 s measured after 20 s of warm-up (rejected: the script's 180 s, about 4 hours for the grid).
- The grid samples the source's unread Kafka records every 5 s, and with `FLINK_SAMPLES=1` each vertex's records, busy and backpressured time and buffer use, from Flink's REST API (refreshed every 10 s; busy and backpressured time averaged by Flink over 60 s).
- For this job, a backlog is read from latency that rises with the run's length and from the clicks waiting between the job's vertices, not from the consumer lag, nor from the time between the producer's last event and the job's last write, which grows with the latency either way.
- Each latency run is checked for one writer per partition and exactly the clicks sent, so a restart in the middle of a run cannot pass unnoticed; all 51 runs pass.

**Next.** Open: which part of the keyed window function, the stream's bottleneck, costs most per click (not profiled), and the highest rate each configuration holds (between 6,000 and 9,000 events/s for the defaults, about 4,000 or less for the low-latency settings).

## 2026-12-04 (online path: requests by session)

**Tried.** The C++ service of 6.4 reads a session's window from the online store (`docs/design.md`, 6.5-h): `POST /recommend/session` with the session id and the click that triggered the request; each batch worker reads its batch's sessions from Valkey with one MGET over its own hiredis connection, merges the click and runs the GRU and the search as before.

**Found.**
- On a tiny export, a request by session gives the same list as the same clicks sent in the request: with the store lacking the click, already counting it, counting later clicks, a long session, a repeated item and no stored window (`tests/test_runs.py`, against a Valkey container; Apple M4). A malformed stored value fails only its own request; requests by clicks keep working when the store is down.

**Failed.**
- The first version merged the click by item and time, appending it unless the stored window ended with the same item at the same time. A review found two cases it gets wrong: two clicks in the same millisecond, where the stored window may already hold a later one, and the same item clicked twice in the same millisecond. The request now carries the click's position (the session's click count with it), and the click is appended only when the stored window counts fewer.
- The first version also failed the first request after the store closed the connection (as on a restart), and against a store that does not answer it made every batch with a request by session wait for the full timeout. A closed connection is now reopened and the read sent once more, and after a failed connection a worker fails at once for a second.

**Technical decisions.**
- An unreachable store answers 503, a malformed stored window 500; `GET /stats` reports the store reads (batches, keys, failures, time per read).
- The service checks at startup that the model's window is the streaming job's (51).

**Next.** The measured runs on the AWS host, once the vCPU quota allows a c7i.4xlarge (the account's limit is 8 vCPUs; an increase to 16 is requested).

## 2026-12-04 (streaming path: the job on the laptop, parity and a pilot)

**Tried.** Built the streaming path and ran it on the laptop (Apple M4; Docker with 10 CPUs and 9.7 GB) on the 1% smoke sample: a Flink 2.3.0 image with PyFlink, Kafka 4.4 (KRaft), Valkey 9.2 and a tools container in Docker Compose; the PyFlink job that keeps each session's window in keyed state and writes it to Valkey after every click; an open-loop producer; a driver that replays the events before the cut, stops the job with a savepoint, checks the store, replays the validation week from the savepoint on a fresh topic and checks the store again, optionally killing the task manager in the first part. Then a pilot of throughput and latency, to plan the measured runs. Pilot numbers are from the smoke sample on the laptop and are not results.

**Found.**
- Parity (commit fb488ed; `scripts/stream_data.py compare --smoke`): the store equals the offline windows exactly at the cut (110,948 sessions) and at the end (128,994 sessions), in a plain run and in a run with the task manager killed while 969,477 of 1,642,477 events were still unread, after which Flink restored checkpoint 5.
- Pilot, throughput from a filled topic (events per second from the job's start to its last store write): about 15,000 in process mode with 4 subtasks, about 6,300 in thread mode with 4, about 23,600 in process mode with 8, about 12,400 with the low-latency settings and 4.
- Pilot, latency at a fixed rate from an empty state (60 s per rate, one run each): with the default settings the median was 2.2 s at 1,000 events/s and 1.0 s at 5,000/s; with bundles of 100 records or 5 ms, network buffers flushed every 5 ms and producer `linger.ms` 1, the median was 17 ms and 26 ms, p99 30 ms and 60 ms.
- The producer sends about 300,000 events/s into an empty topic.

**Failed.**
- PyFlink 2.3.0's thread mode failed three times on code that process mode runs: a `process_element` that returns None, `get_index_of_this_subtask` (not available to Python functions there), and reading an empty byte-array state (`tuple(None)` in its converter). Thread mode then ran, slower than process mode: the four subtasks' Python functions share one interpreter lock inside the task manager.
- After the first recovery test the job restarted in a loop: a statistics timer saved in the checkpoint fired in the new writer before it had written anything, and the job passed None to Valkey. The restarts ended with the task manager process crashing. Timers before the first click now write nothing.
- A driver that judged completion by scanning the store would have loaded Valkey during the throughput run and could be fooled by keys that SCAN returns twice; it now waits for the job's consumer group to commit every offset, and the dump and statistics skip repeated keys.
- The first latency pilot with the low-latency settings never started: zsh does not split an unquoted variable into words, so the settings reached the job as one argument.
- On the laptop's bash 3.2 an empty array is an unbound variable under `set -u`.

**Technical decisions.**
- Process mode for every run; the window kept in state as pickled bytes; latency statistics keyed by a random writer id.
- Kafka's image runs JDK 25.0.4.1, in the range of CVE-2026-114938: Kafka starts with `-XX:-UseBASE64Intrinsics`. The Flink image has JDK 17.0.21.1, which is fixed.

**Next.** The measured runs on the AWS host: the full replay in two parts with parity, the recovery test, and the latency grid in both configurations; then the service's read path.

## 2026-12-04 (streaming path: design, offline replay files and windows)

**Tried.** Laid out and decided the checkpoint 5 design (`docs/design.md`, 6.5). Built the offline side of the streaming path: the training events in replay order, split at the local validation cut; their sizes; the windows the online store must hold at the cut and after the full replay; and the per-session window that the Flink job will keep, with its store encoding. The PyFlink job gets its own environment (`streaming/`).

**Found.**
- Replay files (Apple M4, commit 35c4902; `results/m1/stream/replay.json`): 163,955,180 events before the cut and 52,760,916 from it, 216,716,096 in all. No session goes back in time in file order (2,668,780 neighbouring events share a timestamp), so the (time, session, position) order keeps every session's order.
- Sizes: 89.6 events/s on average over 28 days, 224/s in the busiest minute, 549 in the busiest second; 12,899,779 sessions, 2.15 days long at the median; 23.0% of clicks come after their session's first 51; the windows after the full replay hold 150,028,885 clicks; the median gap between a session's consecutive clicks is 59.9 s, and 0.28% of gaps are at most 1 s. Sessions with an event in the last 30 minutes, sampled at four hours of the day: 39,450 at the median, 2,462 to 81,788.
- Expected windows: 11,096,179 sessions at the cut, 12,899,779 after the full replay (`data/stream/expected-{cut,end}.json` record them).
- The offline windows equal a fold of the window update over the replay order on random data, with cuts and equal timestamps (`tests/test_stream_data.py`).

**Failed.**
- The first full run of the size statistics stalled for over 40 minutes with no CPU use: polars' streaming engine waited forever inside a window expression (`diff().over("session")`) while the laptop was swapping (4.7 GB of swap). The gaps are now computed with a shift and a same-session mask, and the live-session counts read the written replay files afterwards; the run takes under two minutes with a peak of 6.6 GB.
- PyFlink 2.3.0 pins pandas<2.3, pyarrow<21 and Apache Beam 2.54-2.61, which the main environment does not meet; Beam has no macOS arm64 wheels, so on the laptop it builds from source, which needs setuptools below 81 as an extra build dependency.

**Technical decisions.**
- Store value: int64 last-click time, int32 click count, then up to 51 int32 item ids, little-endian, every field aligned to its size; a decoded value must hold min(count, 51) ids.
- The parity comparison counts nulls, duplicated sessions and differing heights as differences.

**Next.** Kafka, Valkey and the PyFlink job on the laptop with the 1% sample; a pilot of the job's throughput.

## 2026-12-04 (two-tower: the new frozen configuration and the results built on it)

**Tried.** The configuration of the previous entry, with a session's own targets left out of its in-batch negatives, became the frozen two-tower configuration (`docs/design.md`, 6.1-f, adopted). Computed again from its models: the feature-delay study (validation, seeds 0-2, scored from the trained checkpoints), the HNSW comparison (seed 0), the GBDT with two-tower candidates on validation, a four-week seed-0 model with the GBDT's Kaggle file and one late submission, the serving export with its parity check, and the load-test campaign (on a new c7i.2xlarge: the earlier host had been terminated). The test week is not scored again.

**Found.**
- Delay study (validation, seeds 0-2, Modal L40S; launched at commit 2fda287 with the setting given by `--set`, which gives the keys the configuration file gives now; `results/m1/valid/two_tower-f5650a3345-seed*.json`): Recall@20 0.4720 with no delay, 0.4710 at 1 s, 0.4698 at 5 s, 0.4231 at 30 s (-0.0489, -10%), 0.3673 at 60 s (-0.1048, -22%), 0.2083 at 300 s, 0.1071 at 1800 s. The model frozen on 2026-12-02 lost 0.0455 (11%) and 0.0919 (23%) at 30 and 60 s: this model loses more in absolute terms and a little less relative to its own recall.
- MRR at 5 s is higher than with no delay, in each of the three seeds (mean 0.2342 against 0.2323), while recall falls; the model frozen on 2026-12-02 does not show this. Not analysed.
- HNSW (the 4.6 sample, seed-0 model, Apple M4, commit ac0f454; `ann-713af398c2.json`): exact recall 0.4798, equal to the breakdown's for the same model; at ef 64, the serving setting, 0.4607 with overlap 0.967; at ef 256, 0.4651. The index loses 0.019 here against 0.010 for the model frozen on 2026-12-02 (overlap 0.975). Not analysed.
- GBDT on validation with 20 two-tower candidates per session (Modal; commit c57ed73; `gbdt-087b1fcd9e.json`): 0.5833, against 0.5809 with the model frozen on 2026-12-02 and 0.5770 without two-tower candidates; candidate recall 0.6337 against 0.6317 and 0.6244. The two-tower source adds 0.0062 instead of 0.0038 (from the unrounded scores).
- Four-week seed-0 model (Modal L40S, commit 2fda287, 12,899,779 sessions, 6,592 s; `results/m1/train/two_tower-train-full_train-f451f6b02e-seed0.json`): final training loss 3.403.
- Kaggle late submission 4 (2026-12-04, file from commit ac0f454, config 087b1fcd9e: the GBDT re-ranker with up to 20 two-tower candidates per session from the model frozen on 2026-12-04, the ranker trained on validation candidates with the validation model's lists, test candidates with the four-week model's lists; the submission, ref 59338119, logged in `results/m1/heldout_log.jsonl`; the scores read from Kaggle's list of submissions with `scripts/submit_kaggle.py --scores`): **public 0.59506, private 0.59417**, against 0.59190 private for submission 3 with the model frozen on 2026-12-02. As a post-competition late submission reproducing published methods plus this retriever, this lies between that year's scores at rank 50 (0.590) and rank 1 (0.605).
- Serving export and parity (2,000 validation sessions; `parity_check` output, not stored in a result file): largest difference from the PyTorch session vectors 3.3e-7 to 3.7e-7 across the three configurations on the c7i (-march=native) and 3.7e-7 on the M4; HNSW lists identical to the offline ones in 100% of sessions on both; overlap with exact search 0.959 (0.972 for the model frozen on 2026-12-02).
- Load test (protocol of `docs/design.md` 6.4-g, unchanged: builds `bbab2e4` baseline and `db55b61` optimised, built natively on the host; the same request files and options; a new c7i.2xlarge in us-east-2, Xeon Platinum 8488C; three interleaved rounds, 06:19 to 08:11 UTC on 2026-12-04; `results/m1/serving/`, README tables). No run had listen-queue overflows, errors or wrk2 threads out of step.
  - Click workload (main): capacity at 10 ms 3,000/s baseline, at least 9,000/s optimised (the top of the grid; at least 3.0×). At 5,000/s, the highest rate the baseline sustains, median p99 24.5 ms against 4.7 ms. Checkpoint 4's target is met by both rules. Without the row-by-row products the optimised build reaches 8,000/s; at 9,000/s its p99 is 31.3 ms against 8.6, so they stay.
  - Session workload (comparison): capacity 9,000/s against at least 12,000/s (the top of the grid). At the comparison rate fixed before, 9,000/s, p99 9.3 ms against 4.9 (0.53), which misses the p99 rule's 0.5; the capacity rule cannot be decided on this grid (doubling would need 18,000/s). In this campaign the baseline sustains 10,000/s, where p99 is 26.3 ms against 5.4; that rate was not fixed before and is not used for the check.
  - The baseline saturates higher than in the campaign of 2026-12-03: about 5,400/s against 5,070/s on the click workload, about 10,400/s against 9,400/s on the session workload. The two campaigns differ in the model and in the instance (same type and CPU model, the same server binaries), and the two are not separated. HNSW search for this model is also faster on the M4 (about 49,600 against 36,800 batch queries/s at ef 64). Not profiled.

**Failed.**
- A GBDT validation run was started while the configuration code was being edited, so it would have recorded an uncommitted tree; it was stopped after about a minute and run again at the commit (c57ed73).

**Technical decisions.**
- The switch takes true or false, and false is removed when a configuration is loaded, so the configuration frozen on 2026-12-02, the ablation and the GBDT run and four-week models built on it keep their keys (`docs/design.md`, 6.1-f, adopted).
- The test-week command refuses once the rung has a test-week result: 0.4103 stays, for the configuration frozen on 2026-12-02 (4.5).
- The load-test results of the model frozen on 2026-12-02 moved to `results/m1/serving/model-53fd3d19fc/`; the README tables show the campaign of the model frozen on 2026-12-04.
- The GBDT and HNSW tables carry `reject_session`, so rows of the two models can be told apart.

**Next.** Checkpoint 5: replay the sessions into Kafka, Flink session features, the service reading session state.

## 2026-12-03 (two-tower: a session's own targets left out of its in-batch negatives)

**Tried.** One change to the two-tower objective, for the first of the two candidate causes named in the previous entry (`docs/design.md`, 6.1-e and 6.1-f, option B): a position no longer takes as an in-batch negative an item that reached the batch only through its own session's targets. Setting `two_tower.reject_session_targets`, off by default; the frozen configuration's names and hashes are unchanged and a test pins them. Trained the frozen configuration (6.1-d) with the setting on, on the validation training weeks: seed 0 first, then seeds 1 and 2 because seed 0 passed the threshold set before the run (0.4029). Scored at delay 0 on the validation week, and the breakdown of 4.6 on each seed.

**Found.**
- Click-only protocol, validation week, Recall@20 (Modal L40S; commit fa1fb62; `results/m1/valid/two_tower-edfd70ab10-seed*.json`; README, two-tower table): 0.4720 ± 0.0006 over seeds 0-2 (0.4713-0.4725), against 0.4008 ± 0.0012 for the frozen configuration; MRR 0.2323 against 0.1689. Seed 0 alone: 0.4721 against 0.4005.
- Training time unchanged: 5,298 s for seed 0, against 5,271 s for the same settings without the switch (`two_tower-59edd59f1a-seed0.json`).
- Breakdown (the 4.6 sample: 20,000 validation sessions, 123,744 targets, sample seed 0, exact search on the CPU of an Apple M4; commit fa1fb62; `click_slices-acc2428476-seed*.json`; README, "Where the recall is lost"), mean over seeds 0-2 against the frozen configuration's:
  - repeat targets 0.8636 ± 0.0020 against 0.6943 (the click just before 0.9652 against 0.7695, an earlier one 0.7821 against 0.6340), which closes 56% of the gap to the history list's 0.9952;
  - new items 0.2878 ± 0.0006 against 0.2644;
  - all targets 0.4797 ± 0.0005 against 0.4077.
  Of that gain over all targets on the sample (0.0720), 0.0564 comes from repeat targets and 0.0156 from new items (each kind's share of the targets times its change in recall).
- Recall on new items rose too, at every context length (by 0.019-0.027). The expectation written into 6.1-f before the run, that it might fall, did not hold.
- Recall on repeat targets still falls with the length of the context, less steeply: 0.980 with one context click, 0.728 with 21 or more (frozen: 0.930 and 0.557; `by_context_clicks` in the result files, mean of the three seeds). Removing the first of the two candidate causes named in the previous entry closes 56% of the gap on repeat targets; the rest is not explained, and the second candidate (one query vector per position) is untested.
- The model alone now scores about what the frozen configuration reached with the history list in front of it (0.4797 against 0.4809 on the sample); with the history list in front of the new model, 0.4968. The history list still finds 0.9952 of the repeat targets.
- The sample overestimates the whole validation week by about the same amount for both models: 0.4797 against 0.4720 with the setting on, 0.4077 against 0.4008 without.
- The new setting has no test-week number (`docs/design.md`, 4.5), so it is not compared with the organizers' published test-week numbers.

**Failed.**
- The first launch of seeds 1 and 2 stopped after about five minutes (step 3,000 of the first epoch): the machine that launched them lost its network connection for about two minutes (DNS lookups failed; the client's heartbeats to the app failed for those two minutes), and Modal stopped the app ("Stopping app - local client disconnected" in the app's log). `wait_for` retries a dropped connection while it polls; that does not keep the app running. Relaunched; both seeds resumed from their state at step 2,000 (saved every 2,000 steps). Their `seconds_train` (5,060 and 5,036 s) covers only the resumed part. `tests/test_two_tower.py::test_resumed_training_equals_uninterrupted` checks on the CPU that a resumed run ends with the same weights and losses as an uninterrupted one; it ran with the setting off only, and now runs with it on too.
- A local copy of the seed 1 checkpoint was damaged. It came from a copy from the volume (`modal volume get`) that stalled while the connection was failing and never exited; the file had its full size and no unwritten blocks, but loading it stopped with "invalid header or archive is corrupted". A second copy differed from it from byte 5,554,678 on. The copies used for the breakdown (seeds 0-2) each pass a CRC-32 check of every member of the archive (Python's `zipfile.testzip`), which the damaged copy fails. No result was written from the damaged copy.

**Technical decisions.**
- For now the frozen configuration (6.1-d) stays as it is; the setting is not part of it, and the results that use the frozen models (feature-delay study, HNSW comparison, GBDT candidate source, serving export, test week) stay as they are.
- The test week is not scored for the new setting (4.5).

**Next.** Checkpoint 5: replay the sessions into Kafka, Flink session features, the service reading session state. Open: whether the setting becomes part of the frozen configuration; that would change the models behind the feature-delay study, the HNSW comparison, the GBDT candidate source and the serving export.

## 2026-12-03 (where the two-tower loses click recall)

**Tried.** An error analysis of the frozen two-tower configuration on the click protocol: Recall@20 by kind of target (the click just before it, an earlier click of its context, a new item), next to two reference lists built from the session alone (`docs/design.md`, 4.6; `gvcr.click_slices`). Read the reference repository's training configurations and negative sampling (otto-de/TRON at `8fb625f`), which had been read for the evaluation protocol only. Ran the breakdown on the frozen configuration's three validation models and on two models of the ablation (seed 0, 8,192 uniform negatives, without and with logQ).

**Found.**
- Breakdown (20,000 sampled validation sessions, 123,744 targets, sample seed 0, exact search on the CPU of an Apple M4; commit 1116021; `results/m1/valid/click_slices-6fc903d320-seed*.json`; README, "Where the recall is lost"). A third of the targets (33.3%) are items already among the context clicks: 14.8% the click just before, 18.5% an earlier one. On them the frozen configuration finds 0.6943 ± 0.0036 over seeds 0-2 (0.7695 on the click just before, 0.6340 on earlier ones), where the list of the context's distinct items, most recent first, finds 0.9952. On new items the model finds 0.2644 ± 0.0009.
- The model's recall on those repeat targets falls with the length of the context: 0.930 with one context click, 0.796 with two, 0.725 with 3-5, 0.683 with 6-10, 0.617 with 11-20, 0.557 with 21 or more (mean of the three seeds; `by_context_clicks` in the result files).
- The context's items first and the model's predictions after them reach 0.4809 on the sample, against 0.4077 for the model alone. That is a rule in front of the model, not a model's Recall@20: it is not comparable with the published single-model numbers and is not a rung of the ladder.
- logQ moves a few points of recall from repeat targets to new ones and is not the main cause: with 8,192 uniform negatives and seed 0, the model without logQ finds 0.7119 of the repeat targets and 0.2409 of the new ones, the model with logQ 0.6791 and 0.2624 (`click_slices-342a0a50b8-seed0.json`, `click_slices-80871d72d4-seed0.json`). Both stay far below the history list on repeat targets.
- The sample's own error is larger than the spread between seeds: the three seeds average 0.4077 on the sample and 0.4008 over the whole validation week. The seed-0 model's recall on the sample, 0.4075, equals the HNSW comparison's exact recall on the same sample.
- The reference repository's GRU4Rec configuration for OTTO (`configs/standard/gru4rec_otto.json`; taking it as the one behind 0.443 is an inference, the repository does not map configurations to table rows): one layer, hidden size 100, one epoch in file order, session-parallel batches of 32 clicks, Adagrad at 0.2, BPR-max over 2,048 uniform negatives and the other 31 clicks of the step, dot-product scores with an item bias, sessions cut to their last 201 clicks. A smaller model than the one here and one pass over the data, in far more update steps.
- The reference code takes a position's in-batch negatives from the other sessions of the batch only (`reject_in_batch_items: true` in all twelve of its OTTO configurations). Here every distinct target of a batch is a candidate for every position, the other targets of the position's own session included, and logQ weights those up. All four ablation variants share this (`docs/design.md`, 6.1-e).

**Failed, then corrected.**
- The account of the gap to 0.443 given on 2026-12-02 (GRU4Rec+'s evaluation on the last 201 clicks instead of 51) had not been measured. `docs/design.md` 6.1-a now says so and lists how the two recipes differ.
- `docs/design.md` 6.2 gave about 10,000 target positions per batch. A batch of 512 sessions holds about 5,200 on average (107.7 million targets over 10.56 million sessions of the validation training weeks; counted with a one-off script). The estimate of the logQ over-subtraction in 6.1-e had used the same figure: at the real batch size fewer than a hundred items have P·p_i above 1 and the largest over-subtraction is about 1.2 nat, not a few hundred items and 1.8 nat.
- Not established: why the model misses repeat targets. Two candidates, neither tested: a session's own targets serving as negatives, and the limit of one query vector per position. Testing the first needs a training run.
- Found in review of the breakdown, fixed before the runs: the row order of a join was not defined; a four-week model, trained on the validation week too, could have been scored as a validation model and is now refused by its name (`run_ann_valid` has the same gap, unchanged); the hint for a missing checkpoint named a file that runs made before a7bb094 are not stored under.

**Technical decisions.**
- The breakdown is scored on a seeded sample on the local CPU, for every seed of a configuration (`docs/design.md`, 4.6-a). It is a separate command (`scripts/run_click_slices.py`), not part of the validation job on the GPU.
- The two-tower rung's test-week number stays 0.4103 (`docs/design.md`, 4.5).

**Next.** Checkpoint 5: replay the sessions into Kafka, Flink session features, the service reading session state.

## 2026-12-02 to 2026-12-03 (C++ online retrieval path, load test, profiled optimisation)

**Tried.** The C++ online path of checkpoint 4 (`docs/design.md`, 6.4): the frozen two-tower model exported to raw float32 arrays and its HNSW index (seed-0 model of the validation training weeks); a service (`serving/`: cpp-httplib, Eigen, hnswlib) that batches requests, runs the GRU over each batch and searches the index per request; a parity check against the PyTorch model; a Docker image; a wrk2 load test on an AWS EC2 c7i.2xlarge (Intel Xeon Platinum 8488C, 4 cores, 8 threads; server pinned to 3 cores, wrk2 to the fourth); `perf` profiles; one profiled optimisation.

**Found.**
- Parity (2,000 validation sessions, full export): largest difference from the PyTorch session vectors 3.3e-7 to 4.5e-7 across builds (Apple M4; the c7i with -march=native), HNSW lists identical to the offline ones in 100% (M4) and 99.95% (c7i: one list in a different order, the same items) of sessions; overlap with exact search 0.972 at ef 64.
- Profile at saturation (first baseline, one request per session): HNSW search about 54% of server CPU, the GRU about 32%, of which Eigen packing the weight matrices 20% and the arithmetic 8%; HTTP, JSON and kernel about 10%. Every GRU step with two or more sessions still running packed both weight matrices again (a one-row product runs without packing), and a batch takes as many steps as its longest session. Larger batches did not help (64 connections give about 10 requests per worker).
- After the change (input half of the gates for all clicks of a batch in one product; row-by-row state products below 8 running sessions): packing about 2% of server CPU (about 6% without the row-by-row products), the GRU about 12%, HNSW about 67%.
- Load-test workload: one request per session (the competition's cut) carries 3.8 clicks on average (median 2, 90th percentile 8); one request after every click, as live traffic arrives, carries 11.9 (median 6, 90th percentile 35, 5.7% at the 51-click window).
- Load-test comparison (protocol of `docs/design.md` 6.4-g, patched wrk2; c7i.2xlarge, Xeon Platinum 8488C, us-east-2; builds `bbab2e4` baseline, `db55b61` optimised; model `two_tower-train-53fd3d19fc-seed0`; three interleaved rounds, 60 s per rate, 15:46 to 17:38 UTC on 2026-12-03; `results/m1/serving/`, moved on 2026-12-04 to `results/m1/serving/model-53fd3d19fc/`). No run had listen-queue overflows, errors or wrk2 threads out of step.
  - Click workload (main): capacity at 10 ms p99 3,000/s baseline, 8,000/s optimised (2.67×), 7,000/s optimised without the row-by-row products. At 5,000/s, the highest rate the baseline sustains, median p99 91.1 ms (range 86.6-104.8) against 5.0 ms (4.9-5.0). The baseline saturates near 5,070/s; the optimised build sustains 9,000/s but with p99 39 ms. Checkpoint 4's target is met by both rules (capacity ×2.67; p99 ×0.05).
  - Row-by-row state products: kept. At 7,000/s p99 6.7 ms against 9.0 without them, at 8,000/s 8.3 against 21.1; the ranges do not overlap.
  - Session workload (comparison): capacity 8,000/s against 11,000/s (1.38×); p99 at 9,000/s 21.1 ms (20.7-25.7) against 5.4 ms. The baseline saturates near 9,400/s.
  - Close to saturation the same rate gives different p99s from one campaign to the next: the baseline's p99 at 9,000/s on the session workload was 12.7-16.5 ms in the first campaign (no run out of step there) and 20.7-25.7 ms in the second, at 96% of its saturation rate. Rates well below saturation repeat within a few percent.

**Failed, then fixed.**
- 64 wrk2 connections against 6 HTTP threads: cpp-httplib keeps a pool thread on one keep-alive connection, so most connections timed out. run.sh now gives the server one HTTP thread per connection.
- Nagle's algorithm with a delayed-ACK client: cpp-httplib writes a response in more than one send() and leaves Nagle on, so every request waited about 40 ms; each connection managed about 24 requests per second (32 connections: 773/s, 64: 1,533/s, 128: 2,763/s, whatever the number of batch workers). TCP_NODELAY doubled one worker's throughput to about 3,030/s.
- Batch workers exited one by one: idle workers woken for the same requests each waited for the oldest one's deadline; the first took them all and the others received an empty batch, which meant shutdown. With 6 workers configured, perf showed one thread doing all the work. Fixed (take_batch waits again unless stopping); the regression test failed on the old code (3 of 4 workers gone). With the fix, 3 workers reached about 8,900/s and 6 about 9,550/s.
- One-second latencies in some runs (8,000/s: p99 725 and 735 ms in two of six runs, about 9 ms in the others; 2,000/s once): cpp-httplib's listen queue of 5 overflowed when wrk2 opened its 64 connections at once and when they reconnected (the library closed every connection after 100 requests), and the dropped handshakes were retried a second later. The kernel logged `Possible SYN flooding on port 8080` at the start of both slow 8,000/s runs and counted 432 listen-queue overflows. Fixed in serve: a listen queue of 1,024 and connections kept open; run.sh records the TCP counters per rate. None since.
- Found in review: aids were not checked for integer type (1.5 answered as 1) and INT64_MAX overflowed past the range check; no limit on the body size; a max batch or worker count of 0 hung the service; misspelt options were ignored; cpp-httplib's SO_REUSEPORT let a second server share the port; parity_check passed over NaN; the result files named the summarising laptop's commit (and `dirty` does not look at serving/), and nothing recorded the build. All fixed and tested; images are built from `git archive <commit>` and record it.
- The first load tests (single runs, one request per session, before the fixes above) are superseded by the protocol of `docs/design.md` 6.4-g.
- The first campaign under that protocol (2026-12-03, all 15 runs, no listen-queue overflow, no error; `results/m1/serving/wrk2-unpatched/`) was measured with a load generator that was itself at fault. In 15 of its 84 runs below saturation, in all three builds, wrk2 sent about 0.46 s (0.44-0.47 s) of the offered rate less than in clean runs at the same rate (99.1-99.2% achieved), and the p99 rose to 1.5-2.7 times that of the clean rounds (1.3-1.4 times for opt-g1 at 8,000/s; close to the baseline's saturation, at 5,000/s, it was lower instead). Cause, from wrk2's source at the pinned commit: its event loop, asked to wait for a timer that was already overdue, waited one second less the time overdue (modulo a second) instead of not at all (`src/ae.c`, `aeProcessEvents`). At a thread's start no socket can wake it, so all 32 connections of that thread started about a second late, together; wrk2 never sends the missed part of the schedule (predicted: about 0.92 s for each late connection, 0.461 s of the rate averaged over the run), and the connections then sent in lockstep for the rest of the run, raising that thread's latency throughout. Each affected run, and no other, had the two threads' calibration means 1.53 to 3.44 times apart (clean runs at most 1.24); the report's flag at 1.5 was set after seeing them. The same cause explains the scouting run's 97.9% of 8,000/s over 22 s, which 6.4-g had put down to a start-up stall that leaves the percentiles alone. Under the pre-registered rules that campaign gave a click capacity at 10 ms of 2,000/s for the baseline and 8,000/s optimised (4.0×); with the affected runs left out, 3,000 and 8,000/s (2.67×). It is not reported. Fixed: wrk2 is built with a patch that waits for the signed time left (`serving/loadtest/wrk2-ae-timeout.patch`), and the result files record each thread's calibration mean, from which the report flags runs out of step. Check on the same host, 15 runs of 15 s at 4,000/s each (`results/m1/serving/wrk2-check/`): unpatched, one run out of step (calibration 2.2 and 5.7 ms, 96.55% achieved, p99 10.8 ms against about 4.3 ms); patched, none (calibration within 5%, 99.68 to 99.69% achieved). The full campaign was then run again with the patched wrk2 (below): none of its 84 runs below saturation was flagged or fell short beyond 0.29 s, which at the first campaign's rate (18% of runs) would happen by chance with probability below 1e-7.
- A login on the load-test host during the first campaign coincided with one of its runs (session workload, baseline, round 1, 9,000/s: p99 16.5 ms against 13.8 and 12.7 in the other rounds). The rerun was left alone until it had finished.

**Technical decisions.**
- The profiled optimisation: the GRU without per-step packing (`docs/design.md`, 6.4-f).
- The comparison protocol, fixed before the measurements (6.4-g): baseline branch `serving-baseline` (the first GRU with the final front end and harness); one request per click as the main workload; three interleaved rounds; capacity at 10 ms p99 and the target checks as generated in the README.

**Next.** Checkpoint 5: replay the sessions into Kafka, Flink session features, the service reading session state. Its load tests use the patched wrk2.

## 2026-12-02 (two-tower: frozen configuration, HNSW, candidate source, test week)

**Tried.** Froze the two-tower configuration at the full variant with 32,768 uniform negatives (`docs/design.md`, 6.1-d) and scored it on validation at seeds 0-2 and every feature delay. Built an HNSW index over its item vectors and compared it with exact search. Added the two-tower model as a candidate source for the GBDT. Trained the frozen configuration on all four training weeks for the test-week evaluation and the Kaggle candidates.

**Found.**
- HNSW (hnswlib 0.8.0, M 32, ef_construction 200; seed-0 validation model; 20,000 sampled validation sessions, 123,744 targets; Apple M4, 10 cores; commit e0d8f0e; `results/m1/valid/ann-b8e696ea6d.json`): build 214 s, index file 1.46 GB. Overlap with the exact top 20 rises from 0.920 at ef_search 16 to 0.985 at 256, and click Recall@20 from 0.3901 to 0.3989 against 0.4075 exact. Single-query p50 / p99 on one thread: 53 / 159 µs at ef 16, 345 / 820 µs at ef 256. Unexplained: overlap levels off near 0.985 between ef 128 and 256, where HNSW usually passes 0.99; not investigated yet (graph parameters, the inner-product space, or near-ties).
- GBDT with the two-tower source (up to 20 items per session from the seed-0 validation model, after the 80 regular candidates; validation, out of fold; commit be9e0c0; `results/m1/valid/gbdt-e2e9fd0d6a.json`): Recall@20 score 0.5809 against 0.5770 without (clicks +0.0107, carts +0.0051, orders +0.0020); candidate recall 0.6317 against 0.6244. The two-tower cosine is the 4th of 33 features by gain for clicks, 5th for carts, 12th for orders. Not separated: how much of the gain comes from the two-tower items rather than from having up to 100 candidates instead of 80.
- fp16 scoring check (a lead from a one-off script, not a reported result): on the HNSW comparison's sample, scoring in fp16 as on the GPU gives Recall@20 0.40751 against 0.40752 in fp32, with 99.8% of the top-20 items shared. The fp32 value equals the HNSW run's exact search, computed by a different code path. fp16 stays for every evaluation (`docs/design.md`, 6.3).
- The seed-0 validation model scored again at every delay gives 0.4005 at delay 0, as in its first scoring at commit 782f611 (same checkpoint, reused through its training key).

**Failed, then fixed.**
- The launcher merged a variant's settings over `--set`, so `--set two_tower.n_uniform=32768` with the full variant would have been replaced by 8,192 without notice. `--set` now wins (782f611); configurations without such a `--set` keep their hash.
- Checkpoints were keyed by the whole configuration, including the delays to score, so scoring at more delays would have retrained. They are now keyed by the settings that affect training (a7bb094); the seed-0 checkpoint was copied on the volume to its new name.
- Adding two-tower candidates changed the co-visitation ratio features of the regular candidates (a session's maximum weight could come from an added item). The ratios are now taken over the regular candidates only, so those candidates and their features are unchanged by the source (tested).
- The local copy of the seed-0 checkpoint was corrupt: the download was stopped right after the file reached full size. Downloaded again; it loads.
- The held-out guard test flagged any mention of `test_full`, including calls to the guarded reader. It now flags direct access to the test-week path only.
- The test-week evaluation accepted `--set` overrides, so a configuration other than the frozen one could have been scored on the test week. It now refuses overrides of `two_tower` and `eval` (fe79e13).

**Technical decisions.**
- Frozen two-tower configuration: full variant, 32,768 uniform negatives, 3 epochs, temperature 0.05 (`docs/design.md`, 6.1-d).
- Two-tower candidates for the GBDT come after the regular cut and carry the two-tower rank and cosine as features for every candidate.
- The test week was copied to the Modal volume once, for the one test-week evaluation of the frozen configuration (logged in `results/m1/heldout_log.jsonl`): exact top 20 over the full catalogue for about 10 million targets needs a GPU.

- **Test-week evaluation** (the one evaluation under `docs/design.md` 4.5; 2026-12-02; launched at commit 0848858; frozen configuration, test config 0c5ff32657; four-week models `two_tower-train-full_train-2540ec4763-seed{0,1,2}`, final training losses 4.311 / 4.314 / 4.311; `results/m1/test/two_tower-0c5ff32657.json`): organizers' click-only protocol over the full test week, 1,671,803 sessions, 9,995,066 targets, exact top 20 on an L40S. Recall@20 **0.4103 ± 0.0007** (seeds 0.4103, 0.4110, 0.4096), MRR 0.1716. Below the checkpoint's 0.44 target and GRU4Rec+ (0.443, scored on the last 201 clicks rather than 51), TRON (0.472); above SASRec (0.307).
- Delay study (validation, frozen configuration, seeds 0-2, millisecond times; commit ecbf2c0; `results/m1/valid/two_tower-bd89483d8b-seed*.json`): Recall@20 0.4008 at no delay; 0.4001 at 1 s, 0.3979 at 5 s, 0.3553 at 30 s (-11%), 0.3089 at 60 s (-23%), 0.1778 at 300 s, 0.0926 at 1800 s. Targets with no click visible: 4% at 30 s, 9% at 60 s, 30% at 300 s, 58% at 1800 s, so most of the loss up to a minute comes from stale context rather than from no context.
- Kaggle late submission 3 (2026-12-02, file from commit 0848858, config e2e9fd0d6a: the GBDT re-ranker with up to 20 two-tower candidates per session, ranker trained on validation candidates with the validation model's lists, test candidates with the four-week model's lists): **public 0.59254, private 0.59190**, against 0.58804 private without the two-tower source. As a post-competition late submission reproducing published methods plus this retriever, this is above that year's score at rank 50 (0.590).
- The two-tower cosines of the four-week model on Kaggle sessions sit about 0.008 below those of the validation model on validation sessions at every quantile and rank (median 0.463 against 0.471, interquartile range about 0.08), so the cosine is kept as a ranker feature across the two.

**Failed, then fixed (review).** A fresh review of the checkpoint's code found:
- The delay study compared click times rounded to whole seconds, so a delay of N seconds meant N-1 to N+1. Times are now kept in milliseconds and the study was re-scored (ecbf2c0). The seconds-rounded seed-0 run changed by at most 0.0009 (5 s: 0.3980 -> 0.3976).
- Other findings are named as known limits in `docs/design.md` 6.1-e (logQ inclusion probability, the never-fitted empty-session vector, checkpoint keys without code versions) or were provenance gaps, now recorded (top lists and checkpoints behind GBDT runs, code and data digests).

**Next.** Checkpoint 4: the C++ online retrieval path; the unexplained HNSW overlap plateau at about 0.985 belongs there.

## 2026-12-01 (two-tower ablation)

**Tried.** The two-tower retriever (`docs/design.md`, sections 6.1-6.2): one-layer GRU session tower, item-id embeddings, cosine over temperature 0.05, trained on the click sequences of the validation training weeks (10,562,110 sessions, last 51 clicks) for 3 epochs, batches of 512 sessions. Objective ablation, 4 variants x 3 seeds, scored on the organizers' click-only protocol over the validation week (1,783,070 sessions, 10,938,397 target positions) with exact top-20 over the full catalogue, no feature delay. Modal, one L40S per run, 12 runs in parallel; commit 6d19b51, clean tree.

**Found.**
- Recall@20 on validation (seeds 0 / 1 / 2; result files `results/m1/valid/two_tower-<config>-seed<k>.json`):

  | Variant | logQ | Uniform negatives | Recall@20 | MRR@20 (seed 0) |
  |---|---|---|---|---|
  | base (in-batch only) | no | 0 | 0.3038 / 0.3022 / 0.3030 | 0.1217 |
  | logq | yes | 0 | 0.3666 / 0.3659 / 0.3661 | 0.1470 |
  | mixed | no | 8,192 | 0.3919 / 0.3924 / 0.3934 | 0.1691 |
  | full | yes | 8,192 | 0.3934 / 0.3959 / 0.3934 | 0.1616 |

  This table is typed from the result files; the generated table comes with the click-protocol results table.
- Mixed negatives give most of the gain (+0.090 over in-batch only). logQ alone gives +0.063, but on top of mixed negatives only +0.0016, about the spread between seeds, and MRR drops from 0.169-0.171 to 0.162.
- Seeds agree closely: the spread is at most 0.0025 within a variant.
- All variants are about 0.05 below GRU4Rec+ (0.443) on the organizers' protocol. Training loss still falls in the third epoch (full: 4.93, 4.33, 4.19), so the model is not trained to convergence.
- Time per run: 53-69 minutes of training, about 5 minutes to score 10.9M targets.

**Failed, then fixed.** A debug run (L4, 500,000 training sessions, 1 epoch, not reported) spent 33 of its 46 minutes on evaluation: queries were scored against the catalogue in chunks of 1,024. Chunks of 4,096 (`two_tower.eval_query_chunk`) and an L40S cut a full evaluation to about 5 minutes. Ablation runs score delay 0 only; the delay study runs once on the final configuration.

**Technical decisions.** The final configuration is the full variant (`docs/design.md`, 6.1-c).

**Tried next: closing the gap to 0.44.** Single-variable changes to the full variant, seed 0, validation, delay 0 (against 0.3934 / MRR 0.1616 at 3 epochs and temperature 0.05):

| Change | Recall@20 | MRR@20 | Result file |
|---|---|---|---|
| temperature 0.1 | 0.3613 | 0.1470 | `two_tower-5c05cd020c-seed0.json` |
| temperature 0.03 | 0.3877 | 0.1581 | `two_tower-e37b7a164a-seed0.json` |
| 8 epochs instead of 3 | 0.3887 | 0.1577 | `two_tower-5378dedfd5-seed0.json` |
| 32,768 uniform negatives instead of 8,192 | 0.4005 | 0.1689 | `two_tower-59edd59f1a-seed0.json` |

- Temperature and training length do not help. Both temperatures are worse by more than the seed spread; 0.05 is the best of the three.
- Four times as many uniform negatives gives +0.0071 Recall@20 and +0.007 MRR on one seed, about three times the largest seed spread of the ablation. Training takes 1.35 times as long (5,271 s against about 3,900 s).
- Training longer lowers the training loss (3 epochs 4.19, 8 epochs 3.98) but lowers validation recall: past 3 epochs the model fits the training weeks better and the validation week worse. Not checked per epoch: validation was scored only at the end.
- The first three epoch losses of the 8-epoch run equal those of the 3-epoch run to every printed digit, through two resumes from checkpoints, which is the deterministic-resume test holding at full scale.

**Failed, then fixed.** The launcher lost its connection to Modal (`ConnectionError: Deadline exceeded`) while waiting for the 8-epoch run and exited; the orphaned container was stopped later. The run was relaunched with the same configuration and resumed from its last checkpoint (epoch 6, step 16000). The launcher now retries the poll on a dropped connection (commit 39a0eea). The 8-epoch result therefore records commit 39a0eea; the training code is unchanged from 87db674.

**Next.** Freeze the two-tower configuration (8,192 or 32,768 uniform negatives); then the delay study, the ANN index, the candidate source for the GBDT, and the test-week evaluation of the frozen configuration.

## 2026-12-01 (GBDT re-ranker)

**Tried.** A LightGBM `lambdarank` re-ranker over co-visitation candidates (`docs/design.md`, section 6.0): one model per event type, scored out of fold over 5 folds of validation sessions; full runs on a Modal CPU container (16 cores, 128 GB). Then hyperparameter variants, a feature batch, the strict-setting check, and a Kaggle late submission.

**Found.**
- Candidate recall caps what re-ranking can reach. Development subsample (not reported): 0.588 with 50 candidates from the rules' matrices, 0.602 with 40-item matrices, 0.619 with 80 candidates. Full validation with 80 candidates: 0.6244 (clicks 0.6129, carts 0.4829, orders 0.6970).
- Validation (full split, 1,783,737 sessions, out of fold; commit c96daa1, config 478ccf9a6b): Recall@20 score **0.5770** (clicks 0.5366, carts 0.4222, orders 0.6612), against 0.5647 for co-visitation + rules.
- Strongest features by gain: for clicks the rules' rank and the candidate rank; for carts and orders the item's recency rank in the session and the time since the last interaction with it.
- Strict setting (statistics from training events only; commit fab4040, config eec33c892e): 0.5728 (clicks 0.5255, carts 0.4170, orders 0.6586). Using other sessions' visible events is worth about 0.004, mostly in clicks.
- Kaggle late submission 2 (2026-12-01, file from commit db08164, config 478ccf9a6b, refit on all validation sessions, test features on four weeks): public 0.58804, private 0.58804, against 0.57539 private for co-visitation + rules. As a post-competition late submission this is above that year's top-5% threshold (0.583) and below the score at rank 50 (0.590).

**Failed.**
- Hyperparameter variants on the development subsample (not reported) did not beat the base configuration (0.5674): 600 boosting rounds 0.5659, 50% of negatives kept 0.5672, 127 leaves 0.5660.
- A feature batch (type of the last interaction with the item, events since it, time since the first one, a one-hour-decay interaction count, the session's last event type, this week's popularity relative to the whole period) gave 0.5670 against 0.5674 on the development subsample. Reverted (fab4040).
- Found in review, fixed in f3dbf3d, no reported number affected: in the strict setting the co-visitation ladder's popularity and padding still counted other sessions' visible events (no strict co-visitation result had been produced); `--smoke --modal` would have run the full job; misspelt `--set` keys were accepted silently. The two GBDT result files from c96daa1 and fab4040 name the narrow co-visitation cache in `covisit_cache`; the runs used the wide one (40 items per source item).

**Technical decisions.**
- 80 candidates per session and kind, from co-visitation matrices kept wide (40 items per source item). Their first 15/20 rows equal the rules' matrices (tested), so the rules' lists inside the candidates are unchanged.
- Item counts and co-visitation weights enter the ranker as shares or within-session ratios, because the ranker is trained on three-week statistics and applied to four-week ones.
- The configuration frozen for submission is the base one (config 478ccf9a6b).

**Next.** Two-tower retrieval with ablations, its ANN index, and its gain as an extra candidate source (checkpoint 3).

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
