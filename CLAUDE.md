# Agent instructions

`CLAUDE.md` and `AGENTS.md` are the same file; `tests/test_agent_files.py` fails if they differ.
Edit both or neither.

## What this repository is

A study of one question: at real e-commerce scale, what does semantic-ID generative retrieval gain
and cost compared with well-tuned classical methods? Milestone 1 (M1) is a classical multi-stage
pipeline on the OTTO sessions dataset (popularity, co-visitation, a GBDT re-ranker, a two-tower
retriever, a C++ serving path, a Kafka + Flink session-feature stream). Milestone 2 (M2) compares a
semantic-ID generative retriever with a classical ladder on Amazon Reviews 2023 (popularity,
co-visitation, SASRec, a two-tower with a content tower).

## Commands

```bash
uv sync --locked                                   # Python 3.12 environment (uv only; no pip)
uv run nbstripout --install                        # once per clone: the git filter that clears notebook outputs
uv run ruff check .                                # lint (CI)
uv run pytest -q                                   # all Python tests (CI); no GPU, no data needed
uv run pytest -q tests/test_m2_beam.py             # one file; add -k <name> for one test
cd streaming && uv sync --locked && uv run pytest -q   # the stream job's own project (CI)
cmake -S serving -B serving/build -G Ninja -DCMAKE_BUILD_TYPE=Release -DSERVING_NATIVE=OFF
cmake --build serving/build                        # the C++ service (CI)
SERVING_BIN=serving/build uv run pytest -q tests/test_runs.py -k cpp   # + VALKEY_ADDR=host:port for the store tests
uv run python scripts/smoke_notebooks.py           # every M1 notebook on a stand-in cut from data/
uv run python scripts/smoke_notebooks.py --milestone m2   # the same for M2 (needs the prepared data)
uv run python scripts/make_results_table.py --milestone m1   # regenerate the tables (also m2)
uv run python scripts/make_figures.py              # regenerate docs/figures/ (also --milestone m2)
```

Modal (remote GPUs and CPUs) is a project dependency: always `uv run modal ...`; there is no global
`modal` command. Anything run on Modal is billed: do not start it unless asked. Experiment commands
are listed in `README.md` under "Reproducing"; each script's docstring lists its own.

## Where things are

- `src/gvcr/`: M1 package; `src/gvcr/m2/`: M2 package. All logic lives here.
- `scripts/`: command-line front ends. `notebooks/m1_*`, `notebooks/m2_*`: the same runs, cell by
  cell; each cell calls a package function with the same configuration file as the script.
- `configs/`: `m1.toml`; `m2.toml` (Video_Games); `m2_home_and_kitchen.toml`; `*_smoke.toml`
  overlays for the stand-in data.
- `results/m1/`, `results/m2/`: result records, and each milestone's `heldout_log.jsonl`.
- `serving/`: the C++ service (`serving/README.md`). `streaming/`: the Flink job, a separate uv
  project (`streaming/README.md`).
- `tests/reference/`: the dataset organizers' scripts, unmodified; never edit or reformat them.
- `data/`: downloaded and derived data, git-ignored.

## Rules that protect the results

- A number in the README, `docs/` or a write-up comes from a record under `results/` written by a
  run function (configuration, its hash, seed, commit, environment). Records from a smoke run or
  from a tree with uncommitted changes in `src/`, `scripts/` or `configs/` are marked and do not
  count: commit before a run whose numbers will be reported.
- Tables and figures are generated (`make_results_table.py`, `make_figures.py`), never typed or
  edited by hand. A table block sits between `<!-- results:<block>:start -->` and `...:end -->`.
- Records under `results/` are written only by package functions: never edited by hand, moved or
  deleted (a re-run of a configuration replaces its own record). `heldout_log.jsonl` is
  append-only; a faulty held-out result is voided by appending a record
  (`gvcr.m2.heldout.void_result`).
- Frozen configurations are identified by a hash of their values (`gvcr.config.config_hash`).
  Changing a value in a frozen section of `configs/*.toml` orphans its records; try variants with
  `--set` overrides or a new section. TOML comments do not enter the hash.
- Held-out data: the OTTO test week (its labels are public) and the Amazon test period (rows from
  timestamp 1658002729837 ms on) are never used for tuning, model selection or feature design;
  everything else uses validation. They are read only through functions guarded by
  `gvcr.heldout.require` (M1) or `gvcr.m2.heldout` (M2): these need an explicit
  `allow_heldout=True` (`--allow-heldout`) and log every read; a test evaluation is refused
  once its configuration (M2) or rung (M1) has one. Smoke runs read stand-ins built from training data.
- Splits are by time only; a prediction uses only data from before its time.
- Metrics are full-catalogue Recall@K and NDCG@K; no sampled negatives in evaluation.
- Neural models run at least 3 seeds, reported as mean and spread.
- Every measurement states its hardware, dataset version and seed. Timing comparisons are made on
  the same hardware in the same campaign; M1's serving numbers are never set against M2's.
- A result worse than hoped is reported as it is, with its analysis.

## Data, licences and secrets

- Nothing from the datasets is committed: no data files, item text, embeddings or semantic-ID
  tables. Amazon Reviews 2023 has no licence; OTTO is CC-BY 4.0.
- Reference implementations (for example SpecGR, which has no licence, and GRID, non-commercial)
  are read for comparison and never copied. The Transformer decoder and the beam search are this
  repository's own code; no library `generate`. Third-party code is used only where its licence
  allows.
- Credentials (Kaggle token, Modal token, any key) are never read, printed, copied or committed.
  If one appears inside the repository, stop and say so.
- Kaggle scores are post-competition late submissions, never described as a competition rank. A
  submission, when asked for, is logged in `WORKLOG.md` with date, commit, method and both scores.

## Verification

- Before any change is reported done: `uv run ruff check .` and `uv run pytest -q`.
- Changed C++: the CMake build and the `-k cpp` tests. Changed `streaming/`: its own tests.
- Changed a notebook or a function a notebook calls: `scripts/smoke_notebooks.py` for that milestone.
- Changed anything a table or figure reads: regenerate it and check the diff is the one intended.
- Changed a configuration file or a function a hash is computed from: show that the frozen hashes
  are unchanged, or say which changed and why.
- Report what ran, what passed, and what was not verified. Never call something working that was
  not run.

## Conventions

- English in code, comments, docs and commit messages. Ruff, line length 100.
- Notebooks: thin (no `def`, `class` or loops in cells), outputs cleared, no local paths; the first
  cell names what is needed and the script that runs the same thing (`tests/test_notebooks.py`).
- GPU jobs checkpoint and resume; they can be preempted.
- `WORKLOG.md` is a dated log: work that changes a result or a decision adds an entry, failures
  included; earlier entries are never rewritten.
- Stack: Python and PyTorch, LightGBM, C++ for the serving path, Kafka + Flink through Flink SQL or
  the Python API. No Java, Rust or PySpark.
- No authorship statements in tracked files (who or which tool wrote what).
- Simplest change that works; do not refactor code you were not asked to touch; state assumptions.

## Git and authorization

- Small commits with clear messages. Never rewrite history, force-push or switch branches unasked.
- Never push, tag, open issues or pull requests, submit to Kaggle, or post anywhere unless asked.
- Nothing billed (Modal) and nothing deleted (data, volumes, records) without being asked.
- `private/` and `CLAUDE.local.md` are git-ignored and never committed.

## Documents

- `docs/design.md`: the design record: question, scope, data, evaluation protocol, architecture,
  and every design choice with its options and the rejected ones. It is updated when a decision
  changes, with the alternative that was rejected and why. Comments, tests and `WORKLOG.md` cite
  its section numbers (for example 8.3-d): sections are never renumbered or removed.
- `docs/results.md`: every generated table. `README.md`: headline results, how they are verified
  and reproduced.
- `docs/m1-writeup.md`, `docs/m2-writeup.md`: the write-ups.
- `WORKLOG.md`: what was tried, found and failed, by date.
