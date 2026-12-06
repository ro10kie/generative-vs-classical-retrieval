# Streaming session-feature path

Training events replayed in time order into Kafka; a PyFlink job keeps each session's last 51
clicks (the served model's input) in Flink state and writes them to Valkey; parity checks compare
the store with the offline windows. Design: `docs/design.md`, section 6.5.

This directory is a uv project of its own: PyFlink 2.3.0 pins pandas<2.3, pyarrow<21 and Apache
Beam 2.54-2.61, which the main environment does not meet.

| File | What |
|---|---|
| `src/gvcr_stream/window.py` | a session's window and its byte layout in the store |
| `src/gvcr_stream/job.py` | the Flink job: Kafka -> clicks -> key by session -> window in state -> Valkey |
| `src/gvcr_stream/latency.py` | the event-to-feature latency histogram |
| `src/gvcr_stream/replay.py` | the open-loop Kafka producer, and how far a job has read a topic |
| `src/gvcr_stream/store.py` | dump the store to Parquet; merge a run's latency statistics |
| `docker/flink/Dockerfile`, `compose.yaml` | Flink 2.3.0 with PyFlink, Kafka 4.4, Valkey 9.2, a tools container |
| `bin/replay_parity.sh` | one replay in two parts with the parity checks, optionally killing the task manager |
| `bin/latency_grid.sh` | latency at fixed offered rates, each run restored from the cut's state |
| `bin/flink_sample.py` | one sample of a running job's records, busy and backpressured time and buffer use |
| `bin/remote_prepare.sh`, `bin/host_setup.sh` | copy the code and data to the measurement host and set it up |

## Run

```bash
cd streaming && uv sync && uv run pytest                     # unit tests, no cluster
uv run python scripts/stream_data.py replay --smoke         # from the repository root: replay files,
uv run python scripts/stream_data.py expected --at cut --smoke   # and the expected windows
uv run python scripts/stream_data.py expected --at end --smoke
cd streaming && docker build -t gvcr-flink -f docker/flink/Dockerfile .
GVCR_UID=$(id -u) GVCR_GID=$(id -g) docker compose up -d     # GVCR_SLOTS, GVCR_TM_MEMORY: see compose.yaml
cd .. && streaming/bin/replay_parity.sh /data/smoke/stream smoke-1
CHECKPOINT_MS=10000 KILL_AFTER=45 streaming/bin/replay_parity.sh /data/smoke/stream smoke-r1
uv run python scripts/stream_data.py compare --smoke --at cut --label smoke-1   # and --at end
```

Without `--smoke` and with `/data/stream`, the same on the full data. A replay with a fixed rate,
for latency, sends with `python -m gvcr_stream.replay send --rate <events/s>` into a topic the job
already reads; `python -m gvcr_stream.store stats --run <run>` gives its percentiles.

## Measured runs

On one x86-64 Linux host (as run: an AWS EC2 m7i.2xlarge with Ubuntu 24.04; `docs/design.md`,
6.5-i), after the replay files and expected windows exist here:

```bash
streaming/bin/remote_prepare.sh <host>    # from the repository root: streaming/ of HEAD, the replay
                                          # files, the host setup and the image build, into ~/gvcr
```

On the host, the stack with 8 task slots, then each run from `~/gvcr`:

```bash
cd ~/gvcr/streaming && GVCR_SLOTS=8 GVCR_TM_MEMORY=12g docker compose up -d && cd ..
# the full replay in two parts with parity dumps; keeps the cut's savepoint and store snapshot
PARTITIONS=8 streaming/bin/replay_parity.sh /data/stream full-1
# the recovery test: the first week, the task manager killed 1,500 s after the job started
PART_A=week1 ONLY_PART_A=1 CHECKPOINT_MS=60000 KILL_AFTER=1500 PARTITIONS=8 \
  streaming/bin/replay_parity.sh /data/stream week1-1
# the latency grid, every run restored from full-1's cut state
RATES="90 1000 2000 3000 4000 6000 9000" DURATION_S=120 WARMUP_S=20 ROUNDS=3 PARTITIONS=8 \
  GVCR_COMMIT=<commit> streaming/bin/latency_grid.sh /data/stream full-1 grid-1
# near saturation again, with a longer warm-up and the source's unread Kafka records
RATES_default=9000 RATES_low="4000 6000" DURATION_S=120 WARMUP_S=120 ROUNDS=3 PARTITIONS=8 \
  GVCR_COMMIT=<commit> streaming/bin/latency_grid.sh /data/stream full-1 grid-2
# one round each with the job's vertices sampled (where the backlog waits)
FLINK_SAMPLES=1 RATES_default=9000 RATES_low=6000 DURATION_S=120 WARMUP_S=120 ROUNDS=1 \
  PARTITIONS=8 GVCR_COMMIT=<commit> streaming/bin/latency_grid.sh /data/stream full-1 grid-3
```

`replay_parity.sh` prints one JSON line per step (kept as `results/m1/stream/replay-<label>.jsonl`)
and dumps the store to `~/gvcr/data/stream/stored-<at>-<label>.parquet`; `latency_grid.sh` writes
`~/gvcr/data/stream/latency/<grid>.jsonl`. Copy them to `data/stream/` here, then
`scripts/stream_data.py compare` and `latency` (the README's "Reproducing"). The service's store
read uses the serving image and its load test on the same host, with the store holding the end
state (`serving/README.md`; request files from `scripts/loadtest.py store-requests`):

```bash
loadtest.sh <model> /data/serving/requests-store-clicks.jsonl /data/loadtest/stream/store-clicks \
  "2000 4000 6000 8000" --batch-workers 6
REQUEST_PATH=/recommend/session loadtest.sh <model> /data/serving/requests-store-session.jsonl \
  /data/loadtest/stream/store-session "2000 4000 6000 8000" --batch-workers 6 --valkey 127.0.0.1:6379
```

(each inside `docker run --rm --network host -v ~/data:/data gvcr-serving:<commit>`), summarised
here with `scripts/loadtest.py summarize <raw dir> <label> --subdir stream`.

On an Apple-silicon laptop, PyFlink builds from source in the image (no Linux arm64 wheel) and
Apache Beam builds from source in `uv sync` (no macOS arm64 wheel); on x86-64 Linux both install
from wheels.
