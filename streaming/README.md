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

On an Apple-silicon laptop, PyFlink builds from source in the image (no Linux arm64 wheel) and
Apache Beam builds from source in `uv sync` (no macOS arm64 wheel); on x86-64 Linux both install
from wheels.
