# C++ online retrieval path

A session's recent clicks in, the top 20 items out: the frozen two-tower session tower (GRU and
projection, the offline weights) computes the session vector, an HNSW index finds the nearest
items. Design: `docs/design.md`, section 6.4.

```
POST /recommend  {"clicks": [aid, ...]}   (oldest first; the last 51 are used)
              -> {"items": [aid x 20]}
POST /recommend/session  {"session": id, "click": {"aid": aid, "count": n}}   (needs --valkey)
              -> {"items": [aid x 20]}
GET  /stats      -> store reads: batches, keys, failures, p50/p99 time per read
GET  /health     -> ok
```

A request by session (`docs/design.md`, 6.5-h) is served from the session's window in the online
store, the key `s:<session>` that the streaming job writes (`streaming/`): each batch worker reads
its batch's sessions with one MGET over its own connection (hiredis), appends the request's click
unless the stored window already counts it (`count`: the session's click count with this click,
1 for its first; a stored count at least as high means the click, and maybe later ones, is in),
and keeps the last 51 clicks. A session the store does not have is served from the click alone.
A malformed stored value fails that request only (500); an unreachable store fails the requests
by session (503), and after a failed connection a worker waits a second before trying again. A
connection the store closed is reopened and the read sent once more.

A body that is not that (aids must be JSON integers in the catalogue) gets 400; one over 64 KiB
gets 413.

Inside: HTTP threads (cpp-httplib) validate a request and queue it; batch workers take what is
queued (up to `--max-batch`, waiting at most `--max-wait-us` after the first request), run the GRU
over the whole batch (Eigen: the input half of every step for all clicks in one product, the
state half step by step), then search the index (hnswlib) per request.

| File | What |
|---|---|
| `src/model.{h,cc}` | loads the exported arrays; batched GRU and projection |
| `src/index.{h,cc}` | the HNSW index; results as aids |
| `src/batcher.{h,cc}` | request queue and batch workers |
| `src/store.{h,cc}` | the online store: stored windows, the click merge, MGET over hiredis |
| `src/serve.cc` | HTTP front end |
| `src/parity_check.cc` | offline/online parity on the export's fixture |
| `loadtest/` | wrk2 request script, the load-test driver (`run.sh`) and the interleaved campaign (`campaign.sh`) |

## Build and check

```bash
uv run python scripts/export_serving.py            # data/serving/<checkpoint>/ (model, index, fixture)
cmake -S serving -B serving/build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build serving/build
serving/build/parity_check --model data/serving/<checkpoint>
serving/build/serve --model data/serving/<checkpoint> --port 8080
```

`parity_check` fails if a session vector has a value that is not finite or differs from the
offline one by more than 1e-4 in any coordinate, or fewer than 99% of the HNSW results agree with
the offline HNSW results. The C++ tests in `tests/test_runs.py` (`-k cpp`, run in CI) run it on a
tiny export with both GRU state-product paths, and start `serve` to check its answers against the
offline lists under concurrent requests, long and empty sessions, rejected bodies and options.
With `VALKEY_ADDR=host:port` (a Valkey the tests may write to; CI starts one) they also check
that a request by session gives the same list as the same clicks sent in the request, with the
store lacking the click, already ending with it or newer than it, and that a malformed stored
value or an unreachable store fails only the requests by session.

## Load test

On one x86-64 machine (the decided host: AWS EC2 c7i.2xlarge), server and wrk2 pinned to
separate physical cores (`loadtest/run.sh`). wrk2 is open-loop: it sends at the offered rate
whatever the server does, and its recorded latencies include the time a request waited to be
sent, so queueing shows up in the percentiles. It leaves the first ~10 s of each rate (its
calibration) out of the latency histogram: of 60 s, about 50 s are recorded.

Two request files from the validation week (`docs/design.md`, 6.4-f): `requests-click.jsonl`, one
request after every click with the session's clicks so far, as live traffic sends them (the main
workload), and `requests-session.jsonl`, one request per session where its visible part ends.

The image is built from a commit, not from a working tree, and records it (`build.txt`), so a
result names the code that produced it:

```bash
uv run python scripts/loadtest.py requests --weighting click    # data/serving/requests-click.jsonl
uv run python scripts/loadtest.py requests --weighting session  # data/serving/requests-session.jsonl
# copy data/serving/ to ~/data/serving/ on the load-test machine; then for each commit to test:
git archive <commit> serving | ssh <host> "mkdir -p src-<commit> && tar -x -C src-<commit>"
ssh <host> docker build --build-arg NATIVE=ON --build-arg GIT_COMMIT=<commit> \
  -t gvcr-serving:<commit> src-<commit>/serving
# on the host: one configuration
docker run --rm --network host --user "$(id -u):$(id -g)" -v ~/data:/data gvcr-serving:<commit> \
  loadtest.sh /data/serving/<checkpoint> /data/serving/requests-click.jsonl /data/loadtest/<label> \
  "2000 4000" --batch-workers 6
# or several configurations, interleaved, three rounds (src-<commit>/serving/loadtest/campaign.sh)
campaign.sh /data/loadtest/<campaign> /data/serving/<checkpoint> \
  /data/serving/requests-click.jsonl "2000 4000" "a=gvcr-serving:<commit a> --batch-workers 6" ...
# back here, with each run's folder copied to data/loadtest/:
uv run python scripts/loadtest.py summarize data/loadtest/<label> <label>
```

Each run's folder holds wrk2's output per rate, the kernel's TCP counters before and after each
rate, the server log, `build.txt` and `machine.txt` (date, SHA-256 of `serve`, the model's
manifest and index and the request file, the server's and wrk2's options, `lscpu`). The result
file (`results/m1/serving/loadtest-<label>.json`) holds per offered rate the latency percentiles,
the achieved throughput, errors and the TCP counters (listen-queue overflows, SYN retransmissions,
connections opened), plus the build and the run's inputs.

HTTP settings that change the numbers, each set in `src/serve.cc` and found in load tests:
TCP_NODELAY on (`--tcp-nodelay`); connections kept open for 1,000,000 requests
(`--keep-alive-max`; the library's 100 made every connection reconnect every 100 requests); a
listen queue of 1,024 (the library's 5 overflowed when wrk2 opened its connections, and the
dropped handshakes were retried a second later); one HTTP thread per connection (`run.sh` sets
`--threads` to wrk2's connection count: a cpp-httplib thread serves one keep-alive connection at a
time).
