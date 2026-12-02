# C++ online retrieval path

A session's recent clicks in, the top 20 items out: the frozen two-tower session tower (GRU and
projection, the offline weights) computes the session vector, an HNSW index finds the nearest
items. Design: `docs/design.md`, section 6.4.

```
POST /recommend  {"clicks": [aid, ...]}   (oldest first; the last 51 are used)
              -> {"items": [aid x 20]}
GET  /health     -> ok
```

Inside: HTTP threads (cpp-httplib) validate a request and queue it; batch workers take what is
queued (up to `--max-batch`, waiting at most `--max-wait-us` after the first request), run the GRU
over the whole batch as matrix products (Eigen), then search the index (hnswlib) per request.

| File | What |
|---|---|
| `src/model.{h,cc}` | loads the exported arrays; batched GRU and projection |
| `src/index.{h,cc}` | the HNSW index; results as aids |
| `src/batcher.{h,cc}` | request queue and batch workers |
| `src/serve.cc` | HTTP front end |
| `src/parity_check.cc` | offline/online parity on the export's fixture |
| `loadtest/` | wrk2 request script and the load-test driver |

## Build and check

```bash
uv run python scripts/export_serving.py            # data/serving/<checkpoint>/ (model, index, fixture)
cmake -S serving -B serving/build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build serving/build
serving/build/parity_check --model data/serving/<checkpoint>
serving/build/serve --model data/serving/<checkpoint> --port 8080
```

`parity_check` fails if a session vector differs from the offline one by more than 1e-4 in any
coordinate or fewer than 99% of the HNSW results agree with the offline HNSW results.
`tests/test_runs.py::test_cpp_service_matches_the_offline_model_on_a_tiny_export` runs it in CI.

## Load test

On one x86-64 machine (the decided host: AWS EC2 c7i.2xlarge), server and wrk2 pinned to
separate physical cores (`loadtest/run.sh`). wrk2 is open-loop: it sends at the offered rate
whatever the server does, and its recorded latencies include the time a request waited to be
sent, so queueing shows up in the percentiles.

```bash
uv run python scripts/loadtest.py requests          # data/serving/requests.jsonl (100,000 sessions)
# on the load-test machine, with data/serving/ copied to ~/data/serving/:
docker build --build-arg NATIVE=ON -t gvcr-serving serving
docker run --rm --network host -v ~/data:/data gvcr-serving \
  loadtest.sh /data/serving/<checkpoint> /data/serving/requests.jsonl /data/loadtest/<label> \
  "500 1000 2000 4000" [serve options]
# back here, with the run's folder copied to data/loadtest/<label>/:
uv run python scripts/loadtest.py summarize data/loadtest/<label> <label>
```

The result file (`results/m1/serving/loadtest-<label>.json`) holds the latency percentiles and
achieved throughput per offered rate, the CPU model and the server options.
