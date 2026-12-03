#!/usr/bin/env bash
# Load test of the online path on one machine (docs/design.md, 6.4): the server on all physical
# cores but the last, wrk2 on the last one (both hyperthreads of it), open-loop at each rate.
# Raw wrk2 output and the machine description go to $OUT; gvcr.loadtest parses them.
#
#   run.sh <model dir> <requests.jsonl> <out dir> "<rates>" [extra serve options]
#   e.g. run.sh /data/serving/<export> /data/requests.jsonl /data/loadtest/baseline "500 1000 2000"
set -euo pipefail
MODEL=$1; REQUESTS=$2; OUT=$3; RATES=$4; shift 4
DURATION=${DURATION:-60}       # seconds per rate
WARMUP=${WARMUP:-15}           # seconds at the first rate before measuring
THREADS=${WRK_THREADS:-2}
CONNECTIONS=${WRK_CONNECTIONS:-64}
PORT=${PORT:-8080}
# cpp-httplib keeps one pool thread on one keep-alive connection (up to 100 requests or 5 s
# idle), so fewer HTTP threads than connections leaves connections unserved. The HTTP threads
# mostly wait on the batcher; the CPU work is in the batch workers.
HTTP_THREADS=${HTTP_THREADS:-$CONNECTIONS}
mkdir -p "$OUT"

# Physical core of each logical CPU; wrk2 gets the last core's CPUs, the server the rest.
mapfile -t PAIRS < <(lscpu -p=CPU,CORE | grep -v '^#')
LAST_CORE=$(printf '%s\n' "${PAIRS[@]}" | cut -d, -f2 | sort -n | tail -1)
CLIENT_CPUS=$(printf '%s\n' "${PAIRS[@]}" | awk -F, -v c="$LAST_CORE" '$2 == c {print $1}' | paste -sd, -)
SERVER_CPUS=$(printf '%s\n' "${PAIRS[@]}" | awk -F, -v c="$LAST_CORE" '$2 != c {print $1}' | paste -sd, -)

{
  echo "date: $(date -u +%FT%TZ)"
  echo "server_cpus: $SERVER_CPUS"
  echo "client_cpus: $CLIENT_CPUS"
  echo "serve_options: --threads $HTTP_THREADS $*"
  echo "wrk2: -t$THREADS -c$CONNECTIONS -d${DURATION}s"
  lscpu
} > "$OUT/machine.txt"

taskset -c "$SERVER_CPUS" serve --model "$MODEL" --port "$PORT" --threads "$HTTP_THREADS" "$@" \
  > "$OUT/serve.log" 2>&1 &
SERVER=$!
trap 'kill $SERVER 2>/dev/null || true' EXIT
until curl -sf "localhost:$PORT/health" > /dev/null; do sleep 1; done

FIRST=${RATES%% *}
REQUESTS=$REQUESTS taskset -c "$CLIENT_CPUS" wrk2 -t"$THREADS" -c"$CONNECTIONS" -d"${WARMUP}s" \
  -R"$FIRST" -s /usr/local/share/gvcr/requests.lua "http://localhost:$PORT/recommend" > /dev/null
for RATE in $RATES; do
  REQUESTS=$REQUESTS taskset -c "$CLIENT_CPUS" wrk2 -t"$THREADS" -c"$CONNECTIONS" \
    -d"${DURATION}s" -R"$RATE" --latency -s /usr/local/share/gvcr/requests.lua \
    "http://localhost:$PORT/recommend" > "$OUT/rate-$RATE.txt"
  grep -E '^ +(50|99)\.000%|Requests/sec' "$OUT/rate-$RATE.txt" | tr -s ' ' | paste -sd' ' - \
    | sed "s/^/rate $RATE: /"
done
