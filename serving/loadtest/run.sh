#!/usr/bin/env bash
# Load test of the online path on one machine (docs/design.md, 6.4): the server on all physical
# cores but the last, wrk2 on the last one (both hyperthreads of it), open-loop at each rate.
# Into $OUT go wrk2's raw output per rate, the kernel's TCP counters before and after each rate,
# the server's log, the image's build description and the machine's; gvcr.loadtest parses them.
#
#   run.sh <model dir> <requests.jsonl> <out dir> "<rates>" [extra serve options]
# REQUEST_PATH (default /recommend) names the endpoint; /recommend/session needs --valkey among
# the serve options. The server's /stats (store reads) is kept before and after each rate.
#   e.g. run.sh /data/serving/<export> /data/serving/requests-click.jsonl /data/loadtest/x "2000 4000"
set -euo pipefail
MODEL=$1; REQUESTS=$2; OUT=$3; RATES=$4; shift 4
DURATION=${DURATION:-60}       # seconds per rate
WARMUP=${WARMUP:-15}           # seconds at the first rate before measuring
THREADS=${WRK_THREADS:-2}
CONNECTIONS=${WRK_CONNECTIONS:-64}
PORT=${PORT:-8080}
REQUEST_PATH=${REQUEST_PATH:-/recommend}
# cpp-httplib keeps one pool thread on one keep-alive connection (as long as the connection
# stays open), so fewer HTTP threads than connections leaves connections unserved. The HTTP
# threads mostly wait on the batcher; the CPU work is in the batch workers.
HTTP_THREADS=${HTTP_THREADS:-$CONNECTIONS}
mkdir -p "$OUT"

# Physical core of each logical CPU; wrk2 gets the last core's CPUs, the server the rest.
mapfile -t PAIRS < <(lscpu -p=CPU,CORE | grep -v '^#')
LAST_CORE=$(printf '%s\n' "${PAIRS[@]}" | cut -d, -f2 | sort -n | tail -1)
CLIENT_CPUS=$(printf '%s\n' "${PAIRS[@]}" | awk -F, -v c="$LAST_CORE" '$2 == c {print $1}' | paste -sd, -)
SERVER_CPUS=$(printf '%s\n' "${PAIRS[@]}" | awk -F, -v c="$LAST_CORE" '$2 != c {print $1}' | paste -sd, -)

# cpp-httplib's SO_REUSEPORT is off in serve, but a server left over from an earlier run would
# still answer /health below in place of the new one.
if curl -sf "localhost:$PORT/health" > /dev/null 2>&1; then
  echo "something already answers on port $PORT; stop it first" >&2
  exit 1
fi

sha256() { sha256sum "$1" | cut -d' ' -f1; }
cp /usr/local/share/gvcr/build.txt "$OUT/build.txt"
{
  echo "date: $(date -u +%FT%TZ)"
  echo "serve_sha256: $(sha256 "$(command -v serve)")"
  echo "model: $(basename "$MODEL")"
  echo "model_manifest_sha256: $(sha256 "$MODEL/manifest.json")"
  echo "model_index_sha256: $(sha256 "$MODEL/index.hnsw")"
  echo "requests: $(basename "$REQUESTS")"
  echo "requests_sha256: $(sha256 "$REQUESTS")"
  echo "request_path: $REQUEST_PATH"
  echo "server_cpus: $SERVER_CPUS"
  echo "client_cpus: $CLIENT_CPUS"
  echo "serve_options: --threads $HTTP_THREADS $*"
  echo "wrk2: -t$THREADS -c$CONNECTIONS -d${DURATION}s"
  echo "warmup_s: $WARMUP"
  lscpu
} > "$OUT/machine.txt"

taskset -c "$SERVER_CPUS" serve --model "$MODEL" --port "$PORT" --threads "$HTTP_THREADS" "$@" \
  > "$OUT/serve.log" 2>&1 &
SERVER=$!
trap 'kill $SERVER 2>/dev/null || true' EXIT
until curl -sf "localhost:$PORT/health" > /dev/null; do
  kill -0 "$SERVER" 2>/dev/null || { echo "serve exited:" >&2; cat "$OUT/serve.log" >&2; exit 1; }
  sleep 1
done

# The kernel's TCP counters (host network namespace: the container runs with --network host).
tcp_counters() { cat /proc/net/netstat /proc/net/snmp; }
listen_overflows() {
  awk '$1 == "TcpExt:" { if (!seen) { for (i = 2; i <= NF; i++) name[i] = $i; seen = 1 }
       else for (i = 2; i <= NF; i++) if (name[i] == "ListenOverflows") print $i }' "$1"
}

FIRST=${RATES%% *}
REQUESTS=$REQUESTS REQUEST_PATH=$REQUEST_PATH taskset -c "$CLIENT_CPUS" wrk2 -t"$THREADS" \
  -c"$CONNECTIONS" -d"${WARMUP}s" -R"$FIRST" -s /usr/local/share/gvcr/requests.lua \
  "http://localhost:$PORT$REQUEST_PATH" > /dev/null
for RATE in $RATES; do
  tcp_counters > "$OUT/tcp-$RATE-before.txt"
  curl -sf "localhost:$PORT/stats" > "$OUT/stats-$RATE-before.json"
  REQUESTS=$REQUESTS REQUEST_PATH=$REQUEST_PATH taskset -c "$CLIENT_CPUS" wrk2 -t"$THREADS" \
    -c"$CONNECTIONS" -d"${DURATION}s" -R"$RATE" --latency -s /usr/local/share/gvcr/requests.lua \
    "http://localhost:$PORT$REQUEST_PATH" > "$OUT/rate-$RATE.txt"
  curl -sf "localhost:$PORT/stats" > "$OUT/stats-$RATE-after.json"
  tcp_counters > "$OUT/tcp-$RATE-after.txt"
  overflows=$(( $(listen_overflows "$OUT/tcp-$RATE-after.txt") - $(listen_overflows "$OUT/tcp-$RATE-before.txt") ))
  { grep -E '^ +(50|99)\.000%|Requests/sec' "$OUT/rate-$RATE.txt" | tr -s ' ' | paste -sd' ' -; } \
    | sed "s/^/rate $RATE: /; s/\$/ listen overflows: $overflows/"
done
