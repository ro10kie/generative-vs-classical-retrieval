#!/usr/bin/env bash
# The latency grid (docs/design.md, 6.5-e and 6.5-f). Every run starts from the same state, the
# windows at the cut: the job is restored from the cut's savepoint and the store from its
# snapshot (both kept by bin/replay_parity.sh), the job reads a fresh topic, and the producer
# sends the validation week's events in time order at a constant rate. The events of the first
# WARMUP_S seconds are written but left out of the latency figures. Rounds interleave the
# configurations, their order rotated each round (as in 6.4-g).
#
#   streaming/bin/latency_grid.sh <data dir inside the tools container> <cut label> <grid label>
#   e.g. streaming/bin/latency_grid.sh /data/smoke/stream smoke-1 smoke-grid
#
# One JSON line per run goes to <data dir>/latency/<grid label>.jsonl;
# scripts/stream_data.py latency summarises it. Settings: RATES ("100 1000 5000"), RATES_<config>
# (that configuration's rates, instead of RATES), DURATION_S (180, measured), WARMUP_S (20),
# ROUNDS (3), CONFIGS ("default low"), PARTITIONS (4), EXEC_MODE (process), CHECKPOINT_MS
# (60000), GVCR_COMMIT (recorded with each run). Each line also carries the source's unread
# Kafka records, sampled every 5 s from the job's start to its last write (bin/common.sh), and
# with FLINK_SAMPLES=1 the job's backpressure and buffer use (bin/flink_sample.py).
set -euo pipefail
cd "$(dirname "$0")/.."
data=$1
cut_label=$2
label=$3
read -r -a rates <<<"${RATES:-100 1000 5000}"
read -r -a configs <<<"${CONFIGS:-default low}"
duration_s=${DURATION_S:-180}
warmup_s=${WARMUP_S:-20}
rounds=${ROUNDS:-3}
partitions=${PARTITIONS:-4}
exec_mode=${EXEC_MODE:-process}
checkpoint_ms=${CHECKPOINT_MS:-60000}
job=/opt/venv/lib/python3.12/site-packages/gvcr_stream/job.py
host_log=../${data#/}/logs/$label.log   # the tools container mounts ../data at /data
out=../${data#/}/latency/$label.jsonl
mkdir -p "$(dirname "$host_log")" "$(dirname "$out")"
[ ! -s "$out" ] || { echo "{\"error\": \"$out exists: use a new grid label\"}"; exit 1; }
: >"$host_log"
source bin/common.sh

state=$(dc tools cat "$data/cut-state-$cut_label.json")
savepoint=$(echo "$state" | jsonfield savepoint)
snapshot=$(echo "$state" | jsonfield store_snapshot)
image=$(docker image inspect gvcr-flink --format '{{.Id}}')

config_args() {  # the job's settings for a configuration
  case $1 in
    default) ;;  # Flink's and PyFlink's defaults
    low) echo --conf python.fn-execution.bundle.size=100 --conf python.fn-execution.bundle.time=5 \
      --conf execution.buffer-timeout.interval=5ms ;;
    *) fail "unknown configuration $1" ;;
  esac
}
config_linger_ms() { case $1 in low) echo 1 ;; *) echo 5 ;; esac; }

wait_written() {  # run, clicks: until the run's statistics count every click sent
  local have
  for _ in $(seq 1 600); do
    have=$(dc tools python -m gvcr_stream.store stats --run "$1" 2>/dev/null | jsonfield clicks) \
      || have=0
    [ "$have" -ge "$2" ] && return 0
    sleep 1
  done
  fail "$1: $have of $2 clicks written after 10 minutes"
}

samplers=()  # the running run's background samplers, stopped if the script ends early
stop_samplers() { [ ${#samplers[@]} -eq 0 ] || kill "${samplers[@]}" 2>/dev/null || true; }
trap stop_samplers EXIT

run_one() {  # configuration, rate, round
  local config=$1 rate=$2 round=$3 run jid sent clicks stats sampler pending flink fsampler=
  run="$label-$config-$rate-r$round"
  cancel_jobs
  restore_store "$snapshot"
  log dc tools python -m gvcr_stream.replay send --file "$data/replay-from_cut.parquet" \
    --topic "$run" --partitions "$partitions" --limit 0
  # shellcheck disable=SC2046  # config_args is meant to split into arguments
  jid=$(submit "$run" "$run" "$savepoint" $(config_args "$config")) || fail "$run did not start"
  [ "$(restored_from "$jid")" = "$savepoint" ] || fail "$run did not restore the cut's savepoint"
  pending=$(mktemp)
  sample_pending "$jid" "$pending" &
  sampler=$!
  samplers=("$sampler")
  flink=$(mktemp)
  if [ "${FLINK_SAMPLES:-0}" = 1 ]; then
    sample_flink "$jid" "$flink" &
    fsampler=$!
    samplers+=("$fsampler")
  fi
  sleep 5
  sent=$(dc tools python -m gvcr_stream.replay send --file "$data/replay-from_cut.parquet" \
    --topic "$run" --topic-exists --rate "$rate" --warmup-s "$warmup_s" \
    --limit $((rate * (duration_s + warmup_s))) --linger-ms "$(config_linger_ms "$config")" \
    2>>"$host_log")
  clicks=$(echo "$sent" | jsonfield clicks)
  wait_written "$run" "$clicks"
  stats=$(dc tools python -m gvcr_stream.store stats --run "$run")
  kill "$sampler"
  wait "$sampler" 2>/dev/null || true
  if [ -n "$fsampler" ]; then
    kill "$fsampler"
    wait "$fsampler" 2>/dev/null || true
  fi
  samplers=()
  log dc jobmanager flink cancel "$jid"
  python3 - "$sent" "$stats" "$pending" "$flink" >>"$out" <<EOF
import json, sys
sent, stats = json.loads(sys.argv[1]), json.loads(sys.argv[2])
pending = [[int(t), json.loads(n)] for t, n in (line.split() for line in open(sys.argv[3]))]
flink = [json.loads(line) for line in open(sys.argv[4])]
print(json.dumps({"config": "$config", "rate": $rate, "round": $round, "run": "$run",
                  "duration_s": $duration_s, "warmup_s": $warmup_s, "partitions": $partitions,
                  "execution_mode": "$exec_mode", "savepoint": "$savepoint",
                  "store_snapshot": "$snapshot", "image": "$image",
                  "commit": "${GVCR_COMMIT:-unknown}", "producer": sent, "job": stats,
                  "pending_records": pending}
                 | ({"flink_samples": flink} if flink else {})))
EOF
  rm -f "$pending" "$flink"
  tail -n 1 "$out" | python3 -c "
import json,sys; d=json.load(sys.stdin); l=d['job']['latency_ms']; p=d['producer']
print(json.dumps({'run': d['run'], 'p50_ms': l['0.5'], 'p99_ms': l['0.99'], 'p999_ms': l['0.999'],
  'achieved_rate': p['achieved_rate'], 'producer_late_p99_us': p['late_us']['0.99']}))"
}

echo "{\"label\": \"$label\", \"savepoint\": \"$savepoint\", \"image\": \"$image\"}"
for round in $(seq 1 "$rounds"); do
  n=${#configs[@]}
  for i in $(seq 0 $((n - 1))); do
    config=${configs[$(((i + round - 1) % n))]}  # rotate the order each round
    rates_var=RATES_$config
    read -r -a config_rates <<<"${!rates_var:-${rates[*]}}"
    for rate in "${config_rates[@]}"; do
      run_one "$config" "$rate" "$round"
    done
  done
done
cancel_jobs
