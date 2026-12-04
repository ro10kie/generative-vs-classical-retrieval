#!/usr/bin/env bash
# One replay through the whole path, with the parity checks of docs/design.md 6.5-g:
#   events before the cut -> the job (empty state and store) -> stop with a savepoint
#   -> dump the store (compare with expected-cut) -> validation week -> the job resumed from the
#   savepoint -> dump the store (compare with expected-end).
# Each part's topic is filled before the job starts, so the job reads a backlog: the run gives
# throughput, not event-to-feature latency.
# With KILL_AFTER=<seconds>, the task manager is killed that long into the first part and started
# again (the recovery test); the kill must land while the job still has events to read.
#
#   streaming/bin/replay_parity.sh <data dir inside the tools container> <label>
#   e.g. streaming/bin/replay_parity.sh /data/smoke/stream smoke-1
#
# Needs the stack up (docker compose up -d in streaming/) and, in <data dir>, the replay files and
# expected windows of scripts/stream_data.py. Prints one JSON line per step; Flink's own output
# goes to <data dir>/logs/<label>.log. The comparison runs in the main environment
# (scripts/stream_data.py compare). Settings: PARTITIONS (4), EXEC_MODE (process), DEADLINE_S
# (43200, per part), CHECKPOINT_MS (60000), KILL_AFTER. For the recovery test, take checkpoints
# often enough that some complete with real state before the kill (e.g. CHECKPOINT_MS=10000).
set -euo pipefail
cd "$(dirname "$0")/.."
data=$1
label=$2
partitions=${PARTITIONS:-4}
exec_mode=${EXEC_MODE:-process}
deadline_s=${DEADLINE_S:-43200}
kill_after=${KILL_AFTER:-}
checkpoint_ms=${CHECKPOINT_MS:-60000}
job=/opt/venv/lib/python3.12/site-packages/gvcr_stream/job.py
host_log=../${data#/}/logs/$label.log   # the tools container mounts ../data at /data
mkdir -p "$(dirname "$host_log")"
: >"$host_log"

dc() { docker compose exec -T "$@"; }
log() { "$@" >>"$host_log" 2>&1; }
fail() { echo "{\"error\": \"$1\"}"; exit 1; }
running_job() { dc jobmanager flink list 2>>"$host_log" | awk '/RUNNING/ {print $4}'; }
rest() { curl -sf "http://127.0.0.1:8081$1"; }  # the web UI, published on this host only
lag() { dc tools python -m gvcr_stream.replay lag --topic "$1" --group "gvcr-$2" | jsonfield lag; }
jsonfield() { python3 -c "import json,sys; d=json.load(sys.stdin); print(d$(printf '["%s"]' "$@"))"; }

submit() {  # topic, run [, savepoint]: start the job, print its id once its tasks run
  local args=() jid
  [ -n "${3:-}" ] && args=(-s "$3" --allowNonRestoredState)
  log dc jobmanager flink run -d ${args[@]+"${args[@]}"} -py "$job" -- --topic "$1" --run "$2" \
    --checkpoint-ms "$checkpoint_ms" --conf "python.execution-mode=$exec_mode"
  for _ in $(seq 1 120); do
    jid=$(running_job)
    if [ -n "$jid" ] && rest "/jobs/$jid" | python3 -c "
import json,sys; d=json.load(sys.stdin); sys.exit(any(v['status']!='RUNNING' for v in d['vertices']))"
    then echo "$jid"; return 0; fi
    sleep 1
  done
  return 1
}

wait_read() {  # topic, run: until the job has committed every event of the topic
  local start left
  start=$(date +%s)
  while :; do
    left=$(lag "$1" "$2") || left="unknown (Kafka not answering)"
    [ "$left" = 0 ] && return 0
    [ $(($(date +%s) - start)) -gt "$deadline_s" ] && fail "$2: $left events unread at the deadline"
    sleep 10
  done
}

report() {  # run, events, job id: clicks written and events per second since the job started
  local stats start_ms
  stats=$(dc tools python -m gvcr_stream.store stats --run "$1")
  start_ms=$(rest "/jobs/$3" | jsonfield start-time)
  echo "$stats" | python3 -c "
import json,sys; d=json.load(sys.stdin); s=(d['last_write_us']-$start_ms*1000)/1e6
print(json.dumps({'run': d['run'], 'events': $2, 'clicks_written': d['clicks'],
  'seconds_from_job_start': s, 'events_per_s': $2/s, 'execution_mode': '$exec_mode'}))"
}

for j in $(running_job); do log dc jobmanager flink cancel "$j"; done
log dc valkey valkey-cli FLUSHALL
echo "{\"label\": \"$label\", \"images\": \"$(docker image inspect gvcr-flink --format '{{.Id}}')\"}"

# Part 1: the events before the cut, from an empty state.
sent=$(dc tools python -m gvcr_stream.replay send --file "$data/replay-before_cut.parquet" \
  --topic "$label-a" --partitions "$partitions" 2>>"$host_log")
echo "$sent"
events_a=$(echo "$sent" | jsonfield events)
jid=$(submit "$label-a" "$label-a") || fail "part 1 did not start"
if [ -n "$kill_after" ]; then
  sleep "$kill_after"
  left=$(lag "$label-a" "$label-a")
  [ "$left" -gt 0 ] || fail "the job had read everything before the kill: raise the backlog"
  log docker compose kill taskmanager
  sleep 5
  log docker compose start taskmanager
  echo "{\"killed_task_manager_after_s\": $kill_after, \"events_unread_at_kill\": $left}"
fi
wait_read "$label-a" "$label-a"
if [ -n "$kill_after" ]; then
  restored=$(rest "/jobs/$jid/checkpoints" | jsonfield latest restored external_path)
  completed=$(rest "/jobs/$jid/checkpoints" | jsonfield counts completed)
  echo "{\"restored_from\": \"$restored\", \"checkpoints_completed\": $completed}"
fi
report "$label-a" "$events_a" "$jid"
savepoint=$(dc jobmanager flink stop --savepointPath /savepoints "$jid" 2>>"$host_log" \
  | sed -n 's/.*Savepoint completed. Path: //p')
[ -n "$savepoint" ] || fail "no savepoint"
echo "{\"savepoint\": \"$savepoint\"}"
dc tools python -m gvcr_stream.store dump --out "$data/stored-cut-$label.parquet"

# Part 2: the validation week, resumed from the savepoint on a fresh topic.
sent=$(dc tools python -m gvcr_stream.replay send --file "$data/replay-from_cut.parquet" \
  --topic "$label-b" --partitions "$partitions" 2>>"$host_log")
echo "$sent"
events_b=$(echo "$sent" | jsonfield events)
jid=$(submit "$label-b" "$label-b" "$savepoint") || fail "part 2 did not start"
restored=$(rest "/jobs/$jid/checkpoints" | jsonfield latest restored external_path)
[ "$restored" = "$savepoint" ] || fail "part 2 restored '$restored', not the savepoint"
wait_read "$label-b" "$label-b"
report "$label-b" "$events_b" "$jid"
dc tools python -m gvcr_stream.store dump --out "$data/stored-end-$label.parquet"
log dc jobmanager flink cancel "$jid"
