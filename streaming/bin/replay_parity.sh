#!/usr/bin/env bash
# One replay through the whole path, with the parity checks of docs/design.md 6.5-g:
#   events before the cut -> the job (empty state and store) -> stop with a savepoint
#   -> dump the store (compare with expected-cut) -> validation week -> the job resumed from the
#   savepoint -> dump the store (compare with expected-end).
# With KILL_AFTER=<seconds>, the task manager is killed that long into the first part and
# started again (the recovery test).
#
#   streaming/bin/replay_parity.sh <data dir inside the tools container> <label>
#   e.g. streaming/bin/replay_parity.sh /data/smoke/stream smoke-1
#
# Needs the stack up (docker compose up -d in streaming/) and, in <data dir>, the replay files
# and expected windows of scripts/stream_data.py. Prints one JSON line per step; the comparison
# itself runs in the main environment (scripts/stream_data.py compare).
set -euo pipefail
cd "$(dirname "$0")/.."
data=$1
label=$2
partitions=${PARTITIONS:-4}
kill_after=${KILL_AFTER:-}
job=/opt/venv/lib/python3.12/site-packages/gvcr_stream/job.py
dc() { docker compose exec -T "$@"; }
expected_clicks() {  # clicks the store must have counted at that point
  dc tools python -c "import json; print(json.load(open('$data/expected-$1.json'))['clicks'])"
}
running_job() { dc jobmanager flink list 2>/dev/null | awk '/RUNNING/ {print $4}'; }
stored_clicks() {  # the sum of the stored click counts, read from the store itself
  dc tools python - <<EOF
import valkey
from gvcr_stream.window import decode
c = valkey.Valkey(host="valkey")
total, keys = 0, []
for k in c.scan_iter(match="s:*", count=10000):
    keys.append(k)
    if len(keys) == 10000:
        total += sum(decode(v).count for v in c.mget(keys)); keys = []
if keys:
    total += sum(decode(v).count for v in c.mget(keys))
print(total)
EOF
}
wait_for_clicks() {  # until the store's windows count every click of the part
  local want=$1 have
  for _ in $(seq 1 2880); do
    have=$(stored_clicks)
    [ "$have" -ge "$want" ] && return 0
    sleep 5
  done
  echo "timed out at $have of $want clicks" >&2
  return 1
}

for j in $(running_job); do dc jobmanager flink cancel "$j" >/dev/null; done
dc valkey valkey-cli FLUSHALL >/dev/null

# Part 1: the events before the cut, from an empty state.
dc tools python -m gvcr_stream.replay --file "$data/replay-before_cut.parquet" \
  --topic "$label-a" --partitions "$partitions" 2>/dev/null
dc jobmanager flink run -d -py "$job" -- --topic "$label-a" --run "$label-a" >/dev/null 2>&1
if [ -n "$kill_after" ]; then
  sleep "$kill_after"
  docker compose kill taskmanager >/dev/null 2>&1
  sleep 5
  docker compose start taskmanager >/dev/null 2>&1
  echo "{\"killed_task_manager_after_s\": $kill_after}"
fi
wait_for_clicks "$(expected_clicks cut)"
jid=$(running_job)
savepoint=$(dc jobmanager flink stop --savepointPath /savepoints "$jid" 2>/dev/null \
  | sed -n 's/.*Savepoint completed. Path: //p')
echo "{\"savepoint\": \"$savepoint\"}"
dc tools python -m gvcr_stream.store dump --out "$data/stored-cut-$label.parquet"
dc tools python -m gvcr_stream.store stats --run "$label-a"

# Part 2: the validation week, resumed from the savepoint on a fresh topic.
dc tools python -m gvcr_stream.replay --file "$data/replay-from_cut.parquet" \
  --topic "$label-b" --partitions "$partitions" 2>/dev/null
dc jobmanager flink run -d -s "$savepoint" --allowNonRestoredState -py "$job" -- \
  --topic "$label-b" --run "$label-b" >/dev/null 2>&1
wait_for_clicks "$(expected_clicks end)"
dc tools python -m gvcr_stream.store dump --out "$data/stored-end-$label.parquet"
dc tools python -m gvcr_stream.store stats --run "$label-b"
for j in $(running_job); do dc jobmanager flink cancel "$j" >/dev/null; done
