# Helpers shared by bin/replay_parity.sh and bin/latency_grid.sh; sourced, not run. They expect
# the caller to be in streaming/ and to set: job (the job file in the image), host_log (a log
# file on this host), exec_mode (process or thread), checkpoint_ms.

dc() { docker compose exec -T "$@"; }
log() { "$@" >>"$host_log" 2>&1; }
fail() { echo "{\"error\": \"$1\"}"; exit 1; }
running_job() { dc jobmanager flink list 2>>"$host_log" | awk '/RUNNING/ {print $4}'; }
rest() { curl -sf "http://127.0.0.1:8081$1"; }  # the web UI, published on this host only
jsonfield() { python3 -c "import json,sys; d=json.load(sys.stdin); print(d$(printf '["%s"]' "$@"))"; }
lag() { dc tools python -m gvcr_stream.replay lag --topic "$1" --group "gvcr-$2" | jsonfield lag; }

sample_pending() {  # job id, file: every 5 s until killed, the time (us) and the Kafka records the
                    # job's source has not read yet, summed over its subtasks (KafkaSource's
                    # pendingRecords; "null" until the source reports it). The web UI refreshes
                    # metrics every 10 s (metrics.fetcher.update-interval), so that is the
                    # resolution.
  local jid=$1 file=$2
  while true; do
    rest "/jobs/$jid" | python3 -c "
import json, sys, time, urllib.request
base = 'http://127.0.0.1:8081/jobs/$jid/vertices/'
v = next(v for v in json.load(sys.stdin)['vertices'] if v['name'].startswith('Source'))
names = [m['id'] for m in json.load(urllib.request.urlopen(base + v['id'] + '/subtasks/metrics'))
         if m['id'].endswith('pendingRecords')]
total = None
if names:
    got = json.load(urllib.request.urlopen(
        base + v['id'] + '/subtasks/metrics?agg=sum&get=' + ','.join(names)))
    total = sum(m['sum'] for m in got)
print(time.time_ns() // 1000, 'null' if total is None else int(total))" >>"$file" 2>/dev/null \
      || true
    sleep 5
  done
}

sample_flink() {  # job id, file: every 5 s until killed, one line of bin/flink_sample.py
  while true; do
    python3 bin/flink_sample.py "$1" >>"$2" 2>/dev/null || true
    sleep 5
  done
}

cancel_jobs() { for j in $(running_job); do log dc jobmanager flink cancel "$j"; done; }

submit() {  # topic, run, savepoint or "", job arguments...: start the job, print its id once its
            # tasks run
  local topic=$1 run=$2 savepoint=$3 args=() jid
  shift 3
  [ -n "$savepoint" ] && args=(-s "$savepoint" --allowNonRestoredState)
  log dc jobmanager flink run -d ${args[@]+"${args[@]}"} -py "$job" -- --topic "$topic" \
    --run "$run" --checkpoint-ms "$checkpoint_ms" --conf "python.execution-mode=$exec_mode" "$@"
  for _ in $(seq 1 120); do
    jid=$(running_job)
    if [ -n "$jid" ] && rest "/jobs/$jid" | python3 -c "
import json,sys; d=json.load(sys.stdin); sys.exit(any(v['status']!='RUNNING' for v in d['vertices']))"
    then echo "$jid"; return 0; fi
    sleep 1
  done
  return 1
}

restored_from() { rest "/jobs/$1/checkpoints" | jsonfield latest restored external_path; }

restore_store() {  # snapshot file in the Valkey volume: load it into a restarted Valkey
  log dc valkey cp "/data/$1" /data/dump.rdb
  log docker compose restart valkey
  for _ in $(seq 1 600); do  # a large snapshot loads for a while; PING answers LOADING until then
    [ "$(dc valkey valkey-cli ping 2>/dev/null)" = PONG ] && return 0
    sleep 1
  done
  fail "the store did not come back"
}
