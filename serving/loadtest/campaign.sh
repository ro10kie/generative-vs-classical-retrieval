#!/usr/bin/env bash
# Interleaved load-test campaign (docs/design.md, 6.4-f), on the load-test host: run.sh for each
# configuration (a serving image and its serve options) in turn, REPEATS rounds, the order rotated
# each round, so that drift of the machine over the campaign falls on every configuration alike.
# One output folder per configuration and round: <out>/<label>-r<round>.
#
#   campaign.sh <out> <model dir> <requests.jsonl> "<rates>" "<label>=<image> [serve options]" ...
#
# Paths are as the containers see them: $DATA (default ~/data) is mounted at /data. DURATION,
# WARMUP, WRK_THREADS, WRK_CONNECTIONS and HTTP_THREADS pass through to run.sh.
#   e.g. campaign.sh /data/loadtest/click /data/serving/<export> /data/serving/requests-click.jsonl \
#          "2000 4000" "base=gvcr-serving:abc1234 --batch-workers 6" "opt=gvcr-serving:def5678 --batch-workers 6"
set -euo pipefail
OUT=$1; MODEL=$2; REQUESTS=$3; RATES=$4; shift 4
REPEATS=${REPEATS:-3}
DATA=${DATA:-$HOME/data}
CONFIGS=("$@")
N=${#CONFIGS[@]}
for ((r = 1; r <= REPEATS; r++)); do
  for ((j = 0; j < N; j++)); do
    spec=${CONFIGS[$(( (j + r - 1) % N ))]}
    label=${spec%%=*}
    rest=${spec#*=}
    image=${rest%% *}
    opts=""
    if [[ "$rest" == *" "* ]]; then opts=${rest#* }; fi
    echo "== round $r/$REPEATS: $label ($image $opts) $(date -u +%T)"
    # shellcheck disable=SC2086  # opts holds several words on purpose
    docker run --rm --network host --user "$(id -u):$(id -g)" -v "$DATA:/data" \
      -e DURATION -e WARMUP -e WRK_THREADS -e WRK_CONNECTIONS -e HTTP_THREADS \
      "$image" loadtest.sh "$MODEL" "$REQUESTS" "$OUT/$label-r$r" "$RATES" $opts
  done
done
