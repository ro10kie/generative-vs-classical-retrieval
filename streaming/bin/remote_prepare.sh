#!/usr/bin/env bash
# From this checkout to the measurement host (docs/design.md, 6.5-i): the committed streaming/
# code of HEAD, the replay files (full and smoke), the host setup, and the image build.
#   streaming/bin/remote_prepare.sh <host address>     # from the repository root
# SSH_KEY names the private key file (default ~/.ssh/gvcr-loadtest.pem); SSH_USER the login
# (ubuntu). The host's files go to ~/gvcr: streaming/, data/stream/, data/smoke/stream/, COMMIT.
set -euo pipefail
host=$1
key=${SSH_KEY:-$HOME/.ssh/gvcr-loadtest.pem}
user=${SSH_USER:-ubuntu}
ssh_opts=(-i "$key" -o StrictHostKeyChecking=accept-new -o ServerAliveInterval=30)
remote() { ssh "${ssh_opts[@]}" "$user@$host" "$@"; }

[ -z "$(git status --porcelain -- streaming)" ] || { echo "streaming/ has uncommitted changes"; exit 1; }
commit=$(git rev-parse --short HEAD)
echo "code: streaming/ at $commit"
git archive --format=tar HEAD streaming | remote "rm -rf gvcr/streaming && mkdir -p gvcr \
  && tar -x -C gvcr && echo $commit > gvcr/COMMIT"
remote "bash gvcr/streaming/bin/host_setup.sh"

for dir in data/smoke/stream data/stream; do
  remote "mkdir -p gvcr/$dir"
  files=("$dir"/replay-before_cut.parquet "$dir"/replay-from_cut.parquet)
  [ -f "$dir"/replay-week1.parquet ] && files+=("$dir"/replay-week1.parquet)  # the recovery test
  rsync -a --partial --progress -e "ssh ${ssh_opts[*]}" "${files[@]}" "$user@$host:gvcr/$dir/"
done
# The tools container writes into data/ as the login user (compose.yaml, GVCR_UID).
remote "cd gvcr/streaming && sudo docker build --pull -t gvcr-flink -f docker/flink/Dockerfile ."
echo "ready: ssh to $host, then in ~/gvcr/streaming:"
echo "  GVCR_UID=\$(id -u) GVCR_GID=\$(id -g) GVCR_SLOTS=8 GVCR_TM_MEMORY=12g docker compose up -d"
