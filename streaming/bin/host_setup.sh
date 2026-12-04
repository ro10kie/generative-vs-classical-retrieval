#!/usr/bin/env bash
# Prepare the measurement host (Ubuntu 24.04, x86-64) for the streaming runs (docs/design.md,
# 6.5-i and 6.5-j): Docker with Compose, and a record of the machine. Run on the host with sudo
# rights; bin/remote_prepare.sh calls it.
#   bash streaming/bin/host_setup.sh            # from ~/gvcr
set -euo pipefail
cd "$(dirname "$0")/../.."
sudo apt-get update -q
sudo apt-get install -y -q docker.io docker-compose-v2 python3 curl rsync
sudo usermod -aG docker "$USER"   # takes effect at the next login

{
  echo "date: $(date -u +%FT%TZ)"
  echo "commit: $(cat COMMIT 2>/dev/null || echo unknown)"
  echo "instance_type: $(curl -sf -m 2 -H "X-aws-ec2-metadata-token: $(curl -sf -m 2 -X PUT \
    http://169.254.169.254/latest/api/token -H 'X-aws-ec2-metadata-token-ttl-seconds: 60')" \
    http://169.254.169.254/latest/meta-data/instance-type || echo unknown)"
  echo "cpu: $(lscpu | sed -n 's/^Model name: *//p')"
  echo "vcpus: $(nproc)"
  echo "memory_gib: $(awk '/MemTotal/ {printf "%.1f", $2 / 1048576}' /proc/meminfo)"
  # CVE-2026-114938 affects JDKs on x86-64 CPUs with AVX-512 VBMI (6.5-j).
  echo "avx512vbmi: $(grep -q avx512vbmi /proc/cpuinfo && echo yes || echo no)"
  echo "kernel: $(uname -r)"
  echo "docker: $(sudo docker version --format '{{.Server.Version}}')"
  echo "disk_free_gib: $(df -BG --output=avail "$HOME" | tail -1 | tr -dc 0-9)"
} | tee machine.txt
