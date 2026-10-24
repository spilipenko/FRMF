#!/usr/bin/env bash
# Driver for scripts/bphi_scan.jl: one unit per process, resumable, memory-capped.
set -u
cd "$(dirname "$0")/.."
LOG=${1:-/tmp/bphi_scan.log}
MEMMAX=${FRMF_TC_MEMMAX:-95G}
busy=$(ps -eo pid=,comm= | awk '$2 ~ /^(gadget|rockstar|arepo|pinocchio)/ {print}' | head -3)
if [ -n "$busy" ]; then
  echo "REFUSING TO START -- other compute is running:" | tee -a "$LOG"; echo "$busy" | tee -a "$LOG"; exit 1
fi
if systemd-run --user --scope -p MemoryMax=1G true >/dev/null 2>&1; then
  RUNNER=(systemd-run --user --scope --quiet -p MemoryMax="$MEMMAX" -p MemorySwapMax=0 --)
else
  RUNNER=(); echo "WARNING: systemd-run unavailable; uncapped" | tee -a "$LOG"
fi
units=$(julia --project=. scripts/bphi_scan.jl --status 2>/dev/null | awk '/^  todo /{print $2}')
total=$(echo $units | wc -w); i=0
echo "=== $total unit(s) to run  $(date -Is)" | tee -a "$LOG"
for u in $units; do
  i=$((i+1)); echo "=== [$i/$total] $u  $(date -Is)" | tee -a "$LOG"
  JULIA_NUM_THREADS=${JULIA_NUM_THREADS:-16} "${RUNNER[@]}" stdbuf -oL \
    julia --project=. scripts/bphi_scan.jl --unit "$u" >> "$LOG" 2>&1
  [ $? -ne 0 ] && echo "unit $u FAILED (continuing)" | tee -a "$LOG"
done
julia --project=. scripts/bphi_scan.jl --status >> "$LOG" 2>&1
echo "BPHI_DONE $(date -Is)" | tee -a "$LOG"
