#!/usr/bin/env bash
# Driver for scripts/fc_scan.jl: one unit per process, resumable, memory-capped.
set -u
cd "$(dirname "$0")/.."
LOG=${1:-/tmp/fc_scan.log}
MEMMAX=${FRMF_TC_MEMMAX:-95G}
busy=$(ps -eo pid=,comm= | awk '$2 ~ /^(gadget|rockstar|arepo)/ {print}' | head -3)
if [ -n "$busy" ]; then
  echo "REFUSING TO START -- other compute is running:" | tee -a "$LOG"; echo "$busy" | tee -a "$LOG"; exit 1
fi
if systemd-run --user --scope -p MemoryMax=1G true >/dev/null 2>&1; then
  RUNNER=(systemd-run --user --scope --quiet -p MemoryMax="$MEMMAX" -p MemorySwapMax=0 --)
else
  RUNNER=(); echo "WARNING: systemd-run unavailable; uncapped" | tee -a "$LOG"
fi
units=$(julia --project=. scripts/fc_scan.jl --status 2>/dev/null | awk '/^  todo /{print $2}')
total=$(echo $units | wc -w); i=0
echo "=== $total unit(s) to run  $(date -Is)" | tee -a "$LOG"
# stahl before baldi: fewer realizations, so results arrive sooner if the run is interrupted
for u in $(echo "$units" | grep '^stahl') $(echo "$units" | grep '^baldi'); do
  i=$((i+1)); echo "=== [$i/$total] $u  $(date -Is)" | tee -a "$LOG"
  JULIA_NUM_THREADS=${JULIA_NUM_THREADS:-16} "${RUNNER[@]}" stdbuf -oL \
    julia --project=. scripts/fc_scan.jl --unit "$u" >> "$LOG" 2>&1
  [ $? -ne 0 ] && echo "unit $u FAILED (continuing)" | tee -a "$LOG"
done
julia --project=. scripts/fc_scan.jl --status >> "$LOG" 2>&1
echo "DRIVER_DONE $(date -Is)" | tee -a "$LOG"
