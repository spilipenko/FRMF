#!/usr/bin/env bash
# Driver for scripts/total_comparison.jl: runs every missing unit as its own process, so
# memory returns to the OS between units and a crash costs at most the unit in flight.
# Re-run to resume; finished units are skipped.
#
# Cheap methods first (A/B/D/DD and the constant-barrier catalogue runs before the six-FFT
# tensor ones), and the smaller stahl set before baldi, so that a failure late in the queue
# cannot cost results that were already obtainable.
set -u
cd "$(dirname "$0")/.."
LOG=${1:-/tmp/total_comparison.log}
MEMMAX=${FRMF_TC_MEMMAX:-95G}

# Never start on top of someone else's compute: a large allocation here can OOM-kill a running
# simulation, or take the host down with it. Match the EXECUTABLE name, not the command line,
# so a watcher shell mentioning "gadget" does not block us forever.
busy=$(ps -eo pid=,comm= | awk '$2 ~ /^(gadget|rockstar|arepo)/ {print}' | head -3)
if [ -n "$busy" ]; then
  echo "REFUSING TO START -- other compute is running:" | tee -a "$LOG"; echo "$busy" | tee -a "$LOG"; exit 1
fi

if systemd-run --user --scope -p MemoryMax=1G true >/dev/null 2>&1; then
  RUNNER=(systemd-run --user --scope --quiet -p MemoryMax="$MEMMAX" -p MemorySwapMax=0 --)
  echo "confining each unit to MemoryMax=$MEMMAX" | tee -a "$LOG"
else
  RUNNER=(); echo "WARNING: systemd-run --user unavailable; units run uncapped" | tee -a "$LOG"
fi

units=$(julia --project=. scripts/total_comparison.jl --status 2>/dev/null \
        | awk '/^  todo /{print $2}' | sed 's|/|:|g; s|z||3')
# the status line prints "set/ic/method zN"; rebuild the unit spec properly
units=$(julia --project=. scripts/total_comparison.jl --status 2>/dev/null \
        | awk '/^  todo /{split($2,a,"/"); z=$3; sub("z","",z); print a[1]":"a[2]":"a[3]":"z}')

# Cheap methods first: constant/st/diffusing barriers (no six-FFT tensor) before the
# deformation/esptau/odetable ones, and the smaller stahl set before baldi.
order_key() { case "$1" in *_constant:*|*_st:*|*_diffusing:*) echo 0;; *) echo 1;; esac; }
cheap=""; dear=""
for u in $units; do
  if [ "$(order_key "$u")" = "0" ]; then cheap="$cheap $u"; else dear="$dear $u"; fi
done
stahl_c=""; baldi_c=""; stahl_d=""; baldi_d=""
for u in $cheap; do case "$u" in stahl:*) stahl_c="$stahl_c $u";; *) baldi_c="$baldi_c $u";; esac; done
for u in $dear;  do case "$u" in stahl:*) stahl_d="$stahl_d $u";; *) baldi_d="$baldi_d $u";; esac; done

total=$(echo $units | wc -w); i=0
echo "=== $total unit(s) to run  $(date -Is)" | tee -a "$LOG"
for u in $stahl_c $baldi_c $stahl_d $baldi_d; do
  i=$((i+1))
  echo "=== [$i/$total] $u  $(date -Is)" | tee -a "$LOG"
  JULIA_NUM_THREADS=${JULIA_NUM_THREADS:-16} "${RUNNER[@]}" stdbuf -oL \
    julia --project=. scripts/total_comparison.jl --unit "$u" >> "$LOG" 2>&1
  rc=$?
  [ $rc -ne 0 ] && echo "unit $u FAILED rc=$rc (continuing)" | tee -a "$LOG"
done
julia --project=. scripts/total_comparison.jl --collect >> "$LOG" 2>&1
julia --project=. scripts/total_comparison.jl --status  >> "$LOG" 2>&1
echo "DRIVER_DONE $(date -Is)" | tee -a "$LOG"
