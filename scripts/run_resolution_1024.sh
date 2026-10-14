#!/usr/bin/env bash
# Driver for scripts/resolution_1024.jl. Runs every missing unit as its own julia process, so
# memory is fully returned between units and a crash loses at most the unit in flight. Re-run
# after a reboot to resume; finished units are skipped.
#
# Cheap units first (P1, and the smaller N) so that a crash in the memory-hungry N=1024 PR4
# units cannot cost the results that were already obtainable.
#
# Usage: bash scripts/run_resolution_1024.sh [logfile]
set -u
cd "$(dirname "$0")/.."
LOG=${1:-/tmp/res1024.log}
NHI=${FRMF_RES_NHI:-1024}
NLO=${FRMF_RES_NLO:-512}

# Preflight: refuse to start if someone else's compute is on the GPU. A large GTT allocation
# here can OOM-kill a running simulation, or take the host down with it.
busy=$(pgrep -af "gadget|rockstar" | grep -v pgrep | head -3)
if [ -n "$busy" ]; then
  echo "REFUSING TO START -- other compute is running:" | tee -a "$LOG"
  echo "$busy" | tee -a "$LOG"
  exit 1
fi

for unit in \
  "$NLO:indep:P1:1"    "$NLO:indep:P1:2" \
  "$NLO:matched:P1:1"  "$NLO:matched:P1:2" \
  "$NHI:hi:P1:1"       "$NHI:hi:P1:2" \
  "$NLO:indep:PR4:1"   "$NLO:indep:PR4:2" \
  "$NLO:matched:PR4:1" "$NLO:matched:PR4:2" \
  "$NHI:hi:PR4:1"      "$NHI:hi:PR4:2" ; do
  echo "=== unit $unit  $(date -Is)" | tee -a "$LOG"
  JULIA_NUM_THREADS=${JULIA_NUM_THREADS:-16} stdbuf -oL \
    julia --project=. scripts/resolution_1024.jl --unit "$unit" >> "$LOG" 2>&1
  rc=$?
  [ $rc -ne 0 ] && echo "unit $unit FAILED rc=$rc (continuing)" | tee -a "$LOG"
  sleep 5
done
julia --project=. scripts/resolution_1024.jl --collect >> "$LOG" 2>&1
julia --project=. scripts/resolution_1024.jl --status  >> "$LOG" 2>&1
echo "DRIVER_DONE" | tee -a "$LOG"
