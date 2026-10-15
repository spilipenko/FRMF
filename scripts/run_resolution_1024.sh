#!/usr/bin/env bash
# Driver for scripts/resolution_1024.jl. Runs every missing unit as its own julia process, so
# memory is fully returned between units and a crash loses at most the unit in flight. Re-run
# after a reboot to resume; finished units are skipped.
#
# Cheap units first (P1, and the smaller N) so that a failure in the memory-hungry N=1024 PR4
# units cannot cost the results that were already obtainable.
#
# Each unit runs inside a systemd scope with a memory cap. On 2026-10-15 an N=1024 PR4 unit
# triggered a GLOBAL OOM: the kernel killed julia, but it also killed the user session's
# (sd-pam), which logged out the desktop, and NetworkManager then dropped the wifi to
# "unmanaged" -- so the host fell off the network for an hour while staying up. Confining the
# job to its own cgroup means the kernel kills only this unit if it overruns, leaving the
# session and the network alone.
#
# Usage: bash scripts/run_resolution_1024.sh [logfile]
set -u
cd "$(dirname "$0")/.."
LOG=${1:-/tmp/res1024.log}
NHI=${FRMF_RES_NHI:-1024}
NLO=${FRMF_RES_NLO:-512}

# Preflight: refuse to start if someone else's compute is on the GPU. A large GTT allocation
# here can OOM-kill a running simulation, or take the host down with it.
# Match the EXECUTABLE name (ps comm), not the full command line: a watcher shell whose
# arguments merely mention "gadget" is not a running simulation, and matching those would
# refuse to start forever.
busy=$(ps -eo pid=,comm= | awk '"'"'$2 ~ /^(gadget|rockstar|arepo)/ {print}'"'"' | head -3)
if [ -n "$busy" ]; then
  echo "REFUSING TO START -- other compute is running:" | tee -a "$LOG"
  echo "$busy" | tee -a "$LOG"
  exit 1
fi

# Memory cap per unit. 123 GB total on this host; leave headroom for the desktop session.
MEMMAX=${FRMF_MEMMAX:-95G}
if systemd-run --user --scope -p MemoryMax=1G true >/dev/null 2>&1; then
  RUNNER=(systemd-run --user --scope --quiet -p MemoryMax="$MEMMAX" -p MemorySwapMax=0 --)
  echo "confining each unit to MemoryMax=$MEMMAX" | tee -a "$LOG"
else
  RUNNER=()
  echo "WARNING: systemd-run --user unavailable; units run uncapped" | tee -a "$LOG"
fi

for unit in \
  "$NLO:indep:P1:1"    "$NLO:indep:P1:2" \
  "$NLO:matched:P1:1"  "$NLO:matched:P1:2" \
  "$NHI:hi:P1:1"       "$NHI:hi:P1:2" \
  "$NLO:indep:PR4:1"   "$NLO:indep:PR4:2" \
  "$NLO:matched:PR4:1" "$NLO:matched:PR4:2" \
  "$NHI:hi:PR4:1"      "$NHI:hi:PR4:2" ; do
  echo "=== unit $unit  $(date -Is)" | tee -a "$LOG"
  JULIA_NUM_THREADS=${JULIA_NUM_THREADS:-16} "${RUNNER[@]}" stdbuf -oL \
    julia --project=. scripts/resolution_1024.jl --unit "$unit" >> "$LOG" 2>&1
  rc=$?
  [ $rc -ne 0 ] && echo "unit $unit FAILED rc=$rc (continuing)" | tee -a "$LOG"
  sleep 5
done
julia --project=. scripts/resolution_1024.jl --collect >> "$LOG" 2>&1
julia --project=. scripts/resolution_1024.jl --status  >> "$LOG" 2>&1
echo "DRIVER_DONE" | tee -a "$LOG"
