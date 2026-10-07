#!/usr/bin/env bash
# scripts/run_job_baldi_nonlocal.sh
# Driver for the Baldi et al. non-local (tanh-running f_NL) HMF survey:
# 9 amplitudes x 4 realizations x 6 redshifts at N=1024, L=64 h-1 Mpc, Method P4.
#
# Usage (from repo root):
#   setsid nohup ./scripts/run_job_baldi_nonlocal.sh > /tmp/baldi_job.log 2>&1 < /dev/null &
#   ./scripts/run_job_baldi_nonlocal.sh --status
#
# Safe to re-run at any time, including after a reboot: each (amplitude, realization,
# redshift) result is a separate completed-marked HDF5 file, so finished work is skipped.
# One Julia process per (amplitude, realization) unit, which guarantees its ~58 GiB of
# device memory is returned to the OS on exit and keeps a failure in one unit from
# aborting the rest of the survey.

set -uo pipefail          # NOT -e: a failed unit must not kill the whole sweep
cd "$(dirname "$0")/.."

export PATH="$HOME/.juliaup/bin:$PATH"
export ROCM_PATH="${ROCM_PATH:-$HOME/rocm}"
export JULIA_NUM_THREADS="${JULIA_NUM_THREADS:-8}"
export FFTW_NUM_THREADS="${FFTW_NUM_THREADS:-8}"

AMPS=(p1e4 p3e3 p1e3 p3e2 gauss m3e2 m1e3 m3e3 m1e4)
NREAL=4
JOB=scripts/job_baldi_nonlocal.jl

if [[ "${1:-}" == "--status" ]]; then
    exec julia --project=. "$JOB" --status
fi

echo "=== Baldi non-local survey: $(date) ==="
echo "host=$(hostname)  julia=$(julia --version)"
echo "JULIA_NUM_THREADS=$JULIA_NUM_THREADS  FFTW_NUM_THREADS=$FFTW_NUM_THREADS"
echo "units: ${#AMPS[@]} amplitudes x $NREAL realizations = $(( ${#AMPS[@]} * NREAL ))"
echo

failed=0
for amp in "${AMPS[@]}"; do
    for r in $(seq 1 "$NREAL"); do
        echo "---------- unit $amp r$r  ($(date +%H:%M:%S)) ----------"
        if ! julia --project=. "$JOB" "$amp" "$r"; then
            echo "!! unit $amp r$r FAILED (continuing)"
            failed=$((failed + 1))
        fi
    done
done

echo
echo "=== sweep finished: $(date), $failed failed unit(s) ==="
julia --project=. "$JOB" --status
