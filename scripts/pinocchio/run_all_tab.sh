#!/usr/bin/env bash
# PINOCCHIO on the TABULATED-P(k) Baldi ICs (3 variants x 8 seeds), the re-run of the
# 2026-09-27 study. Idempotent: finished realisations are skipped, so it resumes.
#
# Writes to runs_tab/ and kdens_tab/; the original runs/ and kdens/ are left untouched.
set -u
ROOT=/home/sergey/work/gadget-runs/pinocchio
ICS=/home/sergey/work/FRMF-sims/ICs_tab
PK=$ROOT/Pk_frmf_tab_s8_0834_z0.dat
BIN=/home/sergey/work/pinocchio/src/pinocchio.x
LOG=${1:-/tmp/pin_tab.log}
NAMES=""
for v in baldi_tab_gaussian baldi_tab_fnl_tanh_p1e4 baldi_tab_fnl_tanh_m1e4; do
  for s in 1 2 3 4 5 6 7 8; do NAMES="$NAMES ${v}_s${s}"; done
done
export PATH=/usr/lib64/openmpi/bin:$PATH OMP_NUM_THREADS=2
mkdir -p $ROOT/kdens_tab $ROOT/runs_tab
i=0; tot=$(echo $NAMES | wc -w)
for n in $NAMES; do
  i=$((i+1)); d=$ROOT/runs_tab/$n
  if [ -f "$d/pinocchio.0.0000.$n.catalog.out" ]; then
    echo "$(date '+%F %T') [$i/$tot] $n already done" | tee -a "$LOG"; continue
  fi
  k=$ROOT/kdens_tab/$n.kdens
  if [ ! -s "$k" ]; then
    echo "$(date '+%F %T') [$i/$tot] $n: white noise -> delta(k)" | tee -a "$LOG"
    (cd /home/sergey/work/FRMF && JULIA_NUM_THREADS=16 julia --project=. \
        scripts/wn_to_pinocchio_kdensity.jl $ICS/$n.h5 $k 100.0 $PK) >> "$LOG" 2>&1 \
      || { echo "$n: conversion FAILED" | tee -a "$LOG"; continue; }
  fi
  mkdir -p $d; cd $d
  # outputs_tab, NOT the old `outputs`: that file lists the ORIGINAL snapshot redshifts
  # (4.3852, 3.1429, 1.4513, ...), while the tabulated gadget runs output at
  # 4.99898, 2.99992, 1.49935, 0. Only z=0 coincided, and z=5 was off by 10% in (1+z) --
  # which at the exponential tail is a large error in n(M).
  ln -sf $PK .; ln -sf $ROOT/outputs_tab outputs
  sed -e "s/@RUN@/$n/" -e 's/@SEED@/486604/' $ROOT/parameter_file_tab.template > parameter_file
  # RELATIVE path: PINOCCHIO's 100-char line buffer truncates the absolute one (100 chars
  # exactly for these names) and parses the leftover "s" as a tag. We cd into $d above.
  echo "ExternalKDensityFile   ../../kdens_tab/$n.kdens" >> parameter_file
  echo "$(date '+%F %T') [$i/$tot] $n: running pinocchio" | tee -a "$LOG"
  t0=$(date +%s)
  mpirun -n 16 $BIN parameter_file > run.log 2>&1
  rc=$?; t=$(( $(date +%s) - t0 ))
  nh=$(grep -vc '^#' $d/pinocchio.0.0000.$n.catalog.out 2>/dev/null || echo 0)
  echo "$(date '+%F %T') [$i/$tot] $n: rc=$rc, ${t}s, $nh haloes at z=0" | tee -a "$LOG"
done
echo "PIN_TAB_DONE $(date -Is)" | tee -a "$LOG"
