#!/usr/bin/env bash
# PINOCCHIO b_phi ladder: p1e4 / m1e4 at sigma_8 +/- 5% (s8P050 = +, s8M050 = -), 4 seeds,
# on the sigma_8-displaced tabulated-P(k) white-noise ICs (results/ics_bphi). CPU-only (MPI).
# Idempotent: finished realisations are skipped.
set -u
ROOT=/home/spilipenko/work/gadget-runs/pinocchio
ICS=/home/spilipenko/work/FRMF/results/ics_bphi
BIN=/home/spilipenko/work/pinocchio/src/pinocchio.x
LOG=${1:-/tmp/pin_bphi.log}
export PATH=/usr/lib64/openmpi/bin:$PATH
export OMP_NUM_THREADS=2
export LD_LIBRARY_PATH=$HOME/local/lib:${LD_LIBRARY_PATH:-}
mkdir -p $ROOT/kdens_bphi $ROOT/runs_bphi
NAMES=""
for v in p1e4 m1e4; do
  for tag in s8M050 s8P050; do
    for s in 1 2 3 4; do NAMES="$NAMES ${v}_${tag}_s${s}"; done
  done
done
i=0; tot=$(echo $NAMES | wc -w)
for n in $NAMES; do
  i=$((i+1))
  case "$n" in
    *s8P050*) PK=$ROOT/Pk_frmf_tab_s8_0877_z0.dat ;;
    *)        PK=$ROOT/Pk_frmf_tab_s8_0793_z0.dat ;;
  esac
  d=$ROOT/runs_bphi/$n
  if [ -f "$d/pinocchio.0.0000.$n.catalog.out" ]; then
    echo "$(date '+%F %T') [$i/$tot] $n already done" | tee -a "$LOG"; continue
  fi
  k=$ROOT/kdens_bphi/$n.kdens
  if [ ! -s "$k" ]; then
    echo "$(date '+%F %T') [$i/$tot] $n: white noise -> delta(k) ($(basename $PK))" | tee -a "$LOG"
    (cd /home/spilipenko/work/FRMF && JULIA_NUM_THREADS=16 julia --project=. \
        scripts/wn_to_pinocchio_kdensity.jl $ICS/baldi_tab_fnl_tanh_${n}.h5 $k 100.0 $PK) >> "$LOG" 2>&1 \
      || { echo "$n: conversion FAILED" | tee -a "$LOG"; continue; }
  fi
  mkdir -p $d; cd $d
  ln -sf $PK .
  ln -sf $ROOT/outputs_tab outputs
  sed -e "s/@RUN@/$n/" -e 's/@SEED@/486604/' $ROOT/parameter_file_tab.template \
    | sed "s|Pk_frmf_tab_s8_0834_z0.dat|$(basename $PK)|" > parameter_file
  echo "ExternalKDensityFile   ../../kdens_bphi/$n.kdens" >> parameter_file
  echo "$(date '+%F %T') [$i/$tot] $n: running pinocchio" | tee -a "$LOG"
  t0=$(date +%s)
  mpirun -n 16 $BIN parameter_file > run.log 2>&1
  rc=$?; t=$(( $(date +%s) - t0 ))
  nh=$(grep -vc '^#' $d/pinocchio.0.0000.$n.catalog.out 2>/dev/null || echo 0)
  echo "$(date '+%F %T') [$i/$tot] $n: rc=$rc, ${t}s, $nh haloes at z=0" | tee -a "$LOG"
done
echo "PIN_BPHI_DONE $(date -Is)" | tee -a "$LOG"
