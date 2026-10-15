#!/usr/bin/env bash
# Emit Ginnungagap main_*.ini driver files for a set of white-noise ICs, by templating an
# existing main_*.ini from the same pipeline. Only three fields differ per run:
#   [ICs]   Box          box size in Mpc/h
#   [WN]    wnStartFile  the white-noise HDF5 file (no path)
#   [files] velPrefix    output prefix
# Everything else (powerSpectrumFileName, zInit, meshes, submit template) is inherited from the
# template, so this cannot silently diverge from how the previous runs were configured.
#
# Writes only files that do not already exist, so it can never clobber an existing run's config.
#
# Usage:
#   scripts/make_ginnungagap_ini.sh <template.ini> <outdir> <box> <name1> [<name2> ...]
# where each <name> is a white-noise file basename without the .h5, e.g. stahl_tab_gaussian_s1.
set -eu
[ $# -ge 4 ] || { echo "usage: $0 <template.ini> <outdir> <box> <name> [<name>...]"; exit 1; }
TEMPLATE=$1; OUTDIR=$2; BOX=$3; shift 3
[ -f "$TEMPLATE" ] || { echo "template not found: $TEMPLATE"; exit 1; }
mkdir -p "$OUTDIR"

for name in "$@"; do
  out="$OUTDIR/main_${name}.ini"
  if [ -e "$out" ]; then echo "  skip (exists): $(basename "$out")"; continue; fi
  sed -e "s|^Box = .*|Box = ${BOX}|" \
      -e "s|^wnStartFile = .*|wnStartFile = ${name}.h5|" \
      -e "s|^velPrefix = .*|velPrefix = g9p_${name}|" \
      "$TEMPLATE" > "$out"
  # verify the three substitutions actually landed; a template whose field names differ would
  # otherwise produce a config silently inheriting the wrong box or input file
  ok=1
  grep -q "^Box = ${BOX}\$"                  "$out" || { echo "  ERROR Box not set in $out"; ok=0; }
  grep -q "^wnStartFile = ${name}.h5\$"      "$out" || { echo "  ERROR wnStartFile not set in $out"; ok=0; }
  grep -q "^velPrefix = g9p_${name}\$"       "$out" || { echo "  ERROR velPrefix not set in $out"; ok=0; }
  [ $ok -eq 1 ] && echo "  wrote $(basename "$out")" || { rm -f "$out"; exit 1; }
done
echo "INI_DONE"
