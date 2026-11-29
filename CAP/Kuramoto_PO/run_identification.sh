#!/usr/bin/env bash
# Prove a later Newton iterate on the phase slice of an earlier proof and check
# that its ball lies inside the earlier ball (so both proofs give the same orbit).
#
# usage: run_identification.sh SRC_DIR REF_DIR OUT_DIR TEMPORAL SPATIAL SYM RADIUS REF_RADIUS
#   SRC_DIR, REF_DIR  step directories containing ks_neumann_cap_candidate.mat;
#                     REF_DIR must also hold the scan data and certificate of a
#                     first proof run with proof_KS_general.m (no phase reference)
#   TEMPORAL, SPATIAL finite-inverse truncation
#   SYM               1 for the n+k even subspace, 0 for the full space
#   RADIUS            proof radius for SRC; REF_RADIUS is the radius proved for REF
# The domain length is read from the candidate file.
set -uo pipefail
script_dir="$(cd "$(dirname "$0")" && pwd)"
python_binary="${PYTHON_BINARY:-python3}"
matlab_binary="${MATLAB_BINARY:-matlab}"
intlab_dir="${INTLAB_PATH:?set INTLAB_PATH to your INTLAB installation}"
src="$1"; ref="$2"; out="$3"; nt="$4"; nk="$5"; sym="$6"; r="$7"; rref="$8"

mkdir -p "$out"
cp "$src/ks_neumann_cap_candidate.mat" "$out/"
flag=""; [ "$sym" = "0" ] && flag="--no-symmetry"
"$python_binary" -u "$script_dir/scan_block_proof.py" \
  --candidate "$out/ks_neumann_cap_candidate.mat" \
  --output "$out/ks_neumann_fourier_proof_data.mat" \
  --temporal-modes "$nt" --spatial-modes "$nk" $flag \
  --phase-reference "$ref/ks_neumann_cap_candidate.mat" \
  --first-proof-data "$ref/ks_neumann_fourier_proof_data.mat" > "$out/scan.log" 2>&1 || { echo "scan failed, see $out/scan.log"; exit 1; }
KS_CAP_OUTPUT_DIR="$out" KS_CAP_RADIUS="$r" \
KS_PHASE_REFERENCE="$ref/ks_neumann_cap_candidate.mat" KS_PHASE_REFERENCE_RADIUS="$rref" \
  "$matlab_binary" -batch "addpath('$intlab_dir'); startintlab; run('$script_dir/proof_KS_general.m')" > "$out/proof.log" 2>&1
grep -E "Common phase|Chosen|period enclosure|contained" "$out/proof.log"
