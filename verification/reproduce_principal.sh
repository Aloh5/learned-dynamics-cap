#!/usr/bin/env bash
# Usage: INTLAB_PATH=/licensed/intlab-v13 bash verification/reproduce_principal.sh /path/to/learned-dynamics-cap /path/to/fresh-results
# Requires Octave 9.4.0 or a requalified installation, gcc, NumPy, SciPy,
# pandas and threadpoolctl. OCTAVE_BINARY can select a local Octave executable.
set -euo pipefail
: "${INTLAB_PATH:?Set INTLAB_PATH to an initialized and qualified INTLAB v13 installation}"
repo="$(cd "$1" && pwd)"
mkdir -p "$2"
out="$(cd "$2" && pwd)"
if [ -n "$(ls -A "$out")" ]; then
  echo "Use an empty result directory." >&2
  exit 2
fi
ks="$repo/CAP/Kuramoto_PO"
mg="$repo/CAP/Mackey-Glass_PO"
verify="$repo/verification/run_verified_octave.sh"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_VERBOSE=2
mkdir -p "$out/logs" "$out/MG/first" "$out/MG/refined"
gcc -shared -fPIC -O2 -frounding-math -ffp-contract=off -o "$out/fp_environment.so" "$repo/verification/fp_environment.c" -lm
"$verify" environment >"$out/logs/interval-environment.log" 2>&1
python "$repo/verification/check_interval_diagnostics.py" "$out/logs/interval-environment.log"
cp "$mg/outputs_fixed_parameter/mg_fixed_parameter_candidate.mat" "$out/MG/first/"
cp "$mg/outputs_newton_refined/mg_fixed_parameter_candidate.mat" "$out/MG/refined/"
MG_FIXED_CAP_OUTPUT_DIR="$out/MG/first" MG_CAP_RADIUS=6e-4 "$verify" mg >"$out/logs/MG-first.log" 2>&1
MG_FIXED_CAP_OUTPUT_DIR="$out/MG/refined" MG_CAP_REFERENCE_DIR="$out/MG/first" MG_CAP_RADIUS=1.2e-12 "$verify" mg-refined >"$out/logs/MG-refined.log" 2>&1
MG_DIST_SOURCE="$repo/notebooks/mackey_glass/outputs_zero_correction/MG_zero_correction_candidate.mat" \
MG_DIST_CENTERS="$out/MG/first:$out/MG/refined" MG_DIST_OUT="$out/MG/degree5-distances.json" \
  "$verify" mg-distance >"$out/logs/MG-distances.log" 2>&1
for label in L9.024 L18.2 L22; do
  d="$out/$label"
  case "$label" in
    L9.024)
      sym=0; sym_flags=(--no-symmetry); first=1; refined=2; rad=5e-5; orders=(64 16)
      source="$ks/frozen_L9.024_M12_cubic_T51.62.npz"
      KS_LENGTH=9.023989115 python -u "$ks/newton_step_proofs_general.py" \
        --frozen "$source" --newton 96 24 --inverse 64 16 --no-symmetry --steps 2 --no-proof --output-dir "$d" \
        >"$out/logs/$label-centers.log" 2>&1 ;;
    L18.2)
      sym=1; sym_flags=(); first=2; refined=3; rad=1e-4; orders=(48 40)
      source="$ks/frozen_L18.2_M16_quadratic_T30.08.npz"
      KS_LENGTH=18.2 python -u "$ks/newton_step_proofs_general.py" \
        --frozen "$source" --newton 64 60 --inverse 48 40 --steps 3 --no-proof --output-dir "$d" \
        >"$out/logs/$label-centers.log" 2>&1 ;;
    L22)
      sym=1; sym_flags=(); first=2; refined=3; rad=1e-4; orders=(160 40)
      source="$ks/outputs_sensor_proof/sensor_frozen_candidate.npz"
      OPENBLAS_NUM_THREADS=4 python -u "$ks/newton_step_proofs.py" \
        --frozen "$source" --temporal 160 --spatial 60 --steps 3 --no-proof --output-dir "$d" \
        >"$out/logs/$label-centers.log" 2>&1 ;;
  esac
  candidate=ks_neumann_cap_candidate.mat
  proof=ks_neumann_fourier_proof_data.mat
  mkdir -p "$d/common_$refined"
  cp "$d/step_$refined/$candidate" "$d/common_$refined/$candidate"
  python -u "$repo/verification/scan_binary64.py" "$out/fp_environment.so" "$ks/scan_block_proof.py" \
    --candidate "$d/step_$first/$candidate" --output "$d/step_$first/$proof" \
    --temporal-modes "${orders[0]}" --spatial-modes "${orders[1]}" "${sym_flags[@]}" \
    >"$out/logs/$label-first-scan.log" 2>&1
  KS_CAP_OUTPUT_DIR="$d/step_$first" KS_CAP_RADIUS="$rad" "$verify" ks >"$out/logs/$label-first-proof.log" 2>&1
  python -u "$repo/verification/scan_binary64.py" "$out/fp_environment.so" "$ks/scan_block_proof.py" \
    --candidate "$d/common_$refined/$candidate" --output "$d/common_$refined/$proof" \
    --temporal-modes "${orders[0]}" --spatial-modes "${orders[1]}" "${sym_flags[@]}" \
    --phase-reference "$d/step_$first/$candidate" --first-proof-data "$d/step_$first/$proof" \
    >"$out/logs/$label-refined-scan.log" 2>&1
  KS_CAP_OUTPUT_DIR="$d/common_$refined" KS_CAP_RADIUS=1e-5 KS_PHASE_REFERENCE="$d/step_$first/$candidate" \
    KS_PHASE_REFERENCE_RADIUS="$rad" "$verify" ks >"$out/logs/$label-refined-proof.log" 2>&1
  python - "$source" "$d/frozen_for_distance.mat" <<'PY'
import sys
import numpy as np
from scipy.io import savemat
with np.load(sys.argv[1]) as frozen:
    savemat(sys.argv[2], {name:frozen[name] for name in ('velocity_time_fourier','period')})
PY
  KS_DIST_FROZEN="$d/frozen_for_distance.mat" KS_DIST_CENTERS="$d/step_$first/$candidate:$d/common_$refined/$candidate" \
    KS_DIST_SYMMETRIC="$sym" KS_DIST_OUT="$d/proxy-distances.json" "$verify" ks-distance \
    >"$out/logs/$label-distances.log" 2>&1
done
