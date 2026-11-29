#!/usr/bin/env bash
# Run the fixed-parameter proof after k = 0..5 Newton steps in the delay equation.
# Set MG_CAP_RADIUS=auto so each step uses 1.5 times the smaller radius root.
set -uo pipefail
script_dir="$(cd "$(dirname "$0")" && pwd)"
python_binary="${PYTHON_BINARY:-python3}"
matlab_binary="${MATLAB_BINARY:-matlab}"
intlab_dir="${INTLAB_PATH:?set INTLAB_PATH to your INTLAB installation}"
out="${MG_STEPS_OUT:-$script_dir/outputs_newton_steps}"
steps="${MG_STEPS:-0 1 2 3 4 5}"
mkdir -p "$out"
for k in $steps; do
  d="$out/step_$k"; mkdir -p "$d"
  t0=$(date +%s)
  "$python_binary" "$script_dir/fixed_parameter_candidate.py" --newton-steps "$k" --output-dir "$d" > "$d/candidate.log" 2>&1
  t1=$(date +%s)
  MG_FIXED_CAP_OUTPUT_DIR="$d" MG_CAP_RADIUS=auto "$matlab_binary" -batch \
    "addpath('$intlab_dir'); startintlab; run('$script_dir/proof_MG_fixed_parameter.m')" > "$d/cap.log" 2>&1
  rc=$?
  t2=$(date +%s)
  echo "step $k: candidate $((t1-t0)) s, proof $((t2-t1)) s, matlab exit $rc" | tee -a "$out/timing.txt"
  grep -E "Admissible|Automatic|Y <=|Contraction" "$d/cap.log" | tee -a "$out/timing.txt"
done
