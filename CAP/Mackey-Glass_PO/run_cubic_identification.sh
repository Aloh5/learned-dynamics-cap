#!/usr/bin/env bash
# Show that the cubic-model orbit is the orbit of Theorem 6.1.
# Run run_newton_step_proofs.sh first with
#   MG_CANDIDATE_SOURCE=outputs_cubic_candidate/MG_cubic_five_window_candidate.mat
#   MG_STEPS_OUT=outputs_newton_steps_cubic
# The step-3 iterate is moved to the phase slice of the degree-five candidate,
# proved again with no further Newton steps, and compared with the Theorem 6.1 ball.
set -uo pipefail
script_dir="$(cd "$(dirname "$0")" && pwd)"
python_binary="${PYTHON_BINARY:-python3}"
matlab_binary="${MATLAB_BINARY:-matlab}"
intlab_dir="${INTLAB_PATH:?set INTLAB_PATH to your INTLAB installation}"
base="$script_dir/outputs_newton_steps_cubic_aligned"
d="$base/step_0"; mkdir -p "$d"

# convert the complex coefficients of the refined cubic candidate to the real
# cosine/sine layout read by fixed_parameter_candidate.py
"$python_binary" - "$script_dir" <<'PY'
import sys
import numpy as np
from scipy.io import loadmat, savemat
here = sys.argv[1]
c = loadmat(f'{here}/outputs_newton_steps_cubic/step_3/mg_fixed_parameter_candidate.mat')
u = c['u'].ravel(); n = (len(u) - 1)//2
pos = u[n + 1:]
real = np.zeros(2*200 + 1)
real[0] = u[n].real
real[1:2*n + 1:2] = 2*pos.real
real[2:2*n + 2:2] = -2*pos.imag
savemat(f'{here}/outputs_newton_steps_cubic_aligned/cubic_refined_source.mat',
        {'candidate_real_fourier': real,
         'period_candidate_physical': 2*np.pi/(0.1*c['omega'].item())})
PY

MG_CANDIDATE_SOURCE="$base/cubic_refined_source.mat" \
MG_PHASE_FROM="$script_dir/outputs_fixed_parameter/mg_fixed_parameter_candidate.mat" \
  "$python_binary" "$script_dir/fixed_parameter_candidate.py" --newton-steps 0 --output-dir "$d" > "$d/candidate.log" 2>&1
MG_FIXED_CAP_OUTPUT_DIR="$d" MG_CAP_RADIUS=auto "$matlab_binary" -batch \
  "addpath('$intlab_dir'); startintlab; run('$script_dir/proof_MG_fixed_parameter.m'); run('$script_dir/proof_MG_identify_cubic.m')" > "$d/cap.log" 2>&1
grep -E "phase-aligned|Admissible|Y <=|distance from|Error" "$d/candidate.log" "$d/cap.log"
