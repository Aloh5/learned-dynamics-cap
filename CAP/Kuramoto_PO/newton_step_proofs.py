"""Attempt the Neumann KS certificate after each plain Newton step.

Starts from the frozen M=24 station candidate that produced the certified
orbit (outputs_sensor_proof/sensor_frozen_candidate.npz), applies plain Newton
to the phase-augmented true collocation equation at a fixed truncation, and
after every step (including step 0, the uncorrected candidate) pads the iterate
to the proof resolution (160 temporal, 60 spatial modes), regenerates the
finite inverse and tail scan, and runs the INTLAB proof. Records Y, alpha and
Z2 at each step.

Usage (from the repository root; needs MATLAB, and INTLAB_PATH set):
    python CAP/Kuramoto_PO/newton_step_proofs.py --steps 5
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import savemat
from scipy.linalg.lapack import dgesv

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from ks_neumann import (NeumannKSConfig, collocation_residual, nonlinear_sine_jacobian,
    spatial_wavenumbers, temporal_differentiation_matrix, time_fourier_coefficients,
    time_values_from_fourier, oversampled_residual)
from scan_block_proof import project_half_shift_symmetry
from sensor_experiment import cap_norm, Q_SCALE
from sensor_proof_candidate import pad

PROOF_TEMPORAL, PROOF_SPATIAL = 160, 60


def newton_iterates(candidate, period, temporal, spatial, steps):
    """Plain Newton (full steps, no damping) at fixed truncation; yields each iterate."""
    config = NeumannKSConfig(spatial_modes=spatial, full_grid_nodes=max(128, 4*spatial))
    values = time_values_from_fourier(project_half_shift_symmetry(pad(candidate, temporal, spatial)))
    frequency = 2*np.pi/period
    n, m = values.shape
    D = temporal_differentiation_matrix(n)
    reference, tangent = values.copy(), D @ values
    diagonal = spatial_wavenumbers(config)**4 - spatial_wavenumbers(config)**2
    for iteration in range(steps + 1):
        F = collocation_residual(values, frequency, config)
        yield iteration, values.copy(), frequency, float(np.max(np.abs(F)))
        if iteration == steps:
            return
        # Dense Jacobian assembled block by block (no kron temporary), so that
        # the proof resolution (160, 60), a 19261^2 matrix, fits in memory.
        J = np.zeros((n*m + 1, n*m + 1), order="F")
        eye = np.eye(m)
        for t1 in range(n):
            rows = slice(t1*m, (t1 + 1)*m)
            for t2 in range(n):
                if D[t1, t2] != 0.0:
                    J[rows, t2*m:(t2 + 1)*m] = frequency*D[t1, t2]*eye
        for t, state in enumerate(values):
            J[t*m:(t + 1)*m, t*m:(t + 1)*m] += np.diag(diagonal) + nonlinear_sine_jacobian(state, config)
        J[:n*m, -1] = (D @ values).ravel()
        J[-1, :n*m] = tangent.ravel()
        rhs = -np.r_[F.ravel(), np.sum((values - reference)*tangent)]
        # Explicit LAPACK call because SciPy 1.17's high-level solver
        # copies even a Fortran-contiguous matrix with overwrite_a=True.
        factors, _, step, info = dgesv(J, rhs, overwrite_a=True, overwrite_b=True)
        if info != 0:
            raise np.linalg.LinAlgError(f"Dense Newton solve failed: DGESV info={info}")
        del factors, J
        dv = step[:-1].reshape(n, m)
        print(f'  step {iteration}->{iteration+1}: |dv|_cap = '
              f'{cap_norm(step[-1]/Q_SCALE**2, time_fourier_coefficients(dv)):.3e}', flush=True)
        values, frequency = values + dv, frequency + step[-1]


def run_proof(step_dir, matlab, intlab, timeout=3600):
    env = dict(os.environ, KS_CAP_OUTPUT_DIR=str(step_dir), OPENBLAS_NUM_THREADS='1',
               VECLIB_MAXIMUM_THREADS='1')
    scan = subprocess.run([sys.executable, '-u', str(HERE/'scan_block_proof.py'),
                           '--candidate', str(step_dir/'ks_neumann_cap_candidate.mat'),
                           '--output', str(step_dir/'ks_neumann_fourier_proof_data.mat')],
                          env=env, capture_output=True, text=True, timeout=timeout)
    (step_dir/'scan.log').write_text(scan.stdout + scan.stderr)
    if scan.returncode != 0:
        return dict(stage='scan', returncode=scan.returncode, tail=scan.stderr[-800:])
    cmd = f"addpath('{intlab}'); startintlab; run('{HERE/'proof_KS_sensor_refined.m'}')"
    proof = subprocess.run([matlab, '-batch', cmd], env=env, capture_output=True, text=True,
                           timeout=timeout)
    (step_dir/'proof.log').write_text(proof.stdout + proof.stderr)
    return dict(stage='matlab', returncode=proof.returncode)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--steps', type=int, default=5)
    ap.add_argument('--temporal', type=int, default=64)
    ap.add_argument('--spatial', type=int, default=40)
    ap.add_argument('--frozen', type=Path, default=HERE/'outputs_sensor_proof'/'sensor_frozen_candidate.npz')
    ap.add_argument('--output-dir', type=Path, default=HERE/'outputs_newton_steps')
    ap.add_argument('--matlab', default=os.environ.get('MATLAB_BINARY', 'matlab'))
    ap.add_argument('--intlab', default=os.environ.get('INTLAB_PATH'), help='INTLAB directory (default $INTLAB_PATH)')
    ap.add_argument('--no-proof', action='store_true', help='only run Newton and save candidates')
    args = ap.parse_args()
    if not args.no_proof and not args.intlab:
        ap.error('set INTLAB_PATH or pass --intlab')
    out = args.output_dir.resolve(); out.mkdir(parents=True, exist_ok=True)  # MATLAB needs absolute paths
    frozen = np.load(args.frozen)
    candidate = frozen['velocity_time_fourier']
    period = float(frozen['period'])
    print(f'frozen candidate: {candidate.shape}, period {period:.6f}', flush=True)
    proof_config = NeumannKSConfig(spatial_modes=PROOF_SPATIAL, full_grid_nodes=4*PROOF_SPATIAL)

    rows = []
    for k, values, frequency, residual in newton_iterates(candidate, period, args.temporal,
                                                          args.spatial, args.steps):
        coefficients = project_half_shift_symmetry(pad(time_fourier_coefficients(values),
                                                       PROOF_TEMPORAL, PROOF_SPATIAL))
        padded_values = time_values_from_fourier(coefficients)
        _, over = oversampled_residual(padded_values, frequency, proof_config)
        row = dict(step=k, period=2*np.pi/frequency, newton_residual_max=residual,
                   padded_residual_max=float(np.max(np.abs(over))),
                   padded_residual_rms=float(np.sqrt(np.mean(over**2))))
        print('ITERATE', json.dumps(row), flush=True)
        step_dir = out/f'step_{k}'; step_dir.mkdir(exist_ok=True)
        savemat(step_dir/'ks_neumann_cap_candidate.mat', dict(
            frequency=frequency, period=2*np.pi/frequency, velocity_time_fourier=coefficients,
            velocity_time_values=padded_values, reference_time_values=padded_values,
            interval_length=22., extension_length=44., spatial_modes=PROOF_SPATIAL,
            temporal_modes=PROOF_TEMPORAL, newton_corrections=k,
            true_system_optimizer_calls=k, candidate_origin='sensor_surrogate_plain_newton_steps'))
        if not args.no_proof:
            status = run_proof(step_dir, args.matlab, args.intlab)
            row.update(status)
            summary = step_dir/'ks_neumann_cap_summary.csv'
            if summary.exists():
                s = pd.read_csv(summary).iloc[0]
                for key in ('Y', 'alpha', 'Z2', 'discriminant', 'radius_lower', 'radius_upper',
                            'finite_galerkin_proof_success', 'pde_proof_success'):
                    row[key] = s[key]
            print('PROOF', json.dumps({k_: (v if not isinstance(v, np.generic) else v.item())
                                       for k_, v in row.items()}), flush=True)
        rows.append(row)
        pd.DataFrame(rows).to_csv(out/'newton_step_proofs.csv', index=False)
        if residual < 1e-12:
            break
    print('DONE', flush=True)


if __name__ == '__main__':
    main()
