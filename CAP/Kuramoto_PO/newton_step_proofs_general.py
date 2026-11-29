"""Same as newton_step_proofs.py, for any domain length and optionally on the
full space instead of the n+k even subspace. Usage, from CAP/Kuramoto_PO
(needs MATLAB, and INTLAB_PATH set):
  KS_LENGTH=9.023989115 python newton_step_proofs_general.py --frozen frozen.npz \
      --no-symmetry --newton 96 24 --inverse 64 16 --steps 3 --output-dir outputs_proofs_L9.024
The frozen file holds velocity_time_fourier (complex, centered) and period.
"""
import argparse, json, os, subprocess, sys, time
from pathlib import Path
import numpy as np, pandas as pd
from scipy.io import savemat
from scipy.linalg import solve as scipy_solve
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
L = float(os.environ['KS_LENGTH'])
from ks_neumann import (NeumannKSConfig, collocation_residual, nonlinear_sine_jacobian, spatial_wavenumbers,
    temporal_differentiation_matrix, time_fourier_coefficients, time_values_from_fourier, oversampled_residual)
from scan_block_proof import project_half_shift_symmetry
Q_SCALE = np.pi/L


def cap_norm(f, coefficients):
    m = (len(coefficients) - 1)//2; v = coefficients/Q_SCALE; pos = v[m + 1:]
    return abs(f) + np.sum(np.abs(v[m].real)) + np.sum(np.abs(2*pos.real) + np.abs(2*pos.imag))


def pad(c, temporal, spatial):
    out = np.zeros((2*temporal + 1, spatial), complex); m = (len(c) - 1)//2; k = min(spatial, c.shape[1])
    out[temporal - m:temporal + m + 1, :k] = c[:, :k]; return out


def newton_iterates(candidate, period, temporal, spatial, steps, symmetric):
    config = NeumannKSConfig(interval_length=L, spatial_modes=spatial, full_grid_nodes=max(128, 4*spatial))
    values = time_values_from_fourier(project_half_shift_symmetry(pad(candidate, temporal, spatial), symmetric))
    frequency = 2*np.pi/period; n, m = values.shape; D = temporal_differentiation_matrix(n)
    reference, tangent = values.copy(), D @ values
    diagonal = spatial_wavenumbers(config)**4 - spatial_wavenumbers(config)**2
    for iteration in range(steps + 1):
        F = collocation_residual(values, frequency, config)
        yield iteration, values.copy(), frequency, float(np.max(np.abs(F)))
        if iteration == steps: return
        t = time.perf_counter()
        J = np.zeros((n*m + 1, n*m + 1)); eye = np.eye(m)
        for t1 in range(n):
            rows = slice(t1*m, (t1 + 1)*m)
            for t2 in range(n):
                if D[t1, t2] != 0.0: J[rows, t2*m:(t2 + 1)*m] = frequency*D[t1, t2]*eye
        for tt, state in enumerate(values):
            J[tt*m:(tt + 1)*m, tt*m:(tt + 1)*m] += np.diag(diagonal) + nonlinear_sine_jacobian(state, config)
        J[:n*m, -1] = (D @ values).ravel(); J[-1, :n*m] = tangent.ravel()
        rhs = -np.r_[F.ravel(), np.sum((values - reference)*tangent)]
        step = scipy_solve(J, rhs, overwrite_a=True, check_finite=False); del J
        dv = step[:-1].reshape(n, m)
        print(f'  step {iteration}->{iteration+1}: |dv|_cap = {cap_norm(step[-1]/Q_SCALE**2, time_fourier_coefficients(dv)):.3e}, {time.perf_counter()-t:.1f}s', flush=True)
        values, frequency = values + dv, frequency + step[-1]


def run_proof(step_dir, matlab, intlab, inverse, symmetric, radius, timeout=7200):
    env = dict(os.environ, KS_CAP_OUTPUT_DIR=str(step_dir), KS_CAP_RADIUS=radius, OPENBLAS_NUM_THREADS='2', VECLIB_MAXIMUM_THREADS='2')
    cmd = [sys.executable, '-u', str(HERE/'scan_block_proof.py'), '--candidate', str(step_dir/'ks_neumann_cap_candidate.mat'),
           '--output', str(step_dir/'ks_neumann_fourier_proof_data.mat'), '--temporal-modes', str(inverse[0]), '--spatial-modes', str(inverse[1])]
    if not symmetric: cmd.append('--no-symmetry')
    t = time.perf_counter(); scan = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=timeout)
    (step_dir/'scan.log').write_text(scan.stdout + scan.stderr); scan_s = time.perf_counter() - t
    if scan.returncode != 0: return dict(stage='scan', returncode=scan.returncode, scan_seconds=scan_s, tail=scan.stderr[-800:])
    t = time.perf_counter()
    proof = subprocess.run([matlab, '-batch', f"addpath('{intlab}'); startintlab; run('{HERE/'proof_KS_general.m'}')"], env=env, capture_output=True, text=True, timeout=timeout)
    (step_dir/'proof.log').write_text(proof.stdout + proof.stderr)
    return dict(stage='matlab', returncode=proof.returncode, scan_seconds=scan_s, matlab_seconds=time.perf_counter() - t)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--frozen', type=Path, required=True); ap.add_argument('--output-dir', type=Path, required=True)
    ap.add_argument('--steps', type=int, default=3); ap.add_argument('--no-symmetry', action='store_true')
    ap.add_argument('--newton', type=int, nargs=2, default=(96, 24), help='Newton/center truncation (temporal, spatial)')
    ap.add_argument('--inverse', type=int, nargs=2, default=(64, 16), help='finite inverse truncation (temporal, spatial)')
    ap.add_argument('--radius', default='1e-5'); ap.add_argument('--no-proof', action='store_true')
    ap.add_argument('--matlab', default=os.environ.get('MATLAB_BINARY', 'matlab'))
    ap.add_argument('--intlab', default=os.environ.get('INTLAB_PATH'), help='INTLAB directory (default $INTLAB_PATH)')
    args = ap.parse_args(); symmetric = not args.no_symmetry
    if not args.no_proof and not args.intlab:
        ap.error('set INTLAB_PATH or pass --intlab')
    out = args.output_dir.resolve(); out.mkdir(parents=True, exist_ok=True)
    frozen = np.load(args.frozen); candidate = frozen['velocity_time_fourier']; period = float(frozen['period'])
    print(f'L={L} frozen candidate {candidate.shape}, period {period:.6f}, symmetric={symmetric}', flush=True)
    Tn, Kn = args.newton; config = NeumannKSConfig(interval_length=L, spatial_modes=Kn, full_grid_nodes=max(128, 4*Kn))
    rows = []
    for k, values, frequency, residual in newton_iterates(candidate, period, Tn, Kn, args.steps, symmetric):
        coefficients = project_half_shift_symmetry(time_fourier_coefficients(values), symmetric)
        _, over = oversampled_residual(time_values_from_fourier(coefficients), frequency, config)
        row = dict(step=k, period=2*np.pi/frequency, newton_residual_max=residual, oversampled_residual_max=float(np.max(np.abs(over))),
                   oversampled_residual_rms=float(np.sqrt(np.mean(over**2))),
                   distance_to_frozen=float(cap_norm(2*np.pi/period/Q_SCALE**2 - frequency/Q_SCALE**2, pad(candidate, Tn, Kn) - coefficients)))
        print('ITERATE', json.dumps(row), flush=True)
        step_dir = out/f'step_{k}'; step_dir.mkdir(exist_ok=True)
        savemat(step_dir/'ks_neumann_cap_candidate.mat', dict(frequency=frequency, period=2*np.pi/frequency, velocity_time_fourier=coefficients,
                velocity_time_values=time_values_from_fourier(coefficients), reference_time_values=time_values_from_fourier(coefficients),
                interval_length=L, extension_length=2*L, spatial_modes=Kn, temporal_modes=Tn, newton_corrections=k,
                true_system_optimizer_calls=k, candidate_origin='station_proxy_plain_newton_steps'))
        if not args.no_proof:
            row.update(run_proof(step_dir, args.matlab, args.intlab, args.inverse, symmetric, args.radius))
            summary = step_dir/'ks_neumann_cap_summary.csv'
            if summary.exists():
                s = pd.read_csv(summary).iloc[0]
                for key in ('Y', 'alpha', 'Z2', 'discriminant', 'radius_lower', 'radius_upper', 'pde_proof_success', 'true_period_lower', 'true_period_upper'):
                    row[key] = s[key]
            print('PROOF', json.dumps({a: (b.item() if isinstance(b, np.generic) else b) for a, b in row.items()}), flush=True)
        rows.append(row); pd.DataFrame(rows).to_csv(out/'newton_step_proofs.csv', index=False)
        if residual < 1e-13: break
    print('DONE', flush=True)


if __name__ == '__main__':
    main()
