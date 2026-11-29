"""Numerical assessment of the Neumann KS station surrogate.

Section 4 diagnostics for the ell=22, M=24 FD2 station proxy (the proxy class
and data pipeline of sensor_proof_candidate.py):

1. held-out forecast from the shared endpoint of the training window;
2. fixed-model forecast ensemble over 100 independently drawn initial fields
   (100-unit burn-in in the true equation, 100-unit forecast, cumulative
   spatial-error threshold 0.5);
3. long-time attractor comparison in a PCA basis fitted to the reference;
4. maximal Lyapunov exponent estimates for the reference and the surrogate;
5. equilibrium benchmark: roots of the surrogate versus roots of the true
   48-mode sine-Galerkin field from the same starts.

Floating-point diagnostics only. Run from the repository root:
    python CAP/Kuramoto_PO/neumann_numerics.py
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
for p in (HERE, REPO_ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from dpsr.polynomial import fit_polynomial_vector_field
from ks_neumann import (simulate_velocity_sine, spatial_wavenumbers,
    nonlinear_sine_coefficients, nonlinear_sine_jacobian)
from sensor_experiment import (simulate_truth, sensor_sites, sine_matrix, finite_difference,
    NodalQuadratic, rk4, reconstruct_dst)

DT = 0.1
SURROGATE_DT = 0.005
SAVE_EVERY = int(round(DT/SURROGATE_DT))
THRESHOLD = 0.5
FORECAST = 100.0


# ------------------------------------------------------------------ helpers
def horizon_and_nrmse(truth, prediction, dt=DT, threshold=THRESHOLD):
    """Horizon H_eps from the cumulative squared spatial-RMS error, and NRMSE."""
    n = min(len(truth), len(prediction))
    e = np.sqrt(np.mean((prediction[:n] - truth[:n])**2, axis=1))
    cumulative = dt*np.cumsum(e**2)
    crossed = np.flatnonzero(cumulative > threshold)
    horizon = crossed[0]*dt if len(crossed) else (len(truth) - 1)*dt
    nrmse = np.sqrt(np.mean((prediction[:n] - truth[:n])**2))/np.std(truth)
    return float(horizon), float(nrmse), bool(len(crossed) == 0 and n == len(truth))


def true_field(config):
    kappa = spatial_wavenumbers(config)
    linear = kappa**2 - kappa**4

    def f(a):
        return linear*a - nonlinear_sine_coefficients(a, config)

    def jac(a):
        return np.diag(linear) - nonlinear_sine_jacobian(a, config)
    return f, jac


def find_roots(f, jac, starts, dedupe=1e-3, tol=1e-8, budget=600.0):
    roots, t0 = [], time.perf_counter()
    for s in starts:
        if time.perf_counter() - t0 > budget:
            break
        try:
            sol = least_squares(f, s, jac=jac, xtol=1e-13, ftol=1e-13, gtol=1e-13, max_nfev=400)
        except Exception:
            continue
        r = sol.x
        if np.linalg.norm(f(r)) < tol and all(np.linalg.norm(r - q) >= dedupe for q in roots):
            roots.append(r)
    return roots


def counts(eigs, tol=1e-5):
    re = eigs.real
    return int(np.sum(re < -tol)), int(np.sum(re > tol)), int(np.sum(np.abs(re) <= tol))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sensors', type=int, default=24)
    ap.add_argument('--ensemble', type=int, default=100)
    ap.add_argument('--output-dir', type=Path, default=HERE/'outputs_neumann_numerics')
    ap.add_argument('--skip', nargs='*', default=[], choices=['heldout', 'ensemble', 'attractor', 'lyapunov', 'equilibria'])
    ap.add_argument('--truth', type=Path, default=None,
                    help='cached reference trajectory (e.g. outputs_sensor_convergence/truth.npz) '
                         'to use the same data as the sensor sweep; otherwise regenerate it')
    args = ap.parse_args()
    out = args.output_dir; out.mkdir(parents=True, exist_ok=True)
    summary = {}

    # ---------------------------------------------------------------- fit
    t0 = time.perf_counter()
    data, config = simulate_truth(48, DT, 300., 3000.)
    if args.truth is not None:
        data = np.load(args.truth)['data']
        summary['truth_source'] = str(args.truth)
    x = sensor_sites('regular', args.sensors)
    S = sine_matrix(x, 48)                       # (M, 48): station values = a @ S.T
    Y = data @ S.T
    Ydot = finite_difference(Y, DT)
    split = int(0.7*len(Y))
    fits = []
    for lam in (0., 1e-10, 1e-8, 1e-6):
        model = fit_polynomial_vector_field(Y[:split], Ydot[:split], degree=2,
                                            regularization=lam, normalize=True)
        err = np.linalg.norm(model.predict(Y[split:]) - Ydot[split:])/np.linalg.norm(Ydot[split:])
        fits.append((float(err), lam, model))
    for err, lam, model in sorted(fits, key=lambda t: t[0]):
        f = NodalQuadratic(model)
        long_traj, bounded = rk4(f, Y[split], SURROGATE_DT, int(round(2300/SURROGATE_DT)), SAVE_EVERY)
        print('FIT', lam, err, 'bounded' if bounded else 'diverged', flush=True)
        if bounded:
            break
    else:
        raise SystemExit('every rollout diverged')
    summary['fit'] = dict(sensors=args.sensors, fd_order=2, ridge=lam, heldout_derivative_error=err,
                          training_snapshots=split, heldout_snapshots=len(Y) - split,
                          features=int(model.coefficients().shape[1]),
                          coefficients=int(model.coefficients().size),
                          heldout_error_by_ridge={str(l): e for e, l, _ in fits})
    print('fit done', time.perf_counter() - t0, flush=True)

    # ------------------------------------------------- 1. shared-endpoint forecast
    if 'heldout' not in args.skip:
        n = int(round(FORECAST/DT)) + 1
        truth = Y[split:split + n]
        pred = long_traj[:n]
        h, nrmse, _ = horizon_and_nrmse(truth, pred)
        summary['heldout_forecast'] = dict(horizon=h, nrmse=nrmse, start_time=split*DT)
        t = np.arange(n)*DT
        fig, axes = plt.subplots(3, 1, figsize=(9, 7), sharex=True)
        vmax = np.max(np.abs(truth))
        for ax, field, title in zip(axes, (truth, pred, pred - truth),
                                    ('Reference (Neumann KS, 24 stations)', 'Station surrogate', 'Error')):
            im = ax.imshow(field.T, aspect='auto', origin='lower', cmap='RdBu_r',
                           extent=[t[0], t[-1], x[0], x[-1]], vmin=-vmax, vmax=vmax)
            ax.set_ylabel('x'); ax.set_title(title, fontsize=10)
            fig.colorbar(im, ax=ax, pad=0.01)
        axes[-1].set_xlabel('t')
        fig.suptitle(f'Held-out forecast from the training endpoint: H_0.5 = {h:.1f}, NRMSE = {nrmse:.3g}')
        fig.tight_layout(); fig.savefig(out/'ks_neumann_heldout.png', dpi=180); plt.close(fig)
        print('heldout', summary['heldout_forecast'], flush=True)

    # ------------------------------------------------------ 2. forecast ensemble
    if 'ensemble' not in args.skip:
        rng = np.random.default_rng(2026)
        rows = []
        k = np.arange(1, 49)
        for case in range(args.ensemble):
            a0 = rng.standard_normal(48)*np.exp(-k/4.)*0.8
            _, vals = simulate_velocity_sine(a0, 100. + FORECAST, config)
            burn = int(round(100./DT))
            truth = vals[burn:] @ S.T
            pred, bounded = rk4(f, truth[0], SURROGATE_DT, int(round(FORECAST/SURROGATE_DT)), SAVE_EVERY)
            h, nrmse, capped = horizon_and_nrmse(truth, pred)
            rows.append(dict(case=case, completed=bounded, horizon=h, nrmse=nrmse, at_cap=capped))
            if case % 10 == 0:
                print('ensemble', case, rows[-1], flush=True)
        df = pd.DataFrame(rows); df.to_csv(out/'ensemble.csv', index=False)
        summary['ensemble'] = dict(attempted=len(df), completed=int(df.completed.sum()),
                                   at_cap_100=int(df.at_cap.sum()),
                                   horizon_median=float(df.horizon.median()), horizon_mean=float(df.horizon.mean()),
                                   horizon_min=float(df.horizon.min()),
                                   nrmse_median=float(df.nrmse.median()), nrmse_mean=float(df.nrmse.mean()),
                                   nrmse_max=float(df.nrmse.max()))
        print('ensemble', summary['ensemble'], flush=True)

    # ------------------------------------------------ 3. attractor comparison
    if 'attractor' not in args.skip:
        _, ref = simulate_velocity_sine(data[split - 1], 1000., config)
        ref = ref @ S.T
        sur, bounded = rk4(f, Y[split - 1], SURROGATE_DT, int(round(1000./SURROGATE_DT)), SAVE_EVERY)
        keep = int(round(200./DT))
        ref_k, sur_k = ref[keep:], sur[keep:]
        mean = ref_k.mean(axis=0)
        _, sv, vt = np.linalg.svd(ref_k - mean, full_matrices=False)
        explained = float(np.sum(sv[:3]**2)/np.sum(sv**2))
        ref_pc, sur_pc = (ref_k - mean) @ vt[:3].T, (sur_k - mean) @ vt[:3].T
        fig = plt.figure(figsize=(12, 5.5))
        lims = [(ref_pc[:, i].min(), ref_pc[:, i].max()) for i in range(3)]
        for j, (pc, title) in enumerate(((ref_pc, 'Reference Neumann KS'), (sur_pc, 'Station surrogate'))):
            ax = fig.add_subplot(1, 2, j + 1, projection='3d')
            ax.plot(*pc.T, lw=0.3, color='C0' if j == 0 else 'C1')
            ax.set_xlim(*lims[0]); ax.set_ylim(*lims[1]); ax.set_zlim(*lims[2])
            ax.set(xlabel='PC1', ylabel='PC2', zlabel='PC3', title=title)
            ax.view_init(elev=25, azim=-60)
        fig.suptitle(f'Neumann KS, 24 stations, t in [200, 1000]; first three PCs explain {explained:.1%} of reference variance')
        fig.tight_layout(); fig.savefig(out/'ks_neumann_attractor_comparison.png', dpi=180); plt.close(fig)
        stats = dict(explained_variance_3pc=explained, surrogate_bounded=bool(bounded),
                     reference_std=float(ref_k.std()), surrogate_std=float(sur_k.std()),
                     reference_pc_std=ref_pc.std(axis=0).tolist(), surrogate_pc_std=sur_pc.std(axis=0).tolist())
        summary['attractor'] = stats
        print('attractor', stats, flush=True)

    # ---------------------------------------------------------- 4. Lyapunov
    if 'lyapunov' not in args.skip:
        duration, eps = 300., 1e-7
        rng = np.random.default_rng(0)
        # surrogate, nodal coordinates
        d = rng.standard_normal(args.sensors); d /= np.linalg.norm(d)
        r, p = Y[split].copy(), Y[split] + eps*d
        logsum = 0.
        for _ in range(int(round(duration/DT))):
            r = rk4(f, r, SURROGATE_DT, SAVE_EVERY, SAVE_EVERY)[0][-1]
            p = rk4(f, p, SURROGATE_DT, SAVE_EVERY, SAVE_EVERY)[0][-1]
            delta = p - r; dist = np.linalg.norm(delta)
            logsum += np.log(dist/eps); p = r + eps*delta/dist
        mle_sur = logsum/duration
        # reference, sine coordinates
        d = rng.standard_normal(48); d /= np.linalg.norm(d)
        r, p = data[split].copy(), data[split] + eps*d
        logsum = 0.
        for _ in range(int(round(duration/DT))):
            r = simulate_velocity_sine(r, DT, config)[1][-1]
            p = simulate_velocity_sine(p, DT, config)[1][-1]
            delta = p - r; dist = np.linalg.norm(delta)
            logsum += np.log(dist/eps); p = r + eps*delta/dist
        mle_ref = logsum/duration
        summary['lyapunov'] = dict(duration=duration, reference=mle_ref, surrogate=mle_sur)
        print('lyapunov', summary['lyapunov'], flush=True)

    # ---------------------------------------------------------- 5. equilibria
    if 'equilibria' not in args.skip:
        rng = np.random.default_rng(42)
        starts_nodal = [np.zeros(args.sensors)]
        starts_nodal += list(Y[np.linspace(0, split - 1, 20, dtype=int)])
        starts_nodal += list(rng.uniform(Y.min(), Y.max(), size=(128, args.sensors)))
        sur_roots = find_roots(f, f.jacobian, starts_nodal)
        F, J = true_field(config)
        starts_sine = [np.r_[reconstruct_dst(s[None, :], args.sensors)[0], np.zeros(24)] for s in starts_nodal]
        true_roots = find_roots(F, J, starts_sine)
        rows = []
        for i, a in enumerate(true_roots):
            station = a @ S.T
            j = int(np.argmin([np.linalg.norm(station - r) for r in sur_roots])) if sur_roots else None
            eig_true = np.sort_complex(np.linalg.eigvals(J(a)))[::-1]
            row = dict(true_root=i, true_norm=float(np.linalg.norm(station)),
                       true_counts=counts(np.linalg.eigvals(J(a))),
                       true_leading=[complex(z) for z in sorted(np.linalg.eigvals(J(a)), key=lambda z: -z.real)[:4]])
            if j is not None:
                eig_sur = np.linalg.eigvals(f.jacobian(sur_roots[j]))
                lead_t = sorted(np.linalg.eigvals(J(a)), key=lambda z: -z.real)[:4]
                lead_s = sorted(eig_sur, key=lambda z: -z.real)[:4]
                row.update(surrogate_root=j, position_error=float(np.linalg.norm(station - sur_roots[j])),
                           surrogate_counts=counts(eig_sur),
                           surrogate_leading=[complex(z) for z in lead_s],
                           leading_spectral_error=float(np.max(np.abs(np.array(lead_t) - np.array(lead_s)))))
            rows.append(row)
        summary['equilibria'] = dict(true_roots=len(true_roots), surrogate_roots=len(sur_roots),
                                     starts=len(starts_nodal),
                                     matches=[{k: (str(v) if isinstance(v, list) else v) for k, v in r.items()} for r in rows])
        print('equilibria', json.dumps(summary['equilibria'], indent=1, default=str), flush=True)

    (out/'summary.json').write_text(json.dumps(summary, indent=2, default=str) + '\n')
    print('DONE', time.perf_counter() - t0, flush=True)


if __name__ == '__main__':
    main()
