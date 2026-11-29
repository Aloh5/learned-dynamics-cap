"""neumann_numerics.py for any domain length, FD order and polynomial degree.
Ensemble initial states are random (default) or on the reference attractor
(--ensemble-mode attractor); Lyapunov exponents are estimated from two nearby
trajectories over long runs.

Run from CAP/Kuramoto_PO with KS_LENGTH set, e.g.
  KS_LENGTH=18.2 python neumann_numerics_general.py --sensors 16 --fd-order 4 \
     --truth outputs_sensor_convergence_L18.2/truth.npz --output-dir outputs_numerics_L18.2
Floating-point diagnostics only.
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
from scipy.optimize import least_squares
HERE = Path(__file__).resolve().parent; REPO_ROOT = HERE.parents[1]
for p in (HERE, REPO_ROOT):
    if str(p) not in sys.path: sys.path.insert(0, str(p))
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from dpsr.polynomial import fit_polynomial_vector_field
from ks_neumann import NeumannKSConfig, simulate_velocity_sine, spatial_wavenumbers, nonlinear_sine_coefficients, nonlinear_sine_jacobian
from sensor_experiment import sensor_sites, sine_matrix, nodal_model, rk4, reconstruct_dst, L
from sensor_spectral_candidate import finite_difference

DT, SURROGATE_DT, THRESHOLD, FORECAST, TRUTH_MODES = 0.1, 0.005, 0.5, 100.0, 48
SAVE_EVERY = int(round(DT/SURROGATE_DT))


def horizon_and_nrmse(truth, prediction, dt=DT, threshold=THRESHOLD):
    n = min(len(truth), len(prediction)); e = np.sqrt(np.mean((prediction[:n] - truth[:n])**2, axis=1))
    cumulative = dt*np.cumsum(e**2); crossed = np.flatnonzero(cumulative > threshold)
    horizon = crossed[0]*dt if len(crossed) else (len(truth) - 1)*dt
    nrmse = np.sqrt(np.mean((prediction[:n] - truth[:n])**2))/np.std(truth)
    return float(horizon), float(nrmse), bool(len(crossed) == 0 and n == len(truth))


def true_field(config):
    kappa = spatial_wavenumbers(config); linear = kappa**2 - kappa**4
    return (lambda a: linear*a - nonlinear_sine_coefficients(a, config)), (lambda a: np.diag(linear) - nonlinear_sine_jacobian(a, config))


def find_roots(f, jac, starts, dedupe=1e-3, tol=1e-8, budget=900.0):
    roots, t0 = [], time.perf_counter()
    for s in starts:
        if time.perf_counter() - t0 > budget: break
        try: sol = least_squares(f, s, jac=jac, xtol=1e-13, ftol=1e-13, gtol=1e-13, max_nfev=400)
        except Exception: continue
        r = sol.x
        if np.linalg.norm(f(r)) < tol and all(np.linalg.norm(r - q) >= dedupe for q in roots): roots.append(r)
    return roots


def counts(eigs, tol=1e-5):
    re = eigs.real; return int(np.sum(re < -tol)), int(np.sum(re > tol)), int(np.sum(np.abs(re) <= tol))


def two_trajectory_lyapunov(step_ref, step_sur, x_ref0, y_sur0, duration, eps=1e-7, seed=0, dims=None):
    """Benettin-type estimate from two nearby trajectories, renormalized every DT."""
    rng = np.random.default_rng(seed); out = {}
    for name, step, x0 in (('reference', step_ref, x_ref0), ('surrogate', step_sur, y_sur0)):
        d = rng.standard_normal(len(x0)); d /= np.linalg.norm(d); r, p = x0.copy(), x0 + eps*d; logsum = 0.; running = []
        n = int(round(duration/DT))
        for i in range(1, n + 1):
            r = step(r); p = step(p); delta = p - r; dist = np.linalg.norm(delta)
            if not np.isfinite(dist) or dist == 0: break
            logsum += np.log(dist/eps); p = r + eps*delta/dist
            if i % int(round(100/DT)) == 0: running.append((i*DT, logsum/(i*DT)))
        out[name] = dict(estimate=logsum/(n*DT), running=running)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sensors', type=int, required=True); ap.add_argument('--fd-order', type=int, default=2); ap.add_argument('--degree', type=int, default=2)
    ap.add_argument('--truth', type=Path, required=True); ap.add_argument('--output-dir', type=Path, required=True)
    ap.add_argument('--ensemble', type=int, default=100); ap.add_argument('--ensemble-mode', choices=['random', 'attractor'], default='random')
    ap.add_argument('--lyapunov-duration', type=float, default=2000.)
    ap.add_argument('--skip', nargs='*', default=[], choices=['heldout', 'ensemble', 'attractor', 'lyapunov', 'equilibria'])
    args = ap.parse_args(); out = args.output_dir; out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter(); summary = dict(length=L, truth_source=str(args.truth), ensemble_mode=args.ensemble_mode)
    config = NeumannKSConfig(interval_length=L, spatial_modes=TRUTH_MODES, full_grid_nodes=192, output_dt=DT)
    data = np.load(args.truth)['data']
    x = sensor_sites('regular', args.sensors); S = sine_matrix(x, TRUTH_MODES); Y = data @ S.T
    Ydot = finite_difference(Y, DT, args.fd_order); split = int(0.7*len(Y)); fits = []
    for lam in (0., 1e-10, 1e-8, 1e-6):
        model = fit_polynomial_vector_field(Y[:split], Ydot[:split], degree=args.degree, regularization=lam, normalize=True)
        err = np.linalg.norm(model.predict(Y[split:]) - Ydot[split:])/np.linalg.norm(Ydot[split:]); fits.append((float(err), lam, model))
    for err, lam, model in sorted(fits, key=lambda t: t[0]):
        f = nodal_model(model, args.degree)
        long_traj, bounded = rk4(f, Y[split], SURROGATE_DT, int(round(2300/SURROGATE_DT)), SAVE_EVERY)
        print('FIT', lam, err, 'bounded' if bounded else 'diverged', flush=True)
        if bounded: break
    else: raise SystemExit('every rollout diverged')
    model.save(out/'model.npz')
    summary['fit'] = dict(sensors=args.sensors, fd_order=args.fd_order, degree=args.degree, ridge=lam, heldout_derivative_error=err,
                          training_snapshots=split, heldout_snapshots=len(Y) - split, features=int(model.coefficients().shape[1]),
                          coefficients=int(model.coefficients().size), heldout_error_by_ridge={str(l): e for e, l, _ in fits},
                          rollout_std_ratio=float(np.std(long_traj[3000:])/np.std(Y)))
    print('fit done', time.perf_counter() - t0, flush=True)

    if 'heldout' not in args.skip:
        n = int(round(FORECAST/DT)) + 1; truth = Y[split:split + n]; pred = long_traj[:n]
        h, nrmse, _ = horizon_and_nrmse(truth, pred); summary['heldout_forecast'] = dict(horizon=h, nrmse=nrmse, start_time=split*DT, length=FORECAST)
        np.savez(out/'heldout_forecast.npz', truth=truth, prediction=pred, stations=x)
        t = np.arange(n)*DT; fig, axes = plt.subplots(3, 1, figsize=(9, 7), sharex=True); vmax = np.max(np.abs(truth))
        for ax, field, title in zip(axes, (truth, pred, pred - truth), (f'Reference (ell={L:.3f}, {args.sensors} stations)', 'Station proxy', 'Error')):
            im = ax.imshow(field.T, aspect='auto', origin='lower', cmap='RdBu_r', extent=[t[0], t[-1], x[0], x[-1]], vmin=-vmax, vmax=vmax)
            ax.set_ylabel('x'); ax.set_title(title, fontsize=10); fig.colorbar(im, ax=ax, pad=0.01)
        axes[-1].set_xlabel('t'); fig.suptitle(f'Validation forecast from the training endpoint: H_0.5 = {h:.1f}, NRMSE = {nrmse:.3g}')
        fig.tight_layout(); fig.savefig(out/'heldout.png', dpi=180); plt.close(fig); print('heldout', summary['heldout_forecast'], flush=True)

    if 'ensemble' not in args.skip:
        rng = np.random.default_rng(2026); rows = []; k = np.arange(1, TRUTH_MODES + 1)
        if args.ensemble_mode == 'attractor':
            # states on the attractor: continue the reference trajectory beyond the data window
            spacing = 150.
            _, cont = simulate_velocity_sine(data[-1], 100. + spacing*args.ensemble, config)
            starts = [cont[int(round((100. + spacing*i)/DT))] + 1e-3*rng.standard_normal(TRUTH_MODES)*np.exp(-k/4.) for i in range(args.ensemble)]
        else:
            starts = [rng.standard_normal(TRUTH_MODES)*np.exp(-k/4.)*0.8 for _ in range(args.ensemble)]
        for case, a0 in enumerate(starts):
            _, vals = simulate_velocity_sine(a0, 100. + FORECAST, config); burn = int(round(100./DT)); truth = vals[burn:] @ S.T
            pred, bounded = rk4(f, truth[0], SURROGATE_DT, int(round(FORECAST/SURROGATE_DT)), SAVE_EVERY)
            h, nrmse, capped = horizon_and_nrmse(truth, pred)
            rows.append(dict(case=case, completed=bounded, horizon=h, nrmse=nrmse, at_cap=capped, truth_std=float(np.std(truth))))
            if case % 10 == 0: print('ensemble', case, rows[-1], flush=True)
        df = pd.DataFrame(rows); df.to_csv(out/'ensemble.csv', index=False)
        summary['ensemble'] = dict(attempted=len(df), completed=int(df.completed.sum()), at_cap_100=int(df.at_cap.sum()),
                                   horizon_median=float(df.horizon.median()), horizon_mean=float(df.horizon.mean()), horizon_min=float(df.horizon.min()),
                                   nrmse_median=float(df.nrmse.median()), nrmse_mean=float(df.nrmse.mean()), nrmse_max=float(df.nrmse.max()),
                                   truth_std_median=float(df.truth_std.median()), data_std=float(np.std(Y)))
        print('ensemble', summary['ensemble'], flush=True)

    if 'attractor' not in args.skip:
        _, ref = simulate_velocity_sine(data[split - 1], 1000., config); ref = ref @ S.T
        sur, bounded = rk4(f, Y[split - 1], SURROGATE_DT, int(round(1000./SURROGATE_DT)), SAVE_EVERY)
        keep = int(round(200./DT)); ref_k, sur_k = ref[keep:], sur[keep:]; mean = ref_k.mean(axis=0)
        _, sv, vt = np.linalg.svd(ref_k - mean, full_matrices=False); explained = float(np.sum(sv[:3]**2)/np.sum(sv**2))
        ref_pc, sur_pc = (ref_k - mean) @ vt[:3].T, (sur_k - mean) @ vt[:3].T
        np.savez(out/'attractor_pcs.npz', reference=ref_pc, surrogate=sur_pc, explained=explained)
        fig = plt.figure(figsize=(12, 5.5)); lims = [(ref_pc[:, i].min(), ref_pc[:, i].max()) for i in range(3)]
        for j, (pc, title) in enumerate(((ref_pc, 'Reference'), (sur_pc, 'Station proxy'))):
            ax = fig.add_subplot(1, 2, j + 1, projection='3d'); ax.plot(*pc.T, lw=0.3, color='C0' if j == 0 else 'C1')
            ax.set_xlim(*lims[0]); ax.set_ylim(*lims[1]); ax.set_zlim(*lims[2]); ax.set(xlabel='PC1', ylabel='PC2', zlabel='PC3', title=title); ax.view_init(elev=25, azim=-60)
        fig.suptitle(f'ell={L:.3f}, {args.sensors} stations, t in [200,1000]; first three PCs explain {explained:.1%}'); fig.tight_layout(); fig.savefig(out/'attractor_comparison.png', dpi=180); plt.close(fig)
        summary['attractor'] = dict(explained_variance_3pc=explained, surrogate_bounded=bool(bounded), reference_std=float(ref_k.std()), surrogate_std=float(sur_k.std()),
                                    reference_pc_std=ref_pc.std(axis=0).tolist(), surrogate_pc_std=sur_pc.std(axis=0).tolist())
        print('attractor', summary['attractor'], flush=True)

    if 'lyapunov' not in args.skip:
        step_ref = lambda r: simulate_velocity_sine(r, DT, config)[1][-1]
        step_sur = lambda r: rk4(f, r, SURROGATE_DT, SAVE_EVERY, SAVE_EVERY)[0][-1]
        ly = two_trajectory_lyapunov(step_ref, step_sur, data[split].copy(), Y[split].copy(), args.lyapunov_duration)
        summary['lyapunov'] = dict(duration=args.lyapunov_duration, method='two trajectories, separation 1e-7 renormalized every 0.1 time units',
                                   reference=ly['reference']['estimate'], surrogate=ly['surrogate']['estimate'],
                                   reference_running=ly['reference']['running'], surrogate_running=ly['surrogate']['running'])
        print('lyapunov', summary['lyapunov']['reference'], summary['lyapunov']['surrogate'], flush=True)

    if 'equilibria' not in args.skip:
        rng = np.random.default_rng(42); starts_nodal = [np.zeros(args.sensors)] + list(Y[np.linspace(0, split - 1, 20, dtype=int)])
        starts_nodal += list(rng.uniform(Y.min(), Y.max(), size=(128, args.sensors)))
        sur_roots = find_roots(f, f.jacobian, starts_nodal); F, J = true_field(config)
        starts_sine = [np.r_[reconstruct_dst(s[None, :], args.sensors)[0], np.zeros(TRUTH_MODES - args.sensors)] for s in starts_nodal]
        true_roots = find_roots(F, J, starts_sine); rows = []
        for i, a in enumerate(true_roots):
            station = a @ S.T; j = int(np.argmin([np.linalg.norm(station - r) for r in sur_roots])) if sur_roots else None
            ev_t = np.linalg.eigvals(J(a)); lead_t = sorted(ev_t, key=lambda z: -z.real)[:4]
            row = dict(true_root=i, true_norm=float(np.linalg.norm(station)), true_counts=counts(ev_t), true_leading=[str(complex(z)) for z in lead_t])
            if j is not None:
                ev_s = np.linalg.eigvals(f.jacobian(sur_roots[j])); lead_s = sorted(ev_s, key=lambda z: -z.real)[:4]
                row.update(surrogate_root=j, position_error=float(np.linalg.norm(station - sur_roots[j])), surrogate_counts=counts(ev_s),
                           surrogate_leading=[str(complex(z)) for z in lead_s], leading_spectral_error=float(np.max(np.abs(np.array(lead_t) - np.array(lead_s)))),
                           unstable_count_matches=bool(counts(ev_t)[1] == counts(ev_s)[1]))
            rows.append(row)
        summary['equilibria'] = dict(true_roots=len(true_roots), surrogate_roots=len(sur_roots), starts=len(starts_nodal), matches=rows)
        print('equilibria', len(true_roots), len(sur_roots), flush=True)
    (out/'summary.json').write_text(json.dumps(summary, indent=2, default=str) + '\n'); print('DONE', time.perf_counter() - t0, flush=True)


if __name__ == '__main__':
    main()
