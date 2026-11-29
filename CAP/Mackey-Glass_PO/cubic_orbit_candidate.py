"""Periodic orbit of the cubic Mackey-Glass proxy, lifted to a delay-consistent
scalar waveform as for the degree-five proxy. Floating point only.

1. load the cubic proxy (results/equilibria/mackey_glass_model.npz) and check it
   against a fresh single-window fit (lambda=1e-4, kappa=1);
2. for the single-window and five-window cubic proxies: integrate, scan close
   returns and refine periodic orbits by single shooting, also shooting from the
   delay-coordinate state of the degree-five candidate;
3. for each orbit: sample x(t), fit 40 harmonics, solve the delay-consistent
   least squares problem (384 nodes), and compare with the degree-five candidate;
4. export each waveform in the format read by fixed_parameter_candidate.py;
5. histogram figure of a long cubic-proxy run (figures/mg_distribution_comparison.png).
"""
import json, sys, time
from pathlib import Path
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares
from scipy.io import savemat, loadmat
from scipy.spatial import cKDTree
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]; sys.path.insert(0, str(ROOT))
from dpsr.polynomial import fit_polynomial_vector_field, PolynomialModel
from dpsr.systems import generate_mackey_glass_euler, build_delay_embedding
from dpsr.dynamics import rk4_step, model_rhs

OUT = HERE/'outputs_cubic_candidate'; OUT.mkdir(exist_ok=True)
DT, DELAY, DIM = 0.1, 4.5, 6
BOUNDS = (0.15, 1.65)
NU = 1.01


def log(*a):
    print(*a, flush=True)


# ---------------------------------------------------------------- data/model
t0 = time.perf_counter()
_, data = generate_mackey_glass_euler(dt=DT, t_max=5000.0)
lag = int(round(DELAY/DT))
X_train = build_delay_embedding(data, 1170, 4170, lag, DIM)
X_test = build_delay_embedding(data, 15000, 25000, lag, DIM)
refit = fit_polynomial_vector_field(X_train, np.gradient(X_train, DT, axis=0, edge_order=2),
                                    degree=3, regularization=1e-4, normalize=True, degree_weight=1.0)
model = PolynomialModel.load(ROOT/'results/equilibria/mackey_glass_model.npz')
coef_diff = float(np.max(np.abs(refit.coefficients() - model.coefficients())))
log('cubic model reproduced, max coefficient difference', coef_diff)
rhs = lambda s: model_rhs(model, s)


def safe_rollout(x0, n):
    traj = np.zeros((n + 1, DIM)); traj[0] = x0
    for i in range(1, n + 1):
        traj[i] = rk4_step(model, traj[i-1], DT)
        if not np.all(np.isfinite(traj[i])) or np.any(traj[i] < BOUNDS[0]) or np.any(traj[i] > BOUNDS[1]):
            return traj[:i]
    return traj


def scan_recurrences(traj, min_period=15., max_period=80., stride=5, neighbors=240, max_candidates=80):
    idx = np.arange(0, len(traj), stride); sampled = traj[idx]
    scale = np.std(sampled, axis=0); std = (sampled - sampled.mean(0))/scale
    tree = cKDTree(std); dist, nb = tree.query(std, k=min(neighbors + 1, len(std)), workers=-1)
    lo, hi = int(round(min_period/DT)), int(round(max_period/DT)); raw = []
    for a, (dr, nr) in enumerate(zip(dist, nb)):
        s = int(idx[a])
        for d, b in zip(dr[1:], nr[1:]):
            e = int(idx[int(b)]); lagn = e - s
            if lo <= lagn <= hi: raw.append((float(d), s, e))
    raw.sort(); rows = []
    for d, s, e in raw:
        T = (e - s)*DT
        if any(abs(s - r['start']) <= 20 and abs(T - r['period']) <= 2 for r in rows): continue
        seg = traj[s:e+1]; err = float(np.linalg.norm(traj[e] - traj[s]))
        diam = float(np.max(np.linalg.norm(seg - seg[0], axis=1)))
        rows.append(dict(start=s, end=e, period=T, standardized_distance=d, return_error=err,
                         relative_return_error=err/(diam + 1e-12)))
        if len(rows) >= max_candidates: break
    rows.sort(key=lambda r: (r['relative_return_error'], r['standardized_distance']))
    return rows


def endpoint(state, period, max_abs=3.0):
    sol = solve_ivp(lambda t, s: rhs(s), (0., float(period)), np.asarray(state, float), method='DOP853',
                    t_eval=[float(period)], rtol=1e-9, atol=1e-11, max_step=0.1)
    if not sol.success or sol.y.shape[1] == 0 or not np.all(np.isfinite(sol.y[:, -1])) or np.max(np.abs(sol.y[:, -1])) > max_abs:
        return np.full(DIM, np.nan)
    return sol.y[:, -1]


def shoot(reference, period_guess, window=(0.7, 1.3), max_nfev=80):
    reference = np.asarray(reference, float); tangent = rhs(reference)
    sscale = max(np.linalg.norm(reference - reference.mean()), 1e-8); tscale = max(sscale*np.linalg.norm(tangent), 1e-10)
    x0 = np.r_[reference, np.log(period_guess)]
    lower = np.r_[np.full(DIM, 0.), np.log(window[0]*period_guess)]; upper = np.r_[np.full(DIM, 2.), np.log(window[1]*period_guess)]
    def res(p):
        s, T = p[:-1], float(np.exp(p[-1])); e = endpoint(s, T)
        if not np.all(np.isfinite(e)): return np.full(DIM + 1, 1e6)
        return np.r_[(e - s)/sscale, np.dot(s - reference, tangent)/tscale]
    r = least_squares(res, x0, bounds=(lower, upper), max_nfev=max_nfev, xtol=1e-10, ftol=1e-10, gtol=1e-10, x_scale='jac')
    s, T = r.x[:-1], float(np.exp(r.x[-1])); e = endpoint(s, T)
    defect = float(np.linalg.norm(e - s)/max(np.linalg.norm(s - s.mean()), 1e-12))
    return dict(state=s, period=T, closure=defect, converged=bool(r.success and defect < 1e-8 and np.linalg.norm(rhs(s)) > 1e-6), nfev=int(r.nfev))


def fourier_design(phases, H):
    D = np.empty((len(phases), 2*H + 1)); D[:, 0] = 1; k = np.arange(1, H + 1); ang = 2*np.pi*phases[:, None]*k[None, :]
    D[:, 1::2] = np.cos(ang); D[:, 2::2] = np.sin(ang); return D


def fourier_derivative_design(phases, H):
    D = np.zeros((len(phases), 2*H + 1)); k = np.arange(1, H + 1); ang = 2*np.pi*phases[:, None]*k[None, :]; w = 2*np.pi*k[None, :]
    D[:, 1::2] = -w*np.sin(ang); D[:, 2::2] = w*np.cos(ang); return D


def sample_orbit(state, period, n=4096):
    times = np.linspace(0., period, n, endpoint=False)
    sol = solve_ivp(lambda t, s: rhs(s), (0., period), state, method='DOP853', t_eval=times, rtol=1e-11, atol=1e-13, max_step=0.03)
    assert sol.success and sol.y.shape[1] == n
    return times, sol.y[0]


def delay_consistent_refinement(seed_coefficients, period_guess, harmonics=40, node_count=384):
    """refine_on_surrogate_delay_manifold from notebooks/mackey_glass/mg_surrogate_orbit_construction.ipynb."""
    n = 2*harmonics + 1; seed = np.zeros(n); seed[:min(n, len(seed_coefficients))] = seed_coefficients[:n]
    phases = (np.arange(node_count) + 0.317)/node_count
    seed_wave = fourier_design(phases, harmonics) @ seed
    seed_tan = fourier_derivative_design(phases, harmonics) @ seed/period_guess
    dscale = max(float(np.sqrt(np.mean(seed_tan**2))), 1e-4)
    pscale = max(float(np.linalg.norm(seed_tan)*np.std(seed_wave)), 1e-8)
    mscale = max(float(np.std(seed_wave)), 1e-8)
    seed_energy = float(np.mean((seed_wave - seed_wave.mean())**2)); escale = max(seed_energy, 1e-8)
    x0 = np.r_[seed, np.log(period_guess)]
    lower = np.r_[np.full(n, -np.inf), np.log(0.95*period_guess)]; upper = np.r_[np.full(n, np.inf), np.log(1.05*period_guess)]
    def res(p):
        c, T = p[:-1], float(np.exp(p[-1])); cols, ders = [], []
        for j in range(DIM):
            ph = phases - j*DELAY/T
            cols.append(fourier_design(ph, harmonics) @ c); ders.append(fourier_derivative_design(ph, harmonics) @ c/T)
        S = np.column_stack(cols); Sd = np.column_stack(ders)
        eq = (Sd - model.predict(S)).ravel()/dscale
        w = S[:, 0]
        return np.r_[eq, np.dot(w - seed_wave, seed_tan)/pscale, (w.mean() - seed_wave.mean())/mscale,
                     (np.mean((w - w.mean())**2) - seed_energy)/escale]
    t = time.perf_counter()
    r = least_squares(res, x0, bounds=(lower, upper), max_nfev=50, xtol=2e-12, ftol=2e-12, gtol=2e-12, x_scale='jac')
    el = time.perf_counter() - t
    full = res(r.x)
    return r.x[:-1], float(np.exp(r.x[-1])), float(np.sqrt(np.mean(full[:-3]**2))), int(r.nfev), el, len(full), len(x0)


def complex_coefficients(real):
    H = (len(real) - 1)//2; pos = (real[1::2] - 1j*real[2::2])/2
    return np.r_[pos.conj()[::-1], real[0], pos]  # k=-H..H


def nu_norm(c):
    H = (len(c) - 1)//2; return float(np.sum(np.abs(c)*NU**np.abs(np.arange(-H, H + 1))))


def aligned_distance(real_a, Ta, real_b, Tb):
    """|omega_a-omega_b| + min over phase shifts of ||u_a - u_b||_nu (scaled frequencies 20 pi / T)."""
    ca, cb = complex_coefficients(real_a), complex_coefficients(real_b); H = (len(ca) - 1)//2; k = np.arange(-H, H + 1)
    best = min((nu_norm(ca - cb*np.exp(1j*k*s)), s) for s in np.linspace(0, 2*np.pi, 4096, endpoint=False))
    from scipy.optimize import minimize_scalar
    f = lambda s: nu_norm(ca - cb*np.exp(1j*k*s))
    m = minimize_scalar(f, bracket=(best[1] - 2*np.pi/4096, best[1], best[1] + 2*np.pi/4096))
    return abs(20*np.pi/Ta - 20*np.pi/Tb) + float(m.fun), float(m.fun), float(m.x)


# ------------------------------------------------- orbit search and lift
# Two cubic proxies: the single-window model above, and the five-window
# model (windows [117,417),[700,1000),[1100,1400),[2700,3000),[3100,3400),
# lambda=5e-5, kappa=1) that seeded the degree-five construction.
WINDOWS = [(117., 417.), (700., 1000.), (1100., 1400.), (2700., 3000.), (3100., 3400.)]
blocks = [build_delay_embedding(data, int(round(a/DT)), int(round(b/DT)), lag, DIM) for a, b in WINDOWS]
five = fit_polynomial_vector_field(np.vstack(blocks), np.vstack([np.gradient(b, DT, axis=0, edge_order=2) for b in blocks]),
                                   degree=3, regularization=5e-5, normalize=True, degree_weight=1.0)
cand = loadmat(ROOT/'notebooks/mackey_glass/outputs_zero_correction/MG_zero_correction_candidate.mat')
c5 = cand['candidate_real_fourier'].ravel(); T5 = float(cand['period_candidate_physical'].item()); real5 = c5[:81]
state5 = np.array([fourier_design(np.array([-j*DELAY/T5]), 40)[0] @ real5 for j in range(DIM)])
summary = dict(coefficient_reproduction_error=coef_diff, degree5_period=T5, models={})
for label, mdl in (('cubic_single_window', model), ('cubic_five_window', five)):
    model = mdl; rhs = lambda s: model_rhs(model, s)
    traj = safe_rollout(X_test[1000], int(round(3500/DT)))
    if len(traj) < 30000:
        log(label, 'rollout left the box at', len(traj)*DT); summary['models'][label] = dict(status='rollout left the box'); continue
    attractor = traj[5000:]; recs = scan_recurrences(attractor)
    log(label, 'close returns', len(recs), [round(r['period'], 2) for r in recs[:10]])
    orbits = []
    for r in recs[:10]:
        o = shoot(attractor[r['start']], r['period'], max_nfev=400)
        log(label, 'shoot from return', round(r['period'], 3), '->', round(o['period'], 4), 'closure', o['closure'], o['converged'], o['nfev'])
        if o['converged'] and not any(abs(o['period'] - p['period']) < 1e-3 for p in orbits): orbits.append(o)
    o5 = shoot(state5, T5, window=(0.9, 1.1), max_nfev=400)
    log(label, 'shoot from degree-five candidate state ->', o5['period'], o5['closure'], o5['converged'], o5['nfev'])
    if o5['converged'] and not any(abs(o5['period'] - p['period']) < 1e-3 for p in orbits): orbits.append(o5)
    rows = []
    for i, o in enumerate(orbits):
        times, sig = sample_orbit(o['state'], o['period'])
        seed_coef = np.linalg.lstsq(fourier_design(times/o['period'], 40), sig, rcond=None)[0]
        coef, T, rms, nfev, el, nres, nunk = delay_consistent_refinement(seed_coef, o['period'])
        dist, wave_dist, shift = aligned_distance(coef, T, real5, T5)
        row = dict(orbit=i, shooting_period=o['period'], shooting_closure=o['closure'], refined_period=T,
                   period_change_percent=100*abs(T - o['period'])/o['period'], proxy_rms_residual=rms,
                   ls_nfev=nfev, ls_seconds=el, ls_residuals=nres, ls_unknowns=nunk,
                   distance_to_degree5_candidate=dist, waveform_distance=wave_dist, phase_shift=shift,
                   first_component_only_distance=aligned_distance(seed_coef, o['period'], real5, T5)[0])
        rows.append(row); log(label, 'LIFT', json.dumps(row))
        padded = np.zeros(401); padded[:81] = coef
        savemat(OUT/f'MG_{label}_candidate_{i}.mat', {'candidate_real_fourier': padded, 'period_candidate_physical': T})
    summary['models'][label] = dict(status='ok' if rows else 'no periodic orbit converged', orbits=rows,
                                    shooting_attempts=[(round(r['period'], 3)) for r in recs[:10]])
    if rows:
        best = min(rows, key=lambda r: r['proxy_rms_residual'])
        savemat(OUT/f'MG_{label}_candidate.mat', loadmat(OUT/f"MG_{label}_candidate_{best['orbit']}.mat")); summary['models'][label]['best'] = best['orbit']
summary['seconds'] = time.perf_counter() - t0
json.dump(summary, open(OUT/'cubic_candidate_summary.json', 'w'), indent=2)
model = PolynomialModel.load(ROOT/'results/equilibria/mackey_glass_model.npz')

# ------------------------------------------------------- histogram figure
roll = safe_rollout(X_test[1000], int(round(2000/DT)))
ref = data[int(round(3500/DT)):int(round(4500/DT))]
fig, ax = plt.subplots(figsize=(6.2, 3.4))
ax.hist(ref, bins=60, density=True, alpha=0.55, color='crimson', label='Mackey--Glass')
ax.hist(roll[5000:, 0], bins=60, density=True, alpha=0.55, color='black', label='cubic proxy')
ax.set(xlabel='$x$', ylabel='density'); ax.legend(frameon=False); fig.tight_layout()
(ROOT/'figures').mkdir(exist_ok=True)
fig.savefig(ROOT/'figures/mg_distribution_comparison.png', dpi=220); plt.close(fig)
log('DONE', time.perf_counter() - t0)
