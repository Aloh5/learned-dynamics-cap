"""Repeat the degree-five construction for lambda = 1e-9, ..., 1e-4.

For each lambda: fit the degree-five proxy to the five fine-Euler windows,
continue the five-window cubic orbit to it by single shooting, lift the orbit to
a delay-consistent waveform by least squares, and save the waveform for
run_newton_step_proofs.sh (MG_CANDIDATE_SOURCE).  Results go to
outputs_lambda_sweep/sweep.json.
"""
import json, sys, time
from pathlib import Path
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares
from scipy.io import loadmat, savemat
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]; sys.path.insert(0, str(ROOT))
from dpsr.systems import generate_mackey_glass_euler, build_delay_embedding
from dpsr.polynomial import fit_polynomial_vector_field
from dpsr.dynamics import model_rhs
DT, DELAY, DIM = 0.1, 4.5, 6
WINDOWS = [(117., 417.), (700., 1000.), (1100., 1400.), (2700., 3000.), (3100., 3400.)]
_, fine = generate_mackey_glass_euler(dt=0.001, t_max=5000.0); series = fine[::100]
_, coarse = generate_mackey_glass_euler(dt=0.1, t_max=5000.0)
lag = int(round(DELAY/DT))
def windows(data):
    return [build_delay_embedding(data, int(round(a/DT)), int(round(b/DT)), lag, DIM) for a, b in WINDOWS]
def fit(data, degree, alpha):
    bl = windows(data)
    return fit_polynomial_vector_field(np.vstack(bl), np.vstack([np.gradient(b, DT, axis=0, edge_order=2) for b in bl]),
                                       degree=degree, regularization=alpha, normalize=True, degree_weight=1.0)
def fourier_design(ph, H):
    D = np.empty((len(ph), 2*H + 1)); D[:, 0] = 1; k = np.arange(1, H + 1); a = 2*np.pi*ph[:, None]*k[None, :]; D[:, 1::2] = np.cos(a); D[:, 2::2] = np.sin(a); return D
def fourier_derivative_design(ph, H):
    D = np.zeros((len(ph), 2*H + 1)); k = np.arange(1, H + 1); a = 2*np.pi*ph[:, None]*k[None, :]; w = 2*np.pi*k[None, :]; D[:, 1::2] = -w*np.sin(a); D[:, 2::2] = w*np.cos(a); return D
def make_shoot(model):
    rhs = lambda s: model_rhs(model, s)
    def endpoint(s, T):
        sol = solve_ivp(lambda t, y: rhs(y), (0., T), s, method='DOP853', t_eval=[T], rtol=1e-9, atol=1e-11, max_step=0.1)
        return sol.y[:, -1] if sol.success and np.max(np.abs(sol.y[:, -1])) <= 3 else np.full(DIM, np.nan)
    def shoot(ref, T0, window):
        tan = rhs(ref); ss = max(np.linalg.norm(ref - ref.mean()), 1e-8); ts = max(ss*np.linalg.norm(tan), 1e-10)
        def res(p):
            s, T = p[:-1], float(np.exp(p[-1])); e = endpoint(s, T)
            return np.full(DIM + 1, 1e6) if not np.all(np.isfinite(e)) else np.r_[(e - s)/ss, np.dot(s - ref, tan)/ts]
        lo = np.r_[np.zeros(DIM), np.log(window[0]*T0)]; hi = np.r_[2*np.ones(DIM), np.log(window[1]*T0)]
        r = least_squares(res, np.r_[ref, np.log(T0)], bounds=(lo, hi), max_nfev=100, xtol=1e-10, ftol=1e-10, gtol=1e-10, x_scale='jac')
        s, T = r.x[:-1], float(np.exp(r.x[-1])); e = endpoint(s, T)
        return s, T, float(np.linalg.norm(e - s)/np.linalg.norm(s - s.mean()))
    return rhs, shoot
cand = loadmat(ROOT/'notebooks/mackey_glass/outputs_zero_correction/MG_zero_correction_candidate.mat')
real5 = cand['candidate_real_fourier'].ravel()[:81]; T5 = float(cand['period_candidate_physical'].item())
state5 = np.array([fourier_design(np.array([-j*DELAY/T5]), 40)[0] @ real5 for j in range(DIM)])

cubic = fit(coarse, 3, 5e-5)
rhs_c, shoot_c = make_shoot(cubic); s_c, T_c, cl_c = shoot_c(state5, T5, (0.9, 1.1)); print('cubic five-window orbit', T_c, cl_c, flush=True)
OUTD = HERE/'outputs_lambda_sweep'; OUTD.mkdir(exist_ok=True); rows = []
H, nodes = 40, 384; n = 2*H + 1; phases = (np.arange(nodes) + 0.317)/nodes
for lam in [1e-9, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4]:
    five = fit(series, 5, lam)
    rhs5, shoot5 = make_shoot(five)
    try:
        s5, T5s, cl5 = shoot5(s_c, T_c, (0.9, 1.1))
    except Exception as e:
        rows.append(dict(lam=lam, status=f'shooting failed: {e}')); print(rows[-1], flush=True); continue
    print('lambda', lam, 'degree-five orbit', T5s, cl5, flush=True)
    if not np.isfinite(cl5) or cl5 > 1e-8:
        rows.append(dict(lam=lam, shooting_period=T5s, shooting_closure=cl5, status='no orbit')); continue
    times = np.linspace(0., T5s, 4096, endpoint=False)
    sol = solve_ivp(lambda t, y: rhs5(y), (0., T5s), s5, method='DOP853', t_eval=times, rtol=1e-11, atol=1e-13, max_step=0.03)
    seed = np.linalg.lstsq(fourier_design(times/T5s, 40), sol.y[0], rcond=None)[0]
    sw = fourier_design(phases, H) @ seed; st = fourier_derivative_design(phases, H) @ seed/T5s
    dscale = max(np.sqrt(np.mean(st**2)), 1e-4); pscale = max(np.linalg.norm(st)*np.std(sw), 1e-8); mscale = max(np.std(sw), 1e-8)
    se = float(np.mean((sw - sw.mean())**2)); escale = max(se, 1e-8)
    def res(p):
        c, T = p[:-1], float(np.exp(p[-1])); cols, ders = [], []
        for j in range(DIM):
            ph = phases - j*DELAY/T; cols.append(fourier_design(ph, H) @ c); ders.append(fourier_derivative_design(ph, H) @ c/T)
        S = np.column_stack(cols); Sd = np.column_stack(ders); w = S[:, 0]
        return np.r_[(Sd - five.predict(S)).ravel()/dscale, np.dot(w - sw, st)/pscale, (w.mean() - sw.mean())/mscale, (np.mean((w - w.mean())**2) - se)/escale]
    r = least_squares(res, np.r_[seed, np.log(T5s)], bounds=(np.r_[np.full(n, -np.inf), np.log(0.95*T5s)], np.r_[np.full(n, np.inf), np.log(1.05*T5s)]),
                      max_nfev=50, xtol=2e-12, ftol=2e-12, gtol=2e-12, x_scale='jac')
    coef, T = r.x[:-1], float(np.exp(r.x[-1])); full = res(r.x)
    padded = np.zeros(401); padded[:81] = coef
    savemat(OUTD/f'MG_degree5_lambda{lam:.0e}.mat', {'candidate_real_fourier': padded, 'period_candidate_physical': T})
    rows.append(dict(lam=lam, shooting_period=T5s, shooting_closure=cl5, exported_period=T,
                     proxy_rms_residual=float(np.sqrt(np.mean(full[:-3]**2))), status='ok')); print(rows[-1], flush=True)
json.dump(rows, open(OUTD/'sweep.json', 'w'), indent=1)
