"""Check whether the divergent station proxies diverge because of RK4.

For representative models that failed the boundedness test (and, for
comparison, the M=40 models) refit the model from the cached reference
trajectory and integrate from the first validation state with
  (a) RK4, step 0.005 (the sweep),  (b) RK4, step 0.0005,
  (c) Radau (implicit, analytic Jacobian), (d) BDF.
Also report the linearization in sine coordinates: diagonal entries of
S^-1 A S and the eigenvalues of S^-1 A S, compared with the PDE symbol.

Run from CAP/Kuramoto_PO with KS_LENGTH, KS_TRUTH (cached truth.npz),
KS_STIFF_CASES (JSON list of [M, fd_order, degree]) and KS_STIFF_OUT (.json).
"""
import os, sys, json, time
import numpy as np
from scipy.integrate import solve_ivp
L = float(os.environ.get('KS_LENGTH', 22.0))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sensor_experiment import sensor_sites, sine_matrix, nodal_model, rk4, fit_polynomial_vector_field
from sensor_spectral_candidate import finite_difference

CASES = json.loads(os.environ['KS_STIFF_CASES'])  # list of [M, fd, degree]
truth = np.load(os.environ['KS_TRUTH'])['data']; DT = 0.1
rows = []
for M, fd, degree in CASES:
    x = sensor_sites('regular', M); Y = truth @ sine_matrix(x, 48).T; Ydot = finite_difference(Y, DT, fd)
    split = int(0.7*len(Y)); fits = []
    for lam in (0., 1e-10, 1e-8, 1e-6):
        m = fit_polynomial_vector_field(Y[:split], Ydot[:split], degree=degree, regularization=lam, normalize=True)
        err = np.linalg.norm(m.predict(Y[split:]) - Ydot[split:])/np.linalg.norm(Ydot[split:]); fits.append((float(err), lam, m))
    err, lam, m = min(fits, key=lambda t: t[0]); f = nodal_model(m, degree)
    row = dict(length=L, sensors=M, fd=fd, degree=degree, ridge=lam, heldout_error=err)
    # linearization in sine coordinates about the mean station state
    y0 = Y[split]; J = f.jacobian(Y[:split].mean(0)); S = sine_matrix(x, M); Sinv = (2/(M + 1))*S
    A = Sinv @ J @ S; q = np.pi/L; k = np.arange(1, M + 1); symbol = (k*q)**2 - (k*q)**4
    row['pde_symbol'] = symbol.round(3).tolist(); row['learned_diagonal'] = np.diag(A).round(3).tolist()
    ev = np.linalg.eigvals(A); row['learned_eigenvalues_real_sorted'] = np.sort(ev.real)[::-1].round(3).tolist()
    row['max_real_eigenvalue_at_mean'] = float(ev.real.max())
    # eigenvalues along the trajectory
    mx = max(float(np.linalg.eigvals(f.jacobian(Y[i])).real.max()) for i in range(split, split + 3000, 50))
    row['max_real_eigenvalue_along_data'] = mx
    tests = {}
    for name, dt in (('rk4_0.005', 0.005), ('rk4_0.0005', 0.0005)):
        t = time.perf_counter(); traj, ok = rk4(f, y0, dt, int(round(2300/dt)), int(round(DT/dt)))
        tests[name] = dict(bounded=bool(ok), time_reached=float((len(traj) - 1)*DT), max_abs=float(np.max(np.abs(traj))), seconds=time.perf_counter() - t)
        print(M, fd, degree, name, tests[name], flush=True)
    def bound(t, y): return 1e3 - np.max(np.abs(y))
    bound.terminal = True; bound.direction = -1
    for method in ('Radau', 'BDF'):
        t = time.perf_counter()
        sol = solve_ivp(lambda t, y: f(y), (0., 2300.), y0, method=method, jac=lambda t, y: f.jacobian(y), rtol=1e-8, atol=1e-10,
                        events=bound, dense_output=False, t_eval=np.arange(0, 2300.01, 0.1))
        tfin = float(sol.t[-1]) if len(sol.t) else 0.
        if sol.t_events and len(sol.t_events[0]): tfin = float(sol.t_events[0][0])
        tests[method] = dict(bounded=bool(sol.status == 0 and tfin >= 2299.9), time_reached=tfin, status=int(sol.status),
                             max_abs=float(np.max(np.abs(sol.y))) if sol.y.size else None, seconds=time.perf_counter() - t, message=sol.message)
        print(M, fd, degree, method, tests[method], flush=True)
    row['integrations'] = tests; rows.append(row)
    json.dump(rows, open(os.environ['KS_STIFF_OUT'], 'w'), indent=1)
print('DONE', flush=True)
