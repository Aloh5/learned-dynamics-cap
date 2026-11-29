"""Save the coefficients of the Mackey-Glass proxies used for the proofs.

The original model objects were not written to disk, only the orbit waveforms
taken from them. The fits are deterministic (fixed Euler data, dense ridge
regression), so this script refits them with the settings of
degree5_lambda_sweep.py and cubic_orbit_candidate.py and saves

    outputs_proxy_models/MG_cubic_five_window_lambda5e-05.npz
    outputs_proxy_models/MG_degree5_lambda{1e-09,...,1e-04}.npz

Each file holds `coefficients` (6 outputs x features, in the unscaled delay
coordinates), `powers` (the monomial exponents, one row per feature, in the
order used by dpsr.polynomial), the column `scales` and `penalty` used inside
the ridge solve, `regularization`, and the data settings. The single-window
cubic model is already stored in results/equilibria/mackey_glass_model.npz.

As a consistency check, every saved degree-five waveform in
outputs_lambda_sweep/ is evaluated against the refitted models. Against its own
model the RMS should agree with the proxy_rms_residual in sweep.json (the
scale factor here is taken from the waveform, so the last digits differ).
The residuals against the other lambda are listed for comparison; they are of
similar size, so this check confirms the settings rather than singling out
one model.
"""
import json, sys
from pathlib import Path
import numpy as np
from scipy.io import loadmat
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]; sys.path.insert(0, str(ROOT))
from dpsr.systems import generate_mackey_glass_euler, build_delay_embedding
from dpsr.polynomial import fit_polynomial_vector_field, PolynomialLibrary

DT, DELAY, DIM = 0.1, 4.5, 6
WINDOWS = [(117., 417.), (700., 1000.), (1100., 1400.), (2700., 3000.), (3100., 3400.)]
LAMBDAS = [1e-9, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4]
OUT = HERE/'outputs_proxy_models'; OUT.mkdir(exist_ok=True)
lag = int(round(DELAY/DT))


def fit(data, degree, lam):
    blocks = [build_delay_embedding(data, int(round(a/DT)), int(round(b/DT)), lag, DIM) for a, b in WINDOWS]
    X = np.vstack(blocks)
    Y = np.vstack([np.gradient(b, DT, axis=0, edge_order=2) for b in blocks])
    model = fit_polynomial_vector_field(X, Y, degree=degree, regularization=lam, normalize=True, degree_weight=1.0)
    theta = PolynomialLibrary(model.feature_library.powers_).transform(X)
    scales = np.sqrt(np.mean(theta**2, axis=0)); scales[scales < 1e-14] = 1.0
    penalty = np.maximum(model.feature_library.powers_.sum(axis=1), 1).astype(float); penalty[0] = 0.0
    return model, scales, penalty


def save(name, model, scales, penalty, lam, degree, source):
    d = model.diagnostics
    np.savez(OUT/name, coefficients=model.coefficients(), powers=model.feature_library.powers_,
             scales=scales, penalty=penalty, regularization=lam, degree=degree, dt=DT, delay=DELAY,
             embedding_dimension=DIM, windows=np.array(WINDOWS), data_source=source,
             derivative='numpy.gradient, second order at the edges',
             relative_derivative_residual=d['relative_derivative_residual'], rank=d['rank'])


def fourier_design(ph, H):
    D = np.empty((len(ph), 2*H + 1)); D[:, 0] = 1; k = np.arange(1, H + 1); a = 2*np.pi*ph[:, None]*k[None, :]
    D[:, 1::2] = np.cos(a); D[:, 2::2] = np.sin(a); return D


def fourier_derivative_design(ph, H):
    D = np.zeros((len(ph), 2*H + 1)); k = np.arange(1, H + 1); a = 2*np.pi*ph[:, None]*k[None, :]; w = 2*np.pi*k[None, :]
    D[:, 1::2] = -w*np.sin(a); D[:, 2::2] = w*np.cos(a); return D


def waveform_residual(model, coefficients, period, H=40, nodes=384):
    """RMS of S' - f(S) on the delay states of a waveform, scaled like sweep.json."""
    phases = (np.arange(nodes) + 0.317)/nodes; c = coefficients[:2*H + 1]
    S = np.column_stack([fourier_design(phases - j*DELAY/period, H) @ c for j in range(DIM)])
    Sd = np.column_stack([fourier_derivative_design(phases - j*DELAY/period, H) @ c/period for j in range(DIM)])
    scale = max(np.sqrt(np.mean(Sd[:, 0]**2)), 1e-4)
    return float(np.sqrt(np.mean(((Sd - model.predict(S))/scale)**2)))


_, coarse = generate_mackey_glass_euler(dt=DT, t_max=5000.0)
_, fine = generate_mackey_glass_euler(dt=0.001, t_max=5000.0); series = fine[::100]

model, scales, penalty = fit(coarse, 3, 5e-5)
save('MG_cubic_five_window_lambda5e-05.npz', model, scales, penalty, 5e-5, 3, 'Euler dt=0.1, t_max=5000')
models = {}
for lam in LAMBDAS:
    models[lam], scales, penalty = fit(series, 5, lam)
    save(f'MG_degree5_lambda{lam:.0e}.npz', models[lam], scales, penalty, lam, 5,
         'Euler dt=0.001, t_max=5000, every 100th sample')
    print('saved degree five, lambda', lam, 'features', len(penalty), flush=True)

recorded = {row['lam']: row.get('proxy_rms_residual') for row in json.load(open(HERE/'outputs_lambda_sweep/sweep.json'))}
check = []
for lam in LAMBDAS:
    path = HERE/f'outputs_lambda_sweep/MG_degree5_lambda{lam:.0e}.mat'
    if not path.exists():
        continue
    m = loadmat(path); c = m['candidate_real_fourier'].ravel(); T = float(m['period_candidate_physical'].item())
    row = {f'{other:.0e}': waveform_residual(models[other], c, T) for other in LAMBDAS}
    row.update(waveform=f'{lam:.0e}', recorded=recorded.get(lam))
    check.append(row); print(row, flush=True)
json.dump(check, open(OUT/'waveform_model_check.json', 'w'), indent=1)
