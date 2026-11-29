"""Manuscript figures for the three domain lengths, written to figures/:
 (a) station convergence: proxy distance vs interpolation-only distance versus d,
     and spatial Fourier decay of the representative periodic solutions;
 (b) the frozen (uncorrected) candidates used in the proofs (plus Mackey-Glass).
"""
import json, os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy.io import loadmat
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
os.makedirs(f'{ROOT}/figures', exist_ok=True)
df = pd.read_csv(f'{HERE}/outputs_sensor_convergence/interpolation_vs_proxy.csv')
curves = json.load(open(f'{HERE}/outputs_sensor_convergence/interpolation_curves.json'))
decay = json.load(open(f'{HERE}/outputs_sensor_convergence/spatial_decay.json'))
reps = {22.0: 72.71, 18.2: 30.08, 9.024: 51.62}
labels = {22.0: r'$\ell=22$', 18.2: r'$\ell=18.2$', 9.024: r'$\ell\approx9.024$'}
fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.9))
ax = axes[0]
for L, T in reps.items():
    sub = df[(df.length == L) & (np.abs(df.true_period - T) < 0.05) & (df.degree == 2)]
    sub = sub.sort_values('sensors')
    ax.semilogy(sub.sensors, sub.proxy_distance, 'o-', label=f'{labels[L]}, proxy, $T\\approx{T}$')
    key = f'{L}|{T}' if L != 9.024 else [k for k in curves if k.endswith(f'|{T}') and k.startswith('9.024')][0]
    ds = list(range(2, 49, 2)); ax.semilogy(ds, curves[key], '--', color=ax.lines[-1].get_color(), label=f'{labels[L]}, interpolation only')
ax.set(xlabel='number of stations $d$', ylabel='distance to the periodic solution', title='proxy error versus interpolation error'); ax.legend(fontsize=6.5, frameon=False); ax.set_ylim(1e-5, 1e2)
ax = axes[1]
for L, T in reps.items():
    key = f'{L}|{T}' if L != 9.024 else [k for k in decay if k.endswith(f'|{T}') and k.startswith('9.024')][0]
    p = np.array(decay[key]); ax.semilogy(np.arange(1, 49), p, '.-', label=f'{labels[L]}, $T\\approx{T}$')
ax.set(xlabel='spatial mode $k$', ylabel=r'$\max_\theta |a_k|$ (scaled $v=u/q$)', title='spatial Fourier decay'); ax.legend(fontsize=7, frameon=False); ax.set_ylim(1e-16, 1e2)
ax = axes[2]
for L, T in reps.items():
    sub = df[(df.length == L) & (np.abs(df.true_period - T) < 0.05) & (df.degree == 2)].sort_values('sensors')
    ax.semilogy(sub.sensors, sub.initial_defect, 's-', label=f'{labels[L]}, $T\\approx{T}$')
ax.set(xlabel='number of stations $d$', ylabel='maximum residual in the PDE', title='initial residual of the lifted orbit'); ax.legend(fontsize=7, frameon=False)
fig.tight_layout(); fig.savefig(f'{ROOT}/figures/ks_station_convergence_three_lengths.png', dpi=220); plt.close(fig)

# ---- candidates figure: MG waveform + three KS frozen candidates
mg = loadmat(f'{ROOT}/CAP/Mackey-Glass_PO/outputs_fixed_parameter/mg_fixed_parameter_candidate.mat'); u = mg['u'].ravel(); k = np.arange(-(len(u)//2), len(u)//2 + 1)
phase = np.linspace(0, 2*np.pi, 1001); wave = (np.exp(1j*phase[:, None]*k) @ u).real; Tmg = 20*np.pi/mg['omega'].item()
fig, axes = plt.subplots(1, 4, figsize=(15, 3.6), gridspec_kw=dict(width_ratios=[1.1, 1, 1, 1]))
axes[0].plot(phase/(2*np.pi)*Tmg, wave); axes[0].set(xlabel='physical time $t$', ylabel='$x(t)$', title='Mackey--Glass, degree-five proxy')
cands = [(f'{HERE}/outputs_sensor_proof/sensor_frozen_candidate.npz', 22.0, r'KS, $\ell=22$, $d=24$'),
         (f'{HERE}/frozen_L18.2_M16_quadratic_T30.08.npz', 18.2, r'KS, $\ell=18.2$, $d=16$'),
         (f'{HERE}/frozen_L9.024_M12_cubic_T51.62.npz', np.pi/np.sqrt(0.1212), r'KS, $\ell\approx9.024$, $d=12$')]
for ax, (path, L, title) in zip(axes[1:], cands):
    z = np.load(path); c = z['velocity_time_fourier']; T = float(z['period'])
    vals = np.fft.ifft(np.fft.ifftshift(c, axes=0)*len(c), axis=0).real
    xs = np.linspace(0, L, 201); vel = vals @ np.sin(xs[:, None]*np.pi/L*np.arange(1, vals.shape[1] + 1)).T
    im = ax.pcolormesh(xs, np.arange(len(vals))/len(vals)*T, vel, shading='auto', cmap='RdBu_r'); ax.set(xlabel='$x$', ylabel='physical time $t$', title=title)
    fig.colorbar(im, ax=ax, pad=0.02)
fig.tight_layout(); fig.savefig(f'{ROOT}/figures/certified_orbit_candidates.png', dpi=220); plt.close(fig)
print('figures written')
