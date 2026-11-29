"""Spatial interpolation error versus proxy error, same periodic solution, three lengths.

For every sweep candidate with a converged Newton limit (the refined orbit, 32
harmonics x 48 sine modes), sample that orbit at the d stations, reconstruct by
the DST, and measure the distance to the orbit in the proof norm (frequency
part zero).  Compare with the candidate's own distance to the orbit.  Also tabulate
the interpolation error of each representative orbit as a function of d, and
the spatial Fourier decay max_t |a_k(t)|.
"""
import glob, json, os, sys
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)

LENGTHS = {'outputs_sensor_convergence': 22.0, 'outputs_sensor_convergence_L18.2': 18.2, 'outputs_sensor_convergence_L9.024': np.pi/np.sqrt(0.1212)}


def cap_norm(c, q):
    m = (len(c) - 1)//2; v = c/q; pos = v[m + 1:]
    return float(np.sum(np.abs(v[m].real)) + np.sum(np.abs(2*pos.real) + np.abs(2*pos.imag)))


def dst_reconstruct(coeffs, d, L):
    """sample sine series at x_j=jL/(d+1) and apply the DST; returns (2N+1, d)."""
    K = coeffs.shape[1]; x = L*np.arange(1, d + 1)/(d + 1)
    S = np.sin(np.outer(x, np.arange(1, K + 1))*np.pi/L)      # (d, K)
    b = coeffs @ S.T
    T = np.sin(np.outer(np.arange(1, d + 1), np.arange(1, d + 1))*np.pi/(d + 1))
    return (2/(d + 1))*(b @ T)


def interpolation_error(coeffs, d, L):
    q = np.pi/L; rec = dst_reconstruct(coeffs, d, L); diff = coeffs.copy(); diff[:, :d] -= rec
    return cap_norm(diff, q)


rows, decay = [], {}
for root, L in LENGTHS.items():
    q = np.pi/L
    for sub in sorted(glob.glob(f'{HERE}/{root}/fd*')):
        for jf in sorted(glob.glob(f'{sub}/M*.json')):
            d = json.load(open(jf)); npz = jf.replace('.json', '_candidates.npz')
            if not d.get('orbits') or not os.path.exists(npz): continue
            z = np.load(npz)
            for o in d['orbits']:
                if not o['newton_converged']: continue
                ref = z[f"refined_{o['orbit']}"]
                e = interpolation_error(ref, d['sensors'], L)
                rows.append(dict(length=round(L, 3), sensors=d['sensors'], fd=d['fd_order'], degree=d.get('degree', 2),
                                 true_period=o['true_period'], proxy_distance=o['distance_to_true_orbit'],
                                 interpolation_distance=e, initial_defect=o['initial_defect_max'],
                                 ratio=o['distance_to_true_orbit']/e,
                                 spatial_l1_norm=cap_norm(ref, q)))
                key = (round(L, 3), round(o['true_period'], 2))
                if key not in decay:
                    decay[key] = dict(profile=np.max(np.abs(ref/q), axis=0), ref=ref)
df = pd.DataFrame(rows).sort_values(['length', 'true_period', 'sensors'])
df.to_csv(f'{HERE}/outputs_sensor_convergence/interpolation_vs_proxy.csv', index=False)
print(df.to_string())
# interpolation error of representative orbits versus d
curves = {}
for (L, T), v in decay.items():
    ds = list(range(2, 49, 2)); curves[(L, T)] = [interpolation_error(v['ref'], d, L) for d in ds]
json.dump({f'{L}|{T}': c for (L, T), c in curves.items()}, open(f'{HERE}/outputs_sensor_convergence/interpolation_curves.json', 'w'))
json.dump({f'{L}|{T}': v['profile'].tolist() for (L, T), v in decay.items()}, open(f'{HERE}/outputs_sensor_convergence/spatial_decay.json', 'w'))
print('representatives', list(curves))
