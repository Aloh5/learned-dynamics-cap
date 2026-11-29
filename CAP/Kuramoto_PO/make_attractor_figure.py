"""Reference and proxy attractors (first three principal components) at the three
lengths, from the attractor_pcs.npz files written by neumann_numerics*.py."""
import numpy as np, os
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
runs = [('outputs_numerics_L22_attractor', r'$\ell=22$, $d=24$'), ('outputs_numerics_L18.2', r'$\ell=18.2$, $d=16$'), ('outputs_numerics_L9.024', r'$\ell\approx9.024$, $d=12$')]
os.makedirs(f'{ROOT}/figures', exist_ok=True)
fig = plt.figure(figsize=(13, 8))
for j, (d, label) in enumerate(runs):
    z = np.load(f'{HERE}/{d}/attractor_pcs.npz'); ref, sur, ex = z['reference'], z['surrogate'], float(z['explained'])
    lims = [(min(ref[:, i].min(), sur[:, i].min()), max(ref[:, i].max(), sur[:, i].max())) for i in range(3)]
    for i, (pc, name, col) in enumerate(((ref, 'reference', 'C0'), (sur, 'proxy', 'C1'))):
        ax = fig.add_subplot(2, 3, 3*i + j + 1, projection='3d'); ax.plot(*pc.T, lw=0.25, color=col)
        ax.set_xlim(*lims[0]); ax.set_ylim(*lims[1]); ax.set_zlim(*lims[2]); ax.view_init(elev=25, azim=-60)
        ax.set(xlabel='PC1', ylabel='PC2', zlabel='PC3'); ax.set_title(f'{label}, {name} ({ex:.0%} variance)' if i == 0 else f'{label}, {name}', fontsize=9)
fig.tight_layout(); fig.savefig(f'{ROOT}/figures/ks_attractor_comparison_three_lengths.png', dpi=200)
