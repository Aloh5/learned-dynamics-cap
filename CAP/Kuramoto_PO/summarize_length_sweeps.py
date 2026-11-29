"""Print a compact table of every station sweep (all lengths, stencils, degrees)."""
import glob, json, sys
roots = sys.argv[1:] or ['outputs_sensor_convergence', 'outputs_sensor_convergence_L18.2', 'outputs_sensor_convergence_L9.024']
for root in roots:
    for sub in sorted(glob.glob(f'{root}/fd*')):
        files = sorted(glob.glob(f'{sub}/M*.json'), key=lambda s: int(s.split('/M')[1].split('.')[0]))
        if not files: continue
        print(f'== {root}/{sub.split("/")[-1]}')
        for f in files:
            d = json.load(open(f))
            line = f"  M={d['sensors']:2d} L={d.get('length', 22)} deg={d.get('degree', 2)} fd={d['fd_order']} best_err={d['best_heldout_error']:.1e} {d['status']}"
            print(line)
            for o in d.get('orbits') or []:
                print(f"      T_sur={o['surrogate_period']:.3f} T_true={o['true_period'] if o['true_period'] is None else round(o['true_period'],3)} "
                      f"defect={o['initial_defect_max']:.2f} sym={o.get('symmetry_defect', float('nan')):.1e} "
                      f"newton={o['newton_corrections']} dist={o['distance_to_true_orbit'] if o['distance_to_true_orbit'] is None else round(o['distance_to_true_orbit'],3)}")
