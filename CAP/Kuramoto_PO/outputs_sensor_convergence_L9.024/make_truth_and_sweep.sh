#!/usr/bin/env bash
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1
out=outputs_sensor_convergence_L9.024
"${PYTHON_BINARY:-python3}" -u - <<'PY'
import numpy as np, sys, json
sys.path.insert(0, '.')
from ks_neumann import NeumannKSConfig, simulate_velocity_sine
nu = 0.1212; q = np.sqrt(nu); ell = np.pi/q
a = np.zeros(48)
a[:15] = [0, 0.679580874161427, -0.580164833725002, -0.091833033638275, 0.076742393240580,
          -0.011151717661135, -0.006018601408263, 0.001781618245291, 0.000113585159682,
          -0.000155853032583, 0.000016891509459, 0.000007425928358, -0.000002334618142,
          -0.000000102514707, 0.000000159337297]
a[1] += 0.001
b = 4*q*a                      # physical sine coefficients (Jay's Appendix A)
cfg = NeumannKSConfig(interval_length=ell, spatial_modes=48, full_grid_nodes=192, output_dt=0.1)
burn, dur = 1500., 3000.
_, vals = simulate_velocity_sine(b, burn + dur, cfg)
data = vals[int(round(burn/0.1)):]
np.savez('outputs_sensor_convergence_L9.024/truth.npz', data=data)
# chaos check: windowed std and a crude maximal Lyapunov exponent over 300 units
w = 5000
print('ell =', ell, 'window std of a_1..a_3:', [float(np.std(data[i:i+w, :3])) for i in range(0, len(data), w)])
rng = np.random.default_rng(0); d = rng.standard_normal(48); d /= np.linalg.norm(d); eps = 1e-7
r, p = data[0].copy(), data[0] + eps*d; logsum = 0.
for _ in range(3000):
    r = simulate_velocity_sine(r, 0.1, cfg)[1][-1]; p = simulate_velocity_sine(p, 0.1, cfg)[1][-1]
    delta = p - r; dist = np.linalg.norm(delta); logsum += np.log(dist/eps); p = r + eps*delta/dist
print('crude MLE over 300 units:', logsum/300.)
PY
export KS_LENGTH=9.023989115 KS_SWEEP_OUT=$out KS_PERIOD_RANGE=5,120
for M in 3 4 6 8 10 12 16; do
  "${PYTHON_BINARY:-python3}" -u sensor_convergence.py --sensors $M --fd-order 2 > $out/fd2_M$M.log 2>&1 &
done
wait
for M in 4 6 8 12; do
  "${PYTHON_BINARY:-python3}" -u sensor_convergence.py --sensors $M --fd-order 4 --degree 3 > $out/fd4_deg3_M$M.log 2>&1 &
done
wait; echo L9_DONE
