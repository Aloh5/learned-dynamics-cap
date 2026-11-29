# Kuramoto--Sivashinsky Neumann periodic-orbit proof

This directory contains the numerical and computer-assisted proof workflow for
an ordinary periodic orbit of the true Kuramoto--Sivashinsky PDE with fixed
endpoint conditions. It is separate from the periodic-domain, relative-orbit
experiment in `notebooks/kuramoto_sivashinsky/ks_periodic_forecasting.ipynb`.
`ks_neumann_orbit_certification.ipynb` explains and exercises this formulation.

## Formulation and symmetry

On `0 <= x <= ell`, the mean-zero potential satisfies

```text
h_t = -(1/2) h_x^2 - h_xx - h_xxxx + mean_x((1/2) h_x^2),
h_x(0,t) = h_x(ell,t) = 0,
h_xxx(0,t) = h_xxx(ell,t) = 0.
```

With `u=h_x`, this is exactly

```text
u_t = -u u_x - u_xx - u_xxxx,
u(0,t) = u(ell,t) = 0,
u_xx(0,t) = u_xx(ell,t) = 0.
```

Thus `h` uses a cosine basis and `u` a sine basis. After `y=pi*x/ell`,
`v=u/(pi/ell)`, and `s=(pi/ell)^2 t`, the equation is

```text
v_s + v v_y + v_yy + nu v_yyyy = 0,
nu = (pi/ell)^2.
```

A generic spatial translate does not preserve the odd extension or the fixed
endpoints. The continuous translation group is therefore absent, so the proof
solves for an ordinary periodic orbit and retains only a temporal phase
condition. There is no drift variable, spatial shift, or spatial phase
condition. A discrete equivariance remains:

```text
R u(x) = -u(ell-x),       R^2 = I.
```

The validated orbit has the spatio-temporal symmetry
`u(theta+pi,x)=R u(theta,x)`. In Fourier variables this is `n+k` even. The
proof is carried out in that closed invariant subspace; this halves the finite
matrix dimension without reintroducing a continuous neutral direction.

## Surrogate-only workflow (current result)

`generate_surrogate_candidate.py` implements the requested sequence:

1. Fit complete quadratic surrogate ODEs from independent random spatial
   snapshots with exact spectral derivative labels. Paired positive/negative
   snapshots separate odd and even features in full-rank least squares.
   Reflection equivariance is imposed on the fitted polynomial. No true
   periodic orbit is used for training or initialization.
2. Integrate the 16-mode **surrogate** and scan its trajectory for close returns.
3. Refine the orbit only in fitted surrogates, continuing through
   `(temporal, spatial)` sizes `(16,16), (24,20), (40,28), (64,36), (80,40),
   `(96,44), (128,52), (160,60)`. KS is quadratic, so spatial/temporal
   resolution increases while the polynomial degree stays two.
4. Canonicalize reality and half-period symmetry during surrogate export;
   this changes coefficients by at most `6.47e-14`. Freeze the polynomial.
5. Evaluate and validate this frozen candidate in the true infinite-dimensional
   equation. Apply **zero Newton corrections and zero optimizer calls in the
   true system**, including candidate construction.

The coordinates are sine coefficients, invertibly related to interior spatial
nodal values. This is a data-fitted model with exact derivative supervision;
it is not evidence for learning the same orbit from noisy scalar KS data.
The 60-mode model uses 7,324 training snapshots and 512 independent held-out
snapshots. Its held-out derivative relative L2 error is `5.98e-16` (rounded up).

Current frozen candidate:

```text
ell                         22
period                      72.70550498125212
true oversampled RMS        2.42093e-13  (rounded up)
independent closure L2      2.91707e-11  (rounded up)
true-system optimizer calls 0
true-system Newton steps    0
```

Outputs are in `outputs_surrogate/`, including the final 60-mode fitted model,
surrogate trajectory, recurrence table, final continuation checkpoint, metrics,
and proof certificate. Earlier model and continuation checkpoints are under
`archive/CAP/Kuramoto_PO/`. The notebook `ks_neumann_orbit_certification.ipynb` uses the
active outputs by default.

The **legacy true-Galerkin candidate** workflow is preserved under
`archive/CAP/Kuramoto_PO/`. Its zero count applies only after export; it does not establish
surrogate-only transfer. Do not use that legacy certificate as evidence for
the new zero-true-correction claim.

## Station (sensor) experiments

`sensor_convergence.py` and `summarize_sensor_convergence.py` produce the
sensor-count study in `outputs_sensor_convergence/` (`summary.csv`,
`reconstruction_control.csv` with DST-only distances for both the period-75.72
and period-72.71 orbits). The Newton-refined station certificate in
`outputs_sensor_proof/` comes from an earlier run of the same FD2, M=24
pipeline (`sensor_proof_candidate.py`, log `outputs_sensor_proof.log`,
held-out error 6.44e-4), not from the sweep: the chaotic reference trajectory
is sensitive to floating-point details, so the two runs' data differ slightly.

## Infinite-dimensional proof

The certificate uses the smoothed space-time Fourier correction equation of
Figueras and de la Llave. The finite block contains temporal harmonics
`0,...,160`, spatial sine modes `1,...,40`, the frequency variable, and the
temporal phase equation. Enforcing `n+k` even gives dimension 6421.

`scan_block_proof.py` constructs an approximate inverse of that finite block
using direct Fourier shifts. On the complementary tail it uses the exact
diagonal inverse of `f*d_theta + nu*d_y^4 + d_y^2`. It then checks:

- every finite-to-tail column;
- every tail-to-finite and tail-to-tail column in the complete coupling halo
  `n <= 320`, `k <= 100`;
- the remaining temporal gap `321 <= n < 360`;
- analytic continuous-symbol bounds for `n >= 360`; and
- analytic spatial bounds for `k >= 101`.

Columns whose triangle bound is at least 0.88 are recomputed with the full
finite inverse. The worst interface column is temporal mode 161, spatial mode
17, and is bounded by 0.890514245 before rounding guards. This direct audit
uses the correct Fourier convolution norm; it does not rely on the inconsistent
coefficient-supremum expression printed for `K3` in one line of the reference
paper.

`proof_KS_neumann.m` uses INTLAB outward rounding to recompute the fully
de-aliased residual on 641 temporal nodes and 120 spatial output modes. It
encloses all final inequalities, including conservative Higham `gamma_n`
forward-error guards for the regenerated double-precision finite operator and
interface scan.

The current surrogate-only certificate is

```text
Y              <= 4.119405e-7
alpha          <= 0.890809345
Z2             <= 165.085084
chosen radius       1e-5
radii polynomial <= -6.634575e-7
contraction     <= 0.894111046
period lies in     [72.70533342439506, 72.70567653891881]
```

The radius is in the scaled Fourier correction norm defined in
[PROOF_AUDIT.md](PROOF_AUDIT.md). A nonzero temporal coefficient excludes an
equilibrium. The certificate reports

```text
candidate_origin              = data_fitted_surrogate_only
true_system_optimizer_calls   = 0
newton_corrections             = 0
finite_galerkin_proof_success  = true
tail_bound_complete           = true
pde_proof_success             = true
```

The proof explicitly includes the frequency-to-tail column, checks the
contraction constant, and rejects proof data whose coefficients, frequency or
interval length do not match the candidate. Large matrix computations use
IEEE forward-error bounds based on absolute intermediate majorants; INTLAB
encloses the residual and final inequalities. See the audit for the norm,
operator, complete tail argument, rounding assumptions and operation budget.

## Reproduction

Python requires NumPy, SciPy, and pandas. MATLAB R2024b and INTLAB 13 were
used for the outward-rounded stage. From the repository root:

```bash
bash CAP/Kuramoto_PO/run_surrogate_pde_proof.sh
```

The driver resumes available surrogate fits and continuation checkpoints;
missing intermediate checkpoints are regenerated. For an independent clean
candidate run, use a new output directory:

```bash
python CAP/Kuramoto_PO/generate_surrogate_candidate.py --output-dir /tmp/ks_clean
```

`MATLAB_BINARY` and `INTLAB_PATH` can override the installed paths. The finite
inverse MAT file is about 307 MB and is generated, not source code. CSV/JSON
certificates, stage summaries and fit metrics are small inspectable artifacts.
A candidate diagnostic file intentionally says the generator has not evaluated
the proof; the proof outcome is in `ks_neumann_full_pde_certificate.json`.

Validation completed: 11 unit tests passed, the notebook default workflow ran,
and MATLAB/INTLAB produced the certificate above. The legacy driver and outputs
remain recoverable from the dated cleanup archive.

## Source files

- `ks_neumann.py`: basis, ETDRK4 flow, recurrence search, collocation system,
  temporal phase condition, and diagnostics.
- `surrogate_neumann.py`: fitted quadratic models and independent fit diagnostics.
- `generate_surrogate_candidate.py`: surrogate recurrence, refinement and frozen export.
- `run_surrogate_pde_proof.sh`: current complete reproduction driver.
- `diagnose_smooth_cap.py`: direct smoothed-operator and tail-column routines.
- `scan_block_proof.py`: exhaustive finite/tail proof-data construction.
- `proof_KS_neumann.m`: outward-rounded residual, radii polynomial, and
  certificate.
- `test_surrogate_neumann.py`: fit, Jacobian, symmetry and learned-RHS routing tests.
- `test_ks_neumann.py`: basis, boundary, nonlinearity, Fourier, symmetry, and
  direct-column tests.

Legacy true-Galerkin, CAPD, and intermediate continuation files are preserved
under `archive/CAP/Kuramoto_PO/`.

Primary mathematical reference: J.-L. Figueras and R. de la Llave,
“Numerical Computations and Computer Assisted Proofs of Periodic Orbits of the
Kuramoto--Sivashinsky Equation,” SIAM J. Applied Dynamical Systems 16 (2017),
834--852, https://arxiv.org/abs/1605.01085.

## Newton-step proofs and the smaller domain lengths

Run from this directory with MATLAB on the path (or `MATLAB_BINARY` set) and
`INTLAB_PATH` set. Python scripts that use the domain length read `KS_LENGTH`.

| Result | Command | Output |
|---|---|---|
| Theorem 6.3, Table 8 (ell=22) | `python newton_step_proofs.py --temporal 160 --spatial 60 --steps 3 --output-dir outputs_newton_steps_160x60`, then `KS_CAP_RADIUS=1e-4` for step 2 | `outputs_newton_steps_160x60/` |
| Theorem 6.4 (ell=22, step 3 on the step-2 phase slice) | `bash run_identification.sh outputs_newton_steps_160x60/step_3 outputs_newton_steps_160x60/step_2 outputs_identification/L22_step3_on_step2 160 40 1 1e-5 1e-4` | `outputs_identification/L22_step3_on_step2/` |
| Theorem 6.5, Table 10 (ell=18.2) | `KS_LENGTH=18.2 python newton_step_proofs_general.py --frozen frozen_L18.2_M16_quadratic_T30.08.npz --newton 64 60 --inverse 48 40 --steps 3 --output-dir outputs_proofs_L18.2` | `outputs_proofs_L18.2/` |
| Theorem 6.6, Table 10 (ell=9.024) | `KS_LENGTH=9.023989115 python newton_step_proofs_general.py --frozen frozen_L9.024_M12_cubic_T51.62.npz --no-symmetry --newton 96 24 --inverse 64 16 --steps 2 --output-dir outputs_proofs_L9.024` | `outputs_proofs_L9.024/` |
| Same-orbit checks at 18.2 and 9.024 | `run_identification.sh` as above (`48 40 1 1e-5 1e-4` and `64 16 0 1e-5 5e-5`) | `outputs_identification/` |
| Distances from the frozen candidates | `proof_KS_candidate_distance.m` (ell=22), `proof_KS_distance_general.m` | `candidate_distance_enclosures.json` |
| Section 4 diagnostics | `neumann_numerics.py` (ell=22), `neumann_numerics_general.py` | `outputs_numerics_L*/summary.json` |
| Stiffness check of divergent proxies | `stiff_integrator_check.py` | `outputs_stiff_check/` |
| Interpolation vs. proxy error | `interpolation_vs_proxy.py` | `outputs_sensor_convergence/` |
| Figures | `make_three_length_figures.py`, `make_attractor_figure.py` | `../../figures/` |

`proof_KS_general.m` is `proof_KS_sensor_refined.m` for any length, on the
n+k even subspace or the full space (`scan_block_proof.py --no-symmetry`).
With `KS_PHASE_REFERENCE` it uses the phase condition of an earlier proof
center and checks that the new ball lies in the earlier one
(`KS_PHASE_REFERENCE_RADIUS`). The station sweeps at 18.2 and 9.024 are
`sensor_convergence.py` with `KS_LENGTH` and `KS_SWEEP_OUT` set
(`outputs_sensor_convergence_L18.2/`, `outputs_sensor_convergence_L9.024/`;
`--degree 3` for the cubic models). The frozen candidates and the JSON/CSV
certificates are committed; the step candidates and proof-data `.mat` files
are regenerated by the commands above.

Since the verification of 29 November 2026 (`../../verification/`), the scan
accepts only the three audited configurations above, and a refined proof on
an earlier phase slice also needs `--first-proof-data` pointing to the first
proof's scan file (`run_identification.sh` passes it). The reference
directory must therefore hold a first proof run with `proof_KS_general.m`.
`verification/reproduce_principal.sh` gives the full sequence for all three
lengths.

The trajectories, fitted models and run logs behind the frozen candidates are
listed in the top-level README. The candidates at 18.2 and 9.024 are
`candidate_1` of `outputs_sensor_convergence_L18.2/fd4/M16_candidates.npz` and
`candidate_0` of `outputs_sensor_convergence_L9.024/fd4_deg3/M12_candidates.npz`.
The ell = 22 candidate was produced by `sensor_proof_candidate.py`; its log is
`outputs_sensor_proof/original_logs/outputs_sensor_proof.log`.

