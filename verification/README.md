# Verification of the principal proofs

These scripts rerun the eight principal validations (Mackey–Glass before and
after five Newton steps, and KS at ell = 22, 18.2 and pi/sqrt(0.1212), each at
the first successful Newton step and on the same phase slice one step later)
in Octave with INTLAB v13. They also check that the floating-point environment
behaves as the error estimates of the supplement assume. The fresh results
from 29 November 2026 are in `results/verification_2026-11-29/`.

```sh
export INTLAB_PATH=/path/to/initialized/intlab-v13   # OCTAVE_BINARY optional
bash verification/reproduce_principal.sh . /path/to/empty/output/dir
```

| File | Purpose |
|---|---|
| `reproduce_principal.sh` | All principal runs: centers, scans, interval proofs, common-phase checks and distances |
| `run_verified_octave.sh` | Starts INTLAB, checks the rounding mode before and after, and runs one driver (`environment`, `ks`, `ks-distance`, `mg`, `mg-refined`, `mg-distance`, `mg-cubic-identify`, `mg-cubic-transfer`) |
| `fp_environment.c` | Probe for round-to-nearest, MXCSR and gradual underflow, loaded by `scan_binary64.py` |
| `scan_binary64.py` | Runs `scan_block_proof.py` in a single-thread process and checks the arithmetic before and after the scan |
| `interval_environment.m`, `check_interval_diagnostics.py` | INTLAB enclosures of known quantities and an independent exact-rational check of them |
| `mg_proxy_distances.m` | Distance from the frozen degree-five waveform to the MG proof centers |
| `mg_cubic_phase_transfer.m` | Identifies the orbit of the unaligned cubic proofs with the degree-five orbit |

The KS scan accepts only the three audited configurations (lengths, orders
and symmetry) for which the rounding-error budget of the supplement was
checked; other settings stop with "Unaudited KS configuration".
`ks_verification_parameters.m` maps the stored length to the exact interval
parameters (ell = 22 and ell = 18.2 exactly, nu = 0.1212 exactly for the
shortest domain). A refined KS proof on a common phase slice needs both
`--phase-reference` and `--first-proof-data` in the scan, and
`KS_PHASE_REFERENCE` with `KS_PHASE_REFERENCE_RADIUS` in the interval driver.
