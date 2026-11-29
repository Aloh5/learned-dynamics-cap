# Fresh certificates, 29 November 2026

Output of `verification/reproduce_principal.sh` at revision `b5c6486`, run by
J. D. Mireles James on Debian 13 (x86-64) with Octave 9.4.0, INTLAB v13,
Python 3.12, NumPy 2.3.5 and SciPy 1.17.0. All eight principal validations
passed at the prescribed radii.

- `Verification_Bounds.csv`: outward-rounded decimal bounds for every run
  (failed rows are trial radii, not proofs).
- `Verification_Endpoints_Hex.json`: exact binary64 endpoints; use these or
  the endpoint MATs when quoting bounds at other precisions.
- `Archived_Comparison.csv`: archived value, fresh value and difference for
  each comparable scalar.
- `Input_and_Proof_Data_SHA256SUMS.txt`: hashes of inputs and proof data.
- `L22-dgesv/`, `L18.2/`, `L9.024/`, `MG/`: candidates, certificates, scan
  summaries and endpoint MATs; `common_*` are the refined proofs on the phase
  slice of the first successful step.
- `logs/`: scan, proof, arithmetic-probe and INTLAB start-up logs.

The large finite-inverse scan files are not included.
