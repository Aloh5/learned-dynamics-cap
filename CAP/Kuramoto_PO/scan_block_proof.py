"""Nonrigorous full-interface scan for the symmetry-reduced KS CAP.

The script is a dimension-selection diagnostic, not the final certificate.
It evaluates every finite input column and every tail input column that can
couple back into the finite rectangle.  The final MATLAB/INTLAB driver repeats
the selected estimates with outward rounding.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy.io import loadmat, savemat

from diagnose_smooth_cap import (
    build_symmetry_finite_operator_direct,
    direct_ahat_column,
    direct_raw_tail_column,
    normalize_physical_fourier,
)


def project_half_shift_symmetry(centered: np.ndarray, symmetric: bool = True) -> np.ndarray:
    """Project onto u(theta+pi,x)=-u(theta,pi-x), i.e. n+k even, if symmetric.

    The real-polynomial representation is canonicalized in either case."""
    centered = np.asarray(centered, complex).copy()
    modes = (len(centered) - 1) // 2
    if symmetric:
        for row, harmonic in enumerate(range(-modes, modes + 1)):
            for spatial_mode in range(1, centered.shape[1] + 1):
                if (harmonic + spatial_mode) % 2:
                    centered[row, spatial_mode - 1] = 0.0
    # Canonical real polynomial: avoid treating FFT conjugacy roundoff as
    # different coefficients in the numerical and interval operators.
    centered[modes] = centered[modes].real
    centered[:modes] = centered[modes+1:][::-1].conj()
    return centered


def core_layout(temporal_modes: int, spatial_modes: int, symmetric: bool = True):
    harmonics = np.r_[
        0,
        np.arange(1, temporal_modes + 1),
        np.arange(1, temporal_modes + 1),
    ]
    if not symmetric:
        return harmonics, np.arange((2 * temporal_modes + 1) * spatial_modes)
    allowed = np.flatnonzero(
        (
            np.repeat(harmonics, spatial_modes)
            + np.tile(
                np.arange(1, spatial_modes + 1), 2 * temporal_modes + 1
            )
        )
        % 2
        == 0
    )
    return harmonics, allowed


def core_part(column, temporal_modes, spatial_modes, allowed):
    full_modes = (len(column) - 1) // 2
    rows = [0]
    rows.extend(range(1, temporal_modes + 1))
    rows.extend(range(full_modes + 1, full_modes + temporal_modes + 1))
    return column[np.ix_(rows, range(spatial_modes))].reshape(-1)[allowed]


def tail_norm(column, temporal_modes, spatial_modes):
    full_modes = (len(column) - 1) // 2
    rows = [0]
    rows.extend(range(1, temporal_modes + 1))
    rows.extend(range(full_modes + 1, full_modes + temporal_modes + 1))
    mask = np.ones(column.shape, dtype=bool)
    mask[np.ix_(rows, range(spatial_modes))] = False
    return float(np.sum(np.abs(column[mask])))


SYMMETRIC = True


def basis_vectors(max_harmonic: int, max_spatial_mode: int):
    for harmonic in range(max_harmonic + 1):
        for spatial_mode in range(1, max_spatial_mode + 1):
            if SYMMETRIC and (harmonic + spatial_mode) % 2:
                continue
            yield harmonic, False, spatial_mode
            if harmonic:
                yield harmonic, True, spatial_mode


AUDITED_CONFIGURATIONS = {
    22.0: (160, 40, 160, 60, True, 6421),
    18.2: (48, 40, 64, 60, True, 1941),
    9.023989115: (64, 16, 96, 24, False, 2065),
}


def check_cap(label, values, cap):
    if not np.all(np.isfinite(values)) or np.max(np.abs(values), initial=0) > cap:
        raise ArithmeticError(f"{label} exceeds its binary64 proof cap {cap:g}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--temporal-modes", type=int, default=160)
    parser.add_argument("--spatial-modes", type=int, default=40)
    parser.add_argument("--refine-threshold", type=float, default=0.88)
    parser.add_argument("--phase-reference", type=Path, default=None,
                        help="candidate .mat whose temporal tangent defines the phase functional")
    parser.add_argument("--first-proof-data", type=Path,
                        help="first scan MAT, required with --phase-reference")
    parser.add_argument("--no-symmetry", action="store_true",
                        help="work in the full coefficient space (no n+k parity restriction)")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument(
        "--candidate",
        type=Path,
        default=Path(__file__).resolve().parent
        / "outputs"
        / "ks_neumann_cap_candidate.mat",
    )
    args = parser.parse_args()
    if (args.phase_reference is None) != (args.first_proof_data is None):
        parser.error("--phase-reference and --first-proof-data must be supplied together")
    np.seterr(over="raise", divide="raise", invalid="raise", under="ignore")
    global SYMMETRIC
    SYMMETRIC = not args.no_symmetry
    data = loadmat(args.candidate)
    ell = float(np.squeeze(data["interval_length"]))
    q = np.pi / ell
    nu = q * q
    frequency = float(np.squeeze(data["frequency"])) / nu
    physical = project_half_shift_symmetry(np.asarray(data["velocity_time_fourier"], complex), SYMMETRIC)
    check_cap("stored Fourier coefficients", data["velocity_time_fourier"], 2.0**16)
    centered = normalize_physical_fourier(physical, q)
    candidate_t = (len(centered) - 1) // 2
    candidate_x = centered.shape[1]

    configuration = (args.temporal_modes, args.spatial_modes, candidate_t, candidate_x, SYMMETRIC)
    expected = AUDITED_CONFIGURATIONS.get(ell)
    if expected is None or configuration != expected[:5] or len(centered) != 2*candidate_t+1:
        raise ValueError(f"Unaudited KS configuration: {ell}, {configuration}")
    if not (2.0**-20 <= frequency <= 2.0**20 and 2.0**-4 <= q <= 1):
        raise ArithmeticError("Scaled frequency or normalization outside the proof range")
    k = np.arange(1, 2161, dtype=np.float64)
    k2 = k * k
    raw_symbols = nu * (k2 * k2) - k2
    if np.min(np.abs(raw_symbols)) < 2.0**-10:
        raise ArithmeticError("Computed raw symbols insufficiently separated from zero")
    check_cap("raw and shifted symbols", np.r_[raw_symbols, raw_symbols + 1/nu], 2.0**47)
    projected_data = dict(data)
    projected_data["velocity_time_fourier"] = physical
    phase_candidate = None
    reference_physical = physical
    reference_frequency = float(np.squeeze(data["frequency"]))
    if args.phase_reference is not None:
        ref = loadmat(args.phase_reference)
        first = loadmat(args.first_proof_data,
                        variable_names=["phase_row", "allowed", "symmetric", "phase_reference_used",
                                        "source_interval_length", "source_frequency",
                                        "projected_velocity_time_fourier"])
        reference_frequency = float(np.squeeze(ref["frequency"]))
        assert float(np.squeeze(ref["interval_length"])) == ell
        check_cap("reference Fourier coefficients", ref["velocity_time_fourier"], 2.0**16)
        reference_physical = project_half_shift_symmetry(ref["velocity_time_fourier"], SYMMETRIC)
        assert reference_physical.shape == physical.shape
        assert first["source_interval_length"].item() == ell
        assert first["source_frequency"].item() == reference_frequency
        assert first["symmetric"].item() == int(SYMMETRIC) and first["phase_reference_used"].item() == 0
        assert np.array_equal(reference_physical, first["projected_velocity_time_fourier"])
        phase_candidate = {"velocity_time_fourier": reference_physical}
    finite_operator, allowed, constants = build_symmetry_finite_operator_direct(
        projected_data, args.temporal_modes, args.spatial_modes, SYMMETRIC, phase_candidate
    )
    assert (q, nu, frequency) == (constants["q"], constants["nu"], constants["frequency"])
    assert finite_operator.shape == (expected[5], expected[5])
    assert np.array_equal(allowed, core_layout(*configuration[:2], SYMMETRIC)[1])
    if phase_candidate is not None:
        assert np.array_equal(constants["phase_row"], first["phase_row"].ravel())
        assert np.array_equal(allowed, first["allowed"].ravel())
    check_cap("finite operator", finite_operator, 2.0**32)
    check_cap("smoothing entries", constants["sinv_allowed"], 2.0**47)
    inverse = np.linalg.inv(finite_operator)
    check_cap("finite inverse entries", inverse, 2.0**20)
    finite_defect = float(
        np.linalg.norm(np.eye(len(inverse)) - inverse @ finite_operator, 1)
    )
    inverse_state = inverse[:, 1:]
    inverse_column_norms = np.sum(np.abs(inverse_state), axis=0)

    check_cap("inverse state column norms", inverse_column_norms, 2.0**20)
    maximum_finite_tail = (0.0, None)
    for harmonic, is_sine, spatial_mode in basis_vectors(
        args.temporal_modes, args.spatial_modes
    ):
        raw = direct_raw_tail_column(
            centered,
            harmonic,
            is_sine,
            spatial_mode,
            frequency,
            nu,
        )
        value = tail_norm(
            raw, args.temporal_modes, args.spatial_modes
        )
        if value > maximum_finite_tail[0]:
            maximum_finite_tail = (
                value,
                (harmonic, "sin" if is_sine else "cos", spatial_mode),
            )

    maximum_coarse = (0.0, None)
    interface_core_max = 0.0
    refine = []
    max_t = args.temporal_modes + candidate_t
    max_x = args.spatial_modes + candidate_x
    for harmonic, is_sine, spatial_mode in basis_vectors(max_t, max_x):
        inside = (
            harmonic <= args.temporal_modes
            and spatial_mode <= args.spatial_modes
        )
        if inside:
            continue
        ahat = direct_ahat_column(
            centered,
            harmonic,
            is_sine,
            spatial_mode,
            frequency,
            nu,
        )
        core = core_part(
            ahat, args.temporal_modes, args.spatial_modes, allowed
        )
        check_cap("interface core entries", core, 2.0**47)
        interface_core_max = max(interface_core_max, np.max(np.abs(core)))
        cross_coarse = float(
            np.dot(inverse_column_norms, np.abs(core))
        )
        raw = direct_raw_tail_column(
            centered,
            harmonic,
            is_sine,
            spatial_mode,
            frequency,
            nu,
        )
        tail = tail_norm(raw, args.temporal_modes, args.spatial_modes)
        total = cross_coarse + tail
        metadata = (
            harmonic,
            "sin" if is_sine else "cos",
            spatial_mode,
            cross_coarse,
            tail,
        )
        if total > maximum_coarse[0]:
            maximum_coarse = (total, metadata)
        if total >= args.refine_threshold:
            refine.append((core, tail, metadata))

    maximum_refined = (0.0, None)
    for core, tail, metadata in refine:
        cross = float(np.sum(np.abs(inverse_state @ core)))
        total = cross + tail
        refined_metadata = metadata[:3] + (cross, tail)
        if total > maximum_refined[0]:
            maximum_refined = (total, refined_metadata)

    # Exhaust the part of the tail outside the finite coupling halo.  For
    # temporal input n >= T+Ut+40, every output has temporal harmonic at
    # least T+40.  The continuous maximum of
    # (a+z)/(a^2+z^2), z>=z0, occurs at max(z0,(sqrt(2)-1)*a).
    real_candidate = np.empty_like(centered.real)
    real_candidate[0] = centered[candidate_t].real
    real_candidate[1 : candidate_t + 1] = 2.0 * centered[candidate_t + 1 :].real
    real_candidate[candidate_t + 1 :] = -2.0 * centered[candidate_t + 1 :].imag
    spatial_l1 = np.sum(np.abs(real_candidate), axis=0)

    temporal_far_start = max_t + 40
    minimum_output_harmonic = temporal_far_start - candidate_t

    def inverse_continuous_sup(spatial_mode, minimum_harmonic):
        k2 = spatial_mode * spatial_mode
        p = abs(nu * (k2 * k2) - k2)
        z0 = frequency * minimum_harmonic
        z = max(z0, (np.sqrt(2.0) - 1.0) * p)
        return (p + z) / (p * p + z * z)

    maximum_temporal_far = (0.0, None)
    # Inputs with k > X+K are covered by the spatial-far estimate below.
    for input_space in range(1, max_x + 1):
        value = 0.0
        for u_space in range(1, candidate_x + 1):
            difference = abs(input_space - u_space)
            if difference:
                value += (
                    0.5
                    * difference
                    * inverse_continuous_sup(
                        difference, minimum_output_harmonic
                    )
                    * spatial_l1[u_space - 1]
                )
            total = input_space + u_space
            value += (
                0.5
                * total
                * inverse_continuous_sup(total, minimum_output_harmonic)
                * spatial_l1[u_space - 1]
            )
        if value > maximum_temporal_far[0]:
            maximum_temporal_far = (value, input_space)

    maximum_temporal_gap = (0.0, None)
    for harmonic, is_sine, spatial_mode in basis_vectors(
        temporal_far_start - 1, max_x
    ):
        if harmonic <= max_t:
            continue
        raw = direct_raw_tail_column(
            centered,
            harmonic,
            is_sine,
            spatial_mode,
            frequency,
            nu,
        )
        value = float(np.sum(np.abs(raw)))
        if value > maximum_temporal_gap[0]:
            maximum_temporal_gap = (
                value,
                (harmonic, "sin" if is_sine else "cos", spatial_mode),
            )

    def inverse_all_time_sup(spatial_mode):
        k2 = spatial_mode * spatial_mode
        p = abs(nu * (k2 * k2) - k2)
        z = (np.sqrt(2.0) - 1.0) * p
        return max(1.0 / p, (p + z) / (p * p + z * z))

    # For input k >= X+K+1 all product modes remain outside the core.  The
    # displayed maximum is scanned over a long finite range; monotonicity of
    # k/(nu*k^4-k^2) beyond this range gives the final analytic enclosure.
    maximum_spatial_far = (0.0, None)
    for input_space in range(max_x + 1, max_x + 2001):
        value = 0.0
        for u_space in range(1, candidate_x + 1):
            difference = input_space - u_space
            value += (
                0.5
                * difference
                * inverse_all_time_sup(difference)
                * spatial_l1[u_space - 1]
            )
            total = input_space + u_space
            value += (
                0.5
                * total
                * inverse_all_time_sup(total)
                * spatial_l1[u_space - 1]
            )
        if value > maximum_spatial_far[0]:
            maximum_spatial_far = (value, input_space)

    # Compute the fully de-aliased residual of the projected polynomial.
    output_t = 2 * candidate_t
    output_x = 2 * candidate_x
    node_count = 2 * output_t + 1
    phases = 2.0 * np.pi * np.arange(node_count) / node_count
    evaluation = np.exp(
        1j
        * phases[:, None]
        * np.arange(-candidate_t, candidate_t + 1)[None, :]
    )
    values = (evaluation @ centered).real
    nonlinear = np.empty((node_count, output_x))
    from diagnose_smooth_cap import (
        apply_raw_linear_inverse_real,
        apply_sinv_real,
        real_time_coefficients,
        spatial_product_derivative_matrix,
        temporal_derivative,
        temporal_projection,
    )

    for row_index, row in enumerate(values):
        padded = np.zeros(output_x)
        padded[:candidate_x] = row
        nonlinear[row_index] = (
            0.5
            * spatial_product_derivative_matrix(row, output_x)
            @ padded
        )
    residual = temporal_projection(output_t, phases) @ nonlinear
    candidate_real = real_time_coefficients(centered, candidate_t)
    linear = (
        frequency * temporal_derivative(candidate_t) @ candidate_real
        + (
            nu * np.arange(1, candidate_x + 1) ** 4
            - np.arange(1, candidate_x + 1) ** 2
        )[None, :]
        * candidate_real
    )
    residual[0, :candidate_x] += linear[0]
    residual[1 : candidate_t + 1, :candidate_x] += linear[
        1 : candidate_t + 1
    ]
    residual[
        output_t + 1 : output_t + candidate_t + 1, :candidate_x
    ] += linear[candidate_t + 1 :]
    smoothed_residual = apply_sinv_real(residual, frequency, nu)
    raw_residual = apply_raw_linear_inverse_real(residual, frequency, nu)
    residual_finite = float(
        np.sum(
            np.abs(
                inverse_state
                @ core_part(
                    smoothed_residual,
                    args.temporal_modes,
                    args.spatial_modes,
                    allowed,
                )
            )
        )
    )
    residual_tail = tail_norm(
        raw_residual, args.temporal_modes, args.spatial_modes
    )

    # Quadratic coefficient: ||B*S_c^-1*d_theta|| plus one half of
    # ||B*S_c^-1*d_x||.  Both are block diagonal between the finite block and
    # the raw-linear tail preconditioner.
    sinv_allowed = constants["sinv_allowed"]
    derivative_allowed = constants["derivative_allowed"]
    finite_theta = float(
        np.linalg.norm(
            inverse_state @ (sinv_allowed @ derivative_allowed), 1
        )
    )
    spatial_indices = np.tile(
        np.arange(1, args.spatial_modes + 1),
        2 * args.temporal_modes + 1,
    )[allowed]
    finite_space = float(
        np.linalg.norm(
            inverse_state
            @ (sinv_allowed * spatial_indices[None, :]),
            1,
        )
    )
    tail_theta = (1.0 + np.sqrt(2.0)) / (2.0 * frequency)
    # Continuous symbol bound for the tail space derivative.
    z_factor = np.sqrt(2.0) - 1.0
    tail_space_candidates = []
    for spatial_mode in range(1, args.spatial_modes + 1):
        k2 = spatial_mode * spatial_mode
        p = abs(nu * (k2 * k2) - k2)
        z0 = frequency * (args.temporal_modes + 1)
        z = max(z0, z_factor * p)
        tail_space_candidates.append(
            spatial_mode * (p + z) / (p * p + z * z)
        )
    spatial_mode = args.spatial_modes + 1
    k2 = spatial_mode * spatial_mode
    p = abs(nu * (k2 * k2) - k2)
    z = z_factor * p
    tail_space_candidates.append(
        spatial_mode * max(1.0 / p, (p + z) / (p * p + z * z))
    )
    tail_space = max(tail_space_candidates)
    quadratic_bound = max(finite_theta, tail_theta) + 0.5 * max(
        finite_space, tail_space
    )
    # The frequency is also a finite input column. Its state output includes
    # the candidate's spatial modes beyond K, which must not be omitted.
    full_candidate_real = real_time_coefficients(centered, candidate_t)
    frequency_tail = tail_norm(
        apply_raw_linear_inverse_real(
            temporal_derivative(candidate_t) @ full_candidate_real, frequency, nu
        ), args.temporal_modes, args.spatial_modes)

    summary_values = [finite_defect, np.linalg.norm(finite_operator, 1),
                      maximum_finite_tail[0], frequency_tail, maximum_coarse[0],
                      maximum_refined[0], maximum_temporal_gap[0], maximum_temporal_far[0],
                      maximum_spatial_far[0], quadratic_bound, args.refine_threshold]
    check_cap("floating-point proof summaries", summary_values, 2.0**100)
    print(f"dimension={len(inverse)}")
    print(f"range checks: physical_coeff_max={np.max(np.abs(physical)):.17g}, "
          f"finite_operator_max={np.max(np.abs(finite_operator)):.17g}, "
          f"min_raw_symbol={np.min(np.abs(raw_symbols)):.17g}, "
          f"core_max={interface_core_max:.17g}, inverse_state_norm_max={max(inverse_column_norms):.17g}, "
          f"largest_direct_column={(2*(temporal_far_start-1+candidate_t)+1)*(max_x+candidate_x)}")
    print(f"finite_defect={finite_defect:.16e}")
    print(f"inverse_norm_1={np.linalg.norm(inverse, 1):.16e}")
    print(
        "maximum_finite_to_tail="
        f"{maximum_finite_tail[0]:.16e},mode={maximum_finite_tail[1]}"
    )
    print(
        "maximum_coarse_tail_column="
        f"{maximum_coarse[0]:.16e},mode={maximum_coarse[1]}"
    )
    print(f"refined_column_count={len(refine)}")
    print(
        "maximum_refined_tail_column="
        f"{maximum_refined[0]:.16e},mode={maximum_refined[1]}"
    )
    print(
        "scanned_tail_halo="
        f"time<= {max_t},space<= {max_x}"
    )
    print(f"frequency={constants['frequency']:.16e}")
    print(f"nu={constants['nu']:.16e}")
    print(
        "maximum_temporal_gap="
        f"{maximum_temporal_gap[0]:.16e},mode={maximum_temporal_gap[1]}"
    )
    print(
        "maximum_temporal_far="
        f"{maximum_temporal_far[0]:.16e},space={maximum_temporal_far[1]},"
        f"input_time>={temporal_far_start}"
    )
    print(
        "maximum_spatial_far="
        f"{maximum_spatial_far[0]:.16e},space={maximum_spatial_far[1]}"
    )
    print(f"residual_finite={residual_finite:.16e}")
    print(f"residual_tail={residual_tail:.16e}")
    print(f"quadratic_bound={quadratic_bound:.16e}")

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        savemat(
            args.output,
            {
                "temporal_modes": args.temporal_modes,
                "spatial_modes": args.spatial_modes,
                "candidate_temporal_modes": candidate_t,
                "candidate_spatial_modes": candidate_x,
                "dimension": len(inverse),
                "finite_defect_mid": finite_defect,
                "finite_operator_norm_1": np.linalg.norm(finite_operator, 1),
                "inverse_norm_1": np.linalg.norm(inverse, 1),
                "maximum_finite_to_tail_mid": maximum_finite_tail[0],
                "frequency_to_tail_mid": frequency_tail,
                "maximum_coarse_tail_column_mid": maximum_coarse[0],
                "maximum_refined_tail_column_mid": maximum_refined[0],
                "refine_threshold": args.refine_threshold,
                "maximum_temporal_gap_mid": maximum_temporal_gap[0],
                "maximum_temporal_far_mid": maximum_temporal_far[0],
                "maximum_spatial_far_mid": maximum_spatial_far[0],
                "residual_finite_mid": residual_finite,
                "residual_tail_mid": residual_tail,
                "quadratic_bound_mid": quadratic_bound,
                "finite_theta_mid": finite_theta,
                "finite_space_mid": finite_space,
                "tail_theta_mid": tail_theta,
                "tail_space_mid": tail_space,
                "frequency_mid": frequency,
                "nu_mid": nu,
                "q_mid": q,
                "reference_velocity_time_fourier": reference_physical,
                "reference_frequency": reference_frequency,
                "raw_symbol_min_mid": np.min(np.abs(raw_symbols)),
                "interface_core_max": interface_core_max,
                "inverse_state_norm_max": max(inverse_column_norms),
                "projected_velocity_time_fourier": physical,
                "source_frequency": np.squeeze(data["frequency"]),
                "source_interval_length": ell,
                "symmetric": int(SYMMETRIC),
                # This finite-rank operator is part of the mathematical
                # certificate.  It is regenerated rather than committed.
                "finite_inverse": inverse,
                "phase_row": constants["phase_row"],
                "allowed": allowed,
                "phase_reference_used": int(args.phase_reference is not None),
            },
            do_compression=True,
        )


if __name__ == "__main__":
    main()
