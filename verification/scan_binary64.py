"""Run the ordinary KS scan in an inspected, single-thread binary64 process."""

import ctypes
import json
from pathlib import Path
import runpy
import sys

import numpy as np
import scipy.linalg
from threadpoolctl import threadpool_info


def check_arithmetic(probe, label):
    mxcsr = probe.cap_mxcsr()
    print(f"{label}: MXCSR={mxcsr:#06x} (RN={probe.cap_round_to_nearest()})", flush=True)
    if not probe.cap_round_to_nearest() or mxcsr & 0xE040:
        raise RuntimeError("The execution thread must use RN, gradual underflow and no DAZ")
    if not probe.cap_subnormal_arithmetic():
        raise RuntimeError("Scalar binary64 subnormal check failed")


def main():
    probe_path, scan_path = (Path(arg).resolve() for arg in sys.argv[1:3])
    probe = ctypes.CDLL(str(probe_path))
    probe.cap_mxcsr.restype = ctypes.c_uint
    blas = threadpool_info()
    if not blas or any(lib["num_threads"] != 1 for lib in blas):
        raise RuntimeError("Configure BLAS for one thread before starting Python")
    print(json.dumps(blas), flush=True)
    check_arithmetic(probe, "Before scan")
    normal = np.finfo(np.float64).tiny
    half = normal / 2
    data = np.diag([normal, half, 1.0, 1.0])
    multipliers = np.diag([0.5, 2.0, 1.0, 1.0])
    expected = np.array([half, normal, 1.0, 1.0])
    np.testing.assert_array_equal(np.diag(data @ multipliers), expected)
    np.testing.assert_array_equal(data @ np.array([0.5, 2.0, 1.0, 1.0]), expected)
    if np.dot(data[0], multipliers[:, 0]) != half:
        raise RuntimeError("BLAS subnormal dot-product check failed")
    sys.path.insert(0, str(scan_path.parent))
    sys.argv = [str(scan_path), *sys.argv[3:]]
    runpy.run_path(str(scan_path), run_name="__main__")
    check_arithmetic(probe, "After scan")


if __name__ == "__main__":
    main()
