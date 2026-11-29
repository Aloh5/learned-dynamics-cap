"""Check recorded Octave/INTLAB diagnostic enclosures independently."""

from fractions import Fraction
from pathlib import Path
import struct
import sys


def dyadic(hexadecimal):
    return Fraction.from_float(struct.unpack(">d", bytes.fromhex(hexadecimal))[0])


def check(log_path):
    hundredth_dyadic = Fraction.from_float(0.1) ** 2
    # Independent decimal brackets wider than the error of their last digit.
    pi = Fraction("3.14159265358979323846264338327950288")
    e = Fraction("2.71828182845904523536028747135266249")
    last_place = Fraction(1, 10**35)
    sqrt_two = Fraction("1.41421356237309504880168872420969807")
    sqrt_three_half = Fraction("0.86602540378443864676372317075293618")
    exact = {
        "decimal": Fraction(1, 10),
        "one_third": Fraction(1, 3),
        "tiny_product": Fraction(1, 2**1023),
        "real_power": Fraction(101, 100) ** 80,
        "sin": Fraction(1, 2),
        "cos": Fraction(1, 2),
        "complex_product_real": Fraction(1, 8),
        "complex_product_imag": -Fraction(3, 32),
        "complex_reciprocal_real": Fraction(3, 25),
        "complex_reciprocal_imag": -Fraction(4, 25),
        "complex_exp_real": Fraction(1, 2),
        "complex_abs": Fraction(5),
        "matrix_product": 220 * hundredth_dyadic,
        "real_norm": 220 * Fraction.from_float(0.1),
        "real_sum": 220 * Fraction.from_float(0.1),
        "complex_matrix_real": -660 * hundredth_dyadic,
        "complex_matrix_imag": 880 * hundredth_dyadic,
    }
    expected = {name: (value, value) for name, value in exact.items()}
    for name, value in {
        "pi": pi, "exp": e, "sqrt_two": sqrt_two, "complex_exp_imag": sqrt_three_half
    }.items():
        expected[name] = (value-last_place, value+last_place)

    seen = set()
    for line in Path(log_path).read_text(errors="replace").splitlines():
        if not line.startswith("CAP_DIAGNOSTIC "):
            continue
        _, name, lower, upper = line.split()
        exact_lower, exact_upper = expected[name]
        if not dyadic(lower) <= exact_lower <= exact_upper <= dyadic(upper):
            raise ArithmeticError(f"Diagnostic enclosure failed: {name}")
        seen.add(name)
    if seen != expected.keys():
        raise RuntimeError(f"Missing diagnostics: {expected.keys() - seen}")
    print(f"{len(seen)} independent enclosure checks passed.")


if __name__ == "__main__":
    check(sys.argv[1])
