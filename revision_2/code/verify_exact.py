"""Independently check moment enclosures and sampled lens floors using Fraction."""

import argparse
from collections import Counter
from fractions import Fraction
from functools import lru_cache
from importlib import import_module
from itertools import product
import json
from math import ceil, factorial, floor, inf, isqrt, nextafter
from pathlib import Path
from random import Random
import sys

from mpmath import iv


HERE = Path(__file__).resolve().parent
LEGACY = HERE.parents[1] / "code"
ZERO = (Fraction(0), Fraction(0))
I_POWERS = ((1, 0), (0, 1), (-1, 0), (0, -1))


def scaled_add(target, source, scale=1):
    """Add a complex Laurent polynomial with rational coefficients."""
    for power, coefficient in source.items():
        a, b = target.get(power, ZERO)
        c, d = coefficient
        target[power] = (a + scale * c, b + scale * d)


def complex_product(left, right):
    a, b = left
    c, d = right
    return a * c - b * d, a * d + b * c


def laurent_product(left, right):
    result = {}
    for a, ca in left.items():
        for b, cb in right.items():
            scaled_add(result, {a + b: complex_product(ca, cb)})
    return result


@lru_cache(maxsize=None)
def exact_monomial(power, frequency):
    if frequency == 0:
        return {0: (Fraction(1, power + 1), Fraction(0))}
    result = {}
    boundary = -1 if frequency % 2 else 1
    for j in range(power + 1):
        inverse = j + 1
        falling = factorial(power) // factorial(power - j)
        coefficient = Fraction((-1)**j * falling * (boundary - (j == power)),
                               frequency**inverse)
        real, imag = I_POWERS[(-inverse) % 4]
        result[-inverse] = (real * coefficient, imag * coefficient)
    return result


@lru_cache(maxsize=None)
def exact_polynomial(poly, frequency):
    result = {}
    for power, coefficient in enumerate(poly):
        if coefficient:
            scaled_add(result, exact_monomial(power, frequency), coefficient)
    return result


def convolve(left, right):
    result = [0] * (len(left) + len(right) - 1)
    for i, a in enumerate(left):
        for j, b in enumerate(right):
            result[i + j] += a * b
    return tuple(result)


def exponential_terms(sine):
    half = Fraction(1, 2)
    if sine:
        return ((1, (0, -half)), (-1, (0, half)))
    return ((1, (half, 0)), (-1, (half, 0)))


def exact_product(left, right):
    """Multiply Euler expansions and integrate in separated coordinates."""
    ax, ay, a_sine, apx, apy = left
    bx, by, b_sine, bpx, bpy = right
    px, py = convolve(apx, bpx), convolve(apy, bpy)
    result = {}
    for a_sign, a_scale in exponential_terms(a_sine):
        for b_sign, b_scale in exponential_terms(b_sine):
            kx = a_sign * ax + b_sign * bx
            ky = a_sign * ay + b_sign * by
            tensor = laurent_product(exact_polynomial(px, kx), exact_polynomial(py, ky))
            scale = complex_product(a_scale, b_scale)
            rotated = {k: complex_product(value, scale) for k, value in tensor.items()}
            scaled_add(result, rotated)
    return result


def arctan_bracket(reciprocal, terms):
    partial = sum(Fraction((-1)**j, (2 * j + 1) * reciprocal**(2 * j + 1))
                  for j in range(terms))
    next_term = Fraction((-1)**terms, (2 * terms + 1) * reciprocal**(2 * terms + 1))
    return sorted((partial, partial + next_term))


@lru_cache(maxsize=1)
def pi_bracket():
    """Machin identity with alternating-series rational bounds, rounded out to dyadics."""
    a_lo, a_hi = arctan_bracket(5, 128)
    b_lo, b_hi = arctan_bracket(239, 36)
    lo = 16 * a_lo - 4 * b_hi
    hi = 16 * a_hi - 4 * b_lo
    denominator = 1 << 360
    return (Fraction(floor(lo * denominator), denominator),
            Fraction(ceil(hi * denominator), denominator))


@lru_cache(maxsize=None)
def pi_power(power):
    lo, hi = pi_bracket()
    return sorted((lo**power, hi**power))


def enclose_component(poly, component):
    lo = hi = Fraction(0)
    for power, coefficient in poly.items():
        value = coefficient[component]
        if value:
            a, b = sorted(value * x for x in pi_power(power))
            lo, hi = lo + a, hi + b
    return lo, hi


def exact_mpf_end(encoded):
    sign, mantissa, exponent, bit_count = encoded
    if bit_count < 0:
        raise AssertionError("A verification endpoint must be finite.")
    return (-1)**sign * Fraction(mantissa) * Fraction(2)**exponent


def interval_bounds(value):
    return tuple(exact_mpf_end(endpoint) for endpoint in value._mpi_)


def must_enclose(production, reference, label):
    lo, hi = interval_bounds(production)
    ref_lo, ref_hi = reference
    if lo > ref_lo or hi < ref_hi:
        raise AssertionError(f"Exact bracket not enclosed in {label}.")


def as_interval(value):
    value = Fraction(value)
    return iv.mpf(value.numerator) / value.denominator


def sqrt_bracket(value, bits=340):
    scale = 1 << bits
    base = isqrt((value.numerator * scale**2) // value.denominator)
    lo = Fraction(base, scale)
    hi = lo if lo**2 == value else Fraction(base + 1, scale)
    return lo, hi


def clear_moment_cache(enclosure):
    for name in ("monomial_integral", "polynomial_integral", "product_integral",
                 "eigenmode", "forcing_modes"):
        function = getattr(enclosure, name, None)
        if function is not None and hasattr(function, "cache_clear"):
            function.cache_clear()


def check_moments(enclosure, counts):
    must_enclose(+iv.pi, pi_bracket(), "pi")
    counts["pi_enclosures"] += 1
    for m, k in product(range(10), (-17, -8, -2, -1, 0, 1, 3, 7, 16)):
        actual = enclosure.monomial_integral(m, k)
        expected = exact_monomial(m, k)
        for component, value in enumerate((actual.real, actual.imag)):
            must_enclose(value, enclose_component(expected, component), f"J({m},{k})")
            counts["monomial_components"] += 1
    shapes = ((1,), (0, 1, -1), (2, 0, -3, 4), (1, -2, 1, 0, 1))
    rng = Random(20261129)
    for _ in range(36):
        kx, ky, lx, ly = (rng.randrange(-7, 8) for _ in range(4))
        px, py, qx, qy = (rng.choice(shapes) for _ in range(4))
        for sine_a, sine_b in product((False, True), repeat=2):
            a, b = (kx, ky, sine_a, px, py), (lx, ly, sine_b, qx, qy)
            exact = exact_product(a, b)
            assert all(imag == 0 for _, imag in exact.values())
            must_enclose(enclosure.product_integral(a, b),
                         enclose_component(exact, 0), f"Gram({a},{b})")
            counts["gram_entries"] += 1


def check_primitives(enclosure, counts):
    floats = (0., -0., .3, -15.625, 2.**40, nextafter(2.**40, inf),
              float.fromhex("0x0.0000000000001p-1022"),
              float.fromhex("0x1.fffffffffffffp+1023"))
    for value in floats:
        exact = Fraction.from_float(value)
        assert interval_bounds(iv.mpf(value)) == (exact, exact)
        counts["exact_binary_inputs"] += 1
    for a, b in zip(floats[1:], floats):
        delta = Fraction.from_float(a) - Fraction.from_float(b)
        must_enclose(iv.mpf(a) - iv.mpf(b), (delta, delta), "binary direction difference")
        counts["direction_subtractions"] += 1

    rng = Random(29062026)
    for _ in range(40):
        a, b, c, d = (Fraction(rng.randrange(-80, 81), rng.randrange(1, 48))
                      for _ in range(4))
        p = iv.mpc(as_interval(a), as_interval(b))
        q = iv.mpc(as_interval(c), as_interval(d))
        z = p * q
        for got, want in zip((z.real, z.imag), complex_product((a, b), (c, d))):
            must_enclose(got, (want, want), "complex product")
            counts["complex_components"] += 1
        if c or d:
            z = p / q
            denominator = c*c + d*d
            want = (a*c + b*d)/denominator, (b*c - a*d)/denominator
            for got, exact in zip((z.real, z.imag), want):
                must_enclose(got, (exact, exact), "complex quotient")
                counts["complex_components"] += 1

    for sign in (-1, 1):
        positive_order = Fraction(sign, 10**400)
        value = as_interval(positive_order)
        lower, upper = enclosure.lower(value), enclosure.upper(value)
        assert Fraction.from_float(lower) <= positive_order <= Fraction.from_float(upper)
        counts["outward_export_checks"] += 1

    if hasattr(enclosure, "delta_certificate"):
        tiny = as_interval(Fraction(1, 10**400))
        decision = enclosure.delta_certificate(tiny, iv.mpf(0), iv.mpf(0), tiny, iv.mpf(1))
        assert decision["alpha"] == 0 and decision["gain_floor"] == 0
        counts["near_zero_step_checks"] += 1


def check_cancellation(enclosure, counts):
    wall = (0, 1, -1)
    a = (2, -3, True, wall, wall)
    b = (-2, 3, True, wall, wall)
    v, w = 2.**40, nextafter(2.**40, inf)
    exact_coefficient = Fraction.from_float(v) - Fraction.from_float(w)
    expected = {}
    scaled_add(expected, exact_product(a, a), exact_coefficient**2)
    actual = enclosure.norm_squared({a: iv.mpf(v), b: iv.mpf(w)})
    must_enclose(actual, enclose_component(expected, 0), "mass Gram cancellation")
    counts["cancellation_cases"] += 1
    lo, hi = interval_bounds(actual)
    return float(hi - lo)


def reference_lens_grid(a2, b2, c2, pairing, norm2, denominator):
    result = []
    for i in range(denominator + 1):
        theta = Fraction(i, denominator)
        radius2 = (1-theta)*a2 + theta*b2 - theta*(1-theta)*c2
        lo, hi = sqrt_bracket(Fraction(norm2 * radius2))
        result.append((theta*pairing - hi, theta*pairing - lo))
    return result


def check_lens(joint, counts):
    near_tangent = (10 - Fraction(1, 1 << 40))**2
    cases = {
        "both_active": (25, 25, 36, 0, 1, Fraction(-4)),
        "both_active_non_dyadic": (25, 25, 36, 12, 68, Fraction(-26)),
        "nested": (1, 81, 9, 2, 4, Fraction(-2)),
        "nested_reverse": (81, 1, 9, 2, 4, Fraction(0)),
        "concentric": (16, 4, 0, 0, 9, Fraction(-6)),
        "exterior_tangent": (4, 9, 25, 15, 25, Fraction(6)),
        "near_tangent": (25, 25, near_tangent, 0, 1, None),
        "zero_incumbent_radius": (0, 16, 9, 2, 4, Fraction(0)),
        "zero_proposal_radius": (16, 0, 9, 2, 4, Fraction(2)),
        "zero_dual": (2, 2, 1, 0, 0, Fraction(0)),
        "pi_scaled": (121, 90, 62, 37, Fraction(77, 3), None),
    }
    for name, (a2, b2, c2, pairing, norm2, continuous) in cases.items():
        denominator = 16
        references = reference_lens_grid(a2, b2, c2, pairing, norm2, denominator)
        bound, index = joint.lens_floor(as_interval(a2), as_interval(b2), as_interval(c2),
                                        as_interval(pairing), iv.sqrt(as_interval(norm2)),
                                        denominator=denominator)
        assert isinstance(index, int) and 0 <= index <= denominator, name
        exported_floor, _ = interval_bounds(bound)
        ref_lower, _ = references[index]
        assert exported_floor <= ref_lower, name
        reference_best = max(hi for lo, hi in references)
        tolerance = Fraction(1, 10**(iv.dps//2 - 1))
        assert reference_best - exported_floor <= tolerance, name
        if continuous is not None:
            assert exported_floor <= continuous, name
        if name == "both_active_non_dyadic":
            assert exported_floor < continuous, name
        if name == "both_active":
            assert index == 8 and exported_floor > Fraction(-5), name
        counts["lens_cases"] += 1

    try:
        # At theta=1/2 this inconsistent pair has a strictly negative squared radius.
        joint.lens_floor(iv.mpf(1), iv.mpf(1), iv.mpf(9), iv.mpf(0), iv.mpf(1),
                         denominator=16)
    except (ArithmeticError, ValueError):
        counts["inconsistent_lens_checks"] += 1
    else:
        raise AssertionError("The disjoint lens was accepted.")


def check_stored_steps(joint, counts):
    cases = (
        (Fraction(1, 4), Fraction(1), True),
        (Fraction(3, 4), Fraction(1), True),
        (Fraction(3), Fraction(1), True),
        (Fraction(1, 1 << 70), Fraction(1), True),
        (Fraction(0), Fraction(1), False),
        (Fraction(-1, 4), Fraction(1), False),
        (Fraction(1, 10**400), Fraction(1, 10**400), False),
    )
    for correlation, direction2, accepts in cases:
        result = joint.select_step(as_interval(correlation).a, as_interval(direction2))
        assert float.fromhex(result["alpha_hex"]) == result["alpha"]
        step = Fraction.from_float(result["alpha"])
        gain = Fraction.from_float(result["floor"])
        assert 0 <= step <= 1 and gain <= 2 * step * correlation - step**2 * direction2
        assert (step > 0 and gain > 0) == accepts
        if not accepts:
            assert step == gain == 0
        counts["stored_joint_steps"] += 1


def source_for_normal_sine_mode(wave_type, ax, ay, reaction, slope):
    # u=2 sin(pi*x)sin(pi*y). Form Au independently of Problem.apply.
    terms = []
    for sign in (-1, 1):
        terms.append(wave_type(1, sign, scale=-sign * (ax+ay), pi_power=2))
        if reaction:
            terms.append(wave_type(1, sign, scale=-sign * reaction))
        if slope:
            terms.append(wave_type(1, sign, sine=True, scale=-sign * slope, pi_power=1))
            terms.append(wave_type(1, sign, px=(0, 1), scale=-sign * slope, pi_power=2))
    return tuple(terms)


def check_full_certificates(joint, counts):
    pde = import_module("pde")
    problems = import_module("problems")
    waves = (pde.Wave(0, 0, px=pde.WALL, py=pde.WALL),)
    field_wall_cross = enclose_component({-6: (Fraction(32), Fraction(0))}, 0)
    params = (
        (1, 1, 0, 0),
        (Fraction(1, 4), 3, 0, 0),
        (1, 1, 80, 0),
        (1, 1, 0, Fraction(1, 2)),
    )
    for op_index, operator in enumerate(params):
        ax, ay, reaction, slope = map(Fraction, operator)
        source = source_for_normal_sine_mode(pde.Wave, ax, ay, reaction, slope)
        problem = problems.Problem(f"exact_{op_index}", source, ax=ax, ay=ay,
                                   reaction=reaction, slope=slope)
        space = joint.Space(waves, problem)
        admitted = False
        for ca, cb in ((0., 1.), (.125, -.5), (.125, .125), (0., 100.)):
            correction = joint.Correction(space, problem, (ca,), (cb,))
            a, b = Fraction.from_float(ca), Fraction.from_float(cb)
            coef = b - a
            direction = coef**2 / 900
            cross_lo = min(coef * value for value in field_wall_cross) - a*coef / 900
            for cutoff in (1, 4):
                reading = correction.cutoff(cutoff, denominator=16)
                d_lo, d_hi = map(Fraction.from_float, reading["direction_sq"])
                assert d_lo <= direction <= d_hi
                for method in ("approx", "one", "lens", "joint", "separate"):
                    result = reading[method]
                    step = Fraction.from_float(float.fromhex(result["alpha_hex"]))
                    floor = Fraction.from_float(result["floor"])
                    assert floor <= 2 * step * cross_lo - step**2 * direction
                    if coef <= 0:
                        assert step == floor == 0
                    if method == "joint" and cb == 1. and step > 0:
                        admitted = True
                    counts["full_certificate_floors"] += 1
                for method, bound in reading["endpoint"].items():
                    assert Fraction.from_float(bound) <= 2 * cross_lo - direction, method
                    counts["full_endpoint_floors"] += 1
        assert admitted, problem.name


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--moments", type=Path,
                        default=HERE if (HERE / "enclosure.py").is_file() else LEGACY)
    parser.add_argument("--lens", type=Path, default=HERE)
    parser.add_argument("--moments-only", action="store_true")
    args = parser.parse_args()
    sys.path.insert(0, str(args.lens.resolve()))
    sys.path.insert(0, str(args.moments.resolve()))
    enclosure = import_module("enclosure")
    joint = None if args.moments_only else import_module("joint")

    counts = Counter()
    widths = {}
    for precision in (24, 42, 60):
        iv.dps = precision
        clear_moment_cache(enclosure)
        check_moments(enclosure, counts)
        check_primitives(enclosure, counts)
        widths[str(precision)] = check_cancellation(enclosure, counts)
        if joint is not None:
            check_lens(joint, counts)
            check_stored_steps(joint, counts)
    if joint is not None:
        joint.set_precision(42)
        check_full_certificates(joint, counts)
    location = Path(enclosure.__file__).parent
    if location.is_relative_to(HERE.parents[1]):
        location = location.relative_to(HERE.parents[1])
    result = {"counts": dict(counts), "cancellation_interval_width_by_dps": widths,
              "moments_module": str(location),
              "lens_checked": joint is not None}
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
