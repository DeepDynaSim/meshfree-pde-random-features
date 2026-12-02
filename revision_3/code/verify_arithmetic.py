"""Independently replay archived PDE certificates with directed dyadic arithmetic.

The archive replay imports only the Python standard library. The optional
production probes call the previous implementation solely to obtain values
to check against the independent reference.
"""

import argparse
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from hashlib import sha256
import json
from math import comb, factorial, isqrt, isfinite, nextafter
from pathlib import Path
import platform
import sys
from time import perf_counter


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT.parent / "revision_2"
BITS = 240
SCALE = 1 << BITS
WALL = (0, 1, -1)
UNIT = (1,)
RULES = ("approx", "one", "lens", "joint", "separate")
LENSES = ("one", "lens", "joint", "separate")
POISSON = (Fraction(1), Fraction(1), Fraction(0), Fraction(0))
OPERATORS = {
    "anisotropic": (Fraction(1, 4), Fraction(3), Fraction(0), Fraction(0)),
    "reaction": (Fraction(1), Fraction(1), Fraction(80), Fraction(0)),
    "variable": (Fraction(1), Fraction(1), Fraction(0), Fraction(1, 2)),
}
MODES = {
    "smooth": ((1, 1, "1"), (2, 3, "0.23")),
    "multiscale": ((1, 1, "1"), (9, 7, "0.06")),
    "high_frequency": ((1, 1, "1"), (13, 11, "0.12"), (19, 6, "0.07")),
    "mixed_sign": ((1, 1, "0.15"), (8, 9, "-0.18"),
                   (15, 6, "0.13"), (12, 17, "-0.11")),
    "anisotropic": ((2, 1, "1"), (1, 4, "0.24"), (7, 2, "-0.10")),
    "reaction": ((1, 1, "0.70"), (5, 3, "0.24"), (3, 8, "-0.16")),
    "variable": ((1, 2, "1"), (5, 3, "0.22"), (3, 6, "-0.12")),
}


def require(condition, *context):
    if not condition:
        raise ArithmeticError(str(context))


def ceil_ratio(numerator, denominator):
    return -((-numerator) // denominator)


@dataclass(frozen=True)
class Dyad:
    """Both integers denote endpoints divided by the common scale 2**BITS."""

    lo: int
    hi: int

    def __add__(self, other):
        return Dyad(self.lo + other.lo, self.hi + other.hi)

    def __sub__(self, other):
        return Dyad(self.lo - other.hi, self.hi - other.lo)

    def __mul__(self, other):
        products = (self.lo * other.lo, self.lo * other.hi,
                    self.hi * other.lo, self.hi * other.hi)
        return Dyad(min(products) >> BITS, ceil_ratio(max(products), SCALE))

    def __truediv__(self, other):
        require(other.lo > 0, "positive divisor", other)
        pairs = tuple((x << BITS, y) for x in (self.lo, self.hi)
                      for y in (other.lo, other.hi))
        return Dyad(min(x // y for x, y in pairs), max(ceil_ratio(x, y) for x, y in pairs))

    def times(self, integer):
        a, b = self.lo * integer, self.hi * integer
        return Dyad(min(a, b), max(a, b))

    def positive(self):
        require(self.hi >= 0, "nonnegative analytic quantity", self)
        return Dyad(max(0, self.lo), self.hi)

    def square(self):
        a, b = self.lo**2, self.hi**2
        return Dyad((0 if self.lo <= 0 <= self.hi else min(a, b)) >> BITS,
                    ceil_ratio(max(a, b), SCALE))

    def sqrt(self):
        value = self.positive()
        upper = isqrt(value.hi << BITS)
        return Dyad(isqrt(value.lo << BITS), upper + (upper**2 < value.hi << BITS))


def rational(value):
    top, bottom = value.as_integer_ratio() if isinstance(value, (Fraction, float)) else (value, 1)
    return Dyad((top << BITS) // bottom, ceil_ratio(top << BITS, bottom))


def dyadic_bounds(items):
    return Dyad(max(x.lo for x in items), max(x.hi for x in items))


ZERO, ONE, HALF = rational(0), rational(1), rational(Fraction(1, 2))


def atan_series(reciprocal, count):
    partial = sum(Fraction((-1)**j, (2*j+1)*reciprocal**(2*j+1)) for j in range(count))
    remainder = Fraction((-1)**count, (2*count+1)*reciprocal**(2*count+1))
    return sorted((partial, partial + remainder))


def enclose_pi():
    lo5, hi5 = atan_series(5, 58)
    lo239, hi239 = atan_series(239, 19)
    return Dyad(rational(16*lo5-4*hi239).lo, rational(16*hi5-4*lo239).hi)


PI = enclose_pi()
PI2 = PI.square()


@lru_cache(maxsize=None)
def pi_power(power):
    if power == 0:
        return ONE
    if power < 0:
        return ONE / pi_power(-power)
    return PI * pi_power(power - 1)


@lru_cache(maxsize=None)
def polynomial_product(left, right):
    result = [0] * (len(left) + len(right) - 1)
    for i, a in enumerate(left):
        for j, b in enumerate(right):
            result[i+j] += a*b
    return tuple(result)


@lru_cache(maxsize=None)
def integral_monomial(degree, frequency):
    """Boundary evaluation of the finite exponential antiderivative."""
    if frequency == 0:
        return rational(Fraction(1, degree + 1)), ZERO
    parity = -1 if frequency % 2 else 1
    real = imaginary = ZERO
    for derivative in range(degree + 1):
        order = derivative + 1
        numerator = (-1)**derivative * factorial(degree)//factorial(degree-derivative)
        numerator *= parity - (degree == derivative)
        if numerator:
            component = rational(Fraction(numerator, frequency**order)) * pi_power(-order)
            quadrature = (-order) % 4
            if quadrature % 2:
                imaginary = imaginary + component.times(1 if quadrature == 1 else -1)
            else:
                real = real + component.times(1 if quadrature == 0 else -1)
    return real, imaginary


@lru_cache(maxsize=None)
def integral_profile(profile, frequency):
    real = imaginary = ZERO
    for degree, coefficient in enumerate(profile):
        if coefficient:
            a, b = integral_monomial(degree, frequency)
            real = real + a.times(coefficient)
            imaginary = imaginary + b.times(coefficient)
    return real, imaginary


@lru_cache(maxsize=180000)
def atom_inner(left, right):
    """Integrate expanded complex exponentials. Keep only the real component."""
    if left > right:
        return atom_inner(right, left)
    kx, ky, sine, px, py = left
    lx, ly, cos_sine, qx, qy = right
    x, y = polynomial_product(px, qx), polynomial_product(py, qy)
    result = ZERO
    for s in (-1, 1):
        for t in (-1, 1):
            real_x, imag_x = integral_profile(x, s*kx+t*lx)
            real_y, imag_y = integral_profile(y, s*ky+t*ly)
            if sine == cos_sine:
                component = real_x*real_y - imag_x*imag_y
                result = result + component.times(-s*t if sine else 1)
            else:
                component = real_x*imag_y + imag_x*real_y
                result = result + component.times(s if sine else t)
    return result * rational(Fraction(1, 4))


def polynomial_derivative(profile, degree):
    return tuple(profile[i] * factorial(i)//factorial(i-degree)
                 for i in range(degree, len(profile)))


def terms_as_tuple(terms):
    combined = {}
    for atom, coefficient in terms:
        combined[atom] = combined.get(atom, ZERO) + coefficient
    return tuple((atom, coefficient) for atom, coefficient in sorted(combined.items())
                 if coefficient.lo or coefficient.hi)


@lru_cache(maxsize=None)
def operator_image(atom, operator):
    """Apply -div(a grad)+reaction by polynomial and phase derivatives."""
    i, j, sine, px, py = atom
    ax, ay, reaction, slope = operator
    terms = [(atom, rational(reaction))] if reaction else []
    for axis, frequency, profile, diffusion in ((0, i, px, ax), (1, j, py, ay)):
        for order in range(3):
            p = polynomial_derivative(profile, 2-order)
            if not any(p) or (order and not frequency):
                continue
            k = -(1, (1 if sine else -1), -1)[order] * comb(2, order) * frequency**order
            toggled = sine ^ (order == 1)
            basis = (i, j, toggled, p, py) if axis == 0 else (i, j, toggled, px, p)
            terms.append((basis, rational(diffusion*k)*pi_power(order)))
            if axis == 0 and slope:
                terms.append(((i, j, toggled, (0,)+p, py), rational(slope*k)*pi_power(order)))
        if axis == 0 and slope:
            p = polynomial_derivative(profile, 1)
            if any(p):
                terms.append(((i, j, sine, p, py), rational(-slope)))
            if frequency:
                sign = 1 if sine else -1
                terms.append(((i, j, not sine, px, py), rational(-slope*sign*frequency)*PI))
    return terms_as_tuple(terms)


@lru_cache(maxsize=250000)
def series_inner(left, right):
    return sum((a*b*atom_inner(i, j) for i, a in left for j, b in right), ZERO)


def wave(i, j, sine=False, px=UNIT, py=UNIT):
    return i, j, sine, px, py


@lru_cache(maxsize=None)
def normalized_mode(i, j):
    return (wave(i, -j), ONE), (wave(i, j), ONE.times(-1))


def even_sine_power_coefficients(power):
    return tuple((power-2*j, Fraction((-1)**(j+power//2)*comb(power, j), 2**power))
                 for j in range(power + 1))


@lru_cache(maxsize=None)
def problem(name):
    operator = OPERATORS.get(name, POISSON)
    if name == "prescribed":
        return operator, (), ((wave(0, 0), ONE), (wave(6, 4), rational(Fraction(7, 20))),
                              (wave(6, -4), rational(Fraction(7, 20))))
    if name == "localized":
        exact = terms_as_tuple((wave(i, j), rational(a*b))
                               for i, a in even_sine_power_coefficients(8)
                               for j, b in even_sine_power_coefficients(10))
    else:
        exact = terms_as_tuple((atom, coefficient * rational(Fraction(weight)/2))
                               for i, j, weight in MODES[name]
                               for atom, coefficient in normalized_mode(i, j))
    source = terms_as_tuple((atom, k*v) for base, k in exact
                            for atom, v in operator_image(base, operator))
    return operator, exact, source


def dot(a, b):
    return sum((x*y for x, y in zip(a, b)), ZERO)


def squared(values):
    return sum((x.square() for x in values), ZERO)


def quadratic(matrix, coefficients):
    return sum((row[i]*coefficients[i].square()
                + (coefficients[i]*dot(row[:i], coefficients[:i])).times(2)
                for i, row in enumerate(matrix)), ZERO)


def gram(series):
    return tuple(tuple(series_inner(current, old) for old in series[:i+1])
                 for i, current in enumerate(series))


def observed_bound(record, actual, counters, cell, tag, relation="lower"):
    """Check ordering against exact binary64 values, with zero tolerance."""
    if relation == "enclosure":
        lo, hi = map(Fraction.from_float, record)
        require(lo*SCALE <= actual.lo <= actual.hi <= hi*SCALE, tag, cell, record, actual)
    else:
        number = Fraction.from_float(record)*SCALE
        condition = number <= actual.lo if relation == "lower" else number >= actual.hi
        require(condition, tag, cell, record, actual)
    counters[tag] += 1


def check_saved_step(record, corr, norm, counters, cell, continuum=None):
    saved = float.fromhex(record["alpha_hex"])
    require(0 <= saved <= 1 and saved == record["alpha"], "binary blend", cell)
    require((saved > 0) == (record["floor"] > 0), "acceptance iff positive floor", cell)
    require(isfinite(record["floor"]) and record["floor"] >= 0, "gain floor", cell)
    alpha = rational(saved)
    gain = (alpha*corr).times(2) - alpha.square()*norm
    observed_bound(record["floor"], gain, counters, cell, "finite_model_step_floors")
    if continuum is not None:
        true_gain = (alpha*continuum).times(2) - alpha.square()*norm
        observed_bound(record["floor"], true_gain, counters, cell, "manufactured_step_floors")
        counters["positive_manufactured_step_floors"] += saved > 0


def cutoff_stats(rows, norms, operator, cutoff, denominator):
    ax, ay, reaction, slope = operator
    d2, ad2, rv2, rb2 = norms
    dy, adv, rv, rb, eigen = zip(*rows)
    h2, p2, c2, e2 = ((total-squared(values)).positive() for total, values in
                      ((rv2, rv), (rb2, rb), (ad2, adv), (d2, dy)))
    lambda_min = PI2*rational(min(ax, ax+slope)+ay) + rational(reaction)
    moment_y = tuple(d/l for d, l in zip(dy, eigen))
    mu = dot(rv, moment_y)
    direction_tail = e2.sqrt()
    n = cutoff+1
    if not slope:
        lambda_out = PI2*rational(min(ax*n*n+ay, ax+ay*n*n)) + rational(reaction)
        t = direction_tail/lambda_out
        defect = direction_tail
        one = mu - h2.sqrt()*t
        approx = mu - rv2.sqrt()*direction_tail/lambda_min
        retained_errors = tuple(squared(x/lam for x, lam in zip(r, eigen)) for r in (rv, rb))
        separate = retained_errors[0] - retained_errors[1] - p2/lambda_out.square()
    else:
        indices = [(i, j) for i in range(1, n) for j in range(1, n)]
        derivative = squared(PI.times(i)*y for (i, _), y in zip(indices, moment_y)).sqrt()
        curvature = squared(PI2.times(i*i)*y for (i, _), y in zip(indices, moment_y)).sqrt()
        defect = direction_tail + rational(abs(slope))*(curvature*HALF+derivative)
        delta = defect/lambda_min
        separate = ZERO - rb2/lambda_min.square()

    candidates = []
    for j in range(denominator+1):
        theta = rational(Fraction(j, denominator))
        radius2 = (ONE-theta)*h2 + theta*p2 - theta*(ONE-theta)*c2
        if slope:
            filtered = [r-theta*a for r, a in zip(rv, adv)]
            candidates.append(theta*d2 + dot(filtered, moment_y)
                              - delta*(squared(filtered)+radius2).sqrt())
        else:
            candidates.append(mu + theta*e2 - radius2.sqrt()*t)
    if slope:
        approx = one = candidates[0]
    lens = dyadic_bounds(candidates)
    separate_corr = HALF*(d2+separate)
    joint = dyadic_bounds((lens, separate_corr))
    return {
        "intervals": {"residual_before_tail_sq": h2, "residual_after_tail_sq": p2,
                      "shift_tail_sq": c2, "direction_tail_sq": e2,
                      "direction_sq": d2, "projected_cross": mu},
        "defect": defect,
        "theta": candidates,
        "cross": {"approx": approx, "one": one, "lens": lens,
                  "joint": joint, "separate": separate_corr},
        "endpoint": {"one": one.times(2)-d2, "lens": lens.times(2)-d2,
                     "joint": dyadic_bounds((joint.times(2)-d2, separate)), "separate": separate},
    }


def archive_trial(trial, denominator, target, counters):
    name, seed = trial["case"], trial["seed"]
    operator, exact, source = problem(name)
    ax, ay, reaction, slope = operator
    atoms = tuple(wave(*q, px=WALL, py=WALL) for q in trial["dictionary"])
    features = tuple(((atom, ONE),) for atom in atoms)
    images = tuple(operator_image(atom, operator) for atom in atoms)
    incumbent, proposal = (tuple(rational(float.fromhex(x)) for x in readout)
                           for readout in trial["readouts_hex"][:2])
    direction = tuple(b-a for a, b in zip(incumbent, proposal))
    mass, residual = gram(features), gram(images)
    source_squared = series_inner(source, source)
    source_cross = tuple(series_inner(source, image) for image in images)
    r2 = tuple((source_squared-dot(source_cross, c).times(2)+quadratic(residual, c)).positive()
               for c in (incumbent, proposal))
    d2 = quadratic(mass, direction).positive()
    ad2 = quadratic(residual, direction).positive()
    continuum = None
    if exact:
        exact_cross = tuple(series_inner(exact, feature) for feature in features)
        mass_c = tuple(dot(row[:i+1], direction[:i+1])
                       + sum((mass[j][i]*direction[j] for j in range(i+1, len(atoms))), ZERO)
                       for i, row in enumerate(mass))
        continuum = dot(exact_cross, direction)-dot(incumbent, mass_c)
    cutoffs = sorted(map(int, trial["cuts"]))
    mode_rows = {}
    for i in range(1, cutoffs[-1]+1):
        for j in range(1, cutoffs[-1]+1):
            mode = normalized_mode(i, j)
            eig = PI2*rational((ax+slope/2)*i*i+ay*j*j) + rational(reaction)
            test = tuple(series_inner(f, mode) for f in features)
            a_test = (tuple(series_inner(f, mode) for f in images) if slope
                      else tuple(eig*m for m in test))
            src = series_inner(source, mode)
            mode_rows[i, j] = (dot(test, direction), dot(a_test, direction),
                               src-dot(a_test, incumbent), src-dot(a_test, proposal), eig)

    best_step, stopped = None, False
    threshold = target*d2
    for cutoff in cutoffs:
        cell = name, seed, cutoff
        archive = trial["cuts"][str(cutoff)]
        rows = [mode_rows[i, j] for i in range(1, cutoff+1) for j in range(1, cutoff+1)]
        check = cutoff_stats(rows, (d2, ad2, *r2), operator, cutoff, denominator)
        for field, expected in check["intervals"].items():
            observed_bound(archive[field], expected, counters, cell, "archived_interval_enclosures", "enclosure")
        observed_bound(archive["adjoint_defect_upper"], check["defect"], counters,
                       cell, "archived_adjoint_bounds", "upper")
        theta = archive["theta_numerator"]
        require(0 <= theta <= denominator and check["theta"][theta].hi >= check["cross"]["lens"].lo,
                "theta is a maximizing grid weight or an unresolved tie", cell, theta)
        if exact:
            observed_bound(archive["endpoint"]["joint"], continuum.times(2)-d2, counters,
                           cell, "manufactured_combined_full_step_floors")
        for key in RULES:
            corr = check["cross"][key]
            observed_bound(archive["cross_floors"][key], corr, counters,
                           (cell, key), "archived_correlation_floors")
            if continuum is not None:
                observed_bound(archive["cross_floors"][key], continuum, counters,
                               (cell, key), "manufactured_correlation_floors")
            check_saved_step(archive[key], corr, d2, counters, (cell, key), continuum)
        for key in LENSES:
            observed_bound(archive["endpoint"][key], check["endpoint"][key], counters,
                           (cell, key), "finite_model_full_step_floors")
            if continuum is not None:
                observed_bound(archive["endpoint"][key], continuum.times(2)-d2, counters,
                               (cell, key), "manufactured_full_step_floors")
        counters["archived_cutoffs"] += 1
        if not stopped:
            step = archive["joint"]
            if best_step is None or step["floor"] > best_step["floor"]:
                best_step = step
            best = Fraction.from_float(best_step["floor"])*SCALE
            reached = best > 0 and best >= threshold.hi
            require(reached or best < threshold.lo, "unresolved adaptive threshold", cell)
            if reached or cutoff == cutoffs[-1]:
                adapted = trial["adaptive"]
                require(adapted["threshold_reached"] == reached
                        and adapted["stop_cutoff"] == cutoff
                        and adapted["modes"] == cutoff**2
                        and all(adapted[k] == best_step[k] for k in ("alpha", "alpha_hex", "floor")),
                        "archived progressive decision", cell)
                stopped = True
                counters["archived_progressive_decisions"] += 1
    counters["archived_trials"] += 1
    counters["manufactured_trials"] += bool(exact)


def verified_file(path):
    checksums = BASE / "SHA256SUMS.txt"
    expected = dict(line.split("  ", 1)[::-1] for line in checksums.read_text(encoding="utf-8").splitlines())
    data = path.read_bytes()
    digest = sha256(data).hexdigest()
    require(digest == expected[path.relative_to(BASE).as_posix()], "frozen input hash", path)
    return json.loads(data), digest


def run_archive(max_seeds=None):
    archive, digest = verified_file(BASE / "results/study.json")
    config, config_digest = verified_file(BASE / "data/protocol.json")
    require(config == archive["protocol"], "archived protocol")
    seeds = set(config["seeds"][:max_seeds])
    trials = [row for row in archive["trials"] if row["seed"] in seeds]
    require(len(trials) == len(seeds)*len(config["cases"])
            and {(t["case"], t["seed"]) for t in trials} == {
                (case, seed) for seed in seeds for case in config["cases"]}, "frozen run matrix")
    counts = Counter()
    begin = perf_counter()
    for t in trials:
        archive_trial(t, config["theta_denominator"], rational(config["relative_target"]), counts)
    return {"status": "passed", "algorithm": "stdlib integer outward intervals on a 2**-240 dyadic grid",
            "pi_enclosure": {"lower_numerator": str(PI.lo), "upper_numerator": str(PI.hi),
                             "denominator_power_of_two": BITS},
            "archive_sha256": digest, "protocol_sha256": config_digest,
            "counts": dict(counts), "tolerance": 0, "wall_seconds": perf_counter()-begin}


def run_channel():
    channel, digest = verified_file(BASE / "results/channel.json")
    config, config_digest = verified_file(BASE / "data/channel_protocol.json")
    require(config == channel["config"], "archived channel protocol")
    features = tuple(((wave(0, j, sine, py=WALL), ONE),) for j, sine in channel["dictionary"])
    images = tuple(operator_image(atom, POISSON) for ((atom, _),) in features)
    a, b = (tuple(rational(float.fromhex(x)) for x in v) for v in channel["readouts_hex"])
    d = tuple(y-x for x, y in zip(a, b))
    exact = ((wave(0, 0, py=WALL), HALF),)
    source = ((wave(0, 0), ONE),)
    mass, stiffness = gram(features), gram(images)
    source_cross = tuple(series_inner(source, image) for image in images)
    exact_cross = tuple(series_inner(exact, feature) for feature in features)
    mass_d = tuple(dot(row, d[:i+1])+sum((mass[j][i]*d[j] for j in range(i+1, len(d))), ZERO)
                   for i, row in enumerate(mass))
    d2, ad2 = quadratic(mass, d).positive(), quadratic(stiffness, d).positive()
    residuals2 = [(ONE-dot(source_cross, v).times(2)+quadratic(stiffness, v)).positive()
                  for v in (a, b)]
    correlation = dot(exact_cross, d)-dot(a, mass_d)
    modes = []
    for k in range(1, max(config["audit_cutoffs"])+1):
        phi = ((wave(0, k, True), rational(2).sqrt()),)
        mass_row = tuple(series_inner(f, phi) for f in features)
        eigen = PI2.times(k*k)
        image_row = tuple(m*eigen for m in mass_row)
        load = series_inner(source, phi)
        modes.append((load-dot(image_row, a), load-dot(image_row, b),
                      dot(mass_row, d), dot(image_row, d), eigen))
    counts = Counter()
    for k in config["audit_cutoffs"]:
        rv, rb, dk, ak, eigen = zip(*modes[:k])
        h2, p2, e2, c2 = ((total-squared(values)).positive() for total, values in
                          zip((*residuals2, d2, ad2), (rv, rb, dk, ak)))
        mu = dot(rv, [x/l for x, l in zip(dk, eigen)])
        norm_z = e2.sqrt()/PI2.times((k+1)**2)
        candidates = []
        for t in range(17):
            theta = rational(Fraction(t, 16))
            radius2 = (ONE-theta)*h2+theta*p2-theta*(ONE-theta)*c2
            candidates.append(mu+theta*e2-radius2.sqrt()*norm_z)
        model_correlation = dyadic_bounds(candidates)
        actual = channel["cuts"][str(k)]
        for field, expected in (("residual_before_tail_sq", h2), ("residual_after_tail_sq", p2),
                                ("direction_sq", d2)):
            observed_bound(actual[field], expected, counts, k, "archived_interval_enclosures", "enclosure")
        theta = actual["theta_numerator"]
        require(0 <= theta <= 16 and candidates[theta].hi >= model_correlation.lo, "channel theta", k)
        check_saved_step(actual, model_correlation, d2, counts, k, correlation)
        counts["archived_cutoffs"] += 1
    return {"channel_sha256": digest, "protocol_sha256": config_digest, "counts": dict(counts)}


def fraction_sqrt_bounds(value, bits=380):
    scale = 1 << bits
    root = isqrt((value.numerator << (2*bits)) // value.denominator)
    lower = Fraction(root, scale)
    upper = lower if lower**2 == value else Fraction(root+1, scale)
    return lower, upper


def exact_grid(a2, b2, c2, pairing, norm_squared, denominator):
    bounds = []
    for i in range(denominator+1):
        theta = Fraction(i, denominator)
        variance = (1-theta)*a2+theta*b2-theta*(1-theta)*c2
        lo, hi = fraction_sqrt_bounds(variance*norm_squared)
        bounds.append((theta*pairing-hi, theta*pairing-lo))
    return bounds


def from_mpf_bits(encoded):
    sign, significand, exponent, bit_count = encoded
    require(bit_count >= 0, "finite encoded endpoint", encoded)
    return (-1)**sign * Fraction(significand) * Fraction(2)**exponent


def run_probes():
    """Re-execute the production arithmetic for previously untested fixtures."""
    sys.path.insert(0, str(BASE / "code"))
    import joint
    import enclosure
    from mpmath import iv

    def to_iv(value):
        q = Fraction(value)
        return iv.mpf(q.numerator)/q.denominator

    counts = Counter()
    cases = {
        "inner_tangent": (4, 9, 1, 2, 4, 16),
        "outer_tangent": (1, 4, 9, 3, 1, 15),
        "tiny_intersection": (4, 9, 25-Fraction(1, 1 << 110), 5, 2, 15),
        "zero_radius_and_dual": (0, 16, 9, 0, 0, 16),
        "negative_pairing": (25, 25, 36, -12, 68, 16),
        "non_dyadic_grid": (2, 8, 4, Fraction(5, 7), Fraction(11, 6), 13),
    }
    steps = {
        "unit_endpoint": (Fraction(7, 4), Fraction(1, 2), True),
        "no_direction": (Fraction(1, 2), Fraction(0), False),
        "negative_directional_derivative": (-Fraction(1, 1 << 120), Fraction(1), False),
        "subnormal_blend_nonrepresentable_gain": (Fraction(1, 1 << 1072), Fraction(1), False),
        "nonrepresentable_gain": (Fraction(1, 1 << 1100), Fraction(1, 1 << 1100), False),
        "representable_tiny_gain": (Fraction(1, 1 << 500), Fraction(1, 1 << 450), True),
        "large_representable": (Fraction(1 << 970), Fraction(1 << 970), True),
    }
    for precision in (24, 42, 60):
        joint.set_precision(precision)
        for name, (a2, b2, c2, pairing, norm_squared, denominator) in cases.items():
            reference = exact_grid(a2, b2, c2, pairing, Fraction(norm_squared), denominator)
            quoted, winner = joint.lens_floor(*(to_iv(x) for x in (a2, b2, c2, pairing)),
                                             iv.sqrt(to_iv(norm_squared)), denominator)
            value = from_mpf_bits(quoted._mpi_[0])
            require(value <= reference[winner][0], "edge selected lower bound", name, precision)
            best_upper = max(hi for _, hi in reference)
            require(best_upper-value <= Fraction(1, 10**(precision//3)), "edge grid optimum", name, precision)
            counts["finite_grid_fixtures"] += 1
        for label, (correlation, direction2, accepts) in steps.items():
            result = joint.select_step(to_iv(correlation).a, to_iv(direction2))
            alpha = Fraction.from_float(float.fromhex(result["alpha_hex"]))
            floor = Fraction.from_float(result["floor"])
            require(0 <= alpha <= 1 and alpha == Fraction.from_float(result["alpha"])
                    and floor <= 2*alpha*correlation-alpha**2*direction2
                    and (alpha > 0 and floor > 0) == accepts,
                    "adversarial stored blend", label, precision)
            if not accepts:
                require(alpha == floor == 0, "abstention", label, precision)
            counts["stored_step_fixtures"] += 1
        for power in (0, 40, 400):
            v = float(2**power)
            w = nextafter(v, float("inf"))
            reference = (Fraction.from_float(v)-Fraction.from_float(w))**2/900
            p = (0, 0, False, WALL, WALL)
            q = (0, 0, False, WALL+(0,), WALL)
            lower, upper = map(from_mpf_bits, enclosure.norm_squared({p: iv.mpf(v), q: -iv.mpf(w)})._mpi_)
            require(lower <= reference <= upper, "strong Gram cancellation", power, precision)
            counts["cancellation_fixtures"] += 1
        for c2 in (9, 4+Fraction(1, 1 << 48)):
            try:
                joint.lens_floor(to_iv(1), to_iv(1), to_iv(c2), to_iv(0), to_iv(1))
            except (ValueError, ArithmeticError):
                counts["disjoint_with_sampled_witness"] += 1
            else:
                raise ArithmeticError(("missed sampled infeasibility", c2, precision))
        # This is deliberately outside the production function's feasible domain.
        # The minimum radius is negative only between grid points near theta=1/3.
        c2 = 9+Fraction(1, 10**12)
        _, index = joint.lens_floor(to_iv(1), to_iv(4), to_iv(c2), to_iv(0), to_iv(1))
        require(0 <= index <= 16, "off-grid infeasibility probe", precision)
        counts["off_grid_infeasibility_limitation"] += 1
    return {"backend": "mpmath outputs compared to exact Fraction or integer-root brackets",
            "counts": dict(counts), "precision_digits": [24, 42, 60],
            "limitation": "Finite grid clamping is not a general feasibility test for arbitrary radii. A shared residual guarantees feasibility in the experiment."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-seeds", type=int)
    parser.add_argument("--probe-only", action="store_true")
    parser.add_argument("--output", type=Path)
    arguments = parser.parse_args()
    report = ({"status": "passed", "channel": run_channel(), "production_probes": run_probes()}
              if arguments.probe_only else run_archive(arguments.max_seeds))
    report["python"] = platform.python_version()
    output = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if arguments.output is not None:
        arguments.output.write_text(output, encoding="utf-8")
    print(output, end="")


if __name__ == "__main__":
    main()
