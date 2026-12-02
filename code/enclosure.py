"""Analytic interval integrals and the paired Poisson correction audit."""

from functools import lru_cache
from math import inf, nextafter

from mpmath import iv

from pde import mode_indices, operator, sine_mode

iv.dps = 42


def atom(wave):
    return wave.kx, wave.ky, wave.sine, wave.px, wave.py


def interval_waves(waves, factor=1, target=None):
    terms = {} if target is None else target
    for wave in waves:
        key = atom(wave)
        scale = (iv.mpf(wave.scale.numerator) / wave.scale.denominator
                 * iv.pi**wave.pi_power * factor)
        terms[key] = terms.get(key, 0) + scale
    return terms


def neural_terms(waves, coefficients, apply_operator=False, target=None, sign=1):
    result = {} if target is None else target
    for wave, coefficient in zip(waves, coefficients):
        differentiated = operator((wave,)) if apply_operator else (wave,)
        interval_waves(differentiated, factor=sign * coefficient, target=result)
    return result


@lru_cache(maxsize=None)
def monomial_integral(power, frequency):
    """Integral of x**power * exp(i*pi*frequency*x), via integration by parts."""
    if frequency == 0:
        return iv.mpc(iv.mpf(1) / (power + 1))
    boundary = -1 if frequency % 2 else 1
    inverse = iv.mpc(0, -1 / (iv.pi * frequency))
    if power == 0:
        return (boundary - 1) * inverse
    return (boundary - power * monomial_integral(power - 1, frequency)) * inverse


@lru_cache(maxsize=None)
def polynomial_integral(poly, frequency):
    return sum(coefficient * monomial_integral(power, frequency)
               for power, coefficient in enumerate(poly) if coefficient)


@lru_cache(maxsize=None)
def multiply_polynomials(left, right):
    result = [0] * (len(left) + len(right) - 1)
    for i, a in enumerate(left):
        for j, b in enumerate(right):
            result[i + j] += a * b
    return tuple(result)


@lru_cache(maxsize=180000)
def product_integral(left, right):
    """Separable analytic integral using product-to-sum identities."""
    ax, ay, a_sine, apx, apy = left
    bx, by, b_sine, bpx, bpy = right
    if b_sine and not a_sine:
        return product_integral(right, left)
    px = multiply_polynomials(apx, bpx)
    py = multiply_polynomials(apy, bpy)
    plus = polynomial_integral(px, ax + bx) * polynomial_integral(py, ay + by)
    minus = polynomial_integral(px, ax - bx) * polynomial_integral(py, ay - by)
    if a_sine and b_sine:
        return (minus.real - plus.real) / 2
    if a_sine:
        return (plus.imag + minus.imag) / 2
    return (plus.real + minus.real) / 2


def inner(left, right):
    return sum((a * b * product_integral(k, l)
                for k, a in left.items() for l, b in right.items()), iv.mpf(0))


def norm_squared(terms):
    coefficients = list(terms.items())
    norm = iv.mpf(0)
    for index, (key, weight) in enumerate(coefficients):
        norm += weight**2 * product_integral(key, key)
        norm += 2 * weight * sum((other * product_integral(key, other_key)
                                 for other_key, other in coefficients[:index]), iv.mpf(0))
    return nonnegative(norm)


def nonnegative(value):
    if value.b < 0:
        raise ArithmeticError("Enclosure excludes the known nonnegative quantity.")
    return iv.mpf([max(iv.mpf(0), value.a), value.b])


def lower(value):
    number = float(value.a)
    return nextafter(number, -inf) if value.a != 0 else number


def upper(value):
    number = float(value.b)
    return nextafter(number, inf) if value.b != 0 else number


def endpoints(value):
    return [lower(value), upper(value)]


def midpoint(value):
    return float(value.mid)


@lru_cache(maxsize=None)
def eigenmode(i, j):
    eigenvalue = iv.pi**2 * (i**2 + j**2)
    return eigenvalue, interval_waves(sine_mode(i, j, normalized=True))


@lru_cache(maxsize=None)
def forcing_modes(source, cutoff):
    exact_source = interval_waves(source)
    result = {}
    for i, j in mode_indices(cutoff):
        eigenvalue, mode = eigenmode(i, j)
        result[i, j] = inner(exact_source, mode) / eigenvalue
    return result


def delta_certificate(mu, residual_tail, direction_tail, direction_squared, next_lambda):
    """Return exact-real interval bounds and select an audited binary step."""
    radius = iv.sqrt(residual_tail) * iv.sqrt(direction_tail) / next_lambda
    cross_lower = (mu - radius).a
    gain_endpoint = 2 * iv.mpf([cross_lower, (mu + radius).b]) - direction_squared
    optimistic = 0.0
    if direction_squared.a > 0:
        optimistic = min(1.0, max(0.0, midpoint(mu / direction_squared)))
    alpha = 0.0
    guaranteed_gain = iv.mpf(0)
    if cross_lower > 0 and direction_squared.b > 0:
        alpha = min(1.0, lower(cross_lower / direction_squared.b))
        if alpha > 0:
            exact_alpha = iv.mpf(alpha)
            guaranteed_gain = (2 * exact_alpha * cross_lower
                               - exact_alpha**2 * direction_squared.b).a
        if alpha <= 0 or lower(guaranteed_gain) <= 0:
            alpha, guaranteed_gain = 0.0, iv.mpf(0)
    return {
        "alpha": alpha,
        "alpha_projected": optimistic,
        "gain_floor": lower(guaranteed_gain),
        "endpoint_gain_interval": endpoints(gain_endpoint),
        "projected_cross_interval": endpoints(mu),
        "tail_cross_radius_upper": upper(radius),
    }


def certify_pair(waves, source, ca, cb, cutoffs):
    # Interpret the two stored binary coefficients and their difference as exact reals.
    a = [iv.mpf(float(value)) for value in ca]
    b = [iv.mpf(float(value)) for value in cb]
    d = [right - left for left, right in zip(a, b)]
    trial_a, correction = neural_terms(waves, a), neural_terms(waves, d)
    r_a = neural_terms(waves, a, apply_operator=True, target=interval_waves(source), sign=-1)
    r_b = neural_terms(waves, b, apply_operator=True, target=interval_waves(source), sign=-1)
    r_a_squared, r_b_squared = norm_squared(r_a), norm_squared(r_b)
    d_squared = norm_squared(correction)
    dimension = max(cutoffs)
    force = forcing_modes(source, dimension)
    modes = {}
    for (i, j), solution_moment in force.items():
        lam, mode = eigenmode(i, j)
        d_moment = inner(correction, mode)
        error_a = solution_moment - inner(trial_a, mode)
        modes[i, j] = lam, error_a, error_a - d_moment, d_moment

    report = {}
    for cutoff in cutoffs:
        next_lambda = iv.pi**2 * ((cutoff + 1)**2 + 1)
        retained = [modes[indices] for indices in mode_indices(cutoff)]
        mu = sum(ea * dm for _, ea, _, dm in retained)
        low_a = sum(ea**2 for _, ea, _, _ in retained)
        low_b = sum(eb**2 for _, _, eb, _ in retained)
        ra_tail = nonnegative(r_a_squared - sum((lam * ea)**2 for lam, ea, _, _ in retained))
        rb_tail = nonnegative(r_b_squared - sum((lam * eb)**2 for lam, _, eb, _ in retained))
        d_tail = nonnegative(d_squared - sum(dm**2 for _, _, _, dm in retained))
        result = delta_certificate(mu, ra_tail, d_tail, d_squared, next_lambda)
        separate = low_a - (low_b + rb_tail / next_lambda**2)
        result.update(separate_endpoint_gain_floor=lower(separate),
                      incumbent_residual_l2_upper=upper(iv.sqrt(r_a_squared)),
                      proposal_residual_l2_upper=upper(iv.sqrt(r_b_squared)),
                      residual_tail_l2_upper=upper(iv.sqrt(ra_tail)),
                      direction_tail_l2_upper=upper(iv.sqrt(d_tail)),
                      direction_l2_squared_interval=endpoints(d_squared),
                      absolute_a_squared=(lower(low_a), upper(low_a + ra_tail / next_lambda**2)),
                      absolute_b_squared=(lower(low_b), upper(low_b + rb_tail / next_lambda**2)))
        report[cutoff] = result
    return report
