"""Outward interval certificates for linear error-reducing corrections."""

from functools import lru_cache
from fractions import Fraction
from math import isfinite
from pathlib import Path
import sys
from time import perf_counter

LEGACY = Path(__file__).resolve().parents[2] / "code"
if str(LEGACY) not in sys.path:
    sys.path.insert(0, str(LEGACY))

import numpy as np
from mpmath import iv

from enclosure import (eigenmode, endpoints, inner, interval_waves, lower,
                       midpoint, nonnegative, norm_squared, upper)


def lval(x):
    return iv.mpf(x.numerator) / x.denominator


def enclosed_coefficient(value):
    return lval(value) if isinstance(value, Fraction) else iv.mpf(float(value))


def dot(x, y):
    return sum((a * b for a, b in zip(x, y)), iv.mpf(0))


def square(x):
    return sum((a**2 for a in x), iv.mpf(0))


def gram(atoms):
    return tuple(tuple(inner(a, b) for b in atoms[:i + 1]) for i, a in enumerate(atoms))


def quadratic(matrix, vec):
    return sum((row[i] * vec[i]**2 + 2 * vec[i] * dot(row[:i], vec[:i])
                for i, row in enumerate(matrix)), iv.mpf(0))


def radius2(rv2, rb2, shift2, theta):
    value = (1 - theta) * rv2 + theta * rb2 - theta * (1 - theta) * shift2
    return nonnegative(value)


def lens_floor(rv2, rb2, shift2, pairing, dual_norm, denominator=16):
    """Return a certified lower endpoint and numerator for a finite theta search."""
    if denominator < 1:
        raise ValueError("The search needs both endpoints.")
    candidates = []
    for n in range(denominator + 1):
        theta = iv.mpf(n) / denominator
        radius = iv.sqrt(radius2(rv2, rb2, shift2, theta)).b
        candidates.append(((theta * pairing - radius * dual_norm.b).a, n))
    return max(candidates, key=lambda candidate: candidate[0])


def select_step(corr, direction2):
    """Choose a binary64 step and certify that exact stored value."""
    if corr <= 0 or direction2.b <= 0:
        return {"alpha": 0.0, "alpha_hex": "0x0.0p+0", "floor": 0.0}
    alpha = min(1.0, max(0.0, lower(corr / direction2.b)))
    encoded = iv.mpf(alpha)
    gain = lower((2 * encoded * corr - encoded**2 * direction2.b).a)
    if not (isfinite(gain) and gain > 0):
        return {"alpha": 0.0, "alpha_hex": "0x0.0p+0", "floor": 0.0}
    return {"alpha": alpha, "alpha_hex": alpha.hex(), "floor": gain}


@lru_cache(maxsize=12000)
def source_mode(source, i, j):
    return inner(interval_waves(source), eigenmode(i, j)[1])


class Space:
    """Caches verified Gram entries and mode rows for one fixed feature space."""

    def __init__(self, waves, problem):
        self.problem = problem
        self.waves = waves
        self.images = tuple(problem.apply((wave,)) for wave in waves)
        self.atoms = tuple(interval_waves((wave,)) for wave in waves)
        self.applied = tuple(interval_waves(group) for group in self.images)
        self.mass = gram(self.atoms)
        self.stiff = gram(self.applied)
        self.modes = {}
        self.sources = {}

    def mode(self, i, j):
        key = i, j
        if key not in self.modes:
            _, phi = eigenmode(i, j)
            moment = tuple(inner(atom, phi) for atom in self.atoms)
            lam = iv.pi**2 * lval(self.problem.eigenfactor(i, j)) + lval(self.problem.reaction)
            operator = (tuple(lam * value for value in moment) if self.problem.is_diagonal
                        else tuple(inner(atom, phi) for atom in self.applied))
            self.modes[key] = moment, operator, lam
        return self.modes[key]

    def spectral_source(self, problem, cutoff):
        rows, values = [], []
        for i in range(1, cutoff + 1):
            for j in range(1, cutoff + 1):
                moment, _, lam = self.mode(i, j)
                rows.append([midpoint(x) for x in moment])
                values.append(midpoint(source_mode(problem.source, i, j) / lam))
        return np.array(rows).T @ np.array(values), np.array(values)

    def mass_matrix(self):
        result = np.empty((len(self.waves), len(self.waves)))
        for i, row in enumerate(self.mass):
            for j, value in enumerate(row):
                result[i, j] = result[j, i] = midpoint(value)
        return result

    def source(self, problem):
        if problem.source not in self.sources:
            load = interval_waves(problem.source)
            self.sources[problem.source] = norm_squared(load), tuple(
                inner(load, atom) for atom in self.applied)
        return self.sources[problem.source]


class Correction:
    def __init__(self, space, problem, ca, cb):
        self.space = space
        self.problem = problem
        self.a = tuple(enclosed_coefficient(c) for c in ca)
        self.b = tuple(enclosed_coefficient(c) for c in cb)
        self.d = tuple(b - a for a, b in zip(self.a, self.b))
        source2, source_cross = space.source(problem)
        self.r2 = tuple(nonnegative(source2 - 2 * dot(source_cross, c)
                                    + quadratic(space.stiff, c)) for c in (self.a, self.b))
        self.d2 = nonnegative(quadratic(space.mass, self.d))
        self.ad2 = nonnegative(quadratic(space.stiff, self.d))
        self.values = {}

    def cutoff(self, cutoff, denominator):
        p = self.problem
        indices = [(i, j) for i in range(1, cutoff + 1) for j in range(1, cutoff + 1)]
        for i, j in indices:
            if (i, j) not in self.values:
                q, aq, lam = self.space.mode(i, j)
                src = source_mode(p.source, i, j)
                self.values[i, j] = (dot(q, self.d), src - dot(aq, self.a),
                                     src - dot(aq, self.b), dot(aq, self.d), lam)
        dy, rv, rb, ad, lam = zip(*(self.values[key] for key in indices))
        rv2 = nonnegative(self.r2[0] - square(rv))
        rb2 = nonnegative(self.r2[1] - square(rb))
        c2 = nonnegative(self.ad2 - square(ad))
        dy2 = nonnegative(self.d2 - square(dy))
        lam_low = (iv.pi**2 * lval(min(p.ax, p.ax + p.slope) + p.ay) + lval(p.reaction)).a
        if p.is_diagonal:
            outside = min(p.eigenfactor(cutoff + 1, 1), p.eigenfactor(1, cutoff + 1))
            lam_out = iv.pi**2 * lval(outside) + lval(p.reaction)
            y = tuple(x / l for x, l in zip(dy, lam))
            mu = dot(rv, y)
            t = iv.sqrt(dy2) / lam_out
            one = (mu - iv.sqrt(rv2).b * t.b).a
            support, numerator = lens_floor(rv2, rb2, c2, dy2, t, denominator)
            lens = (mu.a + support).a
            approx = (mu - iv.sqrt(self.r2[0]).b * iv.sqrt(dy2).b / lam_low).a
            low_a, low_b = (square(tuple(a / l for a, l in zip(r, lam))) for r in (rv, rb))
            diff = (low_a - low_b - rb2 / lam_out**2).a
            adjoint_defect = iv.sqrt(dy2)
        else:
            midpoint_ax = p.ax + p.slope / 2
            reference_lam = [iv.pi**2 * lval(midpoint_ax * i * i + p.ay * j * j)
                             + lval(p.reaction) for i, j in indices]
            y = tuple(x / l for x, l in zip(dy, reference_lam))
            mu = dot(rv, y)
            dx = iv.sqrt(square(tuple(i * iv.pi * c for (i, _), c in zip(indices, y))))
            dxx = iv.sqrt(square(tuple(i**2 * iv.pi**2 * c for (i, _), c in zip(indices, y))))
            adjoint_defect = iv.sqrt(dy2) + lval(abs(p.slope)) * (dxx / 2 + dx)
            delta = adjoint_defect / lam_low
            candidates = []
            for n in range(denominator + 1):
                theta = iv.mpf(n) / denominator
                modes = tuple(x - theta * a for x, a in zip(rv, ad))
                radius = iv.sqrt(nonnegative(square(modes) + radius2(rv2, rb2, c2, theta)))
                candidates.append(((theta * self.d2 + dot(modes, y) - delta.b * radius.b).a, n))
            lens, numerator = max(candidates, key=lambda item: item[0])
            one, approx = candidates[0][0], candidates[0][0]
            diff = (-self.r2[1] / lam_low**2).a
        separate_corr = ((self.d2.a + diff) / 2).a
        combined = max(lens, separate_corr)
        projected = 0.0 if self.d2.a <= 0 else min(1.0, max(0.0, midpoint(mu / self.d2)))
        return {
            "projected_alpha": projected, "theta_numerator": numerator,
            "approx": select_step(approx, self.d2), "one": select_step(one, self.d2),
            "lens": select_step(lens, self.d2), "joint": select_step(combined, self.d2),
            "separate": select_step(separate_corr, self.d2),
            "endpoint": {"one": lower(2 * one - self.d2.b), "lens": lower(2 * lens - self.d2.b),
                         "joint": max(lower(2 * combined - self.d2.b), lower(diff)),
                         "separate": lower(diff)},
            "residual_before_tail_sq": endpoints(rv2), "residual_after_tail_sq": endpoints(rb2),
            "shift_tail_sq": endpoints(c2), "direction_tail_sq": endpoints(dy2),
            "direction_sq": endpoints(self.d2), "projected_cross": endpoints(mu),
            "adjoint_defect_upper": upper(adjoint_defect),
            "cross_floors": {"approx": lower(approx), "one": lower(one), "lens": lower(lens),
                             "joint": lower(combined), "separate": lower(separate_corr)},
        }


def progressive(correction, cutoffs, denominator, target, complete=False):
    """Inspect nested blocks, keep the strongest certified step, and record actual work."""
    readings = {}
    best, stop, reached = {"alpha": 0.0, "alpha_hex": "0x0.0p+0", "floor": 0.0}, None, False
    threshold = upper(iv.mpf(target) * correction.d2)
    for cutoff in cutoffs:
        start = perf_counter()
        verdict = correction.cutoff(cutoff, denominator)
        verdict["incremental_seconds"] = perf_counter() - start
        readings[cutoff] = verdict
        if stop is None:
            best = max(best, verdict["joint"], key=lambda candidate: candidate["floor"])
            reached = best["floor"] > 0 and best["floor"] >= threshold
            if reached or cutoff == cutoffs[-1]:
                stop = cutoff
                if not complete:
                    break
    return readings, {**best, "stop_cutoff": stop, "modes": stop**2, "threshold_reached": reached}


def set_precision(digits):
    """Discard every precision-dependent legacy interval cache before changing precision."""
    from enclosure import monomial_integral, polynomial_integral, product_integral
    for cached in (monomial_integral, polynomial_integral, product_integral, eigenmode, source_mode):
        cached.cache_clear()
    iv.dps = digits
