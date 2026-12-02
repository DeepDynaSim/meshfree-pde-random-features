"""Hard-wall random trigonometric features and square Poisson test loads."""

from dataclasses import dataclass, replace
from fractions import Fraction
from math import comb

import numpy as np
from scipy import linalg
from scipy.stats import qmc


@dataclass(frozen=True)
class Wave:
    """Polynomial tensor times sin or cos of pi*(kx*x+ky*y)."""

    kx: int
    ky: int
    sine: bool = False
    px: tuple = (1,)
    py: tuple = (1,)
    scale: Fraction = Fraction(1)
    pi_power: int = 0


WALL = (0, 1, -1)


def derivative(poly, order):
    for _ in range(order):
        poly = tuple(index * value for index, value in enumerate(poly) if index)
    return poly


def differentiate(wave, axis, order):
    profile = wave.px if axis == 0 else wave.py
    frequency = wave.kx if axis == 0 else wave.ky
    for on_trig in range(order + 1):
        on_poly = order - on_trig
        poly = derivative(profile, on_poly)
        if not poly or (on_trig and not frequency):
            continue
        sign = (1, 1 if wave.sine else -1, -1)[on_trig]
        factor = sign * comb(order, on_trig) * frequency**on_trig
        yield replace(wave, sine=wave.sine ^ bool(on_trig % 2),
                      px=poly if axis == 0 else wave.px, py=poly if axis == 1 else wave.py,
                      scale=wave.scale * factor, pi_power=wave.pi_power + on_trig)


def operator(waves):
    return tuple(replace(term, scale=-term.scale) for wave in waves
                 for axis in (0, 1) for term in differentiate(wave, axis, 2))


def evaluate(waves, points):
    x, y = np.asarray(points).T
    output = np.zeros(len(x))
    for wave in waves:
        phase = np.pi * (wave.kx * x + wave.ky * y)
        trig = np.sin(phase) if wave.sine else np.cos(phase)
        output += (float(wave.scale) * np.pi**wave.pi_power * trig
                   * np.polynomial.polynomial.polyval(x, wave.px)
                   * np.polynomial.polynomial.polyval(y, wave.py))
    return output


def sine_mode(i, j, amplitude=Fraction(1), normalized=False):
    scale = amplitude if normalized else amplitude / 2
    return (Wave(i, -j, scale=scale), Wave(i, j, scale=-scale))


def sine_power(power):
    denominator = 2**(2 * power)
    yield 0, Fraction(comb(2 * power, power), denominator)
    for harmonic in range(1, power + 1):
        yield 2 * harmonic, Fraction(2 * (-1)**harmonic * comb(2 * power, power - harmonic),
                                     denominator)


def localized():
    for kx, left in sine_power(4):
        for ky, right in sine_power(5):
            if kx and ky:
                yield Wave(kx, ky, scale=left * right / 2)
                yield Wave(kx, -ky, scale=left * right / 2)
            else:
                yield Wave(kx, ky, scale=left * right)


@dataclass(frozen=True)
class Problem:
    name: str
    source: tuple
    exact: tuple = ()

    def forcing(self, points):
        return evaluate(self.source, points)

    def truth(self, points):
        if not self.exact:
            raise ValueError("This case has a prescribed load only.")
        return evaluate(self.exact, points)


def problems():
    manufactured = {
        "smooth": sine_mode(1, 1) + sine_mode(2, 3, Fraction(23, 100)),
        "multiscale": sine_mode(1, 1) + sine_mode(9, 7, Fraction(3, 50)),
        "localized": tuple(localized()),
    }
    prescribed = (Wave(0, 0), Wave(6, 4, scale=Fraction(7, 20)),
                  Wave(6, -4, scale=Fraction(7, 20)))
    return tuple(Problem(name, operator(exact), exact) for name, exact in manufactured.items()) + (
        Problem("prescribed", prescribed),)


def mode_indices(cutoff):
    return tuple((i, j) for i in range(1, cutoff + 1) for j in range(1, cutoff + 1))


def mode_values(points, modes):
    points = np.asarray(points)
    i, j = np.asarray(modes).T
    return 2 * np.sin(np.pi * points[:, :1] * i) * np.sin(np.pi * points[:, 1:] * j)


def dictionary(size, max_frequency, seed):
    pool = [(kx, ky, sine) for kx in range(max_frequency + 1)
            for ky in range(-max_frequency, max_frequency + 1)
            if kx > 0 or ky > 0 for sine in (False, True)]
    masses = np.array([(1 + np.hypot(kx, ky))**(-1.1) for kx, ky, _ in pool])
    generator = np.random.default_rng(seed)
    choices = generator.choice(len(pool), size - 1, replace=False, p=masses / masses.sum())
    picked = [Wave(*pool[index], px=WALL, py=WALL) for index in choices]
    return (Wave(0, 0, px=WALL, py=WALL), *picked)


def design(waves, points, apply_operator=False):
    return np.column_stack([evaluate(operator((wave,)) if apply_operator else (wave,), points)
                            for wave in waves])


def train_pair(waves, problem, points_power, point_seed, mode_cutoff, weight, ridge):
    points = qmc.Sobol(d=2, scramble=True, seed=point_seed).random_base2(points_power)
    matrix = design(waves, points, apply_operator=True)
    forcing = problem.forcing(points)
    n = len(points)
    modes = mode_indices(mode_cutoff)
    indices = np.asarray(modes)
    # lambda_11 / lambda_ij is dimensionless.
    tests = mode_values(points, modes) * (2 / np.sum(indices**2, axis=1))
    moments = tests.T @ matrix / n
    targets = tests.T @ forcing / n
    regularizer = np.sqrt(ridge) * np.eye(len(waves))
    zeros = np.zeros(len(waves))
    system_a = np.vstack((matrix / np.sqrt(n), regularizer))
    rhs_a = np.concatenate((forcing / np.sqrt(n), zeros))
    system_b = np.vstack((np.sqrt(weight / n) * matrix, moments, regularizer))
    rhs_b = np.concatenate((np.sqrt(weight / n) * forcing, targets, zeros))
    ca = linalg.lstsq(system_a, rhs_a, lapack_driver="gelsd")[0]
    cb = linalg.lstsq(system_b, rhs_b, lapack_driver="gelsd")[0]
    return ca, cb
