"""Frozen square test problems and independent finite-difference references."""

from dataclasses import dataclass, replace
from fractions import Fraction
from time import perf_counter

import numpy as np
from scipy.fft import dstn, idstn
from scipy.sparse import diags, eye, kron
from scipy.sparse.linalg import spsolve

if __name__ == "__main__":
    from pathlib import Path
    import sys

    sys.path.append(str(Path(__file__).resolve().parents[2] / "code"))

from independent_reference.solver import PoissonFD
from pde import WALL, Wave, differentiate, evaluate, localized, sine_mode


@dataclass(frozen=True)
class Problem:
    """Dirichlet operator on the unit square with positive diffusion."""

    name: str
    source: tuple
    exact: tuple = ()
    ax: Fraction = Fraction(1)
    ay: Fraction = Fraction(1)
    reaction: Fraction = Fraction(0)
    slope: Fraction = Fraction(0)

    def __post_init__(self):
        if min(self.ax, self.ax + self.slope, self.ay) <= 0 or self.reaction < 0:
            raise ValueError("the diffusion must be positive and the reaction nonnegative")

    @property
    def is_diagonal(self):
        """Whether the continuous Dirichlet sine modes diagonalize the operator."""
        return self.slope == 0

    def eigenfactor(self, i, j):
        """Return the factor of pi squared in the constant-operator eigenvalue."""
        return self.ax * i * i + self.ay * j * j

    def apply(self, waves):
        """Use the product rule to evaluate A on the exact real wave algebra."""
        result = []
        for wave in waves:
            for term in differentiate(wave, 0, 2):
                result.append(replace(term, scale=-self.ax * term.scale))
                if self.slope:
                    result.append(replace(term, px=(0,) + term.px,
                                          scale=-self.slope * term.scale))
            for term in differentiate(wave, 1, 2):
                result.append(replace(term, scale=-self.ay * term.scale))
            if self.slope:
                for term in differentiate(wave, 0, 1):
                    result.append(replace(term, scale=-self.slope * term.scale))
            if self.reaction:
                result.append(replace(wave, scale=self.reaction * wave.scale))
        return tuple(result)

    def forcing(self, points):
        return evaluate(self.source, points)

    def truth(self, points):
        if not self.exact:
            raise ValueError("there is no manufactured analytic field for this load")
        return evaluate(self.exact, points)


def _manufactured(name, modes, **operator):
    exact = tuple(term for i, j, weight in modes
                  for term in sine_mode(i, j, Fraction(weight)))
    problem = Problem(name, (), exact, **operator)
    return replace(problem, source=problem.apply(exact))


def cases():
    local = Problem("localized", (), tuple(localized()))
    local = replace(local, source=local.apply(local.exact))
    prescribed = (Wave(0, 0), Wave(6, 4, scale=Fraction(7, 20)),
                  Wave(6, -4, scale=Fraction(7, 20)))
    return (
        _manufactured("smooth", [(1, 1, 1), (2, 3, "0.23")]),
        _manufactured("multiscale", [(1, 1, 1), (9, 7, "0.06")]),
        local,
        Problem("prescribed", prescribed),
        _manufactured("high_frequency", [(1, 1, 1), (13, 11, "0.12"), (19, 6, "0.07")]),
        _manufactured("mixed_sign", [(1, 1, "0.15"), (8, 9, "-0.18"),
                                      (15, 6, "0.13"), (12, 17, "-0.11")]),
        _manufactured("anisotropic", [(2, 1, 1), (1, 4, "0.24"), (7, 2, "-0.10")],
                      ax=Fraction(1, 4), ay=Fraction(3)),
        _manufactured("reaction", [(1, 1, "0.70"), (5, 3, "0.24"), (3, 8, "-0.16")],
                      reaction=Fraction(80)),
        _manufactured("variable", [(1, 2, 1), (5, 3, "0.22"), (3, 6, "-0.12")],
                      slope=Fraction(1, 2)),
    )


def controlled_tail_pair():
    """Fixed hard-wall readouts whose two low moments favor a harmful move."""
    exact = sine_mode(1, 1, Fraction(1, 10), normalized=True)
    exact += sine_mode(9, 1, Fraction(-1, 4), normalized=True)
    problem = Problem("controlled_projected_failure", (), exact)
    problem = replace(problem, source=problem.apply(exact))
    waves = (Wave(0, 0, px=WALL, py=WALL), Wave(8, 0, px=WALL, py=WALL))
    return problem, waves, np.array([0.0, 0.0]), np.array([1.0, 4.0])


def controlled_tail_diagnostics():
    """Exact modal identities evaluated separately from the interval engine."""
    def wall_sine(k):
        return 4 / (np.pi * k) ** 3

    def direction_mode(i):
        wall_part = 2 * wall_sine(i) * wall_sine(1)
        cosine_part = 4 * (wall_sine(i + 8) + wall_sine(i - 8)) * wall_sine(1)
        return wall_part + cosine_part

    # In one dimension the constant wall-square moment is 1/30 and the
    # even nonzero cosine moment is -24/(k*pi)^4 by integration by parts.
    d_squared = (9 / 30 + 8 * (-24 / (8 * np.pi)**4)
                 + 8 * (-24 / (16 * np.pi)**4)) / 30
    low = 0.1 * direction_mode(1)
    omitted = -0.25 * direction_mode(9)
    projected_alpha = low / d_squared
    assert 0 < projected_alpha < 1 and low + omitted < 0
    gain = 2 * projected_alpha * (low + omitted) - projected_alpha**2 * d_squared
    # A product Gaussian rule independently checks these integral identities.
    nodes, weights = np.polynomial.legendre.leggauss(48)
    axes = (nodes + 1) / 2
    x, y = np.meshgrid(axes, axes, indexing="ij")
    points = np.column_stack((x.ravel(), y.ravel()))
    mass = (np.outer(weights, weights) / 4).ravel()
    problem, waves, incumbent, proposal = controlled_tail_pair()
    field = problem.truth(points)
    direction = evaluate(tuple(replace(wave, scale=Fraction(int(b - a)))
                               for wave, a, b in zip(waves, incumbent, proposal)), points)
    numerical_gain = float(mass @ ((2 * projected_alpha * field
                                    - projected_alpha**2 * direction) * direction))
    assert abs(gain - numerical_gain) < 1e-13
    return {"cutoff": 8, "projection_alpha": projected_alpha, "projection_gain": gain,
            "low_correlation": low, "omitted_correlation": omitted,
            "complete_correlation": low + omitted, "direction_norm_squared": d_squared,
            "gauss48_gain": numerical_gain}


def _grid(intervals):
    interior = np.arange(1, intervals, dtype=np.float64) / intervals
    x, y = np.meshgrid(interior, interior, indexing="ij")
    return interior, np.column_stack((x.ravel(), y.ravel()))


def _flux_stencil(problem, intervals):
    """Return x-direction face values, y diffusion, and reaction."""
    h = 1 / intervals
    faces = float(problem.ax) + float(problem.slope) * (np.arange(intervals) + 0.5) * h
    return faces * intervals**2, float(problem.ay) * intervals**2, float(problem.reaction)


def _sparse_stencil(problem, intervals):
    flux, vertical, reaction = _flux_stencil(problem, intervals)
    count = intervals - 1
    along_x = diags(
        [-flux[1:-1], flux[:-1] + flux[1:], -flux[1:-1]], [-1, 0, 1], format="csc"
    )
    off = np.full(count - 1, -vertical)
    along_y = diags([off, np.full(count, 2 * vertical + reaction), off], [-1, 0, 1],
                    format="csc")
    identity = eye(count, format="csc")
    return kron(along_x, identity, format="csc") + kron(identity, along_y, format="csc")


def solve_reference(problem, intervals):
    """Sample f independently on a grid and solve a conservative five-point stencil."""
    if isinstance(intervals, (bool, np.bool_)) or not isinstance(intervals, (int, np.integer)):
        raise ValueError("intervals must be an integer at least three")
    if intervals < 3:
        raise ValueError("intervals must be an integer at least three")
    start = perf_counter()
    interior, points = _grid(intervals)
    forcing = np.asarray(problem.forcing(points), dtype=np.float64)
    if forcing.shape != (len(points),) or not np.isfinite(forcing).all():
        raise ValueError("forcing must return one finite real value per point")
    shape = (intervals - 1, intervals - 1)
    rhs = forcing.reshape(shape)
    if problem.is_diagonal:
        laplace = 4 * intervals**2 * np.sin(0.5 * np.pi * interior)**2
        eigenvalues = (float(problem.ax) * laplace[:, None]
                       + float(problem.ay) * laplace[None, :] + float(problem.reaction))
        transform = dstn(rhs, type=1, norm="ortho", workers=1)
        nodal = idstn(transform / eigenvalues, type=1, norm="ortho", workers=1)
    else:
        nodal = spsolve(_sparse_stencil(problem, intervals), forcing).reshape(shape)
    padded = np.pad(nodal, 1)
    elapsed = perf_counter() - start
    flux, vertical, reaction = _flux_stencil(problem, intervals)
    applied = (flux[1:, None] * (nodal - padded[2:, 1:-1])
               + flux[:-1, None] * (nodal - padded[:-2, 1:-1])
               + vertical * (2 * nodal - padded[1:-1, :-2] - padded[1:-1, 2:])
               + reaction * nodal)
    denominator = np.linalg.norm(rhs)
    defect = np.linalg.norm(applied - rhs) / (denominator or 1.0)
    padded.setflags(write=False)
    return PoissonFD(padded, elapsed, float(defect))


def _l_wedge(points):
    """Smooth-cutoff singular Dirichlet field about the L-shaped reentrant corner."""
    x, y = points.T - 0.5
    radius_squared = x * x + y * y
    angle = np.mod(np.arctan2(y, x) - np.pi / 2, 2 * np.pi)
    support = 0.45**2
    taper = np.maximum(0, 1 - radius_squared / support)
    exponent = 2 / 3
    mode = radius_squared**(exponent / 2) * np.sin(exponent * angle)
    inside = (x < 0) | (y < 0)
    field = inside * mode * taper**3
    load = inside * mode * (12 * (1 + exponent) * taper**2 / support
                            - 24 * radius_squared * taper / support**2)
    return field, load


def _l_reference(intervals):
    interior, points = _grid(intervals)
    active = (points[:, 0] < 0.5) | (points[:, 1] < 0.5)
    system = _sparse_stencil(Problem("masked_l", ()), intervals)[active, :][:, active].tocsc()
    _, rhs = _l_wedge(points[active])
    nodal = np.zeros(len(points))
    start = perf_counter()
    nodal[active] = spsolve(system, rhs)
    elapsed = perf_counter() - start
    defect = np.linalg.norm(system @ nodal[active] - rhs) / np.linalg.norm(rhs)
    return PoissonFD(np.pad(nodal.reshape((len(interior), len(interior))), 1),
                     elapsed, float(defect)), int(active.sum())


def _diagnostic_values(points, modes, ax=1.0, ay=1.0, slope=0.0, reaction=0.0):
    """Evaluate the manufactured modal formulas independently of the Wave algebra."""
    x, y = points.T
    field, load = np.zeros(len(points)), np.zeros(len(points))
    for i, j, coefficient in modes:
        kx, ky = np.pi * i, np.pi * j
        sin_y = np.sin(ky * y)
        mode = coefficient * np.sin(kx * x) * sin_y
        field += mode
        load += ((ax + slope * x) * kx**2 + ay * ky**2 + reaction) * mode
        load -= slope * coefficient * kx * np.cos(kx * x) * sin_y
    return field, load


def _feature_operator_crosscheck(problem, points):
    x, y = points.T
    px, py = x * (1 - x), y * (1 - y)
    dx, dy = 1 - 2 * x, 1 - 2 * y
    trial = (Wave(3, -2, px=WALL, py=WALL), Wave(2, 5, sine=True, px=WALL, py=WALL))
    disagreements = []
    for atom in trial:
        kx, ky = atom.kx * np.pi, atom.ky * np.pi
        phase = kx * x + ky * y
        phi, derivative = ((np.sin(phase), np.cos(phase)) if atom.sine
                           else (np.cos(phase), -np.sin(phase)))
        uxx = -2 * py * phi + 2 * dx * py * kx * derivative - px * py * kx**2 * phi
        uyy = -2 * px * phi + 2 * px * dy * ky * derivative - px * py * ky**2 * phi
        ux = dx * py * phi + px * py * kx * derivative
        expected = (-(float(problem.ax) + float(problem.slope) * x) * uxx
                    - float(problem.slope) * ux - float(problem.ay) * uyy
                    + float(problem.reaction) * px * py * phi)
        numerical = evaluate(problem.apply((atom,)), points)
        disagreements.append(float(np.linalg.norm(numerical - expected) / np.linalg.norm(expected)))
    assert max(disagreements) < 1e-13
    return max(disagreements)


def diagnostics():
    """Check independent load formulas, stencil defect, and off-grid refinement."""
    checks = {
        "high_frequency": ([(1, 1, 1.0), (13, 11, 0.12), (19, 6, 0.07)], {}),
        "mixed_sign": ([(1, 1, 0.15), (8, 9, -0.18), (15, 6, 0.13), (12, 17, -0.11)], {}),
        "anisotropic": ([(2, 1, 1.0), (1, 4, 0.24), (7, 2, -0.10)], {"ax": 0.25, "ay": 3.0}),
        "reaction": ([(1, 1, 0.70), (5, 3, 0.24), (3, 8, -0.16)], {"reaction": 80.0}),
        "variable": ([(1, 2, 1.0), (5, 3, 0.22), (3, 6, -0.12)], {"slope": 0.5}),
    }
    rng = np.random.default_rng(37642)
    points = rng.random((31744, 2))
    errors = {}
    for problem in cases():
        if problem.name not in checks:
            continue
        modes, parameters = checks[problem.name]
        field, load = _diagnostic_values(points, modes, **parameters)
        relative = lambda left, right: float(np.linalg.norm(left - right) / np.linalg.norm(right))
        load_match = relative(problem.forcing(points), load)
        truth_match = relative(problem.truth(points), field)
        assert load_match < 1e-13 and truth_match < 1e-13
        levels = (48, 96, 192)
        estimates = [solve_reference(problem, level) for level in levels]
        err = [relative(ref.predict(points), field) for ref in estimates]
        rates = [float(np.log2(coarse / fine)) for coarse, fine in zip(err, err[1:])]
        defect = [ref.relative_stencil_defect for ref in estimates]
        assert rates[-1] > 1.8 and max(defect) < 1e-9
        result = {"analytic_load_match": load_match, "analytic_field_match": truth_match,
                  "intervals": levels, "relative_l2": err, "observed_rates": rates,
                  "relative_stencil_defect": defect,
                  "hard_wall_operator_match": _feature_operator_crosscheck(problem, points)}
        sparse_n = 32
        _, sparse_points = _grid(sparse_n)
        matrix = _sparse_stencil(problem, sparse_n)
        assert (matrix - matrix.T).nnz == 0
        if problem.is_diagonal:
            sparse_field = spsolve(matrix, problem.forcing(sparse_points))
            sine_field = solve_reference(problem, sparse_n).values[1:-1, 1:-1].ravel()
            result["dst_to_sparse_relative"] = relative(sine_field, sparse_field)
            assert result["dst_to_sparse_relative"] < 1e-12
        errors[problem.name] = result
    active_points = points[(points[:, 0] < 0.5) | (points[:, 1] < 0.5)]
    l_exact, _ = _l_wedge(active_points)
    levels = (32, 64, 128)
    l_references = [_l_reference(level) for level in levels]
    err = [float(np.linalg.norm(ref.predict(active_points) - l_exact) / np.linalg.norm(l_exact))
           for ref, _ in l_references]
    assert err[0] > err[1] > err[2]
    errors["l_shape_reference_only"] = {
        "intervals": levels,
        "active_nodes": [count for _, count in l_references],
        "relative_l2": err,
        "observed_rates": [float(np.log2(coarse / fine)) for coarse, fine in zip(err, err[1:])],
        "relative_stencil_defect": [ref.relative_stencil_defect for ref, _ in l_references],
    }
    errors["controlled_projected_failure"] = controlled_tail_diagnostics()
    return errors


if __name__ == "__main__":
    import json

    print(json.dumps(diagnostics(), indent=2))
