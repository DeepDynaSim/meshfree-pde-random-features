"""Second-order finite differences for homogeneous Dirichlet Poisson problems.

Coordinates are nondimensional on (0, 1) or (0, 1)^2, and the sign convention is
minus Laplacian of u equals f. The finite-difference equations are solved by
diagonalizing the tridiagonal stencil with the orthonormal discrete sine
transform. The solver assembles its own stencil from samples of f on the grid.
"""

from dataclasses import dataclass
from time import perf_counter
from typing import Callable

import numpy as np
from scipy.fft import dstn, idstn


@dataclass(frozen=True)
class PoissonFD:
    """Nodal solution and cellwise interpolant on the closed unit domain."""

    values: np.ndarray
    wall_seconds: float
    relative_stencil_defect: float

    @property
    def intervals(self):
        return self.values.shape[0] - 1

    @property
    def interior_points(self):
        return (self.intervals - 1) ** self.values.ndim

    def _cells(self, points):
        points = np.asarray(points, dtype=np.float64)
        if points.ndim != 2 or points.shape[1] != self.values.ndim:
            raise ValueError("points must have shape (number of points, dimension)")
        if not np.isfinite(points).all() or np.any((points < 0) | (points > 1)):
            raise ValueError("points must be finite and lie in the closed unit domain")
        grid_points = points * self.intervals
        indices = np.minimum(grid_points.astype(np.intp), self.intervals - 1)
        return indices, grid_points - indices

    def predict(self, points):
        """Evaluate the piecewise linear or bilinear nodal interpolant."""
        indices, weights = self._cells(points)
        x = indices[:, 0]
        s = weights[:, 0]
        if self.values.ndim == 1:
            return (1 - s) * self.values[x] + s * self.values[x + 1]

        y = indices[:, 1]
        t = weights[:, 1]
        left = (1 - t) * self.values[x, y] + t * self.values[x, y + 1]
        right = (1 - t) * self.values[x + 1, y] + t * self.values[x + 1, y + 1]
        return (1 - s) * left + s * right

    def gradient(self, points):
        """Evaluate cell derivatives, using the higher-coordinate cell at an interior grid line."""
        indices, weights = self._cells(points)
        x = indices[:, 0]
        if self.values.ndim == 1:
            return self.intervals * (self.values[x + 1] - self.values[x])[:, None]

        y = indices[:, 1]
        s, t = weights.T
        bottom_left = self.values[x, y]
        bottom_right = self.values[x + 1, y]
        top_left = self.values[x, y + 1]
        top_right = self.values[x + 1, y + 1]
        dx = (1 - t) * (bottom_right - bottom_left) + t * (top_right - top_left)
        dy = (1 - s) * (top_left - bottom_left) + s * (top_right - bottom_right)
        return self.intervals * np.column_stack((dx, dy))


def solve_poisson(
    forcing: Callable[[np.ndarray], np.ndarray], intervals: int, dimension: int = 2
) -> PoissonFD:
    """Solve -Delta u=f, with zero boundary data, on a uniform tensor grid.

    ``intervals`` denotes the number of cells per axis. The sole forcing call
    receives all strictly interior coordinates with shape (interior points,
    dimension). Return one finite real ordinate per point as a vector. The
    wall time includes grid construction, forcing, transforms and padding.
    """
    if not isinstance(intervals, (int, np.integer)) or intervals < 2:
        raise ValueError("intervals must be an integer at least 2")
    if isinstance(dimension, (bool, np.bool_)) or not isinstance(dimension, (int, np.integer)) or dimension not in (1, 2):
        raise ValueError("dimension must be 1 or 2")
    intervals = int(intervals)
    dimension = int(dimension)

    start = perf_counter()
    interior = np.arange(1, intervals, dtype=np.float64) / intervals
    if dimension == 1:
        points = interior[:, None]
    else:
        x, y = np.meshgrid(interior, interior, indexing="ij")
        points = np.column_stack((x.ravel(), y.ravel()))
    rhs = np.asarray(forcing(points))
    if rhs.shape != (len(points),) or np.iscomplexobj(rhs) or not np.isfinite(rhs).all():
        raise ValueError("forcing must return one finite real value per point")
    rhs = rhs.astype(np.float64).reshape((intervals - 1,) * dimension)

    eigenvalues = 4 * intervals**2 * np.sin(0.5 * np.pi * interior) ** 2
    if dimension == 2:
        eigenvalues = eigenvalues[:, None] + eigenvalues[None, :]
    coefficients = dstn(rhs, type=1, norm="ortho", workers=1)
    nodal = idstn(coefficients / eigenvalues, type=1, norm="ortho", workers=1)
    values = np.pad(nodal, 1)
    elapsed = perf_counter() - start

    if dimension == 1:
        applied = intervals**2 * (2 * nodal - values[:-2] - values[2:])
    else:
        vertical = values[1:-1, :-2] + values[1:-1, 2:]
        horizontal = values[:-2, 1:-1] + values[2:, 1:-1]
        applied = intervals**2 * (4 * nodal - horizontal - vertical)
    residual = applied - rhs
    rhs_norm = np.linalg.norm(rhs.ravel())
    defect = np.linalg.norm(residual.ravel()) / (rhs_norm if rhs_norm > 0 else 1.0)
    values.setflags(write=False)
    return PoissonFD(values, elapsed, float(defect))
