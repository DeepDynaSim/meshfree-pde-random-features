"""Independent finite-difference references for the benchmark problems."""

from .solver import PoissonFD, solve_poisson

__all__ = ["PoissonFD", "solve_poisson"]
