"""Phase 2 & 4: Matrix-free JAX Hex8 static PCG and explicit dynamic shock solvers."""

from __future__ import annotations

from print_fea.solver.hex8 import (
    compute_element_stresses,
    hex8_b_matrices,
    hex8_b_matrix_at_point,
)
from print_fea.solver.static import StaticSolveResult, solve_static

__all__ = [
    "StaticSolveResult",
    "compute_element_stresses",
    "hex8_b_matrices",
    "hex8_b_matrix_at_point",
    "solve_static",
]
