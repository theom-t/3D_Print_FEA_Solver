"""Exact 2x2x2 Gauss-Legendre Hex8 (Q1) element strain-displacement operators.

Matches the corner ordering in `print_fea.bcs.topology.HEX8_CORNER_OFFSETS` and
the engineering Voigt ordering in `print_fea.materials.orthotropic`:
    eps = [eps_xx, eps_yy, eps_zz, gamma_yz, gamma_xz, gamma_xy]^T.
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray

from print_fea.bcs.topology import MeshTopology
from print_fea.materials.orthotropic import global_to_local_stress_z, rotate_stiffness_z

_HEX8_NAT_COORDS: NDArray[np.float64] = np.array(
    [
        [-1.0, -1.0, -1.0],
        [+1.0, -1.0, -1.0],
        [+1.0, +1.0, -1.0],
        [-1.0, +1.0, -1.0],
        [-1.0, -1.0, +1.0],
        [+1.0, -1.0, +1.0],
        [+1.0, +1.0, +1.0],
        [-1.0, +1.0, +1.0],
    ],
    dtype=np.float64,
)

_GAUSS_1D = 1.0 / math.sqrt(3.0)
_GAUSS_POINTS: NDArray[np.float64] = np.array(
    [
        [xi, eta, zeta]
        for xi in (-_GAUSS_1D, _GAUSS_1D)
        for eta in (-_GAUSS_1D, _GAUSS_1D)
        for zeta in (-_GAUSS_1D, _GAUSS_1D)
    ],
    dtype=np.float64,
)


def hex8_b_matrix_at_point(
    xi: float,
    eta: float,
    zeta: float,
    dx: float,
    dy: float,
    dz: float,
) -> NDArray[np.float64]:
    """Compute the 6x24 strain-displacement matrix B at natural coords (xi, eta, zeta)."""
    b = np.zeros((6, 24), dtype=np.float64)
    inv_dx = 2.0 / dx
    inv_dy = 2.0 / dy
    inv_dz = 2.0 / dz

    for a in range(8):
        xi_a = float(_HEX8_NAT_COORDS[a, 0])
        eta_a = float(_HEX8_NAT_COORDS[a, 1])
        zeta_a = float(_HEX8_NAT_COORDS[a, 2])

        dndx = 0.125 * xi_a * (1.0 + eta_a * eta) * (1.0 + zeta_a * zeta) * inv_dx
        dndy = 0.125 * (1.0 + xi_a * xi) * eta_a * (1.0 + zeta_a * zeta) * inv_dy
        dndz = 0.125 * (1.0 + xi_a * xi) * (1.0 + eta_a * eta) * zeta_a * inv_dz

        col = 3 * a
        b[0, col] = dndx
        b[1, col + 1] = dndy
        b[2, col + 2] = dndz
        b[3, col + 1] = dndz
        b[3, col + 2] = dndy
        b[4, col] = dndz
        b[4, col + 2] = dndx
        b[5, col] = dndy
        b[5, col + 1] = dndx

    return b


def hex8_b_matrices(dx: float, dy: float, dz: float) -> tuple[NDArray[np.float64], float]:
    """Precompute 2x2x2 Gauss-Legendre B matrices (8, 6, 24) and Jacobian determinant."""
    if dx <= 0.0 or dy <= 0.0 or dz <= 0.0:
        raise ValueError("Hex8 voxel dimensions (dx, dy, dz) must be strictly > 0.")
    b_gauss = np.stack(
        [
            hex8_b_matrix_at_point(float(gp[0]), float(gp[1]), float(gp[2]), dx, dy, dz)
            for gp in _GAUSS_POINTS
        ],
        axis=0,
    )
    det_j = 0.125 * dx * dy * dz
    return b_gauss, det_j


def compute_element_stresses(
    topology: MeshTopology,
    u_nodal: NDArray[np.float64],
    c_local: NDArray[np.float64],
    *,
    chunk_size: int = 16_384,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Compute element-centroid global and local filament-frame stresses (Pa).

    Args:
        topology: Active Hex8 MeshTopology.
        u_nodal: Solved nodal displacements of shape (n_nodes, 3) in meters.
        c_local: 6x6 local orthotropic stiffness matrix in Pa.
        chunk_size: Element batch size to bound temporary memory.

    Returns:
        Tuple `(stress_global, stress_local)` each of shape `(n_elems, 6)` in Pa.
    """
    dx, dy, dz = topology.voxel_size_m
    b_center = hex8_b_matrix_at_point(0.0, 0.0, 0.0, dx, dy, dz)  # (6, 24)

    n_elems = topology.n_elems
    stress_global = np.empty((n_elems, 6), dtype=np.float64)
    stress_local = np.empty((n_elems, 6), dtype=np.float64)

    for start in range(0, n_elems, chunk_size):
        stop = min(start + chunk_size, n_elems)
        enodes = topology.elem_nodes[start:stop]
        u_e = u_nodal[enodes].reshape(-1, 24)  # (B, 24)
        eps_g = u_e @ b_center.T  # (B, 6)

        theta = topology.elem_theta_z[start:stop]
        c_g = rotate_stiffness_z(c_local, theta)  # (B, 6, 6)
        rho = topology.elem_rho[start:stop, None]  # (B, 1)

        sig_g = rho * np.einsum("bij,bj->bi", c_g, eps_g)
        sig_l = global_to_local_stress_z(sig_g, theta)

        stress_global[start:stop] = sig_g
        stress_local[start:stop] = sig_l

    return stress_global, stress_local
