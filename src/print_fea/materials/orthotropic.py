"""3D orthotropic linear elasticity and exact Z-axis Bond/Voigt transformations.

Voigt notation convention (engineering shear strains):
    eps = [eps_xx, eps_yy, eps_zz, gamma_yz, gamma_xz, gamma_xy]^T
    sig = [sig_xx, sig_yy, sig_zz, tau_yz,   tau_xz,   tau_xy]^T

Local filament frame:
    e1 = (cos(theta_z), sin(theta_z), 0)  (along extruded filament bead)
    e2 = (-sin(theta_z), cos(theta_z), 0) (transverse in-plane)
    e3 = (0, 0, 1)                        (build / layer-stacking axis)
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from print_fea.config import OrthotropicMaterial


def local_compliance_matrix(material: OrthotropicMaterial) -> NDArray[np.float64]:
    """Build the symmetric 6x6 orthotropic compliance matrix S_local (1/Pa)."""
    s = np.zeros((6, 6), dtype=np.float64)
    s[0, 0] = 1.0 / material.e1
    s[1, 1] = 1.0 / material.e2
    s[2, 2] = 1.0 / material.e3

    s[0, 1] = s[1, 0] = -material.nu12 / material.e1
    s[0, 2] = s[2, 0] = -material.nu13 / material.e1
    s[1, 2] = s[2, 1] = -material.nu23 / material.e2

    s[3, 3] = 1.0 / material.g23
    s[4, 4] = 1.0 / material.g13
    s[5, 5] = 1.0 / material.g12
    return s


def local_stiffness_matrix(material: OrthotropicMaterial) -> NDArray[np.float64]:
    """Build the symmetric positive-definite 6x6 stiffness matrix C_local (Pa)."""
    s = local_compliance_matrix(material)
    c_raw: NDArray[np.float64] = np.linalg.inv(s)
    # Enforce exact floating-point symmetry
    c_sym: NDArray[np.float64] = 0.5 * (c_raw + c_raw.T)
    return c_sym


def strain_rotation_matrix_z(theta_z_rad: NDArray[np.float64]) -> NDArray[np.float64]:
    """Build 6x6 engineering strain rotation matrices T_eps(theta_z) mapping global -> local.

    Args:
        theta_z_rad: Array of filament orientation angles in radians, shape (...).

    Returns:
        Array of shape (..., 6, 6) such that eps_local = T_eps @ eps_global.
    """
    theta = np.asarray(theta_z_rad, dtype=np.float64)
    c = np.cos(theta)
    s = np.sin(theta)
    c2 = c * c
    s2 = s * s
    cs = c * s

    t_eps = np.zeros((*theta.shape, 6, 6), dtype=np.float64)
    t_eps[..., 0, 0] = c2
    t_eps[..., 0, 1] = s2
    t_eps[..., 0, 5] = cs

    t_eps[..., 1, 0] = s2
    t_eps[..., 1, 1] = c2
    t_eps[..., 1, 5] = -cs

    t_eps[..., 2, 2] = 1.0

    t_eps[..., 3, 3] = c
    t_eps[..., 3, 4] = -s

    t_eps[..., 4, 3] = s
    t_eps[..., 4, 4] = c

    t_eps[..., 5, 0] = -2.0 * cs
    t_eps[..., 5, 1] = 2.0 * cs
    t_eps[..., 5, 5] = c2 - s2
    return t_eps


def stress_rotation_matrix_z(theta_z_rad: NDArray[np.float64]) -> NDArray[np.float64]:
    """Build 6x6 Voigt stress rotation matrices T_sig(theta_z) mapping global -> local.

    Satisfies T_sig @ T_eps^T = I exactly.
    """
    theta = np.asarray(theta_z_rad, dtype=np.float64)
    c = np.cos(theta)
    s = np.sin(theta)
    c2 = c * c
    s2 = s * s
    cs = c * s

    t_sig = np.zeros((*theta.shape, 6, 6), dtype=np.float64)
    t_sig[..., 0, 0] = c2
    t_sig[..., 0, 1] = s2
    t_sig[..., 0, 5] = 2.0 * cs

    t_sig[..., 1, 0] = s2
    t_sig[..., 1, 1] = c2
    t_sig[..., 1, 5] = -2.0 * cs

    t_sig[..., 2, 2] = 1.0

    t_sig[..., 3, 3] = c
    t_sig[..., 3, 4] = -s

    t_sig[..., 4, 3] = s
    t_sig[..., 4, 4] = c

    t_sig[..., 5, 0] = -cs
    t_sig[..., 5, 1] = cs
    t_sig[..., 5, 5] = c2 - s2
    return t_sig


def rotate_stiffness_z(
    c_local: NDArray[np.float64],
    theta_z_rad: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Rotate local orthotropic stiffness into global frame: C_global = T_eps^T C_local T_eps."""
    t_eps = strain_rotation_matrix_z(theta_z_rad)
    # (..., 6, 6)^T @ (6, 6) @ (..., 6, 6) -> (..., 6, 6)
    c_global: NDArray[np.float64] = np.einsum("...ji,jk,...kl->...il", t_eps, c_local, t_eps)
    return 0.5 * (c_global + np.swapaxes(c_global, -1, -2))


def global_to_local_stress_z(
    stress_global: NDArray[np.float64],
    theta_z_rad: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Rotate global Voigt stress vectors (..., 6) into local filament coordinates."""
    t_sig = stress_rotation_matrix_z(theta_z_rad)
    result: NDArray[np.float64] = np.einsum("...ij,...j->...i", t_sig, stress_global)
    return result
