"""Unit tests for 3D orthotropic elasticity, Bond rotations, and Tsai-Wu failure."""

from __future__ import annotations

import math

import numpy as np
import pytest

from print_fea.config import OrthotropicMaterial
from print_fea.materials import (
    OrthotropicStrength,
    compute_failure_metrics,
    global_to_local_stress_z,
    local_compliance_matrix,
    local_stiffness_matrix,
    rotate_stiffness_z,
    strain_rotation_matrix_z,
    stress_rotation_matrix_z,
)


@pytest.mark.unit
def test_stiffness_compliance_inverse_symmetry_and_spd(
    song2017_pla: OrthotropicMaterial,
) -> None:
    """Verify C * S = I, exact symmetry, and strictly positive eigenvalues."""
    s_loc = local_compliance_matrix(song2017_pla)
    c_loc = local_stiffness_matrix(song2017_pla)

    assert np.allclose(s_loc, s_loc.T, atol=1e-18)
    assert np.allclose(c_loc, c_loc.T, atol=1e-6)
    assert np.allclose(c_loc @ s_loc, np.eye(6), atol=1e-12)

    eigvals = np.linalg.eigvalsh(c_loc)
    assert float(np.min(eigvals)) > 0.0


@pytest.mark.unit
def test_rotation_duality_nematic_invariance_and_isotropic_limit(
    song2017_pla: OrthotropicMaterial,
) -> None:
    """Verify T_sig @ T_eps^T = I, theta + pi invariance, and isotropic rotation invariance."""
    angles = np.array([0.0, math.pi / 6.0, math.pi / 4.0, math.pi / 2.0, -math.pi / 3.0])
    t_eps = strain_rotation_matrix_z(angles)
    t_sig = stress_rotation_matrix_z(angles)
    prod = np.einsum("nij,nkj->nik", t_sig, t_eps)
    assert np.allclose(prod, np.broadcast_to(np.eye(6), prod.shape), atol=1e-14)

    # Nematic invariance: rotating by theta + pi yields identical C_global
    c_loc = local_stiffness_matrix(song2017_pla)
    c_a = rotate_stiffness_z(c_loc, angles)
    c_b = rotate_stiffness_z(c_loc, angles + math.pi)
    assert np.allclose(c_a, c_b, rtol=1e-13, atol=1e-6)

    # Isotropic material must be invariant to any rotation angle
    e_iso = 3.0e9
    nu_iso = 0.3
    g_iso = e_iso / (2.0 * (1.0 + nu_iso))
    iso_mat = OrthotropicMaterial(
        name="Iso_Test",
        e1=e_iso,
        e2=e_iso,
        e3=e_iso,
        nu12=nu_iso,
        nu23=nu_iso,
        nu13=nu_iso,
        g12=g_iso,
        g23=g_iso,
        g13=g_iso,
        density=1200.0,
    )
    c_iso = local_stiffness_matrix(iso_mat)
    c_iso_rot = rotate_stiffness_z(c_iso, angles)
    assert np.allclose(c_iso_rot, np.broadcast_to(c_iso, c_iso_rot.shape), rtol=1e-13, atol=1e-5)


@pytest.mark.unit
def test_off_axis_transformed_modulus_matches_closed_form(
    song2017_pla: OrthotropicMaterial,
) -> None:
    """Verify off-axis E(theta) matches analytical Lekhnitskii/Jones formula to < 1e-12."""
    c_loc = local_stiffness_matrix(song2017_pla)
    for deg in (0.0, 30.0, 45.0, 60.0, 90.0):
        th = math.radians(deg)
        c_g = rotate_stiffness_z(c_loc, np.array(th))
        s_g = np.linalg.inv(c_g)
        e_x_num = 1.0 / s_g[0, 0]

        c, s = math.cos(th), math.sin(th)
        inv_e_analytical = (
            (c**4) / song2017_pla.e1
            + (s**4) / song2017_pla.e2
            + (c**2) * (s**2) * (1.0 / song2017_pla.g12 - 2.0 * song2017_pla.nu12 / song2017_pla.e1)
        )
        e_x_exact = 1.0 / inv_e_analytical
        assert e_x_num == pytest.approx(e_x_exact, rel=1e-12)


@pytest.mark.unit
def test_tsai_wu_failure_scaling_and_interlayer_z_index() -> None:
    """Verify Tsai-Wu SF scales inversely with stress and flags Z-interlayer tension."""
    strength = OrthotropicStrength.song2017_pla_strength()
    # Uniaxial Z-tension at exactly 50% of s3_t -> SF must be exactly 2.0!
    sig_half = np.array([[0.0, 0.0, 0.5 * strength.s3_t, 0.0, 0.0, 0.0]], dtype=np.float64)
    res_half = compute_failure_metrics(sig_half, strength)
    assert float(res_half.tsai_wu_safety_factor[0]) == pytest.approx(2.0, rel=1e-12)
    assert float(res_half.interlayer_z_index[0]) == pytest.approx(0.5, rel=1e-12)
    assert float(res_half.max_stress_index[0]) == pytest.approx(0.5, rel=1e-12)

    # Doubling stress to 100% of s3_t -> SF = 1.0, index = 1.0
    res_full = compute_failure_metrics(2.0 * sig_half, strength)
    assert float(res_full.tsai_wu_safety_factor[0]) == pytest.approx(1.0, rel=1e-12)
    assert float(res_full.tsai_wu_index[0]) == pytest.approx(1.0, rel=1e-12)

    # Global-to-local stress rotation at 90 deg maps global sig_yy -> local sig_11
    sig_global = np.array([[0.0, 10.0e6, 0.0, 0.0, 0.0, 0.0]], dtype=np.float64)
    sig_local = global_to_local_stress_z(sig_global, np.array([0.5 * math.pi]))
    assert float(sig_local[0, 0]) == pytest.approx(10.0e6, rel=1e-12)
    assert float(sig_local[0, 1]) == pytest.approx(0.0, abs=1e-6)
