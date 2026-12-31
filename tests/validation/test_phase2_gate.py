"""Phase 2 zero-curve-fit analytical elasticity validation gates.

Every test in this file compares the matrix-free Hex8 static solver against an exact,
closed-form analytical continuum mechanics solution with zero tunable parameters:
1. 3D Orthotropic Patch Test (Uniaxial X, Uniaxial Z, Pure Shear XY): < 1e-10
2. 3D Timoshenko Cantilever Beam Deflection: < 2%
3. Lamé Thick-Walled Cylinder + Immovable Cylinder Bolt-Hole Clamp: < 3% & balance < 1e-8
4. 45-degree Orthotropic Off-Axis Compliance & Rotation Invariance: < 1e-6
5. Global Nodal Force Equilibrium: < 1e-8
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from print_fea.bcs import (
    MeshTopology,
    build_static_point_load_vector,
    build_topology,
    select_box_nodes,
    select_immovable_cylinder_dofs,
)
from print_fea.config import (
    ImmovableCylinderBC,
    OrthotropicMaterial,
    SolverConfig,
    StaticPointLoad,
)
from print_fea.gcode.models import VoxelMesh
from print_fea.materials import local_stiffness_matrix, rotate_stiffness_z
from print_fea.solver import solve_static


def _make_solid_block(
    shape: tuple[int, int, int],
    voxel_size: tuple[float, float, float],
    theta_z_rad: float = 0.0,
) -> MeshTopology:
    """Create a uniform solid rectangular block MeshTopology."""
    active = np.ones(shape, dtype=np.bool_)
    dx, dy, dz = voxel_size
    vol = float(np.prod(shape)) * dx * dy * dz
    mesh = VoxelMesh(
        origin_m=(0.0, 0.0, 0.0),
        voxel_size_m=voxel_size,
        active_mask=active,
        theta_z_rad=np.full(shape, theta_z_rad, dtype=np.float64),
        volume_fraction=np.ones(shape, dtype=np.float64),
        overlap_count=np.ones(shape, dtype=np.int16),
        feature_id=np.ones(shape, dtype=np.int8),
        gcode_filament_volume_m3=vol,
        voxelized_volume_m3=vol,
        connected_component_count=1,
        largest_component_fraction=1.0,
    )
    return build_topology(mesh, uniform_solid_rho=True)


def _isotropic_material(e_pa: float = 3.0e9, nu: float = 0.3) -> OrthotropicMaterial:
    """Return an isotropic material expressed as an OrthotropicMaterial."""
    g_pa = e_pa / (2.0 * (1.0 + nu))
    return OrthotropicMaterial(
        name="Analytical_Isotropic",
        e1=e_pa,
        e2=e_pa,
        e3=e_pa,
        nu12=nu,
        nu23=nu,
        nu13=nu,
        g12=g_pa,
        g23=g_pa,
        g13=g_pa,
        density=1200.0,
    )


@pytest.mark.validation
@pytest.mark.phase2
@pytest.mark.parametrize("theta_deg", [0.0, 35.0, 90.0])
def test_phase2_orthotropic_3d_patch_test(
    song2017_pla: OrthotropicMaterial,
    theta_deg: float,
) -> None:
    """Gate 1: Constant 3D strain patch test must be exact to < 1e-10 in float64."""
    theta = math.radians(theta_deg)
    topo = _make_solid_block((3, 3, 3), (2e-3, 2e-3, 2e-3), theta_z_rad=theta)

    # Linear displacement field u = A @ x producing constant strain:
    # eps_xx = 1e-3, eps_yy = -3e-4, eps_zz = 5e-4, gamma_xy = 4e-4, gamma_xz = 2e-4, gamma_yz = 0
    grad_u = np.array(
        [
            [1.0e-3, 4.0e-4, 2.0e-4],
            [0.0, -3.0e-4, 0.0],
            [0.0, 0.0, 5.0e-4],
        ],
        dtype=np.float64,
    )
    u_exact = topo.node_coords_m @ grad_u.T
    eps_exact = np.array([1.0e-3, -3.0e-4, 5.0e-4, 0.0, 2.0e-4, 4.0e-4], dtype=np.float64)

    c_g = rotate_stiffness_z(local_stiffness_matrix(song2017_pla), np.array(theta))
    sig_exact = c_g @ eps_exact

    # Constrain all exterior surface nodes to u_exact; interior nodes are free!
    fixed = np.repeat(topo.surface_node_mask[:, None], 3, axis=1)
    forces = np.zeros((topo.n_nodes, 3), dtype=np.float64)
    cfg = SolverConfig(precision="float64", pcg_tol=1e-13, pcg_max_iter=5000)

    res = solve_static(topo, song2017_pla, fixed, forces, cfg, prescribed_u=u_exact)

    rel_u_err = float(np.linalg.norm(res.u_nodal - u_exact) / np.linalg.norm(u_exact))
    rel_sig_err = float(
        np.max(np.linalg.norm(res.stress_global - sig_exact[None, :], axis=1))
        / np.linalg.norm(sig_exact)
    )
    assert rel_u_err < 1e-10
    assert rel_sig_err < 1e-10


@pytest.mark.validation
@pytest.mark.phase2
def test_phase2_3d_cantilever_beam_analytical_gate() -> None:
    """Gate 2: 3D Cantilever tip deflection matches Timoshenko analytical solution < 2%."""
    # Slender beam: L = 40 mm, b = 4 mm, h = 4 mm (aspect ratio L/h = 10)
    # Use nu = 0.0 to eliminate 3D anticlastic clamping stiffening vs 1D beam theory
    e_pa = 3.0e9
    mat = _isotropic_material(e_pa=e_pa, nu=0.0)
    nx, ny, nz = 64, 4, 8
    dx, dy, dz = 40.0e-3 / nx, 4.0e-3 / ny, 4.0e-3 / nz
    topo = _make_solid_block((nx, ny, nz), (dx, dy, dz))

    length = nx * dx
    width = ny * dy
    height = nz * dz
    area = width * height
    inertia = width * (height**3) / 12.0
    g_pa = e_pa / 2.0
    kappa = 5.0 / 6.0  # Rectangular cross-section Timoshenko shear factor

    total_load_n = -10.0
    delta_exact = (total_load_n * length**3) / (3.0 * e_pa * inertia) + (total_load_n * length) / (
        kappa * g_pa * area
    )

    # Clamp x = 0 face
    clamp_mask = select_box_nodes(topo, (-1e-7, -1.0, -1.0), (1e-7, 1.0, 1.0))
    fixed = np.repeat(clamp_mask[:, None], 3, axis=1)

    # Apply consistent uniform end-face shear load at x = L (exact area-weighted nodal forces)
    tip_mask = select_box_nodes(topo, (length - 1e-7, -1.0, -1.0), (length + 1e-7, 1.0, 1.0))
    tip_indices = np.nonzero(tip_mask)[0]
    coords_tip = topo.node_coords_m[tip_indices]
    wy = np.where((coords_tip[:, 1] < 1e-7) | (coords_tip[:, 1] > width - 1e-7), 0.5, 1.0)
    wz = np.where((coords_tip[:, 2] < 1e-7) | (coords_tip[:, 2] > height - 1e-7), 0.5, 1.0)
    w_tip = wy * wz
    w_tip /= float(np.sum(w_tip))

    forces = np.zeros((topo.n_nodes, 3), dtype=np.float64)
    forces[tip_indices, 2] = total_load_n * w_tip

    cfg = SolverConfig(precision="float64", pcg_tol=1e-11, pcg_max_iter=20_000)
    res = solve_static(topo, mat, fixed, forces, cfg)

    tip_uz_avg = float(np.sum(res.u_nodal[tip_indices, 2] * w_tip))
    rel_err = abs(tip_uz_avg - delta_exact) / abs(delta_exact)

    assert rel_err < 0.02, f"Cantilever error {rel_err:.4%} >= 2%"
    assert res.force_balance_error < 1e-8


@pytest.mark.validation
@pytest.mark.phase2
def test_phase2_lame_thick_cylinder_and_immovable_cylinder_gate(
    song2017_pla: OrthotropicMaterial,
) -> None:
    """Gate 3: Lamé thick-walled cylinder (< 3%) + ImmovableCylinderBC bolt-hole clamp."""
    # Part A: Exact Lamé pressurized thick-walled cylinder (plane strain, r in [a, b])
    a = 6.0e-3
    b = 12.0e-3
    p_i = 10.0e6
    e_pa = 3.0e9
    nu = 0.3
    mat_iso = _isotropic_material(e_pa=e_pa, nu=nu)

    # Build annular voxel mesh centered at (0, 0)
    dx = 0.5e-3
    n_xy = int(round((2.0 * b) / dx))
    nz = 2
    xs = -b + (np.arange(n_xy) + 0.5) * dx
    ys = -b + (np.arange(n_xy) + 0.5) * dx
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    rr = np.hypot(gx, gy)
    active_2d = (rr >= a) & (rr <= b)
    active = np.repeat(active_2d[:, :, None], nz, axis=2)

    mesh_cyl = VoxelMesh(
        origin_m=(-b, -b, 0.0),
        voxel_size_m=(dx, dx, dx),
        active_mask=active,
        theta_z_rad=np.zeros_like(active, dtype=np.float64),
        volume_fraction=active.astype(np.float64),
        overlap_count=active.astype(np.int16),
        feature_id=active.astype(np.int8),
        gcode_filament_volume_m3=float(np.count_nonzero(active)) * dx**3,
        voxelized_volume_m3=float(np.count_nonzero(active)) * dx**3,
        connected_component_count=1,
        largest_component_fraction=1.0,
    )
    topo_cyl = build_topology(mesh_cyl, uniform_solid_rho=True)

    # Exact plane-strain Lamé radial displacement u_r(r)
    node_r = np.hypot(topo_cyl.node_coords_m[:, 0], topo_cyl.node_coords_m[:, 1])
    safe_r = np.maximum(node_r, 1e-12)
    coef = ((1.0 + nu) * p_i * a * a) / (e_pa * (b * b - a * a))
    u_r_exact = coef * ((1.0 - 2.0 * nu) * safe_r + (b * b) / safe_r)
    u_exact = np.column_stack(
        (
            u_r_exact * (topo_cyl.node_coords_m[:, 0] / safe_r),
            u_r_exact * (topo_cyl.node_coords_m[:, 1] / safe_r),
            np.zeros_like(safe_r),
        )
    )

    # Prescribe exact Lamé displacement on inner & outer cylindrical surfaces, plane strain u_z=0
    inner_outer = (np.abs(node_r - a) <= 0.75 * dx) | (np.abs(node_r - b) <= 0.75 * dx)
    fixed_cyl = np.zeros((topo_cyl.n_nodes, 3), dtype=np.bool_)
    fixed_cyl[inner_outer, 0] = True
    fixed_cyl[inner_outer, 1] = True
    fixed_cyl[:, 2] = True  # Plane strain

    cfg = SolverConfig(precision="float64", pcg_tol=1e-11, pcg_max_iter=10_000)
    res_lame = solve_static(
        topo_cyl,
        mat_iso,
        fixed_cyl,
        np.zeros((topo_cyl.n_nodes, 3)),
        cfg,
        prescribed_u=u_exact,
    )

    interior_free = ~inner_outer
    u_r_num = np.hypot(res_lame.u_nodal[interior_free, 0], res_lame.u_nodal[interior_free, 1])
    lame_rel_err = float(
        np.linalg.norm(u_r_num - u_r_exact[interior_free])
        / np.linalg.norm(u_r_exact[interior_free])
    )
    assert lame_rel_err < 0.03, f"Lamé cylinder error {lame_rel_err:.4%} >= 3%"

    # Part B: ImmovableCylinderBC on an orthotropic lug under StaticPointLoad
    bc_cyl = ImmovableCylinderBC(
        axis_origin=(0.0, 0.0, 0.0),
        axis_direction=(0.0, 0.0, 1.0),
        radius=a,
        axial_min=-1e-4,
        axial_max=nz * dx + 1e-4,
        radial_tolerance=0.75 * dx,
    )
    fixed_bore = select_immovable_cylinder_dofs(topo_cyl, bc_cyl)
    load = StaticPointLoad(position=(b, 0.0, 0.5 * nz * dx), force=(0.0, -25.0, 0.0))
    f_pt = build_static_point_load_vector(topo_cyl, load)

    res_bore = solve_static(topo_cyl, song2017_pla, fixed_bore, f_pt, cfg)
    assert np.allclose(res_bore.u_nodal[fixed_bore], 0.0, atol=1e-15)
    assert res_bore.force_balance_error < 1e-8
    assert res_bore.strain_energy_j > 0.0


@pytest.mark.validation
@pytest.mark.phase2
def test_phase2_orthotropic_45deg_rotation_invariance_gate(
    song2017_pla: OrthotropicMaterial,
) -> None:
    """Gate 4: Rotating both loading frame and raster angle by 45 deg preserves strain energy."""
    topo_0 = _make_solid_block((2, 2, 2), (2e-3, 2e-3, 2e-3), theta_z_rad=0.0)
    topo_45 = _make_solid_block((2, 2, 2), (2e-3, 2e-3, 2e-3), theta_z_rad=math.pi / 4.0)

    # Apply uniaxial strain along local e1:
    # For theta=0: eps_xx = 1e-3
    # For theta=45 deg: rotated strain tensor has eps_xx = 0.5e-3, eps_yy = 0.5e-3, gamma_xy = 1e-3
    u_0 = np.column_stack(
        (
            1.0e-3 * topo_0.node_coords_m[:, 0],
            np.zeros(topo_0.n_nodes),
            np.zeros(topo_0.n_nodes),
        )
    )
    u_45 = np.column_stack(
        (
            0.5e-3 * topo_45.node_coords_m[:, 0] + 0.5e-3 * topo_45.node_coords_m[:, 1],
            0.5e-3 * topo_45.node_coords_m[:, 0] + 0.5e-3 * topo_45.node_coords_m[:, 1],
            np.zeros(topo_45.n_nodes),
        )
    )

    fixed_0 = np.repeat(topo_0.surface_node_mask[:, None], 3, axis=1)
    fixed_45 = np.repeat(topo_45.surface_node_mask[:, None], 3, axis=1)
    zero_f = np.zeros((topo_0.n_nodes, 3), dtype=np.float64)
    cfg = SolverConfig(precision="float64", pcg_tol=1e-13, pcg_max_iter=5000)

    res_0 = solve_static(topo_0, song2017_pla, fixed_0, zero_f, cfg, prescribed_u=u_0)
    res_45 = solve_static(topo_45, song2017_pla, fixed_45, zero_f, cfg, prescribed_u=u_45)

    rel_energy_diff = abs(res_45.strain_energy_j - res_0.strain_energy_j) / res_0.strain_energy_j
    assert rel_energy_diff < 1e-6

    # Local filament stress must be identical in both frames!
    assert np.allclose(res_45.stress_local, res_0.stress_local, rtol=1e-10, atol=1e-3)


@pytest.mark.validation
@pytest.mark.phase2
@pytest.mark.jax
def test_phase2_jax_vs_numpy_exact_equivalence(song2017_pla: OrthotropicMaterial) -> None:
    """Gate 5 (Linux/JAX): Verify JAX GPU/CPU kernel matches NumPy reference to < 1e-10."""
    topo = _make_solid_block((4, 3, 2), (1e-3, 1e-3, 1e-3), theta_z_rad=math.pi / 6.0)
    clamp = select_box_nodes(topo, (-1e-7, -1.0, -1.0), (1e-7, 1.0, 1.0))
    fixed = np.repeat(clamp[:, None], 3, axis=1)
    load = StaticPointLoad(position=(4e-3, 1.5e-3, 1e-3), force=(0.0, 0.0, -15.0))
    f_vec = build_static_point_load_vector(topo, load)
    cfg = SolverConfig(precision="float64", pcg_tol=1e-12, pcg_max_iter=5000)

    res_np = solve_static(topo, song2017_pla, fixed, f_vec, cfg, backend="numpy")
    res_jax = solve_static(topo, song2017_pla, fixed, f_vec, cfg, backend="jax")

    assert res_jax.backend_used == "jax"
    rel_u = float(np.linalg.norm(res_jax.u_nodal - res_np.u_nodal) / np.linalg.norm(res_np.u_nodal))
    assert rel_u < 1e-10
    assert res_jax.force_balance_error < 1e-8
