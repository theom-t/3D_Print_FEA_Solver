"""Unit tests for Hex8 MeshTopology, ImmovableCylinderBC, and StaticPointLoad."""

from __future__ import annotations

import numpy as np
import pytest

from print_fea.bcs import (
    build_static_point_load_vector,
    build_topology,
    select_box_nodes,
    select_immovable_cylinder_dofs,
)
from print_fea.config import ImmovableCylinderBC, StaticPointLoad
from print_fea.gcode.models import VoxelMesh


def _make_box_voxel_mesh(
    shape: tuple[int, int, int] = (4, 4, 4),
    dx: float = 1e-3,
    theta_z: float = 0.0,
) -> VoxelMesh:
    """Create a solid rectangular VoxelMesh for unit testing."""
    active = np.ones(shape, dtype=np.bool_)
    theta = np.full(shape, theta_z, dtype=np.float64)
    vf = np.ones(shape, dtype=np.float64)
    ov = np.ones(shape, dtype=np.int16)
    fid = np.ones(shape, dtype=np.int8)
    vol = float(np.prod(shape)) * (dx**3)
    return VoxelMesh(
        origin_m=(0.0, 0.0, 0.0),
        voxel_size_m=(dx, dx, dx),
        active_mask=active,
        theta_z_rad=theta,
        volume_fraction=vf,
        overlap_count=ov,
        feature_id=fid,
        gcode_filament_volume_m3=vol,
        voxelized_volume_m3=vol,
        connected_component_count=1,
        largest_component_fraction=1.0,
    )


@pytest.mark.unit
def test_build_topology_counts_and_surface_mask() -> None:
    """Verify node/element counts and interior vs. exterior surface node classification."""
    mesh = _make_box_voxel_mesh((3, 3, 3), dx=1e-3)
    topo = build_topology(mesh, uniform_solid_rho=True)
    assert topo.n_elems == 27
    assert topo.n_nodes == 64  # (3+1)^3
    assert topo.n_dofs == 192
    # Strictly interior nodes in a 4x4x4 node grid = 2x2x2 = 8; surface = 64 - 8 = 56
    assert int(np.count_nonzero(topo.surface_node_mask)) == 56


@pytest.mark.unit
def test_static_point_load_exact_force_conservation() -> None:
    """StaticPointLoad must conserve total force vector to machine precision (< 1e-14)."""
    topo = build_topology(_make_box_voxel_mesh((4, 4, 4), dx=1e-3), uniform_solid_rho=True)
    target_force = (12.5, -7.25, -50.0)

    # Single nearest node (patch_radius = 0)
    f_pt = build_static_point_load_vector(
        topo,
        StaticPointLoad(position=(4e-3, 2e-3, 2e-3), force=target_force, patch_radius=0.0),
    )
    assert np.allclose(np.sum(f_pt, axis=0), target_force, rtol=1e-14, atol=1e-14)
    assert int(np.count_nonzero(np.linalg.norm(f_pt, axis=1) > 0.0)) == 1

    # Distributed patch (patch_radius > 0)
    f_patch = build_static_point_load_vector(
        topo,
        StaticPointLoad(position=(4e-3, 2e-3, 2e-3), force=target_force, patch_radius=1.5e-3),
    )
    assert np.allclose(np.sum(f_patch, axis=0), target_force, rtol=1e-14, atol=1e-14)
    assert int(np.count_nonzero(np.linalg.norm(f_patch, axis=1) > 0.0)) > 1


@pytest.mark.unit
def test_immovable_cylinder_bc_selects_cylindrical_bore() -> None:
    """Verify ImmovableCylinderBC selects nodes on a circular bore and respects DOF flags."""
    nx, ny, nz = 12, 12, 4
    dx = 1e-3
    cx, cy = 6e-3, 6e-3
    r_hole = 2.5e-3

    xs = (np.arange(nx) + 0.5) * dx
    ys = (np.arange(ny) + 0.5) * dx
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    active_2d = np.hypot(gx - cx, gy - cy) >= r_hole
    active = np.repeat(active_2d[:, :, None], nz, axis=2)

    mesh = VoxelMesh(
        origin_m=(0.0, 0.0, 0.0),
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
    topo = build_topology(mesh, uniform_solid_rho=True)
    bc = ImmovableCylinderBC(
        axis_origin=(cx, cy, 0.0),
        axis_direction=(0.0, 0.0, 1.0),
        radius=r_hole,
        axial_min=-1e-4,
        axial_max=nz * dx + 1e-4,
        radial_tolerance=0.8 * dx,
        fix_x=True,
        fix_y=True,
        fix_z=False,
    )
    fixed = select_immovable_cylinder_dofs(topo, bc)
    assert int(np.count_nonzero(fixed[:, 0])) > 10
    assert np.array_equal(fixed[:, 0], fixed[:, 1])
    assert not np.any(fixed[:, 2])

    # Also verify select_box_nodes helper
    left_face = select_box_nodes(topo, (-1e-6, -1e-6, -1e-6), (1e-6, 1.0, 1.0))
    assert int(np.count_nonzero(left_face)) == (ny + 1) * (nz + 1)
