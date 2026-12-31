"""Compact active Hex8 node topology builder from structured VoxelMesh.

Local Hex8 node ordering (standard right-handed isoparametric Q1 convention):
    0: (-1, -1, -1) -> (i,   j,   k  )
    1: (+1, -1, -1) -> (i+1, j,   k  )
    2: (+1, +1, -1) -> (i+1, j+1, k  )
    3: (-1, +1, -1) -> (i,   j+1, k  )
    4: (-1, -1, +1) -> (i,   j,   k+1)
    5: (+1, -1, +1) -> (i+1, j,   k+1)
    6: (+1, +1, +1) -> (i+1, j+1, k+1)
    7: (-1, +1, +1) -> (i,   j+1, k+1)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from print_fea.gcode.models import VoxelMesh

HEX8_CORNER_OFFSETS: tuple[tuple[int, int, int], ...] = (
    (0, 0, 0),
    (1, 0, 0),
    (1, 1, 0),
    (0, 1, 0),
    (0, 0, 1),
    (1, 0, 1),
    (1, 1, 1),
    (0, 1, 1),
)


@dataclass(frozen=True)
class MeshTopology:
    """Compact active-only Hex8 mesh topology in SI meters."""

    voxel_size_m: tuple[float, float, float]
    node_coords_m: NDArray[np.float64]  # (n_nodes, 3) meters
    elem_nodes: NDArray[np.int32]  # (n_elems, 8) active node indices
    elem_ijk: NDArray[np.int32]  # (n_elems, 3) voxel grid indices
    elem_theta_z: NDArray[np.float64]  # (n_elems,) radians
    elem_rho: NDArray[np.float64]  # (n_elems,) effective density factor in (0, 1]
    surface_node_mask: NDArray[np.bool_]  # (n_nodes,) True on exterior boundary

    @property
    def n_nodes(self) -> int:
        """Return count of active mesh nodes."""
        return int(self.node_coords_m.shape[0])

    @property
    def n_elems(self) -> int:
        """Return count of active Hex8 elements."""
        return int(self.elem_nodes.shape[0])

    @property
    def n_dofs(self) -> int:
        """Return total number of translational DOFs (3 * n_nodes)."""
        return 3 * self.n_nodes


def build_topology(
    mesh: VoxelMesh,
    *,
    min_rho: float = 1e-3,
    uniform_solid_rho: bool = False,
) -> MeshTopology:
    """Build compact active-node Hex8 topology from a VoxelMesh.

    Args:
        mesh: Structured 3D VoxelMesh from Phase 1.
        min_rho: Lower stiffness-scaling floor for grazed boundary voxels.
        uniform_solid_rho: If True, assign rho = 1.0 to all active voxels (used for
            exact analytical continuum verification benchmarks).

    Returns:
        MeshTopology with contiguous active node IDs and exterior surface mask.
    """
    active = mesh.active_mask
    ii, jj, kk = np.nonzero(active)
    n_elems = int(ii.size)
    if n_elems == 0:
        raise ValueError("Cannot build MeshTopology from a VoxelMesh with 0 active voxels.")

    nx, ny, nz = mesh.grid_shape
    node_grid = np.full((nx + 1, ny + 1, nz + 1), -1, dtype=np.int32)
    node_elem_count = np.zeros((nx + 1, ny + 1, nz + 1), dtype=np.int8)

    # Mark all corners touched by active voxels and count incident elements per node
    for di, dj, dk in HEX8_CORNER_OFFSETS:
        node_elem_count[ii + di, jj + dj, kk + dk] += 1

    ni, nj, nk = np.nonzero(node_elem_count > 0)
    n_nodes = int(ni.size)
    node_grid[ni, nj, nk] = np.arange(n_nodes, dtype=np.int32)

    ox, oy, oz = mesh.origin_m
    dx, dy, dz = mesh.voxel_size_m
    node_coords = np.column_stack(
        (
            ox + ni.astype(np.float64) * dx,
            oy + nj.astype(np.float64) * dy,
            oz + nk.astype(np.float64) * dz,
        )
    )

    elem_nodes = np.empty((n_elems, 8), dtype=np.int32)
    for local_idx, (di, dj, dk) in enumerate(HEX8_CORNER_OFFSETS):
        elem_nodes[:, local_idx] = node_grid[ii + di, jj + dj, kk + dk]

    # A node is strictly interior iff all 8 incident Hex8 voxels are active
    surface_node_mask = node_elem_count[ni, nj, nk] < 8

    elem_ijk = np.column_stack((ii, jj, kk)).astype(np.int32)
    elem_theta_z = mesh.theta_z_rad[ii, jj, kk].astype(np.float64)
    if uniform_solid_rho:
        elem_rho = np.ones(n_elems, dtype=np.float64)
    else:
        elem_rho = np.clip(mesh.volume_fraction[ii, jj, kk], min_rho, 1.0).astype(np.float64)

    return MeshTopology(
        voxel_size_m=mesh.voxel_size_m,
        node_coords_m=node_coords,
        elem_nodes=elem_nodes,
        elem_ijk=elem_ijk,
        elem_theta_z=elem_theta_z,
        elem_rho=elem_rho,
        surface_node_mask=surface_node_mask,
    )
