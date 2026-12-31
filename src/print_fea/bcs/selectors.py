"""Boundary condition and load selectors for Hex8 MeshTopology.

Supports:
- ImmovableCylinderBC: fixed Dirichlet DOFs on cylindrical holes, pins, and bosses.
- StaticPointLoad: concentrated force vector with exact global force conservation.
- Box region selector for planar clamps and distributed tractions.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from print_fea.bcs.topology import MeshTopology
from print_fea.config import ImmovableCylinderBC, StaticPointLoad, Vector3


def select_box_nodes(
    topology: MeshTopology,
    box_min: Vector3,
    box_max: Vector3,
    *,
    surface_only: bool = False,
) -> NDArray[np.bool_]:
    """Return boolean mask (n_nodes,) of nodes inside [box_min, box_max]."""
    coords = topology.node_coords_m
    lo = np.asarray(box_min, dtype=np.float64)
    hi = np.asarray(box_max, dtype=np.float64)
    mask: NDArray[np.bool_] = np.all((coords >= lo) & (coords <= hi), axis=1)
    if surface_only:
        mask = mask & topology.surface_node_mask
    return mask


def select_immovable_cylinder_dofs(
    topology: MeshTopology,
    bc: ImmovableCylinderBC,
    *,
    surface_only: bool = True,
) -> NDArray[np.bool_]:
    """Return fixed Dirichlet DOF mask (n_nodes, 3) for an ImmovableCylinderBC.

    Selects active nodes whose axial projection along the cylinder axis lies in
    [axial_min, axial_max] and whose radial distance to the axis lies within
    [radius - radial_tolerance, radius + radial_tolerance].
    """
    origin = np.asarray(bc.axis_origin, dtype=np.float64)
    axis_raw = np.asarray(bc.axis_direction, dtype=np.float64)
    axis = axis_raw / float(np.linalg.norm(axis_raw))

    rel = topology.node_coords_m - origin
    axial = rel @ axis
    radial_vec = rel - np.outer(axial, axis)
    radial_dist = np.linalg.norm(radial_vec, axis=1)

    node_mask = (
        (axial >= bc.axial_min)
        & (axial <= bc.axial_max)
        & (np.abs(radial_dist - bc.radius) <= bc.radial_tolerance)
    )
    if surface_only:
        node_mask = node_mask & topology.surface_node_mask

    fixed_dofs = np.zeros((topology.n_nodes, 3), dtype=np.bool_)
    if bc.fix_x:
        fixed_dofs[node_mask, 0] = True
    if bc.fix_y:
        fixed_dofs[node_mask, 1] = True
    if bc.fix_z:
        fixed_dofs[node_mask, 2] = True
    return fixed_dofs


def build_static_point_load_vector(
    topology: MeshTopology,
    load: StaticPointLoad,
    *,
    surface_only: bool = True,
) -> NDArray[np.float64]:
    """Build nodal force vector (n_nodes, 3) with exact force conservation sum(f_i) == F.

    If `patch_radius > 0`, distributes force smoothly across all candidate nodes within
    `patch_radius` of `position` using linear hat weights `1 - 0.5 * (d / R)`.
    If `patch_radius == 0` or no nodes lie inside the radius, applies the full force
    to the single nearest candidate node.
    """
    coords = topology.node_coords_m
    target = np.asarray(load.position, dtype=np.float64)
    force_vec = np.asarray(load.force, dtype=np.float64)

    candidate_indices = (
        np.nonzero(topology.surface_node_mask)[0]
        if surface_only
        else np.arange(topology.n_nodes, dtype=np.int64)
    )
    if candidate_indices.size == 0:
        raise ValueError("No candidate nodes available to apply StaticPointLoad.")

    dists = np.linalg.norm(coords[candidate_indices] - target, axis=1)
    nodal_forces = np.zeros((topology.n_nodes, 3), dtype=np.float64)

    if load.patch_radius > 0.0:
        in_patch = dists <= load.patch_radius
        if np.any(in_patch):
            sel_nodes = candidate_indices[in_patch]
            sel_dists = dists[in_patch]
            weights = np.clip(1.0 - 0.5 * (sel_dists / load.patch_radius), 0.1, 1.0)
            weights = weights / float(np.sum(weights))
            nodal_forces[sel_nodes] = np.outer(weights, force_vec)
            return nodal_forces

    nearest_node = int(candidate_indices[int(np.argmin(dists))])
    nodal_forces[nearest_node] = force_vec
    return nodal_forces
