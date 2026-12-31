"""Raster-aware 3D Hex8 voxelizer for parsed G-code toolpaths.

Converts extruded bead segments into a structured 3D Hex8 voxel grid with:
- Exact filament volume conservation (distributing each segment's exact G-code volume
  proportionally across its capsule-intersected voxels).
- Nematic double-angle orientation averaging (cos(2*theta), sin(2*theta)) so opposing
  print directions (0 deg vs 180 deg) never cancel and intersecting beads weight smoothly.
- Per-voxel bead overlap count and dominant feature ID.
- 6-connected component analysis to verify geometric continuity.
"""

from __future__ import annotations

import math

import numpy as np
from scipy import ndimage

from print_fea.gcode.models import Toolpath, VoxelMesh


def voxelize_toolpath(
    toolpath: Toolpath,
    *,
    voxel_size_xy_m: float = 2.0e-4,
    voxel_size_z_m: float | None = None,
    padding_voxels: int = 1,
) -> VoxelMesh:
    """Rasterize a parsed SI Toolpath onto a structured 3D Hex8 voxel grid.

    Args:
        toolpath: Parsed SI Toolpath containing extruded bead segments.
        voxel_size_xy_m: In-plane Hex8 voxel width dx = dy in meters.
        voxel_size_z_m: Build-direction Hex8 voxel height dz in meters. Defaults to the
            median layer height in `toolpath` so print layers align cleanly with Z-voxels.
        padding_voxels: Number of empty margin voxels added around XY bounds.

    Returns:
        VoxelMesh with active_mask, local orientation theta_z_rad, volume_fraction,
        overlap_count, feature_id, and connectivity statistics.
    """
    if voxel_size_xy_m <= 0.0:
        raise ValueError("voxel_size_xy_m must be strictly > 0.")
    if toolpath.segment_count == 0:
        raise ValueError("Cannot voxelize an empty Toolpath (0 segments).")

    dz = float(np.median(toolpath.height_m)) if voxel_size_z_m is None else float(voxel_size_z_m)
    if dz <= 0.0:
        raise ValueError("voxel_size_z_m must be strictly > 0.")
    dx = float(voxel_size_xy_m)
    dy = float(voxel_size_xy_m)

    max_half_w = 0.5 * float(np.max(toolpath.width_m))
    bmin_x, bmin_y, bmin_z = toolpath.bbox_min_m
    bmax_x, bmax_y, bmax_z = toolpath.bbox_max_m

    # Z coordinates in G-code represent the top of each deposited layer [z - h, z]
    z_bottom = max(0.0, bmin_z - float(np.max(toolpath.height_m)))
    origin_x = bmin_x - max_half_w - padding_voxels * dx
    origin_y = bmin_y - max_half_w - padding_voxels * dy
    origin_z = z_bottom

    nx = max(1, int(math.ceil((bmax_x + max_half_w + padding_voxels * dx - origin_x) / dx)))
    ny = max(1, int(math.ceil((bmax_y + max_half_w + padding_voxels * dy - origin_y) / dy)))
    nz = max(1, int(math.ceil((bmax_z - origin_z) / dz)))

    vol_accum = np.zeros((nx, ny, nz), dtype=np.float64)
    cos2_accum = np.zeros((nx, ny, nz), dtype=np.float64)
    sin2_accum = np.zeros((nx, ny, nz), dtype=np.float64)
    overlap_count = np.zeros((nx, ny, nz), dtype=np.int16)
    dom_weight = np.zeros((nx, ny, nz), dtype=np.float64)
    feature_grid = np.zeros((nx, ny, nz), dtype=np.int8)

    starts = toolpath.start_xyz
    ends = toolpath.end_xyz
    widths = toolpath.width_m
    heights = toolpath.height_m
    seg_vols = toolpath.filament_volume_m3
    feat_ids = toolpath.feature_id
    angles = toolpath.tangent_angles_rad
    cos2_seg = np.cos(2.0 * angles)
    sin2_seg = np.sin(2.0 * angles)

    inv_dx = 1.0 / dx
    inv_dy = 1.0 / dy
    inv_dz = 1.0 / dz

    for idx in range(toolpath.segment_count):
        vol = float(seg_vols[idx])
        if vol <= 0.0:
            continue

        x0 = float(starts[idx, 0])
        y0 = float(starts[idx, 1])
        x1 = float(ends[idx, 0])
        y1 = float(ends[idx, 1])
        z_top = float(ends[idx, 2])
        h = float(heights[idx])
        half_w = 0.5 * float(widths[idx])

        # Z-layer voxel range covering [z_top - h, z_top]
        # Tolerance 1e-3 * dz absorbs slicer float jitter (e.g., 0.200001 mm)
        z_eps = 1e-3 * dz
        z_lo = z_top - h
        k0 = max(0, int(math.floor((z_lo - origin_z + z_eps) * inv_dz)))
        k1 = min(nz - 1, int(math.floor((z_top - origin_z - z_eps) * inv_dz)))
        if k1 < k0:
            k0 = max(0, min(nz - 1, int(math.floor((z_top - 0.5 * h - origin_z) * inv_dz))))
            k1 = k0

        # XY bounding box of the capsule around the segment
        min_x = min(x0, x1) - half_w
        max_x = max(x0, x1) + half_w
        min_y = min(y0, y1) - half_w
        max_y = max(y0, y1) + half_w

        i0 = max(0, int(math.floor((min_x - origin_x) * inv_dx)))
        i1 = min(nx - 1, int(math.floor((max_x - origin_x) * inv_dx)))
        j0 = max(0, int(math.floor((min_y - origin_y) * inv_dy)))
        j1 = min(ny - 1, int(math.floor((max_y - origin_y) * inv_dy)))
        if i1 < i0 or j1 < j0:
            continue

        xs = origin_x + (np.arange(i0, i1 + 1, dtype=np.float64) + 0.5) * dx
        ys = origin_y + (np.arange(j0, j1 + 1, dtype=np.float64) + 0.5) * dy
        gx, gy = np.meshgrid(xs, ys, indexing="ij")

        # Exact point-to-segment squared distance in XY
        sx = x1 - x0
        sy = y1 - y0
        seg_len_sq = sx * sx + sy * sy
        if seg_len_sq > 1e-18:
            t = np.clip(((gx - x0) * sx + (gy - y0) * sy) / seg_len_sq, 0.0, 1.0)
        else:
            t = np.zeros_like(gx)
        dist_sq = (gx - (x0 + t * sx)) ** 2 + (gy - (y0 + t * sy)) ** 2
        inside = dist_sq <= (half_w * half_w)

        if not np.any(inside):
            # Fallback for very thin beads narrower than a voxel: assign to nearest center
            flat_min = int(np.argmin(dist_sq))
            inside = np.zeros_like(inside)
            inside.ravel()[flat_min] = True

        # Smooth area weight inside capsule (uniform core + anti-aliased edge)
        dist = np.sqrt(dist_sq[inside])
        weights = np.clip(1.0 - 0.25 * (dist / max(half_w, 1e-12)) ** 2, 0.1, 1.0)
        n_z_hit = k1 - k0 + 1
        vol_share = (vol / n_z_hit) * (weights / float(np.sum(weights)))

        ii, jj = np.nonzero(inside)
        gi = ii + i0
        gj = jj + j0

        c2 = float(cos2_seg[idx])
        s2 = float(sin2_seg[idx])
        fid = int(feat_ids[idx])

        for kk in range(k0, k1 + 1):
            vol_accum[gi, gj, kk] += vol_share
            cos2_accum[gi, gj, kk] += vol_share * c2
            sin2_accum[gi, gj, kk] += vol_share * s2
            overlap_count[gi, gj, kk] += 1

            prev_w = dom_weight[gi, gj, kk]
            stronger = vol_share > prev_w
            if np.any(stronger):
                si = gi[stronger]
                sj = gj[stronger]
                dom_weight[si, sj, kk] = vol_share[stronger]
                feature_grid[si, sj, kk] = fid

    voxel_vol = dx * dy * dz
    active_mask = vol_accum > 0.0
    volume_fraction = vol_accum / voxel_vol

    theta_z = np.zeros((nx, ny, nz), dtype=np.float64)
    theta_z[active_mask] = 0.5 * np.arctan2(sin2_accum[active_mask], cos2_accum[active_mask])

    # 6-connected component connectivity check
    structure_6 = np.zeros((3, 3, 3), dtype=np.int8)
    structure_6[1, 1, :] = 1
    structure_6[1, :, 1] = 1
    structure_6[:, 1, 1] = 1
    labeled, num_components = ndimage.label(active_mask, structure=structure_6)
    active_total = int(np.count_nonzero(active_mask))
    if num_components > 0 and active_total > 0:
        comp_sizes = np.bincount(labeled.ravel())[1:]
        largest_frac = float(np.max(comp_sizes)) / float(active_total)
    else:
        largest_frac = 0.0

    return VoxelMesh(
        origin_m=(origin_x, origin_y, origin_z),
        voxel_size_m=(dx, dy, dz),
        active_mask=active_mask,
        theta_z_rad=theta_z,
        volume_fraction=volume_fraction,
        overlap_count=overlap_count,
        feature_id=feature_grid,
        gcode_filament_volume_m3=toolpath.total_filament_volume_m3,
        voxelized_volume_m3=float(np.sum(vol_accum)),
        connected_component_count=int(num_components),
        largest_component_fraction=largest_frac,
    )
