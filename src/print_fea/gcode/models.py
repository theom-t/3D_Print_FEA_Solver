"""Data structures for parsed G-code toolpaths and raster-aware 3D Hex8 voxel meshes.

All geometric and physical fields use strict SI units:
- Coordinates, lengths, widths, heights: meters (m)
- Volumes: cubic meters (m^3)
- Angles: radians (rad)
- Feedrates: meters per second (m/s)
- Temperatures: degrees Celsius (degC)
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

import numpy as np
from numpy.typing import NDArray


class FeatureType(StrEnum):
    """Canonical Bambu Studio / slicer extrusion feature categories."""

    UNKNOWN = "Unknown"
    OUTER_WALL = "Outer wall"
    INNER_WALL = "Inner wall"
    SPARSE_INFILL = "Sparse infill"
    INTERNAL_SOLID_INFILL = "Internal solid infill"
    TOP_SURFACE = "Top surface"
    BOTTOM_SURFACE = "Bottom surface"
    BRIDGE = "Bridge"
    OVERHANG_WALL = "Overhang wall"
    GAP_INFILL = "Gap infill"
    FLOATING_VERTICAL_SHELL = "Floating vertical shell"
    SUPPORT = "Support"
    SUPPORT_INTERFACE = "Support interface"
    SKIRT = "Skirt"
    BRIM = "Brim"
    PRIME_TOWER = "Prime tower"
    WIPE_TOWER = "Wipe tower"
    CUSTOM = "Custom"


NON_PART_FEATURES: frozenset[FeatureType] = frozenset(
    {
        FeatureType.SUPPORT,
        FeatureType.SUPPORT_INTERFACE,
        FeatureType.SKIRT,
        FeatureType.BRIM,
        FeatureType.PRIME_TOWER,
        FeatureType.WIPE_TOWER,
        FeatureType.CUSTOM,
    }
)

FEATURE_TO_ID: dict[FeatureType, int] = {feat: idx for idx, feat in enumerate(FeatureType)}
ID_TO_FEATURE: dict[int, FeatureType] = {idx: feat for idx, feat in enumerate(FeatureType)}

_NORMALIZED_FEATURE_MAP: dict[str, FeatureType] = {feat.value.lower(): feat for feat in FeatureType}
_NORMALIZED_FEATURE_MAP.update(
    {
        "external perimeter": FeatureType.OUTER_WALL,
        "perimeter": FeatureType.INNER_WALL,
        "solid infill": FeatureType.INTERNAL_SOLID_INFILL,
        "top solid infill": FeatureType.TOP_SURFACE,
        "bottom solid infill": FeatureType.BOTTOM_SURFACE,
        "infill": FeatureType.SPARSE_INFILL,
        "support material": FeatureType.SUPPORT,
        "support material interface": FeatureType.SUPPORT_INTERFACE,
        "wall-outer": FeatureType.OUTER_WALL,
        "wall-inner": FeatureType.INNER_WALL,
        "fill": FeatureType.SPARSE_INFILL,
        "skin": FeatureType.TOP_SURFACE,
    }
)


def classify_feature(raw_label: str) -> FeatureType:
    """Map a raw slicer feature comment string to a canonical FeatureType."""
    cleaned = raw_label.strip().lower()
    return _NORMALIZED_FEATURE_MAP.get(cleaned, FeatureType.UNKNOWN)


@dataclass(frozen=True)
class Toolpath:
    """Vectorized collection of extruding G-code bead segments in SI units."""

    start_xyz: NDArray[np.float64]  # (N, 3) meters
    end_xyz: NDArray[np.float64]  # (N, 3) meters
    width_m: NDArray[np.float64]  # (N,) effective bead width from dE (meters)
    nominal_width_m: NDArray[np.float64]  # (N,) slicer ; LINE_WIDTH (meters)
    height_m: NDArray[np.float64]  # (N,) layer height (meters)
    filament_volume_m3: NDArray[np.float64]  # (N,) exact extruded filament volume (m^3)
    feedrate_m_s: NDArray[np.float64]  # (N,) nozzle feedrate (m/s)
    nozzle_temp_c: NDArray[np.float64]  # (N,) active nozzle temperature (degC)
    fan_speed_frac: NDArray[np.float64]  # (N,) active part-cooling fan fraction [0, 1]
    layer_index: NDArray[np.int32]  # (N,) 0-based layer index
    feature_id: NDArray[np.int8]  # (N,) integer FeatureType ID
    arc_move_count: int
    filament_diameter_m: float
    header_metadata: dict[str, str]
    slicer_config: dict[str, str]

    @property
    def segment_count(self) -> int:
        """Return number of extruded linear segments (including discretized arcs)."""
        return int(self.start_xyz.shape[0])

    @property
    def segment_lengths_m(self) -> NDArray[np.float64]:
        """Return Euclidean length of each segment in meters."""
        deltas = self.end_xyz - self.start_xyz
        result: NDArray[np.float64] = np.linalg.norm(deltas, axis=1)
        return result

    @property
    def tangent_angles_rad(self) -> NDArray[np.float64]:
        """Return XY extrusion tangent angle wrapped into [-pi/2, pi/2) radians."""
        dx = self.end_xyz[:, 0] - self.start_xyz[:, 0]
        dy = self.end_xyz[:, 1] - self.start_xyz[:, 1]
        raw = np.arctan2(dy, dx)
        # Wrap headless filament axis into [-pi/2, pi/2)
        wrapped = (raw + 0.5 * np.pi) % np.pi - 0.5 * np.pi
        result: NDArray[np.float64] = wrapped.astype(np.float64)
        return result

    @property
    def total_filament_volume_m3(self) -> float:
        """Return exact total extruded filament volume across all segments (m^3)."""
        return float(np.sum(self.filament_volume_m3))

    @property
    def bbox_min_m(self) -> tuple[float, float, float]:
        """Return minimum (x, y, z) coordinate across all segments in meters."""
        if self.segment_count == 0:
            return (0.0, 0.0, 0.0)
        pts = np.minimum(self.start_xyz, self.end_xyz)
        mins = np.min(pts, axis=0)
        return (float(mins[0]), float(mins[1]), float(mins[2]))

    @property
    def bbox_max_m(self) -> tuple[float, float, float]:
        """Return maximum (x, y, z) coordinate across all segments in meters."""
        if self.segment_count == 0:
            return (0.0, 0.0, 0.0)
        pts = np.maximum(self.start_xyz, self.end_xyz)
        maxs = np.max(pts, axis=0)
        return (float(maxs[0]), float(maxs[1]), float(maxs[2]))

    @property
    def layer_count(self) -> int:
        """Return number of distinct print layers present in the toolpath."""
        if self.segment_count == 0:
            return 0
        return int(np.unique(self.layer_index).size)


@dataclass(frozen=True)
class VoxelMesh:
    """Structured 3D Hex8 voxel mesh with per-element local filament orientation."""

    origin_m: tuple[float, float, float]
    voxel_size_m: tuple[float, float, float]
    active_mask: NDArray[np.bool_]  # (nx, ny, nz)
    theta_z_rad: NDArray[np.float64]  # (nx, ny, nz) in [-pi/2, pi/2)
    volume_fraction: NDArray[np.float64]  # (nx, ny, nz) conserved deposited volume / V_vox
    overlap_count: NDArray[np.int16]  # (nx, ny, nz) number of bead passes hitting voxel
    feature_id: NDArray[np.int8]  # (nx, ny, nz) dominant FeatureType ID
    gcode_filament_volume_m3: float
    voxelized_volume_m3: float
    connected_component_count: int
    largest_component_fraction: float

    @property
    def grid_shape(self) -> tuple[int, int, int]:
        """Return (nx, ny, nz) voxel grid dimensions."""
        s = self.active_mask.shape
        return (int(s[0]), int(s[1]), int(s[2]))

    @property
    def active_voxel_count(self) -> int:
        """Return count of active solid Hex8 elements."""
        return int(np.count_nonzero(self.active_mask))

    @property
    def voxel_volume_m3(self) -> float:
        """Return volume of a single Hex8 voxel element (m^3)."""
        dx, dy, dz = self.voxel_size_m
        return dx * dy * dz

    @property
    def volume_relative_error(self) -> float:
        """Return |V_voxelized - V_gcode| / V_gcode."""
        if self.gcode_filament_volume_m3 <= 0.0:
            return 0.0
        return abs(self.voxelized_volume_m3 - self.gcode_filament_volume_m3) / (
            self.gcode_filament_volume_m3
        )
