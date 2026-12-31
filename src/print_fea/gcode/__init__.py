"""Phase 1: Bambu Studio G-code parser and raster-aware 3D voxelizer."""

from __future__ import annotations

from print_fea.gcode.models import (
    FEATURE_TO_ID,
    ID_TO_FEATURE,
    NON_PART_FEATURES,
    FeatureType,
    Toolpath,
    VoxelMesh,
    classify_feature,
)
from print_fea.gcode.parser import parse_gcode, parse_gcode_lines
from print_fea.gcode.voxelizer import voxelize_toolpath

__all__ = [
    "FEATURE_TO_ID",
    "ID_TO_FEATURE",
    "NON_PART_FEATURES",
    "FeatureType",
    "Toolpath",
    "VoxelMesh",
    "classify_feature",
    "parse_gcode",
    "parse_gcode_lines",
    "voxelize_toolpath",
]
