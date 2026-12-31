"""Unit tests for the raster-aware 3D Hex8 voxelizer."""

from __future__ import annotations

import math

import numpy as np
import pytest

from print_fea.gcode import parse_gcode_lines, voxelize_toolpath


def _make_unidirectional_lines(angle_deg: float, n_passes: int = 5) -> list[str]:
    """Generate a solid single-layer unidirectional raster patch at `angle_deg`."""
    rad = math.radians(angle_deg)
    ca, sa = math.cos(rad), math.sin(rad)
    # Normal perpendicular to raster
    nx, ny = -sa, ca
    length_mm = 10.0
    spacing_mm = 0.42
    # Exact E for 0.42 mm x 0.2 mm bead of 1.75 mm filament
    fil_area = math.pi * (0.875**2)
    e_per_pass = (length_mm * spacing_mm * 0.2) / fil_area

    lines = [
        "M83",
        "G90",
        "; CHANGE_LAYER",
        "; Z_HEIGHT: 0.2",
        "; LAYER_HEIGHT: 0.2",
        "; LINE_WIDTH: 0.42",
        "; FEATURE: Internal solid infill",
    ]
    for p in range(n_passes):
        off = p * spacing_mm
        x0 = 20.0 + off * nx
        y0 = 20.0 + off * ny
        x1 = x0 + length_mm * ca
        y1 = y0 + length_mm * sa
        # Alternate forward/backward passes (0 deg vs 180 deg) to test nematic averaging!
        if p % 2 == 1:
            x0, y0, x1, y1 = x1, y1, x0, y0
        lines.append(f"G1 X{x0:.4f} Y{y0:.4f} Z0.2 F6000")
        lines.append(f"G1 X{x1:.4f} Y{y1:.4f} E{e_per_pass:.6f}")
    return lines


@pytest.mark.unit
@pytest.mark.parametrize("angle_deg", [0.0, 45.0, 90.0])
def test_voxelizer_recovers_exact_orientation_and_volume(angle_deg: float) -> None:
    """Verify 0/45/90 deg alternating rasters recover exact angle (< 0.5 deg) & volume (< 2%)."""
    tp = parse_gcode_lines(_make_unidirectional_lines(angle_deg))
    mesh = voxelize_toolpath(tp, voxel_size_xy_m=2.0e-4)

    assert mesh.active_voxel_count > 0
    assert mesh.volume_relative_error < 1e-9
    assert mesh.connected_component_count == 1
    assert mesh.largest_component_fraction == pytest.approx(1.0)

    # Compare headless nematic angular error: min(|d|, 180 - |d|)
    active_deg = np.degrees(mesh.theta_z_rad[mesh.active_mask])
    raw_diff = np.abs(active_deg - angle_deg) % 180.0
    nematic_err = np.minimum(raw_diff, 180.0 - raw_diff)
    assert float(np.max(nematic_err)) < 0.5


@pytest.mark.unit
def test_voxelizer_rejects_invalid_inputs() -> None:
    """Empty toolpaths and non-positive voxel sizes must raise ValueError."""
    empty_tp = parse_gcode_lines(["G90", "M83"])
    with pytest.raises(ValueError, match="empty Toolpath"):
        voxelize_toolpath(empty_tp)

    tp = parse_gcode_lines(_make_unidirectional_lines(0.0, n_passes=1))
    with pytest.raises(ValueError, match="voxel_size_xy_m"):
        voxelize_toolpath(tp, voxel_size_xy_m=0.0)
    with pytest.raises(ValueError, match="voxel_size_z_m"):
        voxelize_toolpath(tp, voxel_size_z_m=-1e-4)
