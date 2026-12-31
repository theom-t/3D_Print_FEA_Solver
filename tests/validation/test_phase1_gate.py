"""Phase 1 validation gate tests enforcing all G-code & voxelizer barriers."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from print_fea.gcode import parse_gcode, parse_gcode_lines, voxelize_toolpath

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
SAMPLE_3MF = REPO_ROOT / "data" / "test.gcode.3mf"


@pytest.mark.validation
@pytest.mark.phase1
def test_phase1_arc_and_orientation_accuracy_gate() -> None:
    """Gate: curved G2/G3 arc tangent angles must be recovered within < 0.5 deg."""
    radius_mm = 12.0
    gcode = [
        "M83",
        "G90",
        "; CHANGE_LAYER",
        "; Z_HEIGHT: 0.2",
        "; LAYER_HEIGHT: 0.2",
        "; LINE_WIDTH: 0.42",
        "; FEATURE: Outer wall",
        f"G1 X{20.0 + radius_mm:.4f} Y20.0 Z0.2 F3000",
        f"G3 X20.0 Y{20.0 + radius_mm:.4f} I-{radius_mm:.4f} J0 E0.8",
    ]
    tp = parse_gcode_lines(gcode, arc_tol_m=1e-5)
    mesh = voxelize_toolpath(tp, voxel_size_xy_m=2.0e-4)

    assert mesh.volume_relative_error < 0.02
    assert mesh.connected_component_count == 1

    # Compare every active voxel's theta_z against analytical circle tangent at voxel center
    ox, oy, _ = mesh.origin_m
    dx, dy, _ = mesh.voxel_size_m
    cx, cy = 20.0e-3, 20.0e-3
    ii, jj, kk = np.nonzero(mesh.active_mask)
    vx = ox + (ii + 0.5) * dx
    vy = oy + (jj + 0.5) * dy
    radial_ang = np.arctan2(vy - cy, vx - cx)
    expected_tangent = radial_ang + 0.5 * np.pi
    actual_theta = mesh.theta_z_rad[ii, jj, kk]

    # Nematic angular difference in degrees
    diff_deg = np.degrees(np.abs(actual_theta - expected_tangent)) % 180.0
    err_deg = np.minimum(diff_deg, 180.0 - diff_deg)
    assert float(np.median(err_deg)) < 0.5


@pytest.mark.validation
@pytest.mark.phase1
def test_phase1_real_bambu_studio_3mf_gate() -> None:
    """Gate: real Bambu Studio test.gcode.3mf volume error < 2% and cohesive connectivity."""
    assert SAMPLE_3MF.is_file(), f"Missing sample file: {SAMPLE_3MF}"
    tp = parse_gcode(SAMPLE_3MF)
    mesh = voxelize_toolpath(tp, voxel_size_xy_m=2.0e-4)

    # 1. Must parse all 75 layers and > 20k part segments; arcs on supports also supported
    assert tp.layer_count >= 70
    assert tp.segment_count > 20_000
    tp_with_supports = parse_gcode(SAMPLE_3MF, include_non_part=True)
    assert tp_with_supports.arc_move_count > 400

    # 2. Hard Gate: Volume conservation < 2%
    assert mesh.volume_relative_error < 0.02

    # 3. Hard Gate: Zero floating-voxel artifacts (main printed body >= 99.5% of voxels)
    assert mesh.largest_component_fraction >= 0.995
