"""Unit tests for the Bambu Studio G-code parser (G0/G1/G2/G3, M82/M83, G90/G91, 3MF)."""

from __future__ import annotations

import math
import zipfile
from pathlib import Path

import numpy as np
import pytest

from print_fea.gcode import FeatureType, classify_feature, parse_gcode, parse_gcode_lines


@pytest.mark.unit
def test_classify_feature_mappings() -> None:
    """Verify Bambu Studio, PrusaSlicer, and Cura feature labels normalize cleanly."""
    assert classify_feature("Outer wall") is FeatureType.OUTER_WALL
    assert classify_feature("Sparse infill") is FeatureType.SPARSE_INFILL
    assert classify_feature("External perimeter") is FeatureType.OUTER_WALL
    assert classify_feature("Support interface") is FeatureType.SUPPORT_INTERFACE
    assert classify_feature("unrecognized_tag") is FeatureType.UNKNOWN


@pytest.mark.unit
def test_parse_linear_modes_wipes_and_feature_filtering() -> None:
    """Verify M83/M82, G90/G91, G92, wipe exclusion, and non-part feature filtering."""
    gcode = [
        "; HEADER_BLOCK_START",
        "; filament_diameter: 1.75",
        "; HEADER_BLOCK_END",
        "; CONFIG_BLOCK_START",
        "; filament_type = PETG",
        "; infill_wall_overlap = 15%",
        "; CONFIG_BLOCK_END",
        "M83",
        "G90",
        "M104 S240",
        "M106 P1 S127.5",
        "; CHANGE_LAYER",
        "; Z_HEIGHT: 0.2",
        "; LAYER_HEIGHT: 0.2",
        "; LINE_WIDTH: 0.42",
        "; FEATURE: Support",
        "G1 X0 Y0 Z0.2 F6000",
        "G1 X10 Y0 E.35",
        "; FEATURE: Outer wall",
        "G1 X0 Y0 F6000",
        "G1 X10 Y0 E.349",
        "; WIPE_START",
        "G1 X12 Y0 E-.4",
        "; WIPE_END",
        "G91",
        "G1 X0 Y10 E.349",
        "G90",
        "M82",
        "G92 E0",
        "G1 X0 Y10 E.349",
    ]
    tp = parse_gcode_lines(gcode)
    assert tp.segment_count == 3
    assert tp.slicer_config["filament_type"] == "PETG"
    assert tp.slicer_config["infill_wall_overlap"] == "15%"
    assert tp.nozzle_temp_c[0] == pytest.approx(240.0)
    assert tp.fan_speed_frac[0] == pytest.approx(0.5, rel=1e-6)

    # Verify exact filament volume conservation for 3 * 0.349 mm of 1.75 mm filament
    expected_vol_m3 = 3.0 * 0.349e-3 * math.pi * (0.875e-3) ** 2
    assert tp.total_filament_volume_m3 == pytest.approx(expected_vol_m3, rel=1e-12)

    # Verify angles: 0 deg, 90 deg, 180 deg -> wrapped to [0, -90, 0]
    deg = np.degrees(tp.tangent_angles_rad)
    assert deg[0] == pytest.approx(0.0, abs=1e-9)
    assert abs(deg[1]) == pytest.approx(90.0, abs=1e-9)
    assert deg[2] == pytest.approx(0.0, abs=1e-9)

    # Including non-part features should add the Support segment
    tp_all = parse_gcode_lines(gcode, include_non_part=True)
    assert tp_all.segment_count == 4


@pytest.mark.unit
def test_parse_g2_g3_arc_discretization_and_tangents() -> None:
    """Verify G3 CCW quarter-circle arc preserves radius, arc length, volume, and tangents."""
    radius_mm = 10.0
    arc_len_mm = 0.5 * math.pi * radius_mm
    e_mm = 0.55
    gcode = [
        "M83",
        "G90",
        "; CHANGE_LAYER",
        "; Z_HEIGHT: 0.2",
        "; LAYER_HEIGHT: 0.2",
        "; LINE_WIDTH: 0.42",
        "; FEATURE: Outer wall",
        "G1 X10 Y0 Z0.2 F3000",
        f"G3 X0 Y10 I-10 J0 E{e_mm}",
    ]
    tp = parse_gcode_lines(gcode, arc_tol_m=1e-5)
    assert tp.arc_move_count == 1
    assert tp.segment_count >= 18

    # All endpoints must lie on circle of radius 10 mm centered at (0, 0)
    radii_m = np.hypot(tp.end_xyz[:, 0], tp.end_xyz[:, 1])
    assert np.allclose(radii_m, radius_mm * 1e-3, rtol=1e-6)

    # Total chord length must match analytical quarter-circle arc length within 0.1%
    assert float(np.sum(tp.segment_lengths_m)) == pytest.approx(arc_len_mm * 1e-3, rel=1e-3)

    # Exact filament volume must be conserved to machine precision across discretized chords
    expected_vol = e_mm * 1e-3 * math.pi * (0.875e-3) ** 2
    assert tp.total_filament_volume_m3 == pytest.approx(expected_vol, rel=1e-12)

    # Midpoint tangent of each chord must be perpendicular to radial vector (< 0.1 deg error)
    mids = 0.5 * (tp.start_xyz[:, :2] + tp.end_xyz[:, :2])
    tangents = tp.end_xyz[:, :2] - tp.start_xyz[:, :2]
    dot = np.sum(mids * tangents, axis=1) / (
        np.linalg.norm(mids, axis=1) * np.linalg.norm(tangents, axis=1)
    )
    angle_err_deg = np.degrees(np.abs(np.arcsin(np.clip(dot, -1.0, 1.0))))
    assert float(np.max(angle_err_deg)) < 0.1


@pytest.mark.unit
def test_parse_gcode_3mf_archive_and_missing_file(tmp_path: Path) -> None:
    """Verify .gcode.3mf ZIP extraction and clean error handling for missing/invalid files."""
    archive = tmp_path / "sample.gcode.3mf"
    content = (
        "M83\n; CHANGE_LAYER\n; Z_HEIGHT: 0.2\n; LAYER_HEIGHT: 0.2\n"
        "; FEATURE: Outer wall\nG1 X0 Y0 Z0.2\nG1 X5 Y0 E.2\n"
    )
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("Metadata/plate_1.gcode", content)

    tp = parse_gcode(archive)
    assert tp.segment_count == 1
    assert tp.bbox_max_m[0] == pytest.approx(5e-3)

    with pytest.raises(FileNotFoundError):
        parse_gcode(tmp_path / "does_not_exist.gcode")

    bad_zip = tmp_path / "empty.gcode.3mf"
    with zipfile.ZipFile(bad_zip, "w") as zf:
        zf.writestr("Metadata/readme.txt", "no gcode here")
    with pytest.raises(ValueError, match="No .gcode entry"):
        parse_gcode(bad_zip)
