"""Golden regression tests locking parsed and voxelized metrics on data/test.gcode.3mf."""

from __future__ import annotations

from pathlib import Path

import pytest

from print_fea.gcode import parse_gcode, voxelize_toolpath

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
SAMPLE_3MF = REPO_ROOT / "data" / "test.gcode.3mf"


@pytest.mark.regression
def test_bambu_test_3mf_golden_metrics() -> None:
    """Lock golden parser & voxelizer invariants on data/test.gcode.3mf."""
    assert SAMPLE_3MF.is_file()
    tp = parse_gcode(SAMPLE_3MF)

    assert tp.layer_count == 75
    assert tp.segment_count == 23_860
    assert tp.slicer_config["filament_type"] == "PETG"
    assert tp.slicer_config["sparse_infill_pattern"] == "gyroid"
    assert tp.slicer_config["wall_generator"] == "arachne"
    assert tp.total_filament_volume_m3 * 1e9 == pytest.approx(3603.555, rel=1e-4)

    mesh = voxelize_toolpath(tp, voxel_size_xy_m=2.0e-4)
    assert mesh.grid_shape == (203, 78, 75)
    assert mesh.volume_relative_error < 1e-12
    assert mesh.connected_component_count == 1
    assert mesh.largest_component_fraction == pytest.approx(1.0)
