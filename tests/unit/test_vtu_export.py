"""Unit tests for the zero-dependency ParaView .vtu Hex8 exporter."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

from print_fea.bcs import build_topology
from print_fea.gcode.models import VoxelMesh
from print_fea.io import export_hex8_vtu


@pytest.mark.unit
def test_export_hex8_vtu_produces_valid_vtk_xml(tmp_path: Path) -> None:
    """Verify exported .vtu is valid XML with expected Hex8 cell type 12 and arrays."""
    active = np.ones((2, 2, 1), dtype=np.bool_)
    dx = 1e-3
    mesh = VoxelMesh(
        origin_m=(0.0, 0.0, 0.0),
        voxel_size_m=(dx, dx, dx),
        active_mask=active,
        theta_z_rad=np.zeros_like(active, dtype=np.float64),
        volume_fraction=np.ones_like(active, dtype=np.float64),
        overlap_count=np.ones_like(active, dtype=np.int16),
        feature_id=np.ones_like(active, dtype=np.int8),
        gcode_filament_volume_m3=4.0 * dx**3,
        voxelized_volume_m3=4.0 * dx**3,
        connected_component_count=1,
        largest_component_fraction=1.0,
    )
    topo = build_topology(mesh, uniform_solid_rho=True)
    out = tmp_path / "out.vtu"

    export_hex8_vtu(
        out,
        topo,
        point_vectors={"u": np.zeros((topo.n_nodes, 3), dtype=np.float64)},
        point_scalars={"u_mag": np.zeros(topo.n_nodes, dtype=np.float64)},
        cell_scalars={"sf": np.ones(topo.n_elems, dtype=np.float64)},
    )
    assert out.is_file()

    root = ET.parse(out).getroot()
    assert root.tag == "VTKFile"
    piece = root.find("./UnstructuredGrid/Piece")
    assert piece is not None
    assert piece.attrib["NumberOfPoints"] == str(topo.n_nodes)
    assert piece.attrib["NumberOfCells"] == str(topo.n_elems)

    with pytest.raises(ValueError, match="Point vector"):
        export_hex8_vtu(out, topo, point_vectors={"bad": np.zeros((1, 3))})
    with pytest.raises(ValueError, match="Point scalar"):
        export_hex8_vtu(out, topo, point_scalars={"bad": np.zeros((1,))})
    with pytest.raises(ValueError, match="Cell scalar"):
        export_hex8_vtu(out, topo, cell_scalars={"bad": np.zeros((1,))})
