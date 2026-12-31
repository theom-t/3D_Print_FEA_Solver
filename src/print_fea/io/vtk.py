"""Zero-dependency ParaView XML UnstructuredGrid (.vtu) exporter for Hex8 FEA results.

Exports 3D Hex8 mesh geometry (VTK_HEXAHEDRON = cell type 12), nodal displacement
vectors, and element-level stress/orientation/failure fields for interactive 3D
inspection in ParaView without requiring external binary VTK bindings.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from print_fea.bcs.topology import MeshTopology


def export_hex8_vtu(
    path: Path | str,
    topology: MeshTopology,
    *,
    point_vectors: dict[str, NDArray[np.float64]] | None = None,
    point_scalars: dict[str, NDArray[np.float64]] | None = None,
    cell_scalars: dict[str, NDArray[np.float64]] | None = None,
) -> Path:
    """Write an ASCII VTK XML UnstructuredGrid (.vtu) file for a Hex8 MeshTopology.

    Args:
        path: Output `.vtu` file path.
        topology: Compact active Hex8 MeshTopology.
        point_vectors: Optional dict of nodal vector fields, each shape `(n_nodes, 3)`.
        point_scalars: Optional dict of nodal scalar fields, each shape `(n_nodes,)`.
        cell_scalars: Optional dict of element scalar fields, each shape `(n_elems,)`.

    Returns:
        Resolved Path to the written `.vtu` file.
    """
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    n_nodes = topology.n_nodes
    n_elems = topology.n_elems

    lines: list[str] = [
        '<?xml version="1.0"?>',
        '<VTKFile type="UnstructuredGrid" version="0.1" byte_order="LittleEndian">',
        "  <UnstructuredGrid>",
        f'    <Piece NumberOfPoints="{n_nodes}" NumberOfCells="{n_elems}">',
    ]

    # PointData
    if point_vectors or point_scalars:
        lines.append("      <PointData>")
        if point_vectors:
            for name, arr in sorted(point_vectors.items()):
                if arr.shape != (n_nodes, 3):
                    raise ValueError(f"Point vector '{name}' must have shape ({n_nodes}, 3).")
                flat = " ".join(f"{v:.6e}" for v in arr.ravel())
                lines.append(
                    f'        <DataArray type="Float64" Name="{name}" '
                    f'NumberOfComponents="3" format="ascii">{flat}</DataArray>'
                )
        if point_scalars:
            for name, arr in sorted(point_scalars.items()):
                if arr.shape != (n_nodes,):
                    raise ValueError(f"Point scalar '{name}' must have shape ({n_nodes},).")
                flat = " ".join(f"{v:.6e}" for v in arr.ravel())
                lines.append(
                    f'        <DataArray type="Float64" Name="{name}" format="ascii">'
                    f"{flat}</DataArray>"
                )
        lines.append("      </PointData>")

    # CellData
    if cell_scalars:
        lines.append("      <CellData>")
        for name, arr in sorted(cell_scalars.items()):
            if arr.shape != (n_elems,):
                raise ValueError(f"Cell scalar '{name}' must have shape ({n_elems},).")
            flat = " ".join(f"{v:.6e}" for v in arr.ravel())
            lines.append(
                f'        <DataArray type="Float64" Name="{name}" format="ascii">{flat}</DataArray>'
            )
        lines.append("      </CellData>")

    # Points (in meters)
    coords_flat = " ".join(f"{v:.6e}" for v in topology.node_coords_m.ravel())
    lines.extend(
        [
            "      <Points>",
            '        <DataArray type="Float64" NumberOfComponents="3" format="ascii">'
            f"{coords_flat}</DataArray>",
            "      </Points>",
        ]
    )

    # Cells: VTK_HEXAHEDRON (type 12) matches HEX8_CORNER_OFFSETS ordering directly
    conn_flat = " ".join(str(int(v)) for v in topology.elem_nodes.ravel())
    offsets_flat = " ".join(str(8 * (i + 1)) for i in range(n_elems))
    types_flat = " ".join("12" for _ in range(n_elems))
    lines.extend(
        [
            "      <Cells>",
            f'        <DataArray type="Int32" Name="connectivity" format="ascii">'
            f"{conn_flat}</DataArray>",
            f'        <DataArray type="Int32" Name="offsets" format="ascii">'
            f"{offsets_flat}</DataArray>",
            f'        <DataArray type="UInt8" Name="types" format="ascii">{types_flat}</DataArray>',
            "      </Cells>",
            "    </Piece>",
            "  </UnstructuredGrid>",
            "</VTKFile>",
        ]
    )

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path
