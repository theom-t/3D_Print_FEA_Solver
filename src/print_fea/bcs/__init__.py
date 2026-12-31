"""Phase 2 & 4: Static point loads, immovable cylinders, and surface shock loads."""

from __future__ import annotations

from print_fea.bcs.selectors import (
    build_static_point_load_vector,
    select_box_nodes,
    select_immovable_cylinder_dofs,
)
from print_fea.bcs.topology import HEX8_CORNER_OFFSETS, MeshTopology, build_topology

__all__ = [
    "HEX8_CORNER_OFFSETS",
    "MeshTopology",
    "build_static_point_load_vector",
    "build_topology",
    "select_box_nodes",
    "select_immovable_cylinder_dofs",
]
