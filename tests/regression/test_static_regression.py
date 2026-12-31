"""Golden regression tests for the Phase 2 orthotropic static solver."""

from __future__ import annotations

import math

import numpy as np
import pytest

from print_fea.bcs import build_static_point_load_vector, build_topology, select_box_nodes
from print_fea.config import OrthotropicMaterial, SolverConfig, StaticPointLoad
from print_fea.gcode.models import VoxelMesh
from print_fea.materials import OrthotropicStrength, compute_failure_metrics
from print_fea.solver import solve_static


@pytest.mark.regression
def test_orthotropic_cantilever_static_regression(song2017_pla: OrthotropicMaterial) -> None:
    """Lock displacement, strain energy, and anisotropic stiffness ordering (0 deg vs 90 deg)."""
    shape = (8, 3, 2)
    dx = 1.0e-3

    def _run(theta_rad: float) -> tuple[float, float, float]:
        active = np.ones(shape, dtype=np.bool_)
        mesh = VoxelMesh(
            origin_m=(0.0, 0.0, 0.0),
            voxel_size_m=(dx, dx, dx),
            active_mask=active,
            theta_z_rad=np.full(shape, theta_rad, dtype=np.float64),
            volume_fraction=np.ones(shape, dtype=np.float64),
            overlap_count=np.ones(shape, dtype=np.int16),
            feature_id=np.ones(shape, dtype=np.int8),
            gcode_filament_volume_m3=float(np.prod(shape)) * dx**3,
            voxelized_volume_m3=float(np.prod(shape)) * dx**3,
            connected_component_count=1,
            largest_component_fraction=1.0,
        )
        topo = build_topology(mesh, uniform_solid_rho=True)
        clamp = select_box_nodes(topo, (-1e-7, -1.0, -1.0), (1e-7, 1.0, 1.0))
        fixed = np.repeat(clamp[:, None], 3, axis=1)
        f_vec = build_static_point_load_vector(
            topo,
            StaticPointLoad(position=(8e-3, 1.5e-3, 2e-3), force=(0.0, 0.0, -20.0)),
        )
        cfg = SolverConfig(precision="float64", pcg_tol=1e-11, pcg_max_iter=10_000)
        res = solve_static(topo, song2017_pla, fixed, f_vec, cfg)
        assert res.force_balance_error < 1e-8
        fail = compute_failure_metrics(
            res.stress_local, OrthotropicStrength.song2017_pla_strength()
        )
        return (
            float(np.min(res.u_nodal[:, 2])),
            res.strain_energy_j,
            float(np.min(fail.tsai_wu_safety_factor)),
        )

    uz_0, energy_0, sf_0 = _run(0.0)
    uz_90, energy_90, sf_90 = _run(0.5 * math.pi)

    # 0-deg filament aligned with beam axis must be ~2x stiffer than 90-deg transverse filament!
    stiffness_ratio = abs(uz_90) / abs(uz_0)
    assert 1.7 < stiffness_ratio < 2.2
    assert energy_90 > energy_0
    assert sf_0 > sf_90
