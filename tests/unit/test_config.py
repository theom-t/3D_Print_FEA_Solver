"""Unit tests for print_fea.config schemas and physical invariant checks."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from print_fea.config import (
    ImmovableCylinderBC,
    OrthotropicMaterial,
    ShockWaveform,
    SolverConfig,
    StaticPointLoad,
    SurfaceShockLoad,
)


@pytest.mark.unit
def test_song2017_pla_material_is_valid(song2017_pla: OrthotropicMaterial) -> None:
    """Verify Song et al. (2017) PLA card loads with expected orthotropic ratios."""
    assert song2017_pla.e1 == pytest.approx(2.89e9)
    assert song2017_pla.e2 == pytest.approx(1.46e9)
    assert song2017_pla.e3 == pytest.approx(1.46e9)
    assert song2017_pla.e1 > song2017_pla.e2
    assert song2017_pla.g12 == pytest.approx(0.817e9)
    assert song2017_pla.density == pytest.approx(1240.0)


@pytest.mark.unit
def test_orthotropic_material_rejects_non_positive_definite_poisson() -> None:
    """Thermodynamically unstable Poisson ratios must raise ValidationError."""
    with pytest.raises(ValidationError, match="Thermodynamic stability|positive definite"):
        OrthotropicMaterial(
            name="Invalid_Material",
            e1=3.0e9,
            e2=3.0e9,
            e3=3.0e9,
            nu12=0.8,
            nu23=0.8,
            nu13=0.8,
            g12=1.0e9,
            g23=1.0e9,
            g13=1.0e9,
            density=1200.0,
        )


@pytest.mark.unit
def test_orthotropic_material_rejects_pairwise_instability() -> None:
    """Pairwise Poisson instability (1 - nu_ij * nu_ji <= 0) must be rejected."""
    with pytest.raises(ValidationError, match="1 - nu12\\*nu21"):
        OrthotropicMaterial(
            name="Invalid_Nu12",
            e1=3.0e9,
            e2=3.0e9,
            e3=3.0e9,
            nu12=1.1,
            nu23=0.2,
            nu13=0.2,
            g12=1.0e9,
            g23=1.0e9,
            g13=1.0e9,
            density=1200.0,
        )

    with pytest.raises(ValidationError, match="1 - nu23\\*nu32"):
        OrthotropicMaterial(
            name="Invalid_Nu23",
            e1=3.0e9,
            e2=3.0e9,
            e3=3.0e9,
            nu12=0.2,
            nu23=1.1,
            nu13=0.2,
            g12=1.0e9,
            g23=1.0e9,
            g13=1.0e9,
            density=1200.0,
        )

    with pytest.raises(ValidationError, match="1 - nu13\\*nu31"):
        OrthotropicMaterial(
            name="Invalid_Nu13",
            e1=3.0e9,
            e2=3.0e9,
            e3=3.0e9,
            nu12=0.2,
            nu23=0.2,
            nu13=1.1,
            g12=1.0e9,
            g23=1.0e9,
            g13=1.0e9,
            density=1200.0,
        )


@pytest.mark.unit
def test_static_point_load_validation() -> None:
    """StaticPointLoad accepts non-zero force vectors and rejects zero force."""
    load = StaticPointLoad(position=(0.01, 0.02, 0.03), force=(0.0, 0.0, -50.0), patch_radius=0.002)
    assert load.force == (0.0, 0.0, -50.0)
    assert load.patch_radius == pytest.approx(0.002)

    with pytest.raises(ValidationError, match="strictly > 0"):
        StaticPointLoad(position=(0.0, 0.0, 0.0), force=(0.0, 0.0, 0.0))


@pytest.mark.unit
def test_immovable_cylinder_bc_validation() -> None:
    """ImmovableCylinderBC validates axis direction, axial interval, and active DOFs."""
    bc = ImmovableCylinderBC(
        axis_origin=(0.0, 0.0, 0.0),
        axis_direction=(0.0, 0.0, 1.0),
        radius=0.005,
        axial_min=0.0,
        axial_max=0.02,
        radial_tolerance=0.0005,
    )
    assert bc.fix_x and bc.fix_y and bc.fix_z

    with pytest.raises(ValidationError, match="non-zero vector"):
        ImmovableCylinderBC(
            axis_origin=(0.0, 0.0, 0.0),
            axis_direction=(0.0, 0.0, 0.0),
            radius=0.005,
            axial_min=0.0,
            axial_max=0.02,
            radial_tolerance=0.0005,
        )

    with pytest.raises(ValidationError, match="axial_max"):
        ImmovableCylinderBC(
            axis_origin=(0.0, 0.0, 0.0),
            axis_direction=(0.0, 0.0, 1.0),
            radius=0.005,
            axial_min=0.02,
            axial_max=0.01,
            radial_tolerance=0.0005,
        )

    with pytest.raises(ValidationError, match="at least one DOF"):
        ImmovableCylinderBC(
            axis_origin=(0.0, 0.0, 0.0),
            axis_direction=(0.0, 0.0, 1.0),
            radius=0.005,
            axial_min=0.0,
            axial_max=0.02,
            radial_tolerance=0.0005,
            fix_x=False,
            fix_y=False,
            fix_z=False,
        )


@pytest.mark.unit
def test_surface_shock_load_validation() -> None:
    """SurfaceShockLoad validates bounding box ordering and non-zero peak force."""
    shock = SurfaceShockLoad(
        box_min=(0.0, 0.0, 0.019),
        box_max=(0.01, 0.01, 0.021),
        peak_force=(0.0, 0.0, -500.0),
        waveform=ShockWaveform.HALF_SINE,
        start_time=0.0,
        duration=1e-4,
    )
    assert shock.waveform is ShockWaveform.HALF_SINE

    with pytest.raises(ValidationError, match="box_max"):
        SurfaceShockLoad(
            box_min=(0.02, 0.0, 0.0),
            box_max=(0.01, 0.01, 0.01),
            peak_force=(0.0, 0.0, -10.0),
            duration=1e-4,
        )

    with pytest.raises(ValidationError, match="strictly > 0"):
        SurfaceShockLoad(
            box_min=(0.0, 0.0, 0.0),
            box_max=(0.01, 0.01, 0.01),
            peak_force=(0.0, 0.0, 0.0),
            duration=1e-4,
        )


@pytest.mark.unit
def test_solver_config_defaults() -> None:
    """SolverConfig defaults to deterministic float64 validation settings."""
    cfg = SolverConfig()
    assert cfg.precision == "float64"
    assert cfg.pcg_tol == pytest.approx(1e-10)
    assert 0.0 < cfg.cfl_safety < 1.0
    assert cfg.seed == 42
