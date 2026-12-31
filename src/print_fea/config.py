"""Typed configuration schemas and physical invariant validation for print_fea.

All physical quantities inside `print_fea` use strict SI units:
- Length: meters (m)
- Force: newtons (N)
- Stress / Modulus: pascals (Pa)
- Density: kilograms per cubic meter (kg/m^3)
- Time: seconds (s)
"""

from __future__ import annotations

import math
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Vector3 = tuple[float, float, float]


class ShockWaveform(StrEnum):
    """Supported analytical pulse shapes for transient surface shock loads."""

    HALF_SINE = "half_sine"
    TRIANGULAR = "triangular"
    RECTANGULAR = "rectangular"


class OrthotropicMaterial(BaseModel):
    """3D orthotropic linear elastic material card in local filament coordinates.

    Local frame convention:
    - Axis 1 (e1): Along extruded filament raster tangent (XY plane).
    - Axis 2 (e2): Transverse in-plane bead-to-bead weld direction (XY plane).
    - Axis 3 (e3): Build / layer-stacking direction (+Z).

    All elastic moduli are in Pascals (Pa) and density is in kg/m^3.
    """

    model_config = ConfigDict(frozen=True)

    name: str = Field(min_length=1, description="Human-readable material identifier.")
    e1: float = Field(gt=0.0, description="Young's modulus along filament axis 1 (Pa).")
    e2: float = Field(gt=0.0, description="Young's modulus transverse in-plane axis 2 (Pa).")
    e3: float = Field(gt=0.0, description="Young's modulus along build axis 3 / Z (Pa).")
    nu12: float = Field(description="Major Poisson's ratio in 1-2 plane.")
    nu23: float = Field(description="Major Poisson's ratio in 2-3 plane.")
    nu13: float = Field(description="Major Poisson's ratio in 1-3 plane.")
    g12: float = Field(gt=0.0, description="Shear modulus in 1-2 plane (Pa).")
    g23: float = Field(gt=0.0, description="Shear modulus in 2-3 plane (Pa).")
    g13: float = Field(gt=0.0, description="Shear modulus in 1-3 plane (Pa).")
    density: float = Field(gt=0.0, description="Bulk filament density (kg/m^3).")

    @model_validator(mode="after")
    def _validate_thermodynamic_stability(self) -> OrthotropicMaterial:
        """Ensure the 3D orthotropic compliance/stiffness matrix is positive definite."""
        nu21 = self.nu12 * (self.e2 / self.e1)
        nu32 = self.nu23 * (self.e3 / self.e2)
        nu31 = self.nu13 * (self.e3 / self.e1)

        if 1.0 - self.nu12 * nu21 <= 0.0:
            raise ValueError("Thermodynamic stability violated: 1 - nu12*nu21 must be > 0.")
        if 1.0 - self.nu23 * nu32 <= 0.0:
            raise ValueError("Thermodynamic stability violated: 1 - nu23*nu32 must be > 0.")
        if 1.0 - self.nu13 * nu31 <= 0.0:
            raise ValueError("Thermodynamic stability violated: 1 - nu13*nu31 must be > 0.")

        det_term = (
            1.0
            - self.nu12 * nu21
            - self.nu23 * nu32
            - self.nu13 * nu31
            - 2.0 * nu21 * nu32 * self.nu13
        )
        if det_term <= 0.0:
            raise ValueError(
                f"Orthotropic compliance matrix is not positive definite (det_term={det_term:.6e})."
            )
        return self

    @classmethod
    def song2017_pla(cls) -> OrthotropicMaterial:
        """Return baseline unidirectional FDM PLA card from Song et al. (2017).

        Reference: Song et al., Materials & Design 123 (2017), pp. 154-164.
        """
        return cls(
            name="Song2017_Unidirectional_PLA",
            e1=2.89e9,
            e2=1.46e9,
            e3=1.46e9,
            nu12=0.35,
            nu23=0.35,
            nu13=0.35,
            g12=0.817e9,
            g23=0.540e9,
            g13=0.817e9,
            density=1240.0,
        )


class StaticPointLoad(BaseModel):
    """Concentrated static force vector applied at a 3D coordinate.

    Coordinates and patch radius are in meters (m); force vector is in newtons (N).
    """

    model_config = ConfigDict(frozen=True)

    position: Vector3 = Field(description="Target load application point (x, y, z) in meters.")
    force: Vector3 = Field(description="Applied force vector (Fx, Fy, Fz) in newtons.")
    patch_radius: float = Field(
        default=0.0,
        ge=0.0,
        description="Optional distribution radius (m) to regularize point-load singularity.",
    )

    @model_validator(mode="after")
    def _validate_nonzero_force(self) -> StaticPointLoad:
        mag = math.sqrt(self.force[0] ** 2 + self.force[1] ** 2 + self.force[2] ** 2)
        if mag <= 0.0:
            raise ValueError("StaticPointLoad force vector magnitude must be strictly > 0.")
        return self


class ImmovableCylinderBC(BaseModel):
    """Fixed Dirichlet boundary condition (u = 0) on a cylindrical surface shell.

    Matches all active mesh nodes whose radial distance to the cylinder axis lies within
    `[radius - radial_tolerance, radius + radial_tolerance]` and whose axial projection
    along `axis_direction` from `axis_origin` lies within `[axial_min, axial_max]`.
    """

    model_config = ConfigDict(frozen=True)

    axis_origin: Vector3 = Field(description="Origin point on the cylinder axis (m).")
    axis_direction: Vector3 = Field(description="Direction vector of the cylinder axis.")
    radius: float = Field(gt=0.0, description="Cylinder surface radius (m).")
    axial_min: float = Field(description="Minimum axial coordinate along unit axis (m).")
    axial_max: float = Field(description="Maximum axial coordinate along unit axis (m).")
    radial_tolerance: float = Field(
        gt=0.0,
        description="Radial band half-width around `radius` for node capture (m).",
    )
    fix_x: bool = Field(default=True, description="Clamp X displacement DOF.")
    fix_y: bool = Field(default=True, description="Clamp Y displacement DOF.")
    fix_z: bool = Field(default=True, description="Clamp Z displacement DOF.")

    @model_validator(mode="after")
    def _validate_geometry(self) -> ImmovableCylinderBC:
        norm = math.sqrt(
            self.axis_direction[0] ** 2 + self.axis_direction[1] ** 2 + self.axis_direction[2] ** 2
        )
        if norm <= 0.0:
            raise ValueError("ImmovableCylinderBC axis_direction must be a non-zero vector.")
        if self.axial_max <= self.axial_min:
            raise ValueError("ImmovableCylinderBC axial_max must be strictly greater than min.")
        if not (self.fix_x or self.fix_y or self.fix_z):
            raise ValueError("ImmovableCylinderBC must constrain at least one DOF.")
        return self


class SurfaceShockLoad(BaseModel):
    """Transient dynamic shock load applied over an axis-aligned surface region.

    Used by the explicit Central-Difference wave propagation solver (Phase 4).
    """

    model_config = ConfigDict(frozen=True)

    box_min: Vector3 = Field(description="Minimum corner (x, y, z) of surface selector box (m).")
    box_max: Vector3 = Field(description="Maximum corner (x, y, z) of surface selector box (m).")
    peak_force: Vector3 = Field(description="Peak total force vector (Fx, Fy, Fz) in newtons.")
    waveform: ShockWaveform = Field(default=ShockWaveform.HALF_SINE)
    start_time: float = Field(default=0.0, ge=0.0, description="Pulse onset time (s).")
    duration: float = Field(gt=0.0, description="Pulse duration (s).")

    @model_validator(mode="after")
    def _validate_box_and_force(self) -> SurfaceShockLoad:
        for axis, (lo, hi) in enumerate(zip(self.box_min, self.box_max, strict=True)):
            if hi < lo:
                raise ValueError(f"SurfaceShockLoad box_max[{axis}] must be >= box_min[{axis}].")
        mag = math.sqrt(self.peak_force[0] ** 2 + self.peak_force[1] ** 2 + self.peak_force[2] ** 2)
        if mag <= 0.0:
            raise ValueError("SurfaceShockLoad peak_force magnitude must be strictly > 0.")
        return self


class SolverConfig(BaseModel):
    """Numerical configuration for matrix-free JAX static and dynamic solvers."""

    model_config = ConfigDict(frozen=True)

    precision: Literal["float32", "float64"] = Field(
        default="float64",
        description="Floating-point precision (float64 required for validation gates).",
    )
    pcg_tol: float = Field(
        default=1e-10, gt=0.0, description="Relative residual tolerance for PCG."
    )
    pcg_max_iter: int = Field(default=10_000, gt=0, description="Maximum PCG iterations.")
    cfl_safety: float = Field(
        default=0.5,
        gt=0.0,
        lt=1.0,
        description="Safety multiplier on CFL critical timestep for explicit dynamics.",
    )
    rayleigh_alpha: float = Field(
        default=0.0, ge=0.0, description="Mass-proportional Rayleigh damping."
    )
    rayleigh_beta: float = Field(
        default=0.0, ge=0.0, description="Stiffness-proportional Rayleigh damping."
    )
    seed: int = Field(default=42, ge=0, description="Deterministic PRNG seed.")
