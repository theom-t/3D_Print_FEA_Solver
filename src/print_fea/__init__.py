"""3D_Print_FEA_Solver: JAX GPU-accelerated orthotropic FEA from slicer G-code."""

from __future__ import annotations

from print_fea.config import (
    ImmovableCylinderBC,
    OrthotropicMaterial,
    ShockWaveform,
    SolverConfig,
    StaticPointLoad,
    SurfaceShockLoad,
)

__version__ = "0.1.0"

__all__ = [
    "ImmovableCylinderBC",
    "OrthotropicMaterial",
    "ShockWaveform",
    "SolverConfig",
    "StaticPointLoad",
    "SurfaceShockLoad",
    "__version__",
]
