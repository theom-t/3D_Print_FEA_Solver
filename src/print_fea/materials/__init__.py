"""Phase 2 & 6: 3D orthotropic elasticity, Tsai-Wu failure, and Hill plasticity."""

from __future__ import annotations

from print_fea.materials.failure import (
    FailureResult,
    OrthotropicStrength,
    compute_failure_metrics,
)
from print_fea.materials.orthotropic import (
    global_to_local_stress_z,
    local_compliance_matrix,
    local_stiffness_matrix,
    rotate_stiffness_z,
    strain_rotation_matrix_z,
    stress_rotation_matrix_z,
)

__all__ = [
    "FailureResult",
    "OrthotropicStrength",
    "compute_failure_metrics",
    "global_to_local_stress_z",
    "local_compliance_matrix",
    "local_stiffness_matrix",
    "rotate_stiffness_z",
    "strain_rotation_matrix_z",
    "stress_rotation_matrix_z",
]
