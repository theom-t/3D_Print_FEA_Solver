"""Anisotropic 3D failure criteria (Tsai-Wu, Max-Stress, and Interlayer Z-Tension).

All directional strengths are in Pascals (Pa) in the local filament frame:
- Axis 1: along filament raster
- Axis 2: transverse in-plane weld
- Axis 3: build / interlayer Z-bond
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field


class OrthotropicStrength(BaseModel):
    """Directional tensile, compressive, and shear strengths in local filament frame (Pa)."""

    model_config = ConfigDict(frozen=True)

    name: str = Field(min_length=1)
    s1_t: float = Field(gt=0.0, description="Axis 1 tensile strength (Pa).")
    s1_c: float = Field(gt=0.0, description="Axis 1 compressive strength magnitude (Pa).")
    s2_t: float = Field(gt=0.0, description="Axis 2 tensile strength (Pa).")
    s2_c: float = Field(gt=0.0, description="Axis 2 compressive strength magnitude (Pa).")
    s3_t: float = Field(gt=0.0, description="Axis 3 (interlayer Z) tensile strength (Pa).")
    s3_c: float = Field(gt=0.0, description="Axis 3 compressive strength magnitude (Pa).")
    s12: float = Field(gt=0.0, description="In-plane 1-2 shear strength (Pa).")
    s23: float = Field(gt=0.0, description="Interlaminar 2-3 shear strength (Pa).")
    s13: float = Field(gt=0.0, description="Interlaminar 1-3 shear strength (Pa).")

    @classmethod
    def song2017_pla_strength(cls) -> OrthotropicStrength:
        """Baseline directional strengths for unidirectional FDM PLA (Song et al. 2017)."""
        return cls(
            name="Song2017_Unidirectional_PLA_Strength",
            s1_t=54.0e6,
            s1_c=72.0e6,
            s2_t=36.0e6,
            s2_c=60.0e6,
            s3_t=28.0e6,
            s3_c=60.0e6,
            s12=26.0e6,
            s23=20.0e6,
            s13=20.0e6,
        )


@dataclass(frozen=True)
class FailureResult:
    """Element-wise anisotropic failure indices and Tsai-Wu safety factors."""

    tsai_wu_index: NDArray[np.float64]  # >= 1.0 predicts failure initiation
    tsai_wu_safety_factor: NDArray[np.float64]  # < 1.0 predicts failure initiation
    max_stress_index: NDArray[np.float64]  # >= 1.0 predicts failure
    interlayer_z_index: NDArray[np.float64]  # max(sig_33, 0) / s3_t


def compute_failure_metrics(
    stress_local: NDArray[np.float64],
    strength: OrthotropicStrength,
) -> FailureResult:
    """Evaluate 3D Tsai-Wu, Max-Stress, and Interlayer Z-Tension failure indices.

    Args:
        stress_local: Local filament-frame Voigt stresses of shape (N, 6) in Pa:
            [sig_11, sig_22, sig_33, tau_23, tau_13, tau_12].
        strength: Directional orthotropic strength limits in Pa.

    Returns:
        FailureResult containing element-wise failure indices and safety factors.
    """
    sig = np.asarray(stress_local, dtype=np.float64)
    s1, s2, s3 = sig[:, 0], sig[:, 1], sig[:, 2]
    t23, t13, t12 = sig[:, 3], sig[:, 4], sig[:, 5]

    # Tsai-Wu linear coefficients F_i
    f1 = 1.0 / strength.s1_t - 1.0 / strength.s1_c
    f2 = 1.0 / strength.s2_t - 1.0 / strength.s2_c
    f3 = 1.0 / strength.s3_t - 1.0 / strength.s3_c

    # Tsai-Wu quadratic coefficients F_ii
    f11 = 1.0 / (strength.s1_t * strength.s1_c)
    f22 = 1.0 / (strength.s2_t * strength.s2_c)
    f33 = 1.0 / (strength.s3_t * strength.s3_c)
    f44 = 1.0 / (strength.s23**2)
    f55 = 1.0 / (strength.s13**2)
    f66 = 1.0 / (strength.s12**2)

    # Standard Tsai-Hahn interaction terms F_ij = -0.5 * sqrt(F_ii * F_jj)
    f12 = -0.5 * np.sqrt(f11 * f22)
    f23 = -0.5 * np.sqrt(f22 * f33)
    f13 = -0.5 * np.sqrt(f11 * f33)

    # Quadratic (a) and linear (b) terms in load multiplier SF: a*SF^2 + b*SF - 1 = 0
    a = (
        f11 * s1 * s1
        + f22 * s2 * s2
        + f33 * s3 * s3
        + f44 * t23 * t23
        + f55 * t13 * t13
        + f66 * t12 * t12
        + 2.0 * (f12 * s1 * s2 + f23 * s2 * s3 + f13 * s1 * s3)
    )
    b = f1 * s1 + f2 * s2 + f3 * s3
    tw_index = a + b

    # Solve a*SF^2 + b*SF - 1 = 0 for positive root SF
    sf = np.full_like(a, np.inf)
    pos_a = a > 1e-30
    disc = np.maximum(b[pos_a] * b[pos_a] + 4.0 * a[pos_a], 0.0)
    sf[pos_a] = (-b[pos_a] + np.sqrt(disc)) / (2.0 * a[pos_a])

    # Degenerate linear-only case (a == 0, b > 0)
    lin_only = (~pos_a) & (b > 1e-30)
    sf[lin_only] = 1.0 / b[lin_only]

    # Max-Stress directional ratios
    r1 = np.where(s1 >= 0.0, s1 / strength.s1_t, -s1 / strength.s1_c)
    r2 = np.where(s2 >= 0.0, s2 / strength.s2_t, -s2 / strength.s2_c)
    r3 = np.where(s3 >= 0.0, s3 / strength.s3_t, -s3 / strength.s3_c)
    r23 = np.abs(t23) / strength.s23
    r13 = np.abs(t13) / strength.s13
    r12 = np.abs(t12) / strength.s12
    max_stress = np.maximum.reduce([r1, r2, r3, r23, r13, r12])
    interlayer_z = np.maximum(s3, 0.0) / strength.s3_t

    return FailureResult(
        tsai_wu_index=tw_index,
        tsai_wu_safety_factor=sf,
        max_stress_index=max_stress,
        interlayer_z_index=interlayer_z,
    )
