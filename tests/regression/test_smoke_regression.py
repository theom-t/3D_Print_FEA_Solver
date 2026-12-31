"""Golden regression tests locking baseline deterministic wave speeds and JAX x64."""

from __future__ import annotations

import numpy as np
import pytest

from print_fea.config import OrthotropicMaterial


@pytest.mark.regression
def test_song2017_pla_wave_speed_regression() -> None:
    """Lock expected longitudinal and build-direction elastic wave speeds (m/s)."""
    mat = OrthotropicMaterial.song2017_pla()
    c1 = float(np.sqrt(mat.e1 / mat.density))
    c3 = float(np.sqrt(mat.e3 / mat.density))

    assert c1 == pytest.approx(1526.6450672275867, rel=1e-12)
    assert c3 == pytest.approx(1085.0895607454297, rel=1e-12)
    assert c1 > c3


@pytest.mark.regression
@pytest.mark.jax
def test_jax_float64_precision_and_jit_smoke() -> None:
    """Verify JAX executes JIT-compiled float64 operations deterministically."""
    import jax
    import jax.numpy as jnp

    @jax.jit
    def compute_wave_speed(modulus_pa: jax.Array, density_kg_m3: jax.Array) -> jax.Array:
        return jnp.sqrt(modulus_pa / density_kg_m3)

    mat = OrthotropicMaterial.song2017_pla()
    c1 = compute_wave_speed(jnp.array(mat.e1, dtype=jnp.float64), jnp.array(mat.density))
    c3 = compute_wave_speed(jnp.array(mat.e3, dtype=jnp.float64), jnp.array(mat.density))

    assert c1.dtype == jnp.float64
    assert float(c1) == pytest.approx(1526.6450672275867, rel=1e-12)
    assert float(c3) == pytest.approx(1085.0895607454297, rel=1e-12)
    assert float(c1) > float(c3)
