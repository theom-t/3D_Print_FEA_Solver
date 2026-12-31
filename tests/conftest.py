"""Shared pytest fixtures and JAX deterministic float64 configuration."""

from __future__ import annotations

import pytest

from print_fea.config import OrthotropicMaterial

try:
    import jax

    jax.config.update("jax_enable_x64", True)  # type: ignore[no-untyped-call]
    JAX_AVAILABLE = True
except ImportError:
    JAX_AVAILABLE = False


@pytest.fixture(scope="session")
def song2017_pla() -> OrthotropicMaterial:
    """Return the Song et al. (2017) unidirectional FDM PLA orthotropic material card."""
    return OrthotropicMaterial.song2017_pla()
