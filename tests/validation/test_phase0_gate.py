"""Phase 0 validation gate tests verifying governance, schema integrity, and JAX runtime."""

from __future__ import annotations

from pathlib import Path

import pytest

from print_fea import __version__

REPO_ROOT = Path(__file__).resolve().parent.parent.parent


@pytest.mark.validation
@pytest.mark.phase0
def test_phase0_governance_documents_exist() -> None:
    """Verify all mandatory specification, agent, standard, and log files are present."""
    required = [
        "SPECIFICATION.md",
        "AGENT.md",
        "coding_standards.md",
        "log.log",
        "pyproject.toml",
        "benchmarks/README.md",
        "scripts/check_phase_gate.py",
        "scripts/setup_linux_gpu.sh",
    ]
    for rel_path in required:
        path = REPO_ROOT / rel_path
        assert path.is_file(), f"Missing required Phase 0 file: {rel_path}"
        assert path.stat().st_size > 0, f"Required Phase 0 file is empty: {rel_path}"


@pytest.mark.validation
@pytest.mark.phase0
def test_phase0_package_version() -> None:
    """Verify print_fea imports cleanly with expected version."""
    assert __version__ == "0.1.0"


@pytest.mark.validation
@pytest.mark.phase0
@pytest.mark.jax
def test_phase0_jax_runtime() -> None:
    """Verify JAX reports at least one compute device and float64 is active."""
    import jax

    devices = jax.devices()
    assert len(devices) >= 1
    assert jax.config.jax_enable_x64 is True
