"""Automated Phase-Gate validator for 3D_Print_FEA_Solver.

Enforces the hard progression barriers defined in SPECIFICATION.md and AGENT.md.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

REQUIRED_GOVERNANCE_FILES = (
    "SPECIFICATION.md",
    "AGENT.md",
    "coding_standards.md",
    "log.log",
    "pyproject.toml",
    "README.md",
    "benchmarks/README.md",
)


def _jax_runtime_available() -> bool:
    """Return True if JAX and jaxlib native extensions can be imported on this host."""
    try:
        import jax  # noqa: F401

        return True
    except ImportError:
        return False


def _run_step(label: str, cmd: list[str]) -> bool:
    """Execute a subprocess gate step and print a concise pass/fail banner."""
    print(f"\n[GATE] Running: {label}")
    print(f"       Command: {' '.join(cmd)}")
    result = subprocess.run(cmd, cwd=REPO_ROOT, check=False)
    if result.returncode != 0:
        print(f"[FAIL] {label} exited with code {result.returncode}")
        return False
    print(f"[PASS] {label}")
    return True


def _check_governance_files() -> bool:
    """Verify all mandatory project governance files exist and are non-empty."""
    missing: list[str] = []
    for rel_path in REQUIRED_GOVERNANCE_FILES:
        full_path = REPO_ROOT / rel_path
        if not full_path.is_file() or full_path.stat().st_size == 0:
            missing.append(rel_path)
    if missing:
        print(f"[FAIL] Missing or empty governance files: {', '.join(missing)}")
        return False
    print(f"[PASS] All {len(REQUIRED_GOVERNANCE_FILES)} governance files verified.")
    return True


def run_phase_gate(phase: int, include_gpu: bool = False, require_jax: bool = False) -> int:
    """Run all automated checks required to pass a given development phase."""
    print("============================================================")
    print(f" 3D_Print_FEA_Solver — Phase {phase} Validation Gate")
    print("============================================================")

    if not _check_governance_files():
        return 1

    has_jax = _jax_runtime_available()
    jax_mandatory = require_jax or include_gpu or phase >= 2
    if jax_mandatory and not has_jax:
        print(
            f"[BLOCKED] Phase {phase} requires a working JAX runtime "
            "(run on the Linux RTX 5090 host)."
        )
        return 1
    if not has_jax:
        print(
            "[INFO] JAX runtime unavailable on this host (e.g., Windows WDAC blocks jaxlib). "
            "Running non-JAX checks locally; run on Linux RTX 5090 for full JAX sign-off."
        )

    py = sys.executable
    steps: list[tuple[str, list[str]]] = [
        ("Ruff Lint", [py, "-m", "ruff", "check", "src", "tests", "scripts"]),
        ("Ruff Format", [py, "-m", "ruff", "format", "--check", "src", "tests", "scripts"]),
        ("Mypy Strict Type Check", [py, "-m", "mypy", "src", "tests", "scripts"]),
    ]

    if include_gpu:
        all_marker_expr = "unit or regression or validation"
        phase_marker_expr = f"phase{phase}"
    elif has_jax:
        all_marker_expr = "not gpu"
        phase_marker_expr = f"phase{phase} and not gpu"
    else:
        all_marker_expr = "not gpu and not jax"
        phase_marker_expr = f"phase{phase} and not gpu and not jax"

    steps.append(
        (
            "Full Unit & Regression Suite (Coverage >= 85%)",
            [
                py,
                "-m",
                "pytest",
                "-m",
                all_marker_expr,
                "--cov=print_fea",
                "--cov-fail-under=85",
                "--cov-report=term-missing",
            ],
        )
    )
    steps.append(
        (
            f"Phase {phase} Gate Tests",
            [py, "-m", "pytest", "-m", phase_marker_expr],
        )
    )

    for label, cmd in steps:
        if not _run_step(label, cmd):
            print(f"\n[BLOCKED] Phase {phase} gate FAILED at '{label}'. Do NOT advance phases.")
            return 1

    print(f"\n[UNLOCKED] Phase {phase} gate PASSED 100%.")
    return 0


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for phase-gate verification."""
    parser = argparse.ArgumentParser(description="Run 3D_Print_FEA_Solver phase-gate checks.")
    parser.add_argument(
        "--phase",
        type=int,
        required=True,
        choices=range(0, 7),
        help="Phase number (0-6) to validate.",
    )
    parser.add_argument(
        "--gpu",
        action="store_true",
        help="Include @pytest.mark.gpu tests (use on Linux RTX 5090).",
    )
    parser.add_argument(
        "--require-jax",
        action="store_true",
        help="Fail immediately if JAX runtime is unavailable (always enforced for Phase 2+).",
    )
    args = parser.parse_args(argv)
    return run_phase_gate(phase=args.phase, include_gpu=args.gpu, require_jax=args.require_jax)


if __name__ == "__main__":
    raise SystemExit(main())
