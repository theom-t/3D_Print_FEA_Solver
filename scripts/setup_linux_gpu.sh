#!/usr/bin/env bash
set -euo pipefail

echo "=== 3D_Print_FEA_Solver: Linux RTX 5090 CUDA Setup ==="

if ! command -v uv >/dev/null 2>&1; then
    echo "ERROR: 'uv' is not installed. Install via: curl -LsSf https://astral.sh/uv/install.sh | sh" >&2
    exit 1
fi

uv sync --extra cuda --extra io --extra dev

echo "=== Verifying JAX CUDA Device Visibility ==="
uv run python -c "import jax; devs = jax.devices(); print('JAX version:', jax.__version__); print('Devices:', devs); assert any(d.platform == 'gpu' for d in devs), 'No GPU detected by JAX!'"

echo "=== Running Phase 0 Gate ==="
uv run python scripts/check_phase_gate.py --phase 0
