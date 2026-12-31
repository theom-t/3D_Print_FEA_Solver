# 3D_Print_FEA_Solver

A GPU-accelerated, matrix-free Finite Element Analysis (FEA) solver built in **Python & JAX** for **anisotropic 3D-printed parts directly from slicer G-code** (prioritizing **Bambu Studio**).

## Key Capabilities (Phased Roadmap)
- **Direct Bambu Studio G-code Ingestion:** Parses `G0`/`G1`/`G2`/`G3` (Arc Fitting), `M83` extrusion, and feature metadata into a raster-aware 3D `Hex8` voxel mesh with exact per-element local filament orientation frames.
- **3D Orthotropic Mechanics:** Captures directional filament stiffness ($E_1$), transverse bead weld stiffness ($E_2$), and weak layer-by-layer build stiffness ($E_3$), plus anisotropic failure indices (Tsai-Wu / Max-Stress) and post-yield plasticity (Phase 6).
- **Boundary Conditions & Loads:**
  - **Static Point Loads** (exact force conservation with optional patch radius)
  - **Surface Shock Loads** (true transient dynamic wave propagation via explicit Central-Difference in JAX)
  - **Immovable Cylinder Surfaces** (fixed Dirichlet constraints on holes, pins, and bosses)
- **RTX 5090 GPU Scaling:** Matrix-free JAX kernels designed for 32 GB VRAM on Linux CUDA with seamless CPU fallback for laptop development and CI.

## Quickstart

### Local CPU Development (Windows / Linux)
```bash
uv sync --python-preference only-system --extra dev
uv run python scripts/check_phase_gate.py --phase 0
```

### Linux RTX 5090 GPU Setup (SSH Machine)
```bash
bash scripts/setup_linux_gpu.sh
uv run python -c "import jax; print(jax.devices())"
```

## Governance & Documentation
- [SPECIFICATION.md](SPECIFICATION.md) — Functional/non-functional requirements, physics equations, and hard phase-gate criteria.
- [AGENT.md](AGENT.md) — Engineering workflow, phase-gate enforcement rules, and `log.log` policy.
- [coding_standards.md](coding_standards.md) — Style, typing, testing, units, and JAX kernel standards.
- [log.log](log.log) — Append-only chronological engineering decision and validation log.
- [benchmarks/README.md](benchmarks/README.md) — Physical dog-bone validation benchmarks (Song 2017 & AbouelNour 2024).
