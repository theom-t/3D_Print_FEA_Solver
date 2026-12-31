# AGENT.md — Local Engineering & Validation Rules

This document governs all AI agents and human contributors working inside `3D_Print_FEA_Solver`.

---

## 1. Non-Negotiable Phase-Gate Discipline

- **Barriers Are Hard Stops:** Every development phase (Phases 0–6 in `SPECIFICATION.md`) has quantitative validation metrics enforced by `scripts/check_phase_gate.py --phase <N>`.
- **Never Sidestep Validation:** You MUST NOT advance to Phase $N+1$, weaken a numerical tolerance, skip a failing test, or mock away a physics check without explicit written approval from the repository owner.
- **Fundamental Physics First:** Always verify exact analytical solutions (patch tests, cantilever, Lamé cylinder, elastic wave speed) before claiming experimental agreement on 3D-printed benchmarks.
- **Zero-Curve-Fit Validation Rule:** Validation gates must NEVER be satisfied by iterating or tuning solver/material fudge factors to fit the validation samples. Analytical gates have zero tunable parameters; physical dog-bone benchmarks (Phase 3) must be evaluated as blind out-of-sample forward predictions using published intrinsic constants.

---

## 2. Mandatory `log.log` Maintenance

- `log.log` is an **append-only** chronological engineering ledger.
- Every architectural decision, schema/API change, solver formulation update, benchmark acquisition, or phase-gate verification run MUST append a structured entry to `log.log`:
  ```text
  [YYYY-MM-DDTHH:MM:SSZ] [PHASE-N] [DECISION|CHANGE|VALIDATION|BENCHMARK] Short title — concise rationale, files affected, and measured metrics.
  ```
- Never delete or rewrite historical entries in `log.log`.

---

## 3. Continuous Testing & Regression Discipline

- Every new module or bug fix requires:
  1. **Unit tests** under `tests/unit/` testing happy paths, edge cases, and physical invariants (e.g., stiffness symmetry, positive-definiteness, force conservation).
  2. **Regression tests** under `tests/regression/` locking golden numerical outputs so future optimizations cannot silently introduce numerical drift.
  3. **Validation tests** under `tests/validation/` tied to analytical or physical benchmark tolerances.
- Maintain `>= 85%` line coverage across `src/print_fea/`.
- Always run before committing:
  ```bash
  uv run ruff check src tests scripts
  uv run ruff format --check src tests scripts
  uv run mypy src tests scripts
  uv run pytest -m "not gpu" --cov=print_fea
  ```

---

## 4. Coding Standards & JAX Rules

- Follow `coding_standards.md` strictly (Python 3.11+, Ruff 100-char line limit, strict Mypy, Google-style docstrings, `pathlib.Path`, explicit `utf-8`).
- **JAX Precision:** Enable `jax.config.update("jax_enable_x64", True)` in all validation/regression tests and analytical checks.
- **Pure Kernels:** Keep `jax.jit` and `jax.vmap` physics kernels pure functions (no Python side-effects, no dynamic host-device transfers inside solver iterations).
- **Memory Discipline:** Never assemble a dense or global sparse stiffness matrix $\mathbf{K}$ in the production solver path; use matrix-free element-level gather/scatter matvecs to preserve RTX 5090 32 GB VRAM capacity.

---

## 5. Dual-Environment Workflow (Windows Laptop ↔ Linux RTX 5090)

- **Windows Laptop (Local Dev):** Develop code, run `ruff`, `mypy`, and non-JAX unit/regression/G-code tests (`pydantic`/`numpy`/`scipy`; note Windows Application Control blocks unsigned `jaxlib` `.pyd` binaries locally), update `SPECIFICATION.md` and `log.log`, and push to `origin/main`.
- **Linux RTX 5090 (SSH GPU Machine):** Pull `origin/main`, run `bash scripts/setup_linux_gpu.sh` on first setup, and execute all `@pytest.mark.jax` and `@pytest.mark.gpu` solver validation gates (mandatory for Phase 2+).
- Never commit large raw `.gcode` benchmark downloads or `.vtu` result files directly to Git; commit reproducible fetch scripts and SHA-256 manifests under `benchmarks/`.
