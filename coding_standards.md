# Coding Standards & Best Practices (`3D_Print_FEA_Solver`)

All code, scripts, configurations, and tests in this repository must adhere to the standards below.

---

## 1. Python Style & Formatting (PEP 8)
- **Target Python Version:** Python 3.11+ (tested on Python 3.14 on Windows CPU and Python 3.11–3.14 on Linux CUDA 12/13; use `uv sync --python-preference only-system` on WDAC-managed Windows machines).
- **Formatting & Linting:** Enforced automatically with **Ruff** (`ruff check` and `ruff format`):
  - Max line length: `100` characters.
  - Double quotes for strings; trailing commas in multi-line collections.
  - Sorted imports (`I` rules: stdlib → third-party → local).
  - No unused imports, variables, or bare `except:` clauses.
- **Naming Conventions:**
  - `snake_case` for modules, functions, variables, and pytest fixtures.
  - `PascalCase` for classes, dataclasses, Pydantic models, and Enums.
  - `UPPER_SNAKE_CASE` for module-level constants.
- **Docstrings:** Google-style docstrings for all public modules, classes, and functions, including physical units (SI: `mm`, `N`, `MPa`, `s`, `tonne/mm^3` or consistent SI `m`, `N`, `Pa`, `s`, `kg/m^3` — explicitly documented per module).

---

## 2. Type Hints & Data Contracts
- **Strict Static Typing:** Every function signature (parameters and return types) and class attribute must include complete type annotations, checked via **mypy** (`disallow_untyped_defs = true`, `warn_return_any = true`).
- Use modern Python 3.10+ syntax (`from __future__ import annotations`, `list[str]`, `dict[str, Any]`, `X | None`).
- Use **Pydantic v2** (`BaseModel` with `frozen=True` where immutable) or frozen `dataclass` for all external configuration boundaries (material cards, load cases, boundary conditions, solver configs) and validate physical invariants (e.g., positive-definite orthotropic compliance matrix, positive radius/density).

---

## 3. Units Convention
- **Canonical Internal Units:** Strict SI (`m`, `kg`, `s`, `N`, `Pa`, `rad`) inside all solver kernels so dynamic wave speeds $c = \sqrt{E/\rho}$ and accelerations $\mathbf{a} = \mathbf{M}^{-1}\mathbf{F}$ have zero unit-conversion factors.
- **G-code & User I/O:** G-code coordinates are natively in millimeters (`mm`) and are explicitly converted to meters (`m`, factor `1e-3`) at the parser boundary. All public config fields document their units explicitly.

---

## 4. Testing (`pytest`)
- **Structure:**
  - `tests/unit/` — Fast, isolated unit tests (`@pytest.mark.unit`).
  - `tests/regression/` — Golden numerical lock tests (`@pytest.mark.regression`).
  - `tests/validation/` — Analytical & physical benchmark phase-gate tests (`@pytest.mark.validation`, `@pytest.mark.phaseN`).
  - GPU-only scale tests marked with `@pytest.mark.gpu`.
- **Coverage:** Maintain `>= 85%` line coverage across `src/print_fea/`.
- **Isolation:** Never depend on ambient CWD or external network calls inside unit tests; use `tmp_path` for temporary files.

---

## 5. Reproducibility, Determinism & JAX Discipline
- **Precision:** Explicitly configure `jax_enable_x64` when running validation or regression tests.
- **Pure Functional Kernels:** Functions decorated with `jax.jit` or `jax.vmap` must be side-effect-free and avoid implicit host-device synchronization (`float(x)`, `np.asarray(x)`) inside inner solver loops.
- **Determinism:** Pass explicit `jax.random.PRNGKey` seeds wherever stochastic sampling is used; sort dictionary keys/outputs deterministically in serialized reports.

---

## 6. Cross-Platform & Security Discipline (Windows + Linux)
- Always use `pathlib.Path` and explicit `encoding="utf-8"` for file I/O.
- Shell scripts for Linux (`scripts/*.sh`) must use `set -euo pipefail`.
- Never commit secrets, SSH keys, or personal credentials.
