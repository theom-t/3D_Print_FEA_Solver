# 3D_Print_FEA_Solver — Specification Document

**Status:** Active (Phase 0 — Architecture & Governance Locked)  
**Last Updated:** 2026-12-31  
**Primary Compute Target:** NVIDIA RTX 5090 (32 GB VRAM, Linux CUDA via SSH)  
**Development Target:** Windows/Linux CPU fallback via JAX  
**Primary Slicer Target:** Bambu Studio (with modular compatibility for OrcaSlicer, PrusaSlicer, Cura)

---

## 1. Problem Statement & Objectives

Standard commercial and open-source FEA tools assume isotropic bulk solids and rely on unstructured tetrahedral meshing, which routinely fails or degrades on 3D-printed parts featuring complex infill patterns (gyroid, cubic, honeycomb, concentric) and pronounced layer-by-layer and raster-direction anisotropy.

**`3D_Print_FEA_Solver`** solves this by ingesting slicer **G-code** directly, constructing a raster-aware 3D structured hexahedral (`Hex8`) voxel mesh with per-element local material orientation frames, and executing **matrix-free GPU-accelerated FEA in JAX** for:
1. **Static Point Loads**
2. **True Transient Dynamic Wave Propagation under Surface Shock Loads**
3. **Immovable Cylindrical Surface Constraints** (fixed Dirichlet boundary conditions on bolt holes, pins, and bosses)

---

## 2. Functional Requirements

### FR-1: Slicer G-code Ingestion & Raster-Aware Meshing
- **FR-1.1:** Stream-parse **Bambu Studio** G-code files including `G0`/`G1` linear moves, `G2`/`G3` Arc Fitting moves (discretized into tangent linear segments within geometric tolerance), `M82`/`M83` extrusion modes, and Bambu Studio metadata comments (`; FEATURE:`, `; CHANGE_LAYER`, `; LAYER_HEIGHT:`, `; LINE_WIDTH:`).
- **FR-1.2:** Rasterize extruded bead geometry (using exact layer height $h$ and line width $w$) onto a structured 3D `Hex8` active-voxel grid.
- **FR-1.3:** Assign every active element:
  - Extrusion volume fraction $\rho \in (0, 1]$
  - Local material orientation angle $\theta_z = \operatorname{atan2}(t_y, t_x)$ along the extrusion tangent $\mathbf{t}$ in the $XY$ plane, with $\mathbf{e}_3 = \hat{\mathbf{z}}$ along the build direction and $\mathbf{e}_2 = \mathbf{e}_3 \times \mathbf{e}_1$.
  - Feature tag (outer wall, inner wall, sparse infill, solid infill, top/bottom surface).

### FR-2: Anisotropic (Orthotropic) Constitutive Modeling
- **FR-2.1:** Support full 9-constant 3D orthotropic linear elasticity $(E_1, E_2, E_3, \nu_{12}, \nu_{23}, \nu_{13}, G_{12}, G_{23}, G_{13})$ with strict thermodynamic positive-definiteness validation at config load time.
- **FR-2.2:** Rotate local stiffness $\mathbf{C}_{\text{local}}$ into global coordinates $\mathbf{C}_{\text{global}} = \mathbf{T}_\sigma^{-1} \mathbf{C}_{\text{local}} \mathbf{T}_\varepsilon$ per element based on $\theta_z$.
- **FR-2.3:** Compute element-level stresses $\boldsymbol{\sigma}$ in both global and local filament frames, plus anisotropic failure indices (**Tsai-Wu** and **Max-Stress** safety factors, highlighting interlayer $Z$-tensile delamination risk).
- **FR-2.4 (Phase 6):** Extend to post-yield anisotropic elasto-plasticity (Hill's yield criterion) and interlayer delamination damage.

### FR-3: Boundary Conditions & Load Cases
- **FR-3.1 (Static Point Load):** Apply a 3D force vector $\mathbf{F} = (F_x, F_y, F_z)$ at a target coordinate $(x, y, z)$, projected to the nearest active surface node or distributed over a configurable patch radius $r \ge 0$ with exact total force conservation $\sum_i \mathbf{f}_i = \mathbf{F}$.
- **FR-3.2 (Surface Shock Load — Transient Wave Propagation):** Select active surface faces/nodes via geometric region (axis-aligned box, planar half-space + outward normal filter, or cylindrical patch) and apply time-varying traction/force pulses $\mathbf{F}(t)$ (half-sine, triangular, rectangular step, or tabular waveform).
- **FR-3.3 (Immovable Cylinder Surface):** Select active nodes within a cylindrical shell defined by axis origin $\mathbf{p}_0$, unit axis direction $\hat{\mathbf{a}}$, radius $R$, axial interval $[h_0, h_1]$, and radial tolerance $\delta$, enforcing $\mathbf{u} = \mathbf{0}$ (or selective DOF constraints).

### FR-4: JAX GPU Solvers
- **FR-4.1 (Static Solver):** Matrix-free `Hex8` stiffness matvec $\mathbf{K}\mathbf{u}$ in JAX (`jax.jit` + `jax.vmap`) solved via Preconditioned Conjugate Gradient (Jacobi / Block-Jacobi PCG) without assembling a global sparse matrix.
- **FR-4.2 (Transient Dynamic Shock Solver):** Matrix-free explicit Central-Difference time integrator with lumped mass matrix $\mathbf{M}$, automatic CFL critical timestep estimation $\Delta t_{\text{crit}} = h_{\min} / c_{\max}$ with safety factor, and optional Rayleigh damping $\mathbf{C} = \alpha \mathbf{M} + \beta \mathbf{K}$.

### FR-5: Post-Processing & Export
- **FR-5.1:** Export 3D displacement, stress tensor, von Mises / Tsai-Wu safety factor, and local filament orientation fields to ParaView-compatible `.vtu` files.
- **FR-5.2:** Export time-history CSV/JSON probes for shock wave responses and force-displacement / stress-strain curves.

---

## 3. Non-Functional Requirements

- **NFR-1 (GPU Memory Scaling):** Matrix-free layout must scale to $\ge 5\text{M}$ active DOFs within the 32 GB VRAM budget of an NVIDIA RTX 5090.
- **NFR-2 (Numerical Precision & Determinism):** All validation and regression tests run in `float64` (`jax_enable_x64=True`) for machine-precision verification; production large-scale solves may use configurable `float32`/`float64`. All runs are deterministic with explicit seeds.
- **NFR-3 (Cross-Platform Portability):** Identical source code runs on Windows CPU (for laptop development and unit CI) and Linux CUDA 12/13 (on the RTX 5090 machine).
- **NFR-4 (Code Quality):** Strict adherence to `coding_standards.md` (PEP 8 via Ruff, strict Mypy, `>= 85%` pytest line coverage, Google-style docstrings).
- **NFR-5 (Auditability):** All architectural decisions, changes, and phase-gate outcomes are recorded chronologically in `log.log`.

---

## 4. Physical Validation Benchmarks

To prove the solver accurately captures real 3D-printed anisotropy from G-code:
1. **Song et al. (2017, *Materials & Design*, 123:154–164):** Commercial 1.75 mm PLA printed into fully dense unidirectional solid blocks and CNC-machined along $0^\circ$, $45^\circ$, $90^\circ$, and $Z$-build directions ($E_1 \approx 2.89\text{ GPa}$, $E_2 \approx 1.46\text{ GPa}$, $G_{12} \approx 0.82\text{ GPa}$, $\nu_{12} \approx 0.35$). Validates pure intrinsic orthotropic mechanics without perimeter artifacts.
2. **AbouelNour et al. (2024, Nature *Scientific Data*, DOI: `10.1038/s41597-024-03369-y`):** As-printed FFF PLA ASTM D638 dog-bone specimens with raw modified G-code files (baseline + embedded internal geometrical defects, Types A–Q) and universal testing machine stress-strain curves. Validates end-to-end G-code ingestion, voxelization, stress concentration, and effective stiffness.

---

## 5. Phase-Gate Validation Barriers (Hard Progression Rules)

No phase may begin until all quantitative gates of the previous phase pass via `scripts/check_phase_gate.py --phase <N>`:

| Phase | Gate Criteria (Hard Barriers) |
| :--- | :--- |
| **Phase 0** | `ruff check`, `ruff format --check`, `mypy`, `pytest` pass; git remote connected; governance docs present. |
| **Phase 1** | G-code volume conservation $< 2\%$; raster & `G2`/`G3` arc tangent angle error $< 0.5^\circ$; zero spurious disconnected voxels; coverage $\ge 85\%$. |
| **Phase 2** | Patch test $< 10^{-10}$ (fp64); 3D cantilever deflection $< 2\%$; Lamé immovable cylinder $< 3\%$; $45^\circ$ orthotropic rotation invariance $< 10^{-6}$; nodal force balance $< 10^{-8}$. |
| **Phase 3** | Song (2017) & AbouelNour (2024) effective modulus $E_{\text{eff}}$ error $< 10\%$ across $0^\circ, \pm 45^\circ, 90^\circ, Z$; anisotropy ratios within $< 10\%$; peak stress/failure location matches experimental fracture zone. |
| **Phase 4** | 1D/3D elastic wave speed & reflection timing $< 2\%$; half-sine shock peak dynamic load factor $< 3\%$; undamped total energy drift $< 1\%$ over 5,000 timesteps. |
| **Phase 5** | $\ge 5\text{M}$ DOFs solved on RTX 5090 within 32 GB VRAM; CPU vs GPU fp64 relative diff $< 10^{-7}$; valid `.vtu` export for complex Bambu Studio infills. |
| **Phase 6** | Post-yield Hill plasticity + interlayer delamination UTS error $< 10\%$ vs. Song (2017) & AbouelNour (2024); monotonic Newton-Raphson convergence. |
