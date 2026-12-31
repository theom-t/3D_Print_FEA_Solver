"""End-to-end Phase 2 static FEA visual demo on Bambu Studio data/test.gcode.3mf.

Clamps the cylindrical through-hole around X ≈ 140 mm with ImmovableCylinderBC,
applies a -50 N vertical StaticPointLoad at the opposite end, solves with the
matrix-free orthotropic Hex8 PCG solver, and renders displacement & Tsai-Wu maps.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from print_fea.bcs import (
    build_static_point_load_vector,
    build_topology,
    select_immovable_cylinder_dofs,
)
from print_fea.config import (
    ImmovableCylinderBC,
    OrthotropicMaterial,
    SolverConfig,
    StaticPointLoad,
)
from print_fea.gcode import parse_gcode, voxelize_toolpath
from print_fea.materials import OrthotropicStrength, compute_failure_metrics
from print_fea.solver import solve_static


def run_demo(gcode_path: Path, out_png: Path, *, voxel_mm: float = 0.8) -> None:
    """Run static orthotropic FEA on a G-code part and save a 2-panel visualization."""
    tp = parse_gcode(gcode_path)
    mesh = voxelize_toolpath(tp, voxel_size_xy_m=voxel_mm * 1e-3, voxel_size_z_m=voxel_mm * 1e-3)
    topo = build_topology(mesh, min_rho=0.05)

    # Clamp the cylindrical through-hole (axis along Y at X=140.5 mm, Z=7.5 mm, R=2.5 mm)
    bmin = tp.bbox_min_m
    bmax = tp.bbox_max_m
    hole_x = 140.5e-3
    hole_z = 7.5e-3
    bc_cyl = ImmovableCylinderBC(
        axis_origin=(hole_x, bmin[1], hole_z),
        axis_direction=(0.0, 1.0, 0.0),
        radius=2.6e-3,
        axial_min=-2e-3,
        axial_max=(bmax[1] - bmin[1]) + 2e-3,
        radial_tolerance=1.4 * voxel_mm * 1e-3,
    )
    fixed = select_immovable_cylinder_dofs(topo, bc_cyl)
    n_clamped = int(np.count_nonzero(np.any(fixed, axis=1)))

    # Apply a -50 N vertical StaticPointLoad at the far-left top corner (X ≈ bmin[0] + 2 mm)
    load = StaticPointLoad(
        position=(bmin[0] + 2.0e-3, 0.5 * (bmin[1] + bmax[1]), bmax[2]),
        force=(0.0, 0.0, -50.0),
        patch_radius=2.0e-3,
    )
    f_vec = build_static_point_load_vector(topo, load)

    mat = OrthotropicMaterial.song2017_pla()
    strength = OrthotropicStrength.song2017_pla_strength()
    cfg = SolverConfig(precision="float64", pcg_tol=1e-9, pcg_max_iter=15_000)
    res = solve_static(topo, mat, fixed, f_vec, cfg)
    fail = compute_failure_metrics(res.stress_local, strength)

    u_mag_mm = np.linalg.norm(res.u_nodal, axis=1) * 1e3
    elem_u_mm = np.mean(u_mag_mm[topo.elem_nodes], axis=1)

    print("=== Phase 2 End-to-End Static FEA Demo on test.gcode.3mf ===")
    print(f"  Backend              : {res.backend_used}")
    print(f"  Active Hex8 elements : {topo.n_elems:,} ({topo.n_dofs:,} DOFs)")
    print(f"  Clamped cylinder nds : {n_clamped}")
    print(f"  PCG iterations       : {res.pcg_iterations} (rel_res = {res.relative_residual:.2e})")
    print(f"  Force balance error  : {res.force_balance_error:.2e}")
    print(f"  Max displacement     : {float(np.max(u_mag_mm)):.4f} mm")
    print(f"  Min Tsai-Wu SF       : {float(np.min(fail.tsai_wu_safety_factor)):.3f}")
    print(f"  Max Interlayer Z idx : {float(np.max(fail.interlayer_z_index)):.3f}")

    # Project element fields back to 3D grid for mid-Y XZ cross-section plotting
    nx, ny, nz = mesh.grid_shape
    u_grid = np.full((nx, ny, nz), np.nan, dtype=np.float64)
    tw_grid = np.full((nx, ny, nz), np.nan, dtype=np.float64)
    ii, jj, kk = topo.elem_ijk[:, 0], topo.elem_ijk[:, 1], topo.elem_ijk[:, 2]
    u_grid[ii, jj, kk] = elem_u_mm
    tw_grid[ii, jj, kk] = np.clip(fail.tsai_wu_index, 0.0, 2.0)

    mid_j = ny // 2
    ox_mm, _, oz_mm = (v * 1e3 for v in mesh.origin_m)
    dx_mm, _, dz_mm = (v * 1e3 for v in mesh.voxel_size_m)
    extent_xz = [ox_mm, ox_mm + nx * dx_mm, oz_mm, oz_mm + nz * dz_mm]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2), dpi=160)
    fig.suptitle(
        f"Phase 2 Orthotropic Static FEA — {gcode_path.name} "
        f"(Fixed Cylinder Hole + -50 N Point Load, Balance Err={res.force_balance_error:.1e})",
        fontsize=11.5,
        fontweight="bold",
    )

    im1 = ax1.imshow(
        u_grid[:, mid_j, :].T,
        origin="lower",
        extent=extent_xz,
        cmap="turbo",
        aspect="auto",
        interpolation="nearest",
    )
    cbar1 = fig.colorbar(im1, ax=ax1, shrink=0.85)
    cbar1.set_label("Displacement Magnitude |u| (mm)")
    ax1.set_title(f"XZ Slice Displacement (Max |u| = {float(np.max(u_mag_mm)):.3f} mm)")
    ax1.set_xlabel("X (mm)")
    ax1.set_ylabel("Z Build Axis (mm)")
    ax1.set_facecolor("#181818")

    im2 = ax2.imshow(
        tw_grid[:, mid_j, :].T,
        origin="lower",
        extent=extent_xz,
        cmap="inferno",
        vmin=0.0,
        vmax=max(0.5, float(np.nanpercentile(tw_grid, 99.5))),
        aspect="auto",
        interpolation="nearest",
    )
    cbar2 = fig.colorbar(im2, ax=ax2, shrink=0.85)
    cbar2.set_label("Tsai-Wu Failure Index (>= 1.0 = Failure)")
    min_sf = float(np.min(fail.tsai_wu_safety_factor))
    ax2.set_title(f"XZ Slice Anisotropic Tsai-Wu Index (Min SF = {min_sf:.2f})")
    ax2.set_xlabel("X (mm)")
    ax2.set_ylabel("Z Build Axis (mm)")
    ax2.set_facecolor("#181818")

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_png, dpi=160)
    plt.close(fig)
    print(f"Saved static FEA demo plot to: {out_png}")


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    parser = argparse.ArgumentParser(description="Run Phase 2 static FEA demo on a G-code file.")
    parser.add_argument("gcode", type=Path, help="Path to .gcode or .gcode.3mf file.")
    parser.add_argument("--out", type=Path, default=Path("phase2_static_demo.png"))
    parser.add_argument("--voxel-mm", type=float, default=0.8)
    args = parser.parse_args(argv)
    run_demo(args.gcode, args.out, voxel_mm=args.voxel_mm)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
