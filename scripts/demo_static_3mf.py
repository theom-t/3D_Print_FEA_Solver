"""End-to-end Phase 2 3D static FEA demo with multi-view plots, GPU telemetry, and VTU export.

Clamps the cylindrical through-hole around X ≈ 140.5 mm with ImmovableCylinderBC,
applies a -50 N vertical StaticPointLoad at the opposite end, solves with the
matrix-free 3D orthotropic Hex8 PCG solver (JAX GPU on RTX 5090 or NumPy CPU),
prints wall-clock & VRAM telemetry, and renders a 4-panel 3D multi-view PNG
(XY print-plane slice, XZ build slice, YZ end slice, and 3D isometric deformed view).
"""

from __future__ import annotations

import argparse
import time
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
from print_fea.io import export_hex8_vtu
from print_fea.materials import OrthotropicStrength, compute_failure_metrics
from print_fea.solver import solve_static


def _query_jax_gpu_telemetry() -> tuple[str, float | None]:
    """Return (device_description, peak_vram_mb) if JAX is available."""
    try:
        import jax

        dev = jax.devices()[0]
        desc = f"{dev.platform.upper()}:{dev.device_kind}"
        peak_mb: float | None = None
        if dev.platform == "gpu":
            stats = dev.memory_stats()
            if stats and "peak_bytes_in_use" in stats:
                peak_mb = float(stats["peak_bytes_in_use"]) / (1024.0**2)
        return desc, peak_mb
    except Exception:
        return "CPU:NumPy (JAX unavailable)", None


def run_demo(
    gcode_path: Path,
    out_png: Path,
    *,
    voxel_mm: float = 0.8,
    vtu_path: Path | None = None,
    deform_scale: float = 10.0,
) -> None:
    """Run 3D orthotropic static FEA on a G-code part and save a 4-panel 3D report."""
    t0 = time.perf_counter()
    tp = parse_gcode(gcode_path)
    t_parse = time.perf_counter() - t0

    t1 = time.perf_counter()
    mesh = voxelize_toolpath(tp, voxel_size_xy_m=voxel_mm * 1e-3, voxel_size_z_m=voxel_mm * 1e-3)
    t_vox = time.perf_counter() - t1

    t2 = time.perf_counter()
    topo = build_topology(mesh, min_rho=0.05)
    t_topo = time.perf_counter() - t2

    # Clamp the cylindrical through-hole (axis along Y at X=140.5 mm, Z=7.5 mm, R=2.6 mm)
    bmin = tp.bbox_min_m
    bmax = tp.bbox_max_m
    bc_cyl = ImmovableCylinderBC(
        axis_origin=(140.5e-3, bmin[1], 7.5e-3),
        axis_direction=(0.0, 1.0, 0.0),
        radius=2.6e-3,
        axial_min=-2e-3,
        axial_max=(bmax[1] - bmin[1]) + 2e-3,
        radial_tolerance=1.4 * voxel_mm * 1e-3,
    )
    fixed = select_immovable_cylinder_dofs(topo, bc_cyl)
    n_clamped = int(np.count_nonzero(np.any(fixed, axis=1)))

    # Apply a -50 N vertical StaticPointLoad at the far-left top corner
    load = StaticPointLoad(
        position=(bmin[0] + 2.0e-3, 0.5 * (bmin[1] + bmax[1]), bmax[2]),
        force=(0.0, 0.0, -50.0),
        patch_radius=2.0e-3,
    )
    f_vec = build_static_point_load_vector(topo, load)

    mat = OrthotropicMaterial.song2017_pla()
    strength = OrthotropicStrength.song2017_pla_strength()
    cfg = SolverConfig(precision="float64", pcg_tol=1e-9, pcg_max_iter=20_000)

    t3 = time.perf_counter()
    res = solve_static(topo, mat, fixed, f_vec, cfg)
    t_solve = time.perf_counter() - t3

    fail = compute_failure_metrics(res.stress_local, strength)
    u_mag_mm = np.linalg.norm(res.u_nodal, axis=1) * 1e3
    elem_u_mm = np.mean(u_mag_mm[topo.elem_nodes], axis=1)
    dev_desc, peak_vram_mb = _query_jax_gpu_telemetry()

    print("=== Phase 2 3D Orthotropic Static FEA Report ===")
    print(f"  Device / Backend     : {dev_desc} ({res.backend_used})")
    print(f"  Voxel Resolution     : {voxel_mm:.2f} mm (grid {mesh.grid_shape})")
    print(
        f"  Active 3D Hex8 Elems : {topo.n_elems:,} ({topo.n_nodes:,} nodes, {topo.n_dofs:,} DOFs)"
    )
    print(f"  Clamped Cylinder Nds : {n_clamped}")
    print(
        f"  Timings (s)          : parse={t_parse:.2f}, vox={t_vox:.2f}, "
        f"topo={t_topo:.2f}, solve={t_solve:.2f}"
    )
    if peak_vram_mb is not None:
        print(f"  Peak GPU VRAM        : {peak_vram_mb:.1f} MB")
    print(f"  PCG Iterations       : {res.pcg_iterations} (rel_res = {res.relative_residual:.2e})")
    print(f"  Force Balance Error  : {res.force_balance_error:.2e}")
    print(f"  Max 3D Displacement  : {float(np.max(u_mag_mm)):.4f} mm")
    print(f"  Min Tsai-Wu SF       : {float(np.min(fail.tsai_wu_safety_factor)):.3f}")
    print(f"  Max Interlayer Z idx : {float(np.max(fail.interlayer_z_index)):.3f}")

    if vtu_path is not None:
        export_hex8_vtu(
            vtu_path,
            topo,
            point_vectors={"displacement_m": res.u_nodal},
            point_scalars={"displacement_mag_mm": u_mag_mm},
            cell_scalars={
                "tsai_wu_index": fail.tsai_wu_index,
                "tsai_wu_safety_factor": np.clip(fail.tsai_wu_safety_factor, 0.0, 100.0),
                "interlayer_z_index": fail.interlayer_z_index,
                "filament_theta_deg": np.degrees(topo.elem_theta_z),
            },
        )
        print(f"  Exported ParaView VTU: {vtu_path}")

    # Project 3D element fields onto voxel grid for orthogonal XY / XZ / YZ slices
    nx, ny, nz = mesh.grid_shape
    u_grid = np.full((nx, ny, nz), np.nan, dtype=np.float64)
    ii, jj, kk = topo.elem_ijk[:, 0], topo.elem_ijk[:, 1], topo.elem_ijk[:, 2]
    u_grid[ii, jj, kk] = elem_u_mm

    ox_mm, oy_mm, oz_mm = (v * 1e3 for v in mesh.origin_m)
    dx_mm, dy_mm, dz_mm = (v * 1e3 for v in mesh.voxel_size_m)
    mid_i, mid_j, mid_k = nx // 2, ny // 2, nz // 2
    vmax_u = float(np.max(u_mag_mm))

    fig = plt.figure(figsize=(14, 10.5), dpi=160)
    min_sf = float(np.min(fail.tsai_wu_safety_factor))
    fig.suptitle(
        f"3D Orthotropic Static FEA — {gcode_path.name} ({voxel_mm:.2f} mm Hex8, "
        f"{topo.n_dofs:,} DOFs, Max |u|={vmax_u:.3f} mm, Min SF={min_sf:.2f})",
        fontsize=12,
        fontweight="bold",
    )

    # Panel 1: XY print-plane layer slice (z = mid_z)
    ax1 = fig.add_subplot(2, 2, 1)
    im1 = ax1.imshow(
        u_grid[:, :, mid_k].T,
        origin="lower",
        extent=(ox_mm, ox_mm + nx * dx_mm, oy_mm, oy_mm + ny * dy_mm),
        cmap="turbo",
        vmin=0.0,
        vmax=vmax_u,
        interpolation="nearest",
    )
    ax1.set_aspect("equal")
    fig.colorbar(im1, ax=ax1, shrink=0.8, label="|u| (mm)")
    ax1.set_title(f"XY Print-Plane Slice (z = {oz_mm + (mid_k + 0.5) * dz_mm:.1f} mm)")
    ax1.set_xlabel("X (mm)")
    ax1.set_ylabel("Y (mm)")
    ax1.set_facecolor("#181818")

    # Panel 2: XZ vertical build slice (y = mid_y)
    ax2 = fig.add_subplot(2, 2, 2)
    im2 = ax2.imshow(
        u_grid[:, mid_j, :].T,
        origin="lower",
        extent=(ox_mm, ox_mm + nx * dx_mm, oz_mm, oz_mm + nz * dz_mm),
        cmap="turbo",
        vmin=0.0,
        vmax=vmax_u,
        interpolation="nearest",
    )
    ax2.set_aspect("equal")
    fig.colorbar(im2, ax=ax2, shrink=0.8, label="|u| (mm)")
    ax2.set_title(f"XZ Vertical Build Slice (y = {oy_mm + (mid_j + 0.5) * dy_mm:.1f} mm)")
    ax2.set_xlabel("X (mm)")
    ax2.set_ylabel("Z Build Axis (mm)")
    ax2.set_facecolor("#181818")

    # Panel 3: YZ end cross-section slice (x = mid_x)
    ax3 = fig.add_subplot(2, 2, 3)
    im3 = ax3.imshow(
        u_grid[mid_i, :, :].T,
        origin="lower",
        extent=(oy_mm, oy_mm + ny * dy_mm, oz_mm, oz_mm + nz * dz_mm),
        cmap="turbo",
        vmin=0.0,
        vmax=vmax_u,
        interpolation="nearest",
    )
    ax3.set_aspect("equal")
    fig.colorbar(im3, ax=ax3, shrink=0.8, label="|u| (mm)")
    ax3.set_title(f"YZ End Cross-Section (x = {ox_mm + (mid_i + 0.5) * dx_mm:.1f} mm)")
    ax3.set_xlabel("Y (mm)")
    ax3.set_ylabel("Z Build Axis (mm)")
    ax3.set_facecolor("#181818")

    # Panel 4: 3D Isometric Deformed Surface View (magnified deformation)
    ax4 = fig.add_subplot(2, 2, 4, projection="3d")
    surf_idx = np.nonzero(topo.surface_node_mask)[0]
    # Subsample deterministically if very high resolution so 3D scatter stays crisp & fast
    stride = max(1, surf_idx.size // 12_000)
    sel = surf_idx[::stride]
    deformed_mm = (topo.node_coords_m[sel] + deform_scale * res.u_nodal[sel]) * 1e3
    sc = ax4.scatter(
        deformed_mm[:, 0],
        deformed_mm[:, 1],
        deformed_mm[:, 2],
        c=u_mag_mm[sel],
        cmap="turbo",
        vmin=0.0,
        vmax=vmax_u,
        s=2.5,
        alpha=0.85,
    )
    fig.colorbar(sc, ax=ax4, shrink=0.75, pad=0.1, label="|u| (mm)")
    ax4.set_title(f"3D Isometric Deformed View ({deform_scale:.0f}x Deformation)")
    ax4.set_xlabel("X (mm)")
    ax4.set_ylabel("Y (mm)")
    ax4.set_zlabel("Z (mm)")
    ax4.view_init(elev=24, azim=-58)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_png, dpi=160)
    plt.close(fig)
    print(f"Saved 4-panel 3D static FEA report to: {out_png}")


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    parser = argparse.ArgumentParser(description="Run 3D orthotropic static FEA demo.")
    parser.add_argument("gcode", type=Path, help="Path to .gcode or .gcode.3mf file.")
    parser.add_argument("--out", type=Path, default=Path("phase2_3d_static_demo.png"))
    parser.add_argument("--voxel-mm", type=float, default=0.8)
    parser.add_argument("--vtu", type=Path, default=None, help="Optional ParaView .vtu output.")
    args = parser.parse_args(argv)
    run_demo(args.gcode, args.out, voxel_mm=args.voxel_mm, vtu_path=args.vtu)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
