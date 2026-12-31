"""Visual and quantitative diagnostic inspector for Bambu Studio G-code & VoxelMesh.

Parses a .gcode or .gcode.3mf file, voxelizes it into a raster-aware 3D Hex8 mesh,
prints quantitative validation metrics (volume conservation, orientation distribution,
connectivity, RTX 5090 DOF/VRAM projection), and saves a 4-panel PNG report.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection

from print_fea.gcode import ID_TO_FEATURE, parse_gcode, voxelize_toolpath


def generate_diagnostic_report(
    gcode_path: Path,
    out_png: Path,
    *,
    voxel_size_xy_mm: float = 0.2,
    plate_index: int = 1,
) -> dict[str, float | int | str]:
    """Parse, voxelize, print metrics, and render a 4-panel diagnostic PNG."""
    tp = parse_gcode(gcode_path, plate_index=plate_index)
    mesh = voxelize_toolpath(tp, voxel_size_xy_m=voxel_size_xy_mm * 1e-3)

    nx, ny, nz = mesh.grid_shape
    active = mesh.active_voxel_count
    # Matrix-free Hex8 PCG memory estimate (~96 bytes/DOF in fp64 for u, r, p, Ap, diag)
    est_nodes = active * 2  # approximate shared nodes for thin-walled/infill voxel grid
    est_dofs = est_nodes * 3
    est_vram_mb_fp64 = (est_dofs * 96.0) / (1024.0**2)

    bmin_mm = tuple(v * 1e3 for v in tp.bbox_min_m)
    bmax_mm = tuple(v * 1e3 for v in tp.bbox_max_m)
    size_mm = tuple(hi - lo for lo, hi in zip(bmin_mm, bmax_mm, strict=True))

    metrics: dict[str, float | int | str] = {
        "file": str(gcode_path),
        "filament_type": tp.slicer_config.get("filament_type", "unknown"),
        "infill_pattern": tp.slicer_config.get("sparse_infill_pattern", "unknown"),
        "infill_density": tp.slicer_config.get("sparse_infill_density", "unknown"),
        "wall_generator": tp.slicer_config.get("wall_generator", "unknown"),
        "infill_wall_overlap": tp.slicer_config.get("infill_wall_overlap", "unknown"),
        "layers": tp.layer_count,
        "segments": tp.segment_count,
        "arc_moves_discretized": tp.arc_move_count,
        "bbox_size_x_mm": round(size_mm[0], 3),
        "bbox_size_y_mm": round(size_mm[1], 3),
        "bbox_size_z_mm": round(size_mm[2], 3),
        "gcode_volume_mm3": round(tp.total_filament_volume_m3 * 1e9, 4),
        "voxel_volume_mm3": round(mesh.voxelized_volume_m3 * 1e9, 4),
        "volume_error_pct": round(mesh.volume_relative_error * 100.0, 6),
        "grid_nx": nx,
        "grid_ny": ny,
        "grid_nz": nz,
        "active_voxels": active,
        "connected_components": mesh.connected_component_count,
        "largest_component_pct": round(mesh.largest_component_fraction * 100.0, 3),
        "est_dofs": est_dofs,
        "est_rtx5090_vram_mb_fp64": round(est_vram_mb_fp64, 2),
    }

    print("=== Phase 1 G-code & VoxelMesh Diagnostic Report ===")
    for k, v in metrics.items():
        print(f"  {k:28s}: {v}")

    # Pick a representative mid-height layer (showing walls + sparse infill)
    mid_k = nz // 2
    unique_layers = np.unique(tp.layer_index)
    mid_layer = int(unique_layers[len(unique_layers) // 2])
    layer_mask = tp.layer_index == mid_layer

    fig, axes = plt.subplots(2, 2, figsize=(14, 11), dpi=160)
    fig.suptitle(
        f"3D_Print_FEA_Solver Phase 1 Diagnostics — {gcode_path.name} "
        f"({metrics['filament_type']}, {metrics['infill_pattern']} {metrics['infill_density']})",
        fontsize=13,
        fontweight="bold",
    )

    # Panel 1: Mid-layer toolpaths colored by Bambu Studio feature type
    ax1 = axes[0, 0]
    p0_mm = tp.start_xyz[layer_mask, :2] * 1e3
    p1_mm = tp.end_xyz[layer_mask, :2] * 1e3
    fids = tp.feature_id[layer_mask]
    cmap_feat = plt.get_cmap("tab10")
    for idx_c, fid in enumerate(sorted(np.unique(fids).tolist())):
        sel = fids == fid
        segs = np.stack([p0_mm[sel], p1_mm[sel]], axis=1)
        lc = LineCollection(
            segs.tolist(),
            colors=[cmap_feat(idx_c % 10)],
            linewidths=1.1,
            label=ID_TO_FEATURE[fid].value,
        )
        ax1.add_collection(lc)
    ax1.autoscale()
    ax1.set_aspect("equal")
    ax1.set_title(f"Layer {mid_layer} Toolpaths by Feature (Walls + Gyroid Infill)")
    ax1.set_xlabel("X (mm)")
    ax1.set_ylabel("Y (mm)")
    ax1.legend(loc="upper right", fontsize=8, framealpha=0.9)
    ax1.grid(True, alpha=0.25)

    # Panel 2: Mid-layer voxelized local raster orientation angle theta_z (deg)
    ax2 = axes[0, 1]
    theta_slice = np.degrees(mesh.theta_z_rad[:, :, mid_k]).T
    mask_slice = mesh.active_mask[:, :, mid_k].T
    theta_masked = np.ma.masked_where(~mask_slice, theta_slice)
    ox_mm, oy_mm, oz_mm = (v * 1e3 for v in mesh.origin_m)
    dx_mm, dy_mm, dz_mm = (v * 1e3 for v in mesh.voxel_size_m)
    extent_xy = [ox_mm, ox_mm + nx * dx_mm, oy_mm, oy_mm + ny * dy_mm]
    im2 = ax2.imshow(
        theta_masked,
        origin="lower",
        extent=extent_xy,
        cmap="twilight_shifted",
        vmin=-90.0,
        vmax=90.0,
        interpolation="nearest",
    )
    cbar2 = fig.colorbar(im2, ax=ax2, shrink=0.85)
    cbar2.set_label(r"Local Filament Angle $\theta_z$ (deg)")
    ax2.set_title(f"Voxelized XY Slice (z = {oz_mm + (mid_k + 0.5) * dz_mm:.2f} mm) — Orientation")
    ax2.set_xlabel("X (mm)")
    ax2.set_ylabel("Y (mm)")
    ax2.set_facecolor("#181818")

    # Panel 3: XZ vertical cross-section showing layer stacking & infill/overlap density
    ax3 = axes[1, 0]
    mid_j = ny // 2
    vf_xz = mesh.volume_fraction[:, mid_j, :].T
    mask_xz = mesh.active_mask[:, mid_j, :].T
    vf_masked = np.ma.masked_where(~mask_xz, np.clip(vf_xz, 0.0, 2.0))
    extent_xz = [ox_mm, ox_mm + nx * dx_mm, oz_mm, oz_mm + nz * dz_mm]
    im3 = ax3.imshow(
        vf_masked,
        origin="lower",
        extent=extent_xz,
        cmap="viridis",
        vmin=0.0,
        vmax=1.6,
        aspect="auto",
        interpolation="nearest",
    )
    cbar3 = fig.colorbar(im3, ax=ax3, shrink=0.85)
    cbar3.set_label("Local Volume Fraction (rho)")
    ax3.set_title(f"Voxelized XZ Cross-Section (y = {oy_mm + (mid_j + 0.5) * dy_mm:.2f} mm)")
    ax3.set_xlabel("X (mm)")
    ax3.set_ylabel("Z Build Axis (mm)")
    ax3.set_facecolor("#181818")

    # Panel 4: Layer-by-layer G-code vs Voxelized volume conservation
    ax4 = axes[1, 1]
    z_centers_mm = oz_mm + (np.arange(nz) + 0.5) * dz_mm
    vox_vol_per_z_mm3 = np.sum(mesh.volume_fraction, axis=(0, 1)) * mesh.voxel_volume_m3 * 1e9
    gcode_vol_per_layer_mm3 = np.bincount(
        tp.layer_index, weights=tp.filament_volume_m3 * 1e9, minlength=nz
    )[:nz]
    ax4.plot(
        z_centers_mm,
        vox_vol_per_z_mm3,
        color="#1f77b4",
        lw=2.2,
        label="Voxelized Volume / Z-Layer",
    )
    ax4.plot(
        z_centers_mm,
        gcode_vol_per_layer_mm3,
        color="#ff7f0e",
        lw=1.4,
        ls="--",
        label="Raw G-code Volume / Layer",
    )
    ax4.fill_between(z_centers_mm, 0.0, vox_vol_per_z_mm3, color="#1f77b4", alpha=0.18)
    ax4.set_title(
        f"Layer-by-Layer Volume Conservation (Total Err = {metrics['volume_error_pct']:.4f}%, "
        f"{active:,} Active Hex8)"
    )
    ax4.set_xlabel("Build Height Z (mm)")
    ax4.set_ylabel("Deposited Volume per Layer (mm³)")
    ax4.grid(True, alpha=0.3)
    ax4.legend(loc="upper right", fontsize=8)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_png, dpi=160)
    plt.close(fig)
    print(f"\nSaved diagnostic image to: {out_png}")
    return metrics


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for Phase 1 visual diagnostics."""
    parser = argparse.ArgumentParser(description="Inspect and visualize G-code voxelization.")
    parser.add_argument("gcode", type=Path, help="Path to .gcode or .gcode.3mf file.")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("phase1_diagnostics.png"),
        help="Output PNG path.",
    )
    parser.add_argument(
        "--voxel-xy-mm",
        type=float,
        default=0.2,
        help="In-plane Hex8 voxel size in millimeters (default: 0.2 mm).",
    )
    args = parser.parse_args(argv)
    generate_diagnostic_report(args.gcode, args.out, voxel_size_xy_mm=args.voxel_xy_mm)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
