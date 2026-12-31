"""Streaming Bambu Studio G-code (.gcode and .gcode.3mf) parser.

Handles:
- Direct .gcode files and Bambu Studio .gcode.3mf ZIP archives (Metadata/plate_N.gcode).
- G0/G1 linear moves and G2/G3 clockwise/counter-clockwise arcs (Arc Fitting) with
  configurable chordal sagitta tolerance.
- Absolute/relative positioning (G90/G91), absolute/relative extrusion (M82/M83), and G92.
- Bambu Studio metadata comments (; FEATURE:, ; CHANGE_LAYER, ; Z_HEIGHT:,
  ; LAYER_HEIGHT:, ; LINE_WIDTH:, ; WIPE_START / ; WIPE_END, ; CONFIG_BLOCK_START).
- Process parameters (feedrate F, nozzle temperature M104/M109, fan speed M106).
- Exact mm -> m unit conversion at the parser boundary.
"""

from __future__ import annotations

import contextlib
import math
import re
import zipfile
from collections.abc import Iterable
from pathlib import Path

import numpy as np

from print_fea.gcode.models import (
    FEATURE_TO_ID,
    NON_PART_FEATURES,
    FeatureType,
    Toolpath,
    classify_feature,
)

MM_TO_M = 1e-3
MIN_SEGMENT_LENGTH_M = 1e-9

# Matches G-code word tokens including shorthand floats like E.02392 or J-.656
_WORD_RE = re.compile(r"([A-Za-z])([+-]?(?:\d+\.?\d*|\.\d+))")


def _extract_gcode_lines(path: Path, plate_index: int) -> list[str]:
    """Read G-code lines from a plain .gcode file or a Bambu Studio .gcode.3mf archive."""
    if not path.is_file():
        raise FileNotFoundError(f"G-code file not found: {path}")

    suffix_lower = path.suffix.lower()
    if suffix_lower == ".3mf" or zipfile.is_zipfile(path):
        with zipfile.ZipFile(path, "r") as zf:
            preferred = f"Metadata/plate_{plate_index}.gcode"
            names = zf.namelist()
            if preferred in names:
                target = preferred
            else:
                gcode_candidates = sorted(n for n in names if n.lower().endswith(".gcode"))
                if not gcode_candidates:
                    raise ValueError(f"No .gcode entry found inside 3MF archive: {path}")
                target = gcode_candidates[0]
            return zf.read(target).decode("utf-8", errors="replace").splitlines()

    return path.read_text(encoding="utf-8", errors="replace").splitlines()


def _discretize_arc_xy(
    x0: float,
    y0: float,
    z0: float,
    x1: float,
    y1: float,
    z1: float,
    i_off: float,
    j_off: float,
    clockwise: bool,
    arc_tol_mm: float,
    max_angle_step_rad: float = math.radians(1.0),
) -> list[tuple[float, float, float]]:
    """Discretize a G2 (CW) or G3 (CCW) XY arc into intermediate endpoint coordinates (mm)."""
    cx = x0 + i_off
    cy = y0 + j_off
    radius = math.hypot(i_off, j_off)
    if radius <= 1e-9:
        return [(x1, y1, z1)]

    start_angle = math.atan2(y0 - cy, x0 - cx)
    end_angle = math.atan2(y1 - cy, x1 - cx)

    if clockwise:
        sweep = start_angle - end_angle
        if sweep <= 1e-9:
            sweep += 2.0 * math.pi
        sign = -1.0
    else:
        sweep = end_angle - start_angle
        if sweep <= 1e-9:
            sweep += 2.0 * math.pi
        sign = 1.0

    # Compute chord count from sagitta tolerance: s = R * (1 - cos(dtheta / 2)) <= arc_tol_mm
    if radius > arc_tol_mm:
        cos_arg = max(-1.0, min(1.0, 1.0 - arc_tol_mm / radius))
        tol_step = 2.0 * math.acos(cos_arg)
        step_rad = min(max_angle_step_rad, max(tol_step, math.radians(0.5)))
    else:
        step_rad = max_angle_step_rad

    n_steps = max(1, int(math.ceil(sweep / step_rad)))
    points: list[tuple[float, float, float]] = []
    for k in range(1, n_steps):
        frac = k / n_steps
        ang = start_angle + sign * frac * sweep
        px = cx + radius * math.cos(ang)
        py = cy + radius * math.sin(ang)
        pz = z0 + frac * (z1 - z0)
        points.append((px, py, pz))
    points.append((x1, y1, z1))
    return points


def parse_gcode_lines(
    lines: Iterable[str],
    *,
    include_non_part: bool = False,
    arc_tol_m: float = 2e-5,
    default_filament_diameter_m: float = 1.75e-3,
    default_layer_height_m: float = 2.0e-4,
    default_line_width_m: float = 4.2e-4,
) -> Toolpath:
    """Parse an iterable of G-code lines into a vectorized SI Toolpath."""
    arc_tol_mm = arc_tol_m / MM_TO_M
    filament_diameter_mm = default_filament_diameter_m / MM_TO_M

    header_metadata: dict[str, str] = {}
    slicer_config: dict[str, str] = {}

    in_header = False
    in_config = False
    in_wipe = False

    abs_xyz = True
    abs_e = False  # Bambu Studio defaults to M83; updated explicitly on M82/M83

    x = 0.0
    y = 0.0
    z = 0.0
    e_pos = 0.0
    feedrate_mm_min = 3000.0
    nozzle_temp_c = 210.0
    fan_speed_frac = 0.0

    layer_idx = -1
    layer_height_mm = default_layer_height_m / MM_TO_M
    line_width_mm = default_line_width_m / MM_TO_M
    current_feature = FeatureType.UNKNOWN

    starts: list[tuple[float, float, float]] = []
    ends: list[tuple[float, float, float]] = []
    eff_widths_m: list[float] = []
    nom_widths_m: list[float] = []
    heights_m: list[float] = []
    volumes_m3: list[float] = []
    feedrates_m_s: list[float] = []
    temps_c: list[float] = []
    fans: list[float] = []
    layers: list[int] = []
    features: list[int] = []
    arc_move_count = 0

    for raw_line in lines:
        stripped = raw_line.strip()
        if not stripped:
            continue

        # Handle comment-only lines & metadata blocks
        if stripped.startswith(";"):
            comment = stripped[1:].strip()
            if comment == "HEADER_BLOCK_START":
                in_header = True
                continue
            if comment == "HEADER_BLOCK_END":
                in_header = False
                continue
            if comment == "CONFIG_BLOCK_START":
                in_config = True
                continue
            if comment == "CONFIG_BLOCK_END":
                in_config = False
                continue
            if comment == "WIPE_START":
                in_wipe = True
                continue
            if comment == "WIPE_END":
                in_wipe = False
                continue

            if in_header and ":" in comment:
                key, val = comment.split(":", 1)
                k_clean = key.strip()
                v_clean = val.strip()
                header_metadata[k_clean] = v_clean
                if k_clean == "filament_diameter":
                    with contextlib.suppress(ValueError):
                        filament_diameter_mm = float(v_clean.split(",")[0].strip())
                continue

            if in_config and " = " in comment:
                key, val = comment.split(" = ", 1)
                k_clean = key.strip()
                v_clean = val.strip()
                slicer_config[k_clean] = v_clean
                if k_clean == "filament_diameter":
                    with contextlib.suppress(ValueError):
                        filament_diameter_mm = float(v_clean.split(",")[0].strip())
                continue

            if comment == "CHANGE_LAYER":
                layer_idx += 1
            elif comment.startswith("Z_HEIGHT:"):
                with contextlib.suppress(ValueError):
                    z = float(comment.split(":", 1)[1].strip())
            elif comment.startswith("LAYER_HEIGHT:"):
                try:
                    parsed_lh = float(comment.split(":", 1)[1].strip())
                    if parsed_lh > 0.0:
                        layer_height_mm = parsed_lh
                except ValueError:
                    pass
            elif comment.startswith("LINE_WIDTH:"):
                try:
                    parsed_lw = float(comment.split(":", 1)[1].strip())
                    if parsed_lw > 0.0:
                        line_width_mm = parsed_lw
                except ValueError:
                    pass
            elif comment.startswith("FEATURE:") or comment.startswith("TYPE:"):
                feat_label = comment.split(":", 1)[1].strip()
                current_feature = classify_feature(feat_label)
            continue

        # Strip inline comment
        code_part = stripped.split(";", 1)[0].strip()
        if not code_part:
            continue

        tokens = _WORD_RE.findall(code_part)
        if not tokens:
            continue

        cmd_letter = tokens[0][0].upper()
        try:
            cmd_num = int(float(tokens[0][1]))
        except ValueError:
            continue

        params: dict[str, float] = {}
        for letter, num_str in tokens[1:]:
            try:
                params[letter.upper()] = float(num_str)
            except ValueError:
                continue

        if cmd_letter == "M":
            if cmd_num == 82:
                abs_e = True
            elif cmd_num == 83:
                abs_e = False
            elif cmd_num in (104, 109) and "S" in params and params["S"] > 0.0:
                nozzle_temp_c = params["S"]
            elif cmd_num == 106 and "S" in params:
                # P0 or omitted or P1 (Bambu part cooling fan)
                if params.get("P", 1.0) in (0.0, 1.0):
                    fan_speed_frac = max(0.0, min(1.0, params["S"] / 255.0))
            elif cmd_num == 107:
                fan_speed_frac = 0.0
            continue

        if cmd_letter != "G":
            continue

        if cmd_num == 90:
            abs_xyz = True
            continue
        if cmd_num == 91:
            abs_xyz = False
            continue
        if cmd_num == 92:
            if "X" in params:
                x = params["X"]
            if "Y" in params:
                y = params["Y"]
            if "Z" in params:
                z = params["Z"]
            if "E" in params:
                e_pos = params["E"]
            continue

        if cmd_num not in (0, 1, 2, 3):
            continue

        if "F" in params and params["F"] > 0.0:
            feedrate_mm_min = params["F"]

        nx = (params["X"] if abs_xyz else x + params["X"]) if "X" in params else x
        ny = (params["Y"] if abs_xyz else y + params["Y"]) if "Y" in params else y
        nz = (params["Z"] if abs_xyz else z + params["Z"]) if "Z" in params else z

        delta_e_mm = 0.0
        if "E" in params:
            if abs_e:
                delta_e_mm = params["E"] - e_pos
                e_pos = params["E"]
            else:
                delta_e_mm = params["E"]
                e_pos += delta_e_mm

        # Check if this move actually deposits part material
        is_part_feature = include_non_part or (current_feature not in NON_PART_FEATURES)
        is_extruding = (not in_wipe) and (delta_e_mm > 0.0) and is_part_feature

        if is_extruding and cmd_num in (1, 2, 3):
            if cmd_num in (2, 3) and ("I" in params or "J" in params):
                arc_move_count += 1
                pts = _discretize_arc_xy(
                    x,
                    y,
                    z,
                    nx,
                    ny,
                    nz,
                    params.get("I", 0.0),
                    params.get("J", 0.0),
                    clockwise=(cmd_num == 2),
                    arc_tol_mm=arc_tol_mm,
                )
            else:
                pts = [(nx, ny, nz)]

            # Compute sub-segment lengths to distribute filament volume proportionally
            sub_segs: list[
                tuple[tuple[float, float, float], tuple[float, float, float], float]
            ] = []
            px, py, pz = x, y, z
            total_len_mm = 0.0
            for qx, qy, qz in pts:
                seg_len_mm = math.hypot(qx - px, qy - py)
                if seg_len_mm > 1e-6:
                    sub_segs.append(((px, py, pz), (qx, qy, qz), seg_len_mm))
                    total_len_mm += seg_len_mm
                px, py, pz = qx, qy, qz

            if total_len_mm > 1e-6:
                fil_area_mm2 = math.pi * (0.5 * filament_diameter_mm) ** 2
                total_vol_mm3 = delta_e_mm * fil_area_mm2
                h_mm = max(layer_height_mm, 1e-3)
                w_nom_mm = max(line_width_mm, 1e-3)
                # Effective width from actual E volume captures Arachne & flow_ratio
                raw_w_eff_mm = total_vol_mm3 / (total_len_mm * h_mm)
                w_eff_mm = max(0.25 * w_nom_mm, min(2.5 * w_nom_mm, raw_w_eff_mm))

                eff_layer = max(layer_idx, 0)
                feat_id = FEATURE_TO_ID[current_feature]
                f_m_s = (feedrate_mm_min / 60.0) * MM_TO_M

                for p0, p1, seg_len_mm in sub_segs:
                    vol_frac = seg_len_mm / total_len_mm
                    seg_vol_m3 = (total_vol_mm3 * vol_frac) * (MM_TO_M**3)
                    starts.append((p0[0] * MM_TO_M, p0[1] * MM_TO_M, p0[2] * MM_TO_M))
                    ends.append((p1[0] * MM_TO_M, p1[1] * MM_TO_M, p1[2] * MM_TO_M))
                    eff_widths_m.append(w_eff_mm * MM_TO_M)
                    nom_widths_m.append(w_nom_mm * MM_TO_M)
                    heights_m.append(h_mm * MM_TO_M)
                    volumes_m3.append(seg_vol_m3)
                    feedrates_m_s.append(f_m_s)
                    temps_c.append(nozzle_temp_c)
                    fans.append(fan_speed_frac)
                    layers.append(eff_layer)
                    features.append(feat_id)

        x, y, z = nx, ny, nz

    n_seg = len(starts)
    if n_seg == 0:
        empty_xyz = np.zeros((0, 3), dtype=np.float64)
        empty_f = np.zeros((0,), dtype=np.float64)
        return Toolpath(
            start_xyz=empty_xyz,
            end_xyz=empty_xyz,
            width_m=empty_f,
            nominal_width_m=empty_f,
            height_m=empty_f,
            filament_volume_m3=empty_f,
            feedrate_m_s=empty_f,
            nozzle_temp_c=empty_f,
            fan_speed_frac=empty_f,
            layer_index=np.zeros((0,), dtype=np.int32),
            feature_id=np.zeros((0,), dtype=np.int8),
            arc_move_count=0,
            filament_diameter_m=filament_diameter_mm * MM_TO_M,
            header_metadata=header_metadata,
            slicer_config=slicer_config,
        )

    return Toolpath(
        start_xyz=np.asarray(starts, dtype=np.float64),
        end_xyz=np.asarray(ends, dtype=np.float64),
        width_m=np.asarray(eff_widths_m, dtype=np.float64),
        nominal_width_m=np.asarray(nom_widths_m, dtype=np.float64),
        height_m=np.asarray(heights_m, dtype=np.float64),
        filament_volume_m3=np.asarray(volumes_m3, dtype=np.float64),
        feedrate_m_s=np.asarray(feedrates_m_s, dtype=np.float64),
        nozzle_temp_c=np.asarray(temps_c, dtype=np.float64),
        fan_speed_frac=np.asarray(fans, dtype=np.float64),
        layer_index=np.asarray(layers, dtype=np.int32),
        feature_id=np.asarray(features, dtype=np.int8),
        arc_move_count=arc_move_count,
        filament_diameter_m=filament_diameter_mm * MM_TO_M,
        header_metadata=header_metadata,
        slicer_config=slicer_config,
    )


def parse_gcode(
    path: Path | str,
    *,
    plate_index: int = 1,
    include_non_part: bool = False,
    arc_tol_m: float = 2e-5,
) -> Toolpath:
    """Parse a Bambu Studio .gcode or .gcode.3mf file into an SI Toolpath."""
    file_path = Path(path)
    lines = _extract_gcode_lines(file_path, plate_index=plate_index)
    return parse_gcode_lines(
        lines,
        include_non_part=include_non_part,
        arc_tol_m=arc_tol_m,
    )
