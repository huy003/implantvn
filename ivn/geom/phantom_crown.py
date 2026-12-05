"""Synthetic virtual crown + antagonist + adjacent teeth phantom in CBCT_LPS (mm).

100% SYNTHETIC — NOT patient data.

Geometry in ``CBCT_LPS`` (mm) modeled after missing mandibular right first molar (R46):
- ``+X`` = Left (lingual on R46), ``-X`` = Right (buccal on R46)
- ``+Y`` = Posterior (distal on R46), ``-Y`` = Anterior (mesial on R46)
- ``+Z`` = Superior (occlusal on R46), ``-Z`` = Inferior (apical on R46)

Analytic meshes (all closed, watertight 2-manifold triangle meshes with outward normals):
1. Virtual crown R46 spanning exact bounding box
   ``[CROWN_X_MIN, CROWN_X_MAX] x [CROWN_Y_MIN, CROWN_Y_MAX] x [Z_CERVICAL_MM, Z_OCCLUSAL_MM]``
   (``[-4.5, 4.5] x [-5.5, 5.5] x [-20.0, -12.0]`` mm; height ``8.0`` mm; center ``(0, 0, -16)``)
   with a convex upward occlusal dome (defined by the downward-concave function
   ``z_top(x, y) = Z_OCCLUSAL_MM - OCCLUSAL_DOME_CURVATURE * (x^2 + y^2)``)
   having a unique occlusal apex at ``(0.0, 0.0, Z_OCCLUSAL_MM)`` and flat vertical walls.
2. Opposing maxillary antagonist R16 directly above the crown spanning
   ``[-6.0, 6.0] x [-7.0, 7.0] x [z_opposing, z_opposing + OPPOSING_HEIGHT_MM]``
   meshed as a coarse 8-vertex closed box (``nx=1, ny=1, nz=1``) so the closest
   occlusal point ``(0, 0, z_opposing)`` lies strictly in a triangle interior
   (vertex-to-vertex distance ``> 2.1`` mm), preventing vertex-only shortcuts.
   Exact analytic signed distance:
   ``gt_occlusal_signed_distance_mm = z_opposing - Z_OCCLUSAL_MM = occlusal_gap_mm``
   (positive = clearance/gap, 0 = kissing contact, negative = interpenetration depth).
3. Optional mesial (R45, ``-Y``) and distal (R47, ``+Y``) adjacent teeth separated from the
   crown's flat vertical proximal walls by exact ``proximal_gap_mm`` (also coarse
   ``nx=1, ny=1, nz=1`` closed boxes; pairwise crown distances remain exact for
   ``occlusal_gap_mm > -3.5``, and opposing stays disjoint from adjacent teeth
   when ``occlusal_gap_mm >= -1.8``).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import numpy as np

# Virtual crown R46 exact analytic bounds in CBCT_LPS (mm)
SITE_FDI: int = 46
CROWN_X_MIN: float = -4.5
CROWN_X_MAX: float = 4.5
CROWN_Y_MIN: float = -5.5
CROWN_Y_MAX: float = 5.5
Z_CERVICAL_MM: float = -20.0
Z_OCCLUSAL_MM: float = -12.0

CROWN_BUCCOLINGUAL_MM: float = CROWN_X_MAX - CROWN_X_MIN  # 9.0 mm
CROWN_MESIODISTAL_MM: float = CROWN_Y_MAX - CROWN_Y_MIN   # 11.0 mm
CROWN_HEIGHT_MM: float = Z_OCCLUSAL_MM - Z_CERVICAL_MM     # 8.0 mm
CROWN_CENTER_LPS: tuple[float, float, float] = (
    0.5 * (CROWN_X_MIN + CROWN_X_MAX),
    0.5 * (CROWN_Y_MIN + CROWN_Y_MAX),
    0.5 * (Z_CERVICAL_MM + Z_OCCLUSAL_MM),
)
# Prosthetic axis follows ImplantVN convention: platform -> apex in CBCT_LPS (mm).
IDEAL_PROSTHETIC_AXIS_LPS: tuple[float, float, float] = (0.0, 0.0, -1.0)
OCCLUSAL_CONTACT_POINT_LPS: tuple[float, float, float] = (0.0, 0.0, Z_OCCLUSAL_MM)
OCCLUSAL_DOME_CURVATURE: float = 0.015  # mm^-1; corner drop = 0.015 * (4.5^2 + 5.5^2) = 0.7575 mm

# Opposing antagonist R16 bounds (overhangs crown by 1.5 mm on all four X/Y sides)
OPPOSING_X_MIN: float = -6.0
OPPOSING_X_MAX: float = 6.0
OPPOSING_Y_MIN: float = -7.0
OPPOSING_Y_MAX: float = 7.0
OPPOSING_HEIGHT_MM: float = 8.0

# Adjacent teeth (R45 mesial on -Y, R47 distal on +Y) inset strictly within flat crown side walls
ADJACENT_X_MIN: float = -2.8
ADJACENT_X_MAX: float = 2.8
ADJACENT_Z_MIN: float = -18.9
ADJACENT_Z_MAX: float = -13.9
MESIAL_LENGTH_Y_MM: float = 9.0
DISTAL_LENGTH_Y_MM: float = 10.0

SUPPORTED_FORMATS = frozenset({"stl", "ply", "obj"})


def _validate_gap(name: str, value: float, *, min_exclusive: float) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a float, not bool")
    val = float(value)
    if not np.isfinite(val):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if val <= min_exclusive:
        raise ValueError(
            f"{name}={val} must be > {min_exclusive} mm to preserve exact analytic contact geometry"
        )
    return val


def crown_occlusal_z(x: np.ndarray | float, y: np.ndarray | float) -> np.ndarray:
    """Analytic occlusal surface z(x, y) (mm, CBCT_LPS) of the synthetic R46 crown."""
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    return Z_OCCLUSAL_MM - OCCLUSAL_DOME_CURVATURE * (x_arr ** 2 + y_arr ** 2)


def _build_subdivided_box_mesh(
    x_bounds: tuple[float, float],
    y_bounds: tuple[float, float],
    z_bounds: tuple[float, float],
    *,
    nx: int = 8,
    ny: int = 8,
    nz: int = 4,
    top_z_fn: Callable[[float, float], float] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Build a closed, watertight 2-manifold subdivided box with outward normals."""
    x0, x1 = float(x_bounds[0]), float(x_bounds[1])
    y0, y1 = float(y_bounds[0]), float(y_bounds[1])
    z0, z1 = float(z_bounds[0]), float(z_bounds[1])

    xs = np.linspace(x0, x1, nx + 1, dtype=np.float64)
    ys = np.linspace(y0, y1, ny + 1, dtype=np.float64)
    ts = np.linspace(0.0, 1.0, nz + 1, dtype=np.float64)

    vertices_list: list[list[float]] = []
    idx_map: dict[tuple[int, int, int], int] = {}

    for i in range(nx + 1):
        xv = float(xs[i])
        for j in range(ny + 1):
            yv = float(ys[j])
            z_top = float(top_z_fn(xv, yv)) if top_z_fn is not None else z1
            for k in range(nz + 1):
                if i not in (0, nx) and j not in (0, ny) and k not in (0, nz):
                    continue
                zv = z0 + float(ts[k]) * (z_top - z0)
                idx_map[(i, j, k)] = len(vertices_list)
                vertices_list.append([xv, yv, zv])

    faces_list: list[list[int]] = []

    def _add_quad(a: int, b: int, c: int, d: int) -> None:
        faces_list.append([a, b, c])
        faces_list.append([a, c, d])

    # Top face (k = nz): outward +Z -> (+X) x (+Y)
    for i in range(nx):
        for j in range(ny):
            _add_quad(
                idx_map[(i, j, nz)],
                idx_map[(i + 1, j, nz)],
                idx_map[(i + 1, j + 1, nz)],
                idx_map[(i, j + 1, nz)],
            )

    # Bottom face (k = 0): outward -Z -> (+Y) x (+X)
    for i in range(nx):
        for j in range(ny):
            _add_quad(
                idx_map[(i, j, 0)],
                idx_map[(i, j + 1, 0)],
                idx_map[(i + 1, j + 1, 0)],
                idx_map[(i + 1, j, 0)],
            )

    # Mesial face (j = 0): outward -Y -> (+X) x (+Z)
    for i in range(nx):
        for k in range(nz):
            _add_quad(
                idx_map[(i, 0, k)],
                idx_map[(i + 1, 0, k)],
                idx_map[(i + 1, 0, k + 1)],
                idx_map[(i, 0, k + 1)],
            )

    # Distal face (j = ny): outward +Y -> (+Z) x (+X)
    for i in range(nx):
        for k in range(nz):
            _add_quad(
                idx_map[(i, ny, k)],
                idx_map[(i, ny, k + 1)],
                idx_map[(i + 1, ny, k + 1)],
                idx_map[(i + 1, ny, k)],
            )

    # Buccal face (i = 0): outward -X -> (+Z) x (+Y)
    for j in range(ny):
        for k in range(nz):
            _add_quad(
                idx_map[(0, j, k)],
                idx_map[(0, j, k + 1)],
                idx_map[(0, j + 1, k + 1)],
                idx_map[(0, j + 1, k)],
            )

    # Lingual face (i = nx): outward +X -> (+Y) x (+Z)
    for j in range(ny):
        for k in range(nz):
            _add_quad(
                idx_map[(nx, j, k)],
                idx_map[(nx, j + 1, k)],
                idx_map[(nx, j + 1, k + 1)],
                idx_map[(nx, j, k + 1)],
            )

    vertices = np.asarray(vertices_list, dtype=np.float64)
    faces = np.asarray(faces_list, dtype=np.int64)
    vertices[vertices == 0.0] = 0.0
    return vertices, faces


def _fmt_coord(val: float) -> str:
    clean = 0.0 if abs(val) < 1e-12 else float(val)
    text = f"{clean:.9f}"
    return "0.000000000" if text == "-0.000000000" else text


def _write_mesh_file(
    path: Path,
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    fmt: str,
    name: str,
) -> None:
    if fmt == "stl":
        lines = [f"solid {name}"]
        for i0, i1, i2 in faces:
            p0, p1, p2 = vertices[int(i0)], vertices[int(i1)], vertices[int(i2)]
            n = np.cross(p1 - p0, p2 - p0)
            norm = float(np.linalg.norm(n))
            if norm > 0.0:
                n = n / norm
            lines.append(
                f"  facet normal {_fmt_coord(n[0])} {_fmt_coord(n[1])} {_fmt_coord(n[2])}"
            )
            lines.append("    outer loop")
            for p in (p0, p1, p2):
                lines.append(
                    f"      vertex {_fmt_coord(p[0])} {_fmt_coord(p[1])} {_fmt_coord(p[2])}"
                )
            lines.append("    endloop")
            lines.append("  endfacet")
        lines.append(f"endsolid {name}")
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return

    if fmt == "ply":
        lines = [
            "ply",
            "format ascii 1.0",
            f"comment 100% SYNTHETIC {name} - NOT patient data",
            f"element vertex {len(vertices)}",
            "property double x",
            "property double y",
            "property double z",
            f"element face {len(faces)}",
            "property list uchar int vertex_indices",
            "end_header",
        ]
        for v in vertices:
            lines.append(f"{_fmt_coord(v[0])} {_fmt_coord(v[1])} {_fmt_coord(v[2])}")
        for i0, i1, i2 in faces:
            lines.append(f"3 {int(i0)} {int(i1)} {int(i2)}")
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return

    if fmt == "obj":
        lines = [
            f"# 100% SYNTHETIC {name} - NOT patient data",
            f"o {name}",
        ]
        for v in vertices:
            lines.append(f"v {_fmt_coord(v[0])} {_fmt_coord(v[1])} {_fmt_coord(v[2])}")
        for i0, i1, i2 in faces:
            lines.append(f"f {int(i0) + 1} {int(i1) + 1} {int(i2) + 1}")
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return

    raise ValueError(f"Unsupported mesh format {fmt!r}; expected one of {sorted(SUPPORTED_FORMATS)}")


def build_crown_phantom_geometry(
    *,
    occlusal_gap_mm: float = 1.5,
    proximal_gap_mm: float = 0.5,
    include_adjacent: bool = True,
) -> dict[str, Any]:
    """Construct analytic crown, opposing, and optional adjacent tooth meshes in ``CBCT_LPS``."""
    occ_gap = _validate_gap("occlusal_gap_mm", occlusal_gap_mm, min_exclusive=-3.5)
    prox_gap = _validate_gap("proximal_gap_mm", proximal_gap_mm, min_exclusive=-1.0)

    crown_v, crown_f = _build_subdivided_box_mesh(
        (CROWN_X_MIN, CROWN_X_MAX),
        (CROWN_Y_MIN, CROWN_Y_MAX),
        (Z_CERVICAL_MM, Z_OCCLUSAL_MM),
        nx=8,
        ny=8,
        nz=4,
        top_z_fn=lambda x, y: float(crown_occlusal_z(x, y)),
    )

    z_opposing = Z_OCCLUSAL_MM + occ_gap
    opp_v, opp_f = _build_subdivided_box_mesh(
        (OPPOSING_X_MIN, OPPOSING_X_MAX),
        (OPPOSING_Y_MIN, OPPOSING_Y_MAX),
        (z_opposing, z_opposing + OPPOSING_HEIGHT_MM),
        nx=1,
        ny=1,
        nz=1,
    )

    mes_v: np.ndarray | None = None
    mes_f: np.ndarray | None = None
    dist_v: np.ndarray | None = None
    dist_f: np.ndarray | None = None
    if include_adjacent:
        mes_y_max = CROWN_Y_MIN - prox_gap
        mes_v, mes_f = _build_subdivided_box_mesh(
            (ADJACENT_X_MIN, ADJACENT_X_MAX),
            (mes_y_max - MESIAL_LENGTH_Y_MM, mes_y_max),
            (ADJACENT_Z_MIN, ADJACENT_Z_MAX),
            nx=1,
            ny=1,
            nz=1,
        )
        dist_y_min = CROWN_Y_MAX + prox_gap
        dist_v, dist_f = _build_subdivided_box_mesh(
            (ADJACENT_X_MIN, ADJACENT_X_MAX),
            (dist_y_min, dist_y_min + DISTAL_LENGTH_Y_MM),
            (ADJACENT_Z_MIN, ADJACENT_Z_MAX),
            nx=1,
            ny=1,
            nz=1,
        )

    return {
        "frame": "CBCT_LPS",
        "site_fdi": SITE_FDI,
        "gt_occlusal_signed_distance_mm": float(occ_gap),
        "gt_mesial_signed_distance_mm": float(prox_gap) if include_adjacent else None,
        "gt_distal_signed_distance_mm": float(prox_gap) if include_adjacent else None,
        "gt_occlusal_penetrating": bool(occ_gap < 0.0),
        "gt_occlusal_max_penetration_mm": float(max(0.0, -occ_gap)),
        "ideal_prosthetic_axis_lps": IDEAL_PROSTHETIC_AXIS_LPS,
        "crown_center_lps": CROWN_CENTER_LPS,
        "crown_height_mm": float(CROWN_HEIGHT_MM),
        "crown_buccolingual_mm": float(CROWN_BUCCOLINGUAL_MM),
        "crown_mesiodistal_mm": float(CROWN_MESIODISTAL_MM),
        "z_cervical_mm": float(Z_CERVICAL_MM),
        "z_occlusal_mm": float(Z_OCCLUSAL_MM),
        "z_opposing_mm": float(z_opposing),
        "crown_bounds_lps": (
            (CROWN_X_MIN, CROWN_Y_MIN, Z_CERVICAL_MM),
            (CROWN_X_MAX, CROWN_Y_MAX, Z_OCCLUSAL_MM),
        ),
        "opposing_bounds_lps": (
            (OPPOSING_X_MIN, OPPOSING_Y_MIN, float(z_opposing)),
            (OPPOSING_X_MAX, OPPOSING_Y_MAX, float(z_opposing + OPPOSING_HEIGHT_MM)),
        ),
        "occlusal_contact_point_lps": OCCLUSAL_CONTACT_POINT_LPS,
        "opposing_contact_point_lps": (0.0, 0.0, float(z_opposing)),
        "crown_vertices": crown_v,
        "crown_faces": crown_f,
        "opposing_vertices": opp_v,
        "opposing_faces": opp_f,
        "mesial_vertices": mes_v,
        "mesial_faces": mes_f,
        "distal_vertices": dist_v,
        "distal_faces": dist_f,
    }


def write_crown_phantom_meshes(
    out_dir: str | Path,
    *,
    occlusal_gap_mm: float = 1.5,
    proximal_gap_mm: float = 0.5,
    fmt: str = "stl",
    include_adjacent: bool = True,
) -> dict[str, Any]:
    """Write synthetic crown, opposing, and optional adjacent tooth meshes to ``out_dir``.

    Returns analytic ground-truth metadata together with output ``Path`` objects so
    callers/tests can load every mesh strictly through ``ivn.mesh_io.load_mesh``.
    """
    if not isinstance(fmt, str):
        raise ValueError(f"fmt must be a string, got {type(fmt).__name__}")
    ext = fmt.strip().lower().lstrip(".")
    if ext not in SUPPORTED_FORMATS:
        raise ValueError(f"Unsupported mesh format {fmt!r}; expected one of {sorted(SUPPORTED_FORMATS)}")

    gt = build_crown_phantom_geometry(
        occlusal_gap_mm=occlusal_gap_mm,
        proximal_gap_mm=proximal_gap_mm,
        include_adjacent=include_adjacent,
    )

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    crown_path = out_path / f"crown_r46.{ext}"
    opposing_path = out_path / f"opposing_r16.{ext}"
    _write_mesh_file(crown_path, gt["crown_vertices"], gt["crown_faces"], fmt=ext, name="crown_r46")
    _write_mesh_file(opposing_path, gt["opposing_vertices"], gt["opposing_faces"], fmt=ext, name="opposing_r16")

    mesial_path: Path | None = None
    distal_path: Path | None = None
    if include_adjacent:
        assert gt["mesial_vertices"] is not None and gt["mesial_faces"] is not None
        assert gt["distal_vertices"] is not None and gt["distal_faces"] is not None
        mesial_path = out_path / f"mesial_r45.{ext}"
        distal_path = out_path / f"distal_r47.{ext}"
        _write_mesh_file(mesial_path, gt["mesial_vertices"], gt["mesial_faces"], fmt=ext, name="mesial_r45")
        _write_mesh_file(distal_path, gt["distal_vertices"], gt["distal_faces"], fmt=ext, name="distal_r47")

    gt["format"] = ext
    gt["crown_path"] = crown_path
    gt["opposing_path"] = opposing_path
    gt["mesial_path"] = mesial_path
    gt["distal_path"] = distal_path
    return gt
