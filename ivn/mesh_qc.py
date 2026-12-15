"""F01 — QC mesh IOS/bite. WP-01b (giao implementation agent). Hợp đồng: tests/contracts/test_wp01b_mesh_qc.py.

Ngưỡng kích thước cung răng cho phát hiện sai đơn vị (`MIN_ARCH_EXTENT_MM`, `MAX_ARCH_EXTENT_MM`)
được đánh dấu ``THAM_SO_MO``:
- Cơ sở hình học/giải phẫu tham chiếu: cung răng người trưởng thành điển hình rộng ~45–65 mm,
  dài ~40–60 mm (quét một phần cung/quadrant IOS thường ≥ 20 mm; toàn hàm kèm nền mẫu ≤ 150 mm).
  Ngược lại, dữ liệu xuất nhầm đơn vị rơi xa khoảng này: mét (~0.05), inch (~2.0), cm (~5.0),
  micromet (~50000).
- ``THAM_SO_MO``: biên chính xác [15.0, 200.0] mm chưa được hiệu chuẩn trên bộ máy scan IOS của
  phòng khám (đặc biệt với ca quét cục bộ rất nhỏ 1–2 răng); cho phép truyền tham số biên tường
  minh khi đã có cấu hình được duyệt.

Không tự sửa hoặc tự nhân hệ số đơn vị — chỉ kiểm tra và fail closed bằng ``MeshError``.
"""
from __future__ import annotations

import numpy as np

# THAM_SO_MO: biên phát hiện đơn vị cung răng IOS/bite (mm), cần hiệu chuẩn trên máy scan phòng khám.
MIN_ARCH_EXTENT_MM: float = 15.0
MAX_ARCH_EXTENT_MM: float = 200.0
DEFAULT_AREA_TOL_MM2: float = 1e-12


class MeshError(Exception):
    pass


def _validate_vertices(vertices: np.ndarray, *, min_count: int = 1) -> np.ndarray:
    raw = np.asarray(vertices)
    if raw.dtype == bool:
        raise MeshError("vertices không được có kiểu bool")
    try:
        v = np.asarray(raw, dtype=float)
    except (TypeError, ValueError) as exc:
        raise MeshError(f"vertices không thể chuyển sang mảng số thực: {exc}") from exc
    if v.ndim != 2 or v.shape[1] != 3:
        raise MeshError(f"vertices phải có shape (N, 3), nhận {v.shape}")
    if len(v) < min_count:
        raise MeshError(f"Mesh cần ít nhất {min_count} đỉnh, nhận {len(v)}")
    if not np.all(np.isfinite(v)):
        raise MeshError("vertices chứa giá trị NaN hoặc vô cực")
    return v


def _validate_faces(faces: np.ndarray, n_vertices: int) -> np.ndarray:
    f = np.asarray(faces)
    if f.ndim != 2 or f.shape[1] != 3:
        raise MeshError(f"faces phải có shape (M, 3), nhận {f.shape}")
    if len(f) == 0:
        raise MeshError("Mesh rỗng: không có tam giác (faces)")
    if f.dtype == bool or not np.issubdtype(f.dtype, np.integer):
        raise MeshError(f"faces phải có kiểu số nguyên, nhận dtype={f.dtype}")
    if int(f.min()) < 0 or int(f.max()) >= n_vertices:
        raise MeshError(f"Chỉ số đỉnh trong faces nằm ngoài khoảng [0, {n_vertices - 1}]")
    return f.astype(np.int64, copy=False)


def _count_non_manifold_edges(faces: np.ndarray, n_vertices: int) -> int:
    """Đếm số cạnh vô hướng được chia sẻ bởi > 2 tam giác có 3 đỉnh phân biệt."""
    distinct = (faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 0] != faces[:, 2])
    valid_faces = faces[distinct]
    if len(valid_faces) == 0:
        return 0
    e01 = valid_faces[:, [0, 1]]
    e12 = valid_faces[:, [1, 2]]
    e20 = valid_faces[:, [2, 0]]
    edges = np.concatenate((e01, e12, e20), axis=0)
    edges = np.sort(edges, axis=1)
    if n_vertices < (1 << 32):
        keys = (edges[:, 0].astype(np.uint64) << np.uint64(32)) | edges[:, 1].astype(np.uint64)
        _, counts = np.unique(keys, return_counts=True)
    else:
        _, counts = np.unique(edges, axis=0, return_counts=True)
    return int(np.sum(counts > 2))


def check_units(
    vertices: np.ndarray,
    *,
    min_extent_mm: float = MIN_ARCH_EXTENT_MM,
    max_extent_mm: float = MAX_ARCH_EXTENT_MM,
) -> str:
    """Trả 'mm' nếu kích thước cung răng hợp lý; raise MeshError nếu nghi mét/inch/cm/µm. Không tự sửa.

    Biên mặc định (`MIN_ARCH_EXTENT_MM`, `MAX_ARCH_EXTENT_MM`) là ``THAM_SO_MO`` (xem docstring module).
    """
    if not (np.isfinite(min_extent_mm) and np.isfinite(max_extent_mm) and 0 < min_extent_mm < max_extent_mm):
        raise MeshError(f"Biên kiểm tra đơn vị không hợp lệ: [{min_extent_mm}, {max_extent_mm}]")
    v = _validate_vertices(vertices, min_count=2)
    extents = v.max(axis=0) - v.min(axis=0)
    max_extent = float(extents.max())
    if max_extent <= 0.0:
        raise MeshError("Mesh suy biến về một điểm (kích thước = 0) — không thể xác minh đơn vị")
    if max_extent < min_extent_mm:
        raise MeshError(
            f"Kích thước tối đa {max_extent:.4g} < {min_extent_mm:g} mm cho cung răng — nghi sai đơn vị (mét/inch/cm)"
        )
    if max_extent > max_extent_mm:
        raise MeshError(
            f"Kích thước tối đa {max_extent:.4g} > {max_extent_mm:g} mm cho cung răng — nghi sai đơn vị (micromet)"
        )
    return "mm"


def check_mesh(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    area_tol_mm2: float = DEFAULT_AREA_TOL_MM2,
) -> dict:
    """Kiểm tra hình học/tô-pô lưới tam giác (thuần numpy, không tự sửa).

    Trả dict:
        {
            'n_vertices': int,
            'n_faces': int,
            'degenerate_faces': int,
            'non_manifold_edges': int,
            'bbox_mm': {'min': [x, y, z], 'max': [x, y, z], 'size': [dx, dy, dz]},
            'ok': bool,
        }
    """
    if not (np.isfinite(area_tol_mm2) and area_tol_mm2 >= 0):
        raise MeshError(f"area_tol_mm2 phải >= 0 và hữu hạn, nhận {area_tol_mm2!r}")

    v = _validate_vertices(vertices, min_count=3)
    f = _validate_faces(faces, len(v))

    # Mặt suy biến: trùng chỉ số đỉnh hoặc diện tích tam giác <= area_tol_mm2
    dup_idx = (f[:, 0] == f[:, 1]) | (f[:, 1] == f[:, 2]) | (f[:, 0] == f[:, 2])
    v0 = v[f[:, 0]]
    v1 = v[f[:, 1]]
    v2 = v[f[:, 2]]
    areas = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
    degenerate_faces = int(np.sum(dup_idx | (areas <= area_tol_mm2)))

    non_manifold_edges = _count_non_manifold_edges(f, len(v))

    v_min = v.min(axis=0)
    v_max = v.max(axis=0)
    v_size = v_max - v_min
    bbox_mm = {
        "min": [float(x) for x in v_min],
        "max": [float(x) for x in v_max],
        "size": [float(x) for x in v_size],
    }

    ok = (degenerate_faces == 0) and (non_manifold_edges == 0)
    return {
        "n_vertices": int(len(v)),
        "n_faces": int(len(f)),
        "degenerate_faces": degenerate_faces,
        "non_manifold_edges": non_manifold_edges,
        "bbox_mm": bbox_mm,
        "ok": ok,
    }


def _component_closed_orientation(
    v: np.ndarray,
    f: np.ndarray,
    topo: object,
) -> tuple[str, bool | None, list[float] | None, int]:
    """Kiểm tra hướng từng thành phần vỏ kín độc lập (kể cả khi lưới có kèm thành phần hở).

    Trả ``(orientation_status, positive_signed_volume, component_signed_volumes, n_inverted_components)``.
    Luôn duyệt mọi thành phần liên thông kín (mọi cạnh có đúng 2 mặt hướng nhất quán) để phát hiện
    vỏ kín có thể tích âm ngay cả khi lưới tổng có thành phần hở (không bị ẩn sau ``OPEN_UNVERIFIED``).
    """
    from ivn.mesh_ops import _build_edge_table, _face_labels, _signed_volume

    distinct = (f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])
    fv = f[distinct]
    if len(fv) == 0:
        return "OPEN_UNVERIFIED", None, None, 0

    ncomp = int(topo.n_components)  # type: ignore[attr-defined]
    if ncomp <= 1:
        if not topo.is_oriented:  # type: ignore[attr-defined]
            return "INCONSISTENT", None, None, 0
        if topo.signed_volume is None:  # type: ignore[attr-defined]
            return "OPEN_UNVERIFIED", None, None, 0
        total_vol = float(topo.signed_volume)  # type: ignore[attr-defined]
        if total_vol > 0.0:
            return "POSITIVE_OUTWARD", True, [total_vol], 0
        return "INVERTED_NEGATIVE_VOLUME", False, [total_vol], 1

    et = _build_edge_table(fv, len(v))
    ncomp_actual, lab = _face_labels(et)
    edge_first_half = et.order[et.group_start]
    edge_comp = lab[edge_first_half // 3]
    is_two = et.group_count == 2
    bad_edge = et.group_count != 2
    if np.any(is_two):
        two_starts = et.group_start[is_two]
        h0 = et.order[two_starts]
        h1 = et.order[two_starts + 1]
        incons_two = et.a[h0] == et.a[h1]
        if np.any(incons_two):
            two_indices = np.flatnonzero(is_two)
            bad_edge[two_indices[incons_two]] = True

    comp_has_bad_edge = np.zeros(ncomp_actual, dtype=bool)
    if np.any(bad_edge):
        comp_has_bad_edge[edge_comp[bad_edge]] = True

    comp_vols: list[float] = []
    comp_mins: list[np.ndarray] = []
    comp_maxs: list[np.ndarray] = []
    for cid in range(ncomp_actual):
        if comp_has_bad_edge[cid]:
            continue
        fc = fv[lab == cid]
        if len(fc) == 0:
            continue
        comp_vols.append(float(_signed_volume(v, fc)))
        pts_c = v[np.unique(fc)]
        comp_mins.append(pts_c.min(axis=0))
        comp_maxs.append(pts_c.max(axis=0))

    n_closed = len(comp_vols)
    n_neg = sum(1 for vol in comp_vols if vol <= 0.0)

    if not topo.is_oriented:  # type: ignore[attr-defined]
        return "INCONSISTENT", None, comp_vols or None, n_neg
    if topo.signed_volume is None:  # type: ignore[attr-defined]
        if n_neg > 0:
            return "OPEN_WITH_INVERTED_CLOSED_COMPONENT", False, comp_vols, n_neg
        return "OPEN_UNVERIFIED", None, comp_vols or None, 0

    def _bbox_contains(o_min: np.ndarray, o_max: np.ndarray, i_min: np.ndarray, i_max: np.ndarray) -> bool:
        return bool(np.all(o_min <= i_min) and np.all(o_max >= i_max))

    if n_closed == 0:
        return "OPEN_UNVERIFIED", None, None, 0
    if n_neg == n_closed:
        return "INVERTED_NEGATIVE_VOLUME", False, comp_vols, n_neg

    n_exterior_inverted = 0
    has_nested_candidate = False
    for i in range(n_closed):
        vi = comp_vols[i]
        if vi <= 0.0:
            inside_larger_pos = any(
                j != i
                and comp_vols[j] > abs(vi)
                and _bbox_contains(comp_mins[j], comp_maxs[j], comp_mins[i], comp_maxs[i])
                for j in range(n_closed)
            )
            if inside_larger_pos:
                has_nested_candidate = True
            else:
                n_exterior_inverted += 1
        else:
            inside_larger_pos = any(
                j != i
                and comp_vols[j] > vi
                and _bbox_contains(comp_mins[j], comp_maxs[j], comp_mins[i], comp_maxs[i])
                for j in range(n_closed)
            )
            if inside_larger_pos:
                has_nested_candidate = True

    if n_exterior_inverted > 0:
        return "MIXED_COMPONENT_ORIENTATION", False, comp_vols, n_neg
    if has_nested_candidate:
        return "NESTED_OR_UNDETERMINED", False, comp_vols, n_neg
    return "POSITIVE_OUTWARD", True, comp_vols, 0


def summarize_mesh_qc(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    area_tol_mm2: float = DEFAULT_AREA_TOL_MM2,
    check_self_intersections: bool = True,
    self_intersection_check_patch: bool = True,
    self_intersection_backend: str = "auto",
) -> dict:
    """Tổng hợp đầy đủ QC lưới: ``check_mesh`` + topology (Euler, biên, thành phần, diện tích/thể tích) + tự giao.

    Không tự sửa lưới, không đổi đơn vị và không nới lỏng ``ok``. Khi ``check_self_intersections=False``,
    trường ``self_intersections`` và ``self_intersection_pairs`` trả ``None`` (không bao giờ trả 0 giả).
    """
    from ivn.mesh_ops import mesh_topology_report

    base = check_mesh(vertices, faces, area_tol_mm2=area_tol_mm2)
    v = _validate_vertices(vertices, min_count=3)
    f = _validate_faces(faces, len(v))
    topo = mesh_topology_report(v, f, area_tol_mm2=area_tol_mm2)

    si_count: int | None = None
    si_pairs: list[list[int]] | None = None
    if check_self_intersections:
        from ivn.mesh_selfint import self_intersections as _self_intersections

        try:
            res = _self_intersections(
                v,
                f,
                check_patch=self_intersection_check_patch,
                backend=self_intersection_backend,
                return_pairs=True,
            )
        except MeshError:
            raise
        except Exception as exc:
            raise MeshError(f"Lỗi backend kiểm tra tự giao: {exc}") from exc

        if not isinstance(res, tuple) or len(res) != 3 or res[2] is None:
            raise MeshError("Backend kiểm tra tự giao phải trả đúng bộ 3 (count, coplanar, pairs)")

        def _strict_nonneg_int(val: object, label: str) -> int:
            if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, np.integer)):
                raise MeshError(f"{label} không hợp lệ từ backend tự giao: {val!r}")
            ival = int(val)
            if ival < 0:
                raise MeshError(f"{label} âm không hợp lệ từ backend tự giao: {ival}")
            return ival

        n_faces_total = int(len(f))
        max_face_pairs = n_faces_total * (n_faces_total - 1) // 2
        si_count = _strict_nonneg_int(res[0], "Số cặp tự giao")
        coplanar_count = _strict_nonneg_int(res[1], "Số cặp ứng viên đồng phẳng")
        if si_count > max_face_pairs:
            raise MeshError(
                f"Số cặp tự giao vượt giới hạn tối đa C({n_faces_total}, 2)={max_face_pairs}: {si_count}"
            )
        if coplanar_count > max_face_pairs:
            raise MeshError(
                f"Số cặp đồng phẳng vượt giới hạn tối đa C({n_faces_total}, 2)={max_face_pairs}: {coplanar_count}"
            )

        pairs_raw = res[2]
        if isinstance(pairs_raw, np.ndarray):
            if pairs_raw.dtype == bool or pairs_raw.dtype.kind == "b":
                raise MeshError(f"Mảng chỉ số cặp tự giao không được chứa bool (dtype={pairs_raw.dtype})")
            if pairs_raw.dtype == object:
                for elem in pairs_raw.flat:
                    if isinstance(elem, (bool, np.bool_)) or not isinstance(elem, (int, np.integer)):
                        raise MeshError(f"Phần tử chỉ số cặp tự giao không hợp lệ: {elem!r}")
            raw_pairs = pairs_raw
        elif isinstance(pairs_raw, (list, tuple)):
            checked_rows: list[tuple[int, int]] = []
            for row in pairs_raw:
                if isinstance(row, np.ndarray):
                    if row.ndim != 1 or len(row) != 2 or row.dtype == bool or row.dtype.kind not in "iu":
                        raise MeshError("Mỗi phần tử cặp tự giao phải gồm đúng 2 số nguyên (không phải bool)")
                    r0, r1 = int(row[0]), int(row[1])
                elif isinstance(row, (list, tuple)) and len(row) == 2:
                    r0 = _strict_nonneg_int(row[0], "Chỉ số mặt đầu trong cặp tự giao")
                    r1 = _strict_nonneg_int(row[1], "Chỉ số mặt thứ hai trong cặp tự giao")
                else:
                    raise MeshError("Mỗi phần tử cặp tự giao phải gồm đúng 2 chỉ số mặt")
                checked_rows.append((r0, r1))
            raw_pairs = np.asarray(checked_rows, dtype=np.int64).reshape(len(checked_rows), 2)
        else:
            raise MeshError(f"Mảng chỉ số cặp tự giao không đúng kiểu: {type(pairs_raw).__name__}")

        if raw_pairs.size == 0:
            if raw_pairs.ndim not in (1, 2) or (raw_pairs.ndim == 2 and raw_pairs.shape[1] != 2):
                raise MeshError(f"Mảng cặp tự giao rỗng sai shape: {raw_pairs.shape}")
            si_pairs = []
        else:
            if raw_pairs.ndim != 2 or raw_pairs.shape[1] != 2:
                raise MeshError(f"Mảng cặp tự giao phải có shape (K, 2), nhận {raw_pairs.shape}")
            if raw_pairs.dtype == bool or raw_pairs.dtype.kind not in "iu":
                raise MeshError(f"Mảng chỉ số cặp tự giao phải là số nguyên, nhận dtype={raw_pairs.dtype}")
            pairs_i64 = np.asarray(raw_pairs, dtype=np.int64)
            if int(pairs_i64.min()) < 0 or int(pairs_i64.max()) >= n_faces_total:
                raise MeshError("Chỉ số mặt trong cặp tự giao nằm ngoài phạm vi số mặt")
            if bool(np.any(pairs_i64[:, 0] == pairs_i64[:, 1])):
                raise MeshError("Cặp tự giao không hợp lệ (hai chỉ số mặt trùng nhau)")
            canonical_set = {
                (min(int(p[0]), int(p[1])), max(int(p[0]), int(p[1]))) for p in pairs_i64
            }
            if len(canonical_set) != len(pairs_i64):
                raise MeshError("Mảng cặp tự giao chứa phần tử trùng lặp")
            si_pairs = [[a, b] for a, b in sorted(canonical_set)]

        if len(si_pairs) != si_count:
            raise MeshError(
                f"Dữ liệu tự giao mâu thuẫn từ backend: count={si_count} nhưng len(pairs)={len(si_pairs)}"
            )

    units_warning: str | None = None
    try:
        units_status = check_units(v)
    except MeshError as exc:
        units_status = "WARNING_OUT_OF_ARCH_RANGE"
        units_warning = str(exc)

    signed_volume = None if topo.signed_volume is None else float(topo.signed_volume)
    orientation_status, positive_signed_volume, component_signed_volumes, n_inverted_components = (
        _component_closed_orientation(v, f, topo)
    )

    units_verified_mm = bool(units_status == "mm")
    geometry_manifold_ok = bool(
        base["ok"]
        and topo.is_closed_manifold
        and (orientation_status == "POSITIVE_OUTWARD")
        and bool(positive_signed_volume)
        and (si_count == 0 if si_count is not None else False)
    )
    cad_blockers: list[str] = []
    if base["degenerate_faces"] > 0:
        cad_blockers.append(f"{base['degenerate_faces']} mặt suy biến")
    if base["non_manifold_edges"] > 0:
        cad_blockers.append(f"{base['non_manifold_edges']} cạnh non-manifold")
    if topo.n_nonmanifold_vertices > 0:
        cad_blockers.append(f"{topo.n_nonmanifold_vertices} đỉnh non-manifold (đỉnh thắt: {topo.n_pinch_vertices})")
    if not topo.is_watertight:
        cad_blockers.append(f"lưới hở ({topo.n_boundary_edges} cạnh biên)")
    if orientation_status == "INCONSISTENT":
        cad_blockers.append(f"hướng mặt mâu thuẫn ({topo.n_inconsistent_edges} cạnh)")
    elif orientation_status == "INVERTED_NEGATIVE_VOLUME":
        cad_blockers.append("thể tích có dấu âm (đảo hướng mặt)")
    elif orientation_status == "MIXED_COMPONENT_ORIENTATION":
        cad_blockers.append(
            f"có {n_inverted_components}/{topo.n_components} vỏ kín bị đảo hướng (thể tích thành phần âm)"
        )
    elif orientation_status == "OPEN_WITH_INVERTED_CLOSED_COMPONENT":
        cad_blockers.append(
            f"lưới có kèm {n_inverted_components} vỏ kín bị đảo hướng (thể tích thành phần âm)"
        )
    elif orientation_status == "NESTED_OR_UNDETERMINED":
        cad_blockers.append("nhiều vỏ kín có hộp bao chồng lấn — chưa phân giải quan hệ chứa nhau (UNDETERMINED)")
    if si_count is None:
        cad_blockers.append("chưa kiểm tra tự giao (si=None)")
    elif si_count > 0:
        cad_blockers.append(f"{si_count} cặp mặt tự giao")
    if not units_verified_mm:
        cad_blockers.append("cảnh báo đơn vị / kích thước AABB ngoài miền cung răng (15–200 mm)")

    strict_cad_ok = bool(geometry_manifold_ok and units_verified_mm)
    return {
        "n_vertices": int(base["n_vertices"]),
        "n_referenced_vertices": int(topo.n_referenced_vertices),
        "n_unreferenced_vertices": int(topo.n_unreferenced_vertices),
        "n_duplicate_vertices": int(topo.n_duplicate_vertices),
        "n_faces": int(base["n_faces"]),
        "n_edges": int(topo.n_edges),
        "degenerate_faces": int(base["degenerate_faces"]),
        "non_manifold_edges": int(base["non_manifold_edges"]),
        "non_manifold_vertices": int(topo.n_nonmanifold_vertices),
        "pinch_vertices": int(topo.n_pinch_vertices),
        "inconsistent_edges": int(topo.n_inconsistent_edges),
        "n_boundary_edges": int(topo.n_boundary_edges),
        "n_boundary_loops": int(len(topo.boundary_loops)),
        "n_components": int(topo.n_components),
        "euler_characteristic": int(topo.euler_characteristic),
        "genus": None if topo.genus is None else int(topo.genus),
        "is_watertight": bool(topo.is_watertight),
        "is_oriented": bool(topo.is_oriented),
        "is_closed_manifold": bool(topo.is_closed_manifold),
        "positive_signed_volume": positive_signed_volume,
        "orientation_status": orientation_status,
        "component_signed_volumes_mm3": component_signed_volumes,
        "n_inverted_components": int(n_inverted_components),
        "surface_area_mm2": float(topo.surface_area),
        "signed_volume_mm3": signed_volume,
        "self_intersections": si_count,
        "self_intersection_pairs": si_pairs,
        "bbox_mm": base["bbox_mm"],
        "units_mm_status": units_status,
        "units_verified_mm": units_verified_mm,
        "units_warning": units_warning,
        "ok": bool(base["ok"]),
        "geometry_manifold_ok": geometry_manifold_ok,
        "strict_cad_ok": strict_cad_ok,
        "cad_blockers": cad_blockers,
    }
