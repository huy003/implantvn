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

from collections.abc import Iterable as _TopIterable, Mapping as _TopMapping

import numpy as np

from ivn.phi_f06_guard import PhiF06GuardError, validate_clean_identifier, validate_pseudonymous_id

# THAM_SO_MO: biên phát hiện đơn vị cung răng IOS/bite (mm), cần hiệu chuẩn trên máy scan phòng khám.
MIN_ARCH_EXTENT_MM: float = 15.0
MAX_ARCH_EXTENT_MM: float = 200.0
DEFAULT_AREA_TOL_MM2: float = 1e-12
_MAX_SAFE_MESH_ABS_COORD: float = 1e100


class MeshError(Exception):
    pass


def _strict_mesh_scalar_float(val: object, name: str) -> float:
    if isinstance(val, (bool, np.bool_)):
        raise MeshError(f"{name} không được có kiểu bool")
    if isinstance(val, np.ndarray):
        if val.ndim != 0 or val.dtype == bool or val.dtype.kind == "b":
            raise MeshError(f"{name} phải là số thực vô hướng (không phải bool/mảng)")
        val = val.item()
        if isinstance(val, (bool, np.bool_)):
            raise MeshError(f"{name} không được có kiểu bool")
    if not isinstance(val, (int, float, np.integer, np.floating)):
        raise MeshError(f"{name} phải là số thực hữu hạn")
    try:
        out = float(val)
    except (TypeError, ValueError, OverflowError):
        raise MeshError(f"{name} vượt phạm vi float64 hoặc không hợp lệ") from None
    if not np.isfinite(out):
        raise MeshError(f"{name} phải là số thực hữu hạn")
    return out


def _seq_has_bool_or_bad_container(obj: object, *, _depth: int = 0) -> bool:
    if _depth > 8:
        raise MeshError("Dữ liệu mảng lồng quá sâu")
    if isinstance(obj, (bool, np.bool_)):
        return True
    if isinstance(obj, np.ndarray):
        if obj.dtype == bool or obj.dtype.kind == "b":
            return True
        if obj.dtype == object:
            return any(_seq_has_bool_or_bad_container(x, _depth=_depth + 1) for x in obj.flat)
        return False
    if isinstance(obj, (str, bytes, bytearray, memoryview, _TopMapping, set, frozenset)):
        raise MeshError("Dữ liệu đỉnh/mặt không nhận chuỗi, dict hoặc tập hợp không có thứ tự")
    if isinstance(obj, _TopIterable):
        return any(_seq_has_bool_or_bad_container(x, _depth=_depth + 1) for x in obj)
    return False


def _materialize_non_array(obj: object) -> object:
    if isinstance(obj, np.ndarray):
        return obj
    if isinstance(obj, (bool, np.bool_, str, bytes, bytearray, memoryview, _TopMapping, set, frozenset)):
        raise MeshError("Dữ liệu đỉnh/mặt phải là mảng 2 chiều hợp lệ")
    if isinstance(obj, (list, tuple)):
        return obj
    if isinstance(obj, _TopIterable):
        rows = []
        for row in obj:
            if isinstance(row, (list, tuple, np.ndarray)):
                rows.append(row)
            elif isinstance(row, (bool, np.bool_, str, bytes, bytearray, memoryview, _TopMapping, set, frozenset)):
                raise MeshError("Mỗi hàng dữ liệu đỉnh/mặt phải gồm đúng 3 số")
            elif isinstance(row, _TopIterable):
                rows.append(list(row))
            else:
                rows.append(row)
        return rows
    raise MeshError("Dữ liệu đỉnh/mặt phải là mảng 2 chiều hợp lệ")


def _validate_vertices(vertices: np.ndarray, *, min_count: int = 1) -> np.ndarray:
    mat = _materialize_non_array(vertices)
    if _seq_has_bool_or_bad_container(mat):
        raise MeshError("vertices không được chứa giá trị kiểu bool")
    try:
        raw = np.asarray(mat)
    except (TypeError, ValueError, OverflowError) as exc:
        raise MeshError(f"vertices không hợp lệ: {exc}") from exc
    if raw.dtype == bool or raw.dtype.kind == "b":
        raise MeshError("vertices không được có kiểu bool")
    try:
        v = np.asarray(raw, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise MeshError(f"vertices không thể chuyển sang mảng số thực: {exc}") from exc
    if v.ndim != 2 or v.shape[1] != 3:
        raise MeshError(f"vertices phải có shape (N, 3), nhận {v.shape}")
    if len(v) < min_count:
        raise MeshError(f"Mesh cần ít nhất {min_count} đỉnh, nhận {len(v)}")
    if not np.all(np.isfinite(v)):
        raise MeshError("vertices chứa giá trị NaN hoặc vô cực")
    if float(np.max(np.abs(v))) > _MAX_SAFE_MESH_ABS_COORD:
        raise MeshError("vertices vượt giới hạn số học an toàn (|x| <= 1e100)")
    return v


def _validate_faces(faces: np.ndarray, n_vertices: int) -> np.ndarray:
    mat = _materialize_non_array(faces)
    if _seq_has_bool_or_bad_container(mat):
        raise MeshError("faces không được chứa giá trị kiểu bool")
    try:
        f = np.asarray(mat)
    except (TypeError, ValueError, OverflowError) as exc:
        raise MeshError(f"faces không hợp lệ: {exc}") from exc
    if f.ndim != 2 or f.shape[1] != 3:
        raise MeshError(f"faces phải có shape (M, 3), nhận {f.shape}")
    if len(f) == 0:
        raise MeshError("Mesh rỗng: không có tam giác (faces)")
    if f.dtype == bool or f.dtype.kind == "b":
        raise MeshError(f"faces phải có kiểu số nguyên, nhận dtype={f.dtype}")
    if f.dtype == object:
        for elem in f.flat:
            if isinstance(elem, (bool, np.bool_)) or not isinstance(elem, (int, np.integer)):
                raise MeshError("faces phải gồm các số nguyên hợp lệ")
        try:
            f = np.asarray(f, dtype=np.int64)
        except (TypeError, ValueError, OverflowError) as exc:
            raise MeshError(f"Chỉ số đỉnh trong faces vượt giới hạn int64: {exc}") from exc
    elif not np.issubdtype(f.dtype, np.integer):
        raise MeshError(f"faces phải có kiểu số nguyên, nhận dtype={f.dtype}")
    if int(f.min()) < 0 or int(f.max()) >= n_vertices:
        raise MeshError(f"Chỉ số đỉnh trong faces nằm ngoài khoảng [0, {n_vertices - 1}]")
    try:
        return f.astype(np.int64, copy=False)
    except OverflowError as exc:
        raise MeshError(f"Chỉ số đỉnh trong faces vượt giới hạn int64: {exc}") from exc


def _find_coincident_vertex_pairs(uniq_v: np.ndarray, query_r: float) -> np.ndarray:
    """Tìm mọi cặp chỉ số (i < j) trong ``uniq_v`` có khoảng cách Euclid <= ``query_r``."""
    try:
        from scipy.spatial import cKDTree

        try:
            pairs = cKDTree(uniq_v).query_pairs(r=query_r, output_type="ndarray")
        except (ValueError, OverflowError, FloatingPointError):
            raise MeshError("tọa độ lưới tràn giới hạn số học khi tìm đỉnh trùng") from None
    except ImportError:
        cell = query_r * 2.0
        if not np.isfinite(cell) or cell <= 0.0:
            raise MeshError("dung sai hàn đỉnh không hữu hạn")
        origin_v = uniq_v.min(axis=0)
        with np.errstate(over="ignore", invalid="ignore"):
            rel_v = uniq_v - origin_v
        if not bool(np.all(np.isfinite(rel_v))):
            raise MeshError("tọa độ lưới tràn giới hạn số học khi tìm đỉnh trùng")
        pair_set: set[tuple[int, int]] = set()
        for sx in (0.0, 0.5):
            for sy in (0.0, 0.5):
                for sz in (0.0, 0.5):
                    shift = np.array([sx, sy, sz], dtype=np.float64) * cell
                    with np.errstate(over="ignore", invalid="ignore"):
                        qf = np.floor((rel_v + shift) / cell)
                    if not bool(np.all(np.isfinite(qf))) or float(np.max(np.abs(qf))) >= float(1 << 62):
                        raise MeshError("tọa độ lưới vượt giới hạn chỉ số lưới băm khi hàn đỉnh")
                    q = qf.astype(np.int64)
                    order = np.lexsort((q[:, 2], q[:, 1], q[:, 0]))
                    qs = q[order]
                    same = np.all(qs[1:] == qs[:-1], axis=1)
                    if not bool(np.any(same)):
                        continue
                    breaks = np.flatnonzero(~same) + 1
                    starts = np.concatenate(([0], breaks))
                    ends = np.concatenate((breaks, [len(order)]))
                    for s_i, e_i in zip(starts, ends):
                        if e_i - s_i < 2:
                            continue
                        grp = order[s_i:e_i]
                        for a_pos in range(len(grp)):
                            ia = int(grp[a_pos])
                            for b_pos in range(a_pos + 1, len(grp)):
                                ib = int(grp[b_pos])
                                with np.errstate(over="ignore", invalid="ignore"):
                                    d_ab = float(np.linalg.norm(uniq_v[ia] - uniq_v[ib]))
                                if not np.isfinite(d_ab):
                                    raise MeshError("khoảng cách giữa các đỉnh không hữu hạn")
                                if d_ab <= query_r:
                                    pair_set.add((min(ia, ib), max(ia, ib)))
        pairs = np.asarray(sorted(pair_set), dtype=np.int64) if pair_set else np.empty((0, 2), dtype=np.int64)
    return pairs


def _weld_vertex_clusters(v: np.ndarray, tol: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Gom cụm các đỉnh trùng/gần trùng trong ``tol``; trả ``(uniq_v, cluster_root_per_v, n_uniq)``."""
    uniq_v, inv_exact = np.unique(v, axis=0, return_inverse=True)
    n_uniq = int(len(uniq_v))
    if n_uniq <= 1 or not np.isfinite(tol) or tol <= 0.0:
        return uniq_v, inv_exact.astype(np.int64, copy=False), np.arange(n_uniq, dtype=np.int64)

    query_r = tol * (1.0 + 1e-12)
    if not np.isfinite(query_r) or query_r <= 0.0:
        raise MeshError("dung sai hàn đỉnh không hữu hạn")

    pairs = _find_coincident_vertex_pairs(uniq_v, query_r)
    if len(pairs) == 0:
        return uniq_v, inv_exact.astype(np.int64, copy=False), np.arange(n_uniq, dtype=np.int64)

    with np.errstate(over="ignore", invalid="ignore"):
        dists = np.linalg.norm(uniq_v[pairs[:, 0]] - uniq_v[pairs[:, 1]], axis=1)
    if not bool(np.all(np.isfinite(dists))):
        raise MeshError("khoảng cách giữa các đỉnh không hữu hạn khi hàn đỉnh")
    pairs = pairs[dists <= query_r]
    if len(pairs) == 0:
        return uniq_v, inv_exact.astype(np.int64, copy=False), np.arange(n_uniq, dtype=np.int64)

    parent = np.arange(n_uniq, dtype=np.int64)

    def _find(x: int) -> int:
        root = x
        while int(parent[root]) != root:
            root = int(parent[root])
        cur = x
        while cur != root:
            nxt = int(parent[cur])
            parent[cur] = root
            cur = nxt
        return root

    touched: set[int] = set()
    for a_raw, b_raw in pairs:
        ai = int(a_raw)
        bi = int(b_raw)
        touched.add(ai)
        touched.add(bi)
        ra = _find(ai)
        rb = _find(bi)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb
    for idx in touched:
        _find(idx)

    return uniq_v, parent[inv_exact].astype(np.int64, copy=False), parent


def _weld_coincident_vertices_for_topology(v: np.ndarray, f: np.ndarray) -> tuple[np.ndarray, int]:
    """Hàn các đỉnh trùng/gần trùng trong phạm vi <= 1e-9 * max(1, extent) trước khi kiểm cạnh non-manifold.

    Wave20 P1-4: hàn trên tọa độ đã trừ tâm hai lượt (``v - two_pass_centroid(v)``) với dung sai chỉ phụ
    thuộc kích thước bao ``max_ext`` (không dùng ``max|v|``), nên ``check_mesh`` bất biến tịnh tiến SE(3)
    (dịch lưới +1000 mm không còn lật ``degenerate_faces`` / ``ok``).
    """
    v_min = v.min(axis=0)
    v_max = v.max(axis=0)
    with np.errstate(over="ignore", invalid="ignore"):
        max_abs = float(np.max(np.abs(v)))
        ext = v_max - v_min
    if not np.isfinite(max_abs) or max_abs > _MAX_SAFE_MESH_ABS_COORD or not bool(np.all(np.isfinite(ext))):
        raise MeshError("tọa độ lưới tràn giới hạn số học an toàn khi kiểm tra tô-pô")
    max_ext = float(np.max(ext))
    scale = max(1.0, max_ext)
    tol = 1e-9 * scale
    if not np.isfinite(tol):
        raise MeshError("dung sai hàn đỉnh không hữu hạn")

    with np.errstate(over="ignore", invalid="ignore"):
        v_rel = v - _pqc_two_pass_centroid(v)
    if not bool(np.all(np.isfinite(v_rel))):
        raise MeshError("tọa độ lưới trừ tâm không hữu hạn khi kiểm tra tô-pô")
    uniq_v, welded_map, _ = _weld_vertex_clusters(v_rel, tol)
    return welded_map[f].astype(np.int64, copy=False), int(len(uniq_v))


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
    min_ext_f = _strict_mesh_scalar_float(min_extent_mm, "min_extent_mm")
    max_ext_f = _strict_mesh_scalar_float(max_extent_mm, "max_extent_mm")
    if not (0.0 < min_ext_f < max_ext_f):
        raise MeshError(f"Biên kiểm tra đơn vị không hợp lệ: [{min_ext_f}, {max_ext_f}]")
    v = _validate_vertices(vertices, min_count=2)
    extents = v.max(axis=0) - v.min(axis=0)
    max_extent = float(extents.max())
    if max_extent <= 0.0:
        raise MeshError("Mesh suy biến về một điểm (kích thước = 0) — không thể xác minh đơn vị")
    if max_extent < min_ext_f:
        raise MeshError(
            f"Kích thước tối đa {max_extent:.4g} < {min_ext_f:g} mm cho cung răng — nghi sai đơn vị (mét/inch/cm)"
        )
    if max_extent > max_ext_f:
        raise MeshError(
            f"Kích thước tối đa {max_extent:.4g} > {max_ext_f:g} mm cho cung răng — nghi sai đơn vị (micromet)"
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
    tol_f = _strict_mesh_scalar_float(area_tol_mm2, "area_tol_mm2")
    if tol_f < 0.0:
        raise MeshError(f"area_tol_mm2 phải >= 0 và hữu hạn, nhận {tol_f!r}")

    v = _validate_vertices(vertices, min_count=3)
    f = _validate_faces(faces, len(v))
    f_welded, n_welded = _weld_coincident_vertices_for_topology(v, f)

    # Mặt suy biến: trùng chỉ số đỉnh (gốc hoặc sau hàn trùng <= 1e-9 * max(1, scale)) hoặc diện tích <= area_tol_mm2
    dup_idx = (f[:, 0] == f[:, 1]) | (f[:, 1] == f[:, 2]) | (f[:, 0] == f[:, 2])
    welded_dup = (
        (f_welded[:, 0] == f_welded[:, 1])
        | (f_welded[:, 1] == f_welded[:, 2])
        | (f_welded[:, 0] == f_welded[:, 2])
    )
    v0 = v[f[:, 0]]
    v1 = v[f[:, 1]]
    v2 = v[f[:, 2]]
    with np.errstate(over="ignore", invalid="ignore"):
        e1 = v1 - v0
        e2 = v2 - v0
        if not (bool(np.all(np.isfinite(e1))) and bool(np.all(np.isfinite(e2)))):
            raise MeshError("hiệu tọa độ cạnh tam giác không hữu hạn (tràn float64)")
        edge_scale = np.maximum(np.max(np.abs(e1), axis=1), np.max(np.abs(e2), axis=1))
        safe_scale = np.where(edge_scale > 0.0, edge_scale, 1.0)
        u1 = e1 / safe_scale[:, None]
        u2 = e2 / safe_scale[:, None]
        areas = 0.5 * np.linalg.norm(np.cross(u1, u2), axis=1) * (edge_scale * edge_scale)
    if not bool(np.all(np.isfinite(areas))):
        raise MeshError("diện tích tam giác không hữu hạn (tràn float64)")
    degenerate_faces = int(np.sum(dup_idx | welded_dup | (areas <= tol_f)))

    non_manifold_edges = _count_non_manifold_edges(f_welded, n_welded)

    v_min = v.min(axis=0)
    v_max = v.max(axis=0)
    with np.errstate(over="ignore", invalid="ignore"):
        v_size = v_max - v_min
    if not bool(np.all(np.isfinite(v_size))):
        raise MeshError("kích thước bounding box không hữu hạn (tràn float64)")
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


# =============================================================================
# V2-99 (BSP-M6/M8): SLA Surgical-Guide Printability & STL Mesh Integrity QC
# =============================================================================

import math as _math
import re as _re
import sys as _sys
import unicodedata as _unicodedata
from collections.abc import Iterable as _AbcIterable, Mapping as _AbcMapping
from dataclasses import dataclass as _dataclass, fields as _dc_fields
from typing import Any as _Any, List as _List, Optional as _Optional, Tuple as _Tuple

_PQC_MAX_ABS_COORD: float = 1e100
_PQC_MAX_PART_ID_LEN: int = 128
_PQC_ALLOWED_STATUSES = frozenset({"PASS", "FAIL"})
_PQC_FORBIDDEN_UNICODE_CATS = frozenset({"Cc", "Cf", "Zl", "Zp", "Cs", "Co", "Cn", "Mc", "Me"})
_PQC_DASH_MAP = {
    cp: "-" for cp in (0x2010, 0x2011, 0x2012, 0x2013, 0x2014, 0x2015, 0x2212, 0xFE58, 0xFE63, 0xFF0D)
}
_PQC_MIDDOT_MAP = {cp: "." for cp in (0x00B7, 0x0387, 0x2022, 0x2027, 0x2219, 0x22C5, 0x30FB, ord("="))}

PRINTABILITY_FAILURE_REASONS = frozenset(
    {
        "BOUNDARY_EDGES_EXCEEDED",
        "NON_MANIFOLD_EDGES_EXCEEDED",
        "NON_MANIFOLD_VERTICES_DETECTED",
        "INCONSISTENT_WINDING",
        "SELF_INTERSECTIONS_EXCEEDED",
        "MIN_EDGE_LENGTH_BELOW_THRESHOLD",
        "MAX_ASPECT_RATIO_EXCEEDED",
        "INVERTED_COMPONENT_VOLUME",
        "NESTED_CLOSED_SHELLS",
        "VOLUME_UNVERIFIABLE_OPEN_OR_NONMANIFOLD",
        "MIN_WALL_VOLUME_BELOW_THRESHOLD",
    }
)

_PQC_STD_NP_INT_TYPES = tuple(
    sorted(
        {
            np.int8,
            np.int16,
            np.int32,
            np.int64,
            np.uint8,
            np.uint16,
            np.uint32,
            np.uint64,
            np.intp,
            np.uintp,
            np.short,
            np.ushort,
            np.intc,
            np.uintc,
            np.longlong,
            np.ulonglong,
        },
        key=lambda t: t.__name__,
    )
)
_PQC_STD_NP_FLOAT_TYPES = tuple(
    sorted(
        {np.float16, np.float32, np.float64, np.longdouble},
        key=lambda t: t.__name__,
    )
)
_PQC_STD_NP_REAL_TYPES = _PQC_STD_NP_INT_TYPES + _PQC_STD_NP_FLOAT_TYPES

_PQC_PHI_PATH_RE = _re.compile(
    r"(?:[/\\]|(?<!\w)[A-Za-z]:|[~])",
    _re.IGNORECASE,
)
_PQC_PHI_EMAIL_RE = _re.compile(
    r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]+@(?P<dom>(?:[A-Za-z0-9-]+\.)+[A-Za-z]{2,})(?![A-Za-z0-9._%+-])"
)
_PQC_PHI_SUBSTR_RE = _re.compile(
    r"(?:"
    r"patient(?:[\s_.\-]*(?:name|birth[\s_.\-]*date|birth[\s_.\-]*time|id|birth|comments?|address|telephone))?"
    r"|other[\s_.\-]*patient(?:[\s_.\-]*(?:names?|ids?))?"
    r"|accession[\s_.\-]*number|accessionnumber"
    r"|requested[\s_.\-]*procedure[\s_.\-]*id|requestedprocedureid"
    r"|requested[\s_.\-]*procedure[\s_.\-]*description|requestedproceduredescription"
    r"|scheduled[\s_.\-]*procedure[\s_.\-]*step[\s_.\-]*id|scheduledprocedurestepid"
    r"|performed[\s_.\-]*procedure[\s_.\-]*step[\s_.\-]*id|performedprocedurestepid"
    r"|admission[\s_.\-]*id|admissionid"
    r"|admitting[\s_.\-]*diagnos\w*|admittingdiagnoses"
    r"|issuer[\s_.\-]*of[\s_.\-]*(?:admission|patient)[\s_.\-]*id|issuerofadmissionid|issuerofpatientid"
    r"|service[\s_.\-]*episode[\s_.\-]*id|serviceepisodeid"
    r"|study[\s_.\-]*(?:id|date|time)|studyid|studydate|studytime"
    r"|series[\s_.\-]*(?:date|time)|seriesdate|seriestime"
    r"|acquisition[\s_.\-]*(?:date|time)|acquisitiondate|acquisitiontime"
    r"|content[\s_.\-]*(?:date|time)|contentdate|contenttime"
    r"|study[\s_.\-]*instance[\s_.\-]*uid|studyinstanceuid"
    r"|series[\s_.\-]*instance[\s_.\-]*uid|seriesinstanceuid"
    r"|sop[\s_.\-]*instance[\s_.\-]*uid|sopinstanceuid"
    r"|frame[\s_.\-]*of[\s_.\-]*reference[\s_.\-]*uid|frameofreferenceuid"
    r"|institution[\s_.\-]*(?:name|address)|institutionname|institutionaddress"
    r"|institutional[\s_.\-]*department[\s_.\-]*name|institutionaldepartmentname"
    r"|referring[\s_.\-]*physician|referringphysician"
    r"|performing[\s_.\-]*physician|performingphysician"
    r"|requesting[\s_.\-]*physician|requestingphysician"
    r"|physicians?[\s_.\-]*of[\s_.\-]*record|physiciansofrecord"
    r"|name[\s_.\-]*of[\s_.\-]*physicians[\s_.\-]*reading[\s_.\-]*study|nameofphysiciansreadingstudy"
    r"|operators?[\s_.\-]*name|operatorsname"
    r"|reviewer[\s_.\-]*name|reviewername"
    r"|verifying[\s_.\-]*observer|verifyingobserver"
    r"|person[\s_.\-]*name|personname"
    r"|station[\s_.\-]*name|stationname"
    r"|device[\s_.\-]*serial|deviceserial"
    r"|medical[\s_.\-]*record|medicalrecord"
    r"|visit[\s_.\-]*comments?|visitcomments"
    r"|ethnic[\s_.\-]*group|ethnicgroup"
    r"|occupation"
    r"|military[\s_.\-]*rank|militaryrank"
    r"|branch[\s_.\-]*of[\s_.\-]*service|branchofservice"
    r"|birth[\s_.\-]*(?:date|time)"
    r"|benh[\s_.\-]*nhan"
    r"|ngay[\s_.\-]*sinh"
    r"|ho[\s_.\-]*va[\s_.\-]*ten"
    r"|(?:^|[\W_])ho[\s_.\-]+ten"
    r"|hovaten|hoten"
    r"|mat[\s_./\-]*do[\s_./\-]*xuong"
    r"|(?:do|gia[\s_./-]*tri|chi[\s_./-]*so)[\s_./-]*xam"
    r"|site[\s_./-]*hu(?![a-z])|d[\s_./-]*[1-5][\s_./-]*bone"
    r"|hounsfield|misch|lekholm|zarb|density|cort|trabec|mineral|bmd"
    r")",
    _re.IGNORECASE,
)
_PQC_DICOM_TAG_RE = _re.compile(
    r"(?<![0-9a-fA-F])(?:"
    r"\(?\s*(?:0002|0008|0010|0012|0018|0020|0028|0032|0038|0040|0042|0050|0054|0070|0088|0400|3006)\s*[,:]\s*[0-9a-fA-F]{4}\s*\)?"
    r"|(?:0002|0008|0010|0012|0018|0020|0028|0032|0038|0040|0042|0050|0054|0070|0088|0400|3006)[0-9a-fA-F]{4}"
    r")(?![0-9a-fA-F])"
)
_PQC_PHI_PREFIXED_CODE_RE = _re.compile(
    r"(?:DOB|MRN|CCCD|CMND|SDT|SSN)(?=\d|[:=_\-.\s\"'\]\)]|$)"
    r"|(?i:(?:dob|mrn|cccd|cmnd|sdt|ssn)(?=[:=]))"
    r"|[A-Z]{2,}BN(?=[:=])"
)
_PQC_PHI_SEP_UNIT_RE = _re.compile(
    r"(?i:(?:^|[\W_])(?:h[._\-\s]+u|g[._\-\s]+v|gr[ae]y[\s_.\-]*values?)(?:$|[\W_]))"
    r"|(?i:h\.u\.|g\.v\.)"
    r"|(?:H[._\-\s]+U|G[._\-\s]+V)(?:$|[\W_]|\d)"
    r"|(?i:[0-9]+[\s_.\-]*h[._\-\s]*u\.?(?:$|[\W_]))"
    r"|(?i:[0-9]+[\s_.\-]*g[._\-\s]*v\.?(?:$|[\W_]))"
    r"|(?i:(?:hu|gv)[\s_.\-:=]*\d+)"
    r"|(?-i:(?<![a-z]))(?i:(?:hu|gv)[\s_.\-]*(?:calibrated|cal|val(?:ue)?s?|units?|mean|min|max|std|med(?:ian)?|avg|raw|density|bone|scale|map|score|level|grade|index|threshold|reading))"
    r"|(?i:(?:hu|gv)[\s_.\-]+(?:calibrated|cal|val(?:ue)?s?|units?|mean|min|max|std|med(?:ian)?|avg|raw|density|bone|scale|map|score|level|grade|index|threshold|reading))"
    r"|(?i:(?:hu|gv)[\s_.\-]*(?:calibrated|cal|val(?:ue)?s?|units?|mean|min|max|std|med(?:ian)?|avg|raw|density|bone|scale|map|score|level|grade|index|threshold|reading)[\s_.\-]*\d+)"
    r"|(?:HU|GV)(?=\d|[:=_\-.]|$)"
    r"|(?<=[A-Z]{2})(?:hu|gv)(?=\d|[:=_\-.]|$)"
)
_PQC_F06_D_GRADE_RE = _re.compile(
    r"(?i:(?:^|[\W_])d[\s_.\-]*[1-4](?:$|[\W_]))"
    r"|[A-Z]{2,}d[1-4](?:$|[\W_])"
    r"|(?<=[a-z])D[1-4](?:$|[\W_])"
    r"|(?:^|[\W_])[A-Z]{2,}D[1-4](?:$|[\W_])"
)
_PQC_FORBIDDEN_TOKENS = frozenset(
    {
        "patient",
        "mrn",
        "dob",
        "cccd",
        "cmnd",
        "ssn",
        "bn",
        "sdt",
        "hu",
        "gv",
        "misch",
        "lekholm",
        "zarb",
        "hounsfield",
        "nan",
        "inf",
        "infinity",
        "true",
        "false",
    }
)


def _pqc_fold_diacritics(text: str) -> str:
    from ivn.phi_f06_guard import _fold_diacritics_ascii

    return _fold_diacritics_ascii(text.translate(_PQC_MIDDOT_MAP))


_PQC_VIETNAMESE_LETTERS = frozenset(
    "àáảãạăằắẳẵặâầấẩẫậèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵđ"
)


def _pqc_check_identifier_token(value: str, field_name: str) -> None:
    """Keep accents for PHI screening and check the folded token's syntax only."""
    from ivn.fdi_assign import _qc_label_probe
    from ivn.phi_f06_guard import _PSEUDONYMOUS_ID_RE

    probe = _qc_label_probe(value)
    if value.isascii():
        validate_pseudonymous_id(probe, field_name=field_name, max_len=len(probe))
        return
    nfc = _unicodedata.normalize("NFC", value)
    if nfc.isascii() or any(
        not ch.isascii() and ch.lower() not in _PQC_VIETNAMESE_LETTERS for ch in nfc
    ):
        raise PhiF06GuardError("invalid part identifier")
    validate_clean_identifier(probe, field_name=field_name, max_len=len(probe))
    token = _re.sub(r"[: ]+", "_", _pqc_fold_diacritics(nfc))
    if _PSEUDONYMOUS_ID_RE.fullmatch(token) is None:
        raise PhiF06GuardError("invalid part identifier")


def _pqc_validate_part_id(value: _Any, name: str = "part_id") -> _Optional[str]:
    """Zero-echo PHI/DICOM/F06/PII guard for optional part identifier."""
    from ivn.fdi_assign import _qc_has_disallowed_label_char, _qc_label_probe
    from ivn.phi_f06_guard import (
        _has_forbidden_unicode,
        _has_non_latin_script_letter,
    )

    safe_name = name if type(name) is str and name.isidentifier() else "part_id"
    if value is None:
        return None
    if type(value) is not str:
        raise MeshError(f"{safe_name}: chỉ chấp nhận chuỗi str thuần hoặc None")
    if not value or value != value.strip() or len(value) > _PQC_MAX_PART_ID_LEN:
        raise MeshError(f"{safe_name}: chuỗi rỗng hoặc vượt độ dài cho phép")
    nfkc_raw = _unicodedata.normalize("NFKC", value)
    if any(
        _has_forbidden_unicode(variant) or _qc_has_disallowed_label_char(variant)
        for variant in (value, nfkc_raw)
    ):
        raise MeshError(f"{safe_name}: chứa ký tự điều khiển hoặc Unicode ẩn bị cấm; không lặp lại giá trị")
    if _has_non_latin_script_letter(value) or _has_non_latin_script_letter(nfkc_raw):
        raise MeshError(f"{safe_name}: chứa ký tự không thuộc bảng chữ Latin/homoglyph bị cấm; không lặp lại giá trị")
    dot_norm = value.translate(_PQC_MIDDOT_MAP)
    try:
        _pqc_check_identifier_token(value, safe_name)
    except PhiF06GuardError:
        raise MeshError(f"{safe_name}: từ chối nhãn nghi là PHI/DICOM hoặc mật độ xương F06; không lặp lại giá trị") from None
    norm = _unicodedata.normalize("NFKC", dot_norm).translate(_PQC_DASH_MAP)
    folded = _pqc_fold_diacritics(norm)
    if _PQC_PHI_PATH_RE.search(norm) or _PQC_PHI_PATH_RE.search(folded):
        raise MeshError(f"{safe_name}: từ chối dữ liệu nghi là đường dẫn tệp (PHI); không lặp lại giá trị")
    for m in _PQC_PHI_EMAIL_RE.finditer(folded):
        dom = m.group("dom")
        if _re.search(r"[A-Za-z]", dom.rsplit(".", 1)[0]):
            raise MeshError(f"{safe_name}: từ chối dữ liệu nghi là email (PHI); không lặp lại giá trị")
    compact_digits = _re.sub(r"[\s_.\-()/+,:'\";:|]+", "", folded)
    if _re.search(r"\d{9,}", compact_digits):
        raise MeshError(f"{safe_name}: từ chối chuỗi chứa >= 9 chữ số (nghi PHI/PII); không lặp lại giá trị")
    camel = _re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", folded)
    camel = _re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1 \2", camel)
    alnum = _re.sub(r"([A-Za-z])(\d)", r"\1 \2", camel)
    alnum = _re.sub(r"(\d)([A-Za-z])", r"\1 \2", alnum)
    stripped_sep = _re.sub(r"[\s_.\-]+", "", folded)
    if (
        _PQC_DICOM_TAG_RE.search(folded)
        or _PQC_PHI_SUBSTR_RE.search(norm)
        or _PQC_PHI_SUBSTR_RE.search(folded)
        or _PQC_PHI_SUBSTR_RE.search(camel)
        or _PQC_PHI_SUBSTR_RE.search(stripped_sep)
        or _PQC_PHI_PREFIXED_CODE_RE.search(folded)
        or _PQC_PHI_SEP_UNIT_RE.search(folded)
        or _PQC_PHI_SEP_UNIT_RE.search(camel)
        or _PQC_PHI_SEP_UNIT_RE.search(alnum)
        or _PQC_F06_D_GRADE_RE.search(_qc_label_probe(folded))
        or _PQC_F06_D_GRADE_RE.search(_qc_label_probe(camel))
    ):
        raise MeshError(f"{safe_name}: từ chối nhãn nghi là PHI/DICOM hoặc mật độ xương F06; không lặp lại giá trị")
    tokens = {tok for tok in _re.split(r"[^A-Za-z0-9]+", alnum.lower()) if tok}
    if tokens & _PQC_FORBIDDEN_TOKENS:
        raise MeshError(f"{safe_name}: từ chối mã nghi là PHI/F06 hoặc literal bị cấm; không lặp lại giá trị")
    from ivn.bone_quality import BoneQualityError, reject_quantitative_density

    try:
        reject_quantitative_density(value, _path=safe_name)
    except BoneQualityError:
        raise MeshError(f"{safe_name}: từ chối chỉ số mật độ xương bị cấm (F06); không lặp lại giá trị") from None
    return value


def _pqc_real_scalar(
    value: _Any,
    name: str,
    *,
    allow_zero: bool = False,
    allow_negative: bool = False,
    min_value: _Optional[float] = None,
    max_abs: float = _PQC_MAX_ABS_COORD,
    exact_float: bool = False,
) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise MeshError(f"{name}: không chấp nhận kiểu bool")
    if exact_float:
        if type(value) is not float:
            raise MeshError(f"{name}: yêu cầu float thuần")
        v = value
    else:
        t = type(value)
        if not (t is int or t is float or t in _PQC_STD_NP_REAL_TYPES):
            raise MeshError(f"{name}: cần số thực Python/NumPy chuẩn (từ chối lớp con hoặc kiểu lạ)")
        try:
            v = float(value)
        except (OverflowError, ValueError, TypeError) as exc:
            raise MeshError(f"{name}: giá trị vượt phạm vi float64 hoặc không hợp lệ") from exc
    if not _math.isfinite(v) or abs(v) > max_abs:
        raise MeshError(f"{name}: giá trị không hữu hạn hoặc vượt giới hạn số học")
    if not allow_negative:
        if v < 0.0 or (v == 0.0 and not allow_zero):
            raise MeshError(f"{name}: yêu cầu giá trị {'>= 0' if allow_zero else '> 0'}")
    if min_value is not None and v < min_value:
        raise MeshError(f"{name}: yêu cầu giá trị >= {min_value}")
    return 0.0 if v == 0.0 else v


def _pqc_int_scalar(
    value: _Any,
    name: str,
    *,
    min_value: int = 0,
    max_value: int = (1 << 62),
    exact_int: bool = False,
) -> int:
    if isinstance(value, (bool, np.bool_)):
        raise MeshError(f"{name}: không chấp nhận kiểu bool")
    if exact_int:
        if type(value) is not int:
            raise MeshError(f"{name}: yêu cầu int thuần")
        iv = value
    else:
        t = type(value)
        if not (t is int or t in _PQC_STD_NP_INT_TYPES):
            raise MeshError(f"{name}: cần số nguyên Python/NumPy chuẩn (từ chối lớp con hoặc kiểu lạ)")
        try:
            iv = int(value)
        except (OverflowError, ValueError, TypeError) as exc:
            raise MeshError(f"{name}: số nguyên vượt phạm vi hoặc không hợp lệ") from exc
    if iv < min_value or iv > max_value:
        raise MeshError(f"{name}: số nguyên nằm ngoài phạm vi hợp lệ")
    return iv


def _pqc_bool_scalar(value: _Any, name: str, *, exact_bool: bool = False) -> bool:
    if exact_bool:
        if type(value) is not bool:
            raise MeshError(f"{name}: yêu cầu bool thuần")
        return value
    if type(value) is bool or type(value) is np.bool_:
        return bool(value)
    raise MeshError(f"{name}: yêu cầu giá trị bool")


def _pqc_coerce_vertices(raw: _Any, name: str = "vertices_lps") -> np.ndarray:
    if isinstance(raw, (bool, np.bool_, str, bytes, bytearray, memoryview, _AbcMapping, set, frozenset)):
        raise MeshError(f"{name}: cần mảng đỉnh (N>=3, 3) hữu hạn")
    if type(raw) is np.ndarray:
        if raw.dtype == bool or raw.dtype.kind == "b":
            raise MeshError(f"{name}: không chấp nhận kiểu bool")
        if raw.dtype != object:
            if raw.dtype.kind not in "fiu":
                raise MeshError(f"{name}: cần mảng số thực hoặc nguyên")
            if raw.ndim != 2 or raw.shape[1] != 3 or raw.shape[0] < 3:
                raise MeshError(f"{name}: cần shape (N>=3, 3)")
            try:
                v = np.ascontiguousarray(raw, dtype=np.float64)
            except (OverflowError, ValueError, TypeError) as exc:
                raise MeshError(f"{name}: không chuyển được sang float64") from exc
            if not np.all(np.isfinite(v)) or float(np.max(np.abs(v))) > _PQC_MAX_ABS_COORD:
                raise MeshError(f"{name}: chứa NaN/Inf hoặc tọa độ vượt giới hạn số học")
            return v
    if isinstance(raw, np.ndarray) and raw.ndim == 0:
        raise MeshError(f"{name}: mảng 0 chiều không hợp lệ")
    if not isinstance(raw, _AbcIterable):
        raise MeshError(f"{name}: cần tập hợp đỉnh (N>=3, 3)")
    rows: _List[_Tuple[float, float, float]] = []
    for r_idx, row in enumerate(raw):
        if isinstance(row, (bool, np.bool_, str, bytes, bytearray, memoryview, _AbcMapping, set, frozenset)):
            raise MeshError(f"{name}[{r_idx}]: mỗi đỉnh phải gồm đúng 3 tọa độ số")
        if isinstance(row, np.ndarray) and row.ndim == 0:
            raise MeshError(f"{name}[{r_idx}]: mảng 0 chiều không hợp lệ")
        if type(row) is np.ndarray and row.dtype != object:
            if row.dtype == bool or row.dtype.kind == "b" or row.dtype.kind not in "fiu":
                raise MeshError(f"{name}[{r_idx}]: mảng tọa độ không hợp lệ")
            if row.ndim != 1 or row.shape != (3,):
                raise MeshError(f"{name}[{r_idx}]: mỗi đỉnh phải có đúng 3 tọa độ")
            a = np.asarray(row, dtype=np.float64)
            if not np.all(np.isfinite(a)) or float(np.max(np.abs(a))) > _PQC_MAX_ABS_COORD:
                raise MeshError(f"{name}[{r_idx}]: tọa độ không hữu hạn hoặc vượt giới hạn")
            rows.append((float(a[0]), float(a[1]), float(a[2])))
            continue
        if not isinstance(row, _AbcIterable):
            raise MeshError(f"{name}[{r_idx}]: mỗi đỉnh phải gồm đúng 3 tọa độ số")
        vals: _List[float] = []
        for c_idx, item in enumerate(row):
            if c_idx >= 3:
                raise MeshError(f"{name}[{r_idx}]: mỗi đỉnh chỉ gồm đúng 3 tọa độ")
            vals.append(_pqc_real_scalar(item, f"{name}[{r_idx}][{c_idx}]", allow_zero=True, allow_negative=True))
        if len(vals) != 3:
            raise MeshError(f"{name}[{r_idx}]: mỗi đỉnh phải gồm đúng 3 tọa độ")
        rows.append((vals[0], vals[1], vals[2]))
    if len(rows) < 3:
        raise MeshError(f"{name}: cần ít nhất 3 đỉnh")
    return np.asarray(rows, dtype=np.float64)


def _pqc_coerce_faces(raw: _Any, n_vertices: int, name: str = "faces") -> np.ndarray:
    if isinstance(raw, (bool, np.bool_, str, bytes, bytearray, memoryview, _AbcMapping, set, frozenset)):
        raise MeshError(f"{name}: cần mảng mặt tam giác (M>=1, 3)")
    if type(raw) is np.ndarray:
        if raw.dtype == bool or raw.dtype.kind == "b":
            raise MeshError(f"{name}: không chấp nhận kiểu bool")
        if raw.dtype != object:
            if raw.dtype.kind not in "iu":
                raise MeshError(f"{name}: chỉ số mặt phải có kiểu số nguyên")
            if raw.ndim != 2 or raw.shape[1] != 3 or raw.shape[0] < 1:
                raise MeshError(f"{name}: cần shape (M>=1, 3)")
            f_min = int(raw.min())
            f_max = int(raw.max())
            if f_min < 0 or f_max >= n_vertices or f_max >= (1 << 62):
                raise MeshError(f"{name}: chỉ số đỉnh nằm ngoài phạm vi [0, {n_vertices - 1}]")
            return np.ascontiguousarray(raw, dtype=np.int64)
    if isinstance(raw, np.ndarray) and raw.ndim == 0:
        raise MeshError(f"{name}: mảng 0 chiều không hợp lệ")
    if not isinstance(raw, _AbcIterable):
        raise MeshError(f"{name}: cần tập hợp mặt tam giác (M>=1, 3)")
    rows: _List[_Tuple[int, int, int]] = []
    max_idx = min(n_vertices - 1, (1 << 62) - 1)
    for r_idx, row in enumerate(raw):
        if isinstance(row, (bool, np.bool_, str, bytes, bytearray, memoryview, _AbcMapping, set, frozenset)):
            raise MeshError(f"{name}[{r_idx}]: mỗi tam giác phải gồm đúng 3 chỉ số nguyên")
        if isinstance(row, np.ndarray) and row.ndim == 0:
            raise MeshError(f"{name}[{r_idx}]: mảng 0 chiều không hợp lệ")
        if type(row) is np.ndarray and row.dtype != object:
            if row.dtype == bool or row.dtype.kind == "b" or row.dtype.kind not in "iu":
                raise MeshError(f"{name}[{r_idx}]: chỉ số mặt không hợp lệ")
            if row.ndim != 1 or row.shape != (3,):
                raise MeshError(f"{name}[{r_idx}]: mỗi tam giác phải có đúng 3 chỉ số")
            r0, r1, r2 = int(row[0]), int(row[1]), int(row[2])
            if min(r0, r1, r2) < 0 or max(r0, r1, r2) > max_idx:
                raise MeshError(f"{name}[{r_idx}]: chỉ số đỉnh ngoài phạm vi")
            rows.append((r0, r1, r2))
            continue
        if not isinstance(row, _AbcIterable):
            raise MeshError(f"{name}[{r_idx}]: mỗi tam giác phải gồm đúng 3 chỉ số nguyên")
        vals: _List[int] = []
        for c_idx, item in enumerate(row):
            if c_idx >= 3:
                raise MeshError(f"{name}[{r_idx}]: mỗi tam giác chỉ gồm đúng 3 chỉ số")
            vals.append(_pqc_int_scalar(item, f"{name}[{r_idx}][{c_idx}]", min_value=0, max_value=max_idx))
        if len(vals) != 3:
            raise MeshError(f"{name}[{r_idx}]: mỗi tam giác phải gồm đúng 3 chỉ số")
        rows.append((vals[0], vals[1], vals[2]))
    if len(rows) < 1:
        raise MeshError(f"{name}: cần ít nhất 1 mặt tam giác")
    return np.asarray(rows, dtype=np.int64)


def _pqc_safe_fsum(arr: np.ndarray, name: str) -> float:
    if not np.all(np.isfinite(arr)):
        raise MeshError(f"{name}: giá trị trung gian tràn vô cực hoặc NaN")
    try:
        total = _math.fsum(arr.tolist())
    except (ValueError, OverflowError) as exc:
        raise MeshError(f"{name}: tràn số học khi cộng chính xác") from exc
    if not _math.isfinite(total):
        raise MeshError(f"{name}: tổng không hữu hạn")
    return 0.0 if total == 0.0 else float(total)


def _pqc_two_pass_centroid(pts: np.ndarray) -> np.ndarray:
    n = float(len(pts))
    c0 = np.array([_pqc_safe_fsum(pts[:, k], "centroid") / n for k in range(3)], dtype=np.float64)
    d0 = pts - c0
    c1 = np.array([_pqc_safe_fsum(d0[:, k], "centroid_corr") / n for k in range(3)], dtype=np.float64)
    c = c0 + c1
    if not np.all(np.isfinite(c)):
        raise MeshError("centroid không hữu hạn")
    return c


def _pqc_signed_volume_shifted(v: np.ndarray, f: np.ndarray) -> float:
    used = np.unique(f)
    c = _pqc_two_pass_centroid(v[used])
    p0 = v[f[:, 0]] - c
    p1 = v[f[:, 1]] - c
    p2 = v[f[:, 2]] - c
    with np.errstate(over="ignore", invalid="ignore"):
        max_span = float(max(np.max(np.abs(p0)), np.max(np.abs(p1)), np.max(np.abs(p2))))
        if not _math.isfinite(max_span):
            raise MeshError("phạm vi tọa độ thành phần không hữu hạn")
        scale = max_span if max_span > 1e40 else 1.0
        if scale != 1.0:
            p0s, p1s, p2s = p0 / scale, p1 / scale, p2 / scale
            det6 = np.einsum("ij,ij->i", p0s, np.cross(p1s, p2s))
            vol_s = _pqc_safe_fsum(det6, "signed_volume") / 6.0
            try:
                vol = vol_s * (scale ** 3)
            except OverflowError as exc:
                raise MeshError("thể tích có dấu tràn float64") from exc
        else:
            det6 = np.einsum("ij,ij->i", p0, np.cross(p1, p2))
            vol = _pqc_safe_fsum(det6, "signed_volume") / 6.0
    if not _math.isfinite(vol) or abs(vol) > _PQC_MAX_ABS_COORD:
        raise MeshError("thể tích có dấu không hữu hạn hoặc vượt giới hạn số học")
    return 0.0 if vol == 0.0 else float(vol)


def _pqc_winding_number(point: np.ndarray, v: np.ndarray, f: np.ndarray) -> float:
    a = v[f[:, 0]] - point
    b = v[f[:, 1]] - point
    c = v[f[:, 2]] - point
    with np.errstate(over="ignore", invalid="ignore"):
        la = np.linalg.norm(a, axis=1)
        lb = np.linalg.norm(b, axis=1)
        lc = np.linalg.norm(c, axis=1)
        if np.any(la == 0.0) or np.any(lb == 0.0) or np.any(lc == 0.0):
            return 0.0
        a_u = a / la[:, None]
        b_u = b / lb[:, None]
        c_u = c / lc[:, None]
        num = np.einsum("ij,ij->i", a_u, np.cross(b_u, c_u))
        denom = (
            1.0
            + np.einsum("ij,ij->i", a_u, b_u)
            + np.einsum("ij,ij->i", b_u, c_u)
            + np.einsum("ij,ij->i", c_u, a_u)
        )
        omega = 2.0 * np.arctan2(num, denom)
    return _pqc_safe_fsum(omega, "solid_angle") / (4.0 * _math.pi)


def _pqc_point_to_mesh_min_dist(
    pt: np.ndarray,
    v0: np.ndarray,
    v1: np.ndarray,
    v2: np.ndarray,
    c_outer: np.ndarray,
    r_outer: float,
) -> float:
    """Exact scale-normalized Euclidean distance from pt (3,) to outer triangle mesh (v0, v1, v2)."""
    scale = max(1.0, float(r_outer))
    inv_s = 1.0 / scale
    p = (pt - c_outer) * inv_s
    a = (v0 - c_outer) * inv_s
    b = (v1 - c_outer) * inv_s
    c = (v2 - c_outer) * inv_s
    ab = b - a
    ac = c - a
    ap = p[None, :] - a
    d1 = np.einsum("ij,ij->i", ab, ap)
    d2 = np.einsum("ij,ij->i", ac, ap)
    bp = p[None, :] - b
    d3 = np.einsum("ij,ij->i", ab, bp)
    d4 = np.einsum("ij,ij->i", ac, bp)
    cp = p[None, :] - c
    d5 = np.einsum("ij,ij->i", ab, cp)
    d6 = np.einsum("ij,ij->i", ac, cp)
    vc = d1 * d4 - d3 * d2
    vb = d5 * d2 - d1 * d6
    va = d3 * d6 - d5 * d4
    denom_in = va + vb + vc
    safe_denom = np.where(denom_in != 0.0, denom_in, 1.0)
    v_bary = vb / safe_denom
    w_bary = vc / safe_denom
    closest = a + ab * v_bary[:, None] + ac * w_bary[:, None]
    edge_bc = (va <= 0.0) & ((d4 - d3) >= 0.0) & ((d5 - d6) >= 0.0)
    if bool(np.any(edge_bc)):
        t_bc = (d4[edge_bc] - d3[edge_bc]) / np.maximum(
            (d4[edge_bc] - d3[edge_bc]) + (d5[edge_bc] - d6[edge_bc]), 1e-300
        )
        closest[edge_bc] = b[edge_bc] + t_bc[:, None] * (c[edge_bc] - b[edge_bc])
    edge_ac = (vb <= 0.0) & (d2 >= 0.0) & (d6 <= 0.0)
    if bool(np.any(edge_ac)):
        t_ac = d2[edge_ac] / np.maximum(d2[edge_ac] - d6[edge_ac], 1e-300)
        closest[edge_ac] = a[edge_ac] + t_ac[:, None] * ac[edge_ac]
    edge_ab = (vc <= 0.0) & (d1 >= 0.0) & (d3 <= 0.0)
    if bool(np.any(edge_ab)):
        t_ab = d1[edge_ab] / np.maximum(d1[edge_ab] - d3[edge_ab], 1e-300)
        closest[edge_ab] = a[edge_ab] + t_ab[:, None] * ab[edge_ab]
    vert_c = (d6 >= 0.0) & (d5 <= d6)
    if bool(np.any(vert_c)):
        closest[vert_c] = c[vert_c]
    vert_b = (d3 >= 0.0) & (d4 <= d3)
    if bool(np.any(vert_b)):
        closest[vert_b] = b[vert_b]
    vert_a = (d1 <= 0.0) & (d2 <= 0.0)
    if bool(np.any(vert_a)):
        closest[vert_a] = a[vert_a]
    return float(np.min(np.linalg.norm(p[None, :] - closest, axis=1))) * scale


def _pqc_all_centroids_strictly_inside(
    f_cents: np.ndarray,
    v_used: np.ndarray,
    f_outer: np.ndarray,
    c_outer: np.ndarray,
    r_outer: float,
    *,
    n_centroids: _Optional[int] = None,
) -> bool:
    """Strictly SE(3)- and face-order-invariant nesting test (handles boundary-kissing nested shells).

    Returns True iff:
    - Every probe point (face centroids + vertices) is either strictly inside f_outer (|W| > 0.5)
      or lies on the boundary surface of f_outer (distance <= 1e-7 * max(1, r_outer)), AND
    - At least one face centroid lies strictly inside f_outer (|W| > 0.5),
      so poking apices (strictly outside, dist >> tol) and externally-touching shells return False
      while boundary-kissing nested shells (touching an outer vertex/edge/face) return True.
    """
    if len(f_cents) == 0:
        return False
    bnd_tol = 1e-7 * max(1.0, float(r_outer))
    # Exact SE(3)-invariant necessary condition: all probe points must lie inside outer's enclosing ball
    max_d = float(np.max(np.linalg.norm(f_cents - c_outer, axis=1)))
    if max_d > r_outer + bnd_tol:
        return False
    v0 = v_used[f_outer[:, 0]]
    v1 = v_used[f_outer[:, 1]]
    v2 = v_used[f_outer[:, 2]]
    n_pts = len(f_cents)
    n_cent = n_pts if n_centroids is None else min(n_pts, int(n_centroids))
    m_tri = len(f_outer)

    has_strict_centroid = False
    batch = max(1, min(n_pts, 65_536 // max(m_tri, 1)))
    inv_4pi = 1.0 / (4.0 * _math.pi)
    for s0 in range(0, n_pts, batch):
        pts = f_cents[s0 : s0 + batch]
        with np.errstate(over="ignore", invalid="ignore"):
            a = v0[None, :, :] - pts[:, None, :]
            b = v1[None, :, :] - pts[:, None, :]
            c = v2[None, :, :] - pts[:, None, :]
            la = np.linalg.norm(a, axis=2)
            lb = np.linalg.norm(b, axis=2)
            lc = np.linalg.norm(c, axis=2)
            on_vert = np.any((la == 0.0) | (lb == 0.0) | (lc == 0.0), axis=1)
            safe_la = np.where(la > 0.0, la, 1.0)
            safe_lb = np.where(lb > 0.0, lb, 1.0)
            safe_lc = np.where(lc > 0.0, lc, 1.0)
            a_u = a / safe_la[:, :, None]
            b_u = b / safe_lb[:, :, None]
            c_u = c / safe_lc[:, :, None]
            num = np.einsum("bij,bij->bi", a_u, np.cross(b_u, c_u))
            denom = (
                1.0
                + np.einsum("bij,bij->bi", a_u, b_u)
                + np.einsum("bij,bij->bi", b_u, c_u)
                + np.einsum("bij,bij->bi", c_u, a_u)
            )
            omega = 2.0 * np.arctan2(num, denom)
        for local_idx in range(len(pts)):
            global_idx = s0 + local_idx
            if bool(on_vert[local_idx]):
                # Point coincides with an outer vertex (distance == 0 <= bnd_tol): on boundary, not outside.
                continue
            row = omega[local_idx]
            if not bool(np.all(np.isfinite(row))):
                raise MeshError("số quấn góc khối không hữu hạn")
            w = _pqc_safe_fsum(row, "solid_angle") * inv_4pi
            if abs(w) > 0.5:
                if global_idx < n_cent:
                    has_strict_centroid = True
            else:
                if _pqc_point_to_mesh_min_dist(pts[local_idx], v0, v1, v2, c_outer, r_outer) > bnd_tol:
                    return False
    return has_strict_centroid


def _pqc_count_nested_shell_pairs(
    v_used: np.ndarray,
    closed_comp_faces: _List[np.ndarray],
) -> int:
    m = len(closed_comp_faces)
    if m < 2:
        return 0
    centers: _List[np.ndarray] = []
    radii: _List[float] = []
    all_probe_pts: _List[np.ndarray] = []
    n_cent_list: _List[int] = []
    for fc in closed_comp_faces:
        pts_c = v_used[np.unique(fc)]
        cent = _pqc_two_pass_centroid(pts_c)
        rad = float(np.max(np.linalg.norm(pts_c - cent, axis=1)))
        centers.append(cent)
        radii.append(rad)
        f_cents = (v_used[fc[:, 0]] + v_used[fc[:, 1]] + v_used[fc[:, 2]]) / 3.0
        # Place face centroids first (fast rejection) and vertices second (rejects poking apices while allowing boundary-kissing).
        all_probe_pts.append(np.vstack((f_cents, pts_c)))
        n_cent_list.append(int(len(f_cents)))

    n_nested = 0
    for i in range(m):
        for j in range(i + 1, m):
            dist_ij = float(np.linalg.norm(centers[i] - centers[j]))
            if dist_ij > radii[i] + radii[j] + 1e-7 * max(1.0, radii[i], radii[j]):
                continue
            nested = _pqc_all_centroids_strictly_inside(
                all_probe_pts[i], v_used, closed_comp_faces[j], centers[j], radii[j], n_centroids=n_cent_list[i]
            ) or _pqc_all_centroids_strictly_inside(
                all_probe_pts[j], v_used, closed_comp_faces[i], centers[i], radii[i], n_centroids=n_cent_list[j]
            )
            if nested:
                n_nested += 1
    return n_nested


def _pqc_max_edge_ulp_tol(min_edge_thr: float) -> float:
    return min(1e-7, 1e-3 * min_edge_thr)


def _pqc_seg_seg_dist2(
    p0: np.ndarray, p1: np.ndarray, q0: np.ndarray, q1: np.ndarray
) -> np.ndarray:
    """Exact vectorized minimum squared distance between 3D segments [p0,p1] and [q0,q1] (Ericson 5.1.9)."""
    d1 = p1 - p0
    d2 = q1 - q0
    r = p0 - q0
    a = np.einsum("ij,ij->i", d1, d1)
    e = np.einsum("ij,ij->i", d2, d2)
    f = np.einsum("ij,ij->i", d2, r)
    c = np.einsum("ij,ij->i", d1, r)
    b = np.einsum("ij,ij->i", d1, d2)
    denom = a * e - b * b

    a_safe = np.where(a > 1e-30, a, 1.0)
    e_safe = np.where(e > 1e-30, e, 1.0)
    non_par = denom > 1e-24 * a * e
    denom_safe = np.where(non_par, denom, 1.0)
    s = np.where(non_par, np.clip((b * f - c * e) / denom_safe, 0.0, 1.0), 0.0)
    t_nom = b * s + f
    t_lt0 = t_nom < 0.0
    t_gt1 = t_nom > e
    t = np.where(t_lt0, 0.0, np.where(t_gt1, 1.0, t_nom / e_safe))
    s = np.where(t_lt0, np.clip(-c / a_safe, 0.0, 1.0), np.where(t_gt1, np.clip((b - c) / a_safe, 0.0, 1.0), s))

    diff = (p0 + s[:, None] * d1) - (q0 + t[:, None] * d2)
    return np.einsum("ij,ij->i", diff, diff)


def _pqc_count_inter_shell_contacts(
    v_rel: np.ndarray,
    f_used: np.ndarray,
    comp_labels: np.ndarray,
    n_components: int,
    contact_tol: float,
) -> int:
    """Detect exact geometric point-to-face AND edge-to-edge contacts between distinct components."""
    if n_components < 2:
        return 0
    from ivn.mesh_offset import _point_tri_dist2

    n_v = int(len(v_rel))
    comp_faces: _List[np.ndarray] = []
    comp_verts: _List[np.ndarray] = []
    comp_edges: _List[np.ndarray] = []
    comp_lo: _List[np.ndarray] = []
    comp_hi: _List[np.ndarray] = []
    for cid in range(n_components):
        fc = f_used[comp_labels == cid]
        if len(fc) == 0:
            continue
        vc_idx = np.unique(fc)
        vc = v_rel[vc_idx]
        e_all = np.vstack((fc[:, [0, 1]], fc[:, [1, 2]], fc[:, [2, 0]]))
        e_min = np.minimum(e_all[:, 0], e_all[:, 1])
        e_max = np.maximum(e_all[:, 0], e_all[:, 1])
        _, uniq_idx = np.unique(e_min * (n_v + 1) + e_max, return_index=True)
        ue_c = np.column_stack((e_min[uniq_idx], e_max[uniq_idx]))
        comp_faces.append(fc)
        comp_verts.append(vc)
        comp_edges.append(ue_c)
        comp_lo.append(vc.min(axis=0))
        comp_hi.append(vc.max(axis=0))
    m = len(comp_faces)
    if m < 2:
        return 0

    tol2 = contact_tol * contact_tol
    contacts = 0
    chunk = 1024
    for i in range(m):
        for j in range(i + 1, m):
            if bool(np.any(comp_hi[i] + contact_tol < comp_lo[j]) or np.any(comp_hi[j] + contact_tol < comp_lo[i])):
                continue
            ov_lo = np.maximum(comp_lo[i], comp_lo[j]) - contact_tol
            ov_hi = np.minimum(comp_hi[i], comp_hi[j]) + contact_tol
            found_pair = False
            # 1. Exact vertex-to-face contacts in both directions
            for vi_pts, fj_idx in ((comp_verts[i], comp_faces[j]), (comp_verts[j], comp_faces[i])):
                in_v = np.all((vi_pts >= ov_lo) & (vi_pts <= ov_hi), axis=1)
                if not bool(np.any(in_v)):
                    continue
                pts = vi_pts[in_v]
                ta, tb, tc = v_rel[fj_idx[:, 0]], v_rel[fj_idx[:, 1]], v_rel[fj_idx[:, 2]]
                t_lo = np.minimum(np.minimum(ta, tb), tc)
                t_hi = np.maximum(np.maximum(ta, tb), tc)
                in_t = np.all((t_hi >= ov_lo) & (t_lo <= ov_hi), axis=1)
                if not bool(np.any(in_t)):
                    continue
                ta, tb, tc = ta[in_t], tb[in_t], tc[in_t]
                t_lo, t_hi = t_lo[in_t], t_hi[in_t]
                for p_s in range(0, len(pts), chunk):
                    pts_c = pts[p_s : p_s + chunk]
                    cand = np.all(
                        (pts_c[:, None, :] >= t_lo[None, :, :] - contact_tol)
                        & (pts_c[:, None, :] <= t_hi[None, :, :] + contact_tol),
                        axis=2,
                    )
                    if bool(np.any(cand)):
                        qi, ti = np.nonzero(cand)
                        d2 = _point_tri_dist2(pts_c[qi], ta[ti], tb[ti], tc[ti])
                        if bool(np.any(d2 <= tol2)):
                            found_pair = True
                            break
                if found_pair:
                    break
            # 2. Exact edge-to-edge contacts across AABB-overlapping distinct-shell edges
            if not found_pair:
                ei = comp_edges[i]
                ej = comp_edges[j]
                pi0, pi1 = v_rel[ei[:, 0]], v_rel[ei[:, 1]]
                pj0, pj1 = v_rel[ej[:, 0]], v_rel[ej[:, 1]]
                ei_lo, ei_hi = np.minimum(pi0, pi1), np.maximum(pi0, pi1)
                ej_lo, ej_hi = np.minimum(pj0, pj1), np.maximum(pj0, pj1)
                in_ei = np.all((ei_hi >= ov_lo) & (ei_lo <= ov_hi), axis=1)
                in_ej = np.all((ej_hi >= ov_lo) & (ej_lo <= ov_hi), axis=1)
                if bool(np.any(in_ei)) and bool(np.any(in_ej)):
                    pi0, pi1, ei_lo, ei_hi = pi0[in_ei], pi1[in_ei], ei_lo[in_ei], ei_hi[in_ei]
                    pj0, pj1, ej_lo, ej_hi = pj0[in_ej], pj1[in_ej], ej_lo[in_ej], ej_hi[in_ej]
                    for e_s in range(0, len(pi0), chunk):
                        lo_c = ei_lo[e_s : e_s + chunk]
                        hi_c = ei_hi[e_s : e_s + chunk]
                        cand_e = np.all(
                            (hi_c[:, None, :] >= ej_lo[None, :, :] - contact_tol)
                            & (lo_c[:, None, :] <= ej_hi[None, :, :] + contact_tol),
                            axis=2,
                        )
                        if bool(np.any(cand_e)):
                            ai, bj = np.nonzero(cand_e)
                            ai_g = ai + e_s
                            d2_e = _pqc_seg_seg_dist2(pi0[ai_g], pi1[ai_g], pj0[bj], pj1[bj])
                            if bool(np.any(d2_e <= tol2)):
                                found_pair = True
                                break
            if found_pair:
                contacts += 1
    return contacts


def _pqc_weld_coincident_vertices(
    v_rel: np.ndarray,
    f_used: np.ndarray,
    min_edge_meas: float,
) -> _Tuple[np.ndarray, np.ndarray]:
    """Weld coincident / near-coincident vertices (<= min(1e-9*max(1,scale), 0.25*min_edge)) before topology QC."""
    if len(v_rel) <= 1:
        return v_rel, f_used
    with np.errstate(over="ignore", invalid="ignore"):
        max_abs_rel = float(np.max(np.abs(v_rel)))
        ext_rel = v_rel.max(axis=0) - v_rel.min(axis=0)
    if not _math.isfinite(max_abs_rel) or not bool(np.all(np.isfinite(ext_rel))):
        raise MeshError("tọa độ sau dịch tâm tràn giới hạn số học khi hàn đỉnh")
    scale_rel = max(1.0, max_abs_rel, float(np.max(ext_rel)))
    weld_tol = min(1e-9 * scale_rel, 0.25 * float(min_edge_meas))
    if not _math.isfinite(weld_tol) or weld_tol <= 0.0:
        return v_rel, f_used
    uniq_v, root_per_v, _ = _weld_vertex_clusters(v_rel, weld_tol)
    new_ids, new_inv = np.unique(root_per_v, return_inverse=True)
    if len(new_ids) == len(v_rel):
        return v_rel, f_used
    f_welded = new_inv[f_used].astype(np.int64, copy=False)
    if bool(
        np.any(
            (f_welded[:, 0] == f_welded[:, 1])
            | (f_welded[:, 1] == f_welded[:, 2])
            | (f_welded[:, 0] == f_welded[:, 2])
        )
    ):
        raise MeshError("lưới chứa tam giác suy biến sau hàn đỉnh trùng")
    v_welded = uniq_v[new_ids]
    return v_welded, f_welded


def _pqc_expected_reasons(
    *,
    n_boundary_edges: int,
    max_boundary_edges: int,
    n_non_manifold_edges: int,
    max_non_manifold_edges: int,
    n_non_manifold_vertices: int,
    n_inconsistent_edges: int,
    check_self_intersections: bool,
    n_self_intersections: _Optional[int],
    max_self_intersections: int,
    min_edge_length_mm_measured: float,
    min_edge_length_mm: float,
    max_aspect_ratio_measured: float,
    max_aspect_ratio: float,
    n_inverted_components: int,
    n_nested_shell_pairs: int,
    volume_mm3: _Optional[float],
    min_wall_volume_mm3: float,
    edge_length_ulp_tol_mm: float = 0.0,
) -> _Tuple[str, ...]:
    reasons: _List[str] = []
    if n_boundary_edges > max_boundary_edges:
        reasons.append("BOUNDARY_EDGES_EXCEEDED")
    if n_non_manifold_edges > max_non_manifold_edges:
        reasons.append("NON_MANIFOLD_EDGES_EXCEEDED")
    if n_non_manifold_vertices > 0:
        reasons.append("NON_MANIFOLD_VERTICES_DETECTED")
    if n_inconsistent_edges > 0:
        reasons.append("INCONSISTENT_WINDING")
    if check_self_intersections and n_self_intersections is not None and n_self_intersections > max_self_intersections:
        reasons.append("SELF_INTERSECTIONS_EXCEEDED")
    if min_edge_length_mm_measured + edge_length_ulp_tol_mm < min_edge_length_mm:
        reasons.append("MIN_EDGE_LENGTH_BELOW_THRESHOLD")
    if max_aspect_ratio_measured > max_aspect_ratio:
        reasons.append("MAX_ASPECT_RATIO_EXCEEDED")
    if n_inverted_components > 0:
        reasons.append("INVERTED_COMPONENT_VOLUME")
    if n_nested_shell_pairs > 0:
        reasons.append("NESTED_CLOSED_SHELLS")
    if volume_mm3 is None:
        reasons.append("VOLUME_UNVERIFIABLE_OPEN_OR_NONMANIFOLD")
    elif volume_mm3 < min_wall_volume_mm3:
        reasons.append("MIN_WALL_VOLUME_BELOW_THRESHOLD")
    return tuple(reasons)


@_dataclass(frozen=True)
class GuidePrintabilityMeshQC:
    """Self-verifying SLA surgical-guide printability & STL mesh integrity QC report."""

    part_id: _Optional[str]
    n_vertices: int
    n_referenced_vertices: int
    n_faces: int
    n_edges: int
    n_boundary_edges: int
    n_non_manifold_edges: int
    n_non_manifold_vertices: int
    n_inconsistent_edges: int
    n_components: int
    euler_characteristic: int
    is_watertight: bool
    is_closed_manifold: bool
    check_self_intersections: bool
    n_self_intersections: _Optional[int]
    min_edge_length_mm_measured: float
    max_aspect_ratio_measured: float
    surface_area_mm2: float
    volume_mm3: _Optional[float]
    component_signed_volumes_mm3: _Tuple[float, ...]
    n_inverted_components: int
    n_nested_shell_pairs: int
    min_edge_length_mm: float
    max_aspect_ratio: float
    min_wall_volume_mm3: float
    max_self_intersections: int
    max_non_manifold_edges: int
    max_boundary_edges: int
    status: str
    passed: bool
    failure_reasons: _Tuple[str, ...]
    edge_length_ulp_tol_mm: float = 0.0

    def __post_init__(self) -> None:
        GuidePrintabilityMeshQC.validate(self)

    def validate(self) -> None:
        if type(self) is not GuidePrintabilityMeshQC:
            raise MeshError("GuidePrintabilityMeshQC: không chấp nhận lớp con")
        inst_dict = object.__getattribute__(self, "__dict__")
        if (
            type(inst_dict) is not dict
            or "validate" in inst_dict
            or not all(type(k) is str for k in inst_dict.keys())
            or set(inst_dict.keys()) != _PQC_DATACLASS_FIELDS
        ):
            raise MeshError("GuidePrintabilityMeshQC: tập thuộc tính __dict__ không hợp lệ hoặc bị giả mạo")

        _pqc_validate_part_id(self.part_id, "part_id")
        n_v = _pqc_int_scalar(self.n_vertices, "n_vertices", min_value=3, exact_int=True)
        n_f = _pqc_int_scalar(self.n_faces, "n_faces", min_value=1, exact_int=True)
        n_ref = _pqc_int_scalar(self.n_referenced_vertices, "n_referenced_vertices", min_value=3, max_value=min(n_v, 3 * n_f), exact_int=True)
        n_e = _pqc_int_scalar(self.n_edges, "n_edges", min_value=3, max_value=3 * n_f, exact_int=True)
        n_bnd = _pqc_int_scalar(self.n_boundary_edges, "n_boundary_edges", min_value=0, max_value=n_e, exact_int=True)
        n_nm_e = _pqc_int_scalar(self.n_non_manifold_edges, "n_non_manifold_edges", min_value=0, max_value=n_e, exact_int=True)
        n_nm_v = _pqc_int_scalar(self.n_non_manifold_vertices, "n_non_manifold_vertices", min_value=0, max_value=n_ref, exact_int=True)
        n_inc = _pqc_int_scalar(self.n_inconsistent_edges, "n_inconsistent_edges", min_value=0, max_value=n_e, exact_int=True)
        n_comp = _pqc_int_scalar(self.n_components, "n_components", min_value=1, max_value=n_f, exact_int=True)
        euler = _pqc_int_scalar(self.euler_characteristic, "euler_characteristic", min_value=-(1 << 60), max_value=(1 << 60), exact_int=True)
        if euler != n_ref - n_e + n_f:
            raise MeshError("GuidePrintabilityMeshQC: đặc trưng Euler không khớp V_ref - E + F")

        wt = _pqc_bool_scalar(self.is_watertight, "is_watertight", exact_bool=True)
        cm = _pqc_bool_scalar(self.is_closed_manifold, "is_closed_manifold", exact_bool=True)
        exp_wt = (n_bnd == 0) and (n_nm_e == 0)
        exp_cm = exp_wt and (n_inc == 0) and (n_nm_v == 0)
        if wt is not exp_wt or cm is not exp_cm:
            raise MeshError("GuidePrintabilityMeshQC: cờ is_watertight / is_closed_manifold mâu thuẫn với đếm cạnh/đỉnh")
        if wt:
            if n_f < 4 or n_ref < 4 or n_f < 4 * n_comp or 2 * n_e != 3 * n_f:
                raise MeshError("GuidePrintabilityMeshQC: lưới kín tam giác vi phạm điều kiện 2*E == 3*F và F >= 4*n_components")

        chk_si = _pqc_bool_scalar(self.check_self_intersections, "check_self_intersections", exact_bool=True)
        max_pairs = n_f * (n_f - 1) // 2
        if chk_si:
            n_si: _Optional[int] = _pqc_int_scalar(self.n_self_intersections, "n_self_intersections", min_value=0, max_value=max_pairs, exact_int=True)
        else:
            if self.n_self_intersections is not None:
                raise MeshError("GuidePrintabilityMeshQC: khi check_self_intersections=False thì n_self_intersections phải là None")
            n_si = None

        min_edge_meas = _pqc_real_scalar(self.min_edge_length_mm_measured, "min_edge_length_mm_measured", exact_float=True)
        max_ar_meas = _pqc_real_scalar(self.max_aspect_ratio_measured, "max_aspect_ratio_measured", min_value=1.0, exact_float=True)
        area = _pqc_real_scalar(self.surface_area_mm2, "surface_area_mm2", exact_float=True)

        if type(self.component_signed_volumes_mm3) is not tuple:
            raise MeshError("GuidePrintabilityMeshQC: component_signed_volumes_mm3 phải là tuple")
        comp_vols = tuple(
            _pqc_real_scalar(v_c, f"component_signed_volumes_mm3[{i}]", allow_zero=True, allow_negative=True, exact_float=True)
            for i, v_c in enumerate(self.component_signed_volumes_mm3)
        )
        if len(comp_vols) > n_comp:
            raise MeshError("GuidePrintabilityMeshQC: số thể tích thành phần vượt quá n_components")
        n_inv = _pqc_int_scalar(self.n_inverted_components, "n_inverted_components", min_value=0, max_value=len(comp_vols), exact_int=True)
        if n_inv != sum(1 for v_c in comp_vols if v_c <= 0.0):
            raise MeshError("GuidePrintabilityMeshQC: n_inverted_components không khớp component_signed_volumes_mm3")
        max_nest = len(comp_vols) * (len(comp_vols) - 1) // 2
        n_nest = _pqc_int_scalar(self.n_nested_shell_pairs, "n_nested_shell_pairs", min_value=0, max_value=max_nest, exact_int=True)

        if cm:
            if len(comp_vols) != n_comp:
                raise MeshError("GuidePrintabilityMeshQC: lưới kín đa tạp phải có đủ thể tích cho mọi thành phần")
            vol: _Optional[float] = _pqc_real_scalar(self.volume_mm3, "volume_mm3", allow_zero=True, allow_negative=True, exact_float=True)
            exp_vol = _math.fsum(comp_vols)
            if not _math.isclose(vol, exp_vol, rel_tol=1e-9, abs_tol=1e-9):
                raise MeshError("GuidePrintabilityMeshQC: volume_mm3 không khớp tổng component_signed_volumes_mm3")
            if n_inv == 0 and vol <= 0.0:
                raise MeshError("GuidePrintabilityMeshQC: không có thành phần âm nhưng volume_mm3 <= 0")
            if n_inv == n_comp and vol > 0.0:
                raise MeshError("GuidePrintabilityMeshQC: mọi thành phần đều âm nhưng volume_mm3 > 0")
            vol_abs_sum = _math.fsum(abs(v_c) for v_c in comp_vols)
            vol_iso = max(abs(vol), vol_abs_sum)
            if vol_iso > 0.0:
                # Unconditional isoperimetric inequality for all closed oriented surfaces: 36*pi*V^2 <= A^3*(1+1e-6)
                lhs = _math.log(36.0 * _math.pi) + 2.0 * _math.log(vol_iso)
                rhs = 3.0 * _math.log(area) + _math.log(1.0 + 1e-6)
                if lhs > rhs:
                    raise MeshError("GuidePrintabilityMeshQC: vi phạm bất đẳng thức đẳng chu 36*pi*V^2 <= A^3*(1+1e-6)")
        else:
            if self.volume_mm3 is not None:
                raise MeshError("GuidePrintabilityMeshQC: lưới hở/non-manifold phải có volume_mm3=None")
            vol = None

        min_edge_thr = _pqc_real_scalar(self.min_edge_length_mm, "min_edge_length_mm", exact_float=True)
        max_ar_thr = _pqc_real_scalar(self.max_aspect_ratio, "max_aspect_ratio", min_value=1.0, exact_float=True)
        min_vol_thr = _pqc_real_scalar(self.min_wall_volume_mm3, "min_wall_volume_mm3", exact_float=True)
        max_si_thr = _pqc_int_scalar(self.max_self_intersections, "max_self_intersections", min_value=0, exact_int=True)
        max_nm_thr = _pqc_int_scalar(self.max_non_manifold_edges, "max_non_manifold_edges", min_value=0, exact_int=True)
        max_bnd_thr = _pqc_int_scalar(self.max_boundary_edges, "max_boundary_edges", min_value=0, exact_int=True)
        edge_ulp = _pqc_real_scalar(self.edge_length_ulp_tol_mm, "edge_length_ulp_tol_mm", allow_zero=True, exact_float=True)
        if edge_ulp > _pqc_max_edge_ulp_tol(min_edge_thr):
            raise MeshError("GuidePrintabilityMeshQC: edge_length_ulp_tol_mm vượt giới hạn ULP hợp lệ")

        exp_reasons = _pqc_expected_reasons(
            n_boundary_edges=n_bnd,
            max_boundary_edges=max_bnd_thr,
            n_non_manifold_edges=n_nm_e,
            max_non_manifold_edges=max_nm_thr,
            n_non_manifold_vertices=n_nm_v,
            n_inconsistent_edges=n_inc,
            check_self_intersections=chk_si,
            n_self_intersections=n_si,
            max_self_intersections=max_si_thr,
            min_edge_length_mm_measured=min_edge_meas,
            min_edge_length_mm=min_edge_thr,
            max_aspect_ratio_measured=max_ar_meas,
            max_aspect_ratio=max_ar_thr,
            n_inverted_components=n_inv,
            n_nested_shell_pairs=n_nest,
            volume_mm3=vol,
            min_wall_volume_mm3=min_vol_thr,
            edge_length_ulp_tol_mm=edge_ulp,
        )
        exp_passed = len(exp_reasons) == 0
        exp_status = "PASS" if exp_passed else "FAIL"

        if type(self.failure_reasons) is not tuple:
            raise MeshError("GuidePrintabilityMeshQC: failure_reasons phải là tuple")
        for r in self.failure_reasons:
            if type(r) is not str or r not in PRINTABILITY_FAILURE_REASONS:
                raise MeshError("GuidePrintabilityMeshQC: failure_reasons chứa mã không nằm trong danh sách cho phép")
        if self.failure_reasons != exp_reasons:
            raise MeshError("GuidePrintabilityMeshQC: failure_reasons không khớp các điều kiện kiểm định")
        if type(self.status) is not str or self.status not in _PQC_ALLOWED_STATUSES or self.status != exp_status:
            raise MeshError("GuidePrintabilityMeshQC: status mâu thuẫn với kết quả kiểm định")
        if type(self.passed) is not bool or self.passed is not exp_passed:
            raise MeshError("GuidePrintabilityMeshQC: passed mâu thuẫn với kết quả kiểm định")


_PQC_DATACLASS_FIELDS = frozenset(f.name for f in _dc_fields(GuidePrintabilityMeshQC))


def evaluate_guide_printability_mesh_qc(
    vertices_lps: _Any,
    faces: _Any,
    *,
    min_edge_length_mm: float,
    max_aspect_ratio: float,
    min_wall_volume_mm3: float,
    max_self_intersections: int = 0,
    max_non_manifold_edges: int = 0,
    max_boundary_edges: int = 0,
    check_self_intersections: bool = True,
    part_id: _Optional[str] = None,
) -> GuidePrintabilityMeshQC:
    """Evaluate SLA surgical-guide printability and STL mesh integrity in CBCT_LPS (mm).

    Zero hardcoded clinical thresholds for required parameters; SE(3) 1000 mm invariant via
    two-pass centroid shift and exact math.fsum; rejects degenerate triangles, inverted shells,
    nested outward/inward closed shells, PHI/F06 part_id payloads, bool/NaN/Inf/10**400/1e200,
    uint64 index overflows, and custom scalar/str subclasses.
    """
    clean_part_id = _pqc_validate_part_id(part_id, "part_id")
    min_edge_thr = _pqc_real_scalar(min_edge_length_mm, "min_edge_length_mm")
    max_ar_thr = _pqc_real_scalar(max_aspect_ratio, "max_aspect_ratio", min_value=1.0)
    min_vol_thr = _pqc_real_scalar(min_wall_volume_mm3, "min_wall_volume_mm3")
    max_si_thr = _pqc_int_scalar(max_self_intersections, "max_self_intersections", min_value=0)
    max_nm_thr = _pqc_int_scalar(max_non_manifold_edges, "max_non_manifold_edges", min_value=0)
    max_bnd_thr = _pqc_int_scalar(max_boundary_edges, "max_boundary_edges", min_value=0)
    chk_si = _pqc_bool_scalar(check_self_intersections, "check_self_intersections")

    v = _pqc_coerce_vertices(vertices_lps, "vertices_lps")
    f = _pqc_coerce_faces(faces, len(v), "faces")

    if bool(np.any((f[:, 0] == f[:, 1]) | (f[:, 1] == f[:, 2]) | (f[:, 0] == f[:, 2]))):
        raise MeshError("lưới chứa tam giác lặp chỉ số đỉnh (suy biến)")

    ref_idx = np.unique(f)
    n_vertices = int(len(v))
    n_referenced = int(len(ref_idx))
    if n_referenced < 3:
        raise MeshError("lưới cần ít nhất 3 đỉnh được tham chiếu")
    remap = np.full(n_vertices, -1, dtype=np.int64)
    remap[ref_idx] = np.arange(n_referenced, dtype=np.int64)
    f_used = remap[f]
    v_used_raw = v[ref_idx]

    centroid = _pqc_two_pass_centroid(v_used_raw)
    v_rel = v_used_raw - centroid
    if not np.all(np.isfinite(v_rel)):
        raise MeshError("tọa độ sau dịch tâm không hữu hạn")

    max_coord = max(1.0, float(np.max(np.abs(v_used_raw))))
    coord_ulp_tol = float(64.0 * _sys.float_info.epsilon * max_coord)
    weld_tol = min(coord_ulp_tol, 1e-8)
    edge_ulp_tol = min(coord_ulp_tol, _pqc_max_edge_ulp_tol(min_edge_thr))

    # Canonicalize coincident vertex coordinates (exact / within coordinate ULP tolerance)
    # BEFORE topological pinch/edge verification so unwelded pinch vertices cannot evade QC.
    from scipy.spatial import cKDTree

    v_norm_zero = np.where(v_rel == 0.0, 0.0, v_rel)
    weld_pairs = cKDTree(v_norm_zero).query_pairs(r=weld_tol, output_type="ndarray")
    if len(weld_pairs) > 0:
        parent = np.arange(n_referenced, dtype=np.int64)

        def _pqc_find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = int(parent[x])
            return x

        for a_i, b_i in weld_pairs.tolist():
            ra, rb = _pqc_find(a_i), _pqc_find(b_i)
            if ra != rb:
                if ra < rb:
                    parent[rb] = ra
                else:
                    parent[ra] = rb
        roots = np.array([_pqc_find(i) for i in range(n_referenced)], dtype=np.int64)
        uniq_roots, inv_roots = np.unique(roots, return_inverse=True)
        f_welded = inv_roots[f_used].astype(np.int64, copy=False)
        if bool(
            np.any(
                (f_welded[:, 0] == f_welded[:, 1])
                | (f_welded[:, 1] == f_welded[:, 2])
                | (f_welded[:, 0] == f_welded[:, 2])
            )
        ):
            raise MeshError("lưới chứa tam giác suy biến sau khi hợp nhất đỉnh trùng tọa độ")
        v_welded = np.zeros((len(uniq_roots), 3), dtype=np.float64)
        counts = np.bincount(inv_roots, minlength=len(uniq_roots)).astype(np.float64)
        np.add.at(v_welded, inv_roots, v_rel)
        v_welded /= counts[:, None]
        v_rel = v_welded
        f_used = f_welded
        n_referenced = int(len(v_welded))
        if n_referenced < 3:
            raise MeshError("lưới cần ít nhất 3 đỉnh phân biệt sau hợp nhất tọa độ trùng")

    from ivn.mesh_ops import _CROSS_ROUNDOFF, _build_edge_table, _face_labels, _pinch_vertices

    p0 = v_rel[f_used[:, 0]]
    p1 = v_rel[f_used[:, 1]]
    p2 = v_rel[f_used[:, 2]]
    e01 = p1 - p0
    e12 = p2 - p1
    e20 = p0 - p2
    with np.errstate(over="ignore", invalid="ignore"):
        la = np.linalg.norm(e01, axis=1)
        lb = np.linalg.norm(e12, axis=1)
        lc = np.linalg.norm(e20, axis=1)
        l_min_tri = np.minimum(np.minimum(la, lb), lc)
        l_max_tri = np.maximum(np.maximum(la, lb), lc)
        if not (np.all(np.isfinite(l_min_tri)) and np.all(np.isfinite(l_max_tri))):
            raise MeshError("độ dài cạnh tam giác không hữu hạn")
        if bool(np.any(l_min_tri <= 0.0)):
            raise MeshError("lưới chứa cạnh có độ dài 0 (tam giác suy biến)")
        # Scale-normalized cross product avoids float64 overflow/underflow
        inv_l = 1.0 / l_max_tri
        u01 = e01 * inv_l[:, None]
        u02 = (p2 - p0) * inv_l[:, None]
        cr_norm = np.cross(u01, u02)
        a2_norm = np.linalg.norm(cr_norm, axis=1)
        if not np.all(np.isfinite(a2_norm)) or bool(np.any(a2_norm <= _CROSS_ROUNDOFF)):
            raise MeshError("lưới chứa tam giác diện tích 0 hoặc thẳng hàng (suy biến)")
        area2 = a2_norm * (l_max_tri * l_max_tri)
        if not np.all(np.isfinite(area2)):
            raise MeshError("diện tích tam giác tràn float64")
        ea = la * inv_l
        eb = lb * inv_l
        ec = lc * inv_l
        # Normalized circumradius / inradius ratio: R / (2r) = abc(a+b+c) / (4*(2A)^2) >= 1.0
        ar_all = (ea * eb * ec * (ea + eb + ec)) / (4.0 * a2_norm * a2_norm)
        if not np.all(np.isfinite(ar_all)):
            raise MeshError("tỉ lệ khung hình tam giác tràn vô cực")
        max_ar_raw = float(np.max(ar_all))
        if max_ar_raw > _PQC_MAX_ABS_COORD:
            raise MeshError("tỉ lệ khung hình tam giác vượt giới hạn số học")
        max_ar_meas = 1.0 if max_ar_raw < 1.0 else max_ar_raw

    min_edge_meas = float(np.min(l_min_tri))
    surface_area_mm2 = 0.5 * _pqc_safe_fsum(area2, "surface_area_mm2")
    if not _math.isfinite(surface_area_mm2) or surface_area_mm2 <= 0.0 or surface_area_mm2 > _PQC_MAX_ABS_COORD:
        raise MeshError("diện tích bề mặt không hữu hạn hoặc vượt giới hạn số học")

    # Weld coincident/near-coincident vertices before topology/non-manifold/pinch analysis (AUDIT-V2171 P1-1/P1-2)
    v_rel, f_used = _pqc_weld_coincident_vertices(v_rel, f_used, min_edge_meas)
    n_referenced = int(len(v_rel))
    if n_referenced < 3:
        raise MeshError("lưới cần ít nhất 3 đỉnh được tham chiếu sau hàn đỉnh trùng")

    et = _build_edge_table(f_used, n_referenced)
    gc = et.group_count
    n_edges = int(et.n_edges)
    n_faces = int(len(f_used))
    n_boundary_edges = int(np.sum(gc == 1))
    nm_edge_mask = gc > 2
    n_non_manifold_edges = int(np.sum(nm_edge_mask))

    two = np.flatnonzero(gc == 2)
    incons_two_mask = np.zeros(len(two), dtype=bool)
    if len(two):
        h1 = et.order[et.group_start[two]]
        h2 = et.order[et.group_start[two] + 1]
        incons_two_mask = et.a[h1] == et.a[h2]
        n_inconsistent_edges = int(np.sum(incons_two_mask))
    else:
        n_inconsistent_edges = 0

    pinch_mask = _pinch_vertices(f_used, et, n_referenced)
    nm_vert_mask = pinch_mask.copy()
    if n_non_manifold_edges > 0:
        hs = et.order[et.group_start[nm_edge_mask]]
        nm_vert_mask[et.a[hs]] = True
        nm_vert_mask[et.b[hs]] = True
    n_non_manifold_vertices = int(np.sum(nm_vert_mask))

    n_components, comp_labels = _face_labels(et)
    euler_characteristic = int(n_referenced - n_edges + n_faces)
    is_watertight = (n_boundary_edges == 0) and (n_non_manifold_edges == 0)
    is_closed_manifold = is_watertight and (n_inconsistent_edges == 0) and (n_non_manifold_vertices == 0)

    # Identify closed oriented components individually (never hide inverted closed shells inside open meshes)
    edge_first_half = et.order[et.group_start]
    edge_comp = comp_labels[edge_first_half // 3]
    bad_edge = gc != 2
    if len(two) and bool(np.any(incons_two_mask)):
        bad_edge[two[incons_two_mask]] = True
    comp_has_bad = np.zeros(n_components, dtype=bool)
    if bool(np.any(bad_edge)):
        comp_has_bad[edge_comp[bad_edge]] = True
    if n_non_manifold_vertices > 0:
        bad_v_faces = np.any(nm_vert_mask[f_used], axis=1)
        if bool(np.any(bad_v_faces)):
            comp_has_bad[comp_labels[bad_v_faces]] = True

    closed_comp_faces: _List[np.ndarray] = []
    comp_vols_list: _List[float] = []
    for cid in range(n_components):
        if comp_has_bad[cid]:
            continue
        fc = f_used[comp_labels == cid]
        if len(fc) == 0:
            continue
        closed_comp_faces.append(fc)
        comp_vols_list.append(_pqc_signed_volume_shifted(v_rel, fc))

    component_signed_volumes_mm3 = tuple(comp_vols_list)
    n_inverted_components = int(sum(1 for vc in component_signed_volumes_mm3 if vc <= 0.0))
    n_nested_shell_pairs = _pqc_count_nested_shell_pairs(v_rel, closed_comp_faces)

    if is_closed_manifold:
        volume_mm3: _Optional[float] = _math.fsum(component_signed_volumes_mm3)
        if not _math.isfinite(volume_mm3) or abs(volume_mm3) > _PQC_MAX_ABS_COORD:
            raise MeshError("tổng thể tích lưới không hữu hạn hoặc vượt giới hạn số học")
        volume_mm3 = 0.0 if volume_mm3 == 0.0 else float(volume_mm3)
    else:
        volume_mm3 = None

    n_self_intersections: _Optional[int]
    if chk_si:
        from ivn.mesh_selfint import self_intersections as _self_intersections

        try:
            si_res = _self_intersections(v_rel, f_used, check_patch=True)
        except MeshError:
            raise
        except Exception as exc:
            raise MeshError(f"lỗi kiểm tra tự giao lưới: {exc}") from exc
        if not isinstance(si_res, tuple) or len(si_res) < 2:
            raise MeshError("backend kiểm tra tự giao trả định dạng không hợp lệ")
        n_self_intersections = _pqc_int_scalar(
            si_res[0],
            "n_self_intersections",
            min_value=0,
            max_value=n_faces * (n_faces - 1) // 2,
        )
        if n_self_intersections == 0 and int(n_components) >= 2:
            n_contacts = _pqc_count_inter_shell_contacts(
                v_rel, f_used, comp_labels, int(n_components), weld_tol
            )
            if n_contacts > 0:
                n_self_intersections = min(n_contacts, n_faces * (n_faces - 1) // 2)
    else:
        n_self_intersections = None

    reasons = _pqc_expected_reasons(
        n_boundary_edges=n_boundary_edges,
        max_boundary_edges=max_bnd_thr,
        n_non_manifold_edges=n_non_manifold_edges,
        max_non_manifold_edges=max_nm_thr,
        n_non_manifold_vertices=n_non_manifold_vertices,
        n_inconsistent_edges=n_inconsistent_edges,
        check_self_intersections=chk_si,
        n_self_intersections=n_self_intersections,
        max_self_intersections=max_si_thr,
        min_edge_length_mm_measured=min_edge_meas,
        min_edge_length_mm=min_edge_thr,
        max_aspect_ratio_measured=max_ar_meas,
        max_aspect_ratio=max_ar_thr,
        n_inverted_components=n_inverted_components,
        n_nested_shell_pairs=n_nested_shell_pairs,
        volume_mm3=volume_mm3,
        min_wall_volume_mm3=min_vol_thr,
        edge_length_ulp_tol_mm=edge_ulp_tol,
    )
    passed = len(reasons) == 0
    return GuidePrintabilityMeshQC(
        part_id=clean_part_id,
        n_vertices=n_vertices,
        n_referenced_vertices=n_referenced,
        n_faces=n_faces,
        n_edges=n_edges,
        n_boundary_edges=n_boundary_edges,
        n_non_manifold_edges=n_non_manifold_edges,
        n_non_manifold_vertices=n_non_manifold_vertices,
        n_inconsistent_edges=n_inconsistent_edges,
        n_components=int(n_components),
        euler_characteristic=euler_characteristic,
        is_watertight=is_watertight,
        is_closed_manifold=is_closed_manifold,
        check_self_intersections=chk_si,
        n_self_intersections=n_self_intersections,
        min_edge_length_mm_measured=min_edge_meas,
        max_aspect_ratio_measured=max_ar_meas,
        surface_area_mm2=surface_area_mm2,
        volume_mm3=volume_mm3,
        component_signed_volumes_mm3=component_signed_volumes_mm3,
        n_inverted_components=n_inverted_components,
        n_nested_shell_pairs=n_nested_shell_pairs,
        min_edge_length_mm=min_edge_thr,
        max_aspect_ratio=max_ar_thr,
        min_wall_volume_mm3=min_vol_thr,
        max_self_intersections=max_si_thr,
        max_non_manifold_edges=max_nm_thr,
        max_boundary_edges=max_bnd_thr,
        status="PASS" if passed else "FAIL",
        passed=passed,
        failure_reasons=reasons,
        edge_length_ulp_tol_mm=edge_ulp_tol,
    )
