"""K18 - giảm số mặt bằng quadric edge collapse (Garland & Heckbert 1997) cho mesh kín đa tạp.

Thiết kế độc lập (không dùng thư viện ngoài, chỉ numpy). Giữ topology: điều kiện liên kết (link condition) cho
mỗi cạnh co (Dey, Edelsbrunner, Guha, Nekhayev 1999: co cạnh giữ đa tạp khi giao hai vòng láng giềng đúng bằng
hai đỉnh đối diện), chặn đảo mặt (pháp tuyến mới phải cùng phía pháp tuyến cũ). Vị trí đỉnh mới chọn trong
{a, b, trung điểm} theo sai số quadric nhỏ nhất (không giải hệ nên không có ca suy biến).

Sai số: mỗi mặt gốc đóng góp quadric của mặt phẳng đơn vị (trọng số 1, đơn vị mm^2), nên sqrt(cost) >= khoảng
cách từ đỉnh mới tới mặt phẳng mỗi mặt gốc đã gộp vào nó. ``max_error_mm`` BẮT BUỘC: dừng khi cạnh rẻ nhất có
sqrt(cost) > max_error_mm. Đây là cận theo MẶT PHẲNG, không phải Hausdorff tới tam giác: người gọi vẫn phải đo
(``guide_body`` đo khoảng cách đỉnh -> mesh gốc chính xác). Không có giá trị mặc định cho ``keep_fraction`` và
``max_error_mm``; hằng số 0.75 của BSR chỉ là giá trị quan sát.

Chỉ cho mesh kín: mọi cạnh đúng 2 mặt (fail closed nếu không).
"""
from __future__ import annotations

import heapq
import math
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np

from ivn.mesh_qc import MeshError, _materialize_non_array, _seq_has_bool_or_bad_container
from ivn.mesh_ops import mesh_topology_report

__all__ = ["MeshDecimateError", "DecimateResult", "decimate_quadric"]

_MIN_NORMAL_COS = 0.0      # pháp tuyến mới . pháp tuyến cũ phải > ngưỡng này (không đảo mặt)
_MIN_AREA_FRACTION = 1e-6  # mặt mới có diện tích < tỉ lệ này so với mặt cũ coi như suy biến -> không co


class MeshDecimateError(MeshError):
    """Đầu vào không hợp lệ hoặc mesh không đủ điều kiện (fail closed)."""


@dataclass(frozen=True)
class DecimateResult:
    vertices: np.ndarray
    faces: np.ndarray
    faces_before: int
    faces_after: int
    n_collapses: int
    max_collapse_error_mm: float   # sqrt(quadric cost) lớn nhất đã chấp nhận
    euler: int
    volume_mm3: float
    stopped_by: str                # "target" | "error_bound" | "no_valid_collapse"


def _positive(value: Any, name: str) -> float:
    if isinstance(value, (bool, np.bool_, str, bytes)):
        raise MeshDecimateError(f"{name}: cần số thực")
    if isinstance(value, np.ndarray):
        if value.ndim != 0 or value.dtype == bool or value.dtype.kind == "b":
            raise MeshDecimateError(f"{name}: cần số thực vô hướng (không nhận bool/mảng)")
        value = value.item()
        if isinstance(value, (bool, np.bool_)):
            raise MeshDecimateError(f"{name}: cần số thực")
    try:
        x = float(value)
    except (TypeError, ValueError, OverflowError):
        raise MeshDecimateError(f"{name}: không phải số thực hữu hạn trong miền float64") from None
    if not math.isfinite(x) or x <= 0.0:
        raise MeshDecimateError(f"{name}: phải hữu hạn và > 0, nhận {x!r}")
    return x


def _plane_quadrics(v: np.ndarray, f: np.ndarray):
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    n = np.cross(b - a, c - a)
    ln = np.linalg.norm(n, axis=1)
    if np.any(ln <= 0.0):
        raise MeshDecimateError("mesh có mặt diện tích 0: làm sạch trước")
    n /= ln[:, None]
    d = -np.einsum("ij,ij->i", n, a)
    p = np.concatenate([n, d[:, None]], axis=1)                  # (F, 4)
    return np.einsum("fi,fj->fij", p, p), n, ln * 0.5            # (F,4,4)


def _cross3(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def _sub3(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _err(Q: np.ndarray, p: np.ndarray) -> float:
    h = np.empty(4)
    h[:3] = p
    h[3] = 1.0
    return float(h @ Q @ h)


def _pre_boolean_angles(cosine: float, direction_dot: float, minimum: float) -> bool:
    """CAD!1801e3920. Equality is allowed at both angular limits."""
    return math.isfinite(cosine) and cosine >= minimum and abs(direction_dot) <= 0.999


def decimate_quadric(
    vertices: Any,
    faces: Any,
    *,
    keep_fraction: float,
    max_error_mm: float,
    protected_vertices: Optional[Any] = None,
    preserve_stl: bool = False,
    pre_boolean_min_cosine: Optional[float] = None,
) -> DecimateResult:
    """Giảm còn khoảng ``keep_fraction`` số mặt (0 < keep_fraction < 1), không vượt ``max_error_mm`` (xem docstring module).

    ``protected_vertices``: chỉ số đỉnh không được dời/gộp (cạnh có đầu mút được bảo vệ chỉ co vào đỉnh đó nếu đầu
    kia không được bảo vệ). Trả ``stopped_by`` cho biết có đạt mục tiêu hay không (không đạt = không lỗi).
    ``preserve_stl`` kiểm thêm cận làm tròn float32 trên từng mặt thay đổi ở mỗi lần co.
    ``pre_boolean_min_cosine`` chỉ để đối chiếu bộ lọc góc CAD!1801e3920 trước Boolean.
    Khi chỉ định, kiểm thêm cả hai quạt mặt sau các điều kiện gốc. Không thay cận sai số.
    """
    if not isinstance(preserve_stl, (bool, np.bool_)):
        raise MeshDecimateError("preserve_stl phải là bool")
    kf = _positive(keep_fraction, "keep_fraction")
    if kf >= 1.0:
        raise MeshDecimateError("keep_fraction phải < 1")
    tol = _positive(max_error_mm, "max_error_mm")
    if pre_boolean_min_cosine is not None:
        pre_boolean_min_cosine = _positive(pre_boolean_min_cosine, "pre_boolean_min_cosine")
        if pre_boolean_min_cosine > 1.0:
            raise MeshDecimateError("pre_boolean_min_cosine phải <= 1")
    try:
        v_mat = _materialize_non_array(vertices)
        if _seq_has_bool_or_bad_container(v_mat):
            raise MeshDecimateError("vertices không được chứa kiểu bool")
        f_mat = _materialize_non_array(faces)
        if _seq_has_bool_or_bad_container(f_mat):
            raise MeshDecimateError("faces không được chứa kiểu bool")
    except MeshDecimateError:
        raise
    except MeshError as exc:
        raise MeshDecimateError(str(exc)) from None

    try:
        v_raw = np.asarray(v_mat)
    except (TypeError, ValueError, OverflowError):
        raise MeshDecimateError("vertices không hợp lệ hoặc tràn giới hạn số học") from None
    if v_raw.dtype == bool or v_raw.dtype.kind == "b":
        raise MeshDecimateError("vertices không được chứa kiểu bool")
    try:
        v = np.array(v_raw, dtype=np.float64)
    except (TypeError, ValueError, OverflowError):
        raise MeshDecimateError("vertices không chuyển được sang float64") from None

    try:
        f = np.array(f_mat)
    except (TypeError, ValueError, OverflowError):
        raise MeshDecimateError("faces không hợp lệ hoặc tràn giới hạn số học") from None
    if v.ndim != 2 or v.shape[1] != 3 or f.ndim != 2 or f.shape[1] != 3 or f.shape[0] < 8:
        raise MeshDecimateError("cần vertices (N,3) và faces (M>=8,3)")
    if f.dtype == bool or f.dtype.kind == "b":
        raise MeshDecimateError("faces không được chứa kiểu bool")
    if f.dtype == object:
        for elem in f.flat:
            if isinstance(elem, (bool, np.bool_)) or not isinstance(elem, (int, np.integer)):
                raise MeshDecimateError("faces phải là số nguyên")
        try:
            f = f.astype(np.int64)
        except (TypeError, ValueError, OverflowError):
            raise MeshDecimateError("chỉ số faces tràn int64") from None
    elif f.dtype.kind not in "iu":
        raise MeshDecimateError("faces phải là số nguyên")
    else:
        try:
            f = f.astype(np.int64)
        except OverflowError:
            raise MeshDecimateError("chỉ số faces tràn int64") from None
    if not np.all(np.isfinite(v)):
        raise MeshDecimateError("vertices chứa NaN/Inf")
    if f.min() < 0 or f.max() >= v.shape[0]:
        raise MeshDecimateError("chỉ số mặt ngoài phạm vi")
    # Stabilize floating-point accumulation and heap tie breaks under
    # vertex, face and cyclic corner permutations. Remap protected IDs too.
    order = np.lexsort(v.T[::-1])
    v_world = v[order]
    f = np.argsort(order)[f]
    f = np.take_along_axis(f, (np.argmin(f, axis=1)[:, None] + np.arange(3)) % 3, axis=1)
    f = f[np.lexsort(f.T[::-1])]
    # Recenter vertices before topology volume & plane-quadric construction to eliminate O(T^2)
    # quadric d^2 cancellation drift at large world translations (e.g., T=1e6).
    with np.errstate(over="ignore", invalid="ignore"):
        c0 = np.mean(v_world, axis=0)
        if not bool(np.all(np.isfinite(c0))):
            raise MeshDecimateError("vertices tràn số học khi tính trọng tâm")
        c_shift = c0 + np.mean(v_world - c0, axis=0)
        if not bool(np.all(np.isfinite(c_shift))):
            raise MeshDecimateError("vertices tràn số học khi tinh chỉnh trọng tâm")
        v = v_world - c_shift
    if not bool(np.all(np.isfinite(v))):
        raise MeshDecimateError("vertices không hữu hạn sau khi chuẩn hóa trọng tâm")
    before = mesh_topology_report(v, f)
    if (not before.is_closed_manifold or before.n_zero_area_faces or before.n_duplicate_vertices
            or not np.isfinite(before.signed_volume) or before.signed_volume == 0):
        raise MeshDecimateError("Decimate input: expected a closed oriented manifold")
    nv, nf0 = v.shape[0], f.shape[0]
    # Exact world coordinates for vertices never moved off an original/endpoint position. The recentered
    # working copy ``v`` rounds ``v_world - c_shift + c_shift`` by up to 1 ULP, which would break the
    # bit-for-bit preservation of protected/unmoved vertices; those keep their original bits instead.
    v_world_cur = v_world.copy()
    exact_world = np.ones(nv, dtype=bool)
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    prot = np.zeros(nv, dtype=bool)
    if protected_vertices is not None:
        if isinstance(protected_vertices, (bool, np.bool_, str, bytes)):
            raise MeshDecimateError("protected_vertices: chỉ số nguyên trong phạm vi")
        try:
            if _seq_has_bool_or_bad_container(protected_vertices):
                raise MeshDecimateError("protected_vertices không được chứa bool")
            pv = np.asarray(protected_vertices)
        except MeshDecimateError:
            raise
        except (MeshError, TypeError, ValueError, OverflowError):
            raise MeshDecimateError("protected_vertices: chỉ số nguyên trong phạm vi") from None
        if pv.size:
            if pv.dtype == bool or pv.dtype.kind == "b":
                raise MeshDecimateError("protected_vertices không được chứa bool")
            if pv.dtype == object:
                for elem in pv.flat:
                    if isinstance(elem, (bool, np.bool_)) or not isinstance(elem, (int, np.integer)):
                        raise MeshDecimateError("protected_vertices: chỉ số nguyên trong phạm vi")
                try:
                    pv = pv.astype(np.int64)
                except (TypeError, ValueError, OverflowError):
                    raise MeshDecimateError("protected_vertices: chỉ số nguyên trong phạm vi") from None
            elif pv.dtype.kind not in "iu":
                raise MeshDecimateError("protected_vertices: chỉ số nguyên trong phạm vi")
            if int(pv.min()) < 0 or int(pv.max()) >= nv:
                raise MeshDecimateError("protected_vertices: chỉ số nguyên trong phạm vi")
            prot[pv.astype(np.int64)] = True

    prot = prot[order]
    K, _, _ = _plane_quadrics(v, f)
    Q = np.zeros((nv, 4, 4))
    for k in range(3):
        np.add.at(Q, f[:, k], K)
    del K

    tri = [tuple(int(x) for x in row) for row in f]
    alive = [True] * nf0
    vf = [set() for _ in range(nv)]
    for i, t in enumerate(tri):
        for x in t:
            vf[x].add(i)
    valive = np.ones(nv, dtype=bool)
    ver = np.zeros(nv, dtype=np.int64)

    vl = [(float(r[0]), float(r[1]), float(r[2])) for r in v]
    # All candidates stay inside the original bounding box. One float32
    # ulp per coordinate (in world coordinates v_world) bounds the rounding errors of both edge endpoints.
    edge_error = 0.0
    if preserve_stl:
        with np.errstate(over="ignore", invalid="ignore"):
            ulp = np.spacing(np.max(np.abs(v_world), axis=0).astype(np.float32))
            edge_error = float(np.linalg.norm(ulp.astype(float)))
        if not math.isfinite(edge_error):
            raise MeshDecimateError("Không thể biểu diễn lưới ở độ chính xác STL")

    def nbrs(x):
        return {y for fi in vf[x] for y in tri[fi] if y != x}

    def edge_entry(a, b):
        Qs = Q[a] + Q[b]
        if prot[a] and prot[b]:
            return None
        if prot[a]:
            cands = (v[a],)
        elif prot[b]:
            cands = (v[b],)
        else:
            cands = (v[a], v[b], 0.5 * (v[a] + v[b]))
        best, bp = None, None
        for p in cands:
            c = _err(Qs, p)
            if best is None or c < best:
                best, bp = c, p
        return (max(best, 0.0), a, b, int(ver[a]), int(ver[b]), bp.copy())

    # khởi tạo hàng đợi (vector hóa cho 3 ứng viên)
    ue = np.unique(np.sort(e, axis=1), axis=0)
    Qs = Q[ue[:, 0]] + Q[ue[:, 1]]
    pa, pb = v[ue[:, 0]], v[ue[:, 1]]
    cand = np.stack([pa, pb, 0.5 * (pa + pb)], axis=1)                       # (E,3,3)
    h = np.concatenate([cand, np.ones(cand.shape[:2] + (1,))], axis=2)       # (E,3,4)
    cost = np.einsum("eci,eij,ecj->ec", h, Qs, h)
    pa_p, pb_p = prot[ue[:, 0]], prot[ue[:, 1]]
    cost[pa_p & ~pb_p, 1:] = np.inf
    cost[pb_p & ~pa_p, 0] = np.inf
    cost[pb_p & ~pa_p, 2] = np.inf
    cost[pa_p & pb_p, :] = np.inf
    ci = np.argmin(cost, axis=1)
    cmin = np.maximum(cost[np.arange(ue.shape[0]), ci], 0.0)
    heap = []
    for k in np.flatnonzero(np.isfinite(cmin)):
        heap.append((float(cmin[k]), int(ue[k, 0]), int(ue[k, 1]), 0, 0, cand[k, ci[k]].copy()))
    heapq.heapify(heap)

    n_faces = nf0
    target = max(4, int(math.ceil(kf * nf0)))
    tol2 = tol * tol
    max_cost = 0.0
    n_col = 0
    stopped = "no_valid_collapse"
    while heap:
        if n_faces <= target:
            stopped = "target"
            break
        cst, a, b, va, vb, pos = heapq.heappop(heap)
        if not (valive[a] and valive[b]) or ver[a] != va or ver[b] != vb:
            continue
        if cst > tol2:
            stopped = "error_bound"
            break
        fa, fb = vf[a], vf[b]
        both = fa & fb
        if len(both) != 2:
            continue
        opp = set()
        for fi in both:
            opp.update(y for y in tri[fi] if y != a and y != b)
        na, nb = nbrs(a), nbrs(b)
        # In a tetrahedron the opposite edge is also shared by both
        # links. Collapsing would leave two coincident triangles.
        if (na & nb) != opp:
            continue
        if all(any(opp.issubset(tri[fi]) for fi in fan - both) for fan in (fa, fb)):
            continue
        ok = True
        pa, pb_, pp = vl[a], vl[b], (float(pos[0]), float(pos[1]), float(pos[2]))
        for x in (a, b):
            for fi in vf[x]:
                if fi in both:
                    continue
                t = tri[fi]
                p_old = [vl[i] for i in t]
                p_new = [pp if i == x else vl[i] for i in t]
                n_old = _cross3(_sub3(p_old[1], p_old[0]), _sub3(p_old[2], p_old[0]))
                u, w = _sub3(p_new[1], p_new[0]), _sub3(p_new[2], p_new[0])
                n_new = _cross3(u, w)
                lo = math.sqrt(n_old[0] * n_old[0] + n_old[1] * n_old[1] + n_old[2] * n_old[2])
                ln_ = math.sqrt(n_new[0] * n_new[0] + n_new[1] * n_new[1] + n_new[2] * n_new[2])
                dot = n_old[0] * n_new[0] + n_old[1] * n_new[1] + n_old[2] * n_new[2]
                if ln_ <= _MIN_AREA_FRACTION * lo or dot <= _MIN_NORMAL_COS * lo * ln_:
                    ok = False
                    break
                if pre_boolean_min_cosine is not None:
                    # Measure the two rays *from the collapse point*, which
                    # need not be corner 0 of this surviving triangle.
                    r, s = (_sub3(vl[i], pp) for i in t if i != x)
                    denom = math.hypot(*r) * math.hypot(*s)
                    if not denom or not _pre_boolean_angles(
                        dot / (lo * ln_), sum(a1 * b1 for a1, b1 in zip(r, s)) / denom,
                        pre_boolean_min_cosine,
                    ):
                        ok = False
                        break
                if preserve_stl and pp != vl[x]:
                    # Bound |(u+du) x (w+dw) - u x w| on the current
                    # one-ring, including previously collapsed neighbours.
                    error = edge_error * (math.hypot(*u) + math.hypot(*w) + edge_error)
                    if dot <= lo * error:
                        ok = False
                        break
            if not ok:
                break
        if not ok:
            continue
        # co b -> a
        if np.array_equal(pos, v[a]) and exact_world[a]:
            pass  # a keeps its exact world bits
        elif np.array_equal(pos, v[b]) and exact_world[b]:
            v_world_cur[a] = v_world_cur[b]
            exact_world[a] = True
        else:
            exact_world[a] = False
        v[a] = pos
        vl[a] = pp
        Q[a] = Q[a] + Q[b]
        for fi in list(fb):
            if fi in both:
                for y in tri[fi]:
                    if y != b:
                        vf[y].discard(fi)
                alive[fi] = False
                n_faces -= 1
            else:
                t = tri[fi]
                tri[fi] = tuple(a if y == b else y for y in t)
                vf[a].add(fi)
        for fi in both:
            vf[a].discard(fi)
        fb.clear()
        valive[b] = False
        ver[a] += 1
        prot[a] = prot[a] or prot[b]
        max_cost = max(max_cost, cst)
        n_col += 1
        for y in nbrs(a):
            ent = edge_entry(min(a, y), max(a, y))
            if ent is not None:
                heapq.heappush(heap, ent)
    else:
        stopped = "target" if n_faces <= target else "no_valid_collapse"

    keep_f = [i for i in range(nf0) if alive[i]]
    nf = np.asarray([tri[i] for i in keep_f], dtype=np.int64).reshape(-1, 3)
    used = np.unique(nf)
    remap = np.full(nv, -1, dtype=np.int64)
    remap[used] = np.arange(used.shape[0])
    after = mesh_topology_report(v[used], remap[nf])
    if (not after.is_closed_manifold or after.n_zero_area_faces or after.n_duplicate_vertices
            or after.euler_characteristic != before.euler_characteristic
            or after.n_components != before.n_components or not np.isfinite(after.signed_volume)
            or before.signed_volume * after.signed_volume <= 0):
        raise MeshDecimateError("Decimate output: invalid topology or volume")
    out_vertices = np.where(exact_world[used, None], v_world_cur[used], v[used] + c_shift)
    if not bool(np.all(np.isfinite(out_vertices))):
        raise MeshDecimateError("Decimate output: non-finite restored vertices")
    return DecimateResult(
        euler=after.euler_characteristic,
        volume_mm3=after.signed_volume,
        vertices=out_vertices,
        faces=remap[nf],
        faces_before=nf0,
        faces_after=int(nf.shape[0]),
        n_collapses=n_col,
        max_collapse_error_mm=math.sqrt(max_cost),
        stopped_by=stopped,
    )


# =============================================================================
# V2-99 (BSP-M6/M8): Bidirectional Decimation Geometric Fidelity QC
# =============================================================================

from dataclasses import fields as _dqc_dc_fields
from typing import List as _DqcList, Tuple as _DqcTuple

_DQC_MAX_ABS_VAL: float = 1e100
_DQC_ALLOWED_STATUSES = frozenset({"PASS", "FAIL", "UNKNOWN"})

DECIMATION_QC_FAILURE_REASONS = frozenset(
    {
        "HAUSDORFF_EXCEEDED",
        "HAUSDORFF_UPPER_BOUND_UNVERIFIED",
        "RMS_EXCEEDED",
        "VOLUME_DRIFT_EXCEEDED",
        "VOLUME_DRIFT_UNVERIFIABLE",
        "ORIENTATION_OR_VOLUME_SIGN_INVALID",
        "TOPOLOGY_NOT_PRESERVED",
    }
)


def _dqc_wrap_mesh_error(fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except MeshDecimateError:
        raise
    except MeshError as exc:
        raise MeshDecimateError(str(exc)) from exc


def _dqc_real_scalar(
    value: Any,
    name: str,
    *,
    allow_zero: bool = False,
    allow_negative: bool = False,
    min_value: Optional[float] = None,
    max_abs: float = _DQC_MAX_ABS_VAL,
    exact_float: bool = False,
) -> float:
    from ivn.mesh_qc import _pqc_real_scalar

    return _dqc_wrap_mesh_error(
        _pqc_real_scalar,
        value,
        name,
        allow_zero=allow_zero,
        allow_negative=allow_negative,
        min_value=min_value,
        max_abs=max_abs,
        exact_float=exact_float,
    )


def _dqc_int_scalar(
    value: Any,
    name: str,
    *,
    min_value: int = 0,
    max_value: int = (1 << 62),
    exact_int: bool = False,
) -> int:
    from ivn.mesh_qc import _pqc_int_scalar

    return _dqc_wrap_mesh_error(
        _pqc_int_scalar,
        value,
        name,
        min_value=min_value,
        max_value=max_value,
        exact_int=exact_int,
    )


def _dqc_bool_scalar(value: Any, name: str, *, exact_bool: bool = False) -> bool:
    from ivn.mesh_qc import _pqc_bool_scalar

    return _dqc_wrap_mesh_error(_pqc_bool_scalar, value, name, exact_bool=exact_bool)


def _dqc_prepare_mesh(raw_v: Any, raw_f: Any, label: str):
    """Validate mesh strictly (no bool/NaN/Inf/10**400/1e200/uint64 overflow/degenerate faces) and compact."""
    from ivn.mesh_ops import _CROSS_ROUNDOFF, _build_edge_table, _face_labels, _pinch_vertices
    from ivn.mesh_qc import _pqc_coerce_faces, _pqc_coerce_vertices, _pqc_signed_volume_shifted

    v = _dqc_wrap_mesh_error(_pqc_coerce_vertices, raw_v, f"{label}_v")
    f = _dqc_wrap_mesh_error(_pqc_coerce_faces, raw_f, len(v), f"{label}_f")
    if bool(np.any((f[:, 0] == f[:, 1]) | (f[:, 1] == f[:, 2]) | (f[:, 0] == f[:, 2]))):
        raise MeshDecimateError(f"{label}: chứa tam giác lặp chỉ số đỉnh (suy biến)")

    ref_idx = np.unique(f)
    n_ref = int(len(ref_idx))
    if n_ref < 3:
        raise MeshDecimateError(f"{label}: cần ít nhất 3 đỉnh được tham chiếu")
    remap = np.full(len(v), -1, dtype=np.int64)
    remap[ref_idx] = np.arange(n_ref, dtype=np.int64)
    f_used = remap[f]
    v_used = v[ref_idx]

    # Validate non-degenerate triangles in local shifted frame (SE(3) safe)
    from ivn.mesh_qc import _pqc_two_pass_centroid

    c_local = _dqc_wrap_mesh_error(_pqc_two_pass_centroid, v_used)
    v_loc = v_used - c_local
    p0, p1, p2 = v_loc[f_used[:, 0]], v_loc[f_used[:, 1]], v_loc[f_used[:, 2]]
    e01, e12, e20 = p1 - p0, p2 - p1, p0 - p2
    with np.errstate(over="ignore", invalid="ignore"):
        la = np.linalg.norm(e01, axis=1)
        lb = np.linalg.norm(e12, axis=1)
        lc = np.linalg.norm(e20, axis=1)
        l_min = np.minimum(np.minimum(la, lb), lc)
        l_max = np.maximum(np.maximum(la, lb), lc)
        if not (np.all(np.isfinite(l_min)) and np.all(np.isfinite(l_max))) or bool(np.any(l_min <= 0.0)):
            raise MeshDecimateError(f"{label}: chứa cạnh độ dài 0 hoặc tràn số học")
        inv_l = 1.0 / l_max
        a2_norm = np.linalg.norm(np.cross(e01 * inv_l[:, None], (p2 - p0) * inv_l[:, None]), axis=1)
        if not np.all(np.isfinite(a2_norm)) or bool(np.any(a2_norm <= _CROSS_ROUNDOFF)):
            raise MeshDecimateError(f"{label}: chứa tam giác diện tích 0 hoặc thẳng hàng (suy biến)")

    et = _build_edge_table(f_used, n_ref)
    gc = et.group_count
    n_edges = int(et.n_edges)
    n_faces = int(len(f_used))
    n_boundary = int(np.sum(gc == 1))
    nm_edge_mask = gc > 2
    n_nm_edges = int(np.sum(nm_edge_mask))

    two = np.flatnonzero(gc == 2)
    incons_two = np.zeros(len(two), dtype=bool)
    if len(two):
        h1 = et.order[et.group_start[two]]
        h2 = et.order[et.group_start[two] + 1]
        incons_two = et.a[h1] == et.a[h2]
        n_incons = int(np.sum(incons_two))
    else:
        n_incons = 0

    pinch = _pinch_vertices(f_used, et, n_ref)
    nm_vert = pinch.copy()
    if n_nm_edges > 0:
        hs = et.order[et.group_start[nm_edge_mask]]
        nm_vert[et.a[hs]] = True
        nm_vert[et.b[hs]] = True
    n_nm_verts = int(np.sum(nm_vert))
    n_comp, comp_labels = _face_labels(et)
    euler = int(n_ref - n_edges + n_faces)
    is_closed = (n_boundary == 0) and (n_nm_edges == 0) and (n_nm_verts == 0) and (n_incons == 0)

    # Sorted per-component Euler characteristics (detects handle swaps like (-2, 2) -> (0, 0) with identical total Euler)
    if n_comp == 1:
        component_eulers: _DqcTuple[int, ...] = (euler,)
    elif is_closed:
        edge_first_half = et.order[et.group_start]
        edge_comp = comp_labels[edge_first_half // 3]
        e_counts = np.bincount(edge_comp, minlength=n_comp)
        comp_eulers_list: _DqcList[int] = []
        for cid in range(n_comp):
            fc = f_used[comp_labels == cid]
            vc_cnt = int(len(np.unique(fc)))
            comp_eulers_list.append(vc_cnt - int(e_counts[cid]) + int(len(fc)))
        component_eulers = tuple(sorted(comp_eulers_list))
    else:
        comp_eulers_list = []
        for cid in range(n_comp):
            fc = f_used[comp_labels == cid]
            vc_cnt = int(len(np.unique(fc)))
            e_all = np.vstack((fc[:, [0, 1]], fc[:, [1, 2]], fc[:, [2, 0]]))
            e_min = np.minimum(e_all[:, 0], e_all[:, 1])
            e_max = np.maximum(e_all[:, 0], e_all[:, 1])
            ec_cnt = int(len(np.unique(e_min * (n_ref + 1) + e_max)))
            comp_eulers_list.append(vc_cnt - ec_cnt + int(len(fc)))
        component_eulers = tuple(sorted(comp_eulers_list))

    n_inv_comp = 0
    volume_mm3: Optional[float] = None
    if is_closed:
        comp_vols: _DqcList[float] = []
        for cid in range(n_comp):
            fc = f_used[comp_labels == cid]
            vc = _dqc_wrap_mesh_error(_pqc_signed_volume_shifted, v_loc, fc)
            comp_vols.append(vc)
            if vc <= 0.0:
                n_inv_comp += 1
        vol_sum = math.fsum(comp_vols)
        if not math.isfinite(vol_sum) or abs(vol_sum) > _DQC_MAX_ABS_VAL:
            raise MeshDecimateError(f"{label}: thể tích không hữu hạn hoặc vượt giới hạn số học")
        volume_mm3 = 0.0 if vol_sum == 0.0 else float(vol_sum)

    ue = et.unique_edges()
    return {
        "v_used": v_used,
        "f_used": f_used,
        "ue": ue,
        "n_faces": n_faces,
        "euler": euler,
        "component_eulers": component_eulers,
        "n_components": int(n_comp),
        "n_boundary_edges": n_boundary,
        "n_non_manifold_edges": n_nm_edges,
        "n_non_manifold_vertices": n_nm_verts,
        "n_inconsistent_edges": n_incons,
        "is_closed_manifold": is_closed,
        "volume_mm3": volume_mm3,
        "n_inverted_components": int(n_inv_comp),
    }


_DQC_MAX_EXTRA_SAMPLES: int = 12_000
_DQC_MAX_SUBDIV_ORDER: int = 48


def _dqc_surface_samples(
    v_rel: np.ndarray,
    f_used: np.ndarray,
    ue: np.ndarray,
    *,
    target_step_mm: Optional[float] = None,
) -> np.ndarray:
    """Vertices + face centroids + unique undirected edge midpoints + adaptive coarse-triangle lattice.

    100% SE(3)-covariant and corner-permutation symmetric. Triangles whose longest edge exceeds
    ``target_step_mm`` receive a symmetric barycentric lattice (capped at ``_DQC_MAX_EXTRA_SAMPLES``)
    so local notches/carvings on coarse faces cannot slip between vertices/midpoints.
    """
    centroids = (v_rel[f_used[:, 0]] + v_rel[f_used[:, 1]] + v_rel[f_used[:, 2]]) / 3.0
    mids = 0.5 * (v_rel[ue[:, 0]] + v_rel[ue[:, 1]])
    parts = [v_rel, centroids, mids]

    if target_step_mm is not None and target_step_mm > 0.0:
        p0, p1, p2 = v_rel[f_used[:, 0]], v_rel[f_used[:, 1]], v_rel[f_used[:, 2]]
        l_max = np.maximum(
            np.maximum(np.linalg.norm(p1 - p0, axis=1), np.linalg.norm(p2 - p1, axis=1)),
            np.linalg.norm(p0 - p2, axis=1),
        )
        coarse_ids = np.flatnonzero(l_max > target_step_mm * (1.0 + 1e-9))
        if 0 < len(coarse_ids) <= 15_000:
            max_ord_f = float(_DQC_MAX_SUBDIV_ORDER)
            with np.errstate(over="ignore", invalid="ignore"):
                ratio = l_max[coarse_ids] / float(target_step_mm)
            if bool(np.any(np.isnan(ratio))):
                raise MeshDecimateError("tỉ lệ chia lưới bề mặt không hợp lệ (NaN)")
            k_f = np.ceil(np.minimum(ratio, max_ord_f) - 1e-9)
            k_arr = np.clip(k_f, 3.0, max_ord_f).astype(np.int64)
            pts_per = (k_arr + 1) * (k_arr + 2) // 2 - 3
            tot_extra = int(pts_per.sum())
            if tot_extra > _DQC_MAX_EXTRA_SAMPLES:
                scale = math.sqrt(float(tot_extra) / float(_DQC_MAX_EXTRA_SAMPLES))
                h_eff = float(target_step_mm) * scale
                with np.errstate(over="ignore", invalid="ignore"):
                    ratio_eff = l_max[coarse_ids] / h_eff
                if bool(np.any(np.isnan(ratio_eff))):
                    raise MeshDecimateError("tỉ lệ chia lưới bề mặt sau co giãn không hợp lệ (NaN)")
                k_eff_f = np.ceil(np.minimum(ratio_eff, max_ord_f) - 1e-9)
                k_arr = np.clip(k_eff_f, 2.0, max_ord_f).astype(np.int64)
                while True:
                    pts_per = np.where(k_arr >= 3, (k_arr + 1) * (k_arr + 2) // 2 - 3, 0)
                    if int(pts_per.sum()) <= _DQC_MAX_EXTRA_SAMPLES:
                        break
                    if not bool(np.any(k_arr > 2)):
                        k_arr[:] = 2
                        break
                    k_arr = np.where(k_arr > 2, k_arr - 1, 2)
            for k_val in np.unique(k_arr).tolist():
                if k_val < 3:
                    continue
                g_ids = coarse_ids[k_arr == k_val]
                ii = []
                jj = []
                for a_i in range(k_val + 1):
                    for b_j in range(k_val + 1 - a_i):
                        c_k = k_val - a_i - b_j
                        if a_i == k_val or b_j == k_val or c_k == k_val:
                            continue
                        ii.append(a_i)
                        jj.append(b_j)
                w0 = np.asarray(ii, dtype=np.float64) / float(k_val)
                w1 = np.asarray(jj, dtype=np.float64) / float(k_val)
                w2 = 1.0 - w0 - w1
                fc = f_used[g_ids]
                pts_k = (
                    v_rel[fc[:, 0]][:, None, :] * w0[None, :, None]
                    + v_rel[fc[:, 1]][:, None, :] * w1[None, :, None]
                    + v_rel[fc[:, 2]][:, None, :] * w2[None, :, None]
                ).reshape(-1, 3)
                parts.append(pts_k)

    samples = np.vstack(parts)
    if not np.all(np.isfinite(samples)):
        raise MeshDecimateError("điểm lấy mẫu bề mặt không hữu hạn")
    return samples


class _DqcTargetSurface:
    """Reusable radius-stratified exact point-to-triangle distance query structure."""

    def __init__(self, v: np.ndarray, f: np.ndarray, *, knn: int = 8) -> None:
        from scipy.spatial import cKDTree

        self.a = v[f[:, 0]]
        self.b = v[f[:, 1]]
        self.c = v[f[:, 2]]
        self.nt = int(len(self.a))
        if self.nt == 0:
            raise MeshDecimateError("lưới rỗng khi khởi tạo bộ tìm khoảng cách")
        self.knn = int(knn)
        self.cent = (self.a + self.b + self.c) / 3.0
        self.rad = np.max(
            np.stack(
                [
                    np.linalg.norm(self.a - self.cent, axis=1),
                    np.linalg.norm(self.b - self.cent, axis=1),
                    np.linalg.norm(self.c - self.cent, axis=1),
                ],
                axis=0,
            ),
            axis=0,
        )
        self.tri_lo = np.minimum(np.minimum(self.a, self.b), self.c)
        self.tri_hi = np.maximum(np.maximum(self.a, self.b), self.c)
        self.local_span = float(max(np.max(self.tri_hi - self.tri_lo), 1.0))
        self.mesh_span = float(max(np.max(self.tri_hi.max(axis=0) - self.tri_lo.min(axis=0)), 1.0))
        self.pad_eps = 1e-12 * max(1.0, self.mesh_span)
        self.zero_tol2 = (1e-14 * self.local_span) ** 2

        self.global_tree = None
        self.buckets: _DqcList[Any] = []
        if self.nt > 64:
            self.global_tree = cKDTree(self.cent)
            pos_rad = self.rad[self.rad > 0.0]
            r_base = max(float(np.median(pos_rad)) if len(pos_rad) else 1e-6, 1e-12)
            with np.errstate(divide="ignore", invalid="ignore"):
                ratio = np.maximum(self.rad / r_base, 1.0)
                b_idx = np.floor(np.log2(ratio)).astype(np.int64)
            b_idx = np.clip(b_idx, 0, 12)
            for bid in sorted(np.unique(b_idx).tolist(), reverse=True):
                ids = np.flatnonzero(b_idx == bid)
                b_cent = self.cent[ids]
                b_rad = self.rad[ids]
                b_lo = self.tri_lo[ids]
                b_hi = self.tri_hi[ids]
                b_rmax = float(b_rad.max())
                b_tree = cKDTree(b_cent) if len(ids) > 512 else None
                self.buckets.append((ids, b_cent, b_rad, b_lo, b_hi, b_rmax, b_tree))

    def distances(self, points: np.ndarray) -> np.ndarray:
        """100% vectorized exact point-to-triangle unsigned distance (zero Python per-pair loops)."""
        from ivn.mesh_offset import _point_tri_dist2

        n_pts = int(len(points))
        if n_pts == 0:
            raise MeshDecimateError("tập mẫu rỗng khi tính khoảng cách")
        a, b, c, nt = self.a, self.b, self.c, self.nt

        if nt <= 64 and n_pts * nt <= 200_000:
            qi = np.repeat(np.arange(n_pts, dtype=np.int64), nt)
            ti = np.tile(np.arange(nt, dtype=np.int64), n_pts)
            d2 = _point_tri_dist2(points[qi], a[ti], b[ti], c[ti]).reshape(n_pts, nt)
            return np.sqrt(np.maximum(d2.min(axis=1), 0.0))

        if self.global_tree is None:
            from scipy.spatial import cKDTree

            self.global_tree = cKDTree(self.cent)
            self.buckets = [
                (
                    np.arange(nt, dtype=np.int64),
                    self.cent,
                    self.rad,
                    self.tri_lo,
                    self.tri_hi,
                    float(self.rad.max()),
                    None,
                )
            ]

        k_glob = min(self.knn, nt)
        pad_eps = self.pad_eps
        zero_tol2 = self.zero_tol2
        out_d = np.empty(n_pts, dtype=np.float64)
        step = 10_000

        for s0 in range(0, n_pts, step):
            p = points[s0 : s0 + step]
            m_p = int(len(p))
            best2 = np.full(m_p, np.inf, dtype=np.float64)

            _, nn = self.global_tree.query(p, k=k_glob)
            nn = np.asarray(nn, dtype=np.int64).reshape(m_p, k_glob)
            for j in range(k_glob):
                t = nn[:, j]
                best2 = np.minimum(best2, _point_tri_dist2(p, a[t], b[t], c[t]))

            active = np.flatnonzero(best2 > zero_tol2)
            if len(active) > 0:
                for ids, _b_cent, _b_rad, b_lo, b_hi, _b_rmax, b_tree in self.buckets:
                    if b_tree is not None and len(ids) == nt:
                        continue
                    pa = p[active]
                    if b_tree is None:
                        ub_a = np.sqrt(best2[active])
                        sub_step = 2048
                        for a0 in range(0, len(active), sub_step):
                            pa_s = pa[a0 : a0 + sub_step]
                            act_s = active[a0 : a0 + sub_step]
                            pad = ub_a[a0 : a0 + sub_step, None, None] + pad_eps
                            in_box = np.all(
                                (pa_s[:, None, :] >= b_lo[None, :, :] - pad)
                                & (pa_s[:, None, :] <= b_hi[None, :, :] + pad),
                                axis=2,
                            )
                            if bool(np.any(in_box)):
                                qi_loc, loc_j = np.nonzero(in_box)
                                ti = ids[loc_j]
                                d2 = _point_tri_dist2(pa_s[qi_loc], a[ti], b[ti], c[ti])
                                np.minimum.at(best2, act_s[qi_loc], d2)
                    else:
                        k_b = min(self.knn, len(ids))
                        _, b_nn = b_tree.query(pa, k=k_b)
                        b_nn = np.asarray(b_nn, dtype=np.int64).reshape(len(active), k_b)
                        b_best = best2[active]
                        for j in range(k_b):
                            t = ids[b_nn[:, j]]
                            b_best = np.minimum(b_best, _point_tri_dist2(pa, a[t], b[t], c[t]))
                        best2[active] = b_best
                    active = np.flatnonzero(best2 > zero_tol2)
                    if len(active) == 0:
                        break

            for ids, _b_cent, _b_rad, b_lo, b_hi, b_rmax, b_tree in self.buckets:
                if b_tree is None:
                    continue
                active = np.flatnonzero(best2 > zero_tol2)
                if len(active) == 0:
                    break
                pa = p[active]
                ub = np.sqrt(best2[active])
                cand = b_tree.query_ball_point(pa, r=ub + b_rmax + pad_eps, return_sorted=False)
                lens = np.fromiter((len(x) for x in cand), dtype=np.int64, count=len(active))
                if int(lens.sum()) == 0:
                    continue
                qi_loc = np.repeat(np.arange(len(active), dtype=np.int64), lens)
                loc_j = np.concatenate([np.asarray(x, dtype=np.int64) for x in cand if len(x)])
                pad_q = ub[qi_loc, None] + pad_eps
                keep = np.all(
                    (pa[qi_loc] >= b_lo[loc_j] - pad_q) & (pa[qi_loc] <= b_hi[loc_j] + pad_q),
                    axis=1,
                )
                if not bool(np.any(keep)):
                    continue
                qi_loc = qi_loc[keep]
                ti = ids[loc_j[keep]]
                chunk_lim = 500_000
                for c0 in range(0, len(qi_loc), chunk_lim):
                    qc = qi_loc[c0 : c0 + chunk_lim]
                    tc = ti[c0 : c0 + chunk_lim]
                    d2 = _point_tri_dist2(pa[qc], a[tc], b[tc], c[tc])
                    np.minimum.at(best2, active[qc], d2)

            out_d[s0 : s0 + step] = np.sqrt(np.maximum(best2, 0.0))
        return out_d

    def distances_with_nearest(self, points: np.ndarray) -> _DqcTuple[np.ndarray, np.ndarray]:
        from ivn.mesh_offset import _point_tri_dist2

        n_pts = int(len(points))
        if n_pts == 0:
            raise MeshDecimateError("tập mẫu rỗng khi tính khoảng cách")
        a, b, c, nt = self.a, self.b, self.c, self.nt

        if nt <= 64 and n_pts * nt <= 200_000:
            qi = np.repeat(np.arange(n_pts, dtype=np.int64), nt)
            ti = np.tile(np.arange(nt, dtype=np.int64), n_pts)
            d2 = _point_tri_dist2(points[qi], a[ti], b[ti], c[ti]).reshape(n_pts, nt)
            best_tid = np.argmin(d2, axis=1).astype(np.int64, copy=False)
            best_d2 = d2[np.arange(n_pts, dtype=np.int64), best_tid]
            return np.sqrt(np.maximum(best_d2, 0.0)), best_tid

        if self.global_tree is None:
            from scipy.spatial import cKDTree

            self.global_tree = cKDTree(self.cent)
            self.buckets = [
                (
                    np.arange(nt, dtype=np.int64),
                    self.cent,
                    self.rad,
                    self.tri_lo,
                    self.tri_hi,
                    float(self.rad.max()),
                    None,
                )
            ]

        k_glob = min(self.knn, nt)
        pad_eps = self.pad_eps
        zero_tol2 = self.zero_tol2
        out_d = np.empty(n_pts, dtype=np.float64)
        out_tid = np.empty(n_pts, dtype=np.int64)
        step = 10_000

        for s0 in range(0, n_pts, step):
            p = points[s0 : s0 + step]
            m_p = int(len(p))
            best2 = np.full(m_p, np.inf, dtype=np.float64)
            best_tid = np.zeros(m_p, dtype=np.int64)

            _, nn = self.global_tree.query(p, k=k_glob)
            nn = np.asarray(nn, dtype=np.int64).reshape(m_p, k_glob)
            for j in range(k_glob):
                t = nn[:, j]
                cand_d2 = _point_tri_dist2(p, a[t], b[t], c[t])
                imp = cand_d2 < best2
                if bool(np.any(imp)):
                    best2[imp] = cand_d2[imp]
                    best_tid[imp] = t[imp]

            active = np.flatnonzero(best2 > zero_tol2)
            if len(active) > 0:
                for ids, _b_cent, _b_rad, b_lo, b_hi, _b_rmax, b_tree in self.buckets:
                    if b_tree is not None and len(ids) == nt:
                        continue
                    pa = p[active]
                    if b_tree is None:
                        ub_a = np.sqrt(best2[active])
                        pad = ub_a[:, None, None] + pad_eps
                        in_box = np.all(
                            (pa[:, None, :] >= b_lo[None, :, :] - pad)
                            & (pa[:, None, :] <= b_hi[None, :, :] + pad),
                            axis=2,
                        )
                        if bool(np.any(in_box)):
                            qi_loc, loc_j = np.nonzero(in_box)
                            ti = ids[loc_j]
                            d2 = _point_tri_dist2(pa[qi_loc], a[ti], b[ti], c[ti])
                            imp = d2 < best2[active[qi_loc]]
                            if bool(np.any(imp)):
                                for q_i, t_i, v2 in zip(
                                    active[qi_loc[imp]].tolist(), ti[imp].tolist(), d2[imp].tolist()
                                ):
                                    if v2 < best2[q_i]:
                                        best2[q_i] = v2
                                        best_tid[q_i] = t_i
                    else:
                        k_b = min(self.knn, len(ids))
                        _, b_nn = b_tree.query(pa, k=k_b)
                        b_nn = np.asarray(b_nn, dtype=np.int64).reshape(len(active), k_b)
                        b_best = best2[active]
                        b_tid = best_tid[active]
                        for j in range(k_b):
                            t = ids[b_nn[:, j]]
                            cand_d2 = _point_tri_dist2(pa, a[t], b[t], c[t])
                            imp = cand_d2 < b_best
                            if bool(np.any(imp)):
                                b_best[imp] = cand_d2[imp]
                                b_tid[imp] = t[imp]
                        best2[active] = b_best
                        best_tid[active] = b_tid
                    active = np.flatnonzero(best2 > zero_tol2)
                    if len(active) == 0:
                        break

            for ids, _b_cent, _b_rad, b_lo, b_hi, b_rmax, b_tree in self.buckets:
                if b_tree is None:
                    continue
                active = np.flatnonzero(best2 > zero_tol2)
                if len(active) == 0:
                    break
                pa = p[active]
                ub = np.sqrt(best2[active])
                cand = b_tree.query_ball_point(pa, r=ub + b_rmax + pad_eps, return_sorted=False)
                lens = np.fromiter((len(x) for x in cand), dtype=np.int64, count=len(active))
                if int(lens.sum()) == 0:
                    continue
                qi_loc = np.repeat(np.arange(len(active), dtype=np.int64), lens)
                loc_j = np.concatenate([np.asarray(x, dtype=np.int64) for x in cand if len(x)])
                pad_q = ub[qi_loc, None] + pad_eps
                keep = np.all(
                    (pa[qi_loc] >= b_lo[loc_j] - pad_q) & (pa[qi_loc] <= b_hi[loc_j] + pad_q),
                    axis=1,
                )
                if not bool(np.any(keep)):
                    continue
                qi_loc = qi_loc[keep]
                ti = ids[loc_j[keep]]
                chunk_lim = 500_000
                for c0 in range(0, len(qi_loc), chunk_lim):
                    qc = qi_loc[c0 : c0 + chunk_lim]
                    tc = ti[c0 : c0 + chunk_lim]
                    d2 = _point_tri_dist2(pa[qc], a[tc], b[tc], c[tc])
                    imp = d2 < best2[active[qc]]
                    if bool(np.any(imp)):
                        for q_i, t_i, v2 in zip(
                            active[qc[imp]].tolist(), tc[imp].tolist(), d2[imp].tolist()
                        ):
                            if v2 < best2[q_i]:
                                best2[q_i] = v2
                                best_tid[q_i] = t_i

            out_d[s0 : s0 + step] = np.sqrt(np.maximum(best2, 0.0))
            out_tid[s0 : s0 + step] = best_tid
        return out_d, out_tid


def _dqc_exact_unsigned_distances(v: np.ndarray, f: np.ndarray, points: np.ndarray, *, knn: int = 8) -> np.ndarray:
    """Exact point-to-triangle unsigned distance using radius-stratified cKDTree buckets.

    Mathematically identical to brute-force min over all triangles (zero approximation):
    stratifying triangles by circumradius prevents a few large flat-cap triangles from inflating
    the KDTree ball-search radius across tens of thousands of fine dental triangles.
    """
    return _DqcTargetSurface(v, f, knn=knn).distances(points)


_DQC_BNB_MAX_SPLITS: int = 24_000
_DQC_BNB_REFINE_SPLITS: int = 4_096
_DQC_BNB_BATCH_SIZE: int = 256


def _dqc_bnb_hausdorff_direction(
    src_v: np.ndarray,
    src_f: np.ndarray,
    target: _DqcTargetSurface,
    *,
    init_lb: float,
    max_hausdorff_mm: float,
    init_face_cent_d: Optional[np.ndarray] = None,
    max_splits: int = _DQC_BNB_MAX_SPLITS,
    refine_splits_budget: int = _DQC_BNB_REFINE_SPLITS,
    batch_size: int = _DQC_BNB_BATCH_SIZE,
) -> _DqcTuple[float, float, bool]:
    """Exact branch-and-bound longest-edge triangle bisection certifying ``sup_{x in src} d(x, target)``.

    Uses two exact mathematical upper bounds on every triangle ``T = (a, b, c)``:
    1. 1-Lipschitz ball bound centered at ``p_ball`` (whichever of centroid or longest-edge midpoint
       minimizes covering radius ``r <= L_max / sqrt(3)``): ``d(p_ball, target) + r``.
    2. Single-triangle convexity bound: for the nearest target triangle ``Q`` to ``p_ball``,
       since ``x -> d(x, Q)`` is convex, ``sup_{x in T} d(x, target) <= max(d(a,Q), d(b,Q), d(c,Q))``.

    Longest-edge bisection halves aspect ratios on skinny/coarse triangles and converges exponentially
    faster than 1-to-4 splitting while remaining 100% deterministic under SE(3) 1000 mm transforms.
    """
    from ivn.mesh_offset import _point_tri_dist2

    ta = src_v[src_f[:, 0]]
    tb = src_v[src_f[:, 1]]
    tc = src_v[src_f[:, 2]]
    ub_scale = max(1.0, float(target.mesh_span), float(max_hausdorff_mm))

    def _ball_center_and_longest_edge(a_arr: np.ndarray, b_arr: np.ndarray, c_arr: np.ndarray):
        l01 = np.linalg.norm(b_arr - a_arr, axis=1)
        l12 = np.linalg.norm(c_arr - b_arr, axis=1)
        l20 = np.linalg.norm(a_arr - c_arr, axis=1)
        # Deterministic SE(3)-invariant longest-edge selection (first edge within 1e-9*max of longest)
        lmax = np.maximum(np.maximum(l01, l12), l20)
        tol = 1e-9 * np.maximum(lmax, 1e-30)
        use01 = l01 >= lmax - tol
        use12 = (~use01) & (l12 >= lmax - tol)

        m01 = 0.5 * (a_arr + b_arr)
        m12 = 0.5 * (b_arr + c_arr)
        m20 = 0.5 * (c_arr + a_arr)
        m_long = np.where(use01[:, None], m01, np.where(use12[:, None], m12, m20))
        opp = np.where(use01[:, None], c_arr, np.where(use12[:, None], a_arr, b_arr))
        r_mid = np.maximum(0.5 * lmax, np.linalg.norm(opp - m_long, axis=1))

        cent = (a_arr + b_arr + c_arr) / 3.0
        r_cent = np.max(
            np.stack(
                [
                    np.linalg.norm(a_arr - cent, axis=1),
                    np.linalg.norm(b_arr - cent, axis=1),
                    np.linalg.norm(c_arr - cent, axis=1),
                ],
                axis=0,
            ),
            axis=0,
        )
        pick_mid = r_mid + 1e-12 * ub_scale < r_cent
        p_ball = np.where(pick_mid[:, None], m_long, cent)
        r_ball = np.where(pick_mid, r_mid, r_cent)
        return p_ball, r_ball, use01, use12, m_long

    def _eval_batch(a_arr: np.ndarray, b_arr: np.ndarray, c_arr: np.ndarray, cur_cutoff: float):
        p_ball, r_ball, _u01, _u12, _ml = _ball_center_and_longest_edge(a_arr, b_arr, c_arr)
        d_b = target.distances(p_ball)
        ub = d_b + r_ball
        need_conv = np.flatnonzero(ub > cur_cutoff)
        if len(need_conv) > 0:
            _d_sub, tids = target.distances_with_nearest(p_ball[need_conv])
            qa, qb, qc = target.a[tids], target.b[tids], target.c[tids]
            da2 = _point_tri_dist2(a_arr[need_conv], qa, qb, qc)
            db2 = _point_tri_dist2(b_arr[need_conv], qa, qb, qc)
            dc2 = _point_tri_dist2(c_arr[need_conv], qa, qb, qc)
            ub_conv = np.sqrt(np.maximum(np.maximum(np.maximum(da2, db2), dc2), 0.0))
            ub[need_conv] = np.minimum(ub[need_conv], ub_conv)
        return d_b, ub

    lb = float(init_lb)
    cutoff0 = max_hausdorff_mm if lb <= max_hausdorff_mm else (lb + max(1e-4, 1e-3 * lb))
    if init_face_cent_d is not None and len(init_face_cent_d) == len(ta):
        # Fast Pass 0: reuse exact face-centroid distances already computed in the sample pass!
        cent0 = (ta + tb + tc) / 3.0
        r_cent0 = np.max(
            np.stack(
                [
                    np.linalg.norm(ta - cent0, axis=1),
                    np.linalg.norm(tb - cent0, axis=1),
                    np.linalg.norm(tc - cent0, axis=1),
                ],
                axis=0,
            ),
            axis=0,
        )
        ub0 = init_face_cent_d + r_cent0
        d0 = init_face_cent_d
        uncert0 = np.flatnonzero(ub0 > cutoff0)
        if len(uncert0) > 0:
            d_sub, ub_sub = _eval_batch(ta[uncert0], tb[uncert0], tc[uncert0], cutoff0)
            lb = max(lb, float(np.max(d_sub)))
            ub0 = ub0.copy()
            ub0[uncert0] = np.minimum(ub0[uncert0], ub_sub)
    else:
        d0, ub0 = _eval_batch(ta, tb, tc, cutoff0)
    lb = max(lb, float(np.max(d0)))
    max_pruned_ub = float(np.max(ub0)) if len(ub0) else 0.0

    cutoff = max_hausdorff_mm if lb <= max_hausdorff_mm else (lb + max(1e-4, 1e-3 * lb))
    keep0 = np.flatnonzero(ub0 > cutoff)
    if len(keep0) == 0:
        if lb > max_hausdorff_mm:
            return lb, max(lb, max_pruned_ub), True
        return lb, min(max_hausdorff_mm, max(lb, max_pruned_ub)), True

    heap: _DqcList[Any] = []
    seq = 0
    pruned_mask = ub0 <= cutoff
    max_pruned_ub = float(np.max(ub0[pruned_mask])) if bool(np.any(pruned_mask)) else lb
    for i in keep0.tolist():
        u_val = float(ub0[i])
        heapq.heappush(heap, (-round(u_val / ub_scale, 7), seq, u_val, ta[i], tb[i], tc[i]))
        seq += 1

    splits_done = 0
    refine_done = 0
    while heap and splits_done < max_splits:
        in_fail_refine = lb > max_hausdorff_mm
        cur_cut = (lb + max(1e-4, 1e-3 * lb)) if in_fail_refine else max_hausdorff_mm
        if heap[0][2] <= cur_cut:
            max_pruned_ub = max(max_pruned_ub, float(heap[0][2]))
            heap.clear()
            break
        if in_fail_refine and refine_done >= refine_splits_budget:
            break

        popped_a: _DqcList[np.ndarray] = []
        popped_b: _DqcList[np.ndarray] = []
        popped_c: _DqcList[np.ndarray] = []
        lim = min(batch_size, max_splits - splits_done)
        if in_fail_refine:
            lim = min(lim, refine_splits_budget - refine_done)
        while heap and len(popped_a) < lim:
            if heap[0][2] <= cur_cut:
                max_pruned_ub = max(max_pruned_ub, float(heap[0][2]))
                heap.clear()
                break
            _, _, _, pa, pb, pc = heapq.heappop(heap)
            popped_a.append(pa)
            popped_b.append(pb)
            popped_c.append(pc)
        if not popped_a:
            break

        k_pop = len(popped_a)
        splits_done += k_pop
        if in_fail_refine:
            refine_done += k_pop

        a_p = np.asarray(popped_a, dtype=np.float64)
        b_p = np.asarray(popped_b, dtype=np.float64)
        c_p = np.asarray(popped_c, dtype=np.float64)
        _pb, _rb, use01, use12, m_long = _ball_center_and_longest_edge(a_p, b_p, c_p)

        # Evaluate exact distance at longest-edge midpoints (immediate boundary/edge witness!)
        d_mids = target.distances(m_long)
        lb = max(lb, float(np.max(d_mids)))

        # Longest-edge bisection: 1 parent -> 2 children
        c1_a = np.where(use01[:, None], a_p, np.where(use12[:, None], a_p, a_p))
        c1_b = np.where(use01[:, None], m_long, np.where(use12[:, None], b_p, b_p))
        c1_c = np.where(use01[:, None], c_p, np.where(use12[:, None], m_long, m_long))

        c2_a = np.where(use01[:, None], m_long, np.where(use12[:, None], a_p, m_long))
        c2_b = np.where(use01[:, None], b_p, np.where(use12[:, None], m_long, b_p))
        c2_c = np.where(use01[:, None], c_p, np.where(use12[:, None], c_p, c_p))

        ch_a = np.vstack((c1_a, c2_a))
        ch_b = np.vstack((c1_b, c2_b))
        ch_c = np.vstack((c1_c, c2_c))

        next_cut = (lb + max(1e-4, 1e-3 * lb)) if (lb > max_hausdorff_mm) else max_hausdorff_mm
        d_ch, ub_ch = _eval_batch(ch_a, ch_b, ch_c, next_cut)
        lb = max(lb, float(np.max(d_ch)))

        next_cut = (lb + max(1e-4, 1e-3 * lb)) if (lb > max_hausdorff_mm) else max_hausdorff_mm
        pruned_ch = ub_ch <= next_cut
        if bool(np.any(pruned_ch)):
            max_pruned_ub = max(max_pruned_ub, float(np.max(ub_ch[pruned_ch])))
        keep_ch = np.flatnonzero(~pruned_ch)
        for i in keep_ch.tolist():
            u_val = float(ub_ch[i])
            heapq.heappush(heap, (-round(u_val / ub_scale, 7), seq, u_val, ch_a[i], ch_b[i], ch_c[i]))
            seq += 1

    if lb > max_hausdorff_mm:
        top_rem = max((item[2] for item in heap), default=lb)
        return lb, max(lb, float(top_rem)), True
    if not heap:
        return lb, min(max_hausdorff_mm, max(lb, max_pruned_ub)), True
    top_ub = max(float(item[2]) for item in heap)
    if top_ub <= max_hausdorff_mm:
        return lb, min(max_hausdorff_mm, max(lb, top_ub, max_pruned_ub)), True
    return lb, max(lb, top_ub), False


def _dqc_expected_reasons(
    *,
    hausdorff_mm: float,
    max_hausdorff_mm: float,
    rms_mm: float,
    max_rms_mm: float,
    orig_volume_mm3: Optional[float],
    dec_volume_mm3: Optional[float],
    orig_n_inverted_components: int,
    dec_n_inverted_components: int,
    volume_drift_pct: Optional[float],
    max_volume_drift_pct: float,
    topology_preserved: bool,
    require_topology_preservation: bool,
    hausdorff_verified: bool = True,
) -> _DqcTuple[str, ...]:
    reasons: _DqcList[str] = []
    if hausdorff_mm > max_hausdorff_mm:
        reasons.append("HAUSDORFF_EXCEEDED")
    elif not hausdorff_verified:
        reasons.append("HAUSDORFF_UPPER_BOUND_UNVERIFIED")
    if rms_mm > max_rms_mm:
        reasons.append("RMS_EXCEEDED")
    has_bad_sign = (
        orig_n_inverted_components > 0
        or dec_n_inverted_components > 0
        or (orig_volume_mm3 is not None and orig_volume_mm3 <= 0.0)
        or (dec_volume_mm3 is not None and dec_volume_mm3 <= 0.0)
    )
    if has_bad_sign:
        reasons.append("ORIENTATION_OR_VOLUME_SIGN_INVALID")
    if volume_drift_pct is None or orig_volume_mm3 is None or dec_volume_mm3 is None:
        reasons.append("VOLUME_DRIFT_UNVERIFIABLE")
    elif volume_drift_pct > max_volume_drift_pct:
        reasons.append("VOLUME_DRIFT_EXCEEDED")
    if require_topology_preservation and not topology_preserved:
        reasons.append("TOPOLOGY_NOT_PRESERVED")
    return tuple(reasons)


@dataclass(frozen=True)
class DecimationDeviationQC:
    """Self-verifying bidirectional decimation fidelity & per-shell topology QC report.

    ``hausdorff_mm`` is certified against ``max_hausdorff_mm`` via exact branch-and-bound
    triangle subdivision (returning fail-closed ``UNKNOWN`` when budget exhausts before
    certifying upper bound). ``rms_mm`` is the deterministic sampled surface RMS on the
    intrinsic surface sample set (distinct from a continuous surface integral).
    """

    orig_n_faces: int
    dec_n_faces: int
    face_reduction_ratio: float
    n_orig_samples: int
    n_dec_samples: int
    forward_hausdorff_mm: float
    backward_hausdorff_mm: float
    hausdorff_mm: float
    forward_rms_mm: float
    backward_rms_mm: float
    rms_mm: float
    orig_volume_mm3: Optional[float]
    dec_volume_mm3: Optional[float]
    orig_n_inverted_components: int
    dec_n_inverted_components: int
    volume_drift_pct: Optional[float]
    orig_euler: int
    dec_euler: int
    orig_n_components: int
    dec_n_components: int
    orig_n_boundary_edges: int
    dec_n_boundary_edges: int
    orig_n_non_manifold_edges: int
    dec_n_non_manifold_edges: int
    orig_n_non_manifold_vertices: int
    dec_n_non_manifold_vertices: int
    orig_n_inconsistent_edges: int
    dec_n_inconsistent_edges: int
    orig_is_closed_manifold: bool
    dec_is_closed_manifold: bool
    topology_preserved: bool
    require_topology_preservation: bool
    max_hausdorff_mm: float
    max_rms_mm: float
    max_volume_drift_pct: float
    status: str
    passed: bool
    failure_reasons: _DqcTuple[str, ...]
    orig_component_eulers: _DqcTuple[int, ...] = ()
    dec_component_eulers: _DqcTuple[int, ...] = ()
    hausdorff_verified: bool = True
    hausdorff_upper_bound_mm: Optional[float] = None

    def __post_init__(self) -> None:
        DecimationDeviationQC.validate(self)

    def validate(self) -> None:
        if type(self) is not DecimationDeviationQC:
            raise MeshDecimateError("DecimationDeviationQC: không chấp nhận lớp con")
        inst_dict = object.__getattribute__(self, "__dict__")
        if (
            type(inst_dict) is not dict
            or "validate" in inst_dict
            or not all(type(k) is str for k in inst_dict.keys())
            or set(inst_dict.keys()) != _DQC_DATACLASS_FIELDS
        ):
            raise MeshDecimateError("DecimationDeviationQC: tập thuộc tính __dict__ không hợp lệ hoặc bị giả mạo")

        orig_nf = _dqc_int_scalar(self.orig_n_faces, "orig_n_faces", min_value=1, exact_int=True)
        dec_nf = _dqc_int_scalar(self.dec_n_faces, "dec_n_faces", min_value=1, exact_int=True)
        red_ratio = _dqc_real_scalar(self.face_reduction_ratio, "face_reduction_ratio", allow_zero=True, allow_negative=True, exact_float=True)
        exp_red = 1.0 - (dec_nf / orig_nf)
        if not math.isclose(red_ratio, exp_red, rel_tol=1e-12, abs_tol=1e-12):
            raise MeshDecimateError("DecimationDeviationQC: face_reduction_ratio không khớp 1 - dec_n_faces/orig_n_faces")

        _dqc_int_scalar(
            self.n_orig_samples,
            "n_orig_samples",
            min_value=orig_nf + 6,
            max_value=7 * orig_nf + _DQC_MAX_EXTRA_SAMPLES,
            exact_int=True,
        )
        _dqc_int_scalar(
            self.n_dec_samples,
            "n_dec_samples",
            min_value=dec_nf + 6,
            max_value=7 * dec_nf + _DQC_MAX_EXTRA_SAMPLES,
            exact_int=True,
        )

        fwd_h = _dqc_real_scalar(self.forward_hausdorff_mm, "forward_hausdorff_mm", allow_zero=True, exact_float=True)
        bwd_h = _dqc_real_scalar(self.backward_hausdorff_mm, "backward_hausdorff_mm", allow_zero=True, exact_float=True)
        haus = _dqc_real_scalar(self.hausdorff_mm, "hausdorff_mm", allow_zero=True, exact_float=True)
        if not math.isclose(haus, max(fwd_h, bwd_h), rel_tol=1e-12, abs_tol=1e-12):
            raise MeshDecimateError("DecimationDeviationQC: hausdorff_mm phải bằng max(forward, backward)")

        fwd_r = _dqc_real_scalar(self.forward_rms_mm, "forward_rms_mm", allow_zero=True, exact_float=True)
        bwd_r = _dqc_real_scalar(self.backward_rms_mm, "backward_rms_mm", allow_zero=True, exact_float=True)
        rms = _dqc_real_scalar(self.rms_mm, "rms_mm", allow_zero=True, exact_float=True)
        if fwd_r > fwd_h + 1e-9 or bwd_r > bwd_h + 1e-9 or rms > haus + 1e-9:
            raise MeshDecimateError("DecimationDeviationQC: vi phạm bất đẳng thức rms <= hausdorff + 1e-9")
        exp_rms = math.hypot(fwd_r, bwd_r) / math.sqrt(2.0)
        if not math.isclose(rms, exp_rms, rel_tol=1e-9, abs_tol=1e-12):
            raise MeshDecimateError("DecimationDeviationQC: rms_mm không khớp sqrt((fwd_rms^2 + bwd_rms^2)/2)")

        o_euler = _dqc_int_scalar(self.orig_euler, "orig_euler", min_value=-3 * orig_nf, max_value=4 * orig_nf, exact_int=True)
        d_euler = _dqc_int_scalar(self.dec_euler, "dec_euler", min_value=-3 * dec_nf, max_value=4 * dec_nf, exact_int=True)
        o_comp = _dqc_int_scalar(self.orig_n_components, "orig_n_components", min_value=1, max_value=orig_nf, exact_int=True)
        d_comp = _dqc_int_scalar(self.dec_n_components, "dec_n_components", min_value=1, max_value=dec_nf, exact_int=True)
        o_bnd = _dqc_int_scalar(self.orig_n_boundary_edges, "orig_n_boundary_edges", min_value=0, max_value=3 * orig_nf, exact_int=True)
        d_bnd = _dqc_int_scalar(self.dec_n_boundary_edges, "dec_n_boundary_edges", min_value=0, max_value=3 * dec_nf, exact_int=True)
        o_nme = _dqc_int_scalar(self.orig_n_non_manifold_edges, "orig_n_non_manifold_edges", min_value=0, max_value=3 * orig_nf, exact_int=True)
        d_nme = _dqc_int_scalar(self.dec_n_non_manifold_edges, "dec_n_non_manifold_edges", min_value=0, max_value=3 * dec_nf, exact_int=True)
        o_nmv = _dqc_int_scalar(self.orig_n_non_manifold_vertices, "orig_n_non_manifold_vertices", min_value=0, max_value=3 * orig_nf, exact_int=True)
        d_nmv = _dqc_int_scalar(self.dec_n_non_manifold_vertices, "dec_n_non_manifold_vertices", min_value=0, max_value=3 * dec_nf, exact_int=True)
        o_inc = _dqc_int_scalar(self.orig_n_inconsistent_edges, "orig_n_inconsistent_edges", min_value=0, max_value=3 * orig_nf, exact_int=True)
        d_inc = _dqc_int_scalar(self.dec_n_inconsistent_edges, "dec_n_inconsistent_edges", min_value=0, max_value=3 * dec_nf, exact_int=True)

        o_closed = _dqc_bool_scalar(self.orig_is_closed_manifold, "orig_is_closed_manifold", exact_bool=True)
        d_closed = _dqc_bool_scalar(self.dec_is_closed_manifold, "dec_is_closed_manifold", exact_bool=True)
        exp_o_closed = (o_bnd == 0) and (o_nme == 0) and (o_nmv == 0) and (o_inc == 0)
        exp_d_closed = (d_bnd == 0) and (d_nme == 0) and (d_nmv == 0) and (d_inc == 0)
        if o_closed is not exp_o_closed or d_closed is not exp_d_closed:
            raise MeshDecimateError("DecimationDeviationQC: cờ is_closed_manifold mâu thuẫn với đếm topology")
        if o_closed and orig_nf < 4 * o_comp:
            raise MeshDecimateError("DecimationDeviationQC: orig kín đa tạp phải có orig_n_faces >= 4*orig_n_components")
        if d_closed and dec_nf < 4 * d_comp:
            raise MeshDecimateError("DecimationDeviationQC: dec kín đa tạp phải có dec_n_faces >= 4*dec_n_components")

        o_inv = _dqc_int_scalar(self.orig_n_inverted_components, "orig_n_inverted_components", min_value=0, max_value=o_comp, exact_int=True)
        d_inv = _dqc_int_scalar(self.dec_n_inverted_components, "dec_n_inverted_components", min_value=0, max_value=d_comp, exact_int=True)
        if not o_closed and o_inv != 0:
            raise MeshDecimateError("DecimationDeviationQC: orig không kín đa tạp phải có orig_n_inverted_components=0")
        if not d_closed and d_inv != 0:
            raise MeshDecimateError("DecimationDeviationQC: dec không kín đa tạp phải có dec_n_inverted_components=0")

        if o_closed:
            o_vol: Optional[float] = _dqc_real_scalar(self.orig_volume_mm3, "orig_volume_mm3", allow_zero=True, allow_negative=True, exact_float=True)
            if o_vol <= 0.0 and o_inv == 0:
                raise MeshDecimateError("DecimationDeviationQC: orig_volume_mm3 <= 0 nhưng orig_n_inverted_components == 0")
            if o_inv == o_comp and o_vol > 0.0:
                raise MeshDecimateError("DecimationDeviationQC: mọi thành phần orig đều âm nhưng orig_volume_mm3 > 0")
        else:
            if self.orig_volume_mm3 is not None:
                raise MeshDecimateError("DecimationDeviationQC: orig không kín đa tạp phải có orig_volume_mm3=None")
            o_vol = None

        if d_closed:
            d_vol: Optional[float] = _dqc_real_scalar(self.dec_volume_mm3, "dec_volume_mm3", allow_zero=True, allow_negative=True, exact_float=True)
            if d_vol <= 0.0 and d_inv == 0:
                raise MeshDecimateError("DecimationDeviationQC: dec_volume_mm3 <= 0 nhưng dec_n_inverted_components == 0")
            if d_inv == d_comp and d_vol > 0.0:
                raise MeshDecimateError("DecimationDeviationQC: mọi thành phần dec đều âm nhưng dec_volume_mm3 > 0")
        else:
            if self.dec_volume_mm3 is not None:
                raise MeshDecimateError("DecimationDeviationQC: dec không kín đa tạp phải có dec_volume_mm3=None")
            d_vol = None

        if o_vol is not None and d_vol is not None and o_vol != 0.0:
            v_drift: Optional[float] = _dqc_real_scalar(self.volume_drift_pct, "volume_drift_pct", allow_zero=True, exact_float=True)
            exp_drift = 100.0 * abs(d_vol - o_vol) / abs(o_vol)
            if not math.isfinite(exp_drift) or not math.isclose(v_drift, exp_drift, rel_tol=1e-9, abs_tol=1e-9):
                raise MeshDecimateError("DecimationDeviationQC: volume_drift_pct không khớp sai lệch thể tích tính lại")
        else:
            if self.volume_drift_pct is not None:
                raise MeshDecimateError("DecimationDeviationQC: volume_drift_pct phải là None khi không tính được thể tích kín")
            v_drift = None

        # Validate sorted per-component Euler characteristics (blocks handle swaps like (-2, 2) -> (0, 0)).
        def _val_comp_eulers(raw_ce: Any, name: str, n_comp_val: int, nf_val: int, tot_euler: int, closed_flag: bool):
            if type(raw_ce) is not tuple or len(raw_ce) != n_comp_val:
                raise MeshDecimateError(f"DecimationDeviationQC: {name} phải là tuple có độ dài == n_components")
            vals = tuple(
                _dqc_int_scalar(c, f"{name}[{i}]", min_value=-3 * nf_val, max_value=4 * nf_val, exact_int=True)
                for i, c in enumerate(raw_ce)
            )
            if list(vals) != sorted(vals):
                raise MeshDecimateError(f"DecimationDeviationQC: {name} phải được sắp xếp tăng dần")
            if closed_flag:
                if sum(vals) != tot_euler:
                    raise MeshDecimateError(f"DecimationDeviationQC: tổng {name} không khớp euler tổng")
                if any(c > 2 or (c % 2 != 0) for c in vals):
                    raise MeshDecimateError(f"DecimationDeviationQC: {name} vi phạm tính chẵn <= 2 của mặt kín định hướng")
            return vals

        o_comp_eulers = _val_comp_eulers(
            self.orig_component_eulers, "orig_component_eulers", o_comp, orig_nf, o_euler, o_closed
        )
        d_comp_eulers = _val_comp_eulers(
            self.dec_component_eulers, "dec_component_eulers", d_comp, dec_nf, d_euler, d_closed
        )

        topo_pres = _dqc_bool_scalar(self.topology_preserved, "topology_preserved", exact_bool=True)
        req_topo = _dqc_bool_scalar(self.require_topology_preservation, "require_topology_preservation", exact_bool=True)
        exp_topo = (
            o_euler == d_euler
            and o_comp == d_comp
            and o_comp_eulers == d_comp_eulers
            and o_bnd == d_bnd
            and o_nme == d_nme
            and o_nmv == d_nmv
            and o_inc == d_inc
        )
        if topo_pres is not exp_topo:
            raise MeshDecimateError("DecimationDeviationQC: topology_preserved mâu thuẫn với các chỉ số topology")

        max_h_thr = _dqc_real_scalar(self.max_hausdorff_mm, "max_hausdorff_mm", exact_float=True)
        max_r_thr = _dqc_real_scalar(self.max_rms_mm, "max_rms_mm", exact_float=True)
        max_v_thr = _dqc_real_scalar(self.max_volume_drift_pct, "max_volume_drift_pct", exact_float=True)

        h_ver = _dqc_bool_scalar(self.hausdorff_verified, "hausdorff_verified", exact_bool=True)
        if self.hausdorff_upper_bound_mm is None:
            h_ub: Optional[float] = None
        else:
            h_ub = _dqc_real_scalar(self.hausdorff_upper_bound_mm, "hausdorff_upper_bound_mm", allow_zero=True, exact_float=True)
            if h_ub + 1e-9 < haus:
                raise MeshDecimateError("DecimationDeviationQC: hausdorff_upper_bound_mm nhỏ hơn hausdorff_mm đo được")
        if not h_ver:
            if haus > max_h_thr:
                raise MeshDecimateError("DecimationDeviationQC: khi hausdorff_mm > max_hausdorff_mm thì FAIL đã được xác nhận")
            if h_ub is None or h_ub <= max_h_thr:
                raise MeshDecimateError("DecimationDeviationQC: hausdorff_verified=False yêu cầu hausdorff_upper_bound_mm > max_hausdorff_mm")
        elif haus <= max_h_thr and h_ub is not None and h_ub > max_h_thr + 1e-12:
            raise MeshDecimateError("DecimationDeviationQC: hausdorff_verified=True mâu thuẫn với hausdorff_upper_bound_mm > max_hausdorff_mm")

        exp_reasons = _dqc_expected_reasons(
            hausdorff_mm=haus,
            max_hausdorff_mm=max_h_thr,
            rms_mm=rms,
            max_rms_mm=max_r_thr,
            orig_volume_mm3=o_vol,
            dec_volume_mm3=d_vol,
            orig_n_inverted_components=o_inv,
            dec_n_inverted_components=d_inv,
            volume_drift_pct=v_drift,
            max_volume_drift_pct=max_v_thr,
            topology_preserved=topo_pres,
            require_topology_preservation=req_topo,
            hausdorff_verified=h_ver,
        )
        exp_passed = len(exp_reasons) == 0
        if exp_passed:
            exp_status = "PASS"
        elif exp_reasons == ("HAUSDORFF_UPPER_BOUND_UNVERIFIED",):
            exp_status = "UNKNOWN"
        else:
            exp_status = "FAIL"

        if type(self.failure_reasons) is not tuple:
            raise MeshDecimateError("DecimationDeviationQC: failure_reasons phải là tuple")
        for r in self.failure_reasons:
            if type(r) is not str or r not in DECIMATION_QC_FAILURE_REASONS:
                raise MeshDecimateError("DecimationDeviationQC: failure_reasons chứa mã không hợp lệ")
        if self.failure_reasons != exp_reasons:
            raise MeshDecimateError("DecimationDeviationQC: failure_reasons không khớp các tiêu chí kiểm định")
        if type(self.status) is not str or self.status not in _DQC_ALLOWED_STATUSES or self.status != exp_status:
            raise MeshDecimateError("DecimationDeviationQC: status mâu thuẫn với kết quả kiểm định")
        if type(self.passed) is not bool or self.passed is not exp_passed:
            raise MeshDecimateError("DecimationDeviationQC: passed mâu thuẫn với kết quả kiểm định")


_DQC_DATACLASS_FIELDS = frozenset(f.name for f in _dqc_dc_fields(DecimationDeviationQC))


def evaluate_decimation_geometric_fidelity(
    orig_v: Any,
    orig_f: Any,
    dec_v: Any,
    dec_f: Any,
    *,
    max_hausdorff_mm: float,
    max_rms_mm: float,
    max_volume_drift_pct: float,
    require_topology_preservation: bool = True,
) -> DecimationDeviationQC:
    """Evaluate exact bidirectional surface-to-surface decimation fidelity & topology preservation.

    Samples vertices + face centroids + unique edge midpoints (+ threshold-independent intrinsic
    adaptive barycentric lattice on coarse triangles) on BOTH surfaces and evaluates exact closest
    point-to-triangle distance via radius-stratified cKDTree + ivn.mesh_offset._point_tri_dist2 in
    a shared two-pass centroid-shifted frame (SE(3) 1000 mm invariant < 1e-11). Zero hardcoded defaults.
    """
    max_h_thr = _dqc_real_scalar(max_hausdorff_mm, "max_hausdorff_mm")
    max_r_thr = _dqc_real_scalar(max_rms_mm, "max_rms_mm")
    max_v_thr = _dqc_real_scalar(max_volume_drift_pct, "max_volume_drift_pct")
    req_topo = _dqc_bool_scalar(require_topology_preservation, "require_topology_preservation")

    orig = _dqc_prepare_mesh(orig_v, orig_f, "orig")
    dec = _dqc_prepare_mesh(dec_v, dec_f, "dec")

    from ivn.mesh_qc import _pqc_safe_fsum, _pqc_two_pass_centroid

    # Shared two-pass centroid shift preserves exact relative geometry while cancelling SE(3) translation
    c_shared = _dqc_wrap_mesh_error(_pqc_two_pass_centroid, orig["v_used"])
    ov_rel = orig["v_used"] - c_shared
    dv_rel = dec["v_used"] - c_shared
    if not (np.all(np.isfinite(ov_rel)) and np.all(np.isfinite(dv_rel))):
        raise MeshDecimateError("tọa độ sau dịch tâm chung không hữu hạn")

    # Intrinsic SE(3)-invariant sampling step derived solely from each mesh's Euclidean diameter
    # (100% independent of caller thresholds max_hausdorff_mm / max_rms_mm -> strict QC monotonicity)
    c_dec = _dqc_wrap_mesh_error(_pqc_two_pass_centroid, dec["v_used"])
    dv_own = dec["v_used"] - c_dec
    r_max_orig = float(np.max(np.linalg.norm(ov_rel, axis=1)))
    r_max_dec = float(np.max(np.linalg.norm(dv_own, axis=1)))
    step_orig = (2.0 * r_max_orig) / 50.0 if math.isfinite(r_max_orig) and r_max_orig > 0.0 else None
    step_dec = (2.0 * r_max_dec) / 50.0 if math.isfinite(r_max_dec) and r_max_dec > 0.0 else None

    orig_samples = _dqc_surface_samples(ov_rel, orig["f_used"], orig["ue"], target_step_mm=step_orig)
    dec_samples = _dqc_surface_samples(dv_rel, dec["f_used"], dec["ue"], target_step_mm=step_dec)

    try:
        dec_surf = _DqcTargetSurface(dv_rel, dec["f_used"])
        orig_surf = _DqcTargetSurface(ov_rel, orig["f_used"])
        d_fwd = dec_surf.distances(orig_samples)
        d_bwd = orig_surf.distances(dec_samples)
    except MeshDecimateError:
        raise
    except Exception as exc:
        raise MeshDecimateError(f"lỗi tính khoảng cách mặt-tới-mặt chính xác: {exc}") from exc

    if not (np.all(np.isfinite(d_fwd)) and np.all(np.isfinite(d_bwd))):
        raise MeshDecimateError("khoảng cách mặt-tới-mặt chứa giá trị không hữu hạn")

    with np.errstate(over="ignore", invalid="ignore"):
        d_fwd_sq = d_fwd * d_fwd
        d_bwd_sq = d_bwd * d_bwd
        fwd_lb0 = float(np.max(d_fwd))
        bwd_lb0 = float(np.max(d_bwd))
        # Sampled surface RMS on the intrinsic sample set (distinct from continuous surface integral)
        fwd_rms = math.sqrt(_dqc_wrap_mesh_error(_pqc_safe_fsum, d_fwd_sq, "forward_rms_mm") / len(d_fwd))
        bwd_rms = math.sqrt(_dqc_wrap_mesh_error(_pqc_safe_fsum, d_bwd_sq, "backward_rms_mm") / len(d_bwd))
        rms = math.hypot(fwd_rms, bwd_rms) / math.sqrt(2.0)

    # Exact bidirectional branch-and-bound triangle subdivision certifying continuous Hausdorff <= max_hausdorff_mm
    n_ov = int(len(ov_rel))
    n_of = int(len(orig["f_used"]))
    n_dv = int(len(dv_rel))
    n_df = int(len(dec["f_used"]))
    try:
        fwd_h, fwd_ub, fwd_ver = _dqc_bnb_hausdorff_direction(
            ov_rel,
            orig["f_used"],
            dec_surf,
            init_lb=fwd_lb0,
            max_hausdorff_mm=max_h_thr,
            init_face_cent_d=d_fwd[n_ov : n_ov + n_of],
        )
        bwd_h, bwd_ub, bwd_ver = _dqc_bnb_hausdorff_direction(
            dv_rel,
            dec["f_used"],
            orig_surf,
            init_lb=bwd_lb0,
            max_hausdorff_mm=max_h_thr,
            init_face_cent_d=d_bwd[n_dv : n_dv + n_df],
        )
    except MeshDecimateError:
        raise
    except Exception as exc:
        raise MeshDecimateError(f"lỗi chứng nhận cận trên Hausdorff nhánh-cận: {exc}") from exc

    haus = max(fwd_h, bwd_h)
    haus_ub = max(fwd_ub, bwd_ub, haus)
    haus_verified = True if haus > max_h_thr else (fwd_ver and bwd_ver)

    if not (
        math.isfinite(haus)
        and math.isfinite(haus_ub)
        and math.isfinite(rms)
        and haus <= _DQC_MAX_ABS_VAL
        and haus_ub <= _DQC_MAX_ABS_VAL
        and rms <= _DQC_MAX_ABS_VAL
    ):
        raise MeshDecimateError("chỉ số lệch Hausdorff/RMS vượt giới hạn số học")

    o_vol = orig["volume_mm3"]
    d_vol = dec["volume_mm3"]
    if o_vol is not None and d_vol is not None and o_vol != 0.0:
        v_drift: Optional[float] = 100.0 * abs(d_vol - o_vol) / abs(o_vol)
        if not math.isfinite(v_drift) or v_drift > _DQC_MAX_ABS_VAL:
            raise MeshDecimateError("tỉ lệ lệch thể tích vượt giới hạn số học")
        v_drift = 0.0 if v_drift == 0.0 else float(v_drift)
    else:
        v_drift = None

    topo_preserved = (
        orig["euler"] == dec["euler"]
        and orig["n_components"] == dec["n_components"]
        and orig["component_eulers"] == dec["component_eulers"]
        and orig["n_boundary_edges"] == dec["n_boundary_edges"]
        and orig["n_non_manifold_edges"] == dec["n_non_manifold_edges"]
        and orig["n_non_manifold_vertices"] == dec["n_non_manifold_vertices"]
        and orig["n_inconsistent_edges"] == dec["n_inconsistent_edges"]
    )

    reasons = _dqc_expected_reasons(
        hausdorff_mm=haus,
        max_hausdorff_mm=max_h_thr,
        rms_mm=rms,
        max_rms_mm=max_r_thr,
        orig_volume_mm3=o_vol,
        dec_volume_mm3=d_vol,
        orig_n_inverted_components=orig["n_inverted_components"],
        dec_n_inverted_components=dec["n_inverted_components"],
        volume_drift_pct=v_drift,
        max_volume_drift_pct=max_v_thr,
        topology_preserved=topo_preserved,
        require_topology_preservation=req_topo,
        hausdorff_verified=haus_verified,
    )
    passed = len(reasons) == 0
    if passed:
        qc_status = "PASS"
    elif reasons == ("HAUSDORFF_UPPER_BOUND_UNVERIFIED",):
        qc_status = "UNKNOWN"
    else:
        qc_status = "FAIL"
    return DecimationDeviationQC(
        orig_n_faces=orig["n_faces"],
        dec_n_faces=dec["n_faces"],
        face_reduction_ratio=1.0 - (dec["n_faces"] / orig["n_faces"]),
        n_orig_samples=int(len(orig_samples)),
        n_dec_samples=int(len(dec_samples)),
        forward_hausdorff_mm=0.0 if fwd_h == 0.0 else fwd_h,
        backward_hausdorff_mm=0.0 if bwd_h == 0.0 else bwd_h,
        hausdorff_mm=0.0 if haus == 0.0 else haus,
        forward_rms_mm=0.0 if fwd_rms == 0.0 else fwd_rms,
        backward_rms_mm=0.0 if bwd_rms == 0.0 else bwd_rms,
        rms_mm=0.0 if rms == 0.0 else rms,
        orig_volume_mm3=o_vol,
        dec_volume_mm3=d_vol,
        orig_n_inverted_components=orig["n_inverted_components"],
        dec_n_inverted_components=dec["n_inverted_components"],
        volume_drift_pct=v_drift,
        orig_euler=orig["euler"],
        dec_euler=dec["euler"],
        orig_n_components=orig["n_components"],
        dec_n_components=dec["n_components"],
        orig_n_boundary_edges=orig["n_boundary_edges"],
        dec_n_boundary_edges=dec["n_boundary_edges"],
        orig_n_non_manifold_edges=orig["n_non_manifold_edges"],
        dec_n_non_manifold_edges=dec["n_non_manifold_edges"],
        orig_n_non_manifold_vertices=orig["n_non_manifold_vertices"],
        dec_n_non_manifold_vertices=dec["n_non_manifold_vertices"],
        orig_n_inconsistent_edges=orig["n_inconsistent_edges"],
        dec_n_inconsistent_edges=dec["n_inconsistent_edges"],
        orig_is_closed_manifold=orig["is_closed_manifold"],
        dec_is_closed_manifold=dec["is_closed_manifold"],
        topology_preserved=topo_preserved,
        require_topology_preservation=req_topo,
        max_hausdorff_mm=max_h_thr,
        max_rms_mm=max_r_thr,
        max_volume_drift_pct=max_v_thr,
        status=qc_status,
        passed=passed,
        failure_reasons=reasons,
        orig_component_eulers=orig["component_eulers"],
        dec_component_eulers=dec["component_eulers"],
        hausdorff_verified=haus_verified,
        hausdorff_upper_bound_mm=0.0 if haus_ub == 0.0 else float(haus_ub),
    )


__all__ = list(__all__) + [
    "DECIMATION_QC_FAILURE_REASONS",
    "DecimationDeviationQC",
    "evaluate_decimation_geometric_fidelity",
]
