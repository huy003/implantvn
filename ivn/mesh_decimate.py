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
    out_vertices = v[used] + c_shift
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
_DQC_ALLOWED_STATUSES = frozenset({"PASS", "FAIL"})

DECIMATION_QC_FAILURE_REASONS = frozenset(
    {
        "HAUSDORFF_EXCEEDED",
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


def _dqc_exact_unsigned_distances(v: np.ndarray, f: np.ndarray, points: np.ndarray, *, knn: int = 8) -> np.ndarray:
    """Exact point-to-triangle unsigned distance using radius-stratified cKDTree buckets.

    Mathematically identical to brute-force min over all triangles (zero approximation):
    stratifying triangles by circumradius prevents a few large flat-cap triangles from inflating
    the KDTree ball-search radius across tens of thousands of fine dental triangles.
    """
    from scipy.spatial import cKDTree

    from ivn.mesh_offset import _point_tri_dist2

    a = v[f[:, 0]]
    b = v[f[:, 1]]
    c = v[f[:, 2]]
    cent = (a + b + c) / 3.0
    rad = np.max(
        np.stack(
            [
                np.linalg.norm(a - cent, axis=1),
                np.linalg.norm(b - cent, axis=1),
                np.linalg.norm(c - cent, axis=1),
            ],
            axis=0,
        ),
        axis=0,
    )
    tri_lo = np.minimum(np.minimum(a, b), c)
    tri_hi = np.maximum(np.maximum(a, b), c)
    nt = len(a)
    n_pts = len(points)
    if nt == 0 or n_pts == 0:
        raise MeshDecimateError("lưới hoặc tập mẫu rỗng khi tính khoảng cách")

    # Small mesh fast-path: exact vectorized evaluation
    if nt <= 64 and n_pts * nt <= 200_000:
        qi = np.repeat(np.arange(n_pts, dtype=np.int64), nt)
        ti = np.tile(np.arange(nt, dtype=np.int64), n_pts)
        d2 = _point_tri_dist2(points[qi], a[ti], b[ti], c[ti]).reshape(n_pts, nt)
        return np.sqrt(np.maximum(d2.min(axis=1), 0.0))

    # Build global centroid KDTree for fast initial upper bound ub(p)
    global_tree = cKDTree(cent)
    k_glob = min(int(knn), nt)

    # Stratify triangles into power-of-2 radius buckets (largest first to tighten ub on flat caps!)
    pos_rad = rad[rad > 0.0]
    r_base = max(float(np.median(pos_rad)) if len(pos_rad) else 1e-6, 1e-12)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.maximum(rad / r_base, 1.0)
        b_idx = np.floor(np.log2(ratio)).astype(np.int64)
    b_idx = np.clip(b_idx, 0, 12)
    buckets = []
    for bid in sorted(np.unique(b_idx).tolist(), reverse=True):
        ids = np.flatnonzero(b_idx == bid)
        b_cent = cent[ids]
        b_rad = rad[ids]
        b_lo = tri_lo[ids]
        b_hi = tri_hi[ids]
        b_rmax = float(b_rad.max())
        b_tree = cKDTree(b_cent) if len(ids) > 128 else None
        buckets.append((ids, b_cent, b_rad, b_lo, b_hi, b_rmax, b_tree))

    local_span = float(max(np.max(tri_hi - tri_lo), 1.0))
    mesh_span = float(max(np.max(tri_hi.max(axis=0) - tri_lo.min(axis=0)), 1.0))
    pad_eps = 1e-12 * max(1.0, mesh_span)
    zero_tol2 = (1e-14 * local_span) ** 2

    out = np.empty(n_pts, dtype=np.float64)
    step = 10_000
    for s0 in range(0, n_pts, step):
        p = points[s0 : s0 + step]
        m_p = len(p)
        best2 = np.full(m_p, np.inf, dtype=np.float64)

        # Pass 1a: fast global kNN (immediately achieves ~0 on unchanged surface samples!)
        _, nn = global_tree.query(p, k=k_glob)
        nn = np.asarray(nn, dtype=np.int64).reshape(m_p, k_glob)
        for j in range(k_glob):
            t = nn[:, j]
            best2 = np.minimum(best2, _point_tri_dist2(p, a[t], b[t], c[t]))

        # Pass 1b: tighten ub on coarse buckets FIRST (including <=128 big flat-cap buckets!)
        active = np.flatnonzero(best2 > zero_tol2)
        if len(active) > 0:
            for ids, b_cent, b_rad, b_lo, b_hi, _b_rmax, b_tree in buckets:
                if b_tree is not None and len(ids) == nt:
                    continue
                pa = p[active]
                if b_tree is None:
                    # Direct AABB-pruned check against <= 128 large triangles (e.g. flat caps!)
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
                        np.minimum.at(best2, active[qi_loc], d2)
                else:
                    k_b = min(int(knn), len(ids))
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

        # Pass 2: exact ball-search verification ONLY for remaining active points on indexed buckets
        for ids, b_cent, b_rad, b_lo, b_hi, b_rmax, b_tree in buckets:
            if b_tree is None:
                continue  # Already exhaustively checked in Pass 1b!
            active = np.flatnonzero(best2 > zero_tol2)
            if len(active) == 0:
                break
            pa = p[active]
            ub = np.sqrt(best2[active])
            cand = b_tree.query_ball_point(pa, r=ub + b_rmax + pad_eps, return_sorted=False)
            lens = np.fromiter((len(x) for x in cand), dtype=np.int64, count=len(active))
            tot = int(lens.sum())
            if tot == 0:
                continue
            qi_loc = np.repeat(np.arange(len(active), dtype=np.int64), lens)
            loc_j = np.concatenate([np.asarray(x, dtype=np.int64) for x in cand if len(x)])
            # Exact AABB + sphere prefilter before _point_tri_dist2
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
        out[s0 : s0 + step] = np.sqrt(np.maximum(best2, 0.0))
    return out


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
) -> _DqcTuple[str, ...]:
    reasons: _DqcList[str] = []
    if hausdorff_mm > max_hausdorff_mm:
        reasons.append("HAUSDORFF_EXCEEDED")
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
    """Self-verifying bidirectional surface-to-surface decimation fidelity & topology QC report."""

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

        topo_pres = _dqc_bool_scalar(self.topology_preserved, "topology_preserved", exact_bool=True)
        req_topo = _dqc_bool_scalar(self.require_topology_preservation, "require_topology_preservation", exact_bool=True)
        exp_topo = (
            o_euler == d_euler
            and o_comp == d_comp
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
        )
        exp_passed = len(exp_reasons) == 0
        exp_status = "PASS" if exp_passed else "FAIL"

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
        d_fwd = _dqc_exact_unsigned_distances(dv_rel, dec["f_used"], orig_samples)
        d_bwd = _dqc_exact_unsigned_distances(ov_rel, orig["f_used"], dec_samples)
    except MeshDecimateError:
        raise
    except Exception as exc:
        raise MeshDecimateError(f"lỗi tính khoảng cách mặt-tới-mặt chính xác: {exc}") from exc

    if not (np.all(np.isfinite(d_fwd)) and np.all(np.isfinite(d_bwd))):
        raise MeshDecimateError("khoảng cách mặt-tới-mặt chứa giá trị không hữu hạn")

    with np.errstate(over="ignore", invalid="ignore"):
        d_fwd_sq = d_fwd * d_fwd
        d_bwd_sq = d_bwd * d_bwd
        fwd_h = float(np.max(d_fwd))
        bwd_h = float(np.max(d_bwd))
        haus = max(fwd_h, bwd_h)
        fwd_rms = math.sqrt(_dqc_wrap_mesh_error(_pqc_safe_fsum, d_fwd_sq, "forward_rms_mm") / len(d_fwd))
        bwd_rms = math.sqrt(_dqc_wrap_mesh_error(_pqc_safe_fsum, d_bwd_sq, "backward_rms_mm") / len(d_bwd))
        rms = math.hypot(fwd_rms, bwd_rms) / math.sqrt(2.0)

    if not (
        math.isfinite(haus)
        and math.isfinite(rms)
        and haus <= _DQC_MAX_ABS_VAL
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
    )
    passed = len(reasons) == 0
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
        status="PASS" if passed else "FAIL",
        passed=passed,
        failure_reasons=reasons,
    )


__all__ = list(__all__) + [
    "DECIMATION_QC_FAILURE_REASONS",
    "DecimationDeviationQC",
    "evaluate_decimation_geometric_fidelity",
]
