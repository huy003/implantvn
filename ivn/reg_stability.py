"""K13 - Kiểm tra độ ổn định tư thế sau đăng ký IOS -> CBCT (OPT-IN, không đổi ``ivn.reg``).

ICP chỉ đảm bảo hội tụ cục bộ: bề mặt đối xứng (răng tròn xoay, cung lặp) cho RMS nhỏ ở nhiều
tư thế khác nhau, trong khi cổng của :func:`ivn.reg.register_ios_to_cbct` chủ yếu dựa vào khởi tạo
landmark. Module này nhận kết quả ``T*`` (IOS -> CBCT_LPS, mm), khởi động lại ICP từ ``K`` tư thế
nhiễu loạn xác định quanh ``T*`` rồi đo:

1. Phân tán tư thế hội tụ so với ``T*``: dịch tâm (mm), góc xoay (độ), và độ lệch tại các điểm quan
   tâm do caller truyền (vd. đỉnh implant dự kiến, hệ IOS) - đại lượng lâm sàng quan tâm (TRE tại
   vị trí implant).
2. "Tư thế cạnh tranh": tư thế hội tụ khác xa ``T*`` nhưng fitness/RMS gần bằng ``T*`` (mơ hồ).

Nguyên lý: ICP (Besl & McKay 1992, https://doi.org/10.1109/34.121791), biến thể point-to-plane
(Rusinkiewicz & Levoy 2001, https://doi.org/10.1109/IM.2001.924423; Chen & Medioni 1992,
https://doi.org/10.1016/0262-8856(92)90066-C) dùng lại nội bộ ``ivn.reg``. Khởi động lại từ nhiều
tư thế ngẫu nhiên để đánh giá vùng hội tụ là cách kiểm độ ổn định chuẩn, cùng tinh thần với lấy
mẫu giả thuyết của RANSAC (Fischler & Bolles 1981, https://doi.org/10.1145/358669.358692).

Quy ước:
- Mọi ngưỡng/biên nhiễu là BẮT BUỘC (``THAM_SO_MO``, không có mặc định lâm sàng); thiếu -> raise.
- Không trả 0 thay cho "không tính được": giá trị không tính được là ``None`` kèm lý do.
- Xác định: cùng ``seed`` và cùng đầu vào -> cùng kết quả (``numpy.random.default_rng``).
- Không làm tròn số liệu. Kết luận ``stable=True`` chỉ nghĩa là: trong biên nhiễu do caller đặt,
  ICP quay về cùng tư thế trong dung sai và không thấy tư thế cạnh tranh; KHÔNG phải bảo đảm
  an toàn lâm sàng.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, fields
import math
from typing import Any, Optional, Sequence, Tuple

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from ivn.frames import FrameError
from ivn.reg import (
    RegistrationError,
    _ICP_FINAL_MAX_DIST_MM,
    _MIN_NORMAL_AGREEMENT,
    _compute_vertex_normals,
    _icp_single_sign,
    _orthonormalize_se3,
    _validate_mesh,
    _validate_points,
    rotation_penalty,
)
from ivn.reg_p2v import _array as _p2v_array
from ivn.reg_p2v import _rigid as _p2v_rigid


class StabilityError(RegistrationError):
    """Lỗi fail-closed: đầu vào hoặc cấu hình kiểm tra ổn định không hợp lệ."""


@dataclass(frozen=True)
class StabilityConfig:
    """Cấu hình kiểm ổn định - các trường không-``None`` đều BẮT BUỘC, không có mặc định.

    Attributes:
        n_starts: Số tư thế nhiễu loạn ``K`` (>= 1).
        seed: Hạt giống số nguyên cho nhiễu loạn và lấy mẫu con (tính xác định).
        max_perturb_translation_mm: Biên độ dịch nhiễu (mm, >= 0); độ lớn mỗi lần lấy trong
            ``(0.5, 1] * biên`` theo hướng ngẫu nhiên.
        max_perturb_rotation_deg: Biên góc xoay nhiễu (độ, >= 0), quanh tâm IOS đã đăng ký.
        max_dispersion_translation_mm: Ngưỡng độ lệch dịch tâm lớn nhất của tư thế hội tụ so ``T*``.
        max_dispersion_rotation_deg: Ngưỡng góc lệch xoay lớn nhất so ``T*``.
        competing_min_separation_mm: Tư thế hội tụ "khác xa ``T*``" khi RMS độ dời điểm IOS
            giữa hai tư thế >= giá trị này.
        competing_fitness_margin: Tư thế cạnh tranh nếu ``fitness >= fitness(T*) - margin``.
        competing_rms_margin_mm: ... và ``rms <= rms(T*) + margin`` (mm).
        max_dispersion_poi_mm: Ngưỡng độ lệch lớn nhất tại điểm quan tâm; BẮT BUỘC khi truyền
            ``points_of_interest_ios``, và phải là ``None`` nếu không có điểm quan tâm.
        max_points: Trần số đỉnh IOS dùng (lấy mẫu ngẫu nhiên có seed); ``None`` = dùng hết.
        max_target_points: Trần số đỉnh bề mặt đích (lấy mẫu có seed); ``None`` = dùng hết.
    """

    n_starts: int
    seed: int
    max_perturb_translation_mm: float
    max_perturb_rotation_deg: float
    max_dispersion_translation_mm: float
    max_dispersion_rotation_deg: float
    competing_min_separation_mm: float
    competing_fitness_margin: float
    competing_rms_margin_mm: float
    max_dispersion_poi_mm: Optional[float] = None
    max_points: Optional[int] = None
    max_target_points: Optional[int] = None


@dataclass(frozen=True)
class StabilityRun:
    """Kết quả một lần khởi động lại ICP (số liệu thô, không làm tròn)."""

    index: int
    perturb_translation_mm: float
    perturb_rotation_deg: float
    transform_ios_to_cbct: np.ndarray
    converged: bool
    fitness: float
    rms_mm: Optional[float]
    failed: bool
    translation_dev_mm: Optional[float]
    rotation_dev_deg: Optional[float]
    pose_rms_separation_mm: Optional[float]
    poi_dev_mm: Optional[Tuple[float, ...]]
    competing: bool
    rotation_weight_3deg: Optional[float]
    rotation_weight_15deg: Optional[float]


@dataclass(frozen=True)
class StabilityReport:
    """Báo cáo ổn định. ``stable`` là kết luận; ``reasons`` rỗng khi và chỉ khi ``stable``."""

    stable: bool
    reasons: Tuple[str, ...]
    n_starts: int
    n_failed: int
    n_converged: int
    n_points_ios: int
    n_points_target: int
    normal_sign: float
    baseline_fitness: float
    baseline_rms_mm: Optional[float]
    max_translation_dev_mm: Optional[float]
    rms_translation_dev_mm: Optional[float]
    max_rotation_dev_deg: Optional[float]
    rms_rotation_dev_deg: Optional[float]
    max_pose_rms_separation_mm: Optional[float]
    max_poi_dev_mm: Optional[float]
    rms_poi_dev_mm: Optional[float]
    competing_run_indices: Tuple[int, ...]
    best_competing_index: Optional[int]
    thresholds: dict = field(default_factory=dict)
    runs: Tuple[StabilityRun, ...] = ()


# ---------------------------------------------------------------------------
# Kiểm tra cấu hình
# ---------------------------------------------------------------------------
def _req_float(value: object, name: str, *, minimum: float = 0.0) -> float:
    if isinstance(value, (bool, np.bool_)) or value is None:
        raise StabilityError(f"{name} là bắt buộc và phải là số hữu hạn, nhận {value!r}")
    try:
        out = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise StabilityError(f"{name} không phải số: {exc}") from exc
    if not math.isfinite(out) or out < minimum:
        raise StabilityError(f"{name} phải hữu hạn và >= {minimum}, nhận {value!r}")
    return out


def _req_int(value: object, name: str, *, minimum: int) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise StabilityError(f"{name} phải là số nguyên (không bool), nhận {value!r}")
    if int(value) < minimum:
        raise StabilityError(f"{name} phải >= {minimum}, nhận {value!r}")
    return int(value)


def _validate_stability_config(cfg: StabilityConfig, has_poi: bool) -> dict:
    if not isinstance(cfg, StabilityConfig):
        raise StabilityError("config phải là StabilityConfig")
    th = {
        "n_starts": _req_int(cfg.n_starts, "n_starts", minimum=1),
        "seed": _req_int(cfg.seed, "seed", minimum=0),
        "max_perturb_translation_mm": _req_float(cfg.max_perturb_translation_mm, "max_perturb_translation_mm"),
        "max_perturb_rotation_deg": _req_float(cfg.max_perturb_rotation_deg, "max_perturb_rotation_deg"),
        "max_dispersion_translation_mm": _req_float(
            cfg.max_dispersion_translation_mm, "max_dispersion_translation_mm"
        ),
        "max_dispersion_rotation_deg": _req_float(cfg.max_dispersion_rotation_deg, "max_dispersion_rotation_deg"),
        "competing_min_separation_mm": _req_float(
            cfg.competing_min_separation_mm, "competing_min_separation_mm"
        ),
        "competing_fitness_margin": _req_float(cfg.competing_fitness_margin, "competing_fitness_margin"),
        "competing_rms_margin_mm": _req_float(cfg.competing_rms_margin_mm, "competing_rms_margin_mm"),
    }
    if th["max_perturb_translation_mm"] == 0.0 and th["max_perturb_rotation_deg"] == 0.0:
        raise StabilityError("Cả hai biên nhiễu đều 0: không có gì để kiểm")
    if cfg.max_dispersion_poi_mm is None:
        if has_poi:
            raise StabilityError("max_dispersion_poi_mm là bắt buộc khi truyền points_of_interest_ios")
        th["max_dispersion_poi_mm"] = None
    else:
        if not has_poi:
            raise StabilityError("max_dispersion_poi_mm được đặt nhưng không có points_of_interest_ios")
        th["max_dispersion_poi_mm"] = _req_float(cfg.max_dispersion_poi_mm, "max_dispersion_poi_mm")
    th["max_points"] = None if cfg.max_points is None else _req_int(cfg.max_points, "max_points", minimum=6)
    th["max_target_points"] = (
        None if cfg.max_target_points is None else _req_int(cfg.max_target_points, "max_target_points", minimum=6)
    )
    return th


# ---------------------------------------------------------------------------
# Hình học
# ---------------------------------------------------------------------------
def _apply_rt(t: np.ndarray, pts: np.ndarray) -> np.ndarray:
    return pts @ t[:3, :3].T + t[:3, 3][None, :]


def _rotation_angle_deg(r: np.ndarray) -> float:
    cos_a = (float(np.trace(r)) - 1.0) / 2.0
    return math.degrees(math.acos(min(1.0, max(-1.0, cos_a))))


def _evaluate_pose(
    t: np.ndarray,
    pts: np.ndarray,
    normals: np.ndarray,
    tree: cKDTree,
    dst_normals: np.ndarray,
    sign: float,
) -> Tuple[float, Optional[float], int]:
    """fitness/RMS tại một tư thế theo đúng tiêu chí inlier của ICP trong ``ivn.reg``."""
    p = _apply_rt(t, pts)
    n = normals @ t[:3, :3].T
    dists, idx = tree.query(p, k=1)
    cos_ang = np.einsum("ij,ij->i", n, sign * dst_normals[idx])
    inl = (dists < _ICP_FINAL_MAX_DIST_MM) & (cos_ang >= _MIN_NORMAL_AGREEMENT)
    n_in = int(np.sum(inl))
    fitness = float(n_in) / float(len(pts))
    rms = float(np.sqrt(np.mean(dists[inl] ** 2))) if n_in >= 3 else None
    return fitness, rms, n_in


def _subsample(n: int, cap: Optional[int], rng: np.random.Generator) -> np.ndarray:
    if cap is None or n <= cap:
        return np.arange(n)
    return np.sort(rng.choice(n, size=cap, replace=False))


def _random_unit(rng: np.random.Generator) -> np.ndarray:
    v = rng.normal(size=3)
    nrm = float(np.linalg.norm(v))
    while nrm < 1e-9:  # pragma: no cover - xác suất ~0
        v = rng.normal(size=3)
        nrm = float(np.linalg.norm(v))
    return v / nrm


def check_registration_stability(
    ios_vertices: np.ndarray,
    ios_faces: np.ndarray,
    target_vertices: np.ndarray,
    target_faces: np.ndarray,
    transform_ios_to_cbct: np.ndarray,
    *,
    config: StabilityConfig,
    points_of_interest_ios: Optional[Sequence[Sequence[float]]] = None,
    normal_sign: Optional[float] = None,
) -> StabilityReport:
    """Kiểm độ ổn định của ``T*`` bằng khởi động lại ICP từ ``K`` tư thế nhiễu loạn.

    Parameters:
        ios_vertices, ios_faces: Lưới IOS (hệ IOS).
        target_vertices, target_faces: Bề mặt đích trong ``CBCT_LPS`` (mm) - cùng loại bề mặt
            đã dùng khi đăng ký (nếu cần từ Volume, trích bằng đường của ``ivn.reg`` trước).
        transform_ios_to_cbct: ``T*`` 4x4 cứng (IOS -> CBCT_LPS).
        config: :class:`StabilityConfig` (mọi ngưỡng bắt buộc).
        points_of_interest_ios: ``(P, 3)`` điểm quan tâm trong hệ IOS (vd. đỉnh implant dự kiến).
        normal_sign: ``+1.0``/``-1.0`` chiều pháp tuyến; ``None`` = chọn chiều cho nhiều inlier
            hơn tại ``T*`` (xác định).

    Returns:
        :class:`StabilityReport`. Không bao giờ trả 0 thay cho giá trị không tính được.
    """
    ios_v, ios_f = _validate_mesh(ios_vertices, ios_faces, "ios")
    tgt_v, tgt_f = _validate_mesh(target_vertices, target_faces, "target")
    try:
        t_star = _p2v_rigid(_p2v_array(transform_ios_to_cbct, "transform_ios_to_cbct")).copy()
    except (RegistrationError, FrameError, TypeError, ValueError) as exc:
        raise StabilityError(f"transform_ios_to_cbct không phải biến đổi cứng hợp lệ: {exc}") from exc

    poi: Optional[np.ndarray] = None
    if points_of_interest_ios is not None:
        poi = _validate_points(points_of_interest_ios, "points_of_interest_ios", min_count=1)
    th = _validate_stability_config(config, poi is not None)
    if normal_sign is not None and normal_sign not in (1.0, -1.0):
        raise StabilityError(f"normal_sign phải là +1.0, -1.0 hoặc None, nhận {normal_sign!r}")

    ios_n = _compute_vertex_normals(ios_v, ios_f)
    tgt_n = _compute_vertex_normals(tgt_v, tgt_f)
    ok_i = np.linalg.norm(ios_n, axis=1) > 1e-9
    ok_t = np.linalg.norm(tgt_n, axis=1) > 1e-9
    if int(ok_i.sum()) < 6 or int(ok_t.sum()) < 6:
        raise StabilityError("Bề mặt IOS/đích suy biến: cần >= 6 đỉnh có pháp tuyến hợp lệ")
    ios_pts, ios_nrm = ios_v[ok_i], ios_n[ok_i]
    dst_pts, dst_nrm = tgt_v[ok_t], tgt_n[ok_t]

    rng = np.random.default_rng(th["seed"])
    si = _subsample(len(ios_pts), th["max_points"], rng)
    sd = _subsample(len(dst_pts), th["max_target_points"], rng)
    ios_pts, ios_nrm = ios_pts[si], ios_nrm[si]
    dst_pts, dst_nrm = dst_pts[sd], dst_nrm[sd]
    tree = cKDTree(dst_pts)

    # Chiều pháp tuyến: chọn tại T* (xác định)
    if normal_sign is None:
        scores = {}
        for s in (1.0, -1.0):
            scores[s] = _evaluate_pose(t_star, ios_pts, ios_nrm, tree, dst_nrm, s)[2]
        sign = 1.0 if scores[1.0] >= scores[-1.0] else -1.0
    else:
        sign = float(normal_sign)

    base_fit, base_rms, base_in = _evaluate_pose(t_star, ios_pts, ios_nrm, tree, dst_nrm, sign)
    thresholds = dict(th)
    if base_in < 6 or base_rms is None:
        return StabilityReport(
            stable=False,
            reasons=("baseline_not_computable",),
            n_starts=th["n_starts"],
            n_failed=0,
            n_converged=0,
            n_points_ios=len(ios_pts),
            n_points_target=len(dst_pts),
            normal_sign=sign,
            baseline_fitness=base_fit,
            baseline_rms_mm=None,
            max_translation_dev_mm=None,
            rms_translation_dev_mm=None,
            max_rotation_dev_deg=None,
            rms_rotation_dev_deg=None,
            max_pose_rms_separation_mm=None,
            max_poi_dev_mm=None,
            rms_poi_dev_mm=None,
            competing_run_indices=(),
            best_competing_index=None,
            thresholds=thresholds,
            runs=(),
        )

    pts_star = _apply_rt(t_star, ios_pts)
    pivot = np.mean(pts_star, axis=0)
    centroid_star = pivot
    poi_star = _apply_rt(t_star, poi) if poi is not None else None

    runs = []
    for k in range(th["n_starts"]):
        axis = _random_unit(rng)
        ang = math.radians(th["max_perturb_rotation_deg"]) * (0.5 + 0.5 * float(rng.random()))
        trans_dir = _random_unit(rng)
        trans_mag = th["max_perturb_translation_mm"] * (0.5 + 0.5 * float(rng.random()))
        if th["max_perturb_rotation_deg"] == 0.0:
            ang = 0.0
        if th["max_perturb_translation_mm"] == 0.0:
            trans_mag = 0.0
        r_p = Rotation.from_rotvec(ang * axis).as_matrix()
        p_mat = np.eye(4, dtype=np.float64)
        p_mat[:3, :3] = r_p
        p_mat[:3, 3] = (pivot - r_p @ pivot) + trans_mag * trans_dir
        t_start = _orthonormalize_se3(p_mat @ t_star, name="stab_start")

        src_k = _apply_rt(t_start, ios_pts)
        nrm_k = ios_nrm @ t_start[:3, :3].T
        t_icp, conv, fit, rms, n_in = _icp_single_sign(src_k, nrm_k, dst_pts, dst_nrm, tree, sign)
        t_k = _orthonormalize_se3(t_icp @ t_start, name="stab_result")
        failed = bool(not conv or n_in < 6 or rms is None)

        tr_dev = rot_dev = sep = None
        poi_dev: Optional[Tuple[float, ...]] = None
        competing = False
        if not failed:
            pts_k = _apply_rt(t_k, ios_pts)
            tr_dev = float(np.linalg.norm(np.mean(pts_k, axis=0) - centroid_star))
            rot_dev = _rotation_angle_deg(t_k[:3, :3] @ t_star[:3, :3].T)
            sep = float(np.sqrt(np.mean(np.sum((pts_k - pts_star) ** 2, axis=1))))
            if poi is not None and poi_star is not None:
                poi_dev = tuple(float(x) for x in np.linalg.norm(_apply_rt(t_k, poi) - poi_star, axis=1))
            competing = bool(
                sep >= th["competing_min_separation_mm"]
                and fit >= base_fit - th["competing_fitness_margin"]
                and rms <= base_rms + th["competing_rms_margin_mm"]
            )
        runs.append(
            StabilityRun(
                index=k,
                perturb_translation_mm=float(trans_mag),
                perturb_rotation_deg=math.degrees(ang),
                transform_ios_to_cbct=t_k,
                converged=bool(conv),
                fitness=float(fit),
                rms_mm=None if rms is None else float(rms),
                failed=failed,
                translation_dev_mm=tr_dev,
                rotation_dev_deg=rot_dev,
                pose_rms_separation_mm=sep,
                poi_dev_mm=poi_dev,
                competing=competing,
                rotation_weight_3deg=None if failed else rotation_penalty(t_start, t_k, threshold_deg=3),
                rotation_weight_15deg=None if failed else rotation_penalty(t_start, t_k, threshold_deg=15),
            )
        )

    ok = [r for r in runs if not r.failed]
    n_failed = len(runs) - len(ok)
    reasons = []
    if n_failed:
        reasons.append("icp_run_failed")

    def _agg(vals: Sequence[float]) -> Tuple[Optional[float], Optional[float]]:
        if not vals:
            return None, None
        a = np.asarray(vals, dtype=np.float64)
        return float(np.max(a)), float(np.sqrt(np.mean(a ** 2)))

    max_tr, rms_tr = _agg([r.translation_dev_mm for r in ok])  # type: ignore[misc]
    max_rot, rms_rot = _agg([r.rotation_dev_deg for r in ok])  # type: ignore[misc]
    max_sep, _ = _agg([r.pose_rms_separation_mm for r in ok])  # type: ignore[misc]
    max_poi = rms_poi = None
    if poi is not None:
        flat = [d for r in ok if r.poi_dev_mm is not None for d in r.poi_dev_mm]
        max_poi, rms_poi = _agg(flat)

    if not ok:
        reasons.append("no_successful_run")
    else:
        if max_tr is not None and max_tr > th["max_dispersion_translation_mm"]:
            reasons.append("translation_dispersion")
        if max_rot is not None and max_rot > th["max_dispersion_rotation_deg"]:
            reasons.append("rotation_dispersion")
        if (
            th["max_dispersion_poi_mm"] is not None
            and max_poi is not None
            and max_poi > th["max_dispersion_poi_mm"]
        ):
            reasons.append("poi_dispersion")
    comp = tuple(r.index for r in runs if r.competing)
    best_comp: Optional[int] = None
    if comp:
        reasons.append("competing_pose")
        best_comp = max(
            (runs[i] for i in comp),
            key=lambda r: (r.fitness, -(r.rms_mm if r.rms_mm is not None else float("inf"))),
        ).index

    return StabilityReport(
        stable=(len(reasons) == 0),
        reasons=tuple(reasons),
        n_starts=th["n_starts"],
        n_failed=n_failed,
        n_converged=sum(1 for r in runs if r.converged),
        n_points_ios=len(ios_pts),
        n_points_target=len(dst_pts),
        normal_sign=sign,
        baseline_fitness=base_fit,
        baseline_rms_mm=base_rms,
        max_translation_dev_mm=max_tr,
        rms_translation_dev_mm=rms_tr,
        max_rotation_dev_deg=max_rot,
        rms_rotation_dev_deg=rms_rot,
        max_pose_rms_separation_mm=max_sep,
        max_poi_dev_mm=max_poi,
        rms_poi_dev_mm=rms_poi,
        competing_run_indices=comp,
        best_competing_index=best_comp,
        thresholds=thresholds,
        runs=tuple(runs),
    )


# ---------------------------------------------------------------------------
# V2-95 / BSP-M9-03: Fitzpatrick, West & Maurer (1998) exact rigid-body TRE
# ---------------------------------------------------------------------------
# Internal float64 overflow / loop caps (NOT clinical thresholds).
_FITZPATRICK_MAX_COORD_MM = 1.0e100
_FITZPATRICK_MAX_POINTS = 200_000
_FITZPATRICK_STATUS_VALUES = frozenset({"PASS", "FAIL"})
_FITZPATRICK_REAL_SCALAR_TYPES = frozenset(
    {
        int,
        float,
        np.float16,
        np.float32,
        np.float64,
        np.int8,
        np.int16,
        np.int32,
        np.int64,
        np.uint8,
        np.uint16,
        np.uint32,
        np.uint64,
        np.intc,
        np.uintc,
        np.longlong,
        np.ulonglong,
    }
)
_FITZPATRICK_SQRT_3 = math.sqrt(3.0)


def _strict_fitzpatrick_pos_float(
    value: Any,
    name: str,
    *,
    max_val: Optional[float] = _FITZPATRICK_MAX_COORD_MM,
) -> float:
    """Validate strictly positive finite float (accept standard numpy scalars; reject bool/EvilFloat/Overflow)."""
    if isinstance(value, (bool, np.bool_)) or value is None:
        raise StabilityError(f"{name} must be a finite positive real number (not bool)")
    if isinstance(value, np.ndarray):
        if value.ndim != 0 or value.dtype == bool or value.dtype.kind == "b":
            raise StabilityError(f"{name} must be a scalar finite positive real number")
        value = value.item()
        if isinstance(value, (bool, np.bool_)):
            raise StabilityError(f"{name} must be a finite positive real number (not bool)")
    if type(value) not in _FITZPATRICK_REAL_SCALAR_TYPES:
        raise StabilityError(f"{name} must be a plain int/float or standard numpy numeric scalar")
    try:
        out = float(value)
    except (TypeError, ValueError, OverflowError):
        raise StabilityError(f"{name} overflow or invalid float") from None
    if type(out) is not float or not math.isfinite(out) or out <= 0.0:
        raise StabilityError(f"{name} must be finite, > 0, and within float64 numeric range")
    if max_val is not None and out > max_val:
        raise StabilityError(f"{name} exceeds float64 coordinate range")
    return out


def _strict_fitzpatrick_real(value: Any, name: str) -> float:
    """Validate finite real coordinate (accept standard numpy scalars; reject bool/EvilFloat/Overflow/>1e100)."""
    if isinstance(value, (bool, np.bool_)) or value is None:
        raise StabilityError(f"{name} must not contain bool or None values")
    if isinstance(value, np.ndarray):
        if value.ndim != 0 or value.dtype == bool or value.dtype.kind == "b":
            raise StabilityError(f"{name} must contain scalar finite real numbers")
        value = value.item()
        if isinstance(value, (bool, np.bool_)):
            raise StabilityError(f"{name} must not contain bool values")
    if type(value) not in _FITZPATRICK_REAL_SCALAR_TYPES:
        raise StabilityError(f"{name} must contain plain int/float or standard numpy numeric scalars")
    try:
        out = float(value)
    except (TypeError, ValueError, OverflowError):
        raise StabilityError(f"{name} overflow or invalid coordinate") from None
    if type(out) is not float or not math.isfinite(out) or abs(out) > _FITZPATRICK_MAX_COORD_MM:
        raise StabilityError(f"{name} contains NaN, Inf, or overflowing coordinate")
    return out


def _coerce_fitzpatrick_points(raw: Any, name: str, *, min_count: int) -> np.ndarray:
    """Recursively reject bool/np.bool_/overflow across ndarray/Sequence/Iterable before np.asarray."""
    if raw is None or isinstance(raw, (bool, np.bool_, str, bytes, bytearray, Mapping, set)):
        raise StabilityError(f"{name} must be an (N, 3) array/sequence of finite 3D points")

    if isinstance(raw, np.ndarray):
        if raw.dtype == bool or raw.dtype.kind == "b":
            raise StabilityError(f"{name} must not have bool dtype")
        if raw.ndim != 2 or raw.shape[1] != 3:
            raise StabilityError(f"{name} must have shape (N, 3), got {raw.shape}")
        n_rows = int(raw.shape[0])
        if n_rows < min_count or n_rows > _FITZPATRICK_MAX_POINTS:
            raise StabilityError(f"{name} count {n_rows} out of valid range [{min_count}, {_FITZPATRICK_MAX_POINTS}]")
        if raw.dtype == object:
            rows_obj = []
            for row in raw:
                rows_obj.append([_strict_fitzpatrick_real(c, name) for c in row])
            pts = np.asarray(rows_obj, dtype=np.float64)
        else:
            if raw.dtype.kind not in "iuf":
                raise StabilityError(f"{name} must have real numeric dtype, got {raw.dtype}")
            try:
                pts = np.asarray(raw, dtype=np.float64)
            except (TypeError, ValueError, OverflowError) as exc:
                raise StabilityError(f"{name} failed float64 conversion: {exc}") from exc
            if not np.all(np.isfinite(pts)) or float(np.max(np.abs(pts))) > _FITZPATRICK_MAX_COORD_MM:
                raise StabilityError(f"{name} contains NaN, Inf, or overflowing coordinates")
        return np.ascontiguousarray(pts, dtype=np.float64)

    if not isinstance(raw, Iterable):
        raise StabilityError(f"{name} must be an iterable of 3D points")

    rows: list = []
    for idx, row in enumerate(raw):
        if idx >= _FITZPATRICK_MAX_POINTS:
            raise StabilityError(f"{name} exceeds maximum point count {_FITZPATRICK_MAX_POINTS}")
        if row is None or isinstance(row, (bool, np.bool_, str, bytes, bytearray, Mapping, set)):
            raise StabilityError(f"{name}[{idx}] must be a 3-element numeric point")
        if isinstance(row, np.ndarray):
            if row.dtype == bool or row.dtype.kind == "b" or row.ndim != 1 or row.shape[0] != 3:
                raise StabilityError(f"{name}[{idx}] must be a 3-element non-bool numeric point")
            if row.dtype == object:
                coords = [_strict_fitzpatrick_real(c, f"{name}[{idx}]") for c in row]
            elif row.dtype.kind in "iuf":
                coords = [_strict_fitzpatrick_real(c, f"{name}[{idx}]") for c in row.tolist()]
            else:
                raise StabilityError(f"{name}[{idx}] must have numeric dtype")
        elif isinstance(row, Iterable):
            coords = []
            for c_idx, c in enumerate(row):
                if c_idx >= 3:
                    raise StabilityError(f"{name}[{idx}] must have exactly 3 coordinates")
                coords.append(_strict_fitzpatrick_real(c, f"{name}[{idx}]"))
            if len(coords) != 3:
                raise StabilityError(f"{name}[{idx}] must have exactly 3 coordinates")
        else:
            raise StabilityError(f"{name}[{idx}] must be an iterable of 3 coordinates")
        rows.append(coords)

    if len(rows) < min_count:
        raise StabilityError(f"{name} requires at least {min_count} points, got {len(rows)}")
    return np.ascontiguousarray(np.asarray(rows, dtype=np.float64), dtype=np.float64)


def _validate_vec3_exact_tuple(vec: Any, name: str) -> Tuple[float, float, float]:
    if type(vec) is not tuple or len(vec) != 3:
        raise StabilityError(f"{name} must be a 3-tuple of finite floats")
    return (
        _strict_fitzpatrick_real(vec[0], f"{name}[0]"),
        _strict_fitzpatrick_real(vec[1], f"{name}[1]"),
        _strict_fitzpatrick_real(vec[2], f"{name}[2]"),
    )


@dataclass(frozen=True)
class FiducialTREPrediction:
    """Deterministic SE(3)-invariant Fitzpatrick, West & Maurer (1998) rigid-body TRE prediction.

    All coordinates are in ``CBCT_LPS`` (mm). All thresholds (``fle_rms_mm``,
    ``max_allowed_tre_mm``, ``min_principal_radius_mm``) are caller-supplied
    (zero hardcoded clinical defaults). Research/pre-op QC only; never auto-approved.
    """

    n_fiducials: int
    n_targets: int
    centroid_lps: Tuple[float, float, float]
    principal_axes_lps: Tuple[
        Tuple[float, float, float],
        Tuple[float, float, float],
        Tuple[float, float, float],
    ]
    principal_radii_mm: Tuple[float, float, float]
    fle_rms_mm: float
    max_allowed_tre_mm: float
    min_principal_radius_mm: float
    rms_fre_mm: float
    target_tre_mm: Tuple[float, ...]
    max_tre_mm: float
    mean_tre_mm: float
    lever_arm_ratio: float
    status: str
    passed: bool
    reasons: Tuple[str, ...] = ()
    review_status: str = "draft_ai"
    requires_doctor_confirmation: bool = True
    frame: str = "CBCT_LPS"

    def __post_init__(self) -> None:
        FiducialTREPrediction.validate(self)

    def validate(self) -> None:
        """Independently cross-verify exact runtime type, attributes, child TREs, and status."""
        if type(self) is not FiducialTREPrediction:
            raise StabilityError("Subclasses of FiducialTREPrediction are not permitted")
        inst_dict = object.__getattribute__(self, "__dict__")
        if set(inst_dict.keys()) != _FIDUCIAL_TRE_DC_FIELD_NAMES:
            raise StabilityError("Unexpected or shadowed attributes on FiducialTREPrediction")
        if type(self.requires_doctor_confirmation) is not bool or self.requires_doctor_confirmation is not True:
            raise StabilityError("requires_doctor_confirmation must be True")
        if type(self.review_status) is not str or self.review_status != "draft_ai":
            raise StabilityError("review_status must be 'draft_ai'")
        if type(self.frame) is not str or self.frame != "CBCT_LPS":
            raise StabilityError("frame must be 'CBCT_LPS'")
        if type(self.status) is not str or self.status not in _FITZPATRICK_STATUS_VALUES:
            raise StabilityError("status must be 'PASS' or 'FAIL'")
        if type(self.passed) is not bool:
            raise StabilityError("passed must be bool")
        if type(self.reasons) is not tuple or any(type(r) is not str or not r for r in self.reasons):
            raise StabilityError("reasons must be a tuple of non-empty str")

        if type(self.n_fiducials) is not int or self.n_fiducials < 3 or self.n_fiducials > _FITZPATRICK_MAX_POINTS:
            raise StabilityError("n_fiducials must be an int >= 3")
        if type(self.n_targets) is not int or self.n_targets < 1 or self.n_targets > _FITZPATRICK_MAX_POINTS:
            raise StabilityError("n_targets must be an int >= 1")

        _validate_vec3_exact_tuple(self.centroid_lps, "centroid_lps")
        if type(self.principal_axes_lps) is not tuple or len(self.principal_axes_lps) != 3:
            raise StabilityError("principal_axes_lps must be a 3-tuple of unit 3-tuples")
        axes_arr = np.asarray(
            [_validate_vec3_exact_tuple(ax, f"principal_axes_lps[{i}]") for i, ax in enumerate(self.principal_axes_lps)],
            dtype=np.float64,
        )
        if float(np.max(np.abs(axes_arr @ axes_arr.T - np.eye(3)))) > 1e-6:
            raise StabilityError("principal_axes_lps must be orthonormal")
        det_axes = float(np.linalg.det(axes_arr))
        if not math.isfinite(det_axes) or det_axes <= 0.999:
            raise StabilityError("principal_axes_lps must be right-handed (det > 0.999)")

        fle = _strict_fitzpatrick_pos_float(self.fle_rms_mm, "fle_rms_mm")
        max_allowed = _strict_fitzpatrick_pos_float(self.max_allowed_tre_mm, "max_allowed_tre_mm")
        min_r = _strict_fitzpatrick_pos_float(self.min_principal_radius_mm, "min_principal_radius_mm")

        if type(self.principal_radii_mm) is not tuple or len(self.principal_radii_mm) != 3:
            raise StabilityError("principal_radii_mm must be a 3-tuple of finite positive floats")
        radii = tuple(
            _strict_fitzpatrick_pos_float(fk, f"principal_radii_mm[{i}]")
            for i, fk in enumerate(self.principal_radii_mm)
        )
        if min(radii) < min_r:
            raise StabilityError("principal_radii_mm below min_principal_radius_mm")
        if radii[0] > radii[1] * (1.0 + 1e-9) or radii[1] > radii[2] * (1.0 + 1e-9):
            raise StabilityError("principal_radii_mm must be sorted non-decreasing")
        # Triangle inequality of squared principal radii: f_2^2 <= f_0^2 + f_1^2 (hypot avoids overflow/underflow).
        if radii[2] > math.hypot(radii[0], radii[1]) * (1.0 + 1e-9):
            raise StabilityError("principal_radii_mm violates squared-radius triangle inequality (f_max^2 <= f_mid^2 + f_min^2)")

        expected_fre = fle * math.sqrt(1.0 - 2.0 / float(self.n_fiducials))
        actual_fre = _strict_fitzpatrick_pos_float(self.rms_fre_mm, "rms_fre_mm")
        if not math.isclose(actual_fre, expected_fre, rel_tol=1e-9, abs_tol=1e-12):
            raise StabilityError("rms_fre_mm does not match Fitzpatrick FRE identity")

        if type(self.target_tre_mm) is not tuple or len(self.target_tre_mm) != self.n_targets:
            raise StabilityError("target_tre_mm length must equal n_targets")
        min_theoretical_tre = fle / math.sqrt(float(self.n_fiducials))
        tres = tuple(
            _strict_fitzpatrick_pos_float(t, f"target_tre_mm[{i}]") for i, t in enumerate(self.target_tre_mm)
        )
        if any(t < min_theoretical_tre * (1.0 - 1e-9) - 1e-12 for t in tres):
            raise StabilityError("target_tre_mm violates theoretical Fitzpatrick lower bound FLE/sqrt(N)")

        exp_max = max(tres)
        exp_mean = math.fsum(tres) / float(len(tres))
        exp_ratio = exp_max / fle
        actual_max = _strict_fitzpatrick_pos_float(self.max_tre_mm, "max_tre_mm")
        actual_mean = _strict_fitzpatrick_pos_float(self.mean_tre_mm, "mean_tre_mm")
        actual_ratio = _strict_fitzpatrick_pos_float(self.lever_arm_ratio, "lever_arm_ratio", max_val=None)
        if not math.isclose(actual_max, exp_max, rel_tol=1e-9, abs_tol=1e-12):
            raise StabilityError("max_tre_mm does not match max(target_tre_mm)")
        if (actual_max <= max_allowed) != (exp_max <= max_allowed):
            raise StabilityError("max_tre_mm crosses max_allowed_tre_mm boundary relative to max(target_tre_mm)")
        if not math.isclose(actual_mean, exp_mean, rel_tol=1e-9, abs_tol=1e-12):
            raise StabilityError("mean_tre_mm does not match mean(target_tre_mm)")
        if not math.isclose(actual_ratio, exp_ratio, rel_tol=1e-9, abs_tol=1e-12):
            raise StabilityError("lever_arm_ratio does not match max_tre_mm / fle_rms_mm")

        all_ok = (
            math.isfinite(exp_max)
            and math.isfinite(actual_max)
            and math.isfinite(max_allowed)
            and all(math.isfinite(t) and t <= max_allowed for t in tres)
            and exp_max <= max_allowed
            and actual_max <= max_allowed
        )
        expected_status = "PASS" if all_ok else "FAIL"
        if self.status != expected_status or self.passed is not all_ok:
            raise StabilityError("status/passed inconsistent with target_tre_mm and max_allowed_tre_mm")
        if all_ok and len(self.reasons) != 0:
            raise StabilityError("reasons must be empty when status is PASS")
        if not all_ok and len(self.reasons) == 0:
            raise StabilityError("reasons must be non-empty when status is FAIL")


_FIDUCIAL_TRE_DC_FIELD_NAMES = frozenset(f.name for f in fields(FiducialTREPrediction))


def predict_fitzpatrick_target_registration_error(
    fiducials_lps: Any,
    target_points_lps: Any,
    *,
    fle_rms_mm: float,
    max_allowed_tre_mm: float,
    min_principal_radius_mm: float,
) -> FiducialTREPrediction:
    """Predict spatial rigid-body TRE distribution via Fitzpatrick, West & Maurer (IEEE TMI 1998).

    Given ``N >= 3`` non-collinear fiducials in ``CBCT_LPS`` (mm) and ``M >= 1`` target
    points ``r``, computes the 3 principal axes of inertia of the fiducial cloud via SVD
    of centered coordinates ``X_c``, principal RMS radii
    ``f_k = sqrt((sum_j lambda_j - lambda_k) / N)`` (strictly positive for all 3 axes on
    any non-collinear configuration, including planar ``N >= 3``), exact expected
    ``rms_fre_mm = sqrt((1 - 2/N) * fle_rms_mm^2)``, per-target
    ``rms_tre_mm(r) = sqrt((fle_rms_mm^2 / N) * (1 + (1/3) * sum_{k=1..3} (d_k^2 / f_k^2)))``,
    and lever-arm amplification ratio ``max_tre_mm / fle_rms_mm``.

    Fail-closed (:class:`StabilityError`, subclass of :class:`RegistrationError`) on
    ``< 3`` fiducials, collinear/nearly-collinear fiducials (``min(f_k) < min_principal_radius_mm``),
    non-positive tolerances, ``bool``/``np.bool_``, ``NaN``/``Inf``, or numeric overflow.
    """
    fle = _strict_fitzpatrick_pos_float(fle_rms_mm, "fle_rms_mm")
    max_allowed = _strict_fitzpatrick_pos_float(max_allowed_tre_mm, "max_allowed_tre_mm")
    min_r = _strict_fitzpatrick_pos_float(min_principal_radius_mm, "min_principal_radius_mm")

    fid = _coerce_fitzpatrick_points(fiducials_lps, "fiducials_lps", min_count=3)
    tgt = _coerce_fitzpatrick_points(target_points_lps, "target_points_lps", min_count=1)
    n_fid = int(len(fid))

    with np.errstate(over="ignore", invalid="ignore"):
        centroid = np.mean(fid, axis=0)
        if not np.all(np.isfinite(centroid)):
            raise StabilityError("fiducials_lps centroid is non-finite")
        xc = fid - centroid[None, :]
        if not np.all(np.isfinite(xc)):
            raise StabilityError("fiducials_lps centering produced non-finite coordinates")
        # Two-pass compensated centering preserves SE(3) invariance at >= 1000 mm offsets.
        resid = np.mean(xc, axis=0)
        if np.all(np.isfinite(resid)):
            centroid = centroid + resid
            xc = fid - centroid[None, :]
        if not (np.all(np.isfinite(centroid)) and np.all(np.isfinite(xc))):
            raise StabilityError("fiducials_lps compensated centering failed")

        max_abs = float(np.max(np.abs(xc)))
        if not math.isfinite(max_abs) or max_abs <= 0.0:
            raise StabilityError("fiducials_lps are coincident (zero spread)")

        # Reject duplicate or near-coincident fiducials (prevents artificial TRE deflation via point tiling).
        xc_scaled = xc / max_abs
        max_r = float(np.max(np.linalg.norm(xc_scaled, axis=1))) * max_abs
        if not math.isfinite(max_r) or max_r <= 0.0:
            raise StabilityError("fiducials_lps are coincident (zero radius)")
        xc_unit = xc / max_r
        dup_tol = max(1e-3 * min_r, min(1e-6, 1e-3 * max_r))
        nn_dists, _ = cKDTree(xc_unit).query(xc_unit, k=2)
        min_pair_dist = float(np.min(nn_dists[:, 1])) * max_r
        if not math.isfinite(min_pair_dist) or min_pair_dist <= dup_tol:
            raise StabilityError(
                f"Duplicate or near-coincident fiducials detected: "
                f"min pairwise distance {min_pair_dist:.6g} mm <= {dup_tol:.6g} mm"
            )

        try:
            _, s_scaled, vt = np.linalg.svd(xc_scaled, full_matrices=False)
        except (np.linalg.LinAlgError, ValueError, FloatingPointError) as exc:
            raise StabilityError(f"SVD failed on fiducials_lps: {exc}") from exc

        if s_scaled.shape != (3,) or vt.shape != (3, 3):
            raise StabilityError("Unexpected SVD factor shapes for fiducials_lps")
        if not (np.all(np.isfinite(s_scaled)) and np.all(np.isfinite(vt))):
            raise StabilityError("Non-finite SVD factors on fiducials_lps")

        axes = vt.copy()
        if float(np.linalg.det(axes)) < 0.0:
            axes[2] = -axes[2]

        inv_sqrt_n = 1.0 / math.sqrt(float(n_fid))
        # f_k^2 = (sum_all lambda - lambda_k) / N = (lambda_j + lambda_m) / N,
        # computed via hypot to avoid intermediate overflow.
        f0 = math.hypot(float(s_scaled[1]), float(s_scaled[2])) * max_abs * inv_sqrt_n
        f1 = math.hypot(float(s_scaled[0]), float(s_scaled[2])) * max_abs * inv_sqrt_n
        f2 = math.hypot(float(s_scaled[0]), float(s_scaled[1])) * max_abs * inv_sqrt_n
        principal_radii = (float(f0), float(f1), float(f2))

        if not all(math.isfinite(fk) and fk > 0.0 for fk in principal_radii):
            raise StabilityError("Degenerate or non-finite fiducial principal radii")
        if min(principal_radii) < min_r:
            raise StabilityError(
                f"Collinear or nearly-collinear fiducials: min principal radius "
                f"{min(principal_radii):.6g} mm < {min_r:.6g} mm"
            )

        q = tgt - centroid[None, :]
        if not np.all(np.isfinite(q)):
            raise StabilityError("target_points_lps offset from fiducial centroid overflowed")
        proj = q @ axes.T
        if not np.all(np.isfinite(proj)):
            raise StabilityError("target_points_lps projection onto principal axes overflowed")

    base_scale = fle * inv_sqrt_n
    if not math.isfinite(base_scale) or base_scale <= 0.0:
        raise StabilityError("Non-finite Fitzpatrick base TRE scale")

    target_tres: list = []
    for row in proj:
        c0, c1, c2 = float(row[0]), float(row[1]), float(row[2])
        d0 = math.hypot(c1, c2)
        d1 = math.hypot(c0, c2)
        d2 = math.hypot(c0, c1)
        r0 = d0 / f0
        r1 = d1 / f1
        r2 = d2 / f2
        if not (math.isfinite(r0) and math.isfinite(r1) and math.isfinite(r2)):
            raise StabilityError("Target lever-arm ratio overflowed float64")
        try:
            r_norm = math.hypot(r0, r1, r2)
            factor_sqrt = math.hypot(1.0, r_norm / _FITZPATRICK_SQRT_3)
            tre_i = base_scale * factor_sqrt
        except (OverflowError, ValueError) as exc:
            raise StabilityError(f"TRE computation overflowed: {exc}") from exc
        if not math.isfinite(tre_i) or tre_i <= 0.0 or tre_i > _FITZPATRICK_MAX_COORD_MM:
            raise StabilityError("Computed target TRE is non-finite or overflowed")
        target_tres.append(float(tre_i))

    rms_fre = fle * math.sqrt(1.0 - 2.0 / float(n_fid))
    max_tre = max(target_tres)
    mean_tre = math.fsum(target_tres) / float(len(target_tres))
    lever_arm = max_tre / fle
    for val_name, val, cap in (
        ("rms_fre_mm", rms_fre, _FITZPATRICK_MAX_COORD_MM),
        ("max_tre_mm", max_tre, _FITZPATRICK_MAX_COORD_MM),
        ("mean_tre_mm", mean_tre, _FITZPATRICK_MAX_COORD_MM),
        ("lever_arm_ratio", lever_arm, None),
    ):
        if not math.isfinite(val) or val <= 0.0 or (cap is not None and val > cap):
            raise StabilityError(f"{val_name} overflowed or non-finite")

    all_within = (
        math.isfinite(max_tre)
        and math.isfinite(max_allowed)
        and all(math.isfinite(t) and t <= max_allowed for t in target_tres)
        and max_tre <= max_allowed
    )
    status = "PASS" if all_within else "FAIL"
    reasons = () if all_within else ("target_tre_exceeds_max_allowed",)

    return FiducialTREPrediction(
        n_fiducials=n_fid,
        n_targets=len(target_tres),
        centroid_lps=(float(centroid[0]), float(centroid[1]), float(centroid[2])),
        principal_axes_lps=(
            (float(axes[0, 0]), float(axes[0, 1]), float(axes[0, 2])),
            (float(axes[1, 0]), float(axes[1, 1]), float(axes[1, 2])),
            (float(axes[2, 0]), float(axes[2, 1]), float(axes[2, 2])),
        ),
        principal_radii_mm=principal_radii,
        fle_rms_mm=fle,
        max_allowed_tre_mm=max_allowed,
        min_principal_radius_mm=min_r,
        rms_fre_mm=float(rms_fre),
        target_tre_mm=tuple(target_tres),
        max_tre_mm=float(max_tre),
        mean_tre_mm=float(mean_tre),
        lever_arm_ratio=float(lever_arm),
        status=status,
        passed=all_within,
        reasons=reasons,
        review_status="draft_ai",
        requires_doctor_confirmation=True,
        frame="CBCT_LPS",
    )
