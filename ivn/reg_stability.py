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

from dataclasses import dataclass, field
import math
from typing import Optional, Sequence, Tuple

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from ivn.frames import assert_rigid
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
    t_star = np.asarray(transform_ios_to_cbct, dtype=np.float64)
    try:
        assert_rigid(t_star)
    except Exception as exc:
        raise StabilityError(f"transform_ios_to_cbct không phải biến đổi cứng hợp lệ: {exc}") from exc
    t_star = _orthonormalize_se3(t_star, name="t_star")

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
