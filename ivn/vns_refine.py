"""K15 - Variable Neighborhood Search (VNS) cho tinh chinh pose implant.

NGHIEN CUU, KHONG DUNG DIEU TRI. Muc kiem chung: SYNTHETIC.

Boi canh
--------
``ivn.plan_refine`` (K6) tinh chinh pose bang tim kiem mau toa do (compass) tat dinh: dung o
diem dung cuc bo cua muc tieu maximin khong tron (cac nhanh min giao nhau tao "nep gap" ma buoc
doc theo truc khong vuot qua duoc). Module nay bo sung loi VNS: lac (shaking) quanh nghiem tot
nhat voi vung lan can tang dan k, roi tim kiem cuc bo (``pattern_search_maximize``) tu diem bi
lac; nhan nghiem moi neu cai thien > dung sai, dung sau mot so vong khong cai thien. Moi diem van
di qua CUNG bo danh gia + cong an toan cua K6 (``_PoseEvaluator``: ``safety_guard_ok``), nen ung
vien duoc nhan luon do boi chinh planner (R1) va khong xau di so voi seed ve an toan.

Phuong phap BSR da xac minh (mo ta bang loi/toan, KHONG chep ma): tim kiem VNS tong quat
``BlueSkyPlan.exe!0x141477ad0`` (vong chinh; cau hinh ``!0x141435db0``), muc L3 (cau truc), L2
(chi tiet VND): k = 0..kmax voi kmax quan sat = 15 (``!0x141478050``); lac = chon ngau nhien mot
toa do roi cong U(-s, s) neu van trong hop, lap k lan (``!0x141478080``, bo sinh mt19937 hat giong
la bo dem tang => tat dinh theo thu tu goi); nhan neu F(x') < F(best) - eps, eps quan sat = 0.001
(``!0x14144e280``); k := 1 khi cai thien; vong ngoai dung sau > 5 vong lien tiep khong cai thien
(``!0x141478040``). BSR cuc tieu hoa tong phat co trong so; ImplantVN GIU muc tieu maximin do
(mm, khong trong so an) cua K6 va chi mang cau truc tim kiem. Cac so quan sat (kmax=15,
eps=0.001, 5 vong that bai) la GIA TRI THAM KHAO; o day deu la tham so bat buoc cua ``VnsConfig``
(khong mac dinh), vi buoc lac/ngan sach cung dinh hinh vung an toan.

Nguon khoa hoc: Mladenovic N., Hansen P., Comput. Oper. Res. 24(11):1097-1100 (1997),
doi:10.1016/S0305-0548(97)00031-2; Hansen P., Mladenovic N., Eur. J. Oper. Res. 130(3):449-467
(2001), doi:10.1016/S0377-2217(00)00100-4.

P-01 (A06): hai phuong phap, chon bang ``method`` cua ``refine_candidates_vns``:

* ``"bsr_vns"`` (MAC DINH, tai hien cau truc BSR da giai ma, K15 §2/§4 + P-01): 6 bien (3 vi tri mm, 2 goc do, 1 "ban kinh"),
  5 lang gieng CO DINH theo thu tu [vi tri lon, vi tri nho, goc lon, goc nho, ban kinh], VND moi lang gieng lap toi khi het
  cai thien, khong restart; lac U(-s, s) k toa do ngau nhien (k = 0..kmax), nhan neu cai thien > epsilon, k := 1 khi nhan;
  dung sau > ``max_stall_rounds`` vong that bai lien tiep. Khong co giai doan K6 truoc. Buoc/hang so lay tu K15 §2 (L3/L2),
  xem ``BsrVnsConfig``. Bien "ban kinh" cua BSR la R lien tuc (buoc 0.1 mm); ImplantVN chi co duong kinh catalog roi rac nen
  bien thu 6 la CHI SO muc duong kinh (cung hang/model/chieu dai) va buoc = muc ke can (khong noi suy, khong snap lai).
* ``"ivn_k6_vns"`` (bien the ImplantVN cu, giu de benchmark doi chieu): K6 compass roi VNS lang gieng la compass.

Bo sinh ngau nhien ``bsr_vns``: ``numpy.random.Generator`` co hat giong (tat dinh); KHONG khop tung bit voi mt19937 cua BSR
(khong yeu cau). Phan phoi lac U(-s, s) va chon toa do dong deu la dang da giai ma muc L2 (K15 §2).

Python 3.9, chi dung numpy + thu vien chuan (``random.Random`` = Mersenne Twister, tat dinh).
"""
from __future__ import annotations

import math
import random
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
import numpy as np
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .plan_refine import (
    _PoseEvaluator,
    RefineConfig,
    RefineError,
    RefineResult,
    _eligible_catalog_by_ref,
    _finite,
    _pos_int,
    improves_seed,
    pattern_search_maximize,
    pose_axis,
    refine_candidates,
    safety_guard_ok,
    slack_of_metrics,
    tilt_to_theta_phi_deg,
)
from .decision.model import Candidate
from .frames import assert_rigid
from .geom.dicom_io import Volume
from .planner import (PlannerInput, ProstheticTarget, SearchGridConfig, _build_local_basis,
                      _build_unique_tilt_pairs, _require_vec3, _validate_volume, suggest_ridge_center)

VNS_VERSION = "K15-1"
GAP_SEED_GRID_SHAPE: Tuple[int, int, int] = (3, 3, 2)

_EvalFn = Callable[[Tuple[float, ...]], Tuple[float, Any]]


def inclination_profile(values: Sequence[float], step_mm: float) -> Optional[dict]:
    """EXE!14145ca80. The first disk mean >= 1 starts the full 10 mm window.

    Absent/truncated windows have no score. Raw grey values are gain sensitive
    and must never enter the K15 objective or safety guard.
    """
    step = _finite(step_mm, "step_mm", strictly_positive=True)
    y = np.asarray(values)
    if y.ndim != 1 or y.dtype.kind not in "iuf" or not np.isfinite(y).all():
        raise RefineError("invalid axial profile")
    starts = np.flatnonzero(y >= 1)
    if not starts.size or step * (len(y) + 1) < 10:
        return None
    first, n = int(starts[0]), int(10 / step)
    if n < 2 or first + n > len(y):
        return None
    y = y[first:first + n].astype(float) / 100
    x = np.arange(n) * step
    # Nadaraya-Watson exp(-|dx|), evaluated in two linear sweeps.
    from scipy.signal import lfilter
    data = np.column_stack((y, np.ones(n)))
    kernel = [1, -math.exp(-step)]
    totals = lfilter([1], kernel, data, axis=0) + lfilter([1], kernel, data[::-1], axis=0)[::-1] - data
    smoothed = totals[:, 0] / totals[:, 1]
    x -= x.mean()
    slope = float(x @ (smoothed - smoothed.mean()) / (x @ x))
    cost = abs(slope) + 0.5 * float(np.maximum(-np.diff(smoothed), 0).sum())
    if not math.isfinite(cost):
        return None
    return dict(first_depth_mm=first * step, samples=n, slope=slope, cost=cost)


def compare_inclinations(volume: Volume, target: ProstheticTarget, grid: SearchGridConfig,
                         center_lps: Sequence[float]) -> dict:
    """Compare the configured tilt grid in the local BL/MD frame, apart from VNS."""
    report = dict(label="ESTIMATED", review_status="draft_ai", requires_doctor_confirmation=True,
                  preset_source="bsr_observed", calibration="volume_grey_gain_sensitive", angle_deg=None,
                  azimuth_deg=None, profiles=[])
    inverse, spacing = _validate_volume(volume, 1e-4)
    step = spacing[0]
    center = volume.lps_to_index(np.asarray(_require_vec3(center_lps, "center_lps")))[0]
    size = np.array(volume.data.shape[::-1])
    if not np.isfinite(center).all() or np.any(center < 0) or np.any(center > size - 1):
        return dict(report, reason="outside_fov")
    # Guard memory for malformed grids. The disk is in native voxel coordinates.
    if 4 / step > min(size[:2]) or step > 5 or volume.data.dtype.kind not in "iuf":
        return dict(report, reason="unsupported_grid")
    coords = np.arange(-2, np.nextafter(2.0, math.inf), step)
    disk = np.array([(x, y, 0) for x in coords for y in coords if x*x + y*y <= 4])
    if not len(disk):
        return dict(report, reason="empty_disk")
    weights = np.exp(-0.1 * np.sum(disk**2, axis=1))
    weights /= weights.sum()
    bl, md, axial = _build_local_basis(target)
    for theta, phi in _build_unique_tilt_pairs(grid):
        if theta >= 90:
            continue
        t, p = map(math.radians, (theta, phi))
        axis = axial * math.cos(t) + (bl * math.cos(p) + md * math.sin(p)) * math.sin(t)
        delta = inverse[:3, :3] @ axis * step
        values = []
        remaining = None
        # Bounded by actual volume. Never wrap negative indices or pad an incomplete disk.
        while remaining != 0:
            points = center + len(values) * delta + disk
            if np.any(points < 0) or np.any(points > size - 1):
                break
            i, j, k = points.astype(np.intp).T
            samples = volume.data[k, j, i]
            if not np.isfinite(samples).all():
                break
            value = float(samples[0]) if samples.min() == samples.max() else float(samples @ weights)
            values.append(value)
            if remaining is None and value >= 1:
                remaining = int(10 / step)
            if remaining is not None:
                remaining -= 1
        score = inclination_profile(values, step)
        if score is not None:
            report["profiles"].append(dict(score, angle_deg=theta, azimuth_deg=phi))
    ranked = sorted(report["profiles"], key=lambda row: row["cost"])
    if not ranked or (len(ranked) > 1 and ranked[0]["cost"] == ranked[1]["cost"]):
        return dict(report, reason="missing_or_tied_profile")
    return dict(report, angle_deg=ranked[0]["angle_deg"], azimuth_deg=ranked[0]["azimuth_deg"])


def compare_r11(planner_input: PlannerInput, refined: Sequence[Candidate]) -> dict:
    """Offline R11 comparison against already retained K15 poses, never a plan input."""
    pi = planner_input
    ridge = suggest_ridge_center(pi.volume, pi.masks.bone, pi.prosthetic,
                                 affine_tol=pi.config.measurement.affine_tol)
    center = ridge["center_lps"]
    return {
        "label": "ESTIMATED", "applied": False, "ridge": ridge,
        "inclination": compare_inclinations(pi.volume, pi.prosthetic, pi.config.search_grid, center)
        if center is not None else None,
        "ui_center_distances_mm": [
            {"candidate_id": c.id, "distance_mm": math.dist(c.plan.platform_lps, center)}
            for c in refined if center is not None
        ],
    }


@dataclass(frozen=True)
class VnsConfig:
    """Tham so VNS. TAT CA bat buoc (``THAM_SO_MO``); khong co mac dinh lam sang/ngan sach.

    Attributes:
        shake_step_mm / shake_step_deg: nua do rong lac U(-s, s) cho toa do vi tri (mm) / goc (do).
        kmax: so lan lac toi da trong mot vong (k = 1..kmax); moi buoc k lac k toa do ngau nhien.
        max_stall_rounds: dung sau chung nay vong (k=1..kmax) lien tiep khong cai thien.
        rng_seed: hat giong ``random.Random`` (tat dinh).
        local_step_mm / local_step_deg: buoc dau cua tim kiem cuc bo sau moi lan lac (nho hon K6).
        local_min_step_mm / local_min_step_deg: buoc dung cua tim kiem cuc bo.
        local_max_evaluations: tran danh gia cho MOI lan tim kiem cuc bo.
    """

    shake_step_mm: float
    shake_step_deg: float
    kmax: int
    max_stall_rounds: int
    rng_seed: int
    local_step_mm: float
    local_step_deg: float
    local_min_step_mm: float
    local_min_step_deg: float
    local_max_evaluations: int

    def __post_init__(self) -> None:
        for nm in ("shake_step_mm", "shake_step_deg", "local_step_mm", "local_step_deg",
                   "local_min_step_mm", "local_min_step_deg"):
            object.__setattr__(self, nm, _finite(getattr(self, nm), nm, strictly_positive=True))
        if self.local_min_step_mm > self.local_step_mm or self.local_min_step_deg > self.local_step_deg:
            raise RefineError("local_min_step_* phai <= local_step_*")
        for nm in ("kmax", "max_stall_rounds", "local_max_evaluations"):
            object.__setattr__(self, nm, _pos_int(getattr(self, nm), nm))
        if isinstance(self.rng_seed, bool) or not isinstance(self.rng_seed, int):
            raise RefineError(f"rng_seed: phai la so nguyen, nhan {self.rng_seed!r}")


def vns_maximize(
    evaluate: _EvalFn,
    q0: Sequence[float],
    lower: Sequence[float],
    upper: Sequence[float],
    shake_steps: Sequence[float],
    local_steps: Sequence[float],
    local_min_steps: Sequence[float],
    *,
    kmax: int,
    max_stall_rounds: int,
    local_max_evaluations: int,
    max_evaluations: int,
    rng_seed: int,
    accept: Optional[Callable[[Tuple[float, ...]], bool]] = None,
    contraction: float = 0.5,
    expansion: float = 2.0,
    improvement_tol: float = 1e-9,
    start: Optional[Tuple[float, Any]] = None,
) -> Dict[str, Any]:
    """VNS toi da hoa ``evaluate(q)[0]`` (``-inf`` = khong hop le, khong bao gio duoc nhan).

    Chu ky tra ve giong ``pattern_search_maximize`` (``q, value, payload, evaluations, termination,
    moves``) them ``shakes``. ``evaluations`` dem so lan goi ``evaluate`` THAT (khong dem trung
    cache), khong vuot ``max_evaluations`` (``start`` da biet khong tinh). Tat dinh theo ``rng_seed``.
    """
    n = len(q0)
    if not (len(lower) == len(upper) == len(shake_steps) == len(local_steps) == len(local_min_steps) == n):
        raise RefineError("vns_maximize: do dai tham so khong khop")
    lo = [float(x) for x in lower]
    hi = [float(x) for x in upper]
    rng = random.Random(rng_seed)
    cache: Dict[Tuple[float, ...], Tuple[float, Any]] = {}
    evals = 0
    exhausted = False

    def key_of(q: Sequence[float]) -> Tuple[float, ...]:
        return tuple(round(float(x), 12) for x in q)

    def ev(q: Tuple[float, ...]) -> Tuple[float, Any]:
        nonlocal evals, exhausted
        k = key_of(q)
        if k in cache:
            return cache[k]
        if evals >= max_evaluations:
            exhausted = True
            return -math.inf, None  # khong luu cache: khong cho ra "da do"
        evals += 1
        val, payload = evaluate(q)
        if val != val:
            val = -math.inf
        cache[k] = (float(val), payload)
        return cache[k]

    cur = tuple(float(x) for x in q0)
    if start is not None:
        cache[key_of(cur)] = (float(start[0]), start[1])
    f_best, p_best = ev(cur)
    if f_best == -math.inf:
        return {"q": cur, "value": f_best, "payload": p_best, "evaluations": evals,
                "termination": "start_invalid", "moves": 0, "shakes": 0}

    best = cur
    moves = 0
    shakes = 0
    stall = 0
    termination = "stalled"
    while stall < max_stall_rounds:
        round_improved = False
        k = 1
        while k <= kmax:
            if exhausted or evals >= max_evaluations:
                return {"q": best, "value": f_best, "payload": p_best, "evaluations": evals,
                        "termination": "budget", "moves": moves, "shakes": shakes}
            # Lac: k lan chon ngau nhien mot toa do, cong U(-s, s), chieu len hop.
            cand = list(best)
            for _ in range(k):
                i = rng.randrange(n)
                cand[i] = min(hi[i], max(lo[i], cand[i] + rng.uniform(-shake_steps[i], shake_steps[i])))
            shakes += 1
            cand_t = tuple(cand)
            if cand_t == best or (accept is not None and not accept(cand_t)):
                k += 1
                continue
            remaining = max_evaluations - evals
            local_cap = min(local_max_evaluations, remaining)
            if local_cap < 1:
                return {"q": best, "value": f_best, "payload": p_best, "evaluations": evals,
                        "termination": "budget", "moves": moves, "shakes": shakes}
            res = pattern_search_maximize(
                ev, cand_t, lo, hi, local_steps, local_min_steps,
                max_evaluations=local_cap, accept=accept, contraction=contraction,
                expansion=expansion, improvement_tol=improvement_tol,
            )
            if res["value"] > f_best + improvement_tol:
                best, f_best, p_best = tuple(res["q"]), float(res["value"]), res["payload"]
                moves += 1
                round_improved = True
                k = 1
            else:
                k += 1
        if round_improved:
            stall = 0
        else:
            stall += 1
    return {"q": best, "value": f_best, "payload": p_best, "evaluations": evals,
            "termination": termination, "moves": moves, "shakes": shakes}


# ---------------------------------------------------------------------------
# P-01 / A06: VNS cau truc BSR (6 bien, 5 lang gieng co dinh, khong restart)
# ---------------------------------------------------------------------------

METHOD_BSR = "bsr_vns"
METHOD_IVN = "ivn_k6_vns"
METHODS = (METHOD_BSR, METHOD_IVN)


@dataclass(frozen=True)
class BsrVnsConfig:
    """Tham so VNS cau truc BSR. Gia tri mac dinh = HANG SO THUAT TOAN da giai ma (K15 §2), KHONG phai nguong lam sang.

    Don vi: vi tri mm, goc do (cung tham so ``tan`` nhu BSR: truc ~ (tan a1, tan a2, 1)), epsilon theo don vi muc tieu
    cua ImplantVN (mm do du). LUU Y: epsilon = 0.001 cua BSR la don vi tong phat co trong so cua BSR, KHONG cung don vi
    do du mm; day chi la dung sai cai thien, tuong thich ve cap do, khong tuong duong ve nghia.

    Attributes:
        rng_seed: BAT BUOC (hat giong ``numpy.random.Generator``).
        kmax: so lan lac toi da trong mot vong (k = 0..kmax); BSR quan sat 15.
        max_stall_rounds: dung khi so vong that bai lien tiep > gia tri nay; BSR quan sat 5.
        epsilon: nhan nghiem moi khi cai thien > epsilon; BSR quan sat 0.001.
        pos_large_mm / pos_small_mm: buoc lang gieng vi tri lon / nho (2.0 / 0.5 mm).
        ang_large_deg / ang_small_deg: buoc lang gieng goc lon / nho (4 / 1 do).
        shake_pos_mm / shake_ang_deg: nua do rong lac U(-s, s): 0.5 mm / 1 do; ban kinh KHONG lac (s = 0, da giai ma).
        radius_candidate_refs: cac ``ref`` catalog duoc phep lam muc "ban kinh". ``None`` = chi cac ref nam trong
            ``catalog_subset_refs`` cua luoi planner (neu luoi khong gioi han thi ca catalog), luon loc cung hang/model/
            chieu dai voi seed. Truyen tuple ro rang de mo rong tap duoc phep (nguoi duyet quyet).
    """

    rng_seed: int
    kmax: int = 15
    max_stall_rounds: int = 5
    epsilon: float = 0.001
    pos_large_mm: float = 2.0
    pos_small_mm: float = 0.5
    ang_large_deg: float = 4.0
    ang_small_deg: float = 1.0
    shake_pos_mm: float = 0.5
    shake_ang_deg: float = 1.0
    radius_candidate_refs: Optional[Tuple[str, ...]] = None

    def __post_init__(self) -> None:
        if isinstance(self.rng_seed, bool) or not isinstance(self.rng_seed, int):
            raise RefineError(f"rng_seed: phai la so nguyen, nhan {self.rng_seed!r}")
        for nm in ("kmax", "max_stall_rounds"):
            object.__setattr__(self, nm, _pos_int(getattr(self, nm), nm))
        for nm in ("epsilon", "pos_large_mm", "pos_small_mm", "ang_large_deg", "ang_small_deg", "shake_pos_mm",
                   "shake_ang_deg"):
            object.__setattr__(self, nm, _finite(getattr(self, nm), nm, strictly_positive=True))
        if self.radius_candidate_refs is not None:
            if isinstance(self.radius_candidate_refs, (str, bytes)):
                raise RefineError("radius_candidate_refs: phai la tuple cac ref")
            refs = tuple(self.radius_candidate_refs)
            if not all(isinstance(r, str) and r for r in refs):
                raise RefineError("radius_candidate_refs: moi phan tu phai la ref khong rong")
            object.__setattr__(self, "radius_candidate_refs", refs)


def bsr_neighborhoods(cfg: BsrVnsConfig, n_pos: int = 3, n_ang: int = 2, with_radius: bool = True):
    """5 lang gieng co dinh theo thu tu BSR: (cac toa do, buoc). Toa do: vi tri [0, n_pos), goc, roi bien cuoi (muc ban kinh)."""
    pos = tuple(range(n_pos))
    ang = tuple(range(n_pos, n_pos + n_ang))
    nb = [(pos, cfg.pos_large_mm), (pos, cfg.pos_small_mm), (ang, cfg.ang_large_deg), (ang, cfg.ang_small_deg)]
    if with_radius:
        nb.append(((n_pos + n_ang,), 1.0))
    return tuple(nb)


def vns_bsr_maximize(
    evaluate: _EvalFn,
    q0: Sequence[float],
    lower: Sequence[float],
    upper: Sequence[float],
    neighborhoods: Sequence[Tuple[Sequence[int], float]],
    shake_steps: Sequence[float],
    *,
    kmax: int,
    max_stall_rounds: int,
    epsilon: float,
    max_evaluations: int,
    rng_seed: int,
    accept: Optional[Callable[[Tuple[float, ...]], bool]] = None,
    start: Optional[Tuple[float, Any]] = None,
) -> Dict[str, Any]:
    """VNS cau truc BSR, TOI DA HOA ``evaluate(q)[0]`` (``-inf`` = khong hop le, khong bao gio duoc nhan).

    Vong chinh: k = 0..kmax; ``x' = shake(best, k)``; ``x'' = VND(x')``; nhan khi ``f(x'') > f(best) + epsilon`` va dat
    k := 1. Vong that bai lien tiep > ``max_stall_rounds`` thi dung (khong restart). Lac: k lan, moi lan chon DONG DEU mot
    toa do roi cong U(-s_i, s_i); neu ra ngoai hop thi bo qua toa do do (``shake_steps[i] == 0`` => toa do bat dong).
    VND: lan luot tung lang gieng theo thu tu co dinh, KHONG quay lai lang gieng dau sau khi cai thien; moi lang gieng lap:
    thu +/-buoc tren tung toa do (diem ngoai hop bi bo, khong kep), lay thu tot nhat cai thien > epsilon, den khi het.
    ``evaluations`` dem so lan goi ``evaluate`` THAT, khong vuot ``max_evaluations``. Tat dinh theo ``rng_seed``.
    """
    n = len(q0)
    if not (len(lower) == len(upper) == len(shake_steps) == n):
        raise RefineError("vns_bsr_maximize: do dai tham so khong khop")
    for coords, step in neighborhoods:
        if not coords or any(not (0 <= int(i) < n) for i in coords) or not (math.isfinite(step) and step > 0.0):
            raise RefineError("vns_bsr_maximize: lang gieng khong hop le")
    if not (math.isfinite(epsilon) and epsilon >= 0.0):
        raise RefineError("epsilon phai >= 0")
    lo = [float(x) for x in lower]
    hi = [float(x) for x in upper]
    rng = np.random.default_rng(int(rng_seed))
    cache: Dict[Tuple[float, ...], Tuple[float, Any]] = {}
    evals = 0
    exhausted = False
    box_tol = 1e-9

    def key_of(q: Sequence[float]) -> Tuple[float, ...]:
        return tuple(round(float(x), 12) for x in q)

    def inside(q: Sequence[float]) -> bool:
        return all(lo[i] - box_tol <= q[i] <= hi[i] + box_tol for i in range(n))

    def ev(q: Tuple[float, ...]) -> Tuple[float, Any]:
        nonlocal evals, exhausted
        kq = key_of(q)
        if kq in cache:
            return cache[kq]
        if evals >= max_evaluations:
            exhausted = True
            return -math.inf, None
        evals += 1
        val, payload = evaluate(q)
        if val != val:
            val = -math.inf
        cache[kq] = (float(val), payload)
        return cache[kq]

    cur = tuple(float(x) for x in q0)
    if start is not None:
        cache[key_of(cur)] = (float(start[0]), start[1])
    f_best, p_best = ev(cur)
    if f_best == -math.inf:
        return {"q": cur, "value": f_best, "payload": p_best, "evaluations": evals,
                "termination": "start_invalid", "moves": 0, "shakes": 0, "rounds": 0}

    def vnd(x: Tuple[float, ...], fx: float, px: Any):
        for coords, step in neighborhoods:
            while True:
                bt = None
                bf = fx
                for i in coords:
                    for sgn in (1.0, -1.0):
                        cand = list(x)
                        cand[i] = cand[i] + sgn * step
                        cand_t = tuple(cand)
                        if not inside(cand_t) or (accept is not None and not accept(cand_t)):
                            continue
                        f, p = ev(cand_t)
                        if exhausted:
                            return x, fx, px
                        if f > bf + epsilon:
                            bt, bf, bp = cand_t, f, p
                if bt is None:
                    break
                x, fx, px = bt, bf, bp
        return x, fx, px

    best = cur
    moves = shakes = rounds = 0
    stall = 0
    termination = "stalled"
    while stall <= max_stall_rounds:
        rounds += 1
        improved_round = False
        k = 0
        while k <= kmax:
            if exhausted or evals >= max_evaluations:
                termination = "budget"
                return {"q": best, "value": f_best, "payload": p_best, "evaluations": evals,
                        "termination": termination, "moves": moves, "shakes": shakes, "rounds": rounds}
            x = list(best)
            for _ in range(k):
                i = int(rng.integers(n))
                v = x[i] + float(rng.uniform(-shake_steps[i], shake_steps[i])) if shake_steps[i] > 0.0 else x[i]
                if lo[i] - box_tol <= v <= hi[i] + box_tol:
                    x[i] = v
            if k >= 1:
                shakes += 1
            x_t = tuple(x)
            if accept is not None and not accept(x_t):
                k += 1
                continue
            fx, px = ev(x_t)
            if exhausted:
                continue  # vong dau vong se thoat voi "budget"
            if fx == -math.inf:
                k += 1
                continue
            x_t, fx, px = vnd(x_t, fx, px)
            if exhausted:
                if fx > f_best + epsilon:
                    best, f_best, p_best = x_t, fx, px
                    moves += 1
                termination = "budget"
                return {"q": best, "value": f_best, "payload": p_best, "evaluations": evals,
                        "termination": termination, "moves": moves, "shakes": shakes, "rounds": rounds}
            if fx > f_best + epsilon:
                best, f_best, p_best = x_t, fx, px
                moves += 1
                improved_round = True
                k = 1
            else:
                k += 1
        stall = 0 if improved_round else stall + 1
    return {"q": best, "value": f_best, "payload": p_best, "evaluations": evals,
            "termination": termination, "moves": moves, "shakes": shakes, "rounds": rounds}


def _search_bsr(evaluate, q0, lower, upper, vns, *, with_radius, max_evaluations, rng_seed, accept, start):
    """Shared K15 search, with a fixed sixth coordinate for a single diameter."""
    shake = (vns.shake_pos_mm,) * 3 + (vns.shake_ang_deg,) * 2 + (0.0,)
    return vns_bsr_maximize(
        evaluate, q0, lower, upper, bsr_neighborhoods(vns, with_radius=with_radius), shake,
        kmax=vns.kmax, max_stall_rounds=vns.max_stall_rounds, epsilon=vns.epsilon,
        max_evaluations=max_evaluations, rng_seed=rng_seed, accept=accept, start=start,
    )


def _validate_offset_axis(values: Sequence[float], name: str) -> Tuple[float, ...]:
    if isinstance(values, (str, bytes)):
        raise RefineError(f"{name}: phai la day so thuc huu han")
    try:
        seq = tuple(values)
    except TypeError as exc:
        raise RefineError(f"{name}: phai la day so thuc huu han") from exc
    if not seq:
        raise RefineError(f"{name}: khong duoc rong")
    return tuple(_finite(v, f"{name}[{i}]") for i, v in enumerate(seq))


def _validate_bound_pair(bounds: Optional[Tuple[float, float]], name: str) -> Optional[Tuple[float, float]]:
    if bounds is None:
        return None
    if isinstance(bounds, (str, bytes)):
        raise RefineError(f"{name}: phai la cap (lo, hi)")
    try:
        pair = tuple(bounds)
    except TypeError as exc:
        raise RefineError(f"{name}: phai la cap (lo, hi)") from exc
    if len(pair) != 2:
        raise RefineError(f"{name}: phai co dung 2 phan tu (lo, hi)")
    lo = _finite(pair[0], f"{name}[0]")
    hi = _finite(pair[1], f"{name}[1]")
    if lo > hi:
        raise RefineError(f"{name}: lo ({lo}) phai <= hi ({hi})")
    return lo, hi


def default_gap_seed_offsets(
    config: RefineConfig,
    vns: BsrVnsConfig,
    *,
    bl_bounds_mm: Optional[Tuple[float, float]] = None,
    md_bounds_mm: Optional[Tuple[float, float]] = None,
    axial_bounds_mm: Optional[Tuple[float, float]] = None,
) -> Tuple[Tuple[float, ...], Tuple[float, ...], Tuple[float, ...]]:
    """Deterministic 3x3x2 local gap seed grid ``(bl_3, md_3, axial_2)`` in the anatomical frame.

    Buccolingual uses ``max(max_abs_offset_mm[1], vns.pos_large_mm)`` when translation is allowed,
    mesiodistal stays within ``max_abs_offset_mm[2]`` (and any tooth-gap corridor ``md_bounds_mm``),
    and axial probes ``(0.0, +max_abs_offset_mm[0])`` (crest level and one apical step into bone).
    """
    bl_lim = _validate_bound_pair(bl_bounds_mm, "bl_bounds_mm")
    md_lim = _validate_bound_pair(md_bounds_mm, "md_bounds_mm")
    ax_lim = _validate_bound_pair(axial_bounds_mm, "axial_bounds_mm")

    bl_half = max(config.max_abs_offset_mm[1], vns.pos_large_mm) if config.max_abs_offset_mm[1] > 0.0 else 0.0
    bl_lo, bl_hi = -bl_half, bl_half
    if bl_lim is not None:
        bl_lo = min(0.0, max(bl_lo, bl_lim[0]))
        bl_hi = max(0.0, min(bl_hi, bl_lim[1]))

    md_half = config.max_abs_offset_mm[2]
    md_lo, md_hi = -md_half, md_half
    if md_lim is not None:
        md_lo = min(0.0, max(md_lo, md_lim[0]))
        md_hi = max(0.0, min(md_hi, md_lim[1]))

    ax_lo = 0.0
    ax_hi = config.max_abs_offset_mm[0]
    if ax_lim is not None:
        ax_lo = min(max(0.0, ax_lim[0]), ax_lim[1])
        ax_hi = max(ax_lo, min(ax_hi, ax_lim[1]))

    return (bl_lo, 0.0, bl_hi), (md_lo, 0.0, md_hi), (ax_lo, ax_hi)


def search_local_gap_seed(
    platform_lps,
    basis,
    measure,
    config: RefineConfig,
    vns: BsrVnsConfig,
    *,
    seed_search_offsets: Optional[Tuple[Sequence[float], Sequence[float], Sequence[float]]] = None,
    bl_bounds_mm: Optional[Tuple[float, float]] = None,
    md_bounds_mm: Optional[Tuple[float, float]] = None,
    axial_bounds_mm: Optional[Tuple[float, float]] = None,
    initial_eval: Optional[Tuple[Dict[str, Any], float]] = None,
) -> Dict[str, Any]:
    """Deterministic SE(3)-invariant 3x3x2 local gap seed search in local ``(bl, md, axis)``.

    Never uses RNG, never exceeds provided gap bounds, and fails closed (``found=False``) when
    no grid point produces finite measurable geometry passing ``safety_guard_ok``.
    """
    bl, md, axis = (np.asarray(_require_vec3(v, "seed basis")) for v in basis)
    origin = np.asarray(_require_vec3(platform_lps, "platform_lps"))
    pose = np.eye(4)
    pose[:3, :3] = np.column_stack((bl, md, axis))
    pose[:3, 3] = origin
    assert_rigid(pose, name="search_local_gap_seed")

    bl_lim = _validate_bound_pair(bl_bounds_mm, "bl_bounds_mm")
    md_lim = _validate_bound_pair(md_bounds_mm, "md_bounds_mm")
    ax_lim = _validate_bound_pair(axial_bounds_mm, "axial_bounds_mm")

    if seed_search_offsets is None:
        bl_offs, md_offs, ax_offs = default_gap_seed_offsets(
            config, vns, bl_bounds_mm=bl_lim, md_bounds_mm=md_lim, axial_bounds_mm=ax_lim,
        )
    else:
        if isinstance(seed_search_offsets, (str, bytes)) or len(seed_search_offsets) != 3:
            raise RefineError("seed_search_offsets: phai la bo 3 day (bl, md, axial)")
        bl_offs = _validate_offset_axis(seed_search_offsets[0], "seed_search_offsets[bl]")
        md_offs = _validate_offset_axis(seed_search_offsets[1], "seed_search_offsets[md]")
        ax_offs = _validate_offset_axis(seed_search_offsets[2], "seed_search_offsets[axial]")

    grid_shape = (len(bl_offs), len(md_offs), len(ax_offs))
    tol_bound = 1e-9
    seen: Dict[Tuple[float, float, float], Tuple[float, float, float]] = {}
    for da in ax_offs:
        if ax_lim is not None and not (ax_lim[0] - tol_bound <= da <= ax_lim[1] + tol_bound):
            continue
        for db in bl_offs:
            if bl_lim is not None and not (bl_lim[0] - tol_bound <= db <= bl_lim[1] + tol_bound):
                continue
            for dm in md_offs:
                if md_lim is not None and not (md_lim[0] - tol_bound <= dm <= md_lim[1] + tol_bound):
                    continue
                key = (round(float(da), 12), round(float(db), 12), round(float(dm), 12))
                if key not in seen:
                    seen[key] = (float(da), float(db), float(dm))

    # Deterministic local-coordinate order (closest to origin first) => strict SE(3) invariance.
    candidates = sorted(
        seen.values(),
        key=lambda off: (off[0] * off[0] + off[1] * off[1] + off[2] * off[2],
                         abs(off[0]), off[0], abs(off[1]), off[1], abs(off[2]), off[2]),
    )

    tie_tol = max(1e-9, float(config.improvement_tol))
    evals = 0
    valid_count = 0
    best_slack = -math.inf
    best_offset: Optional[Tuple[float, float, float]] = None
    best_loc: Optional[np.ndarray] = None
    best_metrics: Optional[Dict[str, Any]] = None

    origin_metrics: Optional[Dict[str, Any]] = (
        dict(initial_eval[0]) if initial_eval is not None and isinstance(initial_eval[0], Mapping) else None
    )
    for da, db, dm in candidates:
        is_origin = (da == 0.0 and db == 0.0 and dm == 0.0)
        loc = origin + da * axis + db * bl + dm * md
        if is_origin and initial_eval is not None:
            metrics, sl = initial_eval
        else:
            evals += 1
            metrics = measure(loc, axis)
            sl = slack_of_metrics(metrics, config)
            if is_origin and origin_metrics is None and isinstance(metrics, Mapping):
                origin_metrics = dict(metrics)
        if not math.isfinite(sl) or not safety_guard_ok(metrics, metrics, config):
            continue
        # P1-09: Retain known origin collision flags & clearances through fallback so no candidate
        # can drop or regress measurable risk observations recorded at the original pose.
        if origin_metrics is not None and not safety_guard_ok(metrics, origin_metrics, config):
            continue
        valid_count += 1
        if best_offset is None or sl > best_slack + tie_tol:
            best_slack = float(sl)
            best_offset = (da, db, dm)
            best_loc = loc
            best_metrics = metrics

    return {
        "found": best_offset is not None,
        "grid_shape": grid_shape,
        "evaluations": evals,
        "valid_candidates": valid_count,
        "offset_local_mm": best_offset,
        "platform_lps": best_loc,
        "metrics": best_metrics,
        "slack": best_slack,
    }


def preview_pose_vns(
    platform_lps,
    basis,
    measure,
    config: RefineConfig,
    vns: BsrVnsConfig,
    *,
    seed_search_offsets: Optional[Tuple[Sequence[float], Sequence[float], Sequence[float]]] = None,
    bl_bounds_mm: Optional[Tuple[float, float]] = None,
    md_bounds_mm: Optional[Tuple[float, float]] = None,
    axial_bounds_mm: Optional[Tuple[float, float]] = None,
) -> dict:
    """Read-only, fixed-size K15 search for an unreviewed preview without a catalog.

    When the initial pose sits on the ridge margin and is unmeasurable, runs a deterministic
    SE(3)-invariant 3x3x2 local gap seed search in the local ``(bl, md, axis)`` frame before
    K15 VNS refinement. Still fails closed with ``NO_MEASURABLE_SEED`` when the entire 3x3x2
    grid has no measurable bone pose. No invented reviewer, effective clearance, Candidate or
    decision is produced for a preview.
    """
    bl, md, axis = (np.asarray(_require_vec3(v, "preview basis")) for v in basis)
    basis = (bl, md, axis)
    origin = np.asarray(_require_vec3(platform_lps, "platform_lps"))
    pose = np.eye(4)
    pose[:3, :3] = np.column_stack(basis)
    pose[:3, 3] = origin
    assert_rigid(pose, name="preview_pose_vns")

    bl_lim = _validate_bound_pair(bl_bounds_mm, "bl_bounds_mm")
    md_lim = _validate_bound_pair(md_bounds_mm, "md_bounds_mm")
    ax_lim = _validate_bound_pair(axial_bounds_mm, "axial_bounds_mm")

    seed = measure(origin, axis)
    base = slack_of_metrics(seed, config)
    report = dict(label="ESTIMATED", review_status="draft_ai", requires_doctor_confirmation=True,
                  method=METHOD_BSR, rng_seed=vns.rng_seed, density_penalty_applied=False,
                  safety="UNKNOWN", evaluations=1, suggestion=None)

    origin_valid = math.isfinite(base) and safety_guard_ok(seed, seed, config)
    if origin_valid:
        seed_origin = origin
        seed_offset = (0.0, 0.0, 0.0)
        seed_metrics = seed
        seed_base = base
        seed_search_meta = {
            "grid_shape": GAP_SEED_GRID_SHAPE,
            "used": False,
            "found": True,
            "evaluations": 0,
            "valid_candidates": 1,
            "offset_local_mm": seed_offset,
        }
    else:
        found = search_local_gap_seed(
            origin, basis, measure, config, vns,
            seed_search_offsets=seed_search_offsets,
            bl_bounds_mm=bl_lim, md_bounds_mm=md_lim, axial_bounds_mm=ax_lim,
            initial_eval=(seed, base),
        )
        report["evaluations"] += found["evaluations"]
        seed_search_meta = {
            "grid_shape": found["grid_shape"],
            "used": True,
            "found": found["found"],
            "evaluations": found["evaluations"],
            "valid_candidates": found["valid_candidates"],
            "offset_local_mm": found["offset_local_mm"],
        }
        report["seed_search"] = seed_search_meta
        if not found["found"]:
            return dict(report, status="NO_MEASURABLE_SEED")
        seed_origin = found["platform_lps"]
        seed_offset = found["offset_local_mm"]
        seed_metrics = found["metrics"]
        seed_base = found["slack"]

    report["seed_search"] = seed_search_meta

    def evaluate(q):
        location = seed_origin + q[0] * axis + q[1] * bl + q[2] * md
        direction = pose_axis(basis, q[3], q[4])
        metrics = measure(location, direction)
        if not safety_guard_ok(metrics, seed_metrics, config) or not safety_guard_ok(metrics, seed, config):
            return -math.inf, None
        return slack_of_metrics(metrics, config), (location, direction, metrics)

    def accept(q):
        if tilt_to_theta_phi_deg(q[3], q[4])[0] > config.max_tilt_deg:
            return False
        if ax_lim is not None:
            total_da = seed_offset[0] + q[0]
            if total_da < ax_lim[0] - 1e-9 or total_da > ax_lim[1] + 1e-9:
                return False
        if bl_lim is not None:
            total_db = seed_offset[1] + q[1]
            if total_db < bl_lim[0] - 1e-9 or total_db > bl_lim[1] + 1e-9:
                return False
        if md_lim is not None:
            total_dm = seed_offset[2] + q[2]
            if total_dm < md_lim[0] - 1e-9 or total_dm > md_lim[1] + 1e-9:
                return False
        return True

    bounds = config.max_abs_offset_mm + (config.max_tilt_deg,) * 2 + (0.,)
    vns_budget = min(config.max_evaluations - 1, max(0, config.max_total_evaluations - report["evaluations"]))
    result = _search_bsr(
        evaluate, (0.,) * 6, tuple(-x for x in bounds), bounds, vns, with_radius=False,
        max_evaluations=vns_budget,
        rng_seed=vns.rng_seed, start=(seed_base, None),
        accept=accept,
    )
    report["evaluations"] += result["evaluations"]
    if result["payload"] is not None:
        location, direction, metrics = result["payload"]
        if improves_seed(metrics, seed_metrics, config) and safety_guard_ok(metrics, seed, config):
            return dict(report, status="ESTIMATED",
                        suggestion=dict(platform_lps=tuple(float(x) for x in location),
                                        axis_lps=tuple(float(x) for x in direction)))
    if seed_search_meta["used"]:
        if math.isfinite(seed_base) and safety_guard_ok(seed_metrics, seed, config):
            return dict(report, status="ESTIMATED",
                        suggestion=dict(platform_lps=tuple(float(x) for x in seed_origin),
                                        axis_lps=tuple(float(x) for x in axis)))
        return dict(report, status="NO_MEASURABLE_SEED")
    return dict(report, status="NO_IMPROVEMENT")


def _radius_levels(planner_input: PlannerInput, seed_ref: str, cfg: BsrVnsConfig) -> Tuple[Tuple[str, ...], int]:
    """Cac ref hop le (cung hang + model + chieu dai voi seed, ton trong allowed_implant_kinds & subset) xep theo duong kinh tang."""
    grid_eligible = _eligible_catalog_by_ref(planner_input, apply_subset=True)
    kind_eligible = _eligible_catalog_by_ref(planner_input, apply_subset=False)
    if seed_ref not in grid_eligible:
        raise RefineError(f"seed ref {seed_ref!r} khong thuoc tap catalog hop le cua planner_input")
    base = grid_eligible[seed_ref]
    if cfg.radius_candidate_refs is not None:
        # P1-08: Explicit radius overrides may expand beyond catalog_subset_refs,
        # but MUST still intersect with planner's allowed_implant_kinds filter!
        allowed = set(cfg.radius_candidate_refs) & set(kind_eligible.keys())
        item_map = kind_eligible
    else:
        allowed = set(grid_eligible.keys())
        item_map = grid_eligible
    allowed.add(seed_ref)
    pool = []
    for ref in allowed:
        it = item_map.get(ref)
        if it is None:
            continue
        if (it.manufacturer == base.manufacturer and it.model == base.model
                and abs(float(it.length_mm) - float(base.length_mm)) < 1e-9):
            pool.append((float(it.diameter_mm), ref))
    pool.sort()
    refs = tuple(r for _, r in pool)
    return refs, refs.index(seed_ref)


def refine_candidates_vns(
    planner_input: PlannerInput,
    seeds: Sequence[Candidate],
    config: RefineConfig,
    vns: Any,
    *,
    method: str = METHOD_BSR,
) -> RefineResult:
    """Nhu ``plan_refine.refine_candidates`` nhung loi tim kiem la VNS.

    ``method="bsr_vns"`` (mac dinh): ``vns`` la ``BsrVnsConfig``; VNS cau truc BSR, 6 bien (3 vi tri, 2 goc, muc duong kinh
    catalog), ung vien them co id ``<seed>__vns_bsr`` (co the doi ``catalog_ref``). ``method="ivn_k6_vns"``: ``vns`` la
    ``VnsConfig``; K6 compass roi VNS (K15 cu), id ``<seed>__vns``. Hop tin cay, cong an toan bat buoc (ke ca khi doi
    duong kinh: moi metric khong xau hon seed), parity R1, gop trung pose: dung chung voi K6. Tat dinh theo hat giong.
    """
    if method not in METHODS:
        raise RefineError(f"method: phai la mot trong {METHODS}, nhan {method!r}")
    if method == METHOD_BSR:
        if not isinstance(vns, BsrVnsConfig):
            raise RefineError("vns: phai la BsrVnsConfig khi method='bsr_vns'")
        return _refine_bsr(planner_input, seeds, config, vns)
    return _refine_k6_vns(planner_input, seeds, config, vns)


def _refine_bsr(planner_input: PlannerInput, seeds: Sequence[Candidate], config: RefineConfig,
                vns: BsrVnsConfig) -> RefineResult:
    if isinstance(seeds, (str, bytes)):
        raise RefineError("seeds: phai la sequence Candidate")
    state = {"calls": 0, "levels": {}}

    def optimizer(evaluator, q0, lower, upper, steps, mins, *, max_evaluations, accept, contraction,
                  expansion, improvement_tol, start):
        idx = state["calls"]
        state["calls"] += 1
        refs, lvl0 = _radius_levels(planner_input, evaluator._ref, vns)
        evs = {lvl0: evaluator}

        def ev_for(level: int):
            if level not in evs:
                evs[level] = _PoseEvaluator(evaluator._inp, refs[level], evaluator._scenario_key, evaluator._cfg,
                                            evaluator._seed_metrics)
            return evs[level]

        def ev6(q):
            level = int(round(q[5]))
            if not 0 <= level < len(refs):
                return -math.inf, None
            return ev_for(level)(tuple(q[:5]))

        lo6 = tuple(lower) + (0.0,)
        hi6 = tuple(upper) + (float(len(refs) - 1),)
        acc6 = None if accept is None else (lambda q: accept(tuple(q[:5])))
        return _search_bsr(
            ev6, tuple(q0) + (float(lvl0),), lo6, hi6, vns, with_radius=len(refs) > 1,
            max_evaluations=max_evaluations, rng_seed=vns.rng_seed + idx, accept=acc6, start=start,
        )

    res = refine_candidates(
        planner_input,
        seeds,
        config,
        optimizer=optimizer,
        id_suffix="__vns_bsr",
        algorithm_name="bsr_vns_6var_5nbr_no_restart",
        _allowed_refs_fn=lambda seed_ref: _radius_levels(planner_input, seed_ref, vns)[0],
    )
    prov = dict(res.provenance)
    prov.update({
        "vns_version": VNS_VERSION,
        "vns_method": METHOD_BSR,
        "vns": {"kmax": vns.kmax, "max_stall_rounds": vns.max_stall_rounds, "rng_seed": vns.rng_seed,
                "epsilon": vns.epsilon, "pos_large_mm": vns.pos_large_mm, "pos_small_mm": vns.pos_small_mm,
                "ang_large_deg": vns.ang_large_deg, "ang_small_deg": vns.ang_small_deg,
                "shake_pos_mm": vns.shake_pos_mm, "shake_ang_deg": vns.shake_ang_deg,
                "radius_moves": "adjacent catalog diameters (same manufacturer/model/length)",
                "rng": "numpy.random.Generator (not bit-identical to mt19937)"},
        "bsr_source": "K15 §2/§4 (structure L3, VND detail L2); Mladenovic-Hansen 1997",
    })
    return RefineResult(refined=res.refined, reports=res.reports, provenance=prov)


def _refine_k6_vns(planner_input: PlannerInput, seeds: Sequence[Candidate], config: RefineConfig,
                   vns: VnsConfig) -> RefineResult:
    if not isinstance(vns, VnsConfig):
        raise RefineError("vns: phai la VnsConfig khi method='ivn_k6_vns'")
    if isinstance(seeds, (str, bytes)):
        raise RefineError("seeds: phai la sequence Candidate")
    state = {"calls": 0}

    def optimizer(evaluator, q0, lower, upper, steps, mins, *, max_evaluations, accept, contraction,
                  expansion, improvement_tol, start):
        # steps/mins cua RefineConfig la buoc K6; VNS dung buoc rieng (vns.local_*) cho tim kiem cuc bo.
        idx = state["calls"]
        state["calls"] += 1
        shake = (vns.shake_step_mm,) * 3 + (vns.shake_step_deg,) * 2
        lstep = (vns.local_step_mm,) * 3 + (vns.local_step_deg,) * 2
        lmin = (vns.local_min_step_mm,) * 3 + (vns.local_min_step_deg,) * 2
        # Giai doan 1: chinh la K6 (compass, buoc K6) => ket qua >= K6 tai cung ngan sach.
        r1 = pattern_search_maximize(
            evaluator, q0, lower, upper, steps, mins, max_evaluations=max_evaluations, accept=accept,
            contraction=contraction, expansion=expansion, improvement_tol=improvement_tol, start=start,
        )
        left = max_evaluations - r1["evaluations"]
        if r1["value"] == -math.inf or left < 1:
            r1["shakes"] = 0
            return r1
        # Giai doan 2: VNS tu nghiem cua giai doan 1 voi ngan sach con lai.
        r2 = vns_maximize(
            evaluator, r1["q"], lower, upper, shake, lstep, lmin,
            kmax=vns.kmax, max_stall_rounds=vns.max_stall_rounds,
            local_max_evaluations=vns.local_max_evaluations, max_evaluations=left,
            rng_seed=vns.rng_seed + idx, accept=accept, contraction=contraction,
            expansion=expansion, improvement_tol=improvement_tol,
            start=(r1["value"], r1["payload"]),
        )
        r2["evaluations"] += r1["evaluations"]
        r2["moves"] += r1["moves"]
        return r2

    res = refine_candidates(planner_input, seeds, config, optimizer=optimizer, id_suffix="__vns",
                            algorithm_name="pattern_search_then_vns_shaking")
    prov = dict(res.provenance)
    prov.update({
        "vns_version": VNS_VERSION,
        "vns": {"kmax": vns.kmax, "max_stall_rounds": vns.max_stall_rounds, "rng_seed": vns.rng_seed,
                "shake_step_mm": vns.shake_step_mm, "shake_step_deg": vns.shake_step_deg},
        "vns_method": METHOD_IVN,
        "bsr_source": "K15 §2 (cau truc L3, chi muon vong lac + dung sau vong that bai); Mladenovic-Hansen 1997",
    })
    return RefineResult(refined=res.refined, reports=res.reports, provenance=prov)


_MAX_PARALLELISM_REF_AXES = 256
_PAR_PENALTY_MIN_NORM = 1e-9
_PAR_PENALTY_MAX_NODES = 4096
_PAR_PENALTY_MAX_DEPTH = 8


def _vns_reject_nested_bools(obj: Any, name: str) -> None:
    """Recursively reject ``bool`` / ``np.bool_`` across Sequence/Iterable (UserList/deque) BEFORE ``np.asarray``."""
    stack: List[Tuple[Any, int]] = [(obj, 0)]
    visited = 0
    while stack:
        cur, depth = stack.pop()
        visited += 1
        if visited > _PAR_PENALTY_MAX_NODES:
            raise RefineError(f"{name}: vượt giới hạn số phần tử kiểm tra ({_PAR_PENALTY_MAX_NODES})")
        if depth > _PAR_PENALTY_MAX_DEPTH:
            raise RefineError(f"{name}: độ sâu dữ liệu vượt giới hạn ({_PAR_PENALTY_MAX_DEPTH})")
        if isinstance(cur, (bool, np.bool_)):
            raise RefineError(f"{name}: không chấp nhận kiểu boolean (bool/np.bool_)")
        if isinstance(cur, np.ndarray):
            if cur.dtype == np.dtype(bool):
                raise RefineError(f"{name}: không chấp nhận mảng boolean")
            if np.iscomplexobj(cur):
                raise RefineError(f"{name}: không chấp nhận số phức")
            if cur.size > _PAR_PENALTY_MAX_NODES:
                raise RefineError(f"{name}: kích thước mảng vượt giới hạn ({_PAR_PENALTY_MAX_NODES})")
            if cur.dtype == object:
                for elem in cur.flat:
                    stack.append((elem, depth + 1))
            continue
        if isinstance(cur, (int, float, np.integer, np.floating, str, bytes, bytearray)) or cur is None:
            continue
        if isinstance(cur, (complex, np.complexfloating)):
            raise RefineError(f"{name}: không chấp nhận số phức")
        if isinstance(cur, (Mapping, set, frozenset)):
            raise RefineError(f"{name}: không chấp nhận kiểu ánh xạ/tập hợp không có thứ tự")
        if isinstance(cur, Iterable):
            count = 0
            for elem in cur:
                count += 1
                if count > _PAR_PENALTY_MAX_NODES:
                    raise RefineError(f"{name}: chuỗi đầu vào vượt giới hạn ({_PAR_PENALTY_MAX_NODES})")
                stack.append((elem, depth + 1))


def _vns_strict_real(value: Any, name: str) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise RefineError(f"{name}: không chấp nhận kiểu boolean")
    if isinstance(value, (complex, np.complexfloating)):
        raise RefineError(f"{name}: không chấp nhận số phức")
    if not (type(value) in (int, float) or isinstance(value, (np.integer, np.floating))):
        raise RefineError(f"{name}: phải là số thực hữu hạn")
    try:
        fv = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise RefineError(f"{name}: vượt phạm vi float64 hoặc không hợp lệ") from exc
    if not math.isfinite(fv):
        raise RefineError(f"{name}: phải là số thực hữu hạn")
    return fv


def _vns_strict_unit3(raw: Any, name: str) -> np.ndarray:
    if raw is None or isinstance(raw, (bool, np.bool_, str, bytes, bytearray, Mapping, set, frozenset)):
        raise RefineError(f"{name}: phải là vector trục 3 số thực")
    if isinstance(raw, np.ndarray):
        if raw.dtype == np.dtype(bool):
            raise RefineError(f"{name}: không chấp nhận mảng boolean")
        if np.iscomplexobj(raw):
            raise RefineError(f"{name}: không chấp nhận mảng số phức")
        if raw.ndim != 1 or raw.shape[0] != 3:
            raise RefineError(f"{name}: phải là vector 1D gồm đúng 3 số thực")
        items = [raw[0], raw[1], raw[2]]
    elif isinstance(raw, Iterable):
        items = []
        for elem in raw:
            if len(items) >= 4:
                raise RefineError(f"{name}: phải gồm đúng 3 số thực")
            items.append(elem)
        if len(items) != 3:
            raise RefineError(f"{name}: phải gồm đúng 3 số thực")
    else:
        raise RefineError(f"{name}: phải là vector trục 3 số thực")
    _vns_reject_nested_bools(items, name)

    vec = (_vns_strict_real(items[0], f"{name}[0]"),
           _vns_strict_real(items[1], f"{name}[1]"),
           _vns_strict_real(items[2], f"{name}[2]"))
    m = max(abs(vec[0]), abs(vec[1]), abs(vec[2]))
    if not math.isfinite(m) or m < _PAR_PENALTY_MIN_NORM:
        raise RefineError(f"{name}: vector trục suy biến")
    w0, w1, w2 = vec[0] / m, vec[1] / m, vec[2] / m
    n_sq = w0 * w0 + w1 * w1 + w2 * w2
    if not math.isfinite(n_sq) or n_sq <= 0.0:
        raise RefineError(f"{name}: không thể chuẩn hóa vector trục")
    n = math.sqrt(n_sq)
    if not math.isfinite(n) or n <= 0.0:
        raise RefineError(f"{name}: không thể chuẩn hóa vector trục")
    u = np.array((w0 / n, w1 / n, w2 / n), dtype=np.float64)
    if not np.all(np.isfinite(u)):
        raise RefineError(f"{name}: vector trục chuẩn hóa không hữu hạn")
    return u


def score_axis_parallelism_penalty(
    candidate_axis_lps: Sequence[float],
    reference_axes_lps: Sequence[Sequence[float]],
    *,
    max_allowed_divergence_deg: float,
    weight: float,
) -> float:
    """Opt-in SE(3)-invariant smooth quadratic parallelism penalty for multi-implant VNS refinement.

    Returns ``0.0`` when ``candidate_axis_lps`` lies within ``max_allowed_divergence_deg`` of every
    axis in ``reference_axes_lps`` (or when ``reference_axes_lps`` is empty / ``weight == 0.0``).
    Outside the limit, returns ``weight * sum(max(0.0, theta_j - max_allowed_divergence_deg) ** 2)``
    where ``theta_j = degrees(atan2(||u x r_j||, u . r_j))``. Does not alter existing default VNS
    behavior unless explicitly invoked by the caller.
    """
    max_deg = _vns_strict_real(max_allowed_divergence_deg, "max_allowed_divergence_deg")
    if not (0.0 <= max_deg <= 180.0):
        raise RefineError("max_allowed_divergence_deg: phải nằm trong [0, 180] độ")
    w = _vns_strict_real(weight, "weight")
    if w < 0.0:
        raise RefineError("weight: không được âm")

    u = _vns_strict_unit3(candidate_axis_lps, "candidate_axis_lps")

    if reference_axes_lps is None or isinstance(
        reference_axes_lps, (bool, np.bool_, str, bytes, bytearray, Mapping, set, frozenset)
    ):
        raise RefineError("reference_axes_lps: phải là dãy các vector trục 3D")
    if isinstance(reference_axes_lps, np.ndarray):
        if reference_axes_lps.dtype == np.dtype(bool):
            raise RefineError("reference_axes_lps: không chấp nhận mảng boolean")
        if np.iscomplexobj(reference_axes_lps):
            raise RefineError("reference_axes_lps: không chấp nhận mảng số phức")
        if reference_axes_lps.ndim != 2 or reference_axes_lps.shape[1] != 3:
            raise RefineError("reference_axes_lps: mảng ndarray phải có shape (K, 3)")
        if reference_axes_lps.shape[0] > _MAX_PARALLELISM_REF_AXES:
            raise RefineError(f"reference_axes_lps: vượt giới hạn tối đa {_MAX_PARALLELISM_REF_AXES} trục")
        ref_raw: List[Any] = [reference_axes_lps[i] for i in range(int(reference_axes_lps.shape[0]))]
    elif isinstance(reference_axes_lps, Iterable):
        ref_raw = []
        for elem in reference_axes_lps:
            if len(ref_raw) >= _MAX_PARALLELISM_REF_AXES:
                raise RefineError(f"reference_axes_lps: vượt giới hạn tối đa {_MAX_PARALLELISM_REF_AXES} trục")
            ref_raw.append(elem)
    else:
        raise RefineError("reference_axes_lps: phải là dãy các vector trục 3D")

    if not ref_raw:
        return 0.0

    sq_excesses: List[float] = []
    for idx, raw_ref in enumerate(ref_raw):
        r = _vns_strict_unit3(raw_ref, f"reference_axes_lps[{idx}]")
        cr = float(np.linalg.norm(np.cross(u, r)))
        dt = float(np.dot(u, r))
        if not (math.isfinite(cr) and math.isfinite(dt)):
            raise RefineError("Góc lệch so với trục tham chiếu không hữu hạn")
        theta_deg = math.degrees(math.atan2(cr, dt))
        if not math.isfinite(theta_deg):
            raise RefineError("Góc lệch so với trục tham chiếu không hữu hạn")
        if theta_deg > max_deg:
            excess = theta_deg - max_deg
            sq = excess * excess
            if not math.isfinite(sq):
                raise RefineError("Phạt song song bị tràn số học")
            sq_excesses.append(sq)

    if not sq_excesses or w == 0.0:
        return 0.0
    sq_excesses.sort()
    total_sq = math.fsum(sq_excesses)
    penalty = w * total_sq
    if not math.isfinite(penalty) or penalty < 0.0:
        raise RefineError("Giá trị phạt song song không hữu hạn hoặc âm")
    return float(penalty)


__all__ = ["inclination_profile", "compare_inclinations", "compare_r11",
           "GAP_SEED_GRID_SHAPE", "default_gap_seed_offsets", "search_local_gap_seed", "preview_pose_vns",
           "VNS_VERSION", "VnsConfig", "BsrVnsConfig", "METHOD_BSR", "METHOD_IVN", "bsr_neighborhoods",
           "vns_maximize", "vns_bsr_maximize", "refine_candidates_vns", "score_axis_parallelism_penalty"]
