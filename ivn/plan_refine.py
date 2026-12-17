"""K6 - tinh chinh lien tuc cuc bo sau luoi cua ``ivn.planner`` (OPT-IN, khong doi ket qua mac dinh).

NGHIEN CUU, KHONG DUNG DIEU TRI. Muc kiem chung: SYNTHETIC.

Y tuong
-------
Planner roi rac sinh luoi pose (offset x nghieng x catalog) va KHONG xep hang. Module nay lay mot
so ung vien "hat giong" (seed) tu dau ra cua planner, roi tim kiem LIEN TUC quanh pose cua seed de
tang "do du an toan toi thieu" (maximin slack) trong mot hop tin cay ro rang, ROI THEM ung vien
da tinh chinh vao danh sach (khong thay the, khong xoa ung vien luoi). Viec loc/Pareto van thuoc
``ivn.decision.decide``.

Khong gian tim kiem (5 chieu, quanh trong tam phuc hinh ``ProstheticTarget``)::

    q = (da, db, dm, alpha, beta)
    platform = p0 + da * a_hat + db * b_hat + dm * m_hat           # offset (mm)
    axis     = normalize(a_hat + tan(alpha) * b_hat + tan(beta) * m_hat)   # nghieng (do)

Bien (alpha, beta) lien tuc quanh 0 (khong co ky di cuc cua cap (theta, phi)); no tuong duong cap
(theta, phi) cua ``SearchGridConfig``: ``tan(theta) = hypot(tan a, tan b)``, ``phi = atan2(tan b, tan a)``.

Do du (slack): voi cac "so hang" ``(metric, required)`` do nguoi duyet cung cap::

    slack(q) = min_k ( metric_k(q) - required_k )

Cac metric deu la chieu dai mm nen khong can trong so; nguong ``required_k`` la THAM SO BAT BUOC
(khong co mac dinh lam sang). Moi lan danh gia GOI LAI ``ivn.planner.plan_with_diagnostics`` voi
mot luoi 1x1x1x1 tai pose do => chi so do dung mot nguon (luat R1: khong lam tron, khong duong
do thu hai); ``refine_candidates`` doi chieu lai chi so cua seed voi chi so planner da tra.

Thuat toan: tim kiem mau (generalized pattern search, Hooke & Jeeves 1961; Torczon 1997; Kolda,
Lewis & Torczon 2003) deterministic, khong dung dao ham, tren hop rang buoc cung (hop offset,
hinh non nghieng); diem khong do duoc / khong hop le => bi loai (fail closed), khong bao gio duoc
chap nhan.

Tai lieu:
- Hooke R., Jeeves T.A., J. ACM 8(2):212-229 (1961), doi:10.1145/321062.321069
- Torczon V., SIAM J. Optim. 7(1):1-25 (1997), doi:10.1137/S1052623493250780
- Kolda T.G., Lewis R.M., Torczon V., SIAM Rev. 45(3):385-482 (2003), doi:10.1137/S003614450242889
- Nelder J.A., Mead R., Comput. J. 7(4):308-313 (1965), doi:10.1093/comjnl/7.4.308 (phuong an thay the)
- Mladenovic N., Hansen P., Comput. Oper. Res. 24(11):1097-1100 (1997), doi:10.1016/S0305-0548(97)00031-2
  (Variable Neighborhood Search: y tuong buoc theo vung lan can vi tri / goc rieng)

Python 3.9, chi dung numpy; khong them dependency.
"""
from __future__ import annotations

import dataclasses
import math
import re
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .decision.model import Candidate
from .planner import (
    CANONICAL_METRIC_NAMES,
    PlannerError,
    PlannerInput,
    SearchGridConfig,
    _build_local_basis,
    _extract_catalog_items,
    plan_with_diagnostics,
)
from .safety_link import OPTIONAL_SAFETY_METRIC_NAMES

REFINE_VERSION = "K6-1"

_ID_SCENARIO_RE = re.compile(r"__p\d{4}__(.+)$")
_Q_DIM = 5
_REAL = (int, float, np.integer, np.floating)
_SEED_TOL = 1e-6

# Bang tuong minh: metric don vi mm, "lon hon thi tot hon". Chi cac metric nay duoc lam SlackTerm /
# san tuyet doi, va moi metric trong bang do duoc o seed deu bi chan khong duoc xau di (an toan).
HIGHER_IS_BETTER_MM: Tuple[str, ...] = (
    "clearance_canal_mm",
    "clearance_canal_effective_mm",
    "clearance_sinus_mm",
    "clearance_sinus_effective_mm",
    "clearance_root_mm",
    "clearance_root_effective_mm",
    "buccal_wall_mm",
    "lingual_wall_mm",
    "min_bone_wall_mm",
    "min_bone_wall_effective_mm",
    "min_ridge_width_mm",
    "residual_bone_height_mm",
)
# Thanh rieng ben (buccal/lingual) la thanh phan cua min_bone_wall: chuyen dich ve tam la cach tang
# thanh toi thieu, nen khong chan rieng le; min_bone_wall_* (thanh toi thieu) van bi chan khong xau di.
GUARDED_NO_WORSE: Tuple[str, ...] = tuple(
    m for m in HIGHER_IS_BETTER_MM if m not in ("buccal_wall_mm", "lingual_wall_mm")
)
COLLISION_FLAGS: Tuple[str, ...] = ("collision_canal", "collision_sinus", "collision_root")
# K10 / safety_link (opt-in): khi seed DO DUOC cac metric nay thi ung vien tinh chinh cung bi chan khong xau di.
# Ly do (audit Lead 11/12 sau P-01): ``bsr_vns`` co the doi duong kinh + vi tri, nen khoang cach be mat toi implant
# lan can (GJK ``multi_implant``, KHONG dung capsule truc-truc cua BSR ``CImplantValidator`` vi sai o ca song song)
# va khoang cach mui khoan/duong khoan-ong phai duoc giu, khong chi metric giai phau co ban.
GUARDED_OPTIONAL_NO_WORSE: Tuple[str, ...] = (
    "pair_min_surface_distance_mm",
    "clearance_canal_path_mm",
    "clearance_canal_path_effective_mm",
    "clearance_drill_canal_mm",
    "clearance_drill_canal_effective_mm",
    "clearance_canal_min_effective_mm",
)
GUARDED_OPTIONAL_FALSE: Tuple[str, ...] = ("pair_overlap", "collision_drill_canal", "collision_canal_path")
GUARDED_OPTIONAL_COUNT: Tuple[str, ...] = ("pair_violation_count",)
_DEDUP_POS_MM = 1e-6
_DEDUP_AXIS = 1e-9


class RefineError(Exception):
    """Loi cau hinh / dau vao khong hop le (fail closed)."""


# ---------------------------------------------------------------------------
# Cau hinh
# ---------------------------------------------------------------------------

def _finite(value: object, name: str, *, min_value: Optional[float] = None,
            strictly_positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, _REAL):
        raise RefineError(f"{name}: phai la so thuc huu han, nhan {value!r}")
    v = float(value)
    if not math.isfinite(v):
        raise RefineError(f"{name}: khong huu han ({value!r})")
    if strictly_positive and v <= 0.0:
        raise RefineError(f"{name}: phai > 0, nhan {v}")
    if min_value is not None and v < min_value:
        raise RefineError(f"{name}: phai >= {min_value}, nhan {v}")
    return v


def _pos_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise RefineError(f"{name}: phai la so nguyen, nhan {value!r}")
    v = int(value)
    if v < 1:
        raise RefineError(f"{name}: phai >= 1, nhan {v}")
    return v


@dataclass(frozen=True)
class SlackTerm:
    """Mot so hang do du: ``metric >= required`` (``required`` do nguoi duyet cap, KHONG mac dinh)."""

    metric: str
    required: float

    def __post_init__(self) -> None:
        if not isinstance(self.metric, str) or self.metric not in HIGHER_IS_BETTER_MM:
            raise RefineError(
                f"SlackTerm.metric: {self.metric!r} khong thuoc bang metric mm 'lon hon thi tot hon'"
            )
        object.__setattr__(self, "required", _finite(self.required, f"SlackTerm[{self.metric}].required"))


@dataclass(frozen=True)
class RefineConfig:
    """Tham so tinh chinh. Moi tham so lam sang/hinh hoc la BAT BUOC (``THAM_SO_MO``).

    Attributes:
        slack_terms: cac so hang ``metric - required`` (>=1), cung don vi mm.
        absolute_floors: san tuyet doi (do nguoi duyet cap) thay cho rang buoc "khong xau hon seed"
            cho metric tuong ung (chi metric trong ``HIGHER_IS_BETTER_MM``).
        forbidden_true_flags: metric bool (vd ``collision_canal``) ma gia tri ``True`` hoac ``None``
            lam diem khong hop le (rang buoc cung). Co the rong.
        max_abs_offset_mm: ban kinh hop cho (da, db, dm) quanh trong tam phuc hinh.
        max_tilt_deg: nghieng toi da (do, < 90) so voi truc phuc hinh; hinh non theta <= max.
        max_evaluations: ngan sach danh gia moi seed (gom ca danh gia doi chieu seed).
        max_total_evaluations: tran tong danh gia (kiem truoc khi chay).
        initial_step_mm / initial_step_deg: buoc dau; min_step_*: buoc dung.
        contraction (0,1), expansion >= 1, improvement_tol >= 0: tham so thuat toan (khong lam sang).
    """

    slack_terms: Tuple[SlackTerm, ...]
    max_abs_offset_mm: Tuple[float, float, float]
    max_tilt_deg: float
    max_evaluations: int
    max_total_evaluations: int
    initial_step_mm: float
    initial_step_deg: float
    min_step_mm: float
    min_step_deg: float
    forbidden_true_flags: Tuple[str, ...] = ()
    absolute_floors: Tuple[SlackTerm, ...] = ()
    contraction: float = 0.5
    expansion: float = 2.0
    improvement_tol: float = 1e-9

    def __post_init__(self) -> None:
        if isinstance(self.slack_terms, (str, bytes)):
            raise RefineError("slack_terms: phai la sequence SlackTerm")
        terms = tuple(self.slack_terms)
        if not terms or not all(isinstance(t, SlackTerm) for t in terms):
            raise RefineError("slack_terms: phai khong rong va gom cac SlackTerm")
        if len({t.metric for t in terms}) != len(terms):
            raise RefineError("slack_terms: metric bi lap")
        object.__setattr__(self, "slack_terms", terms)

        if isinstance(self.forbidden_true_flags, (str, bytes)):
            raise RefineError("forbidden_true_flags: phai la sequence ten metric")
        flags = tuple(self.forbidden_true_flags)
        for f in flags:
            if not isinstance(f, str) or f not in CANONICAL_METRIC_NAMES:
                raise RefineError(f"forbidden_true_flags: ten metric khong hop le {f!r}")
        object.__setattr__(self, "forbidden_true_flags", flags)

        floors = tuple(self.absolute_floors)
        if not all(isinstance(t, SlackTerm) for t in floors) or len({t.metric for t in floors}) != len(floors):
            raise RefineError("absolute_floors: phai gom SlackTerm khong lap metric")
        object.__setattr__(self, "absolute_floors", floors)

        try:
            off = tuple(self.max_abs_offset_mm)
        except TypeError as exc:
            raise RefineError("max_abs_offset_mm: phai la bo 3 so") from exc
        if len(off) != 3:
            raise RefineError("max_abs_offset_mm: phai co dung 3 thanh phan")
        object.__setattr__(
            self, "max_abs_offset_mm",
            tuple(_finite(v, f"max_abs_offset_mm[{i}]", min_value=0.0) for i, v in enumerate(off)),
        )
        tilt = _finite(self.max_tilt_deg, "max_tilt_deg", min_value=0.0)
        if tilt >= 90.0:
            raise RefineError("max_tilt_deg: phai < 90")
        object.__setattr__(self, "max_tilt_deg", tilt)
        object.__setattr__(self, "max_evaluations", _pos_int(self.max_evaluations, "max_evaluations"))
        object.__setattr__(self, "max_total_evaluations", _pos_int(self.max_total_evaluations, "max_total_evaluations"))
        for nm in ("initial_step_mm", "initial_step_deg", "min_step_mm", "min_step_deg"):
            object.__setattr__(self, nm, _finite(getattr(self, nm), nm, strictly_positive=True))
        if self.min_step_mm > self.initial_step_mm or self.min_step_deg > self.initial_step_deg:
            raise RefineError("min_step_* phai <= initial_step_*")
        c = _finite(self.contraction, "contraction")
        if not 0.0 < c < 1.0:
            raise RefineError("contraction: phai trong (0,1)")
        object.__setattr__(self, "contraction", c)
        e = _finite(self.expansion, "expansion")
        if e < 1.0:
            raise RefineError("expansion: phai >= 1")
        object.__setattr__(self, "expansion", e)
        object.__setattr__(self, "improvement_tol", _finite(self.improvement_tol, "improvement_tol", min_value=0.0))


# ---------------------------------------------------------------------------
# Hinh hoc pose <-> tham so lien tuc
# ---------------------------------------------------------------------------

def tilt_to_theta_phi_deg(alpha_deg: float, beta_deg: float) -> Tuple[float, float]:
    """(alpha, beta) -> (theta, phi) cua ``SearchGridConfig``. ``(0,0) -> (0,0)``."""
    ta = math.tan(math.radians(alpha_deg))
    tb = math.tan(math.radians(beta_deg))
    r = math.hypot(ta, tb)
    if r == 0.0:
        return 0.0, 0.0
    return math.degrees(math.atan(r)), math.degrees(math.atan2(tb, ta))


def pose_axis(basis: Tuple[np.ndarray, np.ndarray, np.ndarray], alpha_deg: float, beta_deg: float) -> np.ndarray:
    """Truc don vi: ``normalize(a + tan(alpha) b + tan(beta) m)``."""
    b_hat, m_hat, a_hat = basis
    v = a_hat + math.tan(math.radians(alpha_deg)) * b_hat + math.tan(math.radians(beta_deg)) * m_hat
    return v / float(np.linalg.norm(v))


def pose_from_plan(
    planner_input: PlannerInput,
    platform_lps: Sequence[float],
    axis_lps: Sequence[float],
) -> Tuple[float, float, float, float, float]:
    """Nghich dao cua luoi: (platform, axis) -> ``(da, db, dm, alpha_deg, beta_deg)``.

    Raise ``RefineError`` neu truc nghich huong phuc hinh (cos <= 0) hoac khong huu han.
    """
    pr = planner_input.prosthetic
    b_hat, m_hat, a_hat = _build_local_basis(pr)
    p = np.asarray(platform_lps, dtype=np.float64)
    ax = np.asarray(axis_lps, dtype=np.float64)
    if p.shape != (3,) or ax.shape != (3,) or not (np.all(np.isfinite(p)) and np.all(np.isfinite(ax))):
        raise RefineError("platform/axis phai la vector 3 huu han")
    n = float(np.linalg.norm(ax))
    if n < 1e-12:
        raise RefineError("axis: vector khong")
    ax = ax / n
    d = p - np.asarray(pr.ideal_platform_lps, dtype=np.float64)
    ca = float(ax @ a_hat)
    if ca <= 1e-6:
        raise RefineError("axis: nghieng >= 90 do so voi truc phuc hinh, ngoai khong gian tim kiem")
    alpha = math.degrees(math.atan2(float(ax @ b_hat), ca))
    beta = math.degrees(math.atan2(float(ax @ m_hat), ca))
    return float(d @ a_hat), float(d @ b_hat), float(d @ m_hat), alpha, beta


# ---------------------------------------------------------------------------
# Loi tim kiem mau (generic, de test bang ham giai tich)
# ---------------------------------------------------------------------------

_EvalFn = Callable[[Tuple[float, ...]], Tuple[float, Any]]


def pattern_search_maximize(
    evaluate: _EvalFn,
    q0: Sequence[float],
    lower: Sequence[float],
    upper: Sequence[float],
    steps: Sequence[float],
    min_steps: Sequence[float],
    *,
    max_evaluations: int,
    accept: Optional[Callable[[Tuple[float, ...]], bool]] = None,
    contraction: float = 0.5,
    expansion: float = 2.0,
    improvement_tol: float = 1e-9,
    start: Optional[Tuple[float, Any]] = None,
) -> Dict[str, Any]:
    """Tim kiem mau toa do (compass) tat dinh, toi da hoa ``evaluate(q)[0]``.

    - ``evaluate`` tra ``(gia tri, payload)``; gia tri ``-inf`` = khong hop le (khong bao gio duoc nhan).
    - Diem tham do duoc chieu len hop ``[lower, upper]``; ``accept(q)`` (neu co) la rang buoc cung phu.
    - Chap nhan diem dau tien cai thien > ``improvement_tol``; that bai het cac huong => co buoc.
    - ``start=(gia tri, payload)``: gia tri da biet tai q0, khong danh gia lai (``evaluations`` khong dem q0).
    - Dung khi moi buoc < min_steps hoac het ngan sach. Khong dung RNG (loi VNS cua K15 co RNG hat giong rieng).
    """
    n = len(q0)
    if not (len(lower) == len(upper) == len(steps) == len(min_steps) == n):
        raise RefineError("pattern_search_maximize: do dai tham so khong khop")
    lo = [float(x) for x in lower]
    hi = [float(x) for x in upper]
    cap = [float(s) for s in steps]
    h = list(cap)
    mn = [float(s) for s in min_steps]
    cache: Dict[Tuple[float, ...], Tuple[float, Any]] = {}
    evals = 0

    def ev(q: Tuple[float, ...]) -> Tuple[float, Any]:
        nonlocal evals
        key = tuple(round(x, 12) for x in q)
        if key in cache:
            return cache[key]
        evals += 1
        val, payload = evaluate(q)
        if val != val:  # NaN -> khong hop le
            val = -math.inf
        cache[key] = (float(val), payload)
        return cache[key]

    cur = tuple(float(x) for x in q0)
    if start is not None:
        cache[tuple(round(x, 12) for x in cur)] = (float(start[0]), start[1])
    f_cur, p_cur = ev(cur)
    if f_cur == -math.inf:
        return {"q": cur, "value": f_cur, "payload": p_cur, "evaluations": evals,
                "termination": "start_invalid", "moves": 0}
    moves = 0
    termination = "step_below_min"
    while True:
        active = [i for i in range(n) if h[i] >= mn[i]]
        if not active:
            break
        improved = False
        for i in active:
            for sgn in (1.0, -1.0):
                if evals >= max_evaluations:
                    termination = "budget"
                    return {"q": cur, "value": f_cur, "payload": p_cur, "evaluations": evals,
                            "termination": termination, "moves": moves}
                cand = list(cur)
                cand[i] = min(hi[i], max(lo[i], cand[i] + sgn * h[i]))
                cand_t = tuple(cand)
                if cand_t == cur:
                    continue
                if accept is not None and not accept(cand_t):
                    continue
                f_new, p_new = ev(cand_t)
                if f_new > f_cur + improvement_tol:
                    cur, f_cur, p_cur = cand_t, f_new, p_new
                    moves += 1
                    h[i] = min(cap[i], h[i] * expansion)
                    improved = True
                    break
            if improved:
                break
        if not improved:
            h = [x * contraction for x in h]
    return {"q": cur, "value": f_cur, "payload": p_cur, "evaluations": evals,
            "termination": termination, "moves": moves}


# ---------------------------------------------------------------------------
# Danh gia pose qua planner (mot nguon do)
# ---------------------------------------------------------------------------

def _scenario_key(candidate_id: str) -> str:
    m = _ID_SCENARIO_RE.search(candidate_id)
    if m is None:
        raise RefineError(f"Candidate.id khong theo dinh dang planner: {candidate_id!r}")
    return m.group(1)


def slack_of_metrics(metrics: Dict[str, Any], config: RefineConfig) -> float:
    """Do du toi thieu; ``-inf`` neu bat ky so hang nao khong do duoc / co co cam (fail closed)."""
    for flag in config.forbidden_true_flags:
        v = metrics.get(flag)
        if v is not False:
            return -math.inf
    worst = math.inf
    for t in config.slack_terms:
        v = metrics.get(t.metric)
        if v is None or isinstance(v, bool) or not isinstance(v, _REAL):
            return -math.inf
        fv = float(v)
        if not math.isfinite(fv):
            return -math.inf
        worst = min(worst, fv - t.required)
    return worst


def improves_seed(metrics: Dict[str, Any], seed_metrics: Dict[str, Any], config: RefineConfig) -> bool:
    """K15 acceptance uses measured mm and collision flags, never an optimizer's score."""
    before = slack_of_metrics(seed_metrics, config)
    after = slack_of_metrics(metrics, config)
    return (math.isfinite(before) and math.isfinite(after)
            and after > before + config.improvement_tol
            and safety_guard_ok(metrics, seed_metrics, config))


def safety_guard_ok(metrics: Dict[str, Any], seed_metrics: Dict[str, Any], config: RefineConfig) -> bool:
    """Rang buoc an toan BAT BUOC (khong tat duoc), tinh theo chi so cua seed.

    - ``collision_*`` False o seed thi phai van False (True/None => loai).
    - Moi metric trong ``GUARDED_NO_WORSE`` do duoc o seed: phai do duoc va >= gia tri seed
      (tru khi co san tuyet doi ``absolute_floors`` cho metric do: khi do phai >= san).
    - Metric do duoc o seed ma thanh None / khong huu han / bool => loai.
    """
    for flag in COLLISION_FLAGS + GUARDED_OPTIONAL_FALSE:
        if flag in GUARDED_OPTIONAL_FALSE and flag in seed_metrics and seed_metrics[flag] is None:
            return False
        if seed_metrics.get(flag) is False and metrics.get(flag) is not False:
            return False
    for name in GUARDED_OPTIONAL_COUNT:
        if name in seed_metrics and seed_metrics[name] is None:
            return False
        sv = seed_metrics.get(name)
        if isinstance(sv, bool) or not isinstance(sv, (int, np.integer)):
            continue
        v = metrics.get(name)
        if isinstance(v, bool) or not isinstance(v, (int, np.integer)) or int(v) > int(sv):
            return False
    for name in GUARDED_OPTIONAL_NO_WORSE:
        # Metric K10 đã cấu hình (khóa có mặt) nhưng không đo được ở seed: không tinh chỉnh dựa trên nó (fail closed,
        # audit Codex 11/12); seed giữ UNKNOWN của nó cho cổng duyệt.
        if name in seed_metrics and seed_metrics[name] is None:
            return False
    floors = {t.metric: t.required for t in config.absolute_floors}
    guarded = GUARDED_NO_WORSE + tuple(m for m in GUARDED_OPTIONAL_NO_WORSE if m not in GUARDED_NO_WORSE)
    for name in guarded + tuple(m for m in floors if m not in guarded):
        sv = seed_metrics.get(name)
        measured_seed = sv is not None and not isinstance(sv, bool) and isinstance(sv, _REAL) \
            and math.isfinite(float(sv))
        if not measured_seed and name not in floors:
            continue
        v = metrics.get(name)
        if v is None or isinstance(v, bool) or not isinstance(v, _REAL) or not math.isfinite(float(v)):
            return False
        bound = floors[name] if name in floors else float(sv)
        if float(v) < bound - (0.0 if name in floors else 1e-9):
            return False
    return True


def _eligible_catalog_by_ref(
    planner_input: PlannerInput,
    *,
    apply_subset: bool = True,
) -> Dict[str, Any]:
    """Single source of truth for eligible catalog items via planner's kind & subset filters (P1-08)."""
    grid = planner_input.config.search_grid
    if not apply_subset and grid.catalog_subset_refs is not None:
        grid = dataclasses.replace(grid, catalog_subset_refs=None)
    try:
        items = _extract_catalog_items(planner_input.catalog, grid)
    except PlannerError as exc:
        raise RefineError(f"Catalog hop le cua planner_input khong ton tai: {exc}") from exc
    return {it.ref: it for it in items}


class _PoseEvaluator:
    """Danh gia 1 pose lien tuc bang cach goi ``plan_with_diagnostics`` voi luoi 1x1x1x1."""

    def __init__(self, planner_input: PlannerInput, catalog_ref: str, scenario_key: str,
                 config: RefineConfig, seed_metrics: Dict[str, Any]) -> None:
        self._seed_metrics = seed_metrics
        self._inp = planner_input
        self._ref = catalog_ref
        self._scenario_key = scenario_key
        self._cfg = config
        cfg = planner_input.config
        n_scen = (1 if cfg.include_non_graft_baseline else 0) + len(planner_input.graft_scenarios)
        self._max_cands = max(1, n_scen)

    def candidate_at(self, q: Tuple[float, ...]) -> Optional[Candidate]:
        da, db, dm, al, be = q
        theta, phi = tilt_to_theta_phi_deg(al, be)
        grid = SearchGridConfig(
            apical_offsets_mm=(da,),
            buccolingual_offsets_mm=(db,),
            mesiodistal_offsets_mm=(dm,),
            tilt_angles_deg=(theta,),
            tilt_azimuths_deg=(phi,) if theta > 0.0 else (),
            max_candidates=self._max_cands,
            allowed_implant_kinds=self._inp.config.search_grid.allowed_implant_kinds,
            catalog_subset_refs=(self._ref,),
        )
        new_cfg = dataclasses.replace(self._inp.config, search_grid=grid)
        new_inp = dataclasses.replace(self._inp, config=new_cfg)
        out = plan_with_diagnostics(new_inp)
        for c in out.candidates:
            if _scenario_key(c.id) == self._scenario_key:
                return c
        return None

    def __call__(self, q: Tuple[float, ...]) -> Tuple[float, Optional[Candidate]]:
        try:
            cand = self.candidate_at(q)
        except PlannerError:
            return -math.inf, None
        if cand is None:
            return -math.inf, None
        if not safety_guard_ok(cand.metrics, self._seed_metrics, self._cfg):
            return -math.inf, cand
        return slack_of_metrics(cand.metrics, self._cfg), cand


def _same_metric(a: Any, b: Any) -> bool:
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, (bool, np.bool_)) or isinstance(b, (bool, np.bool_)):
        return isinstance(a, (bool, np.bool_)) and isinstance(b, (bool, np.bool_)) and bool(a) is bool(b)
    if isinstance(a, _REAL) and isinstance(b, _REAL):
        fa, fb = float(a), float(b)
        if not (math.isfinite(fa) and math.isfinite(fb)):
            return False
        return abs(fa - fb) <= _SEED_TOL
    return a == b


def _same_pose(a: Candidate, b: Candidate) -> bool:
    pa, pb = a.plan, b.plan
    if pa.catalog_ref != pb.catalog_ref or pa.graft_type != pb.graft_type:
        return False
    d = np.asarray(pa.platform_lps, float) - np.asarray(pb.platform_lps, float)
    if float(np.linalg.norm(d)) > _DEDUP_POS_MM:
        return False
    u = np.asarray(pa.axis_lps, float)
    v = np.asarray(pb.axis_lps, float)
    u = u / np.linalg.norm(u)
    v = v / np.linalg.norm(v)
    return float(np.linalg.norm(u - v)) <= _DEDUP_AXIS + 1e-6


# ---------------------------------------------------------------------------
# API cong khai
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SeedReport:
    seed_id: str
    status: str  # improved | no_improvement | seed_unmeasurable | seed_outside_trust_region
    slack_before: Optional[float]
    slack_after: Optional[float]
    q_before: Optional[Tuple[float, ...]]
    q_after: Optional[Tuple[float, ...]]
    evaluations: int
    termination: str
    refined_id: Optional[str]
    duplicate_of: Optional[str] = None  # id refined da giu (cung pose trong dung sai)


@dataclass(frozen=True)
class RefineResult:
    refined: Tuple[Candidate, ...]
    reports: Tuple[SeedReport, ...]
    provenance: Dict[str, Any]


def select_seed_candidates(
    candidates: Sequence[Candidate], config: RefineConfig, max_seeds: int
) -> List[Candidate]:
    """Chon toi da ``max_seeds`` ung vien do du lon nhat (chi de CHIA NGAN SACH tinh chinh).

    Khong gan nhan "tot nhat", khong loc ung vien khoi ket qua planner. Seed khong do duoc bi bo.
    Thu tu tat dinh: slack giam dan, roi id.
    """
    k = _pos_int(max_seeds, "max_seeds")
    scored = []
    for c in candidates:
        if not isinstance(c, Candidate):
            raise RefineError("candidates: phan tu phai la Candidate")
        s = slack_of_metrics(c.metrics, config)
        if s != -math.inf:
            scored.append((-s, c.id, c))
    scored.sort(key=lambda t: (t[0], t[1]))
    return [t[2] for t in scored[:k]]


def refine_candidates(
    planner_input: PlannerInput,
    seeds: Sequence[Candidate],
    config: RefineConfig,
    *,
    optimizer: Optional[Callable[..., Dict[str, Any]]] = None,
    id_suffix: str = "__refined",
    algorithm_name: str = "generalized_pattern_search_compass",
    _allowed_refs_fn: Optional[Callable[[str], Sequence[str]]] = None,
) -> RefineResult:
    """Tinh chinh lien tuc tung seed; tra them ung vien da cai thien (khong thay seed).

    ``optimizer`` (K15, OPT-IN): thay lõi ``pattern_search_maximize`` bang lõi khac cung chu ky
    (``ivn.vns_refine``); mac dinh ``None`` => hanh vi K6 khong doi (bit-identical).

    Bat bien: (1) ung vien tinh chinh co chi so do boi chinh planner (parity R1); (2) chi them khi
    slack tang > improvement_tol VA khong xau di so voi seed ve an toan: collision_* khong doi
    False->True/None, moi metric mm "lon hon thi tot hon" do duoc o seed khong giam (tru khi co san
    tuyet doi ``absolute_floors``) va khong thanh None; (3) chi so khong do duoc => bi loai;
    (4) loi K6 mac dinh khong dung RNG; loi VNS (K15, opt-in) dung RNG co hat giong (`rng_seed`) nen
    ket qua van tat dinh theo seed; (5) khong xep hang/gan nhan "tot nhat".
    """
    if not isinstance(planner_input, PlannerInput):
        raise RefineError("planner_input: phai la PlannerInput")
    if not isinstance(config, RefineConfig):
        raise RefineError("config: phai la RefineConfig")
    if isinstance(seeds, (str, bytes)):
        raise RefineError("seeds: phai la sequence Candidate")
    seed_list = list(seeds)
    if not seed_list or not all(isinstance(s, Candidate) for s in seed_list):
        raise RefineError("seeds: phai khong rong va gom cac Candidate")
    if len({s.id for s in seed_list}) != len(seed_list):
        raise RefineError("seeds: id bi lap")
    if len(seed_list) * config.max_evaluations > config.max_total_evaluations:
        raise RefineError(
            f"Tong ngan sach toi da {len(seed_list) * config.max_evaluations} vuot "
            f"max_total_evaluations={config.max_total_evaluations}"
        )

    off = np.asarray(config.max_abs_offset_mm, dtype=np.float64)
    lower = (-off[0], -off[1], -off[2], -config.max_tilt_deg, -config.max_tilt_deg)
    upper = (off[0], off[1], off[2], config.max_tilt_deg, config.max_tilt_deg)
    steps = (config.initial_step_mm,) * 3 + (config.initial_step_deg,) * 2
    mins = (config.min_step_mm,) * 3 + (config.min_step_deg,) * 2

    def in_cone(q: Tuple[float, ...]) -> bool:
        theta, _ = tilt_to_theta_phi_deg(q[3], q[4])
        return theta <= config.max_tilt_deg + 1e-9

    eligible_by_ref = _eligible_catalog_by_ref(planner_input, apply_subset=True)
    kind_eligible_by_ref = _eligible_catalog_by_ref(planner_input, apply_subset=False)
    expected_opt_keys = (
        frozenset(planner_input.config.safety.enabled_metric_names())
        if planner_input.config.safety is not None
        else frozenset()
    )
    parity_keys = CANONICAL_METRIC_NAMES + tuple(sorted(expected_opt_keys))

    refined: List[Candidate] = []
    reports: List[SeedReport] = []
    existing_ids = {s.id for s in seed_list}
    total_evals = 0

    for seed in seed_list:
        ref = seed.plan.catalog_ref
        if not ref:
            raise RefineError(f"seed {seed.id}: thieu catalog_ref")
        if ref not in eligible_by_ref:
            raise RefineError(
                f"seed {seed.id}: catalog_ref {ref!r} khong thuoc tap catalog hop le "
                "(allowed_implant_kinds / catalog_subset_refs)"
            )
        if seed.plan.implant_kind != eligible_by_ref[ref].implant_kind:
            raise RefineError(
                f"seed {seed.id}: implant_kind {seed.plan.implant_kind!r} khong khop catalog "
                f"{eligible_by_ref[ref].implant_kind!r}"
            )
        scen = _scenario_key(seed.id)
        q0 = pose_from_plan(planner_input, seed.plan.platform_lps, seed.plan.axis_lps)
        inside = (
            all(abs(q0[i]) <= off[i] + 1e-9 for i in range(3))
            and abs(q0[3]) <= config.max_tilt_deg + 1e-9
            and abs(q0[4]) <= config.max_tilt_deg + 1e-9
            and in_cone(q0)
        )
        if not inside:
            reports.append(SeedReport(seed.id, "seed_outside_trust_region", None, None, q0, None, 0,
                                      "seed_outside_trust_region", None))
            continue

        # P1-06: Recompute live baseline FIRST, verify ALL canonical + enabled optional safety
        # metrics (presence & values including None/unknowns), reject stale seeds, and anchor
        # all search & final guards to the live baseline (never stale seed.metrics).
        probe_ev = _PoseEvaluator(planner_input, ref, scen, config, {})
        try:
            base_cand = probe_ev.candidate_at(q0)
        except PlannerError as exc:
            raise RefineError(f"seed {seed.id}: planner loi khi tai tao pose seed: {exc}") from exc
        total_evals += 1
        if base_cand is None:
            raise RefineError(f"seed {seed.id}: planner khong tai tao duoc ung vien tai pose seed")

        seed_opt_keys = frozenset(k for k in seed.metrics if k in OPTIONAL_SAFETY_METRIC_NAMES)
        base_opt_keys = frozenset(k for k in base_cand.metrics if k in OPTIONAL_SAFETY_METRIC_NAMES)
        if seed_opt_keys != expected_opt_keys or base_opt_keys != expected_opt_keys:
            raise RefineError(
                f"seed {seed.id}: tap chi so an toan tuy chon khong khop PlannerInput hien tai "
                f"(seed={sorted(seed_opt_keys)} vs live={sorted(base_opt_keys)}); seed da cu"
            )
        for key in parity_keys:
            if (key in seed.metrics) != (key in base_cand.metrics) or not _same_metric(
                base_cand.metrics.get(key), seed.metrics.get(key)
            ):
                raise RefineError(
                    f"seed {seed.id}: chi so {key} khong tai tao duoc "
                    f"({seed.metrics.get(key)!r} vs {base_cand.metrics.get(key)!r}); "
                    "seed khong sinh tu PlannerInput nay"
                )

        live_base_metrics = dict(base_cand.metrics)
        evaluator = _PoseEvaluator(planner_input, ref, scen, config, live_base_metrics)
        base_slack_raw = slack_of_metrics(live_base_metrics, config)
        base_val = base_slack_raw if safety_guard_ok(live_base_metrics, live_base_metrics, config) else -math.inf
        if base_val == -math.inf:
            status = "seed_unmeasurable" if base_slack_raw == -math.inf else "seed_violates_floor"
            reports.append(SeedReport(seed.id, status, None, None, q0, None, 1, status, None))
            continue

        if _allowed_refs_fn is not None:
            auth_refs_tuple = tuple(r for r in _allowed_refs_fn(ref) if r in kind_eligible_by_ref)
        else:
            auth_refs_tuple = (ref,)
        auth_refs = frozenset(auth_refs_tuple)

        search = pattern_search_maximize if optimizer is None else optimizer
        res = search(
            evaluator, q0, lower, upper, steps, mins,
            max_evaluations=config.max_evaluations - 1,
            accept=in_cone,
            contraction=config.contraction,
            expansion=config.expansion,
            improvement_tol=config.improvement_tol,
            start=(base_val, base_cand),
        )
        n_ev = int(res["evaluations"])
        total_evals += n_ev
        raw_payload = res.get("payload")
        best_cand: Optional[Candidate] = raw_payload if isinstance(raw_payload, Candidate) else None
        raw_val = res.get("value")
        claimed_val_high = (
            isinstance(raw_val, _REAL)
            and not isinstance(raw_val, (bool, np.bool_))
            and math.isfinite(float(raw_val))
            and float(raw_val) > base_val + config.improvement_tol
        )
        # A third-party optimizer may return a composite score or forged payload. Only
        # live one-pose planner geometry may change the candidate or the reported slack.
        best_slack = slack_of_metrics(best_cand.metrics, config) if best_cand is not None else -math.inf
        improved = best_slack > base_val + config.improvement_tol
        rejected = (raw_payload is not None and best_cand is None) or (not improved and claimed_val_high)
        verified_cand: Optional[Candidate] = None
        verified_slack = base_val
        verified_q: Tuple[float, ...] = q0

        if improved and best_cand is not None:
            # P1-07 + P1-08: Independently validate returned pose, authorized eligible ref,
            # scenario, and pose/payload parity, then remeasure live through the one-pose planner
            # and persist ONLY the freshly measured candidate.
            ok = False
            try:
                cand_ref = best_cand.plan.catalog_ref
                if (
                    cand_ref in auth_refs
                    and cand_ref in kind_eligible_by_ref
                    and best_cand.plan.implant_kind == kind_eligible_by_ref[cand_ref].implant_kind
                    and best_cand.plan.graft_type == base_cand.plan.graft_type
                    and _scenario_key(best_cand.id) == scen
                ):
                    qc = pose_from_plan(planner_input, best_cand.plan.platform_lps, best_cand.plan.axis_lps)
                    q_out = res.get("q")
                    q_matches = False
                    if (
                        q_out is not None
                        and not isinstance(q_out, (str, bytes))
                        and len(q_out) in (5, 6)
                        and all(
                            isinstance(x, _REAL) and not isinstance(x, (bool, np.bool_)) and math.isfinite(float(x))
                            for x in q_out
                        )
                    ):
                        q_matches = all(abs(float(q_out[i]) - qc[i]) <= 1e-4 for i in range(5))
                        if q_matches and len(q_out) == 6:
                            lvl_i = int(round(float(q_out[5])))
                            q_matches = (
                                abs(float(q_out[5]) - float(lvl_i)) <= 1e-6
                                and 0 <= lvl_i < len(auth_refs_tuple)
                                and auth_refs_tuple[lvl_i] == cand_ref
                            )
                    in_bounds = (
                        q_matches
                        and all(abs(qc[i]) <= off[i] + 1e-6 for i in range(3))
                        and abs(qc[3]) <= config.max_tilt_deg + 1e-6
                        and abs(qc[4]) <= config.max_tilt_deg + 1e-6
                        and in_cone(qc)
                    )
                    if in_bounds:
                        live_ev = _PoseEvaluator(planner_input, cand_ref, scen, config, live_base_metrics)
                        live_cand = live_ev.candidate_at(qc)
                        if live_cand is not None:
                            live_opt_keys = frozenset(
                                k for k in live_cand.metrics if k in OPTIONAL_SAFETY_METRIC_NAMES
                            )
                            payload_opt_keys = frozenset(
                                k for k in best_cand.metrics if k in OPTIONAL_SAFETY_METRIC_NAMES
                            )
                            metrics_match = (
                                math.isclose(
                                    best_cand.plan.diameter_mm, live_cand.plan.diameter_mm, rel_tol=1e-9, abs_tol=1e-9
                                )
                                and math.isclose(
                                    best_cand.plan.length_mm, live_cand.plan.length_mm, rel_tol=1e-9, abs_tol=1e-9
                                )
                                and live_opt_keys == expected_opt_keys
                                and payload_opt_keys == expected_opt_keys
                                and all(
                                    (k in best_cand.metrics) == (k in live_cand.metrics)
                                    and _same_metric(best_cand.metrics.get(k), live_cand.metrics.get(k))
                                    for k in parity_keys
                                )
                            )
                            if metrics_match and improves_seed(live_cand.metrics, live_base_metrics, config):
                                ok = True
                                verified_cand = live_cand
                                verified_slack = slack_of_metrics(live_cand.metrics, config)
                                verified_q = tuple(float(x) for x in q_out)
            except (RefineError, PlannerError, TypeError, ValueError):
                ok = False
            if not ok:
                improved, rejected = False, True

        if improved and verified_cand is not None:
            rid = f"{seed.id}{id_suffix}"
            if rid in existing_ids:
                raise RefineError(f"Trung id ung vien tinh chinh: {rid!r}")
            existing_ids.add(rid)
            dup = None
            for prev in refined:
                if _same_pose(prev, verified_cand):
                    dup = prev.id
                    break
            if dup is not None:
                reports.append(SeedReport(seed.id, "improved_duplicate", base_val, verified_slack, q0,
                                          verified_q, n_ev + 1, res["termination"], None, dup))
                continue
            refined.append(Candidate(id=rid, plan=verified_cand.plan, metrics=dict(verified_cand.metrics)))
            reports.append(SeedReport(seed.id, "improved", base_val, verified_slack, q0,
                                      verified_q, n_ev + 1, res["termination"], rid))
        else:
            reports.append(SeedReport(seed.id, "optimizer_rejected" if rejected else "no_improvement",
                                      base_val, base_val, q0, q0, n_ev + 1, res["termination"], None))

    provenance = {
        "refine_version": REFINE_VERSION,
        "algorithm": algorithm_name,
        "objective": "maximin_slack",
        "density_penalty_applied": False,
        "slack_terms": [{"metric": t.metric, "required": t.required} for t in config.slack_terms],
        "forbidden_true_flags": list(config.forbidden_true_flags),
        "absolute_floors": [{"metric": t.metric, "required": t.required} for t in config.absolute_floors],
        "mandatory_no_worse_than_seed_metrics": list(GUARDED_NO_WORSE),
        "mandatory_collision_flags": list(COLLISION_FLAGS),
        "max_abs_offset_mm": list(config.max_abs_offset_mm),
        "max_tilt_deg": config.max_tilt_deg,
        "opt_in": True,
        "deterministic": True,
        "zero_ranking_enforced": True,
        "not_a_clinical_recommendation": True,
        "total_evaluations": total_evals,
    }
    return RefineResult(refined=tuple(refined), reports=tuple(reports), provenance=provenance)


__all__ = [
    "REFINE_VERSION",
    "RefineError",
    "SlackTerm",
    "RefineConfig",
    "SeedReport",
    "RefineResult",
    "tilt_to_theta_phi_deg",
    "pose_axis",
    "pose_from_plan",
    "pattern_search_maximize",
    "slack_of_metrics",
    "improves_seed",
    "safety_guard_ok",
    "HIGHER_IS_BETTER_MM",
    "COLLISION_FLAGS",
    "GUARDED_NO_WORSE",
    "select_seed_candidates",
    "refine_candidates",
]
