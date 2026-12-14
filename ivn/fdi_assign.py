"""K20: global minimum-cost FDI numbering of tooth instances (``draft_ai``).

NGHIEN CUU, KHONG DUNG DIEU TRI.  Pano goi bo gan nhan sau khi phan doan rang
khi co ``FdiAssignConfig`` duoc cap tuong minh.

Phuong phap
-----------
Moi nua cung (mot goc phan tu FDI 1..4) la mot chuoi thu tu theo khoang cach cung
``d`` tu duong giua.  Quy hoach dong min-sum toan cuc chon, cho tung instance, mot
trong ba ket cuc: nhan slot ``1..8`` (tang NGAT theo ``d``), hoac "loai" (instance
thua / thanh phan gia).  Chi phi:

* phat chuyen: ``0.5 * ((delta_d - scale*(c_t - c_s)) / sd)**2`` giua hai instance
  duoc nhan o slot ``s < t`` (``c`` = tam slot tham chieu, ``scale`` quet tren
  luoi, lay min) -> rang mat khong day cac slot lan can;
* ``missing_cost`` cho moi slot bi bo qua, ``reject_cost`` cho moi instance bi loai;
* phat phat hien (tuy chon): ``-prob_weight * log(max(p, prob_floor))`` khi co xac
  suat lop tu bo phan loai ngoai (nhan nhieu bi tu van bang hinh hoc).

Fail closed: moi nhan duoc kiem lai bang cach ep nhan khac (min-marginal); neu
chenh lech chi phi < ``min_margin`` thi tra ``fdi=None`` + co ``ambiguous``.
Khong doan.  Moi nguong la tham so BAT BUOC (``FdiAssignConfig`` khong co mac dinh).

Nguon goc: cau truc "DP chi phi toi thieu, emission = -k*log p, chuyen = -log pdf
cua do lech cap" duoc ToothSeg (Apache-2.0, commit b29d101,
``toothseg/postprocess_predictions/assign_mincost_tooth_labels.py``) dung; day la
viet lai doc lap cho slot 1..8 voi rang buoc don dieu, loai instance thua, quet
ti le va do bien (min-marginal).  Giu thong bao ban quyen goc o THIRD_PARTY.md.
Bai hoc Dental-Segment (khong co LICENSE, chi tham khao): khong lat guong trai/phai
khi huan luyen bo phan loai; module nay phan goc phan tu bang hinh hoc (duong giua),
khong dung dac trung lat guong.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping, Optional, Sequence, Tuple

import numpy as np

__all__ = [
    "FdiAssignError",
    "FdiAssignConfig",
    "ToothInstance",
    "InstanceAssignment",
    "FdiAssignResult",
    "assign_fdi_mincost",
    "FDI_ORDER",
    "ImplantLabelCandidate",
    "ImplantLabelResult",
    "assign_implant_label",
    "tooth_neighbors",
    "estimate_missing_teeth",
    "ct_gap_neighbors",
]

#: thu tu cot cua vector xac suat 32 lop (FDI), tuy chon dau vao
FDI_ORDER: Tuple[int, ...] = tuple(q * 10 + k for q in (1, 2, 3, 4) for k in range(1, 9))
_INF = float("inf")

# Universal 1..16 (upper right to left), 17..32 (lower left to right).
# FDI_ORDER above is a classifier channel order and must remain unchanged.
_ARCH_FDI = (18, 17, 16, 15, 14, 13, 12, 11, 21, 22, 23, 24, 25, 26, 27, 28,
             38, 37, 36, 35, 34, 33, 32, 31, 41, 42, 43, 44, 45, 46, 47, 48)


class FdiAssignError(ValueError):
    """Dau vao khong hop le (fail closed)."""


@dataclass(frozen=True)
class FdiAssignConfig:
    """Tat ca tham so BAT BUOC (khong mac dinh; luat cung 6)."""

    slot_centers_mm: Tuple[float, ...]  # 8 gia tri tang, tam slot 1..8 cach duong giua
    pitch_sigma_mm: float  # do lech chuan sai so tam instance (> 0)
    scale_grid: Tuple[float, ...]  # cac he so ti le cung (> 0)
    missing_cost: float  # >= 0, nats / slot bo qua
    reject_cost: float  # >= 0, nats / instance bi loai
    prob_weight: float  # >= 0, 0 = bo qua xac suat
    prob_floor: float  # (0, 1)
    min_margin: float  # >= 0, nats; < nguong -> mo ho
    prob_sum_tol: float  # >= 0, class_probs phai co tong <= 1 + tol
    midline_tolerance_mm: float  # >= 0


@dataclass(frozen=True)
class ToothInstance:
    """Mot instance rang: vi tri cung ``s_mm``, ham, (tuy chon) xac suat 32 lop."""

    s_mm: float
    jaw: str  # "upper" | "lower"
    class_probs: Optional[Sequence[float]] = None  # do dai 32, thu tu FDI_ORDER


@dataclass(frozen=True)
class InstanceAssignment:
    index: int
    fdi: Optional[int]
    quadrant: Optional[int]
    margin: float
    rejected: bool
    flags: Tuple[str, ...]


@dataclass(frozen=True)
class FdiAssignResult:
    assignments: Tuple[InstanceAssignment, ...]
    status: str  # "ok" | "ambiguous" | "empty"
    ambiguous: bool
    review_status: str = "draft_ai"

    def fdi_by_index(self) -> Mapping[int, Optional[int]]:
        return {a.index: a.fdi for a in self.assignments}


def _fin(x: object, name: str) -> float:
    if isinstance(x, bool) or not isinstance(x, (int, float, np.integer, np.floating)):
        raise FdiAssignError("%s must be a real number, got %r" % (name, x))
    v = float(x)
    if not math.isfinite(v):
        raise FdiAssignError("%s must be finite" % name)
    return v


def _arch_index(number: int, system: str) -> int:
    if isinstance(number, (int, np.integer)) and not isinstance(number, bool):
        if system == "FDI" and number in _ARCH_FDI:
            return _ARCH_FDI.index(number)
        if system == "Universal" and 1 <= number <= 32:
            return int(number) - 1
    raise FdiAssignError(f"Invalid permanent tooth number {number!r} in {system!r}")


def tooth_neighbors(number: int, *, system: str) -> Tuple[Tuple[int, ...], Tuple[int, ...]]:
    """First and second neighbors, in arch order, returned in the input system."""
    i = _arch_index(number, system)
    arch = range(1, 33) if system == "Universal" else _ARCH_FDI

    def at_gap(gap: int) -> Tuple[int, ...]:
        return tuple(arch[j] for j in (i - gap, i + gap) if j // 16 == i // 16)

    return at_gap(1), at_gap(2)


# R11 / EXE!14143d420. The table addresses are known, the jaw selector is not.
_OBSERVED_WIDTHS = {
    "A": (8.5, 6.5, 7.5, 6.6, 6.3, 9.9, 8.5, 8.5),
    "B": (5.2, 5.6, 6.6, 6.7, 6.7, 10.7, 9.0, 9.0),
}


def estimate_missing_teeth(site_fdi: int, gap_mm: float, *, width_mm: Optional[float] = None,
                           width_source: Optional[str] = None) -> dict:
    """Compare a free span (not centre spacing) with the width of one slot.

    No jaw is assigned to either observed table. Only a supplied, sourced
    width can resolve a disagreement. Two is the upper *bin*, not a diagnosis.
    """
    _arch_index(site_fdi, "FDI")
    gap = _fin(gap_mm, "gap_mm")
    if gap <= 0:
        raise FdiAssignError("gap_mm must be positive")
    result = dict(label="ESTIMATED", review_status="draft_ai", requires_doctor_confirmation=True,
                  preset_source="bsr_observed", site_fdi=int(site_fdi), gap_mm=gap, count=None,
                  warning="unverified_table_jaw", width_source=None)
    slot = int(site_fdi) % 10
    if slot < 2:
        return dict(result, warning="unsupported_slot")
    if width_mm is None:
        counts = {k: 1 if gap <= 1.4 * widths[slot - 1] else 2
                  for k, widths in _OBSERVED_WIDTHS.items()}
        return dict(result, table_counts=counts,
                    count=counts["A"] if counts["A"] == counts["B"] else None)
    width = _fin(width_mm, "width_mm")
    if width <= 0:
        raise FdiAssignError("width_mm must be positive")
    if not isinstance(width_source, str) or width_source.strip().lower() in ("", "unknown", "unverified"):
        return dict(result, warning="missing_width_source")
    return dict(result, width_mm=width, width_source=width_source.strip(),
                count=1 if gap <= 1.4 * width else 2, warning=None)


def ct_gap_neighbors(site_fdi: int, labels: Sequence[int], s_mm: Sequence[float]) -> Optional[Tuple[int, int]]:
    """Indices bracketing exactly one absent slot, in CT right-to-left order."""
    idx = _arch_index(site_fdi, "FDI")
    if len(labels) < 2 or len(labels) != len(s_mm) or site_fdi % 10 == 8:
        return None
    # Universal order runs in the opposite direction on the mandible.
    order = _ARCH_FDI[:16] if idx < 16 else _ARCH_FDI[16:][::-1]
    try:
        if any(_arch_index(label, "FDI") // 16 != idx // 16 for label in labels):
            return None
        ranks = [order.index(label) for label in labels]
        positions = [_fin(x, "s_mm") for x in s_mm]
    except FdiAssignError:
        return None
    if (site_fdi in labels
            or any(a >= b for a, b in zip(ranks, ranks[1:]))
            or any(a >= b for a, b in zip(positions, positions[1:]))):
        return None
    target = order.index(site_fdi)
    for i, (left, right) in enumerate(zip(ranks, ranks[1:])):
        if left == target - 1 and right == target + 1:
            return i, i + 1
    return None


@dataclass(frozen=True)
class ImplantLabelCandidate:
    """One numbered node and its measured distance to the implant site in CBCT_LPS."""

    number: int
    system: str
    distance_mm: float

    def __post_init__(self) -> None:
        _arch_index(self.number, self.system)
        distance = _fin(self.distance_mm, "distance_mm")
        if distance < 0:
            raise FdiAssignError("distance_mm must be non-negative")
        object.__setattr__(self, "number", int(self.number))
        object.__setattr__(self, "distance_mm", distance)


@dataclass(frozen=True)
class ImplantLabelResult:
    candidates: Tuple[ImplantLabelCandidate, ...]
    threshold_mm: float
    enabled: bool
    status: str
    fdi: Optional[int]


def assign_implant_label(
    candidates: Sequence[ImplantLabelCandidate], *, threshold_mm: float, enabled: bool
) -> ImplantLabelResult:
    """Keep all nodes, including ties and d=T. Never infer a label from an instance ID."""
    threshold = _fin(threshold_mm, "threshold_mm")
    if threshold < 0 or not isinstance(enabled, bool):
        raise FdiAssignError("Expected non-negative threshold_mm and boolean enabled")
    nodes = tuple(candidates)
    if not all(isinstance(c, ImplantLabelCandidate) for c in nodes):
        raise FdiAssignError("Expected numbered implant candidates")
    nodes = tuple(sorted(nodes, key=lambda c: (c.distance_mm, c.system, c.number)))
    hits = [c for c in nodes if c.distance_mm < threshold]
    fdi = None
    if not enabled:
        status = "disabled"
    elif not hits:
        status = "unassigned"
    elif len(hits) > 1:
        status = "ambiguous"
    else:
        status = "ok"
        fdi = _ARCH_FDI[_arch_index(hits[0].number, hits[0].system)]
    return ImplantLabelResult(nodes, threshold, enabled, status, fdi)


def _validate_config(cfg: object) -> FdiAssignConfig:
    if not isinstance(cfg, FdiAssignConfig):
        raise FdiAssignError("config must be FdiAssignConfig")
    try:
        c = [_fin(v, "slot_centers_mm") for v in cfg.slot_centers_mm]
    except TypeError as e:
        raise FdiAssignError("slot_centers_mm must be a sequence of 8 numbers") from e
    if len(c) != 8 or c[0] <= 0 or any(b <= a for a, b in zip(c, c[1:])):
        raise FdiAssignError("slot_centers_mm must be 8 strictly increasing positive values")
    if _fin(cfg.pitch_sigma_mm, "pitch_sigma_mm") <= 0:
        raise FdiAssignError("pitch_sigma_mm must be > 0")
    try:
        sg = [_fin(v, "scale_grid") for v in cfg.scale_grid]
    except TypeError as e:
        raise FdiAssignError("scale_grid must be a sequence of numbers") from e
    if not sg or any(v <= 0 for v in sg):
        raise FdiAssignError("scale_grid must be non-empty and > 0")
    for nm in ("missing_cost", "reject_cost", "prob_weight", "min_margin", "midline_tolerance_mm", "prob_sum_tol"):
        if _fin(getattr(cfg, nm), nm) < 0:
            raise FdiAssignError("%s must be >= 0" % nm)
    pf = _fin(cfg.prob_floor, "prob_floor")
    if not 0.0 < pf < 1.0:
        raise FdiAssignError("prob_floor must be in (0, 1)")
    return cfg


class _Quadrant:
    """DP tren mot nua cung: d tang dan, emit (n,8) chi phi phat hien."""

    def __init__(self, d: np.ndarray, emit: np.ndarray, cfg: FdiAssignConfig) -> None:
        self.d = d
        self.emit = emit
        self.cfg = cfg
        self.n = len(d)
        self.c = np.concatenate([[0.0], np.asarray(cfg.slot_centers_mm, dtype=np.float64)])
        sd = cfg.pitch_sigma_mm * math.sqrt(2.0)
        self.sd = sd
        s_idx = np.arange(9)[:, None]
        t_idx = np.arange(9)[None, :]
        self._valid = t_idx > s_idx
        self._skip = np.where(self._valid, (t_idx - s_idx - 1) * cfg.missing_cost, _INF)
        self._dc = self.c[None, :] - self.c[:, None]
        dpos = np.concatenate([[0.0], d])
        self._dpos = dpos
        self._cache = {}

    def _trans(self, j: int, i: int, scale: float) -> np.ndarray:
        key = (j, i, scale)
        m = self._cache.get(key)
        if m is None:
            delta = self._dpos[i] - self._dpos[j]
            z = (delta - scale * self._dc) / self.sd
            m = np.where(self._valid, 0.5 * z * z + self._skip, _INF)
            self._cache[key] = m
        return m

    def solve(self, forced: Optional[Mapping[int, int]] = None):
        """Tra ``(cost, labels)``; labels[i] in 1..8 hoac 0 = loai.  forced: i -> 0..8."""
        n = self.n
        forced = dict(forced or {})
        can_reject = [forced.get(i, 0) == 0 if i in forced else True for i in range(n)]
        # accept mask (n, 9) over slots 1..8
        acc = np.ones((n, 9), dtype=bool)
        acc[:, 0] = False
        for i, a in forced.items():
            acc[i, :] = False
            if a > 0:
                acc[i, a] = True
        best_total = _INF
        best_labels = None
        best_si = -1
        scale_costs = [_INF] * len(self.cfg.scale_grid)
        rej = self.cfg.reject_cost
        for si, scale in enumerate(self.cfg.scale_grid):
            # node 0 = virtual start (slot 0); nodes 1..n = instance i-1
            f = np.full((n + 1, 9), _INF)
            par = {}
            f[0, 0] = 0.0
            for i in range(1, n + 1):
                ii = i - 1
                em = np.concatenate([[_INF], self.emit[ii]])
                em = np.where(acc[ii], em, _INF)
                bestv = np.full(9, _INF)
                bj = np.full(9, -1, dtype=np.int64)
                bs = np.zeros(9, dtype=np.int64)
                for j in range(i - 1, -1, -1):
                    # instances j..i-2 (node index j+1..i-1) bi loai
                    if j < i - 1 and not can_reject[j]:
                        break
                    tot = f[j][:, None] + self._trans(j, i, scale) + rej * (i - j - 1)
                    sbest = np.argmin(tot, axis=0)
                    vbest = tot[sbest, np.arange(9)]
                    better = vbest < bestv
                    bestv = np.where(better, vbest, bestv)
                    bj = np.where(better, j, bj)
                    bs = np.where(better, sbest, bs)
                f[i] = bestv + em
                for t in range(9):
                    par[(i, t)] = (int(bj[t]), int(bs[t]))
            # ket thuc: instance sau nut j phai loai het
            end_best = _INF
            end_node = None
            for j in range(0, n + 1):
                if any(not can_reject[k] for k in range(j, n)):
                    continue
                for s in range(9):
                    v = f[j, s] + rej * (n - j)
                    if v < end_best:
                        end_best = v
                        end_node = (j, s)
            scale_costs[si] = end_best
            if end_node is None or end_best >= best_total:
                continue
            labels = [0] * n
            j, s = end_node
            while j > 0:
                labels[j - 1] = s
                j, s = par[(j, s)]
            best_total = end_best
            best_labels = labels
            best_si = si
        self.last_scale_index = best_si
        self.scale_costs = scale_costs
        return best_total, best_labels


def assign_fdi_mincost(
    instances: Sequence[ToothInstance],
    *,
    midline_s_mm: float,
    config: FdiAssignConfig,
) -> FdiAssignResult:
    try:
        return _assign_impl(instances, midline_s_mm=midline_s_mm, config=config)
    except FdiAssignError:
        raise
    except (ValueError, TypeError, OverflowError) as e:
        raise FdiAssignError("invalid input: %s" % e) from e


def _assign_impl(
    instances: Sequence[ToothInstance],
    *,
    midline_s_mm: float,
    config: FdiAssignConfig,
) -> FdiAssignResult:
    """Gan FDI toan cuc, chiu mat rang/rang thua/nhan nhieu; mo ho -> ``None``.

    Quy uoc goc phan tu theo ``ivn.pano``: ``s < midline`` = ben PHAI benh nhan
    (Q1 ham tren, Q4 ham duoi), ``s >= midline`` = ben trai (Q2, Q3).
    Ket qua khong phu thuoc thu tu danh sach dau vao.
    """
    cfg = _validate_config(config)
    mid = _fin(midline_s_mm, "midline_s_mm")
    if not isinstance(instances, (list, tuple)):
        raise FdiAssignError("instances must be a list/tuple")
    if len(instances) == 0:
        return FdiAssignResult((), "empty", False)
    parsed = []
    for i, ins in enumerate(instances):
        if not isinstance(ins, ToothInstance):
            raise FdiAssignError("instances[%d] must be ToothInstance" % i)
        s = _fin(ins.s_mm, "instances[%d].s_mm" % i)
        if ins.jaw not in ("upper", "lower"):
            raise FdiAssignError("instances[%d].jaw must be 'upper' or 'lower'" % i)
        probs = None
        if ins.class_probs is not None:
            probs = np.asarray(ins.class_probs, dtype=np.float64)
            if probs.shape != (32,) or not np.all(np.isfinite(probs)):
                raise FdiAssignError("instances[%d].class_probs must be 32 finite values" % i)
            if np.any(probs < 0) or np.any(probs > 1) or float(probs.sum()) > 1.0 + cfg.prob_sum_tol:
                raise FdiAssignError(
                    "instances[%d].class_probs must lie in [0,1] with sum <= 1 + prob_sum_tol" % i)
        parsed.append((s, ins.jaw, probs))

    out = {}  # index -> InstanceAssignment
    quads = {1: [], 2: [], 3: [], 4: []}
    for i, (s, jaw, probs) in enumerate(parsed):
        d = abs(s - mid)
        if d < cfg.midline_tolerance_mm:
            out[i] = InstanceAssignment(i, None, None, 0.0, False, ("midline_ambiguous",))
            continue
        right = s < mid
        q = (1 if right else 2) if jaw == "upper" else (4 if right else 3)
        quads[q].append((d, i, probs))

    any_amb = bool(out)
    for q, items in quads.items():
        if not items:
            continue
        items.sort(key=lambda t: (t[0], t[1]))
        d = np.array([t[0] for t in items], dtype=np.float64)
        emit = np.zeros((len(items), 8))
        if cfg.prob_weight > 0:
            for r, (_, _, probs) in enumerate(items):
                if probs is not None:
                    cols = [FDI_ORDER.index(q * 10 + k) for k in range(1, 9)]
                    p = np.maximum(probs[cols], cfg.prob_floor)
                    emit[r] = -cfg.prob_weight * np.log(p)
        solver = _Quadrant(d, emit, cfg)
        cost, labels = solver.solve()
        if labels is None:
            for _, i, _ in items:
                out[i] = InstanceAssignment(i, None, q, 0.0, False, ("no_feasible_assignment",))
            any_amb = True
            continue
        n_grid = len(cfg.scale_grid)
        tied = [k for k, v in enumerate(solver.scale_costs) if v <= cost + 1e-9]
        # edge = optimum only at the grid boundary (ties with an interior scale are not edge)
        if n_grid > 1 and all(k in (0, n_grid - 1) for k in tied):
            # optimal scale on grid edge: arch outside the grid -> fail closed for all
            for _, i, _ in items:
                out[i] = InstanceAssignment(i, None, q, 0.0, False, ("scale_at_grid_edge",))
            any_amb = True
            continue
        for r, (_, i, _) in enumerate(items):
            margin = _INF
            for alt in range(0, 9):
                if alt == labels[r]:
                    continue
                c2, _l = solver.solve({r: alt})
                margin = min(margin, c2 - cost)
            rejected = labels[r] == 0
            flags = []
            if margin < cfg.min_margin:
                flags.append("ambiguous")
                out[i] = InstanceAssignment(i, None, q, float(margin), False, tuple(flags))
                any_amb = True
            elif rejected:
                out[i] = InstanceAssignment(i, None, q, float(margin), True, ("rejected_extra",))
            else:
                out[i] = InstanceAssignment(i, q * 10 + labels[r], q, float(margin), False, ())
    assigns = tuple(out[i] for i in range(len(instances)))
    return FdiAssignResult(assigns, "ambiguous" if any_amb else "ok", any_amb)
