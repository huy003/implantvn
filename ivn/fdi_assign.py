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
    if isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, float, np.integer, np.floating)):
        raise FdiAssignError("%s must be a real number (not bool)" % name)
    try:
        v = float(x)
    except (TypeError, ValueError, OverflowError):
        raise FdiAssignError("%s overflows float64" % name) from None
    if not math.isfinite(v):
        raise FdiAssignError("%s must be finite" % name)
    return v


def _arch_index(number: int, system: str) -> int:
    if isinstance(number, (int, np.integer)) and not isinstance(number, (bool, np.bool_)):
        if system == "FDI" and number in _ARCH_FDI:
            return _ARCH_FDI.index(int(number))
        if system == "Universal" and 1 <= number <= 32:
            return int(number) - 1
    raise FdiAssignError(f"Invalid permanent tooth number in {system!r}")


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


def _coerce_class_probs(raw: object, idx: int, prob_sum_tol: float) -> np.ndarray:
    if isinstance(raw, (bool, np.bool_, str, bytes, bytearray, Mapping, set, frozenset)):
        raise FdiAssignError("instances[%d].class_probs must be a 1D sequence of 32 real values" % idx)
    if isinstance(raw, np.ndarray):
        if raw.dtype == bool or raw.dtype.kind == "b" or raw.ndim != 1 or raw.shape != (32,):
            raise FdiAssignError("instances[%d].class_probs must be 32 finite real values (not bool)" % idx)
        if raw.dtype == object:
            vals = [_fin(v, "instances[%d].class_probs[%d]" % (idx, k)) for k, v in enumerate(raw)]
            probs = np.asarray(vals, dtype=np.float64)
        elif raw.dtype.kind in "iuf":
            probs = np.asarray(raw, dtype=np.float64)
        else:
            raise FdiAssignError("instances[%d].class_probs must be 32 finite real values" % idx)
    else:
        try:
            it = iter(raw)  # type: ignore[arg-type]
        except TypeError:
            raise FdiAssignError("instances[%d].class_probs must be a 1D sequence of 32 real values" % idx) from None
        vals = []
        for k, elem in enumerate(it):
            if k >= 32:
                raise FdiAssignError("instances[%d].class_probs must have exact length 32" % idx)
            vals.append(_fin(elem, "instances[%d].class_probs[%d]" % (idx, k)))
        if len(vals) != 32:
            raise FdiAssignError("instances[%d].class_probs must have exact length 32" % idx)
        probs = np.asarray(vals, dtype=np.float64)
    if probs.shape != (32,) or not bool(np.all(np.isfinite(probs))):
        raise FdiAssignError("instances[%d].class_probs must be 32 finite values" % idx)
    if bool(np.any(probs < 0.0)) or bool(np.any(probs > 1.0)) or float(math.fsum(probs.tolist())) > 1.0 + prob_sum_tol:
        raise FdiAssignError(
            "instances[%d].class_probs must lie in [0,1] with sum <= 1 + prob_sum_tol" % idx
        )
    return probs


def _assign_impl(
    instances: Sequence[ToothInstance],
    *,
    midline_s_mm: float,
    config: FdiAssignConfig,
) -> FdiAssignResult:
    """Gan FDI toan cuc, chiu mat rang/rang thua/nhan nhieu; mo ho -> ``None``.

    Quy uoc goc phan tu theo ``ivn.pano``: ``s < midline`` = ben PHAI benh nhan
    (Q1 ham tren, Q4 ham duoi), ``s > midline`` = ben trai (Q2, Q3),
    ``s == midline`` (hoac ``|s - midline| < midline_tolerance_mm``) = ``midline_ambiguous``.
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
            probs = _coerce_class_probs(ins.class_probs, i, cfg.prob_sum_tol)
        parsed.append((s, ins.jaw, probs))

    out = {}  # index -> InstanceAssignment
    quads = {1: [], 2: [], 3: [], 4: []}
    for i, (s, jaw, probs) in enumerate(parsed):
        d = abs(s - mid)
        if not math.isfinite(d):
            raise FdiAssignError("instances[%d].s_mm distance from midline overflowed float64" % i)
        if s == mid or d <= 0.0 or d < cfg.midline_tolerance_mm:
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


# =============================================================================
# V2-101 (BSP-M5/M9): SE(3)-Invariant FDI Arch-Order Anatomical Consistency QC
# =============================================================================

import re as _arch_re
import unicodedata as _arch_unicodedata
from collections.abc import Iterable as _ArchIterable, Mapping as _ArchMapping
from dataclasses import fields as _arch_dc_fields
from typing import Any as _ArchAny, Dict as _ArchDict, List as _ArchList

_ARCH_UPPER_ORDER: Tuple[int, ...] = (
    18, 17, 16, 15, 14, 13, 12, 11,
    21, 22, 23, 24, 25, 26, 27, 28,
)
_ARCH_LOWER_ORDER: Tuple[int, ...] = (
    48, 47, 46, 45, 44, 43, 42, 41,
    31, 32, 33, 34, 35, 36, 37, 38,
)
_ARCH_UPPER_FDI = frozenset(_ARCH_UPPER_ORDER)
_ARCH_LOWER_FDI = frozenset(_ARCH_LOWER_ORDER)
_ARCH_RIGHT_QUADRANTS = frozenset((1, 4))
_ARCH_MAX_COORD_MM = 1.0e100
_ARCH_FRAME_TOL = 1e-6
_ARCH_COLINEAR_TOL = 1e-6
_ARCH_REASON_MAX_LEN = 256

_ARCH_INT_SCALAR_TYPES = frozenset(
    {
        int,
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
_ARCH_REAL_SCALAR_TYPES = frozenset(
    set(_ARCH_INT_SCALAR_TYPES)
    | {
        float,
        np.float16,
        np.float32,
        np.float64,
    }
)
_ARCH_FORBIDDEN_UNICODE_CATS = frozenset({"Cc", "Cf", "Zl", "Zp", "Cs", "Co", "Cn", "Mc", "Me"})
_ARCH_DASH_MAP = {
    cp: "-" for cp in (0x2010, 0x2011, 0x2012, 0x2013, 0x2014, 0x2015, 0x2212, 0xFE58, 0xFE63, 0xFF0D)
}
_QC_PARTICIPLE_RE = _arch_re.compile(
    r"(?<![A-Za-z0-9])(GUIDED|FIXED|CLOSED|MERGED|ALIGNED|PLANNED|PRINTED|SCANNED|TRIMMED"
    r"|FILLED|CROPPED|SHAPED|SIGNED|CHECKED|VERIFIED|APPROVED|LOCKED|SAVED|LOADED|MIXED"
    r"|TILED|FUSED|SCALED|CURVED|ANGLED|STEPPED|CAPPED|BORDERED|CEMENTED|MILLED|EXTRUDED"
    r"|REPAIRED)([1-5])(?=$|[\W_])"
)


def _qc_label_probe(text: str) -> str:
    """Split only known participle suffixes for scanning, retaining every other token."""
    return _QC_PARTICIPLE_RE.sub(r"\1_\2", text)


def _qc_has_disallowed_label_char(text: str) -> bool:
    """Check original characters before compatibility folding can hide their width."""
    return not text.isascii() and any(
        0x0250 <= ord(ch) <= 0x02AF
        or 0x1D00 <= ord(ch) <= 0x1DBF
        or "SMALL CAPITAL" in _arch_unicodedata.name(ch, "")
        or _arch_unicodedata.east_asian_width(ch) == "F"
        or _arch_unicodedata.category(ch) in {"So", "Sk"}
        for ch in text if not ch.isascii()
    )


_ARCH_MIDDOT_MAP = {cp: "." for cp in (0x00B7, 0x0387, 0x2022, 0x2027, 0x2219, 0x22C5, 0x30FB, ord("="))}
_ARCH_PHI_MARKER_RE = _arch_re.compile(
    r"(?:"
    r"patient"
    r"|b[eệ]nh[\s_.-]*nh[aâ]n"
    r"|h[oọ][\s_.-]*(?:v[aà][\s_.-]*)?t[eê]n"
    r"|ng[aà]y[\s_.-]*sinh"
    r"|birth[\s_.-]*date"
    r"|(?:mrn|dob|cccd|cmnd|s[dđ]t|ssn)(?:$|[\W_0-9])"
    r"|(?<![^\W\d_])bn(?![^\W\d_])"
    r")",
    _arch_re.IGNORECASE,
)
_ARCH_PHI_PATH_RE = _arch_re.compile(
    r"(?:"
    r"[/](?:Users|home|Volumes|var|tmp|private|mnt|media|srv|opt|etc|root)[/][^\s\"']+"
    r"|(?<!\w)[A-Za-z]:"
    r"|\\\\[A-Za-z0-9._-]+\\[^\s\"']*"
    r"|file:[/]{2,}[^\s\"']*"
    r"|[~][/\\]"
    r"|\\"
    r")",
    _arch_re.IGNORECASE,
)
_ARCH_PHI_EMAIL_RE = _arch_re.compile(
    r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]+@(?P<dom>(?:[A-Za-z0-9-]+\.)+[A-Za-z]{2,})(?![A-Za-z0-9._%+-])"
)
_ARCH_PHI_PHONE_RE = _arch_re.compile(
    r"(?<![\d.])(?:"
    r"\+[1-9]\d{7,14}"
    r"|\(\d{2,4}\)\s*[-./]?\s*\d{2,10}(?:[\s./-]+\d{2,8}){0,4}"
    r"|\d{3}[\s./-]\d{3}[\s./-]\d{4}"
    r"|0\d{1,3}(?:[\s./-]+\d{2,8}){1,4}"
    r")(?!\d)(?!\.\d)"
)
_ARCH_PHI_SSN_RE = _arch_re.compile(r"(?<![\d.])\d{3}[/\s-]\d{2}[/\s-]\d{4}(?!\d)")
_ARCH_DICOM_PS315_TOKENS = (
    "accessionnumber",
    "admissionid",
    "admittingdiagnoses",
    "requestedprocedureid",
    "requestedproceduredescription",
    "scheduledprocedurestepid",
    "performedprocedurestepid",
    "issuerofadmissionid",
    "serviceepisodeid",
    "studyid",
    "studydate",
    "studytime",
    "studyinstanceuid",
    "seriesdate",
    "seriestime",
    "seriesinstanceuid",
    "sopinstanceuid",
    "frameofreferenceuid",
    "acquisitiondate",
    "acquisitiontime",
    "contentdate",
    "contenttime",
    "institutionname",
    "institutionaddress",
    "institutionaldepartmentname",
    "referringphysician",
    "performingphysician",
    "requestingphysician",
    "physiciansofrecord",
    "nameofphysiciansreadingstudy",
    "operatorsname",
    "reviewername",
    "verifyingobserver",
    "personname",
    "stationname",
    "deviceserial",
    "medicalrecord",
    "otherpatientnames",
    "otherpatientids",
    "issuerofpatientid",
    "patientcomments",
    "patientbirthname",
    "patientmotherbirthname",
    "currentpatientlocation",
    "patientinstitutionresidence",
    "visitcomments",
    "ethnicgroup",
    "occupation",
    "militaryrank",
    "branchofservice",
)
_ARCH_DICOM_TAG_RE = _arch_re.compile(
    r"(?<![0-9a-fA-F])(?:"
    r"\(?\s*(?:0002|0008|0010|0012|0018|0020|0028|0032|0038|0040|0042|0050|0054|0070|0088|0400|3006)\s*[,:]\s*[0-9a-fA-F]{4}\s*\)?"
    r"|(?:0002|0008|0010|0012|0018|0020|0028|0032|0038|0040|0042|0050|0054|0070|0088|0400|3006)[0-9a-fA-F]{4}"
    r")(?![0-9a-fA-F])"
)
_ARCH_F06_RE = _arch_re.compile(
    r"(?:"
    r"hounsfield"
    r"|density"
    r"|mat[\s_./-]*do[\s_./-]*xuong"
    r"|(?:do|gia[\s_./-]*tri|chi[\s_./-]*so)[\s_./-]*xam"
    r"|site[\s_./-]*hu(?![a-z])|d[\s_./-]*[1-5][\s_./-]*bone"
    r"|cort|trabec|mineral|bmd"
    r"|(?<![^\W\d_])h(?:[\s_.-]+|\.\s*)?u\.?(?![^\W\d_])"
    r"|hu[\s_.-]*\d+"
    r"|\d+[\s_.-]*h(?:[\s_.-]+|\.\s*)?u\.?(?![^\W\d_])"
    r"|(?-i:(?<![a-z]))(?:hu|gv)[\s_.-]*(?:calibrated|cal|val(?:ue)?s?|units?|mean|min|max|std|med(?:ian)?|avg|raw|density|bone|scale|map|score|level|grade|index|threshold|reading)"
    r"|(?:hu|gv)[\s_.-]+(?:calibrated|cal|val(?:ue)?s?|units?|mean|min|max|std|med(?:ian)?|avg|raw|density|bone|scale|map|score|level|grade|index|threshold|reading)"
    r"|(?:hu|gv)[\s_.-]*(?:calibrated|cal|val(?:ue)?s?|units?|mean|min|max|std|med(?:ian)?|avg|raw|density|bone|scale|map|score|level|grade|index|threshold|reading)[\s_.-]*\d+"
    r"|(?<![^\W_])d[\s_./-]*[1-4](?![^\W_])"
    r"|(?<![Ii0-9])d[1-4](?![^\W_])"
    r"|misch"
    r"|lekholm"
    r"|zarb"
    r"|g[\s_.-]*v[\s_.-]*\d+"
    r"|\d+[\s_.-]*g(?:[\s_.-]+|\.\s*)?v\.?(?![^\W\d_])"
    r"|(?<![^\W\d_])g(?:[\s_.-]+|\.\s*)?v\.?(?![^\W\d_])"
    r"|gr[ae]y[\s_.-]*values?"
    r")",
    _arch_re.IGNORECASE,
)


def _arch_camel_split(text: str) -> str:
    return _arch_re.sub(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])", " ", text)


def _arch_fold_diacritics(text: str) -> str:
    from ivn.phi_f06_guard import _fold_diacritics_ascii

    return _fold_diacritics_ascii(text.translate(_ARCH_MIDDOT_MAP))


def _arch_check_clean_str(value: _ArchAny, field_name: str) -> str:
    from ivn.bone_quality import BoneQualityError, reject_quantitative_density
    from ivn.phi_f06_guard import (
        PhiF06GuardError,
        _has_forbidden_unicode,
        _has_non_latin_script_letter,
        validate_clean_identifier,
    )

    if type(value) is not str:
        raise FdiAssignError(f"{field_name}: must be exact plain str")
    if not value or not value.strip() or value != value.strip() or len(value) > _ARCH_REASON_MAX_LEN:
        raise FdiAssignError(f"{field_name}: empty, untrimmed, or exceeds max length")
    nfkc_raw = _arch_unicodedata.normalize("NFKC", value)
    if any(
        _has_forbidden_unicode(variant) or _qc_has_disallowed_label_char(variant)
        for variant in (value, nfkc_raw)
    ):
        raise FdiAssignError(f"{field_name}: forbidden control or invisible Unicode character (0 echo)")
    if _has_non_latin_script_letter(value) or _has_non_latin_script_letter(nfkc_raw):
        raise FdiAssignError(f"{field_name}: forbidden non-Latin or homoglyph character (0 echo)")
    dot_norm = value.translate(_ARCH_MIDDOT_MAP)
    try:
        probe = _qc_label_probe(dot_norm)
        validate_clean_identifier(probe, field_name=field_name, max_len=len(probe))
    except PhiF06GuardError:
        raise FdiAssignError(f"{field_name}: rejected by canonical PHI/DICOM/F06 guard (0 echo)") from None
    norm = _arch_unicodedata.normalize("NFKC", dot_norm).translate(_ARCH_DASH_MAP)
    split_norm = _arch_camel_split(norm)
    folded = _arch_fold_diacritics(norm)
    split_folded = _arch_camel_split(folded)
    alnum_folded = _arch_re.sub(r"[\s_./-]+", "", folded).lower()
    if any(tok in alnum_folded for tok in _ARCH_DICOM_PS315_TOKENS) or _ARCH_DICOM_TAG_RE.search(folded):
        raise FdiAssignError(f"{field_name}: suspected DICOM PS3.15 identifier marker detected (0 echo)")
    for cand in (norm, split_norm, folded, split_folded):
        if _ARCH_PHI_MARKER_RE.search(cand):
            raise FdiAssignError(f"{field_name}: suspected patient PHI marker detected (0 echo)")
        if _ARCH_F06_RE.search(_qc_label_probe(cand)):
            raise FdiAssignError(f"{field_name}: forbidden quantitative bone density term (F06, 0 echo)")
    for cand in (norm, split_norm, folded):
        if _ARCH_PHI_PATH_RE.search(cand):
            raise FdiAssignError(f"{field_name}: suspected file path or URI detected (0 echo)")
        for m in _ARCH_PHI_EMAIL_RE.finditer(cand):
            dom = m.group("dom")
            if _arch_re.search(r"[A-Za-z]", dom.rsplit(".", 1)[0]):
                raise FdiAssignError(f"{field_name}: suspected email address detected (0 echo)")
        for m in _ARCH_PHI_PHONE_RE.finditer(cand):
            digits = sum(ch.isdigit() for ch in m.group(0))
            if 8 <= digits <= 15:
                raise FdiAssignError(f"{field_name}: suspected phone number detected (0 echo)")
        if _ARCH_PHI_SSN_RE.search(cand):
            raise FdiAssignError(f"{field_name}: suspected SSN identifier detected (0 echo)")
        compact = _arch_re.sub(r"[_\-./():;| ]+", "", cand)
        if _arch_re.search(r"\d{9,}", compact):
            raise FdiAssignError(f"{field_name}: suspected >=9 digit identifier detected (0 echo)")
    try:
        reject_quantitative_density(value, _path=field_name)
    except BoneQualityError:
        raise FdiAssignError(f"{field_name}: forbidden quantitative bone density term (F06, 0 echo)") from None
    return value


def _arch_strict_real(
    value: _ArchAny,
    name: str,
    *,
    allow_negative: bool = True,
    allow_zero: bool = True,
) -> float:
    if isinstance(value, (bool, np.bool_)) or value is None:
        raise FdiAssignError(f"{name}: expected finite real number (not bool)")
    if isinstance(value, np.ndarray):
        if value.ndim != 0 or value.dtype == bool or value.dtype.kind == "b":
            raise FdiAssignError(f"{name}: expected scalar finite real number")
        value = value.item()
        if isinstance(value, (bool, np.bool_)):
            raise FdiAssignError(f"{name}: expected finite real number (not bool)")
    if type(value) not in _ARCH_REAL_SCALAR_TYPES:
        raise FdiAssignError(f"{name}: expected built-in int/float or standard NumPy real scalar")
    try:
        out = float(value)
    except (TypeError, ValueError, OverflowError):
        raise FdiAssignError(f"{name}: float64 overflow or invalid real number") from None
    if type(out) is not float or not math.isfinite(out) or abs(out) > _ARCH_MAX_COORD_MM:
        raise FdiAssignError(f"{name}: must be finite and within safe magnitude bound")
    if not allow_negative and (out < 0.0 or (out == 0.0 and not allow_zero)):
        raise FdiAssignError(f"{name}: out of valid domain")
    return 0.0 if out == 0.0 else out


def _arch_strict_exact_float(
    value: _ArchAny,
    name: str,
    *,
    allow_negative: bool = True,
    allow_zero: bool = True,
) -> float:
    if type(value) is not float:
        raise FdiAssignError(f"{name}: expected exact float")
    if not math.isfinite(value) or abs(value) > _ARCH_MAX_COORD_MM:
        raise FdiAssignError(f"{name}: must be finite and within safe magnitude bound")
    if not allow_negative and (value < 0.0 or (value == 0.0 and not allow_zero)):
        raise FdiAssignError(f"{name}: out of valid domain")
    return 0.0 if value == 0.0 else value


def _arch_strict_exact_int(value: _ArchAny, name: str, *, min_value: int = 0) -> int:
    if type(value) is not int:
        raise FdiAssignError(f"{name}: expected exact int")
    if value < min_value:
        raise FdiAssignError(f"{name}: integer below minimum {min_value}")
    return value


def _arch_strict_fdi(value: _ArchAny, jaw: str, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or value is None:
        raise FdiAssignError(f"{name}: FDI code must be an integer (not bool)")
    if isinstance(value, np.ndarray):
        if value.ndim != 0 or value.dtype == bool or value.dtype.kind == "b":
            raise FdiAssignError(f"{name}: FDI code must be a scalar integer")
        value = value.item()
        if isinstance(value, (bool, np.bool_)):
            raise FdiAssignError(f"{name}: FDI code must be an integer (not bool)")
    if type(value) not in _ARCH_INT_SCALAR_TYPES:
        raise FdiAssignError(f"{name}: FDI code must be exact int or standard NumPy integer (no float/EvilInt)")
    try:
        code = int(value)
    except (TypeError, ValueError, OverflowError):
        raise FdiAssignError(f"{name}: invalid integer FDI code") from None
    allowed = _ARCH_UPPER_FDI if jaw == "upper" else _ARCH_LOWER_FDI
    if code not in allowed:
        raise FdiAssignError(f"{name}: invalid ISO 3950 FDI code {code} for jaw={jaw!r}")
    return code


def _arch_strict_vec3(raw: _ArchAny, name: str) -> Tuple[float, float, float]:
    if raw is None or isinstance(raw, (bool, np.bool_, str, bytes, bytearray, _ArchMapping, set, frozenset)):
        raise FdiAssignError(f"{name}: expected 3D real coordinate sequence")
    if isinstance(raw, np.ndarray):
        if raw.dtype == bool or raw.dtype.kind == "b" or raw.ndim != 1 or raw.shape[0] != 3:
            raise FdiAssignError(f"{name}: expected 1D length-3 numeric array (not bool)")
        if raw.dtype == object:
            vals = [_arch_strict_real(v, f"{name}[{i}]") for i, v in enumerate(raw)]
        elif raw.dtype.kind in "iuf":
            vals = [_arch_strict_real(v, f"{name}[{i}]") for i, v in enumerate(raw.tolist())]
        else:
            raise FdiAssignError(f"{name}: expected real numeric array")
        return (vals[0], vals[1], vals[2])
    if not isinstance(raw, _ArchIterable):
        raise FdiAssignError(f"{name}: expected iterable of 3 real numbers")
    vals: _ArchList[float] = []
    for idx, item in enumerate(raw):
        if idx >= 3:
            raise FdiAssignError(f"{name}: expected exactly 3 real numbers")
        vals.append(_arch_strict_real(item, f"{name}[{idx}]"))
    if len(vals) != 3:
        raise FdiAssignError(f"{name}: expected exactly 3 real numbers")
    return (vals[0], vals[1], vals[2])


def _arch_normalize3(vec: Tuple[float, float, float], name: str) -> np.ndarray:
    norm = math.hypot(vec[0], vec[1], vec[2])
    if not math.isfinite(norm) or norm <= 1e-12:
        raise FdiAssignError(f"{name}: expected non-zero finite 3D vector")
    arr = np.array((vec[0] / norm, vec[1] / norm, vec[2] / norm), dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise FdiAssignError(f"{name}: non-finite normalized vector")
    return arr


def _arch_build_frame(
    occlusal_axis_lps: _ArchAny,
    anterior_dir_lps: _ArchAny,
    jaw: str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build anatomical ``SO(3)`` arch frame ``(right_hat, ant_hat, occ_hat)`` in ``CBCT_LPS``.

    Matches ``ivn.guide_pipeline.occlusal_axis(pts, jaw)`` convention: ``occ_hat`` points
    root-to-occlusal (``+Z`` superior for ``lower``, ``-Z`` inferior for ``upper``).
    Anatomical superior is ``superior_hat = occ_hat if jaw == "lower" else -occ_hat`` (``+Z``),
    ``ant_hat`` is orthogonalized patient-anterior (``-Y``), and
    ``right_hat = ant_hat x superior_hat`` points toward anatomical patient-right (``-X``)
    so ``det([right_hat | ant_hat | superior_hat]) = +1`` for both jaws under any ``SE(3)`` pose.
    """
    occ_hat = _arch_normalize3(_arch_strict_vec3(occlusal_axis_lps, "occlusal_axis_lps"), "occlusal_axis_lps")
    ant_raw = _arch_normalize3(_arch_strict_vec3(anterior_dir_lps, "anterior_dir_lps"), "anterior_dir_lps")
    dot_ao = float(ant_raw[0] * occ_hat[0] + ant_raw[1] * occ_hat[1] + ant_raw[2] * occ_hat[2])
    if not math.isfinite(dot_ao) or abs(dot_ao) >= 1.0 - _ARCH_COLINEAR_TOL:
        raise FdiAssignError("anterior_dir_lps is collinear with occlusal_axis_lps")
    ant_perp = ant_raw - dot_ao * occ_hat
    ant_norm = math.hypot(float(ant_perp[0]), float(ant_perp[1]), float(ant_perp[2]))
    if not math.isfinite(ant_norm) or ant_norm <= _ARCH_COLINEAR_TOL:
        raise FdiAssignError("anterior_dir_lps is collinear with occlusal_axis_lps")
    ant_hat = ant_perp / ant_norm
    superior_hat = occ_hat if jaw == "lower" else -occ_hat
    right_raw = np.cross(ant_hat, superior_hat)
    r_norm = math.hypot(float(right_raw[0]), float(right_raw[1]), float(right_raw[2]))
    if not math.isfinite(r_norm) or r_norm <= _ARCH_COLINEAR_TOL:
        raise FdiAssignError("Degenerate anatomical arch frame")
    right_hat = right_raw / r_norm
    return right_hat, ant_hat, occ_hat


def _arch_expected_bilateral_pairs(ordered_fdis: Tuple[int, ...], jaw: str) -> Tuple[Tuple[int, int], ...]:
    present = set(ordered_fdis)
    r_quad, l_quad = (1, 2) if jaw == "upper" else (4, 3)
    pairs: _ArchList[Tuple[int, int]] = []
    for slot in range(1, 9):
        rf, lf = r_quad * 10 + slot, l_quad * 10 + slot
        if rf in present and lf in present:
            pairs.append((rf, lf))
    return tuple(pairs)


def _arch_max_allowed_ulp_tol(midline_lps: Tuple[float, float, float]) -> float:
    """Upper bound on coordinate-scale ULP tolerance allowed for SE(3) 1000 mm consistency."""
    import sys as _sys

    max_mid = max(1.0, abs(midline_lps[0]), abs(midline_lps[1]), abs(midline_lps[2]))
    return max(1e-10, 256.0 * _sys.float_info.epsilon * max_mid)


@dataclass(frozen=True)
class ArchFdiConsistencyQC:
    """Self-verifying ``SE(3)``-invariant FDI arch-order anatomical consistency QC (``draft_ai``)."""

    jaw: str
    ordered_fdis: Tuple[int, ...]
    n_teeth: int
    n_adjacent_pairs: int
    n_bilateral_pairs: int
    midline_lps: Tuple[float, float, float]
    right_axis_lps: Tuple[float, float, float]
    anterior_axis_lps: Tuple[float, float, float]
    occlusal_axis_lps: Tuple[float, float, float]
    quadrant_side_violations: Tuple[int, ...]
    monotonic_order_violations: Tuple[Tuple[int, int], ...]
    min_adjacent_spacing_mm_measured: Optional[float]
    min_adjacent_pair_fdi: Optional[Tuple[int, int]]
    max_bilateral_asymmetry_mm_measured: Optional[float]
    max_bilateral_pair_fdi: Optional[Tuple[int, int]]
    min_adjacent_spacing_mm: float
    max_bilateral_asymmetry_mm: float
    quadrant_side_passed: bool
    monotonic_order_passed: bool
    adjacent_spacing_passed: bool
    bilateral_symmetry_passed: bool
    passed: bool
    status: str
    failure_reasons: Tuple[str, ...]
    measurement_label: str = "ESTIMATED"
    review_status: str = "draft_ai"
    requires_doctor_confirmation: bool = True
    coord_ulp_tol_mm: float = 0.0

    def __post_init__(self) -> None:
        ArchFdiConsistencyQC.validate(self)

    def validate(self) -> None:
        if type(self) is not ArchFdiConsistencyQC:
            raise FdiAssignError("ArchFdiConsistencyQC subclasses are forbidden")
        inst_dict = object.__getattribute__(self, "__dict__")
        if (
            "validate" in inst_dict
            or not all(type(k) is str for k in inst_dict)
            or set(inst_dict.keys()) != _ARCH_QC_FIELD_NAMES
        ):
            raise FdiAssignError("ArchFdiConsistencyQC has unexpected or shadowed attributes")

        if type(self.measurement_label) is not str or self.measurement_label != "ESTIMATED":
            raise FdiAssignError("measurement_label must be 'ESTIMATED'")
        if type(self.review_status) is not str or self.review_status != "draft_ai":
            raise FdiAssignError("review_status must be 'draft_ai'")
        if type(self.requires_doctor_confirmation) is not bool or self.requires_doctor_confirmation is not True:
            raise FdiAssignError("requires_doctor_confirmation must be True")

        if type(self.jaw) is not str or self.jaw not in ("upper", "lower"):
            raise FdiAssignError("jaw must be 'upper' or 'lower'")
        canon_order = _ARCH_UPPER_ORDER if self.jaw == "upper" else _ARCH_LOWER_ORDER
        canon_rank = {code: idx for idx, code in enumerate(canon_order)}

        if type(self.ordered_fdis) is not tuple or not (1 <= len(self.ordered_fdis) <= 16):
            raise FdiAssignError("ordered_fdis must be a tuple of 1..16 ISO 3950 FDI codes")
        prev_rank = -1
        for idx, code in enumerate(self.ordered_fdis):
            if type(code) is not int or code not in canon_rank:
                raise FdiAssignError(f"ordered_fdis[{idx}]: invalid FDI code for jaw={self.jaw!r}")
            rank = canon_rank[code]
            if rank <= prev_rank:
                raise FdiAssignError("ordered_fdis must be strictly sorted in canonical arch order without duplicates")
            prev_rank = rank
        fdi_set = set(self.ordered_fdis)

        n_teeth = _arch_strict_exact_int(self.n_teeth, "n_teeth", min_value=1)
        n_adj = _arch_strict_exact_int(self.n_adjacent_pairs, "n_adjacent_pairs", min_value=0)
        n_bilat = _arch_strict_exact_int(self.n_bilateral_pairs, "n_bilateral_pairs", min_value=0)
        exp_bilat_pairs = _arch_expected_bilateral_pairs(self.ordered_fdis, self.jaw)
        if n_teeth != len(self.ordered_fdis):
            raise FdiAssignError("n_teeth does not match len(ordered_fdis)")
        if n_adj != max(0, n_teeth - 1):
            raise FdiAssignError("n_adjacent_pairs does not match n_teeth - 1")
        if n_bilat != len(exp_bilat_pairs):
            raise FdiAssignError("n_bilateral_pairs does not match present contralateral pairs")

        if type(self.midline_lps) is not tuple or len(self.midline_lps) != 3:
            raise FdiAssignError("midline_lps must be a 3-tuple of finite floats")
        for i in range(3):
            _arch_strict_exact_float(self.midline_lps[i], f"midline_lps[{i}]")

        axes = []
        for ax_name in ("right_axis_lps", "anterior_axis_lps", "occlusal_axis_lps"):
            raw_ax = getattr(self, ax_name)
            if type(raw_ax) is not tuple or len(raw_ax) != 3:
                raise FdiAssignError(f"{ax_name} must be a 3-tuple of finite unit floats")
            vals = tuple(_arch_strict_exact_float(raw_ax[i], f"{ax_name}[{i}]") for i in range(3))
            nrm = math.hypot(vals[0], vals[1], vals[2])
            if not math.isfinite(nrm) or abs(nrm - 1.0) > _ARCH_FRAME_TOL:
                raise FdiAssignError(f"{ax_name} must be unit length")
            axes.append(np.array(vals, dtype=np.float64))
        r_ax, a_ax, o_ax = axes
        if (
            abs(float(np.dot(r_ax, a_ax))) > _ARCH_FRAME_TOL
            or abs(float(np.dot(r_ax, o_ax))) > _ARCH_FRAME_TOL
            or abs(float(np.dot(a_ax, o_ax))) > _ARCH_FRAME_TOL
        ):
            raise FdiAssignError("arch frame axes must be pairwise orthogonal")
        sup_ax = o_ax if self.jaw == "lower" else -o_ax
        cross_as = np.cross(a_ax, sup_ax)
        if float(np.max(np.abs(r_ax - cross_as))) > _ARCH_FRAME_TOL:
            raise FdiAssignError("right_axis_lps must equal anterior_axis_lps x superior_axis_lps (right-handed)")
        det_frame = float(np.linalg.det(np.column_stack((r_ax, a_ax, sup_ax))))
        if not math.isfinite(det_frame) or det_frame <= 0.999:
            raise FdiAssignError("arch frame must be right-handed SO(3) (det > 0.999)")

        if type(self.quadrant_side_violations) is not tuple:
            raise FdiAssignError("quadrant_side_violations must be a tuple")
        seen_side = set()
        for idx, code in enumerate(self.quadrant_side_violations):
            if type(code) is not int or code not in fdi_set or code in seen_side:
                raise FdiAssignError(f"quadrant_side_violations[{idx}]: invalid or duplicate FDI code")
            seen_side.add(code)

        if type(self.monotonic_order_violations) is not tuple:
            raise FdiAssignError("monotonic_order_violations must be a tuple")
        seen_mono = set()
        for idx, pair in enumerate(self.monotonic_order_violations):
            if type(pair) is not tuple or len(pair) != 2:
                raise FdiAssignError(f"monotonic_order_violations[{idx}]: expected 2-tuple of FDI ints")
            f1, f2 = pair
            if (
                type(f1) is not int
                or type(f2) is not int
                or f1 not in fdi_set
                or f2 not in fdi_set
                or (f1 // 10) != (f2 // 10)
                or (f1 % 10) >= (f2 % 10)
                or pair in seen_mono
            ):
                raise FdiAssignError(f"monotonic_order_violations[{idx}]: invalid same-quadrant mesial->distal pair")
            seen_mono.add(pair)

        req_space = _arch_strict_exact_float(
            self.min_adjacent_spacing_mm, "min_adjacent_spacing_mm", allow_negative=False, allow_zero=False
        )
        req_asym = _arch_strict_exact_float(
            self.max_bilateral_asymmetry_mm, "max_bilateral_asymmetry_mm", allow_negative=False, allow_zero=True
        )

        if n_adj == 0:
            if self.min_adjacent_spacing_mm_measured is not None or self.min_adjacent_pair_fdi is not None:
                raise FdiAssignError("min_adjacent_spacing_mm_measured/pair must be None when n_adjacent_pairs == 0")
            meas_space: Optional[float] = None
        else:
            meas_space = _arch_strict_exact_float(
                self.min_adjacent_spacing_mm_measured,
                "min_adjacent_spacing_mm_measured",
                allow_negative=False,
                allow_zero=True,
            )
            valid_adj_pairs = set(zip(self.ordered_fdis[:-1], self.ordered_fdis[1:]))
            if (
                type(self.min_adjacent_pair_fdi) is not tuple
                or len(self.min_adjacent_pair_fdi) != 2
                or type(self.min_adjacent_pair_fdi[0]) is not int
                or type(self.min_adjacent_pair_fdi[1]) is not int
                or self.min_adjacent_pair_fdi not in valid_adj_pairs
            ):
                raise FdiAssignError("min_adjacent_pair_fdi must be an adjacent arch-order pair in ordered_fdis")

        if n_bilat == 0:
            if self.max_bilateral_asymmetry_mm_measured is not None or self.max_bilateral_pair_fdi is not None:
                raise FdiAssignError(
                    "max_bilateral_asymmetry_mm_measured/pair must be None when n_bilateral_pairs == 0"
                )
            meas_asym: Optional[float] = None
        else:
            meas_asym = _arch_strict_exact_float(
                self.max_bilateral_asymmetry_mm_measured,
                "max_bilateral_asymmetry_mm_measured",
                allow_negative=False,
                allow_zero=True,
            )
            valid_bilat_set = set(exp_bilat_pairs)
            if (
                type(self.max_bilateral_pair_fdi) is not tuple
                or len(self.max_bilateral_pair_fdi) != 2
                or type(self.max_bilateral_pair_fdi[0]) is not int
                or type(self.max_bilateral_pair_fdi[1]) is not int
                or self.max_bilateral_pair_fdi not in valid_bilat_set
            ):
                raise FdiAssignError("max_bilateral_pair_fdi must be a matched contralateral pair in ordered_fdis")

        ulp_tol = _arch_strict_exact_float(
            self.coord_ulp_tol_mm, "coord_ulp_tol_mm", allow_negative=False, allow_zero=True
        )
        if ulp_tol > _arch_max_allowed_ulp_tol(self.midline_lps):
            raise FdiAssignError("coord_ulp_tol_mm exceeds safe coordinate-scale ULP bound")

        exp_side_ok = len(self.quadrant_side_violations) == 0
        exp_mono_ok = len(self.monotonic_order_violations) == 0
        exp_space_ok = (meas_space is None) or (math.isfinite(meas_space) and meas_space + ulp_tol >= req_space)
        exp_sym_ok = (meas_asym is None) or (math.isfinite(meas_asym) and meas_asym <= req_asym + ulp_tol)
        exp_passed = exp_side_ok and exp_mono_ok and exp_space_ok and exp_sym_ok
        exp_status = "PASS" if exp_passed else "FAIL"

        if (
            self.quadrant_side_passed is not exp_side_ok
            or self.monotonic_order_passed is not exp_mono_ok
            or self.adjacent_spacing_passed is not exp_space_ok
            or self.bilateral_symmetry_passed is not exp_sym_ok
            or self.passed is not exp_passed
            or type(self.status) is not str
            or self.status != exp_status
        ):
            raise FdiAssignError("ArchFdiConsistencyQC status/pass flags contradict measured values")

        exp_reasons_list: _ArchList[str] = []
        if not exp_side_ok:
            exp_reasons_list.append("quadrant_left_right_side_violation")
        if not exp_mono_ok:
            exp_reasons_list.append("quadrant_mesial_distal_order_violation")
        if not exp_space_ok:
            exp_reasons_list.append("adjacent_site_spacing_below_minimum")
        if not exp_sym_ok:
            exp_reasons_list.append("bilateral_mirror_asymmetry_exceeds_maximum")
        exp_reasons = tuple(exp_reasons_list)

        if type(self.failure_reasons) is not tuple:
            raise FdiAssignError("failure_reasons must be a tuple of canonical enum codes")
        for idx, reason in enumerate(self.failure_reasons):
            _arch_check_clean_str(reason, f"failure_reasons[{idx}]")
        if self.failure_reasons != exp_reasons:
            raise FdiAssignError("failure_reasons must match exact canonical codes for failed checks")


_ARCH_QC_FIELD_NAMES = frozenset(f.name for f in _arch_dc_fields(ArchFdiConsistencyQC))


def evaluate_arch_fdi_anatomical_ordering(
    fdi_positions_lps: _ArchAny,
    *,
    jaw: str,
    occlusal_axis_lps: Sequence[float],
    midline_lps: Sequence[float],
    anterior_dir_lps: Sequence[float],
    min_adjacent_spacing_mm: float,
    max_bilateral_asymmetry_mm: float,
) -> ArchFdiConsistencyQC:
    """Evaluate exact ``SE(3)``-invariant anatomical ordering & bilateral symmetry of FDI positions.

    Builds the midline-centered anatomical ``SO(3)`` arch frame ``(right_hat, ant_hat, occ_hat)``
    matching ``ivn.guide_pipeline.occlusal_axis(pts, jaw)``: ``occ_hat`` points root-to-occlusal
    (``+Z`` superior for ``lower``, ``-Z`` inferior for ``upper`` in canonical ``CBCT_LPS``),
    ``superior_hat = occ_hat if jaw == "lower" else -occ_hat``, ``ant_hat`` is orthogonalized
    patient-anterior (``-Y``), and ``right_hat = ant_hat x superior_hat`` points toward anatomical
    patient-right (``-X``) for both upper and lower arches.

    Zero hardcoded clinical thresholds: ``jaw``, ``min_adjacent_spacing_mm > 0``, and
    ``max_bilateral_asymmetry_mm >= 0`` are mandatory keyword-only parameters.
    """
    if type(jaw) is not str or jaw not in ("upper", "lower"):
        raise FdiAssignError("jaw must be exact str 'upper' or 'lower'")

    req_space = _arch_strict_real(
        min_adjacent_spacing_mm, "min_adjacent_spacing_mm", allow_negative=False, allow_zero=False
    )
    req_asym = _arch_strict_real(
        max_bilateral_asymmetry_mm, "max_bilateral_asymmetry_mm", allow_negative=False, allow_zero=True
    )
    mid = _arch_strict_vec3(midline_lps, "midline_lps")
    mid_arr = np.array(mid, dtype=np.float64)
    right_hat, ant_hat, occ_hat = _arch_build_frame(occlusal_axis_lps, anterior_dir_lps, jaw)

    if fdi_positions_lps is None or isinstance(fdi_positions_lps, (bool, np.bool_, str, bytes, bytearray, set, frozenset)):
        raise FdiAssignError("fdi_positions_lps must be a mapping or sequence of (fdi, pos_lps) pairs")

    pos_map: _ArchDict[int, Tuple[float, float, float]] = {}
    if isinstance(fdi_positions_lps, _ArchMapping):
        raw_items = fdi_positions_lps.items()
    elif isinstance(fdi_positions_lps, _ArchIterable):
        raw_items = fdi_positions_lps
    else:
        raise FdiAssignError("fdi_positions_lps must be a mapping or iterable of (fdi, pos_lps) pairs")

    for idx, entry in enumerate(raw_items):
        if idx >= 64:
            raise FdiAssignError("fdi_positions_lps exceeds maximum permanent arch size")
        if isinstance(entry, (str, bytes, bytearray, _ArchMapping)) or not isinstance(entry, _ArchIterable):
            raise FdiAssignError(f"fdi_positions_lps[{idx}]: expected (fdi, pos_lps) pair")
        pair_items = []
        for p_idx, part in enumerate(entry):
            if p_idx >= 2:
                raise FdiAssignError(f"fdi_positions_lps[{idx}]: expected exactly 2 elements (fdi, pos_lps)")
            pair_items.append(part)
        if len(pair_items) != 2:
            raise FdiAssignError(f"fdi_positions_lps[{idx}]: expected exactly 2 elements (fdi, pos_lps)")
        fdi_code = _arch_strict_fdi(pair_items[0], jaw, f"fdi_positions_lps[{idx}].fdi")
        if fdi_code in pos_map:
            raise FdiAssignError(f"duplicate FDI code {fdi_code} in fdi_positions_lps")
        pos_map[fdi_code] = _arch_strict_vec3(pair_items[1], f"fdi_positions_lps[{fdi_code}]")

    if not pos_map:
        raise FdiAssignError("fdi_positions_lps must contain at least one valid tooth position")

    canon_order = _ARCH_UPPER_ORDER if jaw == "upper" else _ARCH_LOWER_ORDER
    ordered_fdis = tuple(code for code in canon_order if code in pos_map)

    # Project every tooth into the midline-centered SE(3)-invariant (r, a, z) arch frame.
    local_coords: _ArchDict[int, Tuple[float, float, float]] = {}
    for code in ordered_fdis:
        p = np.array(pos_map[code], dtype=np.float64)
        with np.errstate(over="ignore", invalid="ignore"):
            delta = p - mid_arr
        if not np.all(np.isfinite(delta)):
            raise FdiAssignError(f"fdi_positions_lps[{code}]: coordinate delta overflow")
        r_val = float(delta[0] * right_hat[0] + delta[1] * right_hat[1] + delta[2] * right_hat[2])
        a_val = float(delta[0] * ant_hat[0] + delta[1] * ant_hat[1] + delta[2] * ant_hat[2])
        z_val = float(delta[0] * occ_hat[0] + delta[1] * occ_hat[1] + delta[2] * occ_hat[2])
        if not (math.isfinite(r_val) and math.isfinite(a_val) and math.isfinite(z_val)):
            raise FdiAssignError(f"fdi_positions_lps[{code}]: non-finite arch frame projection")
        local_coords[code] = (r_val, a_val, z_val)

    # Coordinate-scale ULP roundoff bound (handles SE(3) 1000 mm projection/subtraction roundoff).
    import sys as _sys

    max_coord = max(
        1.0,
        max(abs(c) for c in mid),
        max(abs(c) for p in pos_map.values() for c in p),
    )
    ulp_tol = min(
        float(64.0 * _sys.float_info.epsilon * max_coord),
        _arch_max_allowed_ulp_tol(mid),
    )

    # 1. Left/right quadrant sign verification relative to sagittal midline (r = 0).
    # Treat unresolved within-ULP midline projections as ambiguous/violating so SE(3) cannot flip FAIL -> PASS.
    side_violations: _ArchList[int] = []
    for code in ordered_fdis:
        quad = code // 10
        expected_sign = 1.0 if quad in _ARCH_RIGHT_QUADRANTS else -1.0
        if expected_sign * local_coords[code][0] <= ulp_tol:
            side_violations.append(code)

    # 2. Exact decoupled per-quadrant mesial-to-distal progression (slot 1 -> 8).
    # Within each quadrant independently (signed lateral r_s = expected_sign * r, anterior a = (p - mid) . ant_hat):
    # - Anterior sextant pairs (slot_j <= 3: central -> lateral -> canine) must progress strictly laterally
    #   and non-anteriorly (da <= order_eps and dr > order_eps), blocking reversed/swapped incisors & canines.
    # - Posterior pairs (slot_j >= 4: premolars & molars) must progress strictly posteriorly
    #   (da < -order_eps) OR remain flat while progressing laterally (abs(da) <= order_eps and dr > order_eps),
    #   allowing anatomically valid inward-tapering 3rd molars.
    order_eps = max(1e-6, ulp_tol)
    mono_violations: _ArchList[Tuple[int, int]] = []
    quad_pair = (1, 2) if jaw == "upper" else (4, 3)
    for quad in quad_pair:
        q_codes = [quad * 10 + slot for slot in range(1, 9) if (quad * 10 + slot) in pos_map]
        expected_sign = 1.0 if quad in _ARCH_RIGHT_QUADRANTS else -1.0
        for k in range(len(q_codes) - 1):
            c_i, c_j = q_codes[k], q_codes[k + 1]
            r_i, a_i, _ = local_coords[c_i]
            r_j, a_j, _ = local_coords[c_j]
            da = a_j - a_i
            dr = expected_sign * (r_j - r_i)
            if not (math.isfinite(da) and math.isfinite(dr)):
                raise FdiAssignError(f"arch ordering delta overflow for FDI pair ({c_i}, {c_j})")
            slot_j = c_j % 10
            if slot_j <= 3:
                pair_ok = (da <= order_eps) and (dr > order_eps)
            else:
                pair_ok = (da < -order_eps) or (abs(da) <= order_eps and dr > order_eps)
            if not pair_ok:
                mono_violations.append((c_i, c_j))

    # 3. Pairwise minimum spacing among adjacent sites in canonical arch order.
    n_adj = max(0, len(ordered_fdis) - 1)
    min_space_meas: Optional[float] = None
    min_space_pair: Optional[Tuple[int, int]] = None
    for idx in range(n_adj):
        c1, c2 = ordered_fdis[idx], ordered_fdis[idx + 1]
        p1, p2 = pos_map[c1], pos_map[c2]
        dx, dy, dz = p2[0] - p1[0], p2[1] - p1[1], p2[2] - p1[2]
        if not (math.isfinite(dx) and math.isfinite(dy) and math.isfinite(dz)):
            raise FdiAssignError("adjacent site spacing coordinate overflow")
        dist = math.hypot(dx, dy, dz)
        if not math.isfinite(dist):
            raise FdiAssignError("adjacent site spacing norm overflow")
        if min_space_meas is None or dist < min_space_meas:
            min_space_meas = float(dist)
            min_space_pair = (c1, c2)

    # 4. Bilateral contralateral mirror asymmetry: mirror (r, a, z) -> (-r, a, z).
    bilat_pairs = _arch_expected_bilateral_pairs(ordered_fdis, jaw)
    max_asym_meas: Optional[float] = None
    max_asym_pair: Optional[Tuple[int, int]] = None
    for rf, lf in bilat_pairs:
        rr, ar, zr = local_coords[rf]
        rl, al, zl = local_coords[lf]
        dr, da, dz = (-rr) - rl, ar - al, zr - zl
        if not (math.isfinite(dr) and math.isfinite(da) and math.isfinite(dz)):
            raise FdiAssignError("bilateral mirror asymmetry coordinate overflow")
        asym = math.hypot(dr, da, dz)
        if not math.isfinite(asym):
            raise FdiAssignError("bilateral mirror asymmetry norm overflow")
        if max_asym_meas is None or asym > max_asym_meas:
            max_asym_meas = float(asym)
            max_asym_pair = (rf, lf)

    side_ok = len(side_violations) == 0
    mono_ok = len(mono_violations) == 0
    space_ok = (min_space_meas is None) or (math.isfinite(min_space_meas) and min_space_meas + ulp_tol >= req_space)
    sym_ok = (max_asym_meas is None) or (math.isfinite(max_asym_meas) and max_asym_meas <= req_asym + ulp_tol)

    reasons: _ArchList[str] = []
    if not side_ok:
        reasons.append("quadrant_left_right_side_violation")
    if not mono_ok:
        reasons.append("quadrant_mesial_distal_order_violation")
    if not space_ok:
        reasons.append("adjacent_site_spacing_below_minimum")
    if not sym_ok:
        reasons.append("bilateral_mirror_asymmetry_exceeds_maximum")

    passed = side_ok and mono_ok and space_ok and sym_ok
    return ArchFdiConsistencyQC(
        jaw=jaw,
        ordered_fdis=ordered_fdis,
        n_teeth=len(ordered_fdis),
        n_adjacent_pairs=n_adj,
        n_bilateral_pairs=len(bilat_pairs),
        midline_lps=(float(mid[0]), float(mid[1]), float(mid[2])),
        right_axis_lps=(float(right_hat[0]), float(right_hat[1]), float(right_hat[2])),
        anterior_axis_lps=(float(ant_hat[0]), float(ant_hat[1]), float(ant_hat[2])),
        occlusal_axis_lps=(float(occ_hat[0]), float(occ_hat[1]), float(occ_hat[2])),
        quadrant_side_violations=tuple(side_violations),
        monotonic_order_violations=tuple(mono_violations),
        min_adjacent_spacing_mm_measured=min_space_meas,
        min_adjacent_pair_fdi=min_space_pair,
        max_bilateral_asymmetry_mm_measured=max_asym_meas,
        max_bilateral_pair_fdi=max_asym_pair,
        min_adjacent_spacing_mm=float(req_space),
        max_bilateral_asymmetry_mm=float(req_asym),
        quadrant_side_passed=side_ok,
        monotonic_order_passed=mono_ok,
        adjacent_spacing_passed=space_ok,
        bilateral_symmetry_passed=sym_ok,
        passed=passed,
        status="PASS" if passed else "FAIL",
        failure_reasons=tuple(reasons),
        coord_ulp_tol_mm=ulp_tol,
    )


__all__ = [*__all__, "ArchFdiConsistencyQC", "evaluate_arch_fdi_anatomical_ordering"]
