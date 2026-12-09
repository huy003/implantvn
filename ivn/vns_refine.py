"""K15 - Variable Neighborhood Search (VNS) lien tuc cho tinh chinh pose implant (OPT-IN).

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

Python 3.9, chi dung numpy + thu vien chuan (``random.Random`` = Mersenne Twister, tat dinh).
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional, Sequence, Tuple

from .plan_refine import (
    RefineConfig,
    RefineError,
    RefineResult,
    _finite,
    _pos_int,
    pattern_search_maximize,
    refine_candidates,
)
from .decision.model import Candidate
from .planner import PlannerInput

VNS_VERSION = "K15-1"

_EvalFn = Callable[[Tuple[float, ...]], Tuple[float, Any]]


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


def refine_candidates_vns(
    planner_input: PlannerInput,
    seeds: Sequence[Candidate],
    config: RefineConfig,
    vns: VnsConfig,
) -> RefineResult:
    """Nhu ``plan_refine.refine_candidates`` nhung loi tim kiem la VNS (OPT-IN, K15).

    Hop tin cay, cong an toan bat buoc, parity R1, gop trung pose: dung chung voi K6 (cung ham).
    Ung vien them co id ``<seed>__vns``. Bo sinh ngau nhien tat dinh: moi seed dung
    ``vns.rng_seed`` + thu tu goi (tat dinh theo thu tu seed).
    """
    if not isinstance(vns, VnsConfig):
        raise RefineError("vns: phai la VnsConfig")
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
        "bsr_source": "BlueSkyPlan.exe!0x141477ad0 (L3 cau truc); Mladenovic-Hansen 1997",
    })
    return RefineResult(refined=res.refined, reports=res.reports, provenance=prov)


__all__ = ["VNS_VERSION", "VnsConfig", "vns_maximize", "refine_candidates_vns"]
