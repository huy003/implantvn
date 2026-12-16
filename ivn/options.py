"""Cầu nối trình bày phương án điều trị từ Decision Engine qua cổng duyệt ``ivn.review`` (A7-04).

Nguyên tắc cốt lõi (``PROJECT_CONTEXT.md``, ``docs/ARCHITECTURE.md``, ``AGENTS.md``):
- Không trọng số, không điểm tổng hợp, không nhãn phương án tối ưu duy nhất.
- Bảo toàn nguyên vẹn ``ordering_rule``, ``fronts``, ``pareto``, ``dominated_by``,
  ``rejected`` và ``presented`` từ ``ivn.decision.DecisionResult`` (không tự xếp hạng lại).
- Fail closed: sai lệch giữa ``candidates`` và ``DecisionResult``, kiểu không hợp lệ,
  chế độ sai, hoặc artifact chưa ``approved`` (hay bị ``superseded``) ở chế độ bệnh nhân /
  xuất báo cáo đều raise ``OptionsError``.
- Giá trị ``None`` (và ``NaN``/``±Inf`` không tính được) luôn giữ là ``None`` (JSON ``null``),
  tuyệt đối không chuyển thành ``0`` hay ``0.0``.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from decimal import Decimal, localcontext
import math
from types import MappingProxyType
from typing import Any, Sequence

import numpy as np

from ivn.decision.constraints import filter_feasible
from ivn.decision.engine import DecisionResult, decide
from ivn.decision.model import Candidate, DecisionConfig, DecisionError, ImplantPlan, Objective, _is_ai, _json_safe_value
from ivn.decision.pareto import non_dominated_sort, objective_vector
from ivn.review import ALLOWED as _REVIEW_STATES
from ivn.review import ReviewError, ReviewGraph, is_ai_actor

_SAFETY_DISTANCE_SUBSTRINGS: tuple[str, ...] = (
    "clearance",
    "min_bone_wall",
    "residual_bone_height",
    "bone_containment",
    "pair_min_surface_distance",
)
_HARD_COLLISION_SUBSTRINGS: tuple[str, ...] = (
    "collision_canal",
    "collision_ian",
    "collision_root",
    "collision_drill",
    "pair_overlap",
)
_ALL_COLLISION_SUBSTRINGS: tuple[str, ...] = ("collision", "overlap")
_VIOLATION_COUNT_SUBSTRINGS: tuple[str, ...] = ("violation_count",)
_NERVE_CLEARANCE_TOKENS: tuple[str, ...] = ("ian", "canal", "nerve", "mental")
_SINUS_LIFT_GRAFT_TYPES: frozenset[str] = frozenset({
    "sinus_lift_closed",
    "sinus_lift_crestal",
    "sinus_lift_lateral",
})
_NO_CONFIG_MIN_NERVE_CLEARANCE_MM: float = 2.0
_NON_PLAN_ANCESTOR_KINDS: frozenset[str] = frozenset({
    "intake",
    "fdi_site",
    "pano",
    "segmentation",
    "mask",
    "canal",
    "volume",
    "cbct_volume",
    "registration",
    "bite",
    "measurement",
    "clinician_form",
    "assessment",
    "prosthetic",
    "augmentation",
    "graft",
    "arch_curve",
})
_PLAN_SOURCE_TOKENS: tuple[str, ...] = ("plan", "candidate", "decision", "option")

NO_BEST_DISCLAIMER = (
    "Không có phương án tốt nhất tuyệt đối; thứ tự trình bày tạm thời không dùng trọng số."
)
VALID_MODES: tuple[str, ...] = ("clinician", "patient")
VALID_SECTIONS: tuple[str, ...] = ("pareto", "dominated", "rejected")


class OptionsError(Exception):
    """Ngoại lệ fail-closed cho trình bày phương án và cổng duyệt ``ivn.review``."""


def _is_strict_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _require_non_empty_str(value: object, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise OptionsError(f"{label} phải là chuỗi không rỗng, nhận {value!r}")
    return value


def _deep_json_safe(value: object, label: str = "dữ liệu") -> Any:
    """Chuẩn hóa đệ quy sang dữ liệu thuần JSON an toàn; ``None`` và ``NaN/±Inf`` -> ``None``."""
    if value is None:
        return None
    if isinstance(value, Mapping):
        out: dict[str, Any] = {}
        for k, v in value.items():
            if not isinstance(k, str):
                raise OptionsError(f"{label}: khóa dict phải là str, nhận {k!r}")
            out[k] = _deep_json_safe(v, f"{label}.{k}")
        return out
    if isinstance(value, (list, tuple)):
        return [_deep_json_safe(item, label) for item in value]
    converted = _json_safe_value(value)
    if converted is None:
        return None
    if isinstance(converted, bool):
        return converted
    if isinstance(converted, int):
        return converted
    if isinstance(converted, float):
        if not math.isfinite(converted):
            return None
        return 0.0 if converted == 0.0 else converted
    if isinstance(converted, str):
        return converted
    raise OptionsError(f"{label}: giá trị không tuần tự hóa được sang JSON: {value!r}")


def _freeze_json_safe(value: object, label: str = "dữ liệu") -> Any:
    """Đóng băng đệ quy ``dict`` -> ``MappingProxyType``, ``list`` -> ``tuple`` để chống đột biến sau tạo."""
    safe = _deep_json_safe(value, label)
    if isinstance(safe, dict):
        return MappingProxyType({k: _freeze_json_safe(v, f"{label}.{k}") for k, v in safe.items()})
    if isinstance(safe, list):
        return tuple(_freeze_json_safe(item, label) for item in safe)
    return safe


def _is_safety_key(key: str) -> bool:
    kl = key.lower()
    return (
        kl == "in_catalog"
        or any(sub in kl for sub in _SAFETY_DISTANCE_SUBSTRINGS)
        or any(sub in kl for sub in _ALL_COLLISION_SUBSTRINGS)
        or any(sub in kl for sub in _VIOLATION_COUNT_SUBSTRINGS)
    )


def _is_strict_finite_real(value: object) -> bool:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
        return False
    try:
        fv = float(value)
    except (OverflowError, ValueError):
        return False
    return math.isfinite(fv)


def _detect_corrupt_safety_keys(metrics: Mapping[str, Any]) -> tuple[str, ...]:
    """Ghi nhận khóa an toàn có giá trị NaN/±Inf/bool sai kiểu TRƯỚC khi _freeze_json_safe đổi thành None."""
    corrupt: list[str] = []
    if not isinstance(metrics, Mapping):
        return ()
    for k, v in metrics.items():
        if not isinstance(k, str):
            continue
        kl = k.lower()
        if any(sub in kl for sub in _SAFETY_DISTANCE_SUBSTRINGS):
            if v is not None and not _is_strict_finite_real(v):
                corrupt.append(k)
        elif any(sub in kl for sub in _ALL_COLLISION_SUBSTRINGS):
            if v is not None and not isinstance(v, (bool, np.bool_)):
                corrupt.append(k)
        elif any(sub in kl for sub in _VIOLATION_COUNT_SUBSTRINGS):
            if v is not None and (isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer))):
                corrupt.append(k)
        elif kl == "in_catalog":
            if not isinstance(v, (bool, np.bool_)):
                corrupt.append(k)
    return tuple(sorted(set(corrupt)))


def _compute_bundle_safety_context(
    items: Sequence[tuple[Mapping[str, Any], tuple[str, ...]]],
    config: DecisionConfig | None = None,
) -> tuple[set[str], bool, bool, bool]:
    """Tổng hợp khóa an toàn bắt buộc và xác định cấu trúc hàm đối diện/chưa phân đoạn trên toàn tập phương án."""
    all_safety_keys: set[str] = set()
    any_sinus_present = False
    any_canal_present = False
    any_root_present = False

    for metrics, corrupt_keys in items:
        corrupt_low = {ck.lower() for ck in corrupt_keys if isinstance(ck, str)}
        if any("sinus" in ck for ck in corrupt_low):
            any_sinus_present = True
        if any(any(tok in ck for tok in _NERVE_CLEARANCE_TOKENS) for ck in corrupt_low):
            any_canal_present = True
        if any("root" in ck for ck in corrupt_low):
            any_root_present = True
        if not isinstance(metrics, Mapping):
            continue
        for k, v in metrics.items():
            if not isinstance(k, str) or not _is_safety_key(k):
                continue
            all_safety_keys.add(k)
            kl = k.lower()
            if v is not None:
                if "sinus" in kl:
                    any_sinus_present = True
                if any(tok in kl for tok in _NERVE_CLEARANCE_TOKENS):
                    any_canal_present = True
                if "root" in kl:
                    any_root_present = True

    if isinstance(config, DecisionConfig):
        for c in config.constraints:
            ml = c.metric.lower()
            if "sinus" in ml:
                any_sinus_present = True
            if any(tok in ml for tok in _NERVE_CLEARANCE_TOKENS):
                any_canal_present = True
            if "root" in ml:
                any_root_present = True

    return (
        all_safety_keys,
        not any_sinus_present,
        not any_canal_present,
        not any_root_present,
    )


def _verify_feasible_safety_metrics(
    cid: str,
    metrics: Mapping[str, Any],
    plan: Mapping[str, Any] | None = None,
    *,
    required_safety_keys: set[str] | None = None,
    has_explicit_config: bool = False,
    config_version: str = "",
    corrupt_safety_keys: tuple[str, ...] = (),
    allow_unsegmented_sinus: bool = False,
    allow_unsegmented_canal: bool = False,
    allow_unsegmented_root: bool = False,
) -> None:
    """Fail closed trên phương án trình bày cho bệnh nhân / xuất duyệt nếu số đo an toàn thiếu, bool, NaN/Inf, âm hoặc xung đột."""
    if not isinstance(metrics, Mapping):
        raise OptionsError(f"Phương án {cid!r} có metrics không hợp lệ")

    if corrupt_safety_keys:
        raise OptionsError(
            f"Phương án {cid!r} có số đo an toàn bị hỏng/NaN/Inf trước khi chuẩn hóa: {list(corrupt_safety_keys)}"
        )

    if required_safety_keys:
        missing_keys = sorted(k for k in required_safety_keys if k not in metrics)
        if missing_keys:
            raise OptionsError(
                f"Phương án {cid!r} thiếu khóa đo an toàn bắt buộc: {missing_keys}"
            )

    if not isinstance(plan, Mapping):
        raise OptionsError(f"Phương án {cid!r} có plan không hợp lệ (cần dict/Mapping)")
    for dim_key in ("diameter_mm", "length_mm"):
        if dim_key not in plan:
            raise OptionsError(
                f"Phương án {cid!r} thiếu kích thước bắt buộc plan[{dim_key!r}]"
            )
        dv = plan[dim_key]
        if not _is_strict_finite_real(dv) or float(dv) <= 0.0:
            raise OptionsError(
                f"Phương án {cid!r} có plan[{dim_key!r}] không hợp lệ (cần số hữu hạn > 0): {dv!r}"
            )
    graft_type = ""
    if "graft_type" in plan and plan["graft_type"] is not None:
        raw_gt = plan["graft_type"]
        if not isinstance(raw_gt, str) or not raw_gt.strip():
            raise OptionsError(
                f"Phương án {cid!r} có plan['graft_type'] không hợp lệ: {raw_gt!r}"
            )
        graft_type = raw_gt

    is_sinus_lift = graft_type in _SINUS_LIFT_GRAFT_TYPES
    has_finite_canal = any(
        isinstance(k, str)
        and "clearance" in k.lower()
        and any(tok in k.lower() for tok in _NERVE_CLEARANCE_TOKENS)
        and _is_strict_finite_real(v)
        and float(v) > 0.0
        for k, v in metrics.items()
    )
    has_finite_sinus = any(
        isinstance(k, str)
        and "clearance" in k.lower()
        and "sinus" in k.lower()
        and _is_strict_finite_real(v)
        for k, v in metrics.items()
    )
    has_finite_wall = any(
        isinstance(k, str)
        and "min_bone_wall" in k.lower()
        and _is_strict_finite_real(v)
        for k, v in metrics.items()
    )
    rbh_unknown_review = "RBH-UNKNOWN" in str(config_version).upper()

    measured_safety_count = 0
    for k, v in metrics.items():
        if not isinstance(k, str):
            raise OptionsError(f"Phương án {cid!r} có khóa metrics không phải str: {k!r}")
        kl = k.lower()
        if kl == "in_catalog":
            if isinstance(v, (bool, np.bool_)):
                if not bool(v):
                    raise OptionsError(f"Phương án {cid!r} có in_catalog=False — không được duyệt/xuất")
            else:
                raise OptionsError(f"Phương án {cid!r} có in_catalog không hợp lệ: {v!r}")
            continue
        if any(sub in kl for sub in _VIOLATION_COUNT_SUBSTRINGS):
            if (
                v is None
                or isinstance(v, (bool, np.bool_))
                or not isinstance(v, (int, np.integer))
                or int(v) != 0
            ):
                raise OptionsError(
                    f"Phương án {cid!r} có {k!r}={v!r} (bắt buộc đo được và bằng 0 khi xuất duyệt)"
                )
            continue
        if any(sub in kl for sub in _ALL_COLLISION_SUBSTRINGS):
            if v is None:
                if kl == "collision_sinus" and allow_unsegmented_sinus and has_finite_canal:
                    continue
                if kl == "collision_canal" and allow_unsegmented_canal and has_finite_sinus:
                    continue
                if kl == "collision_root" and allow_unsegmented_root and (has_finite_canal or has_finite_sinus):
                    continue
                raise OptionsError(
                    f"Phương án {cid!r} có cờ va chạm {k!r}=None chưa đo được — chặn xuất"
                )
            if not isinstance(v, (bool, np.bool_)):
                raise OptionsError(f"Phương án {cid!r} có cờ va chạm {k!r} không phải bool: {v!r}")
            if bool(v):
                if "sinus" in kl and is_sinus_lift:
                    continue
                raise OptionsError(f"Phương án {cid!r} có va chạm giải phẫu {k!r}=True — chặn xuất")
            continue
        if any(sub in kl for sub in _SAFETY_DISTANCE_SUBSTRINGS):
            if v is None:
                if (
                    kl in ("clearance_sinus_mm", "clearance_sinus_effective_mm", "residual_bone_height_mm")
                    and allow_unsegmented_sinus
                    and has_finite_canal
                ):
                    continue
                if (
                    kl in ("clearance_canal_mm", "clearance_canal_effective_mm")
                    and allow_unsegmented_canal
                    and has_finite_sinus
                ):
                    continue
                if (
                    kl in ("clearance_root_mm", "clearance_root_effective_mm")
                    and allow_unsegmented_root
                    and (has_finite_canal or has_finite_sinus)
                ):
                    continue
                if kl == "residual_bone_height_mm" and rbh_unknown_review and has_finite_wall and has_finite_sinus:
                    continue
                raise OptionsError(
                    f"Phương án {cid!r} có số đo an toàn {k!r}=None (không được để trống khi xuất duyệt)"
                )
            if not _is_strict_finite_real(v):
                raise OptionsError(
                    f"Phương án {cid!r} có số đo an toàn {k!r}={v!r} không phải số thực hữu hạn (cấm bool/NaN/Inf)"
                )
            fv = float(v)
            if "sinus" in kl and "effective" in kl and is_sinus_lift:
                measured_safety_count += 1
                continue
            if fv < 0.0:
                raise OptionsError(
                    f"Phương án {cid!r} có số đo an toàn âm {k!r}={fv!r} < 0 — chặn xuất"
                )
            if "sinus" in kl and is_sinus_lift:
                measured_safety_count += 1
                continue
            if fv <= 0.0 and (
                "clearance" in kl
                or "min_bone_wall" in kl
                or "residual_bone_height" in kl
                or "bone_containment" in kl
                or "pair_min_surface_distance" in kl
            ):
                if "effective" not in kl or fv < 0.0 or any(tok in kl for tok in _NERVE_CLEARANCE_TOKENS):
                    raise OptionsError(
                        f"Phương án {cid!r} có khoảng cách/bề dày an toàn {k!r}={fv!r} <= 0 — chặn xuất"
                    )
            if (
                not has_explicit_config
                and "clearance" in kl
                and "effective" not in kl
                and any(tok in kl for tok in _NERVE_CLEARANCE_TOKENS)
                and fv < _NO_CONFIG_MIN_NERVE_CLEARANCE_MM
            ):
                raise OptionsError(
                    f"Phương án {cid!r} có {k!r}={fv!r} < {_NO_CONFIG_MIN_NERVE_CLEARANCE_MM} mm "
                    "khi không có DecisionConfig xác minh — fail closed"
                )
            measured_safety_count += 1

    if measured_safety_count == 0:
        raise OptionsError(
            f"Phương án {cid!r} không có số đo an toàn giải phẫu hữu hạn nào (thiếu hoặc toàn bộ None) — fail closed"
        )


def _extract_ordering_rule(result: DecisionResult) -> str:
    raw_rule = getattr(result, "ordering_rule", None)
    if raw_rule is None and hasattr(result, "to_dict"):
        try:
            payload = result.to_dict()
        except Exception as exc:
            raise OptionsError(f"Không đọc được DecisionResult.to_dict(): {exc}") from exc
        if isinstance(payload, dict):
            raw_rule = payload.get("ordering_rule")
    return _require_non_empty_str(raw_rule, "DecisionResult.ordering_rule")


def _get_artifact_state(review_graph: ReviewGraph, artifact_id: str) -> str:
    if not isinstance(review_graph, ReviewGraph):
        raise OptionsError("review_graph phải là ReviewGraph hợp lệ")
    aid = _require_non_empty_str(artifact_id, "artifact_id")
    if aid not in review_graph.a:
        raise OptionsError(f"Artifact {aid!r} không tồn tại trong ReviewGraph")
    state_fn = getattr(review_graph, "state", None)
    if callable(state_fn):
        state = state_fn(aid)
    else:
        state = review_graph.a[aid].state
    if not isinstance(state, str) or state not in _REVIEW_STATES:
        raise OptionsError(f"Trạng thái review không hợp lệ cho artifact {aid!r}: {state!r}")
    return state


def _is_clinician_edited(review_graph: ReviewGraph, artifact_id: str) -> bool:
    """Xác định phiên bản hiện tại của artifact có từng qua ``edited_by_clinician`` hay không."""
    if hasattr(review_graph, "is_clinician_edited"):
        try:
            return bool(review_graph.is_clinician_edited(artifact_id))
        except ReviewError as exc:
            raise OptionsError(str(exc)) from exc
    art = review_graph.a[artifact_id]
    if art.state == "edited_by_clinician":
        return True
    start_idx = 0
    version_marker = f"new version {art.version}"
    for idx in range(len(review_graph.log) - 1, -1, -1):
        ev = review_graph.log[idx]
        if ev.get("artifact") != artifact_id:
            continue
        if ev.get("from") is None:
            start_idx = idx
            break
        if ev.get("note") == version_marker and ev.get("to") in ("edited_by_clinician", "draft_ai"):
            start_idx = idx
            break
    for ev in review_graph.log[start_idx:]:
        if ev.get("artifact") == artifact_id and ev.get("to") == "edited_by_clinician":
            return True
    return False


def _verify_human_approval(review_graph: ReviewGraph, artifact_id: str) -> None:
    """Fail closed trừ khi ``can_render(artifact_id)`` là True và có bằng chứng duyệt bởi bác sĩ trong log."""
    state = _get_artifact_state(review_graph, artifact_id)
    try:
        upstream_ids = review_graph.upstream(artifact_id)
        if artifact_id in upstream_ids or any(d in review_graph.upstream(d) for d in upstream_ids):
            raise OptionsError(f"Đồ thị ReviewGraph chứa chu trình liên quan đến {artifact_id!r}")
        can_render = bool(review_graph.can_render(artifact_id))
    except KeyError as exc:
        raise OptionsError(
            f"Đồ thị ReviewGraph bị hỏng (thiếu phụ thuộc upstream của {artifact_id!r}): {exc}"
        ) from exc

    chain = upstream_ids | {artifact_id}
    raw_events = getattr(review_graph, "_events", None)
    if (
        not isinstance(review_graph.log, list)
        or not isinstance(raw_events, list)
        or not review_graph.log
        or len(raw_events) != len(review_graph.log)
    ):
        raise OptionsError(
            f"Artifact {artifact_id!r} bị từ chối: nhật ký ReviewGraph (_events/log) trống hoặc mất đồng bộ"
        )
    for aid in sorted(chain):
        art = review_graph.a[aid]
        if art.state != "approved":
            if aid == artifact_id:
                raise OptionsError(
                    f"Artifact {artifact_id!r} đang ở trạng thái {state!r}, chưa được bác sĩ duyệt (cần 'approved')"
                )
            unapproved_upstream = sorted(
                dep for dep in upstream_ids
                if review_graph.a[dep].state != "approved"
            )
            raise OptionsError(
                f"Artifact {artifact_id!r} bị chặn do upstream chưa ở trạng thái 'approved': {unapproved_upstream}"
            )
        # Bắt buộc phải có sự kiện duyệt cuối cùng hợp lệ trong ReviewGraph.log (cấm log trống, from=None, hoặc AI/agent).
        latest_ev: dict[str, Any] | None = None
        for ev in reversed(review_graph.log):
            if ev.get("artifact") == aid:
                latest_ev = ev
                break
        if latest_ev is None or latest_ev.get("to") != "approved":
            raise OptionsError(
                f"Artifact {aid!r} bị từ chối: thiếu sự kiện chuyển sang 'approved' trong nhật ký ReviewGraph"
            )
        if latest_ev.get("from") != "under_review":
            raise OptionsError(
                f"Artifact {aid!r} bị từ chối: không có bước duyệt hợp lệ từ 'under_review' "
                f"(from={latest_ev.get('from')!r}, by={latest_ev.get('by')!r})"
            )
        if _is_ai(latest_ev.get("by")) or is_ai_actor(latest_ev.get("by")):
            raise OptionsError(
                f"Artifact {aid!r} bị từ chối: tác nhân {latest_ev.get('by')!r} không phải bác sĩ duyệt hợp lệ"
            )
        if hasattr(review_graph, "has_valid_human_approval") and not review_graph.has_valid_human_approval(aid):
            raise OptionsError(
                f"Artifact {aid!r} bị từ chối: bằng chứng duyệt trong ReviewGraph không khớp phiên bản hiện tại"
            )

    if not can_render:
        raise OptionsError(
            f"Artifact {artifact_id!r} không đạt điều kiện can_render() trên ReviewGraph"
        )


def _validate_result_and_candidates(
    result: DecisionResult,
    candidates: Sequence[Candidate],
) -> tuple[dict[str, Candidate], str]:
    if not isinstance(result, DecisionResult):
        raise OptionsError("result phải là DecisionResult hợp lệ")

    _require_non_empty_str(result.config_version, "DecisionResult.config_version")
    ordering_rule = _extract_ordering_rule(result)

    if isinstance(candidates, (str, bytes, dict)) or not isinstance(candidates, Sequence):
        raise OptionsError("candidates phải là danh sách Candidate")

    cand_map: dict[str, Candidate] = {}
    for c in candidates:
        if not isinstance(c, Candidate):
            raise OptionsError(f"Mỗi phần tử trong candidates phải là Candidate, nhận {type(c).__name__}")
        if c.id in cand_map:
            raise OptionsError(f"Trùng lặp candidate_id trong candidates: {c.id!r}")
        cand_map[c.id] = c

    if not isinstance(result.fronts, list):
        raise OptionsError("DecisionResult.fronts phải là list")
    if not isinstance(result.presented, list):
        raise OptionsError("DecisionResult.presented phải là list")
    if not isinstance(result.rejected, dict):
        raise OptionsError("DecisionResult.rejected phải là dict")
    if not isinstance(result.dominated_by, dict):
        raise OptionsError("DecisionResult.dominated_by phải là dict")

    flat_fronts: list[str] = []
    seen_fronts: set[str] = set()
    for f_idx, front in enumerate(result.fronts):
        if not isinstance(front, list) or len(front) == 0:
            raise OptionsError(f"DecisionResult.fronts[{f_idx}] phải là danh sách không rỗng")
        for cid in front:
            _require_non_empty_str(cid, f"DecisionResult.fronts[{f_idx}] item")
            if cid in seen_fronts:
                raise OptionsError(f"Trùng lặp candidate_id {cid!r} trong DecisionResult.fronts")
            seen_fronts.add(cid)
            flat_fronts.append(cid)

    if result.presented != flat_fronts:
        raise OptionsError(
            "DecisionResult.presented không khớp thứ tự phẳng của DecisionResult.fronts"
        )

    rejected_ids: set[str] = set()
    for cid, reasons in result.rejected.items():
        _require_non_empty_str(cid, "DecisionResult.rejected key")
        if cid in seen_fronts:
            raise OptionsError(
                f"Candidate {cid!r} xuất hiện đồng thời trong fronts/presented và rejected"
            )
        if not isinstance(reasons, (list, tuple)) or len(reasons) == 0:
            raise OptionsError(f"Candidate bị loại {cid!r} phải có ít nhất một lý do không rỗng")
        for r in reasons:
            _require_non_empty_str(r, f"Lý do loại của {cid!r}")
        rejected_ids.add(cid)

    front_of: dict[str, int] = {}
    for f_idx, front in enumerate(result.fronts):
        for cid in front:
            front_of[cid] = f_idx

    if result.fronts:
        for cid in result.fronts[0]:
            if result.dominated_by.get(cid):
                raise OptionsError(
                    f"Phương án Pareto (Front 0) {cid!r} không được có dominated_by không rỗng"
                )
        for f_idx, front in enumerate(result.fronts[1:], start=1):
            for cid in front:
                doms = result.dominated_by.get(cid)
                if not doms:
                    raise OptionsError(
                        f"Phương án bị trội (Front {f_idx}) {cid!r} thiếu danh sách dominated_by"
                    )

    n_dominates: dict[str, int] = {cid: 0 for cid in seen_fronts}
    for dom_target, dominators in result.dominated_by.items():
        if dom_target not in seen_fronts:
            raise OptionsError(f"dominated_by chứa khóa không nằm trong presented: {dom_target!r}")
        if not isinstance(dominators, (list, tuple)):
            raise OptionsError(f"dominated_by[{dom_target!r}] phải là danh sách")
        seen_doms: set[str] = set()
        for dom_id in dominators:
            _require_non_empty_str(dom_id, f"dominated_by[{dom_target!r}] item")
            if dom_id not in seen_fronts:
                raise OptionsError(
                    f"dominated_by[{dom_target!r}] tham chiếu phương án không hợp lệ: {dom_id!r}"
                )
            if dom_id == dom_target:
                raise OptionsError(f"Phương án {dom_target!r} không thể tự trội hơn chính nó")
            if front_of[dom_id] >= front_of[dom_target]:
                raise OptionsError(
                    f"dominated_by[{dom_target!r}] chứa phương án trội {dom_id!r} không thuộc front trước "
                    f"(front {front_of[dom_id]} >= {front_of[dom_target]}) — có thể chứa chu trình trội"
                )
            if dom_id not in seen_doms:
                seen_doms.add(dom_id)
                n_dominates[dom_id] += 1

    if ordering_rule == "front_then_dominance_count_then_id":
        for f_idx, front in enumerate(result.fronts):
            expected_front = sorted(front, key=lambda cid: (-n_dominates[cid], cid))
            if front != expected_front:
                raise OptionsError(
                    f"DecisionResult.fronts[{f_idx}] vi phạm quy tắc sắp xếp tất định "
                    f"{ordering_rule!r}: nhận {front!r}, mong đợi {expected_front!r}"
                )

    result_ids = seen_fronts | rejected_ids
    cand_ids = set(cand_map.keys())
    missing = sorted(result_ids - cand_ids)
    if missing:
        raise OptionsError(f"Thiếu Candidate tương ứng cho các ID trong DecisionResult: {missing}")
    extra = sorted(cand_ids - result_ids)
    if extra:
        raise OptionsError(f"Danh sách candidates thừa ID không có trong DecisionResult: {extra}")

    # Kiểm tra chỉ số mục tiêu hữu hạn và đối chiếu lại sắp xếp Pareto với các Candidate hiện tại.
    raw_objectives = getattr(result, "objectives", None)
    if not isinstance(raw_objectives, list):
        raise OptionsError("DecisionResult.objectives phải là list")
    if seen_fronts and len(raw_objectives) == 0:
        raise OptionsError(
            "DecisionResult.objectives không được rỗng khi tồn tại phương án khả thi — không thể xác minh Pareto"
        )
    parsed_objs: list[Objective] = []
    seen_obj_metrics: set[str] = set()
    for idx, obj in enumerate(raw_objectives):
        if not isinstance(obj, Mapping):
            raise OptionsError(f"DecisionResult.objectives[{idx}] phải là dict")
        try:
            parsed = Objective(
                metric=obj.get("metric"),  # type: ignore[arg-type]
                sense=obj.get("sense"),  # type: ignore[arg-type]
                label=str(obj.get("label", "")),
            )
        except DecisionError as exc:
            raise OptionsError(f"DecisionResult.objectives[{idx}] không hợp lệ: {exc}") from exc
        if parsed.metric in seen_obj_metrics:
            raise OptionsError(
                f"DecisionResult.objectives chứa metric mục tiêu trùng lặp: {parsed.metric!r}"
            )
        seen_obj_metrics.add(parsed.metric)
        parsed_objs.append(parsed)

    if parsed_objs and seen_fronts:
        vectors: dict[str, list[float]] = {}
        for cid in flat_fronts:
            cand = cand_map[cid]
            for obj in parsed_objs:
                if obj.metric not in cand.metrics or not _is_strict_finite_real(cand.metrics[obj.metric]):
                    raise OptionsError(
                        f"Phương án khả thi {cid!r} thiếu hoặc có giá trị mục tiêu không hữu hạn "
                        f"cho {obj.metric!r}: {cand.metrics.get(obj.metric)!r}"
                    )
            try:
                vectors[cid] = objective_vector(cand, tuple(parsed_objs))
            except DecisionError as exc:
                raise OptionsError(
                    f"Không tính được vector mục tiêu cho phương án khả thi {cid!r}: {exc}"
                ) from exc

        re_fronts, re_dom = non_dominated_sort(vectors)
        re_n_dom = {cid: 0 for cid in vectors}
        for doms in re_dom.values():
            for dom_id in doms:
                re_n_dom[dom_id] += 1
        re_fronts_sorted = [sorted(f, key=lambda cid: (-re_n_dom[cid], cid)) for f in re_fronts]
        if ordering_rule == "front_then_dominance_count_then_id" and re_fronts_sorted != result.fronts:
            raise OptionsError(
                "DecisionResult.fronts không khớp kết quả sắp xếp Pareto của các Candidate hiện tại"
            )
        for cid in flat_fronts:
            if set(result.dominated_by.get(cid, ())) != set(re_dom.get(cid, ())):
                raise OptionsError(
                    f"DecisionResult.dominated_by[{cid!r}] không khớp quan hệ trội của các Candidate hiện tại"
                )

    return cand_map, ordering_rule


@dataclass(frozen=True)
class PresentedOption:
    """Một phương án trình bày (Pareto, bị trội, hoặc bị loại) đã chuẩn hóa JSON-safe."""

    candidate_id: str
    section: str
    front_index: int | None
    dominated_by: tuple[str, ...]
    rejection_reasons: tuple[str, ...]
    plan: dict[str, Any]
    metrics: dict[str, Any]
    review_status: str
    clinician_edited: bool
    corrupt_safety_keys: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _require_non_empty_str(self.candidate_id, "PresentedOption.candidate_id")
        if self.section not in VALID_SECTIONS:
            raise OptionsError(
                f"PresentedOption.section phải thuộc {VALID_SECTIONS}, nhận {self.section!r}"
            )
        if self.section == "pareto":
            if not _is_strict_int(self.front_index) or self.front_index != 0:
                raise OptionsError("PresentedOption thuộc 'pareto' phải có front_index=0")
        elif self.section == "dominated":
            if not _is_strict_int(self.front_index) or self.front_index < 1:
                raise OptionsError("PresentedOption thuộc 'dominated' phải có front_index >= 1")
        else:
            if self.front_index is not None:
                raise OptionsError("PresentedOption thuộc 'rejected' phải có front_index=None")

        if not isinstance(self.dominated_by, tuple) or any(
            not isinstance(x, str) or not x.strip() for x in self.dominated_by
        ):
            raise OptionsError("PresentedOption.dominated_by phải là tuple[str, ...] không rỗng từng phần tử")
        if self.section == "dominated" and len(self.dominated_by) == 0:
            raise OptionsError("PresentedOption thuộc 'dominated' phải có dominated_by không rỗng")
        if self.section in ("pareto", "rejected") and len(self.dominated_by) != 0:
            raise OptionsError(f"PresentedOption thuộc {self.section!r} không được có dominated_by")

        if not isinstance(self.rejection_reasons, tuple) or any(
            not isinstance(x, str) or not x.strip() for x in self.rejection_reasons
        ):
            raise OptionsError("PresentedOption.rejection_reasons phải là tuple[str, ...] không rỗng từng phần tử")
        if self.section == "rejected" and len(self.rejection_reasons) == 0:
            raise OptionsError("PresentedOption thuộc 'rejected' phải có rejection_reasons không rỗng")
        if self.section in ("pareto", "dominated") and len(self.rejection_reasons) != 0:
            raise OptionsError(f"PresentedOption thuộc {self.section!r} không được có rejection_reasons")

        if not isinstance(self.plan, Mapping):
            raise OptionsError("PresentedOption.plan phải là dict")
        if not isinstance(self.metrics, Mapping):
            raise OptionsError("PresentedOption.metrics phải là dict")
        if not isinstance(self.review_status, str) or self.review_status not in _REVIEW_STATES:
            raise OptionsError(f"PresentedOption.review_status không hợp lệ: {self.review_status!r}")
        if not isinstance(self.clinician_edited, bool):
            raise OptionsError("PresentedOption.clinician_edited phải là bool")
        if not isinstance(self.corrupt_safety_keys, tuple) or any(
            not isinstance(x, str) or not x.strip() for x in self.corrupt_safety_keys
        ):
            raise OptionsError("PresentedOption.corrupt_safety_keys phải là tuple[str, ...]")

        detected_corrupt = tuple(sorted(set(self.corrupt_safety_keys) | set(_detect_corrupt_safety_keys(self.metrics))))
        frozen_plan = _freeze_json_safe(self.plan, f"PresentedOption({self.candidate_id}).plan")
        frozen_metrics = _freeze_json_safe(self.metrics, f"PresentedOption({self.candidate_id}).metrics")
        object.__setattr__(self, "corrupt_safety_keys", detected_corrupt)
        object.__setattr__(self, "plan", frozen_plan)
        object.__setattr__(self, "metrics", frozen_metrics)

    def to_dict(self) -> dict[str, Any]:
        """Xuất dict JSON-safe (bản sao độc lập, giữ nguyên ``None``)."""
        return {
            "candidate_id": self.candidate_id,
            "section": self.section,
            "front_index": self.front_index,
            "dominated_by": list(self.dominated_by),
            "rejection_reasons": list(self.rejection_reasons),
            "plan": _deep_json_safe(self.plan, f"{self.candidate_id}.plan"),
            "metrics": _deep_json_safe(self.metrics, f"{self.candidate_id}.metrics"),
            "review_status": self.review_status,
            "clinician_edited": self.clinician_edited,
        }


@dataclass(frozen=True)
class OptionPresentationBundle:
    """Gói phương án trình bày không trọng số, bảo toàn thứ tự từ Decision Engine."""

    ordering_rule: str
    disclaimer: str
    config_version: str
    no_feasible: bool
    pareto_options: tuple[PresentedOption, ...]
    dominated_options: tuple[PresentedOption, ...]
    rejected_options: tuple[PresentedOption, ...]
    presented_order: tuple[str, ...]
    mode: str
    source_artifact_id: str | None = None
    source_artifact_version: int | None = None
    upstream_versions: tuple[tuple[str, int], ...] = ()

    def __post_init__(self) -> None:
        _require_non_empty_str(self.ordering_rule, "OptionPresentationBundle.ordering_rule")
        _require_non_empty_str(self.disclaimer, "OptionPresentationBundle.disclaimer")
        _require_non_empty_str(self.config_version, "OptionPresentationBundle.config_version")
        if not isinstance(self.no_feasible, bool):
            raise OptionsError("OptionPresentationBundle.no_feasible phải là bool")
        if self.mode not in VALID_MODES:
            raise OptionsError(
                f"OptionPresentationBundle.mode phải thuộc {VALID_MODES}, nhận {self.mode!r}"
            )

        for field_name, expected_section, group in (
            ("pareto_options", "pareto", self.pareto_options),
            ("dominated_options", "dominated", self.dominated_options),
            ("rejected_options", "rejected", self.rejected_options),
        ):
            if not isinstance(group, tuple):
                raise OptionsError(f"OptionPresentationBundle.{field_name} phải là tuple[PresentedOption, ...]")
            for opt in group:
                if not isinstance(opt, PresentedOption):
                    raise OptionsError(f"Phần tử trong {field_name} phải là PresentedOption")
                if opt.section != expected_section:
                    raise OptionsError(
                        f"Phần tử {opt.candidate_id!r} trong {field_name} có section={opt.section!r} != {expected_section!r}"
                    )

        if not isinstance(self.presented_order, tuple) or any(
            not isinstance(cid, str) or not cid.strip() for cid in self.presented_order
        ):
            raise OptionsError("OptionPresentationBundle.presented_order phải là tuple[str, ...]")

        feasible_ids = tuple(
            opt.candidate_id for opt in (self.pareto_options + self.dominated_options)
        )
        if self.presented_order != feasible_ids:
            raise OptionsError(
                "OptionPresentationBundle.presented_order phải khớp thứ tự pareto_options + dominated_options"
            )
        all_ids = [
            opt.candidate_id
            for opt in (self.pareto_options + self.dominated_options + self.rejected_options)
        ]
        if len(set(all_ids)) != len(all_ids):
            raise OptionsError("OptionPresentationBundle chứa candidate_id trùng lặp")

        if self.no_feasible != (len(feasible_ids) == 0):
            raise OptionsError("OptionPresentationBundle.no_feasible không khớp số phương án khả thi")

        prev_front = 1
        for opt in self.dominated_options:
            assert opt.front_index is not None
            if opt.front_index < prev_front:
                raise OptionsError("Thứ tự front_index trong dominated_options phải không giảm")
            prev_front = opt.front_index

        if self.mode == "patient":
            if len(self.rejected_options) != 0:
                raise OptionsError("Chế độ bệnh nhân không được chứa phương án bị loại (rejected_options)")
            for opt in self.pareto_options + self.dominated_options:
                if opt.review_status != "approved":
                    raise OptionsError(
                        f"Chế độ bệnh nhân chỉ chấp nhận phương án đã duyệt ('approved'), nhận {opt.review_status!r}"
                    )

        if self.source_artifact_id is not None:
            _require_non_empty_str(self.source_artifact_id, "OptionPresentationBundle.source_artifact_id")
            if not _is_strict_int(self.source_artifact_version) or self.source_artifact_version < 1:
                raise OptionsError(
                    "OptionPresentationBundle.source_artifact_version phải là số nguyên >= 1 khi có source_artifact_id"
                )
        elif self.source_artifact_version is not None:
            raise OptionsError(
                "OptionPresentationBundle.source_artifact_version đòi hỏi source_artifact_id"
            )
        if not isinstance(self.upstream_versions, tuple):
            raise OptionsError("OptionPresentationBundle.upstream_versions phải là tuple[(str, int), ...]")
        seen_up_uids: set[str] = set()
        for pair in self.upstream_versions:
            if (
                not isinstance(pair, tuple)
                or len(pair) != 2
                or not isinstance(pair[0], str)
                or not pair[0].strip()
                or not _is_strict_int(pair[1])
                or pair[1] < 1
            ):
                raise OptionsError(f"OptionPresentationBundle.upstream_versions phần tử không hợp lệ: {pair!r}")
            if pair[0] in seen_up_uids:
                raise OptionsError(
                    f"OptionPresentationBundle.upstream_versions chứa artifact trùng lặp: {pair[0]!r}"
                )
            seen_up_uids.add(pair[0])

    def to_dict(self) -> dict[str, Any]:
        """Xuất dict JSON-safe (``allow_nan=False``), giữ nguyên ``None``, không có khóa xếp hạng/trọng số."""
        return {
            "ordering_rule": self.ordering_rule,
            "disclaimer": self.disclaimer,
            "config_version": self.config_version,
            "no_feasible": self.no_feasible,
            "mode": self.mode,
            "presented_order": list(self.presented_order),
            "pareto_options": [opt.to_dict() for opt in self.pareto_options],
            "dominated_options": [opt.to_dict() for opt in self.dominated_options],
            "rejected_options": [opt.to_dict() for opt in self.rejected_options],
        }


def _make_presented_option(
    cand: Candidate,
    *,
    section: str,
    front_index: int | None,
    dominated_by: tuple[str, ...],
    rejection_reasons: tuple[str, ...],
    review_status: str,
    clinician_edited: bool,
) -> PresentedOption:
    cand_dict = cand.to_dict()
    raw_corrupt = _detect_corrupt_safety_keys(cand.metrics)
    return PresentedOption(
        candidate_id=cand.id,
        section=section,
        front_index=front_index,
        dominated_by=dominated_by,
        rejection_reasons=rejection_reasons,
        plan=cand_dict["plan"],
        metrics=cand_dict["metrics"],
        review_status=review_status,
        clinician_edited=clinician_edited,
        corrupt_safety_keys=raw_corrupt,
    )


def _validate_approved_option_ids(
    approved_option_ids: Sequence[str],
    feasible_ids: set[str],
    rejected_ids: set[str],
) -> set[str]:
    if isinstance(approved_option_ids, (str, bytes, dict)) or not isinstance(
        approved_option_ids, Sequence
    ):
        raise OptionsError("approved_option_ids phải là tuple/list chuỗi ID không rỗng")
    if len(approved_option_ids) == 0:
        raise OptionsError("approved_option_ids không được rỗng")

    seen: set[str] = set()
    for cid in approved_option_ids:
        _require_non_empty_str(cid, "approved_option_ids item")
        if cid in seen:
            raise OptionsError(f"Trùng lặp ID trong approved_option_ids: {cid!r}")
        if cid in rejected_ids:
            raise OptionsError(
                f"Phương án {cid!r} đã bị Decision Engine loại vì vi phạm ràng buộc cứng — không được trình bày ở chế độ bệnh nhân"
            )
        if cid not in feasible_ids:
            raise OptionsError(
                f"Phương án {cid!r} trong approved_option_ids không tồn tại trong danh sách phương án khả thi"
            )
        seen.add(cid)
    return seen


def _verify_result_matches_config(
    result: DecisionResult,
    candidates: Sequence[Candidate],
    config: DecisionConfig,
) -> None:
    if not isinstance(config, DecisionConfig):
        raise OptionsError("config phải là DecisionConfig hợp lệ")
    if config.version != result.config_version:
        raise OptionsError(
            f"DecisionConfig.version ({config.version!r}) không khớp DecisionResult.config_version ({result.config_version!r})"
        )
    try:
        redecided = decide(list(candidates), config)
    except DecisionError as exc:
        raise OptionsError(f"Không thể xác minh lại DecisionResult theo DecisionConfig: {exc}") from exc
    if (
        redecided.fronts != result.fronts
        or redecided.presented != result.presented
        or set(redecided.rejected.keys()) != set(result.rejected.keys())
        or {k: set(v) for k, v in redecided.dominated_by.items()} != {k: set(v) for k, v in result.dominated_by.items()}
        or redecided.objectives != result.objectives
    ):
        raise OptionsError(
            "DecisionResult đã lỗi thời hoặc không khớp với các Candidate hiện tại theo DecisionConfig"
        )


def build_option_presentation(
    result: DecisionResult,
    candidates: list[Candidate],
    review_graph: ReviewGraph,
    *,
    artifact_id: str = "implant_candidates",
    mode: str = "clinician",
    approved_option_ids: tuple[str, ...] | None = None,
    config: DecisionConfig | None = None,
) -> OptionPresentationBundle:
    """Dựng gói trình bày phương án từ ``DecisionResult`` + ``candidates`` qua cổng ``ReviewGraph``.

    - ``mode="clinician"``: hiển thị đủ 3 vùng (``pareto_options``, ``dominated_options``,
      ``rejected_options``) đúng nguyên thứ tự ``result.fronts`` / ``result.presented``.
    - ``mode="patient"``: fail closed (``OptionsError``) trừ khi ``review_graph.can_render(artifact_id)``
      là ``True`` (toàn chuỗi upstream đã được bác sĩ duyệt, không bị ``superseded``); ẩn hoàn toàn
      ``rejected_options`` và chỉ xuất các phương án khả thi đã duyệt (hoặc lọc theo
      ``approved_option_ids`` nhưng vẫn bảo toàn nguyên thứ tự từ engine, không xếp hạng lại).
    - Nếu cung cấp ``config`` (``DecisionConfig``): xác minh lại toàn bộ ràng buộc cứng và Pareto
      từ ``candidates`` để chặn tuyệt đối tái sử dụng ``DecisionResult`` cũ.
    """
    if mode not in VALID_MODES:
        raise OptionsError(f"mode không hợp lệ: {mode!r}; chỉ chấp nhận {VALID_MODES}")

    cand_map, ordering_rule = _validate_result_and_candidates(result, candidates)
    if config is not None:
        _verify_result_matches_config(result, candidates, config)

    review_status = _get_artifact_state(review_graph, artifact_id)
    clinician_edited = _is_clinician_edited(review_graph, artifact_id)
    source_version = review_graph.a[artifact_id].version
    try:
        upstream_versions = tuple(
            sorted((uid, review_graph.a[uid].version) for uid in review_graph.upstream(artifact_id))
        )
    except KeyError as exc:
        raise OptionsError(
            f"Đồ thị ReviewGraph bị hỏng (thiếu phụ thuộc upstream của {artifact_id!r}): {exc}"
        ) from exc

    if mode == "clinician":
        if approved_option_ids is not None:
            raise OptionsError("approved_option_ids chỉ dùng khi mode='patient'")

        pareto_opts = tuple(
            _make_presented_option(
                cand_map[cid],
                section="pareto",
                front_index=0,
                dominated_by=(),
                rejection_reasons=(),
                review_status=review_status,
                clinician_edited=clinician_edited,
            )
            for cid in (result.fronts[0] if result.fronts else [])
        )
        dominated_opts = tuple(
            _make_presented_option(
                cand_map[cid],
                section="dominated",
                front_index=front_idx,
                dominated_by=tuple(result.dominated_by[cid]),
                rejection_reasons=(),
                review_status=review_status,
                clinician_edited=clinician_edited,
            )
            for front_idx, front in enumerate(result.fronts[1:], start=1)
            for cid in front
        )
        rejected_opts = tuple(
            _make_presented_option(
                cand_map[cid],
                section="rejected",
                front_index=None,
                dominated_by=(),
                rejection_reasons=tuple(reasons),
                review_status=review_status,
                clinician_edited=clinician_edited,
            )
            for cid, reasons in result.rejected.items()
        )
        return OptionPresentationBundle(
            ordering_rule=ordering_rule,
            disclaimer=NO_BEST_DISCLAIMER,
            config_version=result.config_version,
            no_feasible=bool(result.no_feasible),
            pareto_options=pareto_opts,
            dominated_options=dominated_opts,
            rejected_options=rejected_opts,
            presented_order=tuple(result.presented),
            mode="clinician",
            source_artifact_id=artifact_id,
            source_artifact_version=source_version,
            upstream_versions=upstream_versions,
        )

    # mode == "patient": fail closed nếu artifact hoặc bất kỳ upstream nào chưa được bác sĩ duyệt
    _verify_human_approval(review_graph, artifact_id)

    if result.no_feasible:
        raise OptionsError(
            "Không có phương án khả thi nào để trình bày ở chế độ bệnh nhân (no_feasible=True)"
        )

    feasible_ids = set(result.presented)
    rejected_ids = set(result.rejected.keys())
    if approved_option_ids is not None:
        allowed_ids = _validate_approved_option_ids(
            approved_option_ids, feasible_ids, rejected_ids
        )
    else:
        allowed_ids = feasible_ids

    # Bảo vệ chống tái sử dụng DecisionResult cũ trên ứng viên bị xóa/hỏng số đo an toàn:
    # xác minh trực tiếp trên raw metrics TRƯỚC khi _deep_json_safe đổi NaN/Inf thành None.
    (
        all_safety_keys,
        allow_unseg_sinus,
        allow_unseg_canal,
        allow_unseg_root,
    ) = _compute_bundle_safety_context(
        [(c.metrics, _detect_corrupt_safety_keys(c.metrics)) for c in candidates],
        config=config,
    )
    for cid in result.presented:
        if cid in allowed_ids:
            cand = cand_map[cid]
            _verify_feasible_safety_metrics(
                cid,
                cand.metrics,
                cand.plan.to_dict(),
                required_safety_keys=all_safety_keys,
                has_explicit_config=(config is not None),
                config_version=result.config_version,
                corrupt_safety_keys=_detect_corrupt_safety_keys(cand.metrics),
                allow_unsegmented_sinus=allow_unseg_sinus,
                allow_unsegmented_canal=allow_unseg_canal,
                allow_unsegmented_root=allow_unseg_root,
            )

    pareto_opts = tuple(
        _make_presented_option(
            cand_map[cid],
            section="pareto",
            front_index=0,
            dominated_by=(),
            rejection_reasons=(),
            review_status=review_status,
            clinician_edited=clinician_edited,
        )
        for cid in result.fronts[0]
        if cid in allowed_ids
    )
    dominated_opts = tuple(
        _make_presented_option(
            cand_map[cid],
            section="dominated",
            front_index=front_idx,
            dominated_by=tuple(result.dominated_by[cid]),
            rejection_reasons=(),
            review_status=review_status,
            clinician_edited=clinician_edited,
        )
        for front_idx, front in enumerate(result.fronts[1:], start=1)
        for cid in front
        if cid in allowed_ids
    )
    presented_order = tuple(cid for cid in result.presented if cid in allowed_ids)

    return OptionPresentationBundle(
        ordering_rule=ordering_rule,
        disclaimer=NO_BEST_DISCLAIMER,
        config_version=result.config_version,
        no_feasible=False,
        pareto_options=pareto_opts,
        dominated_options=dominated_opts,
        rejected_options=(),
        presented_order=presented_order,
        mode="patient",
        source_artifact_id=artifact_id,
        source_artifact_version=source_version,
        upstream_versions=upstream_versions,
    )


def _extract_graft_volume_cm3(opt: PresentedOption) -> float | None:
    """Chuyển đổi ``plan['graft_volume_mm3']`` (mm³) sang cm³ bằng Decimal để tránh sai số làm tròn."""
    gv_mm3 = opt.plan.get("graft_volume_mm3")
    if gv_mm3 is not None:
        if isinstance(gv_mm3, bool) or not isinstance(gv_mm3, (int, float)) or not math.isfinite(gv_mm3):
            raise OptionsError(
                f"Phương án {opt.candidate_id!r} có graft_volume_mm3 không hợp lệ: {gv_mm3!r}"
            )
        if gv_mm3 < 0:
            raise OptionsError(
                f"Phương án {opt.candidate_id!r} có graft_volume_mm3 âm: {gv_mm3!r}"
            )
        if gv_mm3 == 0:
            return None
        with localcontext() as ctx:
            ctx.prec = 50
            cm3 = float(Decimal(str(gv_mm3)) / Decimal("1000"))
        if not math.isfinite(cm3) or cm3 <= 0.0:
            raise OptionsError(
                f"Phương án {opt.candidate_id!r} có graft_volume_mm3={gv_mm3!r} không thể đổi sang cm³ dương"
            )
        return cm3

    gv_cm3 = opt.metrics.get("graft_volume_cm3")
    if gv_cm3 is not None:
        if isinstance(gv_cm3, bool) or not isinstance(gv_cm3, (int, float)) or not math.isfinite(gv_cm3):
            raise OptionsError(
                f"Phương án {opt.candidate_id!r} có metrics['graft_volume_cm3'] không hợp lệ: {gv_cm3!r}"
            )
        if gv_cm3 < 0:
            raise OptionsError(
                f"Phương án {opt.candidate_id!r} có metrics['graft_volume_cm3'] âm: {gv_cm3!r}"
            )
        if gv_cm3 == 0:
            return None
        return float(gv_cm3)

    return None


def _extract_cost_items(opt: PresentedOption) -> list[str] | None:
    raw = opt.metrics.get("cost_items")
    key_name = "cost_items"
    if raw is None:
        raw = opt.metrics.get("items")
        key_name = "items"
    if raw is None:
        return None
    if isinstance(raw, (str, bytes, dict)) or not isinstance(raw, Sequence) or len(raw) == 0:
        raise OptionsError(
            f"Phương án {opt.candidate_id!r} có metrics[{key_name!r}] không phải danh sách không rỗng"
        )
    out: list[str] = []
    for item in raw:
        out.append(_require_non_empty_str(item, f"Phương án {opt.candidate_id!r} {key_name} item"))
    return out


def _extract_total_vnd(opt: PresentedOption) -> int | None:
    for key in ("total_vnd", "estimated_cost_vnd"):
        if key in opt.metrics and opt.metrics[key] is not None:
            val = opt.metrics[key]
            if not _is_strict_int(val) or val <= 0:
                raise OptionsError(
                    f"Phương án {opt.candidate_id!r} có metrics[{key!r}] không hợp lệ (cần int > 0): {val!r}"
                )
            return val
    return None


def export_approved_options_for_cost(
    bundle: OptionPresentationBundle,
    review_graph: ReviewGraph,
    *,
    artifact_id: str = "approved_plan",
    config: DecisionConfig | None = None,
) -> list[dict[str, Any]]:
    """Xuất danh sách phương án sạch sẵn sàng cho ``ivn.cost`` / báo cáo sau khi ``ivn.review`` xác thực duyệt.

    Fail closed (``OptionsError``) nếu ``review_graph.can_render(artifact_id)`` là ``False``,
    nếu ``bundle`` thuộc phiên bản artifact cũ hơn đồ thị hiện tại, nếu số đo an toàn thiếu/không hợp lệ,
    hoặc nếu ``bundle`` không có phương án khả thi nào. Luôn bỏ qua ``rejected_options`` và giữ
    nguyên thứ tự ``bundle.presented_order`` (không trọng số, không gắn nhãn phương án tốt nhất).
    """
    if not isinstance(bundle, OptionPresentationBundle):
        raise OptionsError("bundle phải là OptionPresentationBundle hợp lệ")

    _verify_human_approval(review_graph, artifact_id)

    feasible_options = bundle.pareto_options + bundle.dominated_options
    if bundle.no_feasible or not feasible_options:
        raise OptionsError(
            "Không có phương án khả thi nào trong bundle để xuất cho chi phí/báo cáo"
        )
    for opt in feasible_options:
        if opt.review_status in ("rejected", "superseded"):
            raise OptionsError(
                f"Không thể xuất phương án {opt.candidate_id!r} mang trạng thái nguồn {opt.review_status!r}"
            )

    # Ràng buộc phiên bản artifact bắt buộc: gói không gắn nguồn (source_artifact_id=None), gắn vào tổ tiên không phải
    # artifact phương án/kế hoạch trực tiếp, thiếu upstream_versions hoặc lỗi thời (v1 trên v2) ĐỀU BỊ CHẶN.
    if bundle.source_artifact_id is None or bundle.source_artifact_version is None:
        raise OptionsError(
            "Bundle thiếu ràng buộc phiên bản artifact nguồn (source_artifact_id/source_artifact_version) — chặn xuất"
        )
    src_aid = bundle.source_artifact_id
    if src_aid not in review_graph.a:
        raise OptionsError(
            f"Artifact nguồn {src_aid!r} của bundle không tồn tại trong ReviewGraph"
        )
    target_art = review_graph.a[artifact_id]
    if src_aid != artifact_id and src_aid not in target_art.depends_on:
        raise OptionsError(
            f"Artifact nguồn {src_aid!r} không phải là {artifact_id!r} hoặc phụ thuộc phương án trực tiếp của {artifact_id!r}"
        )
    src_art = review_graph.a[src_aid]
    src_kind_low = src_art.kind.lower()
    src_aid_low = src_aid.lower()
    if src_kind_low in _NON_PLAN_ANCESTOR_KINDS or (
        src_aid != artifact_id
        and not any(tok in src_aid_low or tok in src_kind_low for tok in _PLAN_SOURCE_TOKENS)
    ):
        raise OptionsError(
            f"Artifact nguồn {src_aid!r} (kind={src_art.kind!r}) là bước tổ tiên, không phải artifact phương án/kế hoạch để xuất duyệt"
        )
    cur_ver = src_art.version
    if cur_ver != bundle.source_artifact_version:
        raise OptionsError(
            f"Bundle đã lỗi thời: artifact {src_aid!r} đã chuyển từ v{bundle.source_artifact_version} sang v{cur_ver}"
        )
    try:
        expected_upstream = review_graph.upstream(src_aid)
    except KeyError as exc:
        raise OptionsError(
            f"Đồ thị ReviewGraph bị hỏng (thiếu phụ thuộc upstream của {src_aid!r}): {exc}"
        ) from exc
    recorded_uids = [uid for uid, _ in bundle.upstream_versions]
    if len(set(recorded_uids)) != len(recorded_uids) or set(recorded_uids) != expected_upstream:
        raise OptionsError(
            f"Bundle thiếu hoặc sai danh sách phiên bản upstream của {src_aid!r} "
            f"(nhận {sorted(set(recorded_uids))}, cần {sorted(expected_upstream)}) — chặn xuất"
        )
    for uid, ver in bundle.upstream_versions:
        if uid not in review_graph.a or review_graph.a[uid].version != ver:
            cur_u_ver = review_graph.a[uid].version if uid in review_graph.a else None
            raise OptionsError(
                f"Bundle đã lỗi thời: upstream {uid!r} đã đổi từ v{ver} sang v{cur_u_ver}"
            )

    if config is not None:
        if not isinstance(config, DecisionConfig):
            raise OptionsError("config phải là DecisionConfig hợp lệ")
        if config.version != bundle.config_version:
            raise OptionsError(
                f"DecisionConfig.version ({config.version!r}) không khớp bundle.config_version ({bundle.config_version!r})"
            )

    all_bundle_opts = bundle.pareto_options + bundle.dominated_options + bundle.rejected_options
    (
        all_safety_keys,
        allow_unseg_sinus,
        allow_unseg_canal,
        allow_unseg_root,
    ) = _compute_bundle_safety_context(
        [(o.metrics, o.corrupt_safety_keys) for o in all_bundle_opts],
        config=config,
    )

    artifact_edited = _is_clinician_edited(review_graph, artifact_id)
    exported: list[dict[str, Any]] = []
    for opt in feasible_options:
        if opt.review_status in ("rejected", "superseded"):
            raise OptionsError(
                f"Không thể xuất phương án {opt.candidate_id!r} mang trạng thái nguồn {opt.review_status!r}"
            )
        _verify_feasible_safety_metrics(
            opt.candidate_id,
            opt.metrics,
            opt.plan,
            required_safety_keys=all_safety_keys,
            has_explicit_config=(config is not None),
            config_version=bundle.config_version,
            corrupt_safety_keys=opt.corrupt_safety_keys,
            allow_unsegmented_sinus=allow_unseg_sinus,
            allow_unsegmented_canal=allow_unseg_canal,
            allow_unsegmented_root=allow_unseg_root,
        )
        if config is not None:
            try:
                cand_check = Candidate(
                    id=opt.candidate_id,
                    plan=ImplantPlan.from_dict(_deep_json_safe(opt.plan, f"{opt.candidate_id}.plan")),
                    metrics=_deep_json_safe(opt.metrics, f"{opt.candidate_id}.metrics"),
                )
            except DecisionError as exc:
                raise OptionsError(
                    f"Phương án {opt.candidate_id!r} không thể dựng lại Candidate để kiểm tra ràng buộc: {exc}"
                ) from exc
            _, rej = filter_feasible([cand_check], config.constraints)
            if rej:
                raise OptionsError(
                    f"Phương án {opt.candidate_id!r} vi phạm ràng buộc cứng của DecisionConfig: {rej[opt.candidate_id]}"
                )
        entry: dict[str, Any] = {
            "id": opt.candidate_id,
            "approved": True,
            "review_status": "approved",
            "clinician_edited": bool(opt.clinician_edited or artifact_edited),
            "section": opt.section,
            "front_index": opt.front_index,
            "dominated_by": list(opt.dominated_by),
            "ordering_rule": bundle.ordering_rule,
            "disclaimer": bundle.disclaimer,
            "plan": _deep_json_safe(opt.plan, f"{opt.candidate_id}.plan"),
            "metrics": _deep_json_safe(opt.metrics, f"{opt.candidate_id}.metrics"),
            "graft_volume_cm3": _extract_graft_volume_cm3(opt),
        }
        items = _extract_cost_items(opt)
        if items is not None:
            entry["items"] = items
        total_vnd = _extract_total_vnd(opt)
        if total_vnd is not None:
            entry["total_vnd"] = total_vnd
        exported.append(entry)

    return exported


__all__ = [
    "NO_BEST_DISCLAIMER",
    "VALID_MODES",
    "VALID_SECTIONS",
    "OptionsError",
    "PresentedOption",
    "OptionPresentationBundle",
    "build_option_presentation",
    "export_approved_options_for_cost",
]
