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
from dataclasses import dataclass, field
from decimal import Decimal, localcontext
import hashlib
import hmac
import json
import math
import os
import re
from types import MappingProxyType
from typing import Any, Sequence

import numpy as np

from ivn.decision.constraints import filter_feasible
from ivn.decision.engine import ORDERING_RULE as _ENGINE_ORDERING_RULE
from ivn.decision.engine import DecisionResult, decide, verify_decision_provenance
from ivn.decision.model import Candidate, Constraint, DecisionConfig, DecisionError, ImplantPlan, Objective, _is_ai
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
_NERVE_CLEARANCE_TOKENS: frozenset[str] = frozenset({"ian", "canal", "nerve", "mental"})
_SINUS_LIFT_GRAFT_TYPES: frozenset[str] = frozenset({
    "sinus_lift_closed",
    "sinus_lift_crestal",
    "sinus_lift_lateral",
})
_NO_CONFIG_MIN_NERVE_CLEARANCE_MM: float = 2.0
_DECISION_PROPOSAL_KINDS: frozenset[str] = frozenset({"decision_proposal", "implant_plan", "plan"})
_DECISION_APPROVED_KINDS: frozenset[str] = frozenset({"decision_approved", "implant_plan", "plan"})
_VALID_DECISION_ARTIFACT_KINDS: frozenset[str] = _DECISION_PROPOSAL_KINDS | _DECISION_APPROVED_KINDS
_UPSTREAM_PREREQ_KINDS: frozenset[str] = frozenset({
    "segmentation",
    "seg",
    "mask",
    "measurement",
    "intake",
    "registration",
    "prosthetic",
    "clinician_form",
    "fdi_site",
    "pano",
    "bite",
})
_CAMEL_TOKEN_BOUNDARY_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
_NON_ALNUM_SPLIT_RE = re.compile(r"[^a-z0-9]+")
_HEX_64_RE = re.compile(r"^[0-9a-f]{64}\Z")
# Tập đóng các khóa khoảng cách giải phẫu đo thực tế theo đơn vị mm (chặn khóa ngưỡng threshold/px/estimate).
_PRIMARY_NERVE_CLEARANCE_KEYS: frozenset[str] = frozenset({
    "clearance_ian_mm",
    "ian_clearance_mm",
    "clearance_canal_mm",
    "canal_clearance_mm",
    "clearance_canal_path_mm",
    "clearance_drill_canal_mm",
    "clearance_nerve_mm",
    "nerve_clearance_mm",
    "clearance_mental_mm",
    "mental_clearance_mm",
})
_PRIMARY_SINUS_CLEARANCE_KEYS: frozenset[str] = frozenset({
    "clearance_sinus_mm",
    "sinus_clearance_mm",
})
_EFFECTIVE_NERVE_CLEARANCE_KEYS: frozenset[str] = frozenset({
    "clearance_ian_effective_mm",
    "clearance_canal_effective_mm",
    "clearance_canal_path_effective_mm",
    "clearance_drill_canal_effective_mm",
    "clearance_canal_min_effective_mm",
    "clearance_nerve_effective_mm",
    "clearance_mental_effective_mm",
})
_EFFECTIVE_SINUS_CLEARANCE_KEYS: frozenset[str] = frozenset({
    "clearance_sinus_effective_mm",
})
_KNOWN_RBH_KEYS: frozenset[str] = frozenset({
    "residual_bone_height_mm",
    "residual_bone_height_effective_mm",
})
_KNOWN_NERVE_CLEARANCE_KEYS: frozenset[str] = _PRIMARY_NERVE_CLEARANCE_KEYS | _EFFECTIVE_NERVE_CLEARANCE_KEYS
_KNOWN_SINUS_OR_RBH_KEYS: frozenset[str] = (
    _PRIMARY_SINUS_CLEARANCE_KEYS | _EFFECTIVE_SINUS_CLEARANCE_KEYS | _KNOWN_RBH_KEYS | frozenset({"collision_sinus"})
)
_NON_PRIMARY_CLEARANCE_MODIFIERS: frozenset[str] = frozenset({
    "effective",
    "uncertified",
    "display",
    "estimate",
    "estimated",
    "threshold",
    "min",
    "max",
    "limit",
    "target",
    "budget",
})
_BUNDLE_HMAC_KEY: bytes = os.urandom(32)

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
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        try:
            fv = float(value)
        except (OverflowError, TypeError, ValueError):
            return None
        if not math.isfinite(fv):
            return None
        return 0.0 if fv == 0.0 else fv
    if isinstance(value, str):
        return value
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


def _key_tokens(key: str) -> frozenset[str]:
    split_camel = _CAMEL_TOKEN_BOUNDARY_RE.sub("_", key)
    return frozenset(tok for tok in _NON_ALNUM_SPLIT_RE.split(split_camel.lower()) if tok)


def _has_nerve_token(key: str) -> bool:
    return bool(_key_tokens(key) & _NERVE_CLEARANCE_TOKENS)


def _has_sinus_token(key: str) -> bool:
    return "sinus" in _key_tokens(key)


def _has_root_token(key: str) -> bool:
    return "root" in _key_tokens(key)


def _is_primary_nerve_clearance_key(key: str) -> bool:
    return isinstance(key, str) and key.lower() in _PRIMARY_NERVE_CLEARANCE_KEYS


def _is_primary_sinus_clearance_key(key: str) -> bool:
    return isinstance(key, str) and key.lower() in _PRIMARY_SINUS_CLEARANCE_KEYS


def _is_ascii_hex_64(value: object) -> bool:
    return type(value) is str and _HEX_64_RE.fullmatch(value) is not None


def _validate_version_pairs(pairs: object, label: str) -> None:
    if not isinstance(pairs, tuple):
        raise OptionsError(f"{label} phải là tuple[(str, int), ...]")
    seen: set[str] = set()
    for pair in pairs:
        if (
            not isinstance(pair, tuple)
            or len(pair) != 2
            or not isinstance(pair[0], str)
            or not pair[0].strip()
            or not _is_strict_int(pair[1])
            or pair[1] < 1
        ):
            raise OptionsError(f"{label} chứa phần tử không hợp lệ: {pair!r}")
        if pair[0] in seen:
            raise OptionsError(f"{label} chứa artifact trùng lặp: {pair[0]!r}")
        seen.add(pair[0])


def _compute_bundle_safety_context(
    items: Sequence[tuple[Mapping[str, Any], tuple[str, ...]]],
    config: DecisionConfig | None = None,
    constraints: Sequence[Constraint] | None = None,
) -> tuple[set[str], bool, bool, bool]:
    """Tổng hợp khóa an toàn bắt buộc và xác định cấu trúc hàm đối diện/chưa phân đoạn trên toàn tập phương án."""
    all_safety_keys: set[str] = set()
    any_sinus_present = False
    any_canal_present = False
    any_root_present = False

    for metrics, corrupt_keys in items:
        corrupt_strs = [ck for ck in corrupt_keys if isinstance(ck, str)]
        if any(_has_sinus_token(ck) for ck in corrupt_strs):
            any_sinus_present = True
        if any(_has_nerve_token(ck) for ck in corrupt_strs):
            any_canal_present = True
        if any(_has_root_token(ck) for ck in corrupt_strs):
            any_root_present = True
        if not isinstance(metrics, Mapping):
            continue
        for k, v in metrics.items():
            if not isinstance(k, str) or not _is_safety_key(k):
                continue
            all_safety_keys.add(k)
            if v is not None:
                if _has_sinus_token(k):
                    any_sinus_present = True
                if _has_nerve_token(k):
                    any_canal_present = True
                if _has_root_token(k):
                    any_root_present = True

    active_constraints: list[Constraint] = []
    if isinstance(config, DecisionConfig):
        active_constraints.extend(config.constraints)
    if constraints:
        active_constraints.extend(constraints)
    for c in active_constraints:
        if _has_sinus_token(c.metric):
            any_sinus_present = True
        if _has_nerve_token(c.metric):
            any_canal_present = True
        if _has_root_token(c.metric):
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
        and _is_primary_nerve_clearance_key(k)
        and _is_strict_finite_real(v)
        and float(v) >= _NO_CONFIG_MIN_NERVE_CLEARANCE_MM
        for k, v in metrics.items()
    )
    has_finite_sinus = any(
        isinstance(k, str)
        and _is_primary_sinus_clearance_key(k)
        and _is_strict_finite_real(v)
        and (float(v) >= 0.0 if is_sinus_lift else float(v) > 0.0)
        for k, v in metrics.items()
    )
    has_finite_wall = any(
        isinstance(k, str)
        and "min_bone_wall" in k.lower()
        and _is_strict_finite_real(v)
        and float(v) > 0.0
        for k, v in metrics.items()
    )
    has_finite_containment = any(
        isinstance(k, str)
        and "bone_containment" in k.lower()
        and _is_strict_finite_real(v)
        and float(v) > 0.0
        for k, v in metrics.items()
    )
    rbh_unknown_review = "RBH-UNKNOWN" in str(config_version).upper() and has_finite_wall and has_finite_containment

    measured_safety_count = 0
    for k, v in metrics.items():
        if not isinstance(k, str):
            raise OptionsError(f"Phương án {cid!r} có khóa metrics không phải str: {k!r}")
        kl = k.lower()
        ktoks = _key_tokens(k)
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
                if "sinus" in ktoks and is_sinus_lift:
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
            if "sinus" in ktoks and "effective" in ktoks and is_sinus_lift:
                measured_safety_count += 1
                continue
            if fv < 0.0:
                raise OptionsError(
                    f"Phương án {cid!r} có số đo an toàn âm {k!r}={fv!r} < 0 — chặn xuất"
                )
            if "sinus" in ktoks and is_sinus_lift:
                measured_safety_count += 1
                continue
            if fv <= 0.0 and (
                "clearance" in kl
                or "min_bone_wall" in kl
                or "residual_bone_height" in kl
                or "bone_containment" in kl
                or "pair_min_surface_distance" in kl
            ):
                if "effective" not in ktoks or fv < 0.0 or bool(ktoks & _NERVE_CLEARANCE_TOKENS):
                    raise OptionsError(
                        f"Phương án {cid!r} có khoảng cách/bề dày an toàn {k!r}={fv!r} <= 0 — chặn xuất"
                    )
            if _is_primary_nerve_clearance_key(k) and fv < _NO_CONFIG_MIN_NERVE_CLEARANCE_MM:
                raise OptionsError(
                    f"Phương án {cid!r} có {k!r}={fv!r} < {_NO_CONFIG_MIN_NERVE_CLEARANCE_MM} mm "
                    "(vi phạm sàn khoảng cách an toàn thần kinh tối thiểu) — fail closed"
                )
            measured_safety_count += 1

    if measured_safety_count == 0 or not (has_finite_canal or has_finite_sinus):
        raise OptionsError(
            f"Phương án {cid!r} thiếu số đo khoảng cách an toàn giải phẫu chính hữu hạn "
            "(ống thần kinh / xoang hàm; bề dày vách xương đơn lẻ không thay thế được) — fail closed"
        )


def _extract_ordering_rule(result: DecisionResult) -> str:
    raw_rule = getattr(result, "ordering_rule", None)
    dict_rule = None
    if hasattr(result, "to_dict"):
        try:
            payload = result.to_dict()
        except Exception as exc:
            raise OptionsError(f"Không đọc được DecisionResult.to_dict(): {exc}") from exc
        if isinstance(payload, dict):
            dict_rule = payload.get("ordering_rule")
    if raw_rule is None:
        raw_rule = dict_rule
    rule = _require_non_empty_str(raw_rule, "DecisionResult.ordering_rule")
    if rule != _ENGINE_ORDERING_RULE or (dict_rule is not None and dict_rule != _ENGINE_ORDERING_RULE):
        raise OptionsError(
            f"DecisionResult.ordering_rule không được hỗ trợ: {rule!r} (chỉ chấp nhận {_ENGINE_ORDERING_RULE!r})"
        )
    return rule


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
        if hasattr(review_graph, "_topology_ok") and not review_graph._topology_ok():
            raise OptionsError(
                f"Đồ thị ReviewGraph bị hỏng hoặc đã bị thay đổi cấu trúc (kind/depends_on) liên quan đến {artifact_id!r}"
            )
        upstream_ids = review_graph.upstream(artifact_id)
        if artifact_id in upstream_ids or any(d in review_graph.upstream(d) for d in upstream_ids):
            raise OptionsError(f"Đồ thị ReviewGraph chứa chu trình liên quan đến {artifact_id!r}")
        can_render = bool(review_graph.can_render(artifact_id))
    except (KeyError, ReviewError) as exc:
        raise OptionsError(
            f"Đồ thị ReviewGraph bị hỏng (thiếu phụ thuộc upstream hoặc cấu trúc không hợp lệ của {artifact_id!r}): {exc}"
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
        if re_fronts_sorted != result.fronts:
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
    _bound_config_digest: str = field(default="", repr=False, compare=False)
    _bound_constraints: tuple[dict[str, Any], ...] = field(default=(), repr=False, compare=False)
    _decision_provenance_ok: bool = field(default=False, repr=False, compare=False)
    _decision_decided_ns: int = field(default=0, repr=False, compare=False)
    _decision_seal_ref: str = field(default="", repr=False, compare=False)
    _graph_event_prefix_len: int = field(default=-1, repr=False, compare=False)
    _graph_event_prefix_digest: str = field(default="", repr=False, compare=False)
    _downstream_decision_versions: tuple[tuple[str, int], ...] = field(default=(), repr=False, compare=False)
    _full_payload_digest: str = field(default="", repr=False, compare=False)
    _provenance_seal: str = field(default="", repr=False, compare=False)

    def __post_init__(self) -> None:
        _require_non_empty_str(self.ordering_rule, "OptionPresentationBundle.ordering_rule")
        if self.ordering_rule != _ENGINE_ORDERING_RULE:
            raise OptionsError(
                f"OptionPresentationBundle.ordering_rule không được hỗ trợ: {self.ordering_rule!r} "
                f"(chỉ chấp nhận {_ENGINE_ORDERING_RULE!r})"
            )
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
        _validate_version_pairs(self.upstream_versions, "OptionPresentationBundle.upstream_versions")
        _validate_version_pairs(
            self._downstream_decision_versions,
            "OptionPresentationBundle._downstream_decision_versions",
        )
        if type(self._bound_config_digest) is not str or (
            self._bound_config_digest != "" and not _is_ascii_hex_64(self._bound_config_digest)
        ):
            raise OptionsError("OptionPresentationBundle._bound_config_digest không phải mã hex SHA-256 ASCII hợp lệ")
        if type(self._provenance_seal) is not str or (
            self._provenance_seal != "" and not _is_ascii_hex_64(self._provenance_seal)
        ):
            raise OptionsError("OptionPresentationBundle._provenance_seal không phải mã hex HMAC ASCII hợp lệ")
        if type(self._decision_seal_ref) is not str or (
            self._decision_seal_ref != "" and not _is_ascii_hex_64(self._decision_seal_ref)
        ):
            raise OptionsError("OptionPresentationBundle._decision_seal_ref không hợp lệ")
        if type(self._graph_event_prefix_digest) is not str or (
            self._graph_event_prefix_digest != "" and not _is_ascii_hex_64(self._graph_event_prefix_digest)
        ):
            raise OptionsError("OptionPresentationBundle._graph_event_prefix_digest không hợp lệ")
        if type(self._full_payload_digest) is not str or (
            self._full_payload_digest != "" and not _is_ascii_hex_64(self._full_payload_digest)
        ):
            raise OptionsError("OptionPresentationBundle._full_payload_digest không hợp lệ")
        if not isinstance(self._decision_provenance_ok, bool):
            raise OptionsError("OptionPresentationBundle._decision_provenance_ok phải là bool")
        if not _is_strict_int(self._decision_decided_ns) or self._decision_decided_ns < 0:
            raise OptionsError("OptionPresentationBundle._decision_decided_ns không hợp lệ")
        if not _is_strict_int(self._graph_event_prefix_len) or self._graph_event_prefix_len < -1:
            raise OptionsError("OptionPresentationBundle._graph_event_prefix_len không hợp lệ")
        if not isinstance(self._bound_constraints, tuple) or any(not isinstance(c, Mapping) for c in self._bound_constraints):
            raise OptionsError("OptionPresentationBundle._bound_constraints không hợp lệ")
        frozen_cons = tuple(_freeze_json_safe(dict(c), "OptionPresentationBundle._bound_constraints") for c in self._bound_constraints)
        object.__setattr__(self, "_bound_constraints", frozen_cons)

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
    raw_corrupt = _detect_corrupt_safety_keys(cand.metrics)
    return PresentedOption(
        candidate_id=cand.id,
        section=section,
        front_index=front_index,
        dominated_by=dominated_by,
        rejection_reasons=rejection_reasons,
        plan=cand.plan.to_dict(),
        metrics=cand.metrics,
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


def _config_digest(config: DecisionConfig) -> str:
    payload = _deep_json_safe(config.to_dict(), "DecisionConfig")
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _verify_constraints_safety_coverage(
    metrics_list: Sequence[Mapping[str, Any]],
    constraints: Sequence[Constraint],
    config_version: str,
) -> None:
    """Chặn ràng buộc an toàn giải phẫu bị xóa, ngược chiều (<=), không dương, hoặc lạm dụng nhãn RBH-UNKNOWN."""
    if not constraints:
        raise OptionsError("DecisionConfig không có ràng buộc cứng nào (constraints rỗng) — fail closed")

    any_nerve_metric = False
    any_sinus_metric = False
    any_rbh_key = False
    any_finite_rbh = False
    for m in metrics_list:
        if not isinstance(m, Mapping):
            continue
        for k, v in m.items():
            if not isinstance(k, str):
                continue
            kl = k.lower()
            if kl in _KNOWN_RBH_KEYS:
                any_rbh_key = True
                if v is not None and _is_strict_finite_real(v):
                    any_finite_rbh = True
            if v is None:
                continue
            if kl in _KNOWN_NERVE_CLEARANCE_KEYS:
                any_nerve_metric = True
            if kl in _KNOWN_SINUS_OR_RBH_KEYS:
                any_sinus_metric = True

    has_nerve_lb = False
    has_sinus_or_rbh_lb = False
    has_wall_lb = False
    has_containment_lb = False
    sinus_dist_keys = _PRIMARY_SINUS_CLEARANCE_KEYS | _EFFECTIVE_SINUS_CLEARANCE_KEYS
    for c in constraints:
        cml = c.metric.lower()
        if cml in _KNOWN_NERVE_CLEARANCE_KEYS:
            if c.op not in (">=", ">"):
                raise OptionsError(
                    f"DecisionConfig có ràng buộc thần kinh {c.id!r} sai chiều an toàn ({c.op!r}) — fail closed"
                )
            if (
                not _is_strict_finite_real(c.value)
                or (c.op == ">=" and float(c.value) <= 0.0)
                or (c.op == ">" and float(c.value) < 0.0)
            ):
                raise OptionsError(
                    f"DecisionConfig có ràng buộc thần kinh {c.id!r} không dương ({c.value!r}) — fail closed"
                )
            if _is_primary_nerve_clearance_key(c.metric) and float(c.value) < _NO_CONFIG_MIN_NERVE_CLEARANCE_MM:
                raise OptionsError(
                    f"DecisionConfig hạ ngưỡng thần kinh {c.id!r}={c.value!r} < {_NO_CONFIG_MIN_NERVE_CLEARANCE_MM} mm — fail closed"
                )
            has_nerve_lb = True
        elif cml in sinus_dist_keys:
            if c.op not in (">=", ">"):
                raise OptionsError(
                    f"DecisionConfig có ràng buộc khoảng cách xoang {c.id!r} sai chiều an toàn ({c.op!r}) — fail closed"
                )
            if not _is_strict_finite_real(c.value) or float(c.value) < 0.0:
                raise OptionsError(
                    f"DecisionConfig có ràng buộc khoảng cách xoang {c.id!r} âm/không hợp lệ ({c.value!r}) — fail closed"
                )
            has_sinus_or_rbh_lb = True
        elif cml in _KNOWN_RBH_KEYS:
            if c.op not in (">=", ">"):
                raise OptionsError(
                    f"DecisionConfig có ràng buộc RBH {c.id!r} sai chiều an toàn ({c.op!r}) — fail closed"
                )
            if (
                not _is_strict_finite_real(c.value)
                or (c.op == ">=" and float(c.value) <= 0.0)
                or (c.op == ">" and float(c.value) < 0.0)
            ):
                raise OptionsError(
                    f"DecisionConfig có ràng buộc RBH {c.id!r} không dương ({c.value!r}) — fail closed"
                )
            has_sinus_or_rbh_lb = True
        elif "min_bone_wall" in cml:
            if (
                c.op in (">=", ">")
                and _is_strict_finite_real(c.value)
                and ((c.op == ">=" and float(c.value) > 0.0) or (c.op == ">" and float(c.value) >= 0.0))
            ):
                has_wall_lb = True
        elif "bone_containment" in cml:
            if (
                c.op in (">=", ">")
                and _is_strict_finite_real(c.value)
                and ((c.op == ">=" and float(c.value) > 0.0) or (c.op == ">" and float(c.value) >= 0.0))
            ):
                has_containment_lb = True

    if any_nerve_metric and not has_nerve_lb:
        raise OptionsError(
            "DecisionConfig thiếu ràng buộc cứng chặn dưới cho khoảng cách an toàn ống thần kinh (vd C-IAN) — fail closed"
        )

    rbh_unknown_valid = (
        "RBH-UNKNOWN" in str(config_version).upper()
        and any_rbh_key
        and not any_finite_rbh
        and has_wall_lb
        and has_containment_lb
    )
    if not any_nerve_metric and any_sinus_metric and not rbh_unknown_valid and not has_sinus_or_rbh_lb:
        raise OptionsError(
            "DecisionConfig thiếu ràng buộc cứng chặn dưới cho xoang hàm / chiều cao xương còn lại (RBH) — fail closed"
        )
    if not has_nerve_lb and not has_sinus_or_rbh_lb and not rbh_unknown_valid:
        raise OptionsError(
            "DecisionConfig không chứa bất kỳ ràng buộc an toàn giải phẫu chính nào (thần kinh / xoang hàm / RBH) — fail closed"
        )


def _verify_config_safety_coverage(
    metrics_list: Sequence[Mapping[str, Any]],
    config: DecisionConfig,
) -> None:
    """Chặn thay thế DecisionConfig bị làm yếu (vd xóa C-IAN hoặc hạ ngưỡng thần kinh < 2.0 mm)."""
    if not isinstance(config, DecisionConfig):
        raise OptionsError("config phải là DecisionConfig hợp lệ")
    _verify_constraints_safety_coverage(metrics_list, config.constraints, config.version)


def _is_valid_presentation_artifact(review_graph: ReviewGraph, aid: str) -> bool:
    if aid not in review_graph.a:
        return False
    if hasattr(review_graph, "_topology_ok") and not review_graph._topology_ok():
        return False
    art = review_graph.a[aid]
    if art.kind not in _VALID_DECISION_ARTIFACT_KINDS:
        return False
    has_formal_decision = any(
        a.kind in ("decision_proposal", "decision_approved")
        for a in review_graph.a.values()
    )
    if has_formal_decision and art.kind not in ("decision_proposal", "decision_approved"):
        return False
    try:
        upstream_ids = review_graph.upstream(aid)
        downstream_ids = review_graph.downstream(aid)
    except (ReviewError, KeyError):
        return False
    if any(
        d in review_graph.a and review_graph.a[d].kind == "decision_proposal"
        for d in downstream_ids
    ):
        return False
    has_prereq_in_graph = any(
        a.kind in _UPSTREAM_PREREQ_KINDS for a in review_graph.a.values()
    )
    if has_prereq_in_graph and not any(
        u in review_graph.a and review_graph.a[u].kind in _UPSTREAM_PREREQ_KINDS
        for u in upstream_ids
    ):
        return False
    formal_approved = [
        k for k, a in review_graph.a.items()
        if a.kind == "decision_approved" or k == "approved_plan"
    ]
    if formal_approved:
        try:
            on_formal_chain = any(
                aid == ap or aid in review_graph.upstream(ap)
                for ap in formal_approved
            )
        except (ReviewError, KeyError):
            return False
        if not on_formal_chain:
            return False
    return True


def _verify_no_unapproved_sibling_proposals(review_graph: ReviewGraph, aid: str) -> None:
    """Chặn dùng một artifact decision_proposal tách rời khi vẫn còn decision_proposal khác chưa duyệt trong đồ thị."""
    try:
        related = {aid} | review_graph.upstream(aid) | review_graph.downstream(aid)
    except (ReviewError, KeyError) as exc:
        raise OptionsError(f"Đồ thị ReviewGraph bị hỏng khi kiểm tra nhánh phương án của {aid!r}: {exc}") from exc
    unapproved_siblings = sorted(
        other_id
        for other_id, other_art in review_graph.a.items()
        if other_art.kind == "decision_proposal"
        and other_id not in related
        and (
            other_art.state != "approved"
            or (hasattr(review_graph, "has_valid_human_approval") and not review_graph.has_valid_human_approval(other_id))
        )
    )
    if unapproved_siblings:
        raise OptionsError(
            f"Artifact {aid!r} bị từ chối: đồ thị vẫn còn bước phương án độc lập chưa được bác sĩ duyệt: {unapproved_siblings}"
        )


def _compute_reviewed_payload_digest(
    *,
    options: Sequence[PresentedOption],
    ordering_rule: str,
    config_version: str,
    bound_config_digest: str,
) -> str:
    items: list[dict[str, Any]] = []
    for opt in options:
        items.append({
            "candidate_id": opt.candidate_id,
            "section": opt.section,
            "front_index": opt.front_index,
            "dominated_by": list(opt.dominated_by),
            "rejection_reasons": list(opt.rejection_reasons),
            "plan": _deep_json_safe(opt.plan, f"{opt.candidate_id}.plan"),
            "metrics": _deep_json_safe(opt.metrics, f"{opt.candidate_id}.metrics"),
        })
    doc = {
        "ordering_rule": ordering_rule,
        "config_version": config_version,
        "bound_config_digest": bound_config_digest,
        "options": items,
    }
    raw = json.dumps(doc, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _parse_bound_constraints(raw_constraints: Sequence[Mapping[str, Any]]) -> tuple[Constraint, ...]:
    parsed: list[Constraint] = []
    for item in raw_constraints:
        try:
            d = _deep_json_safe(item, "bound_constraint")
            parsed.append(Constraint(**d))
        except (DecisionError, TypeError, ValueError) as exc:
            raise OptionsError(f"Ràng buộc đã gắn tại thời điểm quyết định không hợp lệ: {exc}") from exc
    return tuple(parsed)


def _collect_graph_anchors(
    review_graph: ReviewGraph,
    src_aid: str,
    src_ver: int,
    upstream_versions: tuple[tuple[str, int], ...],
    downstream_decision_versions: tuple[tuple[str, int], ...],
) -> tuple[list[list[Any]], bool]:
    anchor_fn = getattr(review_graph, "version_anchor", None)
    pairs = sorted({(src_aid, src_ver), *upstream_versions, *downstream_decision_versions})
    anchors: list[list[Any]] = []
    all_valid = True
    for uid, ver in pairs:
        anc = anchor_fn(uid, ver) if callable(anchor_fn) else None
        if not isinstance(anc, str) or not anc:
            all_valid = False
            anchors.append([uid, ver, None])
        else:
            anchors.append([uid, ver, anc])
    return anchors, all_valid


def _compute_bundle_provenance_seal(
    *,
    ordering_rule: str,
    disclaimer: str,
    config_version: str,
    no_feasible: bool,
    mode: str,
    presented_order: tuple[str, ...],
    pareto_options: tuple[PresentedOption, ...],
    dominated_options: tuple[PresentedOption, ...],
    rejected_options: tuple[PresentedOption, ...],
    source_artifact_id: str,
    source_artifact_version: int,
    upstream_versions: tuple[tuple[str, int], ...],
    downstream_decision_versions: tuple[tuple[str, int], ...],
    bound_config_digest: str,
    bound_constraints: tuple[Mapping[str, Any], ...],
    decision_provenance_ok: bool,
    decision_decided_ns: int,
    decision_seal_ref: str,
    graph_event_prefix_len: int,
    graph_event_prefix_digest: str,
    graph_nonce: str,
    graph_anchors: list[list[Any]],
    full_payload_digest: str,
) -> str:
    def _opt_doc(opt: PresentedOption) -> dict[str, Any]:
        return {
            "candidate_id": opt.candidate_id,
            "section": opt.section,
            "front_index": opt.front_index,
            "dominated_by": list(opt.dominated_by),
            "rejection_reasons": list(opt.rejection_reasons),
            "plan": _deep_json_safe(opt.plan, f"{opt.candidate_id}.plan"),
            "metrics": _deep_json_safe(opt.metrics, f"{opt.candidate_id}.metrics"),
            "review_status": opt.review_status,
            "clinician_edited": opt.clinician_edited,
            "corrupt_safety_keys": list(opt.corrupt_safety_keys),
        }

    doc = {
        "ordering_rule": ordering_rule,
        "disclaimer": disclaimer,
        "config_version": config_version,
        "no_feasible": no_feasible,
        "mode": mode,
        "presented_order": list(presented_order),
        "pareto_options": [_opt_doc(o) for o in pareto_options],
        "dominated_options": [_opt_doc(o) for o in dominated_options],
        "rejected_options": [_opt_doc(o) for o in rejected_options],
        "source_artifact_id": source_artifact_id,
        "source_artifact_version": source_artifact_version,
        "upstream_versions": [[u, v] for u, v in upstream_versions],
        "downstream_decision_versions": [[u, v] for u, v in downstream_decision_versions],
        "bound_config_digest": bound_config_digest,
        "bound_constraints": [_deep_json_safe(c, "bound_constraint") for c in bound_constraints],
        "decision_provenance_ok": bool(decision_provenance_ok),
        "decision_decided_ns": int(decision_decided_ns),
        "decision_seal_ref": decision_seal_ref,
        "graph_event_prefix_len": int(graph_event_prefix_len),
        "graph_event_prefix_digest": graph_event_prefix_digest,
        "graph_nonce": graph_nonce,
        "graph_anchors": graph_anchors,
        "full_payload_digest": full_payload_digest,
    }
    raw = json.dumps(doc, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hmac.new(_BUNDLE_HMAC_KEY, raw.encode("utf-8"), hashlib.sha256).hexdigest()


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
    prov_ok, prov_reason = verify_decision_provenance(result, candidates, config)
    if not prov_ok:
        raise OptionsError(prov_reason)
    _verify_config_safety_coverage([c.metrics for c in candidates], config)
    try:
        redecided = decide(list(candidates), config)
    except DecisionError as exc:
        raise OptionsError(f"Không thể xác minh lại DecisionResult theo DecisionConfig: {exc}") from exc
    if (
        redecided.fronts != result.fronts
        or redecided.presented != result.presented
        or redecided.rejected != result.rejected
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
    if hasattr(review_graph, "_topology_ok") and not review_graph._topology_ok():
        raise OptionsError(
            f"Đồ thị ReviewGraph bị hỏng hoặc đã bị thay đổi cấu trúc (kind/depends_on) cho {artifact_id!r}"
        )
    is_valid_decision_art = _is_valid_presentation_artifact(review_graph, artifact_id)
    clinician_edited = _is_clinician_edited(review_graph, artifact_id)
    source_version = review_graph.a[artifact_id].version
    try:
        upstream_ids_set = review_graph.upstream(artifact_id)
        upstream_versions = tuple(
            sorted((uid, review_graph.a[uid].version) for uid in upstream_ids_set)
        )
        downstream_decision_versions = tuple(
            sorted(
                (did, review_graph.a[did].version)
                for did in review_graph.downstream(artifact_id)
                if did in review_graph.a and review_graph.a[did].kind in _VALID_DECISION_ARTIFACT_KINDS
            )
        )
    except (KeyError, ReviewError) as exc:
        raise OptionsError(
            f"Đồ thị ReviewGraph bị hỏng (thiếu phụ thuộc upstream của {artifact_id!r}): {exc}"
        ) from exc

    prov_ok, prov_reason = verify_decision_provenance(result, candidates, config)
    res_cfg_digest = result._bound_config_digest if _is_ascii_hex_64(getattr(result, "_bound_config_digest", "")) else ""
    bound_cfg_digest = _config_digest(config) if config is not None else res_cfg_digest
    bound_constraints_raw = (
        tuple(dict(vars(c)) for c in config.constraints)
        if config is not None
        else (result._bound_constraints if isinstance(getattr(result, "_bound_constraints", ()), tuple) else ())
    )
    decision_decided_ns = (
        result._bound_decided_ns
        if _is_strict_int(getattr(result, "_bound_decided_ns", 0)) and result._bound_decided_ns >= 0
        else 0
    )
    decision_seal_ref = (
        result._decision_seal
        if _is_ascii_hex_64(getattr(result, "_decision_seal", ""))
        else ""
    )
    graph_prefix_len = len(review_graph._events) if isinstance(getattr(review_graph, "_events", None), list) else -1
    hist_fn = getattr(review_graph, "history_digest", None)
    raw_hist_digest = hist_fn(graph_prefix_len) if (callable(hist_fn) and graph_prefix_len >= 0) else None
    graph_prefix_digest = raw_hist_digest if _is_ascii_hex_64(raw_hist_digest) else ""
    graph_nonce = str(getattr(review_graph, "_graph_nonce", ""))
    graph_anchors, _ = _collect_graph_anchors(
        review_graph,
        artifact_id,
        source_version,
        upstream_versions,
        downstream_decision_versions,
    )

    if mode == "clinician":
        if approved_option_ids is not None:
            raise OptionsError("approved_option_ids chỉ dùng khi mode='patient'")
        effective_clin_status = (
            "draft_ai" if (not is_valid_decision_art and review_status == "approved") else review_status
        )

        pareto_opts = tuple(
            _make_presented_option(
                cand_map[cid],
                section="pareto",
                front_index=0,
                dominated_by=(),
                rejection_reasons=(),
                review_status=effective_clin_status,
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
                review_status=effective_clin_status,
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
                review_status=effective_clin_status,
                clinician_edited=clinician_edited,
            )
            for cid, reasons in result.rejected.items()
        )
        clin_order = tuple(result.presented)
        clin_no_feasible = bool(result.no_feasible)
        clin_full_digest = _compute_reviewed_payload_digest(
            options=pareto_opts + dominated_opts + tuple(sorted(rejected_opts, key=lambda o: o.candidate_id)),
            ordering_rule=ordering_rule,
            config_version=result.config_version,
            bound_config_digest=bound_cfg_digest,
        )
        if (
            is_valid_decision_art
            and prov_ok
            and not clin_no_feasible
            and decision_seal_ref
            and decision_decided_ns > 0
            and review_status not in ("approved", "rejected", "superseded")
        ):
            bind_chain_fn = getattr(review_graph, "bind_chain_decision", None)
            if callable(bind_chain_fn):
                bind_chain_fn(
                    artifact_id,
                    decision_kinds=_VALID_DECISION_ARTIFACT_KINDS,
                    payload_digest=clin_full_digest,
                    approved_scope=None,
                    decision_seal=decision_seal_ref,
                    decided_ns=decision_decided_ns,
                    mode="clinician",
                )
        clin_seal = _compute_bundle_provenance_seal(
            ordering_rule=ordering_rule,
            disclaimer=NO_BEST_DISCLAIMER,
            config_version=result.config_version,
            no_feasible=clin_no_feasible,
            mode="clinician",
            presented_order=clin_order,
            pareto_options=pareto_opts,
            dominated_options=dominated_opts,
            rejected_options=rejected_opts,
            source_artifact_id=artifact_id,
            source_artifact_version=source_version,
            upstream_versions=upstream_versions,
            downstream_decision_versions=downstream_decision_versions,
            bound_config_digest=bound_cfg_digest,
            bound_constraints=bound_constraints_raw,
            decision_provenance_ok=prov_ok,
            decision_decided_ns=decision_decided_ns,
            decision_seal_ref=decision_seal_ref,
            graph_event_prefix_len=graph_prefix_len,
            graph_event_prefix_digest=graph_prefix_digest,
            graph_nonce=graph_nonce,
            graph_anchors=graph_anchors,
            full_payload_digest=clin_full_digest,
        )
        return OptionPresentationBundle(
            ordering_rule=ordering_rule,
            disclaimer=NO_BEST_DISCLAIMER,
            config_version=result.config_version,
            no_feasible=clin_no_feasible,
            pareto_options=pareto_opts,
            dominated_options=dominated_opts,
            rejected_options=rejected_opts,
            presented_order=clin_order,
            mode="clinician",
            source_artifact_id=artifact_id,
            source_artifact_version=source_version,
            upstream_versions=upstream_versions,
            _bound_config_digest=bound_cfg_digest,
            _bound_constraints=bound_constraints_raw,
            _decision_provenance_ok=prov_ok,
            _decision_decided_ns=decision_decided_ns,
            _decision_seal_ref=decision_seal_ref,
            _graph_event_prefix_len=graph_prefix_len,
            _graph_event_prefix_digest=graph_prefix_digest,
            _downstream_decision_versions=downstream_decision_versions,
            _full_payload_digest=clin_full_digest,
            _provenance_seal=clin_seal,
        )

    # mode == "patient": bắt buộc đúng bước phương án/kế hoạch, toàn chuỗi đã duyệt, và khớp quyết định + cấu hình gốc
    if not is_valid_decision_art:
        raise OptionsError(
            f"Artifact {artifact_id!r} (kind={review_graph.a[artifact_id].kind!r}) không phải bước phương án/kế hoạch "
            "hợp lệ để trình bày cho bệnh nhân"
        )
    _verify_no_unapproved_sibling_proposals(review_graph, artifact_id)
    _verify_human_approval(review_graph, artifact_id)

    if result.no_feasible:
        raise OptionsError(
            "Không có phương án khả thi nào để trình bày ở chế độ bệnh nhân (no_feasible=True)"
        )

    if not prov_ok:
        raise OptionsError(prov_reason)
    if not bound_constraints_raw:
        raise OptionsError("DecisionResult thiếu danh sách ràng buộc cứng tại thời điểm quyết định — fail closed")

    chain_for_freshness = upstream_ids_set | {artifact_id} | {did for did, _ in downstream_decision_versions}
    bump_ns_fn = getattr(review_graph, "latest_version_bump_ns", None)
    latest_bump_ns = bump_ns_fn(chain_for_freshness) if callable(bump_ns_fn) else None
    if latest_bump_ns is not None and decision_decided_ns <= latest_bump_ns:
        raise OptionsError(
            f"DecisionResult đã lỗi thời so với phiên bản mới trên ReviewGraph cho {artifact_id!r} — cần chạy lại decide() sau new_version()"
        )

    feasible_ids = set(result.presented)
    rejected_ids = set(result.rejected.keys())
    if approved_option_ids is not None:
        allowed_ids = _validate_approved_option_ids(
            approved_option_ids, feasible_ids, rejected_ids
        )
    else:
        allowed_ids = feasible_ids

    bound_cons_objs = _parse_bound_constraints(bound_constraints_raw)
    _verify_constraints_safety_coverage(
        [c.metrics for c in candidates],
        bound_cons_objs,
        result.config_version,
    )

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
        constraints=bound_cons_objs,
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
            _, rej_bound = filter_feasible([cand], bound_cons_objs)
            if rej_bound:
                raise OptionsError(
                    f"Phương án {cid!r} vi phạm ràng buộc cứng tại thời điểm quyết định: {rej_bound[cid]}"
                )

    all_pareto_opts = tuple(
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
    )
    all_dominated_opts = tuple(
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
    all_rejected_opts = tuple(
        _make_presented_option(
            cand_map[cid],
            section="rejected",
            front_index=None,
            dominated_by=(),
            rejection_reasons=tuple(reasons),
            review_status=review_status,
            clinician_edited=clinician_edited,
        )
        for cid, reasons in sorted(result.rejected.items())
    )
    pareto_opts = tuple(opt for opt in all_pareto_opts if opt.candidate_id in allowed_ids)
    dominated_opts = tuple(opt for opt in all_dominated_opts if opt.candidate_id in allowed_ids)
    presented_order = tuple(cid for cid in result.presented if cid in allowed_ids)

    pat_full_digest = _compute_reviewed_payload_digest(
        options=all_pareto_opts + all_dominated_opts + all_rejected_opts,
        ordering_rule=ordering_rule,
        config_version=result.config_version,
        bound_config_digest=bound_cfg_digest,
    )
    bind_chain_fn = getattr(review_graph, "bind_chain_decision", None)
    if callable(bind_chain_fn) and not bind_chain_fn(
        artifact_id,
        decision_kinds=_VALID_DECISION_ARTIFACT_KINDS,
        payload_digest=pat_full_digest,
        approved_scope=presented_order,
        decision_seal=decision_seal_ref,
        decided_ns=decision_decided_ns,
        mode="patient",
    ):
        raise OptionsError(
            f"Nội dung hoặc phạm vi phương án không khớp với bản đã duyệt cho ({artifact_id!r}, v{source_version}) — cần tạo phiên bản mới và duyệt lại"
        )

    pat_seal = _compute_bundle_provenance_seal(
        ordering_rule=ordering_rule,
        disclaimer=NO_BEST_DISCLAIMER,
        config_version=result.config_version,
        no_feasible=False,
        mode="patient",
        presented_order=presented_order,
        pareto_options=pareto_opts,
        dominated_options=dominated_opts,
        rejected_options=(),
        source_artifact_id=artifact_id,
        source_artifact_version=source_version,
        upstream_versions=upstream_versions,
        downstream_decision_versions=downstream_decision_versions,
        bound_config_digest=bound_cfg_digest,
        bound_constraints=bound_constraints_raw,
        decision_provenance_ok=prov_ok,
        decision_decided_ns=decision_decided_ns,
        decision_seal_ref=decision_seal_ref,
        graph_event_prefix_len=graph_prefix_len,
        graph_event_prefix_digest=graph_prefix_digest,
        graph_nonce=graph_nonce,
        graph_anchors=graph_anchors,
        full_payload_digest=pat_full_digest,
    )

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
        _bound_config_digest=bound_cfg_digest,
        _bound_constraints=bound_constraints_raw,
        _decision_provenance_ok=prov_ok,
        _decision_decided_ns=decision_decided_ns,
        _decision_seal_ref=decision_seal_ref,
        _graph_event_prefix_len=graph_prefix_len,
        _graph_event_prefix_digest=graph_prefix_digest,
        _downstream_decision_versions=downstream_decision_versions,
        _full_payload_digest=pat_full_digest,
        _provenance_seal=pat_seal,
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
    if bundle.ordering_rule != _ENGINE_ORDERING_RULE:
        raise OptionsError(
            f"Bundle có ordering_rule không được hỗ trợ: {bundle.ordering_rule!r} (chỉ chấp nhận {_ENGINE_ORDERING_RULE!r})"
        )
    _validate_version_pairs(bundle.upstream_versions, "Bundle.upstream_versions")
    _validate_version_pairs(bundle._downstream_decision_versions, "Bundle._downstream_decision_versions")
    if bundle._provenance_seal != "" and not _is_ascii_hex_64(bundle._provenance_seal):
        raise OptionsError("Bundle._provenance_seal không phải mã hex ASCII hợp lệ")
    if bundle._bound_config_digest != "" and not _is_ascii_hex_64(bundle._bound_config_digest):
        raise OptionsError("Bundle._bound_config_digest không phải mã hex ASCII hợp lệ")
    if bundle._full_payload_digest != "" and not _is_ascii_hex_64(bundle._full_payload_digest):
        raise OptionsError("Bundle._full_payload_digest không phải mã hex ASCII hợp lệ")

    _verify_human_approval(review_graph, artifact_id)
    target_art = review_graph.a[artifact_id]
    if not _is_valid_presentation_artifact(review_graph, artifact_id):
        raise OptionsError(
            f"Artifact đích {artifact_id!r} (kind={target_art.kind!r}) không phải bước phê duyệt kế hoạch/phương án hợp lệ để xuất chi phí"
        )
    _verify_no_unapproved_sibling_proposals(review_graph, artifact_id)
    downstream_decision_aids = sorted(
        d
        for d in review_graph.downstream(artifact_id)
        if d in review_graph.a and (review_graph.a[d].kind in _VALID_DECISION_ARTIFACT_KINDS or d == "approved_plan")
    )
    if downstream_decision_aids:
        raise OptionsError(
            f"Artifact {artifact_id!r} chưa phải cổng phê duyệt kế hoạch cuối cùng; "
            f"còn bước quyết định downstream bắt buộc duyệt: {downstream_decision_aids}"
        )
    approved_kind_aids = sorted(
        aid_k
        for aid_k, art_k in review_graph.a.items()
        if art_k.kind == "decision_approved" or aid_k == "approved_plan"
    )
    if approved_kind_aids and artifact_id not in approved_kind_aids:
        raise OptionsError(
            f"Đồ thị ReviewGraph có bước phê duyệt kế hoạch chính thức {approved_kind_aids}; "
            f"không được dùng {artifact_id!r} thay thế để xuất chi phí"
        )
    for req_aid in approved_kind_aids:
        if req_aid != artifact_id:
            _verify_human_approval(review_graph, req_aid)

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

    # Ràng buộc phiên bản & chữ ký nội dung bắt buộc: gói không gắn nguồn, gắn vào artifact không phải quyết định,
    # thiếu upstream_versions, hoặc bị gán lại phiên bản mới trên dữ liệu cũ ĐỀU BỊ CHẶN.
    if bundle.source_artifact_id is None or bundle.source_artifact_version is None:
        raise OptionsError(
            "Bundle thiếu ràng buộc phiên bản artifact nguồn (source_artifact_id/source_artifact_version) — chặn xuất"
        )
    src_aid = bundle.source_artifact_id
    if src_aid not in review_graph.a:
        raise OptionsError(
            f"Artifact nguồn {src_aid!r} của bundle không tồn tại trong ReviewGraph"
        )
    if src_aid != artifact_id and src_aid not in target_art.depends_on:
        raise OptionsError(
            f"Artifact nguồn {src_aid!r} không phải là {artifact_id!r} hoặc phụ thuộc phương án trực tiếp của {artifact_id!r}"
        )
    src_art = review_graph.a[src_aid]
    if not _is_valid_presentation_artifact(review_graph, src_aid):
        raise OptionsError(
            f"Artifact nguồn {src_aid!r} (kind={src_art.kind!r}) không phải bước phương án/kế hoạch hợp lệ để xuất duyệt"
        )
    _verify_no_unapproved_sibling_proposals(review_graph, src_aid)
    cur_ver = src_art.version
    if cur_ver != bundle.source_artifact_version:
        raise OptionsError(
            f"Bundle đã lỗi thời: artifact {src_aid!r} đã chuyển từ v{bundle.source_artifact_version} sang v{cur_ver}"
        )
    try:
        expected_upstream = review_graph.upstream(src_aid)
        target_upstream = review_graph.upstream(artifact_id)
    except (KeyError, ReviewError) as exc:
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
    for did, dver in bundle._downstream_decision_versions:
        if did not in review_graph.a or review_graph.a[did].version != dver:
            cur_d_ver = review_graph.a[did].version if did in review_graph.a else None
            raise OptionsError(
                f"Bundle đã lỗi thời: bước quyết định downstream {did!r} đã đổi từ v{dver} sang v{cur_d_ver}"
            )

    all_bundle_opts = bundle.pareto_options + bundle.dominated_options + bundle.rejected_options
    if config is not None:
        if not isinstance(config, DecisionConfig):
            raise OptionsError("config phải là DecisionConfig hợp lệ")
        if config.version != bundle.config_version:
            raise OptionsError(
                f"DecisionConfig.version ({config.version!r}) không khớp bundle.config_version ({bundle.config_version!r})"
            )
        _verify_config_safety_coverage([o.metrics for o in all_bundle_opts], config)
        if not bundle._bound_config_digest or not hmac.compare_digest(_config_digest(config), bundle._bound_config_digest):
            raise OptionsError(
                "DecisionConfig truyền vào export không khớp nội dung ràng buộc DecisionConfig lúc quyết định/dựng bundle — chặn xuất"
            )

    bound_cons_objs = _parse_bound_constraints(bundle._bound_constraints) if bundle._bound_constraints else ()
    (
        all_safety_keys,
        allow_unseg_sinus,
        allow_unseg_canal,
        allow_unseg_root,
    ) = _compute_bundle_safety_context(
        [(o.metrics, o.corrupt_safety_keys) for o in all_bundle_opts],
        config=config,
        constraints=bound_cons_objs,
    )

    artifact_edited = _is_clinician_edited(review_graph, artifact_id) or _is_clinician_edited(review_graph, src_aid)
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
        if config is not None or bound_cons_objs:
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
            if config is not None:
                _, rej = filter_feasible([cand_check], config.constraints)
                if rej:
                    raise OptionsError(
                        f"Phương án {opt.candidate_id!r} vi phạm ràng buộc cứng của DecisionConfig: {rej[opt.candidate_id]}"
                    )
            if bound_cons_objs:
                _, rej_bound = filter_feasible([cand_check], bound_cons_objs)
                if rej_bound:
                    raise OptionsError(
                        f"Phương án {opt.candidate_id!r} vi phạm ràng buộc cứng tại thời điểm quyết định: {rej_bound[opt.candidate_id]}"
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

    # Xác minh dấu niêm phong quyết định, lịch sử ReviewGraph không bị phân nhánh/chỉnh sửa sau khi dựng bundle,
    # và nội dung phương án khớp bản đã gắn cho phiên bản được duyệt.
    if (
        not bundle._decision_provenance_ok
        or not _is_ascii_hex_64(bundle._bound_config_digest)
        or not _is_ascii_hex_64(bundle._decision_seal_ref)
        or not _is_ascii_hex_64(bundle._full_payload_digest)
        or not bound_cons_objs
    ):
        raise OptionsError(
            "Bundle thiếu bằng chứng ràng buộc/kế hoạch hợp lệ tại thời điểm chạy Decision Engine — chặn xuất"
        )
    _verify_constraints_safety_coverage(
        [o.metrics for o in all_bundle_opts],
        bound_cons_objs,
        bundle.config_version,
    )

    export_chain = target_upstream | {artifact_id, src_aid} | expected_upstream
    hist_fn = getattr(review_graph, "history_digest", None)
    cur_prefix_digest = (
        hist_fn(bundle._graph_event_prefix_len)
        if (callable(hist_fn) and bundle._graph_event_prefix_len >= 0)
        else None
    )
    if (
        not _is_ascii_hex_64(bundle._graph_event_prefix_digest)
        or not _is_ascii_hex_64(cur_prefix_digest)
        or not hmac.compare_digest(bundle._graph_event_prefix_digest, cur_prefix_digest)
    ):
        raise OptionsError(
            "Lịch sử ReviewGraph không khớp với lịch sử lúc dựng bundle (phát hiện replay từ đồ thị khác) — chặn xuất"
        )
    inv_fn = getattr(review_graph, "has_invalidating_events_since", None)
    if callable(inv_fn) and inv_fn(bundle._graph_event_prefix_len, export_chain):
        raise OptionsError(
            "ReviewGraph đã có sự kiện chỉnh sửa/tăng phiên bản/từ chối sau khi dựng bundle — cần dựng và duyệt lại"
        )

    bump_ns_fn = getattr(review_graph, "latest_version_bump_ns", None)
    latest_bump_ns = bump_ns_fn(export_chain) if callable(bump_ns_fn) else None
    if latest_bump_ns is not None and bundle._decision_decided_ns <= latest_bump_ns:
        raise OptionsError(
            "DecisionResult của bundle đã lỗi thời so với bước new_version() trên ReviewGraph — chặn xuất"
        )

    expected_anchors, anchors_valid = _collect_graph_anchors(
        review_graph,
        src_aid,
        bundle.source_artifact_version,
        bundle.upstream_versions,
        bundle._downstream_decision_versions,
    )
    if not anchors_valid or not _is_ascii_hex_64(bundle._provenance_seal):
        raise OptionsError(
            "Bundle thiếu hoặc không xác minh được dấu niêm phong nguồn gốc trên ReviewGraph — chặn xuất"
        )
    expected_seal = _compute_bundle_provenance_seal(
        ordering_rule=bundle.ordering_rule,
        disclaimer=bundle.disclaimer,
        config_version=bundle.config_version,
        no_feasible=bundle.no_feasible,
        mode=bundle.mode,
        presented_order=bundle.presented_order,
        pareto_options=bundle.pareto_options,
        dominated_options=bundle.dominated_options,
        rejected_options=bundle.rejected_options,
        source_artifact_id=src_aid,
        source_artifact_version=bundle.source_artifact_version,
        upstream_versions=bundle.upstream_versions,
        downstream_decision_versions=bundle._downstream_decision_versions,
        bound_config_digest=bundle._bound_config_digest,
        bound_constraints=bundle._bound_constraints,
        decision_provenance_ok=bundle._decision_provenance_ok,
        decision_decided_ns=bundle._decision_decided_ns,
        decision_seal_ref=bundle._decision_seal_ref,
        graph_event_prefix_len=bundle._graph_event_prefix_len,
        graph_event_prefix_digest=bundle._graph_event_prefix_digest,
        graph_nonce=str(getattr(review_graph, "_graph_nonce", "")),
        graph_anchors=expected_anchors,
        full_payload_digest=bundle._full_payload_digest,
    )
    if not hmac.compare_digest(bundle._provenance_seal, expected_seal):
        raise OptionsError(
            "Bundle không khớp dấu niêm phong nội dung/phiên bản đã duyệt trên ReviewGraph "
            "(phát hiện sửa phiên bản hoặc dữ liệu cũ chưa duyệt lại) — chặn xuất"
        )
    if bundle.mode == "clinician":
        recomputed_full = _compute_reviewed_payload_digest(
            options=bundle.pareto_options + bundle.dominated_options + tuple(sorted(bundle.rejected_options, key=lambda o: o.candidate_id)),
            ordering_rule=bundle.ordering_rule,
            config_version=bundle.config_version,
            bound_config_digest=bundle._bound_config_digest,
        )
        if not hmac.compare_digest(recomputed_full, bundle._full_payload_digest):
            raise OptionsError(
                "Nội dung phương án trong bundle không khớp băm gốc đã niêm phong — chặn xuất"
            )

    bind_chain_fn = getattr(review_graph, "bind_chain_decision", None)
    if callable(bind_chain_fn) and not bind_chain_fn(
        artifact_id,
        decision_kinds=_VALID_DECISION_ARTIFACT_KINDS,
        payload_digest=bundle._full_payload_digest,
        approved_scope=bundle.presented_order,
        decision_seal=bundle._decision_seal_ref,
        decided_ns=bundle._decision_decided_ns,
        mode="export",
    ):
        raise OptionsError(
            f"Nội dung hoặc phạm vi phương án xuất không khớp bản đã phê duyệt cho ({artifact_id!r}, v{target_art.version}) — chặn xuất"
        )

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
