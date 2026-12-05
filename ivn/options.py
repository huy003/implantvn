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

import math
from dataclasses import dataclass
from decimal import Decimal
from typing import Any, Sequence

from ivn.decision.engine import DecisionResult
from ivn.decision.model import Candidate, _is_ai, _json_safe_value
from ivn.review import ALLOWED as _REVIEW_STATES
from ivn.review import ReviewGraph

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
    if isinstance(value, dict):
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
    art = review_graph.a[artifact_id]
    if art.state == "edited_by_clinician":
        return True
    start_idx = 0
    version_marker = f"new version {art.version}"
    for idx in range(len(review_graph.log) - 1, -1, -1):
        ev = review_graph.log[idx]
        if ev.get("artifact") != artifact_id:
            continue
        note = ev.get("note", "")
        if note == "create" or note == version_marker:
            start_idx = idx
            break
    for ev in review_graph.log[start_idx:]:
        if ev.get("artifact") == artifact_id and ev.get("to") == "edited_by_clinician":
            return True
    return False


def _verify_human_approval(review_graph: ReviewGraph, artifact_id: str) -> None:
    """Fail closed trừ khi ``can_render(artifact_id)`` là True và không có AI/agent duyệt."""
    state = _get_artifact_state(review_graph, artifact_id)
    try:
        can_render = bool(review_graph.can_render(artifact_id))
        upstream_ids = review_graph.upstream(artifact_id)
    except KeyError as exc:
        raise OptionsError(
            f"Đồ thị ReviewGraph bị hỏng (thiếu phụ thuộc upstream của {artifact_id!r}): {exc}"
        ) from exc

    if not can_render:
        unapproved_upstream = sorted(
            dep for dep in upstream_ids
            if review_graph.a[dep].state != "approved"
        )
        if state != "approved":
            raise OptionsError(
                f"Artifact {artifact_id!r} đang ở trạng thái {state!r}, chưa được bác sĩ duyệt (cần 'approved')"
            )
        raise OptionsError(
            f"Artifact {artifact_id!r} bị chặn do upstream chưa ở trạng thái 'approved': {unapproved_upstream}"
        )

    chain = upstream_ids | {artifact_id}
    for aid in sorted(chain):
        art = review_graph.a[aid]
        if art.state != "approved":
            raise OptionsError(
                f"Artifact {aid!r} trong chuỗi phụ thuộc của {artifact_id!r} không ở trạng thái 'approved'"
            )
        # Kiểm tra người duyệt gần nhất trong nhật ký ReviewGraph (chặn mọi danh tính AI/agent).
        for ev in reversed(review_graph.log):
            if ev.get("artifact") == aid and ev.get("to") == "approved":
                if ev.get("from") is not None and _is_ai(ev.get("by")):
                    raise OptionsError(
                        f"Artifact {aid!r} bị từ chối: tác nhân {ev.get('by')!r} không phải bác sĩ duyệt hợp lệ"
                    )
                break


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

    for dom_target, dominators in result.dominated_by.items():
        if dom_target not in seen_fronts:
            raise OptionsError(f"dominated_by chứa khóa không nằm trong presented: {dom_target!r}")
        if not isinstance(dominators, (list, tuple)):
            raise OptionsError(f"dominated_by[{dom_target!r}] phải là danh sách")
        for dom_id in dominators:
            _require_non_empty_str(dom_id, f"dominated_by[{dom_target!r}] item")
            if dom_id not in seen_fronts:
                raise OptionsError(
                    f"dominated_by[{dom_target!r}] tham chiếu phương án không hợp lệ: {dom_id!r}"
                )
            if dom_id == dom_target:
                raise OptionsError(f"Phương án {dom_target!r} không thể tự trội hơn chính nó")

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

    result_ids = seen_fronts | rejected_ids
    cand_ids = set(cand_map.keys())
    missing = sorted(result_ids - cand_ids)
    if missing:
        raise OptionsError(f"Thiếu Candidate tương ứng cho các ID trong DecisionResult: {missing}")
    extra = sorted(cand_ids - result_ids)
    if extra:
        raise OptionsError(f"Danh sách candidates thừa ID không có trong DecisionResult: {extra}")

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

        if not isinstance(self.plan, dict):
            raise OptionsError("PresentedOption.plan phải là dict")
        if not isinstance(self.metrics, dict):
            raise OptionsError("PresentedOption.metrics phải là dict")
        if not isinstance(self.review_status, str) or self.review_status not in _REVIEW_STATES:
            raise OptionsError(f"PresentedOption.review_status không hợp lệ: {self.review_status!r}")
        if not isinstance(self.clinician_edited, bool):
            raise OptionsError("PresentedOption.clinician_edited phải là bool")

        safe_plan = _deep_json_safe(self.plan, f"PresentedOption({self.candidate_id}).plan")
        safe_metrics = _deep_json_safe(self.metrics, f"PresentedOption({self.candidate_id}).metrics")
        object.__setattr__(self, "plan", safe_plan)
        object.__setattr__(self, "metrics", safe_metrics)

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


def build_option_presentation(
    result: DecisionResult,
    candidates: list[Candidate],
    review_graph: ReviewGraph,
    *,
    artifact_id: str = "implant_candidates",
    mode: str = "clinician",
    approved_option_ids: tuple[str, ...] | None = None,
) -> OptionPresentationBundle:
    """Dựng gói trình bày phương án từ ``DecisionResult`` + ``candidates`` qua cổng ``ReviewGraph``.

    - ``mode="clinician"``: hiển thị đủ 3 vùng (``pareto_options``, ``dominated_options``,
      ``rejected_options``) đúng nguyên thứ tự ``result.fronts`` / ``result.presented``.
    - ``mode="patient"``: fail closed (``OptionsError``) trừ khi ``review_graph.can_render(artifact_id)``
      là ``True`` (toàn chuỗi upstream đã được bác sĩ duyệt, không bị ``superseded``); ẩn hoàn toàn
      ``rejected_options`` và chỉ xuất các phương án khả thi đã duyệt (hoặc lọc theo
      ``approved_option_ids`` nhưng vẫn bảo toàn nguyên thứ tự từ engine, không xếp hạng lại).
    """
    if mode not in VALID_MODES:
        raise OptionsError(f"mode không hợp lệ: {mode!r}; chỉ chấp nhận {VALID_MODES}")

    cand_map, ordering_rule = _validate_result_and_candidates(result, candidates)
    review_status = _get_artifact_state(review_graph, artifact_id)
    clinician_edited = _is_clinician_edited(review_graph, artifact_id)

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
) -> list[dict[str, Any]]:
    """Xuất danh sách phương án sạch sẵn sàng cho ``ivn.cost`` / báo cáo sau khi ``ivn.review`` xác thực duyệt.

    Fail closed (``OptionsError``) nếu ``review_graph.can_render(artifact_id)`` là ``False``,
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

    artifact_edited = _is_clinician_edited(review_graph, artifact_id)
    exported: list[dict[str, Any]] = []
    for opt in feasible_options:
        if opt.review_status in ("rejected", "superseded"):
            raise OptionsError(
                f"Không thể xuất phương án {opt.candidate_id!r} mang trạng thái nguồn {opt.review_status!r}"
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
