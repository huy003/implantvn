"""9-step Vietnamese clinical workflow gate wrapping ``ivn.review.ReviewGraph``.

Enforces WP03_slicer_shell_SPEC.md sections 3.2 - 3.4:
- Maps 9 clinical steps to the 13 dependency-ordered artifacts in ReviewGraph.
- AI/agent identities can NEVER approve artifacts.
- Clinician edits mark provenance ``[Bác sĩ đã sửa]`` vs ``[AI tạo]``, and
  ``new_version`` propagates ``superseded`` downstream automatically.
- Patient Consultation mode is strictly fail-closed until ``approved_plan`` and
  all its upstream artifacts are ``approved``.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union

from ivn.decision.model import _AI_EXACT_TOKENS
from ivn.phi_f06_guard import _CONFUSABLE_MAP
from ivn.review import Artifact, ReviewError, ReviewGraph

_COMBINING_OR_FORMAT_CATS = frozenset({"Cf", "Mn", "Mc", "Me"})
_ACTOR_CONFUSABLE_MAP: Dict[int, int] = {
    **_CONFUSABLE_MAP,
    **str.maketrans({"\u03f2": "c", "\u03f9": "C", "\u0431": "b", "\u0433": "g", "\u050d": "g"}),
}
_VIETNAMESE_HUMAN_SYLLABLES = frozenset({
    "ái", "ài", "ải", "ãi", "ại",
    "bót", "bòt", "bỏt", "bõt", "bọt",
    "bôt", "bốt", "bồt", "bổt", "bỗt", "bột",
    "bơt", "bớt", "bờt", "bởt", "bỡt", "bợt",
    "nán", "nàn", "nản", "nãn", "nạn",
    "năn", "nắn", "nằn", "nẳn", "nẵn", "nặn",
    "nân", "nấn", "nần", "nẩn", "nẫn", "nận",
})
_AI_GATE_TOKENS = _AI_EXACT_TOKENS | {"automated"}
_AI_GATE_VERSIONED = re.compile(
    r"(?:%s)\d\w*" % "|".join(sorted(_AI_GATE_TOKENS - {"none", "null", "nan"}, key=len, reverse=True))
)
_AI_DOTTED_RE = re.compile(
    r"(?<![^\W_])(?:a\s*\.\s*i|l\s*\.\s*l\s*\.\s*m)\.?(?![^\W_])",
    re.IGNORECASE,
)
_AI_REASONING_RE = re.compile(
    r"(?<![^\W_])o[134](?:[-_.]?(?:preview|mini|pro))(?![^\W_])",
    re.IGNORECASE,
)

CLINICAL_DISCLAIMER_VI = "NGHIÊN CỨU NỘI BỘ — KHÔNG DÙNG ĐIỀU TRỊ THẬT"

PATHWAYS = ("mandible", "maxilla", "both")


class WorkflowGateError(ReviewError):
    """Raised when a workflow gate invariant or actor check fails."""


def _clean_actor_text(text: str) -> str:
    """Normalize NFKC (preserving precomposed Vietnamese Lu/Ll letters) and strip Cf/Mn/Mc/Me marks."""
    return "".join(
        ch for ch in unicodedata.normalize("NFKC", text)
        if unicodedata.category(ch) not in _COMBINING_OR_FORMAT_CATS
    )


def _actor_tokens(name: str) -> Iterable[str]:
    cleaned = _clean_actor_text(name)
    for word in re.findall(r"[^\W_]+", cleaned):  # Unicode alphanumerics after uncomposed mark strip
        # Retain the whole word for mixed case (CoDeX), and split both
        # deskCodex6 and BSAssistant12 while the case boundaries still exist.
        yield word
        start = 0
        for i in range(1, len(word)):
            if word[i].isupper() and (
                word[i - 1].islower() or word[i - 1].isdigit()
                or (word[i - 1].isupper() and word[i + 1:i + 2].islower())
            ):
                yield word[start:i]
                start = i
        if start:
            yield word[start:]


def is_ai_actor(actor: Optional[str]) -> bool:
    """Return True if *actor* is empty, non-plain-str, system, or an AI/agent identity."""
    if type(actor) is not str:
        return True
    name = _clean_actor_text(actor)
    mapped_name = name.translate(_ACTOR_CONFUSABLE_MAP)
    name_ascii = "".join(
        ch for ch in unicodedata.normalize("NFD", mapped_name)
        if unicodedata.category(ch) not in _COMBINING_OR_FORMAT_CATS
    ).translate(_ACTOR_CONFUSABLE_MAP)
    if (
        _AI_DOTTED_RE.search(mapped_name) is not None
        or _AI_DOTTED_RE.search(name_ascii) is not None
        or _AI_REASONING_RE.search(mapped_name) is not None
        or _AI_REASONING_RE.search(name_ascii) is not None
    ):
        return True
    identified = False
    for token in _actor_tokens(mapped_name):
        identified = True
        # Dotted capital I folds to two code points. Keep Vietnamese diacritics on "Ái"/"Bột"/"Nân".
        folded = token.casefold().replace("i\u0307", "i")
        stem = re.sub(r"\d+$", "", folded)
        if (
            folded in _AI_GATE_TOKENS
            or (stem and stem in _AI_GATE_TOKENS)
            or _AI_GATE_VERSIONED.fullmatch(folded) is not None
            or folded.startswith(("agent", "subagent"))
        ):
            return True
        if folded in _VIETNAMESE_HUMAN_SYLLABLES or (stem and stem in _VIETNAMESE_HUMAN_SYLLABLES):
            continue
        stripped = "".join(
            ch for ch in unicodedata.normalize("NFD", folded)
            if unicodedata.category(ch) not in _COMBINING_OR_FORMAT_CATS
        ).translate(_ACTOR_CONFUSABLE_MAP)
        stripped_stem = re.sub(r"\d+$", "", stripped)
        if (
            stripped in _AI_GATE_TOKENS
            or (stripped_stem and stripped_stem in _AI_GATE_TOKENS)
            or _AI_GATE_VERSIONED.fullmatch(stripped) is not None
            or stripped.startswith(("agent", "subagent"))
        ):
            return True
    return not identified


def assert_human_clinician(actor: Optional[str], action: str = "duyệt") -> str:
    """Fail closed if *actor* is not an exact plain-``str`` identified human clinician."""
    if type(actor) is not str or is_ai_actor(actor):
        shown = actor if type(actor) is str else f"<{type(actor).__name__}>"
        raise WorkflowGateError(f"AI/agent không được phép {action}: actor={shown!r}")
    return str.__str__(actor).strip()


@dataclass(frozen=True)
class StepSpec:
    """Static definition of one step in the 9-step Vietnamese workflow."""

    index: int
    title_vi: str
    f_codes: Tuple[str, ...]
    artifacts: Tuple[str, ...]
    gate_note_vi: str


@dataclass(frozen=True)
class StepStatus:
    """Live status snapshot of a workflow step."""

    index: int
    title_vi: str
    f_codes: Tuple[str, ...]
    unlocked: bool
    state: str
    state_label_vi: str
    provenance_badge: str
    artifacts: Tuple[str, ...]
    blocked_reasons: Tuple[str, ...]
    superseded_warning: Optional[str]
    clinician_edited: bool


STEPS: Tuple[StepSpec, ...] = (
    StepSpec(
        index=1,
        title_vi="Nhập hồ sơ ca & QC đầu vào",
        f_codes=("F01",),
        artifacts=("case_intake",),
        gate_note_vi="Kiểm tra quyền mục đích, DICOM PHI và chất lượng mesh.",
    ),
    StepSpec(
        index=2,
        title_vi="Pano & Vị trí mất răng FDI",
        f_codes=("F02", "F03"),
        artifacts=("fdi_site",),
        gate_note_vi="Không dùng pano để đo chiều rộng ngoài–trong.",
    ),
    StepSpec(
        index=3,
        title_vi="Phân đoạn giải phẫu 3D",
        f_codes=("F04",),
        artifacts=("anatomy_bone", "anatomy_teeth", "anatomy_canal", "anatomy_sinus"),
        gate_note_vi="Gate A: duyệt xương, răng kề và canal (R46) hoặc xoang (R16).",
    ),
    StepSpec(
        index=4,
        title_vi="Ghép IOS – CBCT – Bite",
        f_codes=("F07",),
        artifacts=("registration",),
        gate_note_vi="Gate B: kiểm định rigid transform qua ivn.frames và rà ≥3 vùng.",
    ),
    StepSpec(
        index=5,
        title_vi="Đo xương & Chất lượng xương định tính",
        f_codes=("F05", "F06"),
        artifacts=("bone_measurements", "bone_quality_form"),
        gate_note_vi="Chỉ số đo từ LabelMap đã duyệt; cấm xuất D1–D4/HU.",
    ),
    StepSpec(
        index=6,
        title_vi="Thiết kế mão ảo & Khớp cắn tĩnh",
        f_codes=("F08",),
        artifacts=("prosthetic_plan",),
        gate_note_vi="Tiếp xúc tĩnh trên bite scan — không đại diện khớp cắn động.",
    ),
    StepSpec(
        index=7,
        title_vi="Ứng viên Implant, Thiếu xương & Mô phỏng ghép",
        f_codes=("F09", "F10", "F11"),
        artifacts=("implant_candidates", "augmentation_plan"),
        gate_note_vi="Gate C/D: xác nhận phương án ứng viên và ghép/không ghép.",
    ),
    StepSpec(
        index=8,
        title_vi="So sánh phương án & Chốt kế hoạch",
        f_codes=("F12", "F13"),
        artifacts=("approved_plan",),
        gate_note_vi="So sánh các phương án ứng viên và chốt kế hoạch trước khi xuất báo cáo.",
    ),
    StepSpec(
        index=9,
        title_vi="Tư vấn & Xuất báo cáo tiếng Việt",
        f_codes=("F14",),
        artifacts=("report_bundle",),
        gate_note_vi="Chỉ mở khi toàn bộ chuỗi upstream đã approved.",
    ),
)

_STATE_LABELS_VI: Dict[str, str] = {
    "blocked": "Bị khóa",
    "draft_ai": "Nháp",
    "edited_by_clinician": "Bác sĩ đã sửa",
    "under_review": "Đang rà soát",
    "approved": "Đã duyệt",
    "rejected": "Từ chối",
    "superseded": "Lỗi thời",
}


def build_review_graph(pathway: str = "mandible") -> ReviewGraph:
    """Create the dependency-ordered ``ReviewGraph`` for *pathway*.

    For a single clinical pathway (``"mandible"`` for R46 or ``"maxilla"`` for R16),
    this constructs the 13 artifacts defined in ``WP03_slicer_shell_SPEC.md``.
    If ``pathway == "both"``, both ``anatomy_canal`` and ``anatomy_sinus`` are included.
    """
    if pathway not in PATHWAYS:
        raise WorkflowGateError(f"pathway không hợp lệ: {pathway!r}, phải thuộc {PATHWAYS}")

    g = ReviewGraph()
    g.add(Artifact("case_intake", "intake", depends_on=[]))
    g.add(Artifact("fdi_site", "fdi_site", depends_on=["case_intake"]))
    g.add(Artifact("anatomy_bone", "segmentation", depends_on=["fdi_site"]))
    g.add(Artifact("anatomy_teeth", "segmentation", depends_on=["fdi_site"]))

    bone_meas_deps: List[str] = ["anatomy_bone", "registration"]
    if pathway in ("mandible", "both"):
        g.add(Artifact("anatomy_canal", "segmentation", depends_on=["fdi_site"]))
        bone_meas_deps.append("anatomy_canal")
    if pathway in ("maxilla", "both"):
        g.add(Artifact("anatomy_sinus", "segmentation", depends_on=["fdi_site"]))
        bone_meas_deps.append("anatomy_sinus")

    g.add(Artifact("registration", "registration", depends_on=["anatomy_teeth", "case_intake"]))
    g.add(Artifact("bone_measurements", "measurement", depends_on=bone_meas_deps))
    g.add(Artifact("bone_quality_form", "clinician_form", depends_on=["anatomy_bone"]))
    g.add(Artifact("prosthetic_plan", "prosthetic", depends_on=["registration", "fdi_site"]))
    g.add(
        Artifact(
            "implant_candidates",
            "decision_proposal",
            depends_on=["prosthetic_plan", "bone_measurements", "bone_quality_form"],
        )
    )
    g.add(Artifact("augmentation_plan", "augmentation", depends_on=["implant_candidates"]))
    g.add(
        Artifact(
            "approved_plan",
            "decision_approved",
            depends_on=["implant_candidates", "augmentation_plan"],
        )
    )
    g.add(Artifact("report_bundle", "report", depends_on=["approved_plan"]))
    return g


class WorkflowGate:
    """Facade over ``ivn.review.ReviewGraph`` driving the 9-step Slicer shell."""

    def __init__(self, pathway: str = "mandible", graph: Optional[ReviewGraph] = None) -> None:
        if pathway not in PATHWAYS:
            raise WorkflowGateError(f"pathway không hợp lệ: {pathway!r}")
        self.pathway = pathway
        self.graph: ReviewGraph = graph if graph is not None else build_review_graph(pathway)
        self._intake_block_reasons: List[str] = []
        self._read_only_mode: bool = False
        self._preview_mode: bool = False

    def set_intake_blocked(self, reasons: Sequence[str]) -> None:
        """Fail-closed lock on Step 1..9 when DICOM PHI, integrity, or mesh QC fails."""
        if isinstance(reasons, (str, bytes)) or not isinstance(reasons, Sequence):
            raise WorkflowGateError("Lý do khóa QC đầu vào phải là danh sách chuỗi")
        if len(reasons) == 0:
            self._intake_block_reasons = []
            return
        cleaned = [str(r).strip() for r in reasons if isinstance(r, str) and r.strip()]
        if not cleaned:
            raise WorkflowGateError("Cần ít nhất một lý do không rỗng để khóa QC đầu vào (BLOCKED)")
        self._intake_block_reasons = cleaned

    def clear_intake_blocked(self) -> None:
        self._intake_block_reasons = []

    @property
    def is_intake_blocked(self) -> bool:
        return len(self._intake_block_reasons) > 0

    def set_read_only_mode(self, enabled: bool) -> None:
        """Toggle read-only patient consultation lock on ReviewGraph mutations."""
        self._read_only_mode = bool(enabled)

    @property
    def is_read_only(self) -> bool:
        return self._read_only_mode

    def set_preview_mode(self, enabled: bool) -> None:
        """Toggle preview-only (demo) lock against unintended ReviewGraph mutations."""
        self._preview_mode = bool(enabled)

    @property
    def is_preview_mode(self) -> bool:
        return self._preview_mode

    def _require_mutable(self, action: str, *, allow_preview: bool = False) -> None:
        if self.is_intake_blocked:
            raise WorkflowGateError("Hồ sơ ca đang bị khóa QC đầu vào (BLOCKED)")
        if self._read_only_mode:
            raise WorkflowGateError(f"Chế độ tư vấn bệnh nhân chỉ cho phép xem: không được {action}")
        if not allow_preview and self._preview_mode:
            raise WorkflowGateError(f"Chế độ Trải nghiệm (demo) không được thay đổi ReviewGraph ({action})")

    def step_spec(self, step_idx: int) -> StepSpec:
        if isinstance(step_idx, bool) or not isinstance(step_idx, int) or not 1 <= step_idx <= len(STEPS):
            raise WorkflowGateError(f"Bước không hợp lệ: {step_idx!r} (chỉ có 1..{len(STEPS)})")
        return STEPS[step_idx - 1]

    def _expected_step_artifacts(self, step_idx: int) -> Tuple[str, ...]:
        spec = self.step_spec(step_idx)
        if step_idx != 3:
            return spec.artifacts
        expected: List[str] = ["anatomy_bone", "anatomy_teeth"]
        if self.pathway in ("mandible", "both"):
            expected.append("anatomy_canal")
        if self.pathway in ("maxilla", "both"):
            expected.append("anatomy_sinus")
        return tuple(expected)

    def _missing_step_artifacts(self, step_idx: int) -> Tuple[str, ...]:
        return tuple(aid for aid in self._expected_step_artifacts(step_idx) if aid not in self.graph.a)

    def step_artifacts(self, step_idx: int) -> Tuple[str, ...]:
        return tuple(aid for aid in self._expected_step_artifacts(step_idx) if aid in self.graph.a)

    def _step_upstream_deps(self, step_idx: int) -> List[str]:
        missing = self._missing_step_artifacts(step_idx)
        if missing:
            raise WorkflowGateError(f"Bước {step_idx} thiếu artifact bắt buộc: {list(missing)}")
        aids = self._expected_step_artifacts(step_idx)
        aid_set = set(aids)
        deps: set = set()
        for aid in aids:
            try:
                deps.update(self.graph.upstream(aid) - aid_set)
            except (ReviewError, KeyError) as exc:
                raise WorkflowGateError(f"Thiếu artifact upstream bắt buộc của {aid!r}: {exc}") from exc
        return sorted(deps)

    def can_open_step(self, step_idx: int) -> bool:
        """Return True iff Step *step_idx* has all required artifacts and approved upstream gates."""
        self.step_spec(step_idx)
        if self.is_intake_blocked or self._missing_step_artifacts(step_idx):
            return False
        if step_idx == 1:
            return True
        try:
            deps = self._step_upstream_deps(step_idx)
        except (ReviewError, KeyError):
            return False
        return all(d in self.graph.a and self.graph.a[d].state == "approved" for d in deps)

    def _blocked_reasons_for_step(self, step_idx: int) -> Tuple[str, ...]:
        reasons: List[str] = []
        if self.is_intake_blocked:
            reasons.extend(self._intake_block_reasons)
        missing = self._missing_step_artifacts(step_idx)
        for aid in missing:
            reasons.append(f"thiếu artifact bắt buộc '{aid}'")
        if step_idx > 1 and not missing:
            try:
                deps = self._step_upstream_deps(step_idx)
            except ReviewError as exc:
                reasons.append(str(exc))
            else:
                for dep in deps:
                    if dep not in self.graph.a:
                        reasons.append(f"thiếu artifact upstream bắt buộc '{dep}'")
                        continue
                    st = self.graph.a[dep].state
                    if st != "approved":
                        reasons.append(f"{dep} đang ở trạng thái '{st}' (cần 'approved')")
        return tuple(reasons)

    def _current_version_edited(self, artifact_id: str) -> bool:
        art = self.graph.a[artifact_id]
        if art.state == "edited_by_clinician":
            return True
        # Walk backwards in ReviewGraph.log to the start of the current version
        start_idx = 0
        version_marker = f"new version {art.version}"
        for idx in range(len(self.graph.log) - 1, -1, -1):
            ev = self.graph.log[idx]
            if ev.get("artifact") != artifact_id:
                continue
            note = ev.get("note", "")
            if note == "create" or note == version_marker:
                start_idx = idx
                break
        for ev in self.graph.log[start_idx:]:
            if ev.get("artifact") == artifact_id and ev.get("to") == "edited_by_clinician":
                return True
        return False

    def provenance_badge(self, artifact_id: str) -> str:
        """Return provenance tag ``[AI tạo]``, ``[Bác sĩ đã sửa]``, or ``[Bác sĩ nhập]``."""
        if artifact_id not in self.graph.a:
            raise WorkflowGateError(f"Không tìm thấy artifact: {artifact_id!r}")
        if self._current_version_edited(artifact_id):
            return "[Bác sĩ đã sửa]"
        return "[AI tạo]"

    def step_status(self, step_idx: int) -> StepStatus:
        """Compute full UI status snapshot for step *step_idx* (1..9)."""
        spec = self.step_spec(step_idx)
        aids = self.step_artifacts(step_idx)
        unlocked = self.can_open_step(step_idx)
        blocked_reasons = self._blocked_reasons_for_step(step_idx)
        states = [self.graph.a[aid].state for aid in aids]
        edited = any(self._current_version_edited(aid) for aid in aids)

        superseded_warning: Optional[str] = None
        if "superseded" in states:
            superseded_warning = (
                f"Dữ liệu đầu vào bước trước đã thay đổi — Bước {step_idx} đã lỗi thời "
                "(superseded), cần tính lại và duyệt lại."
            )

        if "superseded" in states:
            agg_state = "superseded"
        elif not unlocked:
            agg_state = "blocked"
        elif "rejected" in states:
            agg_state = "rejected"
        elif states and all(s == "approved" for s in states):
            agg_state = "approved"
        elif "edited_by_clinician" in states:
            agg_state = "edited_by_clinician"
        elif "under_review" in states:
            agg_state = "under_review"
        else:
            agg_state = "draft_ai"

        badge = "[Bác sĩ đã sửa]" if edited else "[AI tạo]"
        return StepStatus(
            index=spec.index,
            title_vi=spec.title_vi,
            f_codes=spec.f_codes,
            unlocked=unlocked,
            state=agg_state,
            state_label_vi=_STATE_LABELS_VI[agg_state],
            provenance_badge=badge,
            artifacts=aids,
            blocked_reasons=blocked_reasons,
            superseded_warning=superseded_warning,
            clinician_edited=edited,
        )

    def all_step_statuses(self) -> List[StepStatus]:
        return [self.step_status(s.index) for s in STEPS]

    def begin_review(self, artifact_id: str, actor: str, note: str = "") -> None:
        """Transition *artifact_id* to ``under_review`` by a human clinician."""
        clinician = assert_human_clinician(actor, action="bắt đầu rà soát")
        self._require_mutable("bắt đầu rà soát", allow_preview=True)
        if artifact_id not in self.graph.a:
            raise WorkflowGateError(f"Không tìm thấy artifact: {artifact_id!r}")
        self.graph.transition(artifact_id, "under_review", by=clinician, note=note)

    def _approve_single(self, artifact_id: str, clinician: str, note: str = "") -> None:
        if artifact_id not in self.graph.a:
            raise WorkflowGateError(f"Không tìm thấy artifact: {artifact_id!r}")
        art = self.graph.a[artifact_id]
        if art.state not in ("draft_ai", "edited_by_clinician", "under_review"):
            raise WorkflowGateError(f"{artifact_id}: {art.state} -> approved không hợp lệ")
        try:
            upstream_ids = self.graph.upstream(artifact_id)
        except (ReviewError, KeyError) as exc:
            raise WorkflowGateError(f"{artifact_id}: thiếu artifact upstream bắt buộc {exc}") from exc
        bad = sorted(d for d in upstream_ids if d not in self.graph.a or self.graph.a[d].state != "approved")
        if bad:
            raise WorkflowGateError(f"{artifact_id}: upstream chưa duyệt {bad}")
        saved_state = art.state
        saved_log_len = len(self.graph.log)
        try:
            if art.state in ("draft_ai", "edited_by_clinician"):
                self.graph.transition(artifact_id, "under_review", by=clinician, note=note)
            self.graph.transition(artifact_id, "approved", by=clinician, note=note)
        except Exception:
            art.state = saved_state
            del self.graph.log[saved_log_len:]
            raise

    def approve_step(
        self,
        artifact_or_step: Union[str, int],
        actor: str,
        note: str = "",
    ) -> None:
        """Approve a single artifact ID or all artifacts in step *step_idx* atomically.

        Strictly rejects AI/agent actors and unapproved upstream dependencies.
        For a step index, pre-validates EVERY artifact in the step before mutating
        any artifact state or audit log entry (CS-6).
        """
        clinician = assert_human_clinician(actor, action="duyệt bước")
        self._require_mutable("duyệt bước", allow_preview=True)

        if isinstance(artifact_or_step, int) and not isinstance(artifact_or_step, bool):
            missing = self._missing_step_artifacts(artifact_or_step)
            if missing:
                raise WorkflowGateError(f"Bước {artifact_or_step} thiếu artifact bắt buộc: {list(missing)}")
            if not self.can_open_step(artifact_or_step):
                reasons = "; ".join(self._blocked_reasons_for_step(artifact_or_step))
                raise WorkflowGateError(f"Bước {artifact_or_step} đang bị khóa: {reasons}")
            aids = self._expected_step_artifacts(artifact_or_step)
            will_be_approved = {aid for aid, art in self.graph.a.items() if art.state == "approved"}
            for aid in aids:
                art = self.graph.a[aid]
                if art.state == "approved":
                    continue
                if art.state not in ("draft_ai", "edited_by_clinician", "under_review"):
                    raise WorkflowGateError(f"{aid}: {art.state} -> approved không hợp lệ")
                try:
                    upstream_ids = self.graph.upstream(aid)
                except (ReviewError, KeyError) as exc:
                    raise WorkflowGateError(f"{aid}: thiếu artifact upstream bắt buộc {exc}") from exc
                bad = sorted(d for d in upstream_ids if d not in will_be_approved)
                if bad:
                    raise WorkflowGateError(f"{aid}: upstream chưa duyệt {bad}")
                will_be_approved.add(aid)
            saved_states = {aid: self.graph.a[aid].state for aid in aids}
            saved_log_len = len(self.graph.log)
            try:
                for aid in aids:
                    if self.graph.a[aid].state != "approved":
                        self._approve_single(aid, clinician, note=note)
            except Exception:
                for aid, st in saved_states.items():
                    self.graph.a[aid].state = st
                del self.graph.log[saved_log_len:]
                raise
            return

        self._approve_single(artifact_or_step, clinician, note=note)

    def reject_step(self, artifact_id: str, actor: str, note: str = "") -> None:
        """Reject *artifact_id* as a human clinician."""
        clinician = assert_human_clinician(actor, action="từ chối")
        self._require_mutable("từ chối")
        if artifact_id not in self.graph.a:
            raise WorkflowGateError(f"Không tìm thấy artifact: {artifact_id!r}")
        self.graph.transition(artifact_id, "rejected", by=clinician, note=note)

    def mark_clinician_edited(
        self,
        artifact_id: str,
        actor: str,
        note: str = "",
    ) -> List[str]:
        """Record a manual clinician edit on *artifact_id*.

        If *artifact_id* is ``draft_ai`` or ``under_review``, transitions in place
        to ``edited_by_clinician`` and returns ``[]``.
        If it is ``approved``, ``rejected``, ``superseded``, or already
        ``edited_by_clinician``, creates a new version via
        ``ReviewGraph.new_version(...)`` which propagates ``superseded``
        downstream and returns the affected downstream artifact IDs.
        """
        clinician = assert_human_clinician(actor, action="chỉnh sửa")
        self._require_mutable("chỉnh sửa")
        if artifact_id not in self.graph.a:
            raise WorkflowGateError(f"Không tìm thấy artifact: {artifact_id!r}")
        art = self.graph.a[artifact_id]
        if art.state in ("draft_ai", "under_review"):
            self.graph.transition(artifact_id, "edited_by_clinician", by=clinician, note=note)
            return []
        return self.graph.new_version(artifact_id, by=clinician, state="edited_by_clinician")

    def _redraft_superseded_downstream(self, artifact_id: str) -> None:
        """Đưa artifact downstream đang 'superseded' về nháp để rà soát lại được.

        ``superseded`` không có chuyển trạng thái đi ra trong ``ReviewGraph`` nên nếu giữ nguyên thì
        chuỗi duyệt kẹt vĩnh viễn sau một lần chỉnh tay. Mỗi artifact trở thành ``draft_ai`` version
        mới (chưa duyệt, phải rà soát đầy đủ); thứ tự theo phụ thuộc của đồ thị.
        """
        downstream = self.graph.downstream(artifact_id)
        for aid in list(self.graph.a):
            if aid in downstream and self.graph.a[aid].state == "superseded":
                self.graph.new_version(aid, by="system", state="draft_ai")

    def record_placement_edit(
        self,
        artifact_id: str,
        actor: str,
        note: str = "bác sĩ chỉnh tay",
    ) -> List[str]:
        """Ghi một lần bác sĩ CHỈNH TAY vị trí/kích thước implant: luôn tạo version MỚI (A10-01).

        Khác ``mark_clinician_edited`` (sửa tại chỗ khi còn nháp), hàm này luôn tăng version để mọi lần
        chỉnh tay có dấu vết riêng cần rà soát → duyệt lại. Artifact downstream thành ``superseded``
        rồi được đưa về nháp (xem ``_redraft_superseded_downstream``). Trả danh sách downstream bị ảnh hưởng.
        """
        clinician = assert_human_clinician(actor, action="chỉnh sửa")
        self._require_mutable("chỉnh sửa", allow_preview=True)
        if artifact_id not in self.graph.a:
            raise WorkflowGateError(f"Không tìm thấy artifact: {artifact_id!r}")
        hit = self.graph.new_version(artifact_id, by=clinician, state="edited_by_clinician")
        self.graph._log(artifact_id, "edited_by_clinician", "edited_by_clinician", note, clinician)
        self._redraft_superseded_downstream(artifact_id)
        return hit

    def record_ai_restore(
        self,
        artifact_id: str,
        actor: str,
        note: str = "khôi phục đề xuất AI",
    ) -> List[str]:
        """Bác sĩ khôi phục đề xuất AI gốc: version mới ``draft_ai`` (huy hiệu [AI tạo]), cần rà soát lại."""
        clinician = assert_human_clinician(actor, action="khôi phục đề xuất AI")
        self._require_mutable("khôi phục đề xuất AI", allow_preview=True)
        if artifact_id not in self.graph.a:
            raise WorkflowGateError(f"Không tìm thấy artifact: {artifact_id!r}")
        hit = self.graph.new_version(artifact_id, by=clinician, state="draft_ai")
        self.graph._log(artifact_id, "draft_ai", "draft_ai", note, clinician)
        self._redraft_superseded_downstream(artifact_id)
        return hit

    def mark_ai_regenerated(self, artifact_id: str) -> List[str]:
        """Create a new ``draft_ai`` version after AI recomputation."""
        self._require_mutable("tạo lại bản nháp AI")
        if artifact_id not in self.graph.a:
            raise WorkflowGateError(f"Không tìm thấy artifact: {artifact_id!r}")
        return self.graph.new_version(artifact_id, by="system", state="draft_ai")

    def can_enter_patient_mode(
        self,
        required_artifacts: Optional[Iterable[str]] = None,
    ) -> bool:
        """Fail-closed check before switching to Patient Consultation mode.

        Requires intake not blocked and ``approved_plan`` (plus all its upstream
        artifacts in ``ReviewGraph``) to be ``approved``.
        """
        if self.is_intake_blocked:
            return False
        targets = tuple(required_artifacts) if required_artifacts is not None else ("approved_plan",)
        if not targets:
            return False
        for aid in targets:
            if aid not in self.graph.a or not self.graph.can_render(aid):
                return False
        return True

    def can_export_report(self) -> bool:
        """Fail-closed check for Step 9 report export."""
        if self.is_intake_blocked or "report_bundle" not in self.graph.a:
            return False
        return self.graph.can_render("report_bundle")

    def is_artifact_approved(self, artifact_id: str) -> bool:
        art = self.graph.a.get(artifact_id)
        return art is not None and art.state == "approved"
