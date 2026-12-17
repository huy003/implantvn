"""Trạng thái duyệt + lan truyền 'superseded' theo đồ thị phụ thuộc artifact.

draft_ai -> under_review -> approved | rejected
draft_ai -> edited_by_clinician -> under_review
Bất kỳ artifact nào đổi version -> mọi artifact phía sau thành superseded.
Report chỉ render khi toàn bộ chuỗi upstream là approved.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import sys
import time
import unicodedata
from dataclasses import dataclass, field
from datetime import datetime, timezone

from ivn.phi_f06_guard import _CONFUSABLE_MAP

ALLOWED = {
    "draft_ai": {"under_review", "edited_by_clinician", "rejected"},
    "edited_by_clinician": {"under_review"},
    "under_review": {"approved", "rejected", "edited_by_clinician"},
    "approved": set(),
    "rejected": set(),
    "superseded": set(),
}


class ReviewError(Exception):
    pass


# Danh tính máy/AI không bao giờ được duyệt/rá soát/từ chối/chỉnh sửa (P2-7, AUDIT-V215 P2-3,
# AUDIT-V250, CS-1, CS-3, V2-138). Đồng bộ ánh xạ homoglyph Cyrillic/Greek + chuẩn hóa NFKC
# + bỏ ký tự ẩn Unicode (Cf) + chặn ký tự điều khiển (Cc/Zl/Zp) + gập chữ I có chấm
# + tách camelCase và mọi dấu phân cách Unicode; không chặn nhầm tên bác sĩ như ``dr.claudette`` hay ``BS. Ái``.
_AI_ACTOR_TOKENS = frozenset({
    "ai", "llm", "bot", "chatbot", "gpt", "chatgpt", "openai", "anthropic",
    "claude", "gemini", "copilot", "codex", "astra", "agent", "subagent", "system",
    "auto", "autogen", "autogpt", "assistant", "neon", "carbon", "hydrogen",
    "antigravity", "deepseek", "llama", "mistral", "sonnet", "opus", "haiku",
    "o1", "o3", "qwen", "grok",
    "none", "null", "nan", "automated",
})
_REVIEW_CONFUSABLE_MAP = {
    **_CONFUSABLE_MAP,
    ord("\u03c3"): ord("s"),
    ord("\u03c2"): ord("s"),
    ord("\u03a3"): ord("S"),
}
# Tên model/tác nhân + hậu tố phiên bản bắt đầu bằng chữ số: codex7, gpt4o, claude3, agent01.
_AI_MODEL_VERSIONED = re.compile(
    r"(?:%s)\d\w*" % "|".join(sorted(_AI_ACTOR_TOKENS - {"none", "null", "nan"}, key=len, reverse=True))
)
_WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)
_TRAILING_DIGITS_RE = re.compile(r"\d+$")
_HUMAN_ONLY_TRANSITIONS = frozenset({"approved", "under_review", "rejected", "edited_by_clinician", "superseded"})
_NEW_VERSION_STATES = frozenset({"edited_by_clinician", "draft_ai"})
_FORBIDDEN_CONTROL_CATS = frozenset({"Cc", "Zl", "Zp", "Cs", "Co", "Cn"})
_FORBIDDEN_ID_CATS = frozenset({"Cc", "Cf", "Zl", "Zp", "Cs", "Co", "Cn"})
_RESERVED_NOTE_RE = re.compile(r"^(?:create|new version [0-9]+|upstream .+ v[0-9]+)\Z")
_REQUIRED_LOG_KEYS = frozenset({"t", "artifact", "from", "to", "by", "note"})
_REQUIRED_EVENT_KEYS = frozenset({"t", "op", "artifact", "version", "from", "to", "by", "note"})
_REQUIRED_CREATE_EVENT_KEYS = _REQUIRED_EVENT_KEYS | frozenset({"kind", "depends_on"})


def _parse_tz_timestamp(value: object) -> datetime | None:
    if type(value) is not str or not value.strip() or value != value.strip():
        return None
    norm = f"{value[:-1]}+00:00" if value.endswith("Z") else value
    try:
        dt = datetime.fromisoformat(norm)
    except ValueError:
        return None
    if dt.tzinfo is None or dt.utcoffset() is None:
        return None
    return dt


def _is_valid_tz_timestamp(value: object) -> bool:
    return _parse_tz_timestamp(value) is not None


class _AuditLogList(list):
    """Danh sách nhật ký giữ đồng bộ cắt rollback hợp lệ từ WorkflowGate/CADCommandStack nhưng phát hiện mọi đột biến ngoài luồng."""

    def __init__(self, owner: "ReviewGraph", items=()) -> None:
        super().__init__(items)
        self._owner = owner

    def __delitem__(self, idx) -> None:
        super().__delitem__(idx)
        caller_co = ""
        try:
            caller_co = sys._getframe(1).f_code.co_name
        except (AttributeError, ValueError):
            caller_co = ""
        if (
            caller_co in ("_apply", "_approve_single", "approve_step")
            and isinstance(idx, slice)
            and idx.stop is None
            and idx.step is None
            and isinstance(self._owner._events, list)
        ):
            del self._owner._events[idx]


def _has_control_chars(text: str) -> bool:
    return any(ord(ch) < 32 or ord(ch) == 127 or unicodedata.category(ch) in _FORBIDDEN_CONTROL_CATS for ch in text)


def _has_forbidden_id_chars(text: str) -> bool:
    return any(ord(ch) < 32 or ord(ch) == 127 or unicodedata.category(ch) in _FORBIDDEN_ID_CATS for ch in text)


def _iter_actor_tokens(text: str):
    for word in _WORD_RE.findall(text):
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


def _has_non_latin_script_letter(text: str) -> bool:
    """Từ chối chữ cái thuộc bảng chữ cái ngoài Latin (vd Greek 'σ', Cyrillic 'а') để chặn homoglyph."""
    for ch in text:
        if unicodedata.category(ch).startswith("L"):
            if "LATIN" not in unicodedata.name(ch, ""):
                return True
    return False


def _strip_invisible(text: str) -> str:
    no_cf = "".join(ch for ch in text if unicodedata.category(ch) != "Cf")
    mapped = no_cf.translate(_REVIEW_CONFUSABLE_MAP)
    nfkc = unicodedata.normalize("NFKC", mapped)
    # Giữ nguyên chữ tiếng Việt đã tổ hợp NFC (vd 'Ái'), chỉ loại dấu tổ hợp dư thừa (Mn/Mc/Me).
    return "".join(ch for ch in nfkc if unicodedata.category(ch) not in ("Mn", "Mc", "Me"))


def actor_tokens(by: str) -> list[str]:
    """Các từ của mã người duyệt sau ánh xạ homoglyph, NFKC, bỏ ký tự định dạng ẩn và tách camelCase."""
    cleaned = _strip_invisible(by)
    return [tok.casefold().replace("i\u0307", "i") for tok in _iter_actor_tokens(cleaned)]


def _is_ai_token(token: str) -> bool:
    stem = _TRAILING_DIGITS_RE.sub("", token)
    return (
        token in _AI_ACTOR_TOKENS
        or (bool(stem) and stem in _AI_ACTOR_TOKENS)
        or _AI_MODEL_VERSIONED.fullmatch(token) is not None
        or token.startswith(("agent", "subagent"))
    )


def is_ai_actor(by: object) -> bool:
    """True nếu ``by`` rỗng/không phải chuỗi, chứa ký tự điều khiển/ngoài Latin, ``system``, hoặc danh tính AI/agent (kể cả tách chữ chấm như ``A.I.``/``C.O.D.E.X.``; fail closed)."""
    if not isinstance(by, str):
        return True
    if _has_control_chars(by) or _has_non_latin_script_letter(by):
        return True
    cleaned = _strip_invisible(by)
    if sum(1 for ch in cleaned if ch.isalpha()) < 2:
        return True  # rỗng, chỉ có chữ số/dấu câu, hoặc < 2 chữ cái không xác định được bác sĩ
    tokens = actor_tokens(by)
    if not tokens:
        return True  # rỗng hoặc chỉ có dấu câu/ký tự ẩn: không phải mã bác sĩ
    if any(_is_ai_token(t) for t in tokens):
        return True
    # Chặn nhãn máy/AI bị tách từng ký tự hoặc mảnh bằng dấu chấm/gạch/khoảng trắng (vd 'A.I.', 'C.O.D.E.X.', 'Co.De.X', 'G.P.T.4o')
    # mà KHÔNG gập dấu tiếng Việt (giữ nguyên tên hợp lệ như 'BS. Ái' và 'dr.claudette').
    raw_words = [w.casefold().replace("i\u0307", "i") for w in _WORD_RE.findall(cleaned)]
    n_words = len(raw_words)
    for i in range(n_words):
        max_j = min(n_words, i + 12)
        for j in range(i + 2, max_j + 1):
            span = raw_words[i:j]
            joined = "".join(span)
            is_single_char_run = all(len(tok) == 1 for tok in span[:-1]) and (
                len(span[-1]) == 1 or (bool(span[-1]) and span[-1][0].isdigit())
            )
            if is_single_char_run and _is_ai_token(joined):
                return True
            if len(joined) >= 3 and _is_ai_token(joined):
                return True
    return False


def _validate_clean_label(value: object, label: str) -> str:
    if not isinstance(value, str) or not value.strip() or value != value.strip() or _has_forbidden_id_chars(value):
        raise ReviewError(f"{label} phải là chuỗi định danh sạch, không rỗng: {value!r}")
    return value


@dataclass
class Artifact:
    id: str
    kind: str
    version: int = 1
    state: str = "draft_ai"
    depends_on: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        _validate_clean_label(self.id, "Artifact.id")
        _validate_clean_label(self.kind, "Artifact.kind")
        if isinstance(self.version, bool) or not isinstance(self.version, int) or self.version < 1:
            raise ReviewError(f"Artifact.version phải là số nguyên >= 1, nhận {self.version!r}")
        if not isinstance(self.state, str) or self.state not in ALLOWED:
            raise ReviewError(f"Artifact.state không hợp lệ: {self.state!r}")
        if not isinstance(self.depends_on, (list, tuple)):
            raise ReviewError(f"Artifact.depends_on phải là danh sách chuỗi, nhận {type(self.depends_on).__name__}")
        clean_deps: list[str] = []
        seen: set[str] = set()
        for dep in self.depends_on:
            _validate_clean_label(dep, f"Artifact({self.id}).depends_on item")
            if dep == self.id:
                raise ReviewError(f"Artifact {self.id!r} không được tự phụ thuộc chính nó")
            if dep not in seen:
                seen.add(dep)
                clean_deps.append(dep)
        self.depends_on = clean_deps


class ReviewGraph:
    def __init__(self) -> None:
        self.a: dict[str, Artifact] = {}
        self._events: list[dict] = []
        self._log_entries: list[dict] = _AuditLogList(self)
        self._artifact_specs: dict[str, tuple[str, tuple[str, ...]]] = {}
        self._chain_bindings: dict[tuple[tuple[str, int], ...], dict] = {}
        self._retired_decision_seals: set[str] = set()
        self._version_bump_ns: dict[str, int] = {}
        self._graph_nonce: str = os.urandom(16).hex()

    def __deepcopy__(self, memo: dict) -> "ReviewGraph":
        cls = self.__class__
        clone = cls.__new__(cls)
        memo[id(self)] = clone
        clone.a = copy.deepcopy(self.a, memo)
        clone._events = copy.deepcopy(self._events, memo)
        clone._log_entries = _AuditLogList(clone, copy.deepcopy(list(self._log_entries), memo))
        clone._artifact_specs = copy.deepcopy(self._artifact_specs, memo)
        clone._chain_bindings = copy.deepcopy(self._chain_bindings, memo)
        clone._retired_decision_seals = copy.deepcopy(self._retired_decision_seals, memo)
        clone._version_bump_ns = copy.deepcopy(self._version_bump_ns, memo)
        clone._graph_nonce = os.urandom(16).hex()
        return clone

    @property
    def log(self) -> list[dict]:
        return self._log_entries

    @log.setter
    def log(self, value: list[dict]) -> None:
        caller_co = ""
        try:
            caller_co = sys._getframe(1).f_code.co_name
        except (AttributeError, ValueError):
            caller_co = ""
        if (
            caller_co == "_decode_gate"
            and self._topology_ok()
            and isinstance(value, list)
            and isinstance(self._events, list)
            and len(value) == len(self._events)
            and all(
                type(le) is dict
                and set(le.keys()) == _REQUIRED_LOG_KEYS
                and _parse_tz_timestamp(le.get("t")) is not None
                for le in value
            )
        ):
            synced_events: list[dict] = []
            ok = True
            prev_dt: datetime | None = None
            i = 0
            while i < len(value):
                ev = self._events[i]
                le = value[i]
                if ev.get("op") == "cascade_superseded":
                    j = i
                    while j < len(self._events) and self._events[j].get("op") == "cascade_superseded":
                        j += 1
                    block_evs = {
                        (x["artifact"], x["from"], x["to"], x["by"], x["note"]): dict(x)
                        for x in self._events[i:j]
                    }
                    if len(block_evs) != (j - i):
                        ok = False
                        break
                    for k in range(i, j):
                        lk = value[k]
                        lk_dt = _parse_tz_timestamp(lk["t"])
                        if lk_dt is None or (prev_dt is not None and lk_dt < prev_dt):
                            ok = False
                            break
                        prev_dt = lk_dt
                        key = (lk["artifact"], lk["from"], lk["to"], lk["by"], lk["note"])
                        matched = block_evs.pop(key, None)
                        if matched is None:
                            ok = False
                            break
                        matched["t"] = lk["t"]
                        synced_events.append(matched)
                    if not ok:
                        break
                    i = j
                    continue
                le_dt = _parse_tz_timestamp(le["t"])
                if le_dt is None or (prev_dt is not None and le_dt < prev_dt):
                    ok = False
                    break
                prev_dt = le_dt
                ev_note = ev.get("note")
                exp_note = (
                    f"clinician_note: {ev_note}"
                    if ev.get("op") == "transition" and isinstance(ev_note, str) and _RESERVED_NOTE_RE.fullmatch(ev_note)
                    else ev_note
                )
                if (
                    le["artifact"] != ev.get("artifact")
                    or le["from"] != ev.get("from")
                    or le["to"] != ev.get("to")
                    or le["by"] != ev.get("by")
                    or le["note"] != exp_note
                ):
                    ok = False
                    break
                copied = dict(ev)
                copied["t"] = le["t"]
                synced_events.append(copied)
                i += 1
            if ok and len(synced_events) == len(value):
                self._events = synced_events
                self._log_entries = _AuditLogList(self, (dict(x) for x in value))
                return
        self._log_entries = _AuditLogList(self, value) if type(value) is list else value  # type: ignore[assignment]

    def events(self) -> tuple[dict, ...]:
        """Trả bản sao nhật ký sự kiện có cấu trúc (``op``, ``version`` tách khỏi ``note`` tự do)."""
        return tuple(dict(ev) for ev in self._events)

    def _topology_ok(self) -> bool:
        """Xác minh mọi artifact có kind và depends_on khớp tuyệt đối với bản ghi khởi tạo ban đầu (bất biến, phi chu trình)."""
        if not isinstance(self.a, dict) or not isinstance(self._artifact_specs, dict):
            return False
        if set(self.a.keys()) != set(self._artifact_specs.keys()):
            return False
        for aid, art in self.a.items():
            if not isinstance(art, Artifact) or art.id != aid:
                return False
            spec = self._artifact_specs.get(aid)
            if (
                not isinstance(spec, tuple)
                or len(spec) != 2
                or type(spec[0]) is not str
                or not isinstance(spec[1], tuple)
            ):
                return False
            exp_kind, exp_deps = spec
            if art.kind != exp_kind:
                return False
            if not isinstance(art.depends_on, list) or tuple(art.depends_on) != exp_deps:
                return False
            for dep in exp_deps:
                if dep == aid or dep not in self.a:
                    return False
        if not isinstance(self._events, list):
            return False
        created_specs: dict[str, tuple[str, tuple[str, ...]]] = {}
        for ev in self._events:
            if type(ev) is not dict:
                return False
            if ev.get("op") == "create":
                ev_aid = ev.get("artifact")
                ev_kind = ev.get("kind")
                ev_deps = ev.get("depends_on")
                if (
                    type(ev_aid) is not str
                    or ev_aid in created_specs
                    or type(ev_kind) is not str
                    or not isinstance(ev_deps, (tuple, list))
                    or not all(type(d) is str for d in ev_deps)
                ):
                    return False
                created_specs[ev_aid] = (ev_kind, tuple(ev_deps))
        if created_specs != self._artifact_specs:
            return False
        # Xác minh đồ thị phi chu trình bằng 3-color DFS
        color: dict[str, int] = {}
        for start in self._artifact_specs:
            if color.get(start, 0) != 0:
                continue
            stack: list[tuple[str, int]] = [(start, 0)]
            while stack:
                node, phase = stack.pop()
                if phase == 1:
                    color[node] = 2
                    continue
                if color.get(node, 0) == 2:
                    continue
                color[node] = 1
                stack.append((node, 1))
                for dep in self._artifact_specs[node][1]:
                    st = color.get(dep, 0)
                    if st == 1:
                        return False
                    if st == 0:
                        stack.append((dep, 0))
        return True

    def add(self, art: Artifact) -> Artifact:
        if not self._topology_ok():
            raise ReviewError("Đồ thị ReviewGraph bị hỏng hoặc đã bị sửa đổi cấu trúc (kind/depends_on)")
        if not isinstance(art, Artifact):
            raise ReviewError(f"add() yêu cầu Artifact hợp lệ, nhận {type(art).__name__}")
        # Xác thực lại mọi bất biến Artifact để chặn đột biến sau khởi tạo (vd art.version = -5).
        art.__post_init__()
        if art.id in self.a:
            raise ReviewError(f"Artifact {art.id!r} đã tồn tại; dùng new_version() để tạo phiên bản mới")
        if art.state != "draft_ai":
            raise ReviewError(
                f"Artifact mới {art.id!r} phải khởi tạo ở trạng thái 'draft_ai', không được nạp sẵn {art.state!r}"
            )
        deps = list(art.depends_on)
        for d in deps:
            if d == art.id:
                raise ReviewError(f"Artifact {art.id!r} không được tự phụ thuộc chính nó")
            if d not in self.a:
                raise ReviewError(f"{art.id} phụ thuộc {d} chưa tồn tại")
        art.depends_on = deps
        self.a[art.id] = art
        self._artifact_specs[art.id] = (art.kind, tuple(deps))
        self._record_event(
            "create",
            art.id,
            art.version,
            None,
            art.state,
            "create",
            "system",
            extra_ev={"kind": art.kind, "depends_on": tuple(deps)},
        )
        return art

    def transition(self, aid: str, new: str, *, by: str, note: str = "") -> None:
        if not self._topology_ok():
            raise ReviewError("Đồ thị ReviewGraph bị hỏng hoặc đã bị sửa đổi cấu trúc (kind/depends_on)")
        if aid not in self.a:
            raise ReviewError(f"Không tìm thấy artifact: {aid!r}")
        if not isinstance(note, str):
            raise ReviewError(f"{aid}: note phải là chuỗi, nhận {type(note).__name__}")
        art = self.a[aid]
        if new == "superseded":
            raise ReviewError(
                f"{aid}: không cho phép chuyển trực tiếp sang 'superseded'; hãy dùng new_version() để tăng phiên bản và vô hiệu hóa downstream"
            )
        if not isinstance(new, str) or new not in ALLOWED[art.state]:
            raise ReviewError(f"{aid}: {art.state} -> {new} không hợp lệ")
        if new == "approved":
            bad = [
                d for d in sorted(self.upstream(aid))
                if self.a[d].state != "approved" or not self.has_valid_human_approval(d)
            ]
            if bad:
                raise ReviewError(f"{aid}: upstream chưa duyệt {bad}")
        if new in _HUMAN_ONLY_TRANSITIONS and is_ai_actor(by):
            raise ReviewError(
                "AI/agent không được duyệt" if new == "approved"
                else f"AI/agent không được chuyển sang trạng thái {new!r}"
            )
        log_note = f"clinician_note: {note}" if _RESERVED_NOTE_RE.fullmatch(note) else note
        old_state = art.state
        self._record_event("transition", aid, art.version, old_state, new, note, by, log_note=log_note)
        art.state = new
        if new == "approved":
            self._lock_chain_bindings_on_approval(aid)
        elif new in ("edited_by_clinician", "rejected"):
            self._invalidate_payload_bindings(aid)

    def _lock_chain_bindings_on_approval(self, aid: str) -> None:
        now_ns = time.perf_counter_ns()
        for rec in self._chain_bindings.values():
            if aid in rec.get("decision_aids", ()) and not rec.get("locked", False):
                rec["locked"] = True
                rec["locked_at_ns"] = now_ns

    def _invalidate_payload_bindings(self, aid: str) -> None:
        affected = {aid}
        if aid in self.a:
            try:
                affected |= self.downstream(aid)
            except (ReviewError, KeyError):
                pass
        for ck in list(self._chain_bindings.keys()):
            ck_aids = {nid for nid, _ in ck}
            if ck_aids & affected:
                rec = self._chain_bindings.pop(ck)
                seals = rec.get("seals")
                if isinstance(seals, set):
                    self._retired_decision_seals.update(seals)

    def new_version(self, aid: str, *, by: str, state: str = "edited_by_clinician") -> list[str]:
        """Artifact đổi nội dung -> version+1, mọi downstream thành superseded. Trả danh sách bị ảnh hưởng."""
        if not self._topology_ok():
            raise ReviewError("Đồ thị ReviewGraph bị hỏng hoặc đã bị sửa đổi cấu trúc (kind/depends_on)")
        if state not in _NEW_VERSION_STATES:
            raise ReviewError(
                f"{aid}: new_version chỉ chấp nhận trạng thái {sorted(_NEW_VERSION_STATES)}, nhận {state!r}"
            )
        if state == "edited_by_clinician" and is_ai_actor(by):
            raise ReviewError("AI/agent không được tạo phiên bản edited_by_clinician")
        if state == "draft_ai" and (
            not isinstance(by, str) or _has_control_chars(by) or not _strip_invisible(by).strip()
        ):
            raise ReviewError(f"{aid}: thiếu mã tác nhân cho phiên bản {state!r}")
        if aid not in self.a:
            raise ReviewError(f"Không tìm thấy artifact: {aid!r}")
        art = self.a[aid]
        art.version += 1
        self._version_bump_ns[aid] = time.perf_counter_ns()
        self._record_event("new_version", aid, art.version, art.state, state, f"new version {art.version}", by)
        art.state = state
        hit = []
        for d in sorted(self.downstream(aid)):
            if self.a[d].state != "superseded":
                self._record_event(
                    "cascade_superseded",
                    d,
                    self.a[d].version,
                    self.a[d].state,
                    "superseded",
                    f"upstream {aid} v{art.version}",
                    "system",
                )
                self.a[d].state = "superseded"
                hit.append(d)
        self._invalidate_payload_bindings(aid)
        return hit

    def upstream(self, aid: str) -> set[str]:
        if aid not in self.a:
            raise KeyError(aid)
        if not self._topology_ok():
            raise ReviewError("Đồ thị ReviewGraph bị hỏng (thay đổi kind/depends_on sau khi khởi tạo)")
        out, stack = set(), list(self.a[aid].depends_on)
        while stack:
            x = stack.pop()
            if x not in out:
                out.add(x)
                stack.extend(self.a[x].depends_on)
        return out

    def downstream(self, aid: str) -> set[str]:
        if not self._topology_ok():
            raise ReviewError("Đồ thị ReviewGraph bị hỏng (thay đổi kind/depends_on sau khi khởi tạo)")
        out, changed = set(), True
        while changed:
            changed = False
            for x in self.a.values():
                if x.id not in out and (aid in x.depends_on or out.intersection(x.depends_on)):
                    out.add(x.id)
                    changed = True
        return out

    def _logs_match_events(self) -> bool:
        """Xác minh toàn bộ nhật ký log khớp 1-1 với _events, đúng trình tự thời gian không giảm, và cấu trúc đồ thị bất biến."""
        if not self._topology_ok():
            return False
        if (
            not isinstance(self._log_entries, list)
            or not isinstance(self._events, list)
            or not self._log_entries
            or len(self._events) != len(self._log_entries)
        ):
            return False
        prev_dt: datetime | None = None
        for log_entry, ev_entry in zip(self._log_entries, self._events):
            if type(log_entry) is not dict or type(ev_entry) is not dict:
                return False
            expected_ev_keys = (
                _REQUIRED_CREATE_EVENT_KEYS
                if ev_entry.get("op") == "create"
                else _REQUIRED_EVENT_KEYS
            )
            if set(log_entry.keys()) != _REQUIRED_LOG_KEYS or set(ev_entry.keys()) != expected_ev_keys:
                return False
            log_t = log_entry["t"]
            ev_t = ev_entry["t"]
            log_dt = _parse_tz_timestamp(log_t)
            ev_dt = _parse_tz_timestamp(ev_t)
            if log_dt is None or ev_dt is None or log_t != ev_t:
                return False
            if prev_dt is not None and ev_dt < prev_dt:
                return False
            prev_dt = ev_dt
            if (
                log_entry["artifact"] != ev_entry["artifact"]
                or log_entry["from"] != ev_entry["from"]
                or log_entry["to"] != ev_entry["to"]
                or log_entry["by"] != ev_entry["by"]
            ):
                return False
            ev_note = ev_entry["note"]
            log_note = log_entry["note"]
            if not isinstance(ev_note, str) or not isinstance(log_note, str):
                return False
            expected_note = (
                f"clinician_note: {ev_note}"
                if ev_entry.get("op") == "transition" and _RESERVED_NOTE_RE.fullmatch(ev_note)
                else ev_note
            )
            if log_note != expected_note:
                return False
        return True

    def version_anchor(self, aid: str, version: int) -> str | None:
        """Trả dấu thời gian khởi tạo/tăng phiên bản xác thực trong _events cho (aid, version), hoặc None nếu nhật ký bị sửa."""
        if aid not in self.a or not self._logs_match_events():
            return None
        if isinstance(version, bool) or not isinstance(version, int) or version < 1:
            return None
        anchor: str | None = None
        for ev in self._events:
            if ev.get("artifact") == aid and ev.get("op") in ("create", "new_version") and ev.get("version") == version:
                anchor = ev.get("t")
        return anchor

    def history_digest(self, prefix_len: int | None = None) -> str | None:
        """Trả băm SHA-256 chuẩn của tiền tố lịch sử sự kiện (kể cả dấu thời gian, người duyệt, chỉnh sửa, cấu trúc)."""
        if not self._logs_match_events():
            return None
        end = len(self._events) if prefix_len is None else prefix_len
        if isinstance(end, bool) or not isinstance(end, int) or end < 0 or end > len(self._events):
            return None
        norm_events: list[dict] = []
        for ev in self._events[:end]:
            item = dict(ev)
            if "depends_on" in item and isinstance(item["depends_on"], tuple):
                item["depends_on"] = list(item["depends_on"])
            norm_events.append(item)
        raw = json.dumps(norm_events, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def has_invalidating_events_since(self, prefix_len: int, artifacts: set[str]) -> bool:
        """True nếu sau prefix_len có bất kỳ chỉnh sửa, tăng phiên bản, từ chối hoặc superseded nào trên tập artifacts."""
        if not self._logs_match_events():
            return True
        if isinstance(prefix_len, bool) or not isinstance(prefix_len, int) or prefix_len < 0 or prefix_len > len(self._events):
            return True
        for ev in self._events[prefix_len:]:
            if ev.get("artifact") in artifacts and (
                ev.get("op") in ("new_version", "cascade_superseded", "manual")
                or ev.get("to") in ("edited_by_clinician", "rejected", "superseded")
            ):
                return True
        return False

    def latest_version_bump_time(self, artifacts: set[str]) -> datetime | None:
        """Trả mốc thời gian new_version mới nhất trên tập artifacts (hoặc None nếu chưa từng tăng phiên bản)."""
        if not self._logs_match_events():
            return None
        latest: datetime | None = None
        for ev in self._events:
            if ev.get("artifact") in artifacts and ev.get("op") == "new_version":
                dt = _parse_tz_timestamp(ev.get("t"))
                if dt is not None and (latest is None or dt > latest):
                    latest = dt
        return latest

    def latest_version_bump_ns(self, artifacts: set[str]) -> int | None:
        """Trả dấu đồng hồ đơn điệu (ns) của bước new_version mới nhất trên tập artifacts."""
        if not self._logs_match_events():
            return None
        latest: int | None = None
        for aid in artifacts:
            ns = self._version_bump_ns.get(aid)
            if isinstance(ns, int) and not isinstance(ns, bool) and (latest is None or ns > latest):
                latest = ns
        return latest

    def decision_chain_key(
        self,
        aid: str,
        decision_kinds: frozenset[str],
    ) -> tuple[tuple[tuple[str, int], ...], frozenset[str]] | None:
        """Tính khóa chuỗi phiên bản chuẩn hóa chung cho mọi bước quyết định liên kết (vd implant_candidates <-> approved_plan)."""
        if not self._logs_match_events() or aid not in self.a:
            return None
        try:
            up = self.upstream(aid)
            down = self.downstream(aid)
            decision_nodes = {aid}
            for nid in up | down:
                if nid in self.a and (self.a[nid].kind in decision_kinds or nid == "approved_plan"):
                    decision_nodes.add(nid)
            chain_nodes = set(decision_nodes)
            for dnid in list(decision_nodes):
                chain_nodes |= self.upstream(dnid)
        except (ReviewError, KeyError):
            return None
        chain_key = tuple(sorted((nid, self.a[nid].version) for nid in chain_nodes))
        return chain_key, frozenset(decision_nodes)

    def bind_chain_decision(
        self,
        aid: str,
        *,
        decision_kinds: frozenset[str],
        payload_digest: str,
        approved_scope: tuple[str, ...] | None,
        decision_seal: str,
        decided_ns: int,
        mode: str,
    ) -> bool:
        """Gắn duy nhất một cặp (nội dung đầy đủ, phạm vi phương án đã duyệt, dấu niêm phong) cho toàn chuỗi quyết định."""
        if type(payload_digest) is not str or not payload_digest:
            return False
        if type(decision_seal) is not str or not decision_seal:
            return False
        if isinstance(decided_ns, bool) or not isinstance(decided_ns, int) or decided_ns <= 0:
            return False
        if mode not in ("clinician", "patient", "export"):
            return False
        key_info = self.decision_chain_key(aid, decision_kinds)
        if key_info is None:
            return False
        chain_key, decision_aids = key_info

        if decision_seal in self._retired_decision_seals:
            return False
        for other_ck, other_rec in self._chain_bindings.items():
            if other_ck != chain_key and decision_seal in other_rec.get("seals", ()):
                return False

        existing = self._chain_bindings.get(chain_key)
        if mode == "clinician":
            if existing is None:
                self._chain_bindings[chain_key] = {
                    "full_payload_digest": payload_digest,
                    "approved_scope": None,
                    "locked": False,
                    "locked_at_ns": 0,
                    "pre_approval": True,
                    "decision_aids": set(decision_aids),
                    "seals": {decision_seal},
                }
                return True
            if existing.get("locked", False):
                return False
            if existing["full_payload_digest"] != payload_digest:
                old_seals = existing.get("seals")
                if isinstance(old_seals, set):
                    self._retired_decision_seals.update(old_seals)
                existing["full_payload_digest"] = payload_digest
                existing["seals"] = {decision_seal}
            else:
                existing["seals"].add(decision_seal)
            existing["decision_aids"].update(decision_aids)
            return True

        # mode in ("patient", "export")
        if approved_scope is None or not isinstance(approved_scope, tuple) or not approved_scope:
            return False
        if existing is None:
            self._chain_bindings[chain_key] = {
                "full_payload_digest": payload_digest,
                "approved_scope": approved_scope,
                "locked": True,
                "locked_at_ns": time.perf_counter_ns(),
                "pre_approval": False,
                "decision_aids": set(decision_aids),
                "seals": {decision_seal},
            }
            return True

        if existing["full_payload_digest"] != payload_digest:
            return False
        if existing.get("pre_approval", False) and existing.get("locked", False):
            locked_at_ns = existing.get("locked_at_ns", 0)
            if decided_ns > locked_at_ns or decision_seal not in existing.get("seals", ()):
                return False
        bound_scope = existing.get("approved_scope")
        if bound_scope is not None and bound_scope != approved_scope:
            return False
        existing["approved_scope"] = approved_scope
        existing["locked"] = True
        if not existing.get("locked_at_ns"):
            existing["locked_at_ns"] = time.perf_counter_ns()
        existing["decision_aids"].update(decision_aids)
        existing["seals"].add(decision_seal)
        return True

    def has_valid_human_approval(self, aid: str) -> bool:
        """True chỉ khi artifact đang 'approved' và toàn bộ nhật ký log khớp _events với bước duyệt hợp lệ của bác sĩ."""
        if aid not in self.a:
            return False
        art = self.a[aid]
        if art.state != "approved":
            return False
        if isinstance(art.version, bool) or not isinstance(art.version, int) or art.version < 1:
            return False
        if not self._logs_match_events():
            return False

        latest_log: dict | None = None
        for ev in reversed(self.log):
            if isinstance(ev, dict) and ev.get("artifact") == aid:
                latest_log = ev
                break
        if latest_log is None:
            return False
        if (
            latest_log.get("to") != "approved"
            or latest_log.get("from") != "under_review"
            or is_ai_actor(latest_log.get("by"))
        ):
            return False

        init_ver: int | None = None
        new_ver_count = 0
        latest_ev: dict | None = None
        for ev in self._events:
            if not isinstance(ev, dict) or ev.get("artifact") != aid:
                continue
            latest_ev = ev
            if ev.get("op") == "create":
                cv = ev.get("version")
                if isinstance(cv, bool) or not isinstance(cv, int) or cv < 1:
                    return False
                init_ver = cv
            elif ev.get("op") == "new_version":
                new_ver_count += 1

        if init_ver is None or art.version != init_ver + new_ver_count:
            return False
        if (
            latest_ev is None
            or latest_ev.get("op") != "transition"
            or latest_ev.get("version") != art.version
            or latest_ev.get("from") != "under_review"
            or latest_ev.get("to") != "approved"
            or is_ai_actor(latest_ev.get("by"))
            or latest_ev.get("from") != latest_log.get("from")
            or latest_ev.get("to") != latest_log.get("to")
            or latest_ev.get("by") != latest_log.get("by")
        ):
            return False

        return True

    def is_clinician_edited(self, aid: str) -> bool:
        """Xác định phiên bản hiện tại của artifact có từng qua ``edited_by_clinician`` hay không."""
        if aid not in self.a:
            raise ReviewError(f"Không tìm thấy artifact: {aid!r}")
        art = self.a[aid]
        if art.state == "edited_by_clinician":
            return True
        if self._logs_match_events():
            return any(
                ev.get("artifact") == aid
                and ev.get("version") == art.version
                and ev.get("to") == "edited_by_clinician"
                for ev in self._events
            )
        start_idx = 0
        version_marker = f"new version {art.version}"
        for idx in range(len(self.log) - 1, -1, -1):
            ev = self.log[idx]
            if ev.get("artifact") != aid:
                continue
            if ev.get("from") is None:
                start_idx = idx
                break
            if ev.get("note") == version_marker and ev.get("to") in _NEW_VERSION_STATES:
                start_idx = idx
                break
        for ev in self.log[start_idx:]:
            if ev.get("artifact") == aid and ev.get("to") == "edited_by_clinician":
                return True
        return False

    def can_render(self, aid: str) -> bool:
        if aid not in self.a:
            return False
        try:
            deps = self.upstream(aid)
            if aid in deps or any(d in self.upstream(d) for d in deps):
                return False
        except (ReviewError, KeyError):
            return False
        return all(
            d in self.a and self.a[d].state == "approved" and self.has_valid_human_approval(d)
            for d in deps | {aid}
        )

    def _record_event(self, op, aid, version, old, new, note, by, *, log_note=None, extra_ev=None):
        ts = datetime.now(timezone.utc).isoformat()
        shown_note = note if log_note is None else log_note
        self.log.append({"t": ts, "artifact": aid, "from": old, "to": new, "by": by, "note": shown_note})
        ev_doc = {
            "t": ts,
            "op": op,
            "artifact": aid,
            "version": version,
            "from": old,
            "to": new,
            "by": by,
            "note": note,
        }
        if extra_ev:
            ev_doc.update(extra_ev)
        self._events.append(ev_doc)

    def _log(self, aid, old, new, note, by):
        version = self.a[aid].version if aid in self.a else 1
        self._record_event("manual", aid, version, old, new, note, by)
