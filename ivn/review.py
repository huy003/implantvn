"""Trạng thái duyệt + lan truyền 'superseded' theo đồ thị phụ thuộc artifact.

draft_ai -> under_review -> approved | rejected
draft_ai -> edited_by_clinician -> under_review
Bất kỳ artifact nào đổi version -> mọi artifact phía sau thành superseded.
Report chỉ render khi toàn bộ chuỗi upstream là approved.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from datetime import datetime, timezone

ALLOWED = {
    "draft_ai": {"under_review", "edited_by_clinician", "rejected"},
    "edited_by_clinician": {"under_review"},
    "under_review": {"approved", "rejected", "edited_by_clinician"},
    "approved": {"superseded"},
    "rejected": set(),
    "superseded": set(),
}


class ReviewError(Exception):
    pass


# Danh tính máy/AI không bao giờ được duyệt/rá soát/từ chối/chỉnh sửa (P2-7, AUDIT-V215 P2-3,
# AUDIT-V250, CS-1, CS-3). Đồng bộ chuẩn hóa NFKC + bỏ ký tự ẩn Unicode (Cf) + gập chữ I có chấm
# + tách camelCase và mọi dấu phân cách Unicode; không chặn nhầm tên bác sĩ như ``dr.claudette``.
_AI_ACTOR_TOKENS = frozenset({
    "ai", "llm", "bot", "chatbot", "gpt", "chatgpt", "openai", "anthropic",
    "claude", "gemini", "copilot", "codex", "agent", "subagent", "system",
    "auto", "autogen", "autogpt", "assistant", "neon", "carbon", "hydrogen",
    "antigravity", "deepseek", "llama", "mistral", "sonnet", "opus", "haiku",
    "none", "null", "nan", "automated",
})
# Tên model/tác nhân + hậu tố phiên bản bắt đầu bằng chữ số: codex7, gpt4o, claude3, agent01.
_AI_MODEL_VERSIONED = re.compile(
    r"(?:%s)\d\w*" % "|".join(sorted(_AI_ACTOR_TOKENS - {"none", "null", "nan"}, key=len, reverse=True))
)
_WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)
_TRAILING_DIGITS_RE = re.compile(r"\d+$")
_HUMAN_ONLY_TRANSITIONS = frozenset({"approved", "under_review", "rejected", "edited_by_clinician"})
_NEW_VERSION_STATES = frozenset({"edited_by_clinician", "draft_ai"})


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


def _strip_invisible(text: str) -> str:
    return "".join(ch for ch in unicodedata.normalize("NFKC", text) if unicodedata.category(ch) != "Cf")


def actor_tokens(by: str) -> list[str]:
    """Các từ của mã người duyệt sau chuẩn hóa NFKC, bỏ ký tự định dạng ẩn và tách camelCase."""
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
    """True nếu ``by`` rỗng/không phải chuỗi, ``system`` hoặc danh tính AI/agent (fail closed)."""
    if not isinstance(by, str):
        return True
    tokens = actor_tokens(by)
    if not tokens:
        return True  # rỗng hoặc chỉ có dấu câu/ký tự ẩn: không phải mã bác sĩ
    return any(_is_ai_token(t) for t in tokens)


@dataclass
class Artifact:
    id: str
    kind: str
    version: int = 1
    state: str = "draft_ai"
    depends_on: list[str] = field(default_factory=list)


class ReviewGraph:
    def __init__(self) -> None:
        self.a: dict[str, Artifact] = {}
        self.log: list[dict] = []

    def add(self, art: Artifact) -> Artifact:
        for d in art.depends_on:
            if d not in self.a:
                raise ReviewError(f"{art.id} phụ thuộc {d} chưa tồn tại")
        self.a[art.id] = art
        self._log(art.id, None, art.state, "create", "system")
        return art

    def transition(self, aid: str, new: str, *, by: str, note: str = "") -> None:
        art = self.a[aid]
        if new not in ALLOWED[art.state]:
            raise ReviewError(f"{aid}: {art.state} -> {new} không hợp lệ")
        if new == "approved":
            bad = [d for d in self.upstream(aid) if self.a[d].state != "approved"]
            if bad:
                raise ReviewError(f"{aid}: upstream chưa duyệt {bad}")
        if new in _HUMAN_ONLY_TRANSITIONS and is_ai_actor(by):
            raise ReviewError(
                "AI/agent không được duyệt" if new == "approved"
                else f"AI/agent không được chuyển sang trạng thái {new!r}"
            )
        self._log(aid, art.state, new, note, by)
        art.state = new

    def new_version(self, aid: str, *, by: str, state: str = "edited_by_clinician") -> list[str]:
        """Artifact đổi nội dung -> version+1, mọi downstream thành superseded. Trả danh sách bị ảnh hưởng."""
        if state not in _NEW_VERSION_STATES:
            raise ReviewError(
                f"{aid}: new_version chỉ chấp nhận trạng thái {sorted(_NEW_VERSION_STATES)}, nhận {state!r}"
            )
        if state == "edited_by_clinician" and is_ai_actor(by):
            raise ReviewError("AI/agent không được tạo phiên bản edited_by_clinician")
        if state == "draft_ai" and (not isinstance(by, str) or not _strip_invisible(by).strip()):
            raise ReviewError(f"{aid}: thiếu mã tác nhân cho phiên bản {state!r}")
        if aid not in self.a:
            raise ReviewError(f"Không tìm thấy artifact: {aid!r}")
        art = self.a[aid]
        art.version += 1
        self._log(aid, art.state, state, f"new version {art.version}", by)
        art.state = state
        hit = []
        for d in self.downstream(aid):
            if self.a[d].state != "superseded":
                self._log(d, self.a[d].state, "superseded", f"upstream {aid} v{art.version}", "system")
                self.a[d].state = "superseded"
                hit.append(d)
        return hit

    def upstream(self, aid: str) -> set[str]:
        out, stack = set(), list(self.a[aid].depends_on)
        while stack:
            x = stack.pop()
            if x not in out:
                out.add(x)
                stack.extend(self.a[x].depends_on)
        return out

    def downstream(self, aid: str) -> set[str]:
        out, changed = set(), True
        while changed:
            changed = False
            for x in self.a.values():
                if x.id not in out and (aid in x.depends_on or out.intersection(x.depends_on)):
                    out.add(x.id)
                    changed = True
        return out

    def can_render(self, aid: str) -> bool:
        if aid not in self.a:
            return False
        try:
            deps = self.upstream(aid)
        except (ReviewError, KeyError):
            return False
        return all(d in self.a and self.a[d].state == "approved" for d in deps | {aid})

    def _log(self, aid, old, new, note, by):
        self.log.append({"t": datetime.now(timezone.utc).isoformat(), "artifact": aid,
                         "from": old, "to": new, "by": by, "note": note})
