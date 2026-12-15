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


# Danh tính máy/AI không bao giờ được duyệt (P2-7, AUDIT-V215 P2-3, AUDIT-V250). Siết hơn hoặc
# bằng ``workflow_gate.is_ai_actor``: rỗng, system, ai, tên model/hãng, agent* và hậu tố phiên bản
# model có chủ đích (``codex7``, ``gpt4o``, ``agent1``). So TỪ NGUYÊN VẸN sau khi tách theo mọi dấu
# phân cách Unicode, không so tiền tố tự do, để tên người như ``dr.claudette`` không bị chặn nhầm.
_AI_ACTOR_TOKENS = frozenset({
    "ai", "system", "claude", "gemini", "codex", "openai", "gpt", "chatgpt", "bot", "chatbot",
    "assistant", "llm", "anthropic", "copilot", "antigravity", "agent", "subagent", "auto",
    "automated", "none", "null",
})
_AI_MODEL_NAMES = (
    "agent", "subagent", "claude", "gemini", "codex", "openai", "gpt", "chatgpt", "anthropic",
    "llm", "antigravity", "assistant", "copilot", "bot", "chatbot",
)
# Tên model + hậu tố phiên bản bắt đầu bằng chữ số: codex7, gpt4o, claude3, agent01.
_AI_MODEL_VERSIONED = re.compile(r"(?:%s)\d[0-9a-z]*" % "|".join(_AI_MODEL_NAMES))
# Mọi ký tự không phải chữ/số Unicode (khoảng trắng, dấu câu, +, —, –, _, -, ., /, @ ...) đều tách từ.
_ACTOR_SPLIT = re.compile(r"[\W_]+", re.UNICODE)
# Ranh giới camelCase (ClaudeOpus, AIReviewer) trước khi hạ chữ thường.
_CAMEL_SPLIT = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")


def actor_tokens(by: str) -> list[str]:
    """Các từ của mã người duyệt sau chuẩn hóa NFKC, tách camelCase và mọi dấu phân cách Unicode."""
    text = unicodedata.normalize("NFKC", by).strip()
    text = _CAMEL_SPLIT.sub(" ", text).lower()
    return [t for t in _ACTOR_SPLIT.split(text) if t]


def _is_ai_token(token: str) -> bool:
    return token in _AI_ACTOR_TOKENS or _AI_MODEL_VERSIONED.fullmatch(token) is not None


def is_ai_actor(by: object) -> bool:
    """True nếu ``by`` rỗng/không phải chuỗi, ``system`` hoặc danh tính AI/agent (fail closed)."""
    if not isinstance(by, str):
        return True
    cleaned = unicodedata.normalize("NFKC", by).strip().lower()
    if not cleaned:
        return True
    if cleaned.startswith("agent"):  # đúng quy tắc của workflow_gate.is_ai_actor (không lỏng hơn)
        return True
    tokens = actor_tokens(by)
    if not tokens:
        return True  # chỉ có dấu câu: không phải mã bác sĩ
    return _is_ai_token(cleaned) or any(_is_ai_token(t) for t in tokens)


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
            if is_ai_actor(by):
                raise ReviewError("AI/agent không được duyệt")
        self._log(aid, art.state, new, note, by)
        art.state = new

    def new_version(self, aid: str, *, by: str, state: str = "edited_by_clinician") -> list[str]:
        """Artifact đổi nội dung -> version+1, mọi downstream thành superseded. Trả danh sách bị ảnh hưởng."""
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
        return all(self.a[d].state == "approved" for d in self.upstream(aid) | {aid})

    def _log(self, aid, old, new, note, by):
        self.log.append({"t": datetime.now(timezone.utc).isoformat(), "artifact": aid,
                         "from": old, "to": new, "by": by, "note": note})
