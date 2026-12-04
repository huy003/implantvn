"""Expert Knowledge Base — tài sản dữ liệu dài hạn của ImplantVN.

Mỗi ca lưu 3 loại sự kiện, append-only, có chuỗi hash để phát hiện sửa tay:
1. `proposal`: các phương án engine đưa ra (ứng viên, lý do loại, tập Pareto, config đã dùng).
2. `review`: chuyên gia chọn/hiệu chỉnh. Mỗi thay đổi phải có mã lý do (REASON_CODES) + ghi chú.
3. `followup`: kết quả theo dõi sau điều trị.

Lưu dữ liệu KHÔNG có nghĩa là AI đã học. Huấn luyện/hiệu chỉnh thuật toán là quy trình riêng,
có tập kiểm chứng riêng (xem docs/ARCHITECTURE.md).

Không dữ liệu định danh: `case_ref` là mã giả danh; các khóa như tên/ngày sinh/điện thoại bị từ chối.
"""
from __future__ import annotations

import hashlib
import json
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path

from ivn.decision.engine import DecisionResult
from ivn.decision.model import Candidate, DecisionConfig, DecisionError, ImplantPlan, _is_ai

from .corrections import REASON_CODES, changed_fields, plan_deltas

SCHEMA_VERSION = 1
VERDICTS = ("accepted", "edited", "rejected_all")
_CASE_REF = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_PII_KEYS = {"name", "patient_name", "ho_ten", "hoten", "full_name", "dob", "birth_date", "ngay_sinh",
             "phone", "sdt", "dien_thoai", "address", "dia_chi", "email", "cccd", "cmnd", "national_id",
             "patient_id", "ma_benh_nhan", "insurance_id"}


class KnowledgeError(Exception):
    pass


def _scan_pii(x, path="") -> None:
    if isinstance(x, dict):
        for k, v in x.items():
            if str(k).strip().lower() in _PII_KEYS:
                raise KnowledgeError(f"khóa định danh bị cấm trong kho tri thức: {path}{k}")
            _scan_pii(v, f"{path}{k}.")
    elif isinstance(x, (list, tuple)):
        for i, v in enumerate(x):
            _scan_pii(v, f"{path}{i}.")


def _hash(ev: dict) -> str:
    body = {k: v for k, v in ev.items() if k != "hash"}
    return hashlib.sha256(json.dumps(body, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


class KnowledgeBase:
    def __init__(self, path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    # ---- ghi --------------------------------------------------------------
    def record_proposal(self, *, case_ref: str, site_fdi: int, candidates: list[Candidate],
                        result: DecisionResult, config: DecisionConfig) -> str:
        if not _CASE_REF.match(case_ref or ""):
            raise KnowledgeError("case_ref phải là mã giả danh [A-Za-z0-9_-], không phải tên bệnh nhân")
        ids = {c.id for c in candidates}
        if not set(result.presented) <= ids or not set(result.rejected) <= ids:
            raise KnowledgeError("kết quả engine tham chiếu phương án không có trong danh sách ứng viên")
        rid = uuid.uuid4().hex[:16]
        self._append("proposal", rid, {"case_ref": case_ref, "site_fdi": int(site_fdi),
                                       "candidates": [c.to_dict() for c in candidates],
                                       "result": result.to_dict(), "config": config.to_dict()})
        return rid

    def record_review(self, record_id: str, *, reviewer: str, verdict: str,
                      base_candidate_id: str | None, approved_plan: ImplantPlan | None,
                      reasons: dict[str, dict], flagged_violation_ids=(),
                      planning_minutes: float | None = None, baseline_minutes: float | None = None) -> dict:
        """Ghi quyết định của chuyên gia. Trả các độ lệch đã tính.

        reasons: {mục thay đổi: {"code": REASON_CODES, "text": "..."}}. Khóa đặc biệt:
        "_overall" (bắt buộc khi rejected_all), "_override" (khi chọn phương án engine đã loại).
        """
        if _is_ai(reviewer):
            raise KnowledgeError("AI/agent không được ghi quyết định chuyên gia")
        if verdict not in VERDICTS:
            raise KnowledgeError(f"verdict phải thuộc {VERDICTS}")
        rec = self._records().get(record_id)
        if rec is None or rec["proposal"] is None:
            raise KnowledgeError(f"không có proposal {record_id}")
        if rec["review"] is not None:
            raise KnowledgeError("ca đã có review; sửa quyết định = tạo proposal mới (append-only)")
        prop = rec["proposal"]
        cands = {c["id"]: ImplantPlan.from_dict(c["plan"]) for c in prop["candidates"]}
        presented, rejected = prop["result"]["presented"], prop["result"]["rejected"]
        for fid in flagged_violation_ids:
            if fid not in presented:
                raise KnowledgeError(f"{fid} không nằm trong các phương án đã trình bày")
        for k, r in reasons.items():
            if r.get("code") not in REASON_CODES or not str(r.get("text", "")).strip():
                raise KnowledgeError(f"lý do cho {k!r} cần code thuộc REASON_CODES và ghi chú")

        deltas, changed, override = None, [], False
        if verdict == "rejected_all":
            if "_overall" not in reasons:
                raise KnowledgeError("rejected_all cần lý do '_overall'")
            if base_candidate_id is not None:
                raise KnowledgeError("rejected_all không có phương án gốc")
        else:
            if base_candidate_id not in cands or approved_plan is None:
                raise KnowledgeError("cần phương án gốc hợp lệ và phương án được duyệt")
            if base_candidate_id in rejected:
                override = True
                if "_override" not in reasons:
                    raise KnowledgeError("chọn phương án engine đã loại cần lý do '_override'")
            elif base_candidate_id not in presented:
                raise KnowledgeError("phương án gốc không nằm trong danh sách trình bày")
            deltas = plan_deltas(cands[base_candidate_id], approved_plan)
            changed = changed_fields(deltas)
            if verdict == "accepted" and changed:
                raise KnowledgeError(f"verdict 'accepted' nhưng có thay đổi {changed}; dùng 'edited'")
            if verdict == "edited" and not changed:
                raise KnowledgeError("verdict 'edited' nhưng không có thay đổi nào")
            missing = [f for f in changed if f not in reasons]
            if missing:
                raise KnowledgeError(f"thiếu lý do cho thay đổi: {missing}")
        for m in (planning_minutes, baseline_minutes):
            if m is not None and not m > 0:
                raise KnowledgeError("thời gian lập kế hoạch phải > 0 hoặc None")

        self._append("review", record_id, {
            "reviewer": reviewer, "verdict": verdict, "base_candidate_id": base_candidate_id,
            "approved_plan": approved_plan.to_dict() if approved_plan else None,
            "deltas": deltas, "changed": changed, "override_of_rejected": override,
            "reasons": reasons, "flagged_violation_ids": list(flagged_violation_ids),
            "planning_minutes": planning_minutes, "baseline_minutes": baseline_minutes})
        return {"deltas": deltas, "changed": changed, "override_of_rejected": override}

    def record_followup(self, record_id: str, *, by: str, date: str, outcome: dict) -> None:
        if _is_ai(by):
            raise KnowledgeError("kết quả theo dõi phải do người ghi")
        datetime.strptime(date, "%Y-%m-%d")
        rec = self._records().get(record_id)
        if rec is None or rec["review"] is None:
            raise KnowledgeError("chỉ ghi theo dõi cho ca đã có review")
        self._append("followup", record_id, {"by": by, "date": date, "outcome": outcome})

    # ---- đọc --------------------------------------------------------------
    def records(self) -> list[dict]:
        return list(self._records().values())

    def verify(self) -> None:
        """Kiểm tra chuỗi hash. Raise nếu file bị sửa/xóa dòng."""
        prev = None
        for n, ev in enumerate(self._events(), 1):
            if ev.get("prev") != prev or _hash(ev) != ev.get("hash") or ev.get("seq") != n:
                raise KnowledgeError(f"kho tri thức bị sửa hoặc hỏng ở dòng {n}")
            prev = ev["hash"]

    # ---- nội bộ -----------------------------------------------------------
    def _events(self) -> list[dict]:
        if not self.path.exists():
            return []
        with self.path.open(encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]

    def _records(self) -> dict[str, dict]:
        out: dict[str, dict] = {}
        for ev in self._events():
            r = out.setdefault(ev["record_id"], {"record_id": ev["record_id"], "proposal": None,
                                                 "review": None, "followups": []})
            if ev["type"] == "followup":
                r["followups"].append(ev["data"])
            else:
                r[ev["type"]] = ev["data"]
        return out

    def _append(self, typ: str, record_id: str, data: dict) -> None:
        _scan_pii(data)
        self.verify()
        evs = self._events()
        ev = {"schema": SCHEMA_VERSION, "seq": len(evs) + 1, "type": typ, "record_id": record_id,
              "t": datetime.now(timezone.utc).isoformat(), "data": data,
              "prev": evs[-1]["hash"] if evs else None}
        try:
            json.dumps(ev, allow_nan=False)
        except ValueError as e:
            raise KnowledgeError(f"dữ liệu có NaN/Inf: {e}") from e
        ev["hash"] = _hash(ev)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(ev, ensure_ascii=False, sort_keys=True) + "\n")


__all__ = ["KnowledgeBase", "KnowledgeError", "VERDICTS", "DecisionError"]
