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
import os
import re
import unicodedata
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from ivn.decision.engine import DecisionResult
from ivn.decision.model import (
    _BOOL_TYPES,
    Candidate,
    DecisionConfig,
    DecisionError,
    ImplantPlan,
    _finite_number,
    _validate_reviewer,
)

from .corrections import REASON_CODES, changed_fields, plan_deltas

SCHEMA_VERSION = 1
VERDICTS = ("accepted", "edited", "rejected_all")
DEFAULT_CASE_KB_FILENAME = "ekb.jsonl"
_CASE_REF = re.compile(r"\A[A-Za-z0-9_-]{1,64}\Z")
_CASE_DIR_ID_RE = re.compile(r"\AIVN-[A-Z0-9]+(?:-[A-Z0-9]+)*\Z")
_CASE_KB_FILENAME_RE = re.compile(r"\A[A-Za-z0-9][A-Za-z0-9._-]{0,127}\Z")
_DATE_RE = re.compile(r"\A\d{4}-\d{2}-\d{2}\Z")
_SHA256_HEX_RE = re.compile(r"\A[0-9a-f]{64}\Z")
_CAMEL_ACRONYM_RE = re.compile(r"([A-Z]+)([A-Z][a-z])")
_CAMEL_BOUNDARY_RE = re.compile(r"([a-z0-9])([A-Z])")
_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")

_REQUIRED_EVENT_FIELDS = ("schema", "seq", "type", "record_id", "t", "data", "prev", "hash")
_VALID_EVENT_TYPES = ("proposal", "review", "followup")

# Tập khóa định danh sau chuẩn hóa (bỏ dấu tiếng Việt, đ->d, hạ chữ, bỏ _ - khoảng trắng)
_PII_KEYS_COMPACT = frozenset({
    "name",
    "fullname",
    "firstname",
    "lastname",
    "givenname",
    "familyname",
    "surname",
    "middlename",
    "ten",
    "hoten",
    "hovaten",
    "tenbenhnhan",
    "tenbn",
    "benhnhan",
    "patient",
    "patientname",
    "patientid",
    "patientbirthdate",
    "patientdob",
    "patientsex",
    "patientage",
    "patientaddress",
    "patientphone",
    "patientemail",
    "patienttelephonenumbers",
    "patientmotherbirthname",
    "otherpatientids",
    "otherpatientnames",
    "issuerofpatientid",
    "accessionnumber",
    "referringphysicianname",
    "dob",
    "birthdate",
    "dateofbirth",
    "birthday",
    "ngaysinh",
    "namsinh",
    "phone",
    "phonenumber",
    "mobile",
    "mobilenumber",
    "telephone",
    "telephonenumber",
    "tel",
    "sdt",
    "dienthoai",
    "sodienthoai",
    "address",
    "homeaddress",
    "streetaddress",
    "diachi",
    "email",
    "emailaddress",
    "cccd",
    "cmnd",
    "socccd",
    "socmnd",
    "nationalid",
    "ssn",
    "passport",
    "hochieu",
    "insuranceid",
    "healthinsurance",
    "bhyt",
    "sobhyt",
    "mabhyt",
    "mrn",
    "medicalrecordnumber",
    "sohoso",
    "mahoso",
    "mabenhnhan",
    "mabn",
    "zalo",
})
_PII_STANDALONE_TOKENS = frozenset({
    "cccd",
    "cmnd",
    "bhyt",
    "mrn",
    "sdt",
    "ssn",
    "dob",
    "email",
    "phone",
    "telephone",
    "passport",
    "zalo",
})


class KnowledgeError(Exception):
    pass


def _normalize_pii_key(key: str) -> tuple[str, tuple[str, ...]]:
    s = key.replace("đ", "d").replace("Đ", "D")
    decomposed = unicodedata.normalize("NFKD", s)
    ascii_ish = "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")
    spaced = _CAMEL_BOUNDARY_RE.sub(r"\1 \2", _CAMEL_ACRONYM_RE.sub(r"\1 \2", ascii_ish))
    tokens = tuple(t for t in _NON_ALNUM_RE.split(spaced.lower()) if t)
    return "".join(tokens), tokens


def _validate_json_keys(x, path: str = "") -> None:
    if isinstance(x, dict):
        for k, v in x.items():
            if not isinstance(k, str):
                raise KnowledgeError(
                    f"khóa dict trong kho tri thức phải là str, không nhận {type(k).__name__} ({k!r}) tại {path or '<root>'}"
                )
            _validate_json_keys(v, f"{path}{k}.")
    elif isinstance(x, (list, tuple)):
        for i, v in enumerate(x):
            _validate_json_keys(v, f"{path}{i}.")


def _scan_pii(x, path: str = "") -> None:
    if isinstance(x, dict):
        for k, v in x.items():
            compact, tokens = _normalize_pii_key(k)
            if compact in _PII_KEYS_COMPACT or any(tok in _PII_STANDALONE_TOKENS for tok in tokens):
                raise KnowledgeError(f"khóa định danh bị cấm trong kho tri thức: {path}{k}")
            _scan_pii(v, f"{path}{k}.")
    elif isinstance(x, (list, tuple)):
        for i, v in enumerate(x):
            _scan_pii(v, f"{path}{i}.")


def _canonical_json(obj: dict) -> str:
    try:
        return json.dumps(
            obj,
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise KnowledgeError(f"dữ liệu không thể tuần tự hóa JSON hợp lệ (NaN/Inf/kiểu lạ): {exc}") from exc


def _hash(ev: dict) -> str:
    body = {k: v for k, v in ev.items() if k != "hash"}
    return hashlib.sha256(_canonical_json(body).encode("utf-8")).hexdigest()


def _allowlist_audit_metadata(reviewers_path: Path | str, kb_path: Path) -> tuple[str, str]:
    """Chuẩn hóa đường dẫn allowlist (POSIX, tương đối nếu được; ngoài cwd/KB chỉ giữ tên file) và tính SHA-256."""
    p = Path(reviewers_path)
    try:
        sha256 = hashlib.sha256(p.read_bytes()).hexdigest()
    except OSError as exc:
        raise KnowledgeError(f"không đọc được danh sách người duyệt {p.name}: {exc}") from exc

    norm_p = Path(os.path.normpath(p))
    if not p.is_absolute() and not p.drive and ".." not in norm_p.parts:
        return norm_p.as_posix(), sha256

    try:
        resolved = p.resolve()
    except OSError:
        resolved = p

    bases: list[Path] = []
    try:
        bases.append(Path.cwd().resolve())
    except OSError:
        pass
    try:
        bases.append(kb_path.parent.resolve())
    except OSError:
        pass

    for base in bases:
        try:
            return resolved.relative_to(base).as_posix(), sha256
        except ValueError:
            continue

    return resolved.name, sha256


class KnowledgeBase:
    def __init__(self, path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    @classmethod
    def for_case(cls, case_dir: Path | str, *, filename: str = DEFAULT_CASE_KB_FILENAME) -> KnowledgeBase:
        """Gắn kho tri thức vào ``<case_dir>/plan/<filename>`` của hồ sơ ca ``IVN-...``.

        Fail closed (KnowledgeError) nếu ``case_dir`` không mang mã ca giả danh ``IVN-...``,
        thiếu thư mục ``plan/``, là symlink, hoặc ``filename`` tìm cách vượt ra ngoài ``plan/``.
        """
        if not isinstance(case_dir, (str, os.PathLike)):
            raise KnowledgeError(f"case_dir phải là đường dẫn hợp lệ, không nhận {type(case_dir).__name__}")
        if isinstance(case_dir, str) and not case_dir.strip():
            raise KnowledgeError("case_dir không được là chuỗi rỗng")
        if not isinstance(filename, str) or not _CASE_KB_FILENAME_RE.fullmatch(filename):
            raise KnowledgeError(
                "filename không hợp lệ (chỉ nhận tên file đơn [A-Za-z0-9._-] nằm trực tiếp trong plan/)"
            )

        cdir = Path(case_dir)
        if cdir.is_symlink():
            raise KnowledgeError("từ chối symlink làm thư mục ca")
        if not cdir.is_dir():
            raise KnowledgeError("thư mục ca không tồn tại")

        cdir_resolved = cdir.resolve()
        case_id = cdir_resolved.name
        if not _CASE_DIR_ID_RE.fullmatch(case_id) or not _CASE_REF.fullmatch(case_id):
            raise KnowledgeError(
                "tên thư mục ca phải là mã giả danh dạng IVN-[A-Z0-9-]+ (<=64 ký tự), không chứa tên bệnh nhân"
            )
        if cdir.name not in ("", ".", ".."):
            if not _CASE_DIR_ID_RE.fullmatch(cdir.name) or not _CASE_REF.fullmatch(cdir.name):
                raise KnowledgeError(
                    "tên thư mục ca phải là mã giả danh dạng IVN-[A-Z0-9-]+ (<=64 ký tự), không chứa tên bệnh nhân"
                )
            base_dir = cdir
        else:
            base_dir = cdir_resolved

        plan_dir = base_dir / "plan"
        if plan_dir.is_symlink():
            raise KnowledgeError("từ chối symlink cho thư mục plan/")
        if not plan_dir.is_dir():
            raise KnowledgeError("thư mục ca thiếu thư mục con bắt buộc 'plan/'")

        plan_resolved = plan_dir.resolve()
        target = plan_dir / filename
        if target.is_symlink():
            raise KnowledgeError("từ chối symlink cho file kho tri thức")
        if target.exists() and target.is_dir():
            raise KnowledgeError("đường dẫn kho tri thức không được là thư mục")
        target_resolved = (plan_resolved / filename).resolve()
        try:
            rel = target_resolved.relative_to(plan_resolved)
        except ValueError as exc:
            raise KnowledgeError("đường dẫn kho tri thức vượt ra ngoài plan/") from exc
        if len(rel.parts) != 1 or target_resolved.parent != plan_resolved:
            raise KnowledgeError("đường dẫn kho tri thức phải nằm trực tiếp trong plan/")

        return cls(target)

    # ---- ghi --------------------------------------------------------------
    def record_proposal(self, *, case_ref: str, site_fdi: int, candidates: list[Candidate],
                        result: DecisionResult, config: DecisionConfig) -> str:
        if not isinstance(case_ref, str) or not _CASE_REF.match(case_ref):
            raise KnowledgeError("case_ref phải là mã giả danh [A-Za-z0-9_-], không phải tên bệnh nhân")
        if isinstance(site_fdi, _BOOL_TYPES) or not isinstance(site_fdi, (int, np.integer)):
            raise KnowledgeError(f"site_fdi phải là số nguyên, không nhận {site_fdi!r}")
        site_fdi_int = int(site_fdi)
        if site_fdi_int <= 0:
            raise KnowledgeError(f"site_fdi phải > 0, không nhận {site_fdi_int}")
        ids = {c.id for c in candidates}
        if not set(result.presented) <= ids or not set(result.rejected) <= ids:
            raise KnowledgeError("kết quả engine tham chiếu phương án không có trong danh sách ứng viên")
        rid = uuid.uuid4().hex[:16]
        self._append("proposal", rid, {"case_ref": case_ref, "site_fdi": site_fdi_int,
                                       "candidates": [c.to_dict() for c in candidates],
                                       "result": result.to_dict(), "config": config.to_dict()})
        return rid

    def record_review(self, record_id: str, *, reviewer: str, verdict: str,
                      base_candidate_id: str | None, approved_plan: ImplantPlan | None,
                      reasons: dict[str, dict], flagged_violation_ids=(),
                      planning_minutes: float | None = None, baseline_minutes: float | None = None,
                      reviewers_path: Path | str | None = None) -> dict:
        """Ghi quyết định của chuyên gia. Trả các độ lệch đã tính.

        reasons: {mục thay đổi: {"code": REASON_CODES, "text": "..."}}. Khóa đặc biệt:
        "_overall" (bắt buộc khi rejected_all), "_override" (khi chọn phương án engine đã loại).
        """
        _validate_reviewer(reviewer, err_cls=KnowledgeError, context="reviewer", reviewers_path=reviewers_path)
        allowlist_audit: tuple[str, str] | None = (
            _allowlist_audit_metadata(reviewers_path, self.path)
            if reviewers_path is not None
            else None
        )
        if verdict not in VERDICTS:
            raise KnowledgeError(f"verdict phải thuộc {VERDICTS}")
        if not isinstance(reasons, dict):
            raise KnowledgeError("reasons phải là dict")
        if isinstance(flagged_violation_ids, (str, bytes)):
            raise KnowledgeError("flagged_violation_ids phải là danh sách mã phương án")
        flagged_list = list(flagged_violation_ids)

        rec = self._records().get(record_id)
        if rec is None or rec["proposal"] is None:
            raise KnowledgeError(f"không có proposal {record_id}")
        if rec["review"] is not None:
            raise KnowledgeError("ca đã có review; sửa quyết định = tạo proposal mới (append-only)")
        prop = rec["proposal"]
        cands = {c["id"]: ImplantPlan.from_dict(c["plan"]) for c in prop["candidates"]}
        presented, rejected = prop["result"]["presented"], prop["result"]["rejected"]

        seen_flagged: set[str] = set()
        for fid in flagged_list:
            if not isinstance(fid, str) or fid not in presented:
                raise KnowledgeError(f"{fid!r} không nằm trong các phương án đã trình bày")
            if fid in seen_flagged:
                raise KnowledgeError(f"flagged_violation_ids bị trùng: {fid!r}")
            seen_flagged.add(fid)

        for k, r in reasons.items():
            if not isinstance(k, str):
                raise KnowledgeError(f"khóa lý do phải là str, không nhận {k!r}")
            if not isinstance(r, dict):
                raise KnowledgeError(f"lý do cho {k!r} phải là dict có code và text")
            text = r.get("text")
            if r.get("code") not in REASON_CODES or not isinstance(text, str) or not text.strip():
                raise KnowledgeError(f"lý do cho {k!r} cần code thuộc REASON_CODES và ghi chú là chuỗi không rỗng")

        deltas, changed, override = None, [], False
        if verdict == "rejected_all":
            if "_overall" not in reasons:
                raise KnowledgeError("rejected_all cần lý do '_overall'")
            if base_candidate_id is not None:
                raise KnowledgeError("rejected_all không có phương án gốc")
            if approved_plan is not None and not isinstance(approved_plan, ImplantPlan):
                raise KnowledgeError("approved_plan phải là ImplantPlan hoặc None")
        else:
            if base_candidate_id not in cands or not isinstance(approved_plan, ImplantPlan):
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

        validated_minutes: list[float | None] = []
        for name, m in (("planning_minutes", planning_minutes), ("baseline_minutes", baseline_minutes)):
            if m is None:
                validated_minutes.append(None)
            else:
                try:
                    val = _finite_number(m, name)
                except DecisionError as exc:
                    raise KnowledgeError(f"{name} phải là số hữu hạn > 0 hoặc None") from exc
                if not val > 0.0:
                    raise KnowledgeError("thời gian lập kế hoạch phải > 0 hoặc None")
                validated_minutes.append(val)

        review_data = {
            "reviewer": reviewer, "verdict": verdict, "base_candidate_id": base_candidate_id,
            "approved_plan": approved_plan.to_dict() if approved_plan else None,
            "deltas": deltas, "changed": changed, "override_of_rejected": override,
            "reasons": reasons, "flagged_violation_ids": flagged_list,
            "planning_minutes": validated_minutes[0], "baseline_minutes": validated_minutes[1]}
        if allowlist_audit is not None:
            review_data["reviewers_allowlist_path"] = allowlist_audit[0]
            review_data["reviewers_allowlist_sha256"] = allowlist_audit[1]
        self._append("review", record_id, review_data)
        return {"deltas": deltas, "changed": changed, "override_of_rejected": override}

    def record_followup(self, record_id: str, *, by: str, date: str, outcome: dict) -> None:
        _validate_reviewer(by, err_cls=KnowledgeError, context="kết quả theo dõi by")
        if not isinstance(date, str) or not _DATE_RE.match(date):
            raise KnowledgeError(f"ngày theo dõi không hợp lệ (cần YYYY-MM-DD): {date!r}")
        try:
            datetime.strptime(date, "%Y-%m-%d")
        except ValueError as exc:
            raise KnowledgeError(f"ngày theo dõi không hợp lệ: {date!r}") from exc
        if not isinstance(outcome, dict):
            raise KnowledgeError("outcome phải là dict")
        rec = self._records().get(record_id)
        if rec is None or rec["review"] is None:
            raise KnowledgeError("chỉ ghi theo dõi cho ca đã có review")
        self._append("followup", record_id, {"by": by, "date": date, "outcome": outcome})

    # ---- đọc --------------------------------------------------------------
    def records(self) -> list[dict]:
        return list(self._records().values())

    def verify(self) -> tuple[int, str | None]:
        """Kiểm tra chuỗi hash. Trả (số_bản_ghi, hash_cuối) hoặc (0, None) nếu rỗng.

        Raise KnowledgeError nếu file bị sửa, xóa/đảo dòng, cắt cụt, JSON vỡ hoặc lỗi UTF-8.
        Lưu ý: phát hiện cắt xóa dòng cuối cần neo hash ngoài (external anchor).
        """
        events, last_hash = self._events_verified()
        return (len(events), last_hash)

    # ---- nội bộ -----------------------------------------------------------
    def _events(self) -> list[dict]:
        if not self.path.exists():
            return []
        try:
            raw_bytes = self.path.read_bytes()
        except OSError as exc:
            raise KnowledgeError(f"không đọc được kho tri thức: {exc}") from exc
        if not raw_bytes:
            return []
        try:
            text = raw_bytes.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise KnowledgeError(f"kho tri thức không phải UTF-8 hợp lệ: {exc}") from exc
        if not text.endswith("\n"):
            raise KnowledgeError("kho tri thức bị cắt cụt (thiếu ký tự xuống dòng ở cuối file)")
        events: list[dict] = []
        for lineno, line in enumerate(text.splitlines(), 1):
            if not line.strip():
                raise KnowledgeError(f"kho tri thức có dòng trống bất thường ở dòng {lineno}")
            try:
                ev = json.loads(line)
            except json.JSONDecodeError as exc:
                raise KnowledgeError(f"kho tri thức có JSON hỏng ở dòng {lineno}: {exc}") from exc
            if not isinstance(ev, dict):
                raise KnowledgeError(f"kho tri thức ở dòng {lineno} phải là JSON object")
            events.append(ev)
        return events

    def _events_verified(self) -> tuple[list[dict], str | None]:
        events = self._events()
        prev: str | None = None
        for n, ev in enumerate(events, 1):
            try:
                if not isinstance(ev, dict):
                    raise KnowledgeError(f"kho tri thức bị sửa hoặc hỏng ở dòng {n}")
                for req in _REQUIRED_EVENT_FIELDS:
                    if req not in ev:
                        raise KnowledgeError(f"kho tri thức thiếu trường {req!r} ở dòng {n}")
                seq = ev.get("seq")
                ev_type = ev.get("type")
                rec_id = ev.get("record_id")
                data = ev.get("data")
                ev_hash = ev.get("hash")
                if (
                    isinstance(seq, _BOOL_TYPES)
                    or seq != n
                    or ev_type not in _VALID_EVENT_TYPES
                    or not isinstance(rec_id, str)
                    or not rec_id
                    or not isinstance(data, dict)
                    or not isinstance(ev_hash, str)
                    or not _SHA256_HEX_RE.match(ev_hash)
                    or ev.get("prev") != prev
                ):
                    raise KnowledgeError(f"kho tri thức bị sửa hoặc hỏng ở dòng {n}")
                if _hash(ev) != ev_hash:
                    raise KnowledgeError(f"kho tri thức bị sửa hoặc hỏng ở dòng {n}")
                prev = ev_hash
            except KnowledgeError:
                raise
            except (AttributeError, KeyError, TypeError, ValueError) as exc:
                raise KnowledgeError(f"kho tri thức bị sửa hoặc hỏng ở dòng {n}: {exc}") from exc
        return events, prev

    def _records(self) -> dict[str, dict]:
        events, _ = self._events_verified()
        out: dict[str, dict] = {}
        try:
            for ev in events:
                r = out.setdefault(ev["record_id"], {"record_id": ev["record_id"], "proposal": None,
                                                     "review": None, "followups": []})
                if ev["type"] == "followup":
                    r["followups"].append(ev["data"])
                else:
                    r[ev["type"]] = ev["data"]
        except (AttributeError, KeyError, TypeError) as exc:
            raise KnowledgeError(f"cấu trúc sự kiện trong kho tri thức bị hỏng: {exc}") from exc
        return out

    def _append(self, typ: str, record_id: str, data: dict) -> None:
        _validate_json_keys(data)
        _scan_pii(data)
        evs, last_hash = self._events_verified()
        ev = {"schema": SCHEMA_VERSION, "seq": len(evs) + 1, "type": typ, "record_id": record_id,
              "t": datetime.now(timezone.utc).isoformat(), "data": data,
              "prev": last_hash}
        ev["hash"] = _hash(ev)
        line = _canonical_json(ev) + "\n"
        with self.path.open("a", encoding="utf-8", newline="\n") as f:
            f.write(line)
            f.flush()
            os.fsync(f.fileno())


__all__ = ["KnowledgeBase", "KnowledgeError", "VERDICTS", "DecisionError"]
