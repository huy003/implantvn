"""Preview local research settings without changing the current shell session."""
from __future__ import annotations

import re
import unicodedata
from pathlib import Path
from typing import Any

from ivn import real_setup as setup
from ivn.phi_f06_guard import PhiF06GuardError, validate_clean_identifier
from . import real_unlock

_HOST_PATH_RE = re.compile(
    r"(?:^|[\s\"'=:(\[{])[/\\]|[A-Za-z]:[/\\]|~[/\\]|file:[/]{2,}|\\\\[A-Za-z0-9._-]+\\",
    re.IGNORECASE,
)
_QUOTED_VALUE_RE = re.compile(r"'([^']*)'|\"([^\"]*)\"")
_REVIEWER_CONFIG_SAFE = "config/reviewers.json"


def _sanitize_ui_detail(text: str) -> str:
    """Zero-echo sanitization for UI error table cells: never leak host paths, PHI, or F06."""
    if type(text) is not str or not text.strip():
        return "Lỗi không xác định"
    is_reviewer_err = "reviewers.json" in text or "người duyệt" in text.lower()
    if len(text) > 512:
        return (
            "Người duyệt không hợp lệ (không thuộc config/reviewers.json; giá trị đã bị ẩn)"
            if is_reviewer_err
            else "Nội dung lỗi cấu hình không hợp lệ (đã bị ẩn để tránh lộ PHI/F06)"
        )
    nfkc = unicodedata.normalize("NFKC", text)
    if len(nfkc) > 512 or real_unlock._has_spoof_unicode(text) or real_unlock._has_spoof_unicode(nfkc):
        return (
            "Người duyệt không hợp lệ (không thuộc config/reviewers.json; giá trị đã bị ẩn)"
            if is_reviewer_err
            else "Nội dung lỗi cấu hình không hợp lệ (đã bị ẩn để tránh lộ PHI/F06)"
        )
    # Allow the static repo-relative hint "config/reviewers.json" when scanning for host paths.
    raw_without_cfg = text.replace(_REVIEWER_CONFIG_SAFE, "reviewers_cfg")
    probe = raw_without_cfg.translate(real_unlock._SEP_NORM_MAP)
    if _HOST_PATH_RE.search(raw_without_cfg) or _HOST_PATH_RE.search(probe):
        return (
            "Người duyệt không hợp lệ (không thuộc config/reviewers.json; giá trị đã bị ẩn)"
            if is_reviewer_err
            else "Không đọc được cấu hình (đường dẫn cục bộ đã bị ẩn)"
        )
    if real_unlock._has_extra_phi_f06(raw_without_cfg) or real_unlock._has_extra_phi_f06(probe):
        return (
            "Người duyệt không hợp lệ (không thuộc config/reviewers.json; giá trị đã bị ẩn)"
            if is_reviewer_err
            else "Nội dung lỗi cấu hình không hợp lệ (đã bị ẩn để tránh lộ PHI/F06)"
        )
    for match in _QUOTED_VALUE_RE.finditer(text):
        inner = match.group(1) if match.group(1) is not None else match.group(2)
        if not real_unlock._is_safe_technical_token(inner):
            return (
                "Người duyệt không hợp lệ (không thuộc config/reviewers.json; giá trị đã bị ẩn)"
                if is_reviewer_err
                else "Giá trị cấu hình không hợp lệ (đã bị ẩn để tránh lộ PHI/F06)"
            )
    try:
        raw_clean = raw_without_cfg.strip()
        probe_clean = probe.strip()
        validate_clean_identifier(raw_clean, field_name="ui_detail", max_len=512)
        if probe_clean != raw_clean:
            validate_clean_identifier(probe_clean, field_name="ui_detail", max_len=512)
    except PhiF06GuardError:
        return (
            "Người duyệt không hợp lệ (không thuộc config/reviewers.json; giá trị đã bị ẩn)"
            if is_reviewer_err
            else "Nội dung lỗi cấu hình không hợp lệ (đã bị ẩn để tránh lộ PHI/F06)"
        )
    return text


def _normalize_unlock_timestamps(data: Any) -> Any:
    """Enforce Python 3.9/3.14 ISO-8601 parity before delegating to ivn.real_setup."""
    if not isinstance(data, dict) or not isinstance(data.get("thresholds"), list):
        return data
    new_rows = []
    changed = False
    for entry in data["thresholds"]:
        if isinstance(entry, dict) and "approved_at" in entry:
            at = entry.get("approved_at")
            if at is not None and at != "":
                canon = real_unlock._canonical_when_for_py39(at)
                replacement = "invalid-iso" if canon is None else canon
                if replacement != at or type(at) is not str:
                    entry = dict(entry, approved_at=replacement)
                    changed = True
        new_rows.append(entry)
    return dict(data, thresholds=new_rows) if changed else data


def _sanitize_check(row: setup.Check) -> setup.Check:
    if row.status == "Hợp lệ":
        return row
    return setup.Check(row.key, row.status, _sanitize_ui_detail(row.detail))


def _catalog_rows(catalog: dict) -> list[setup.Check]:
    kit = catalog["drill_kit"]
    rows = [
        setup.Check("Nguồn hãng", "Hợp lệ", " · ".join(catalog[k] for k in
                    ("manufacturer", "system", "catalog_version", "source_note"))),
        setup.Check("Kit " + kit["kit_ref"], "Hợp lệ",
                    f"Tay khoan {kit['handpiece']['ref']} · đầu mũi {kit['drill_tip_length_mm']} mm"),
    ]
    for item in catalog["items"] + catalog["components"]:
        label = f"{item.get('component', 'implant')} · {item['ref']}"
        details = " · ".join(f"{k} = {v}" for k, v in item.items() if k.endswith(("_mm", "_deg")))
        rows.append(setup.Check(label, "Hợp lệ", details))
    return rows


class RealUnlockEditor:
    """A checked snapshot per file. A failed import always discards the previous selection."""

    def __init__(self) -> None:
        self.targets = {
            "catalog": real_unlock.resolve_side_file(
                real_unlock.ENV_CATALOG_FILE, real_unlock.DEFAULT_CATALOG_NAME, "catalogs"),
            "unlock": real_unlock.resolve_unlock_path(),
        }
        self.sources = dict(self.targets)
        self._documents: dict[str, dict] = {}
        self._checks: dict[str, list] = {}
        self._normalized: set[str] = set()
        self.pending: set[str] = set()
        for name, path in self.targets.items():
            self.load(name, path)

    def load(self, name: str, source: Path) -> None:
        self.pending.discard(name)
        self._normalized.discard(name)
        self._documents.pop(name, None)
        self.sources[name] = Path(source)
        title = "Catalog và kit" if name == "catalog" else "Ngưỡng mở khóa"
        try:
            if self.sources[name].is_symlink() and "TEMPLATE" in self.sources[name].resolve().name.upper():
                raise setup.SetupError("Từ chối nạp liên kết tượng trưng trỏ tới mẫu TEMPLATE")
            data = setup.read_json(source)
            if name == "catalog":
                data = setup.validate_catalog(data)
                rows = _catalog_rows(data)
            else:
                raw_data = data
                data = _normalize_unlock_timestamps(raw_data)
                if data != raw_data:
                    self._normalized.add(name)
                rows = [_sanitize_check(row) for row in setup.unlock_checks(data)]
                if any(row.status != "Hợp lệ" for row in rows):
                    self._normalized.discard(name)
                    self._checks[name] = rows
                    return
                if {row.key for row in rows} != set(real_unlock.KNOWN_KEYS):
                    self._normalized.discard(name)
                    raise setup.SetupError("Mẫu không khớp bộ đọc của Slicer")
            self._documents[name] = data
            self._checks[name] = rows
            if self.sources[name].resolve() != self.targets[name].resolve():
                self.pending.add(name)
        except FileNotFoundError:
            self._checks[name] = [setup.Check(title, "Thiếu", "Chọn file JSON để kiểm tra")]
            if name == "unlock":
                self._checks[name].extend(setup.Check(key, "Thiếu", "Chưa nạp ngưỡng")
                                          for key in real_unlock.KNOWN_KEYS)
        except OSError as exc:
            self._checks[name] = [setup.Check(title, "Lỗi", f"Không đọc được tệp cấu hình ({type(exc).__name__})")]
        except ValueError as exc:
            self._checks[name] = [setup.Check(title, "Lỗi", _sanitize_ui_detail(str(exc)))]

    def checks(self) -> list[setup.Check]:
        rows = self._checks["catalog"] + self._checks["unlock"]
        if len(self._documents) == 2:
            try:
                setup.check_pair(self._documents["catalog"], self._documents["unlock"])
            except setup.SetupError as exc:
                rows.append(setup.Check("Đối chiếu kit", "Lỗi", _sanitize_ui_detail(str(exc))))
        return rows

    def can_save(self) -> bool:
        return bool(self.pending) and all(c.status == "Hợp lệ" for c in self.checks())

    def save(self) -> None:
        if not self.can_save():
            raise setup.SetupError("Cần đủ catalog và 29 ngưỡng hợp lệ, khớp kit")
        payloads = {name: self._documents[name] for name in self.pending}
        if "unlock" not in payloads:
            if self.targets["unlock"].exists():
                disk_raw = setup.read_json(self.targets["unlock"])
                disk_norm = _normalize_unlock_timestamps(disk_raw)
                if disk_norm != disk_raw:
                    payloads["unlock"] = disk_norm
            elif "unlock" in self._normalized and "unlock" in self._documents:
                payloads["unlock"] = self._documents["unlock"]
        setup.install(catalog_file=self.targets["catalog"], unlock_file=self.targets["unlock"],
                      **payloads)
        for name, path in self.targets.items():
            self.load(name, path)
