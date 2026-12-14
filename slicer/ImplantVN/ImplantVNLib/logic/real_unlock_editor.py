"""Preview local research settings without changing the current shell session."""
from __future__ import annotations

from pathlib import Path

from ivn import real_setup as setup
from . import real_unlock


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
        self.pending: set[str] = set()
        for name, path in self.targets.items():
            self.load(name, path)

    def load(self, name: str, source: Path) -> None:
        self.pending.discard(name)
        self._documents.pop(name, None)
        self.sources[name] = Path(source)
        title = "Catalog và kit" if name == "catalog" else "Ngưỡng mở khóa"
        try:
            data = setup.read_json(source)
            if name == "catalog":
                data = setup.validate_catalog(data)
                rows = _catalog_rows(data)
            else:
                rows = setup.unlock_checks(data)
                if any(row.status != "Hợp lệ" for row in rows):
                    self._checks[name] = rows
                    return
                if {row.key for row in rows} != set(real_unlock.KNOWN_KEYS):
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
        except (ValueError, OSError) as exc:
            self._checks[name] = [setup.Check(title, "Lỗi", str(exc))]

    def checks(self) -> list[setup.Check]:
        rows = self._checks["catalog"] + self._checks["unlock"]
        if len(self._documents) == 2:
            try:
                setup.check_pair(self._documents["catalog"], self._documents["unlock"])
            except setup.SetupError as exc:
                rows.append(setup.Check("Đối chiếu kit", "Lỗi", str(exc)))
        return rows

    def can_save(self) -> bool:
        return bool(self.pending) and all(c.status == "Hợp lệ" for c in self.checks())

    def save(self) -> None:
        if not self.can_save():
            raise setup.SetupError("Cần đủ catalog và 29 ngưỡng hợp lệ, khớp kit")
        setup.install(catalog_file=self.targets["catalog"], unlock_file=self.targets["unlock"],
                      **{name: self._documents[name] for name in self.pending})
        for name, path in self.targets.items():
            self.load(name, path)
