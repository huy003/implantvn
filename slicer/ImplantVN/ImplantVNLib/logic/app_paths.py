"""Single source of truth for DIBIX_DATA_ROOT-derived runtime paths (stdlib only).

Resolves ``DIBIX_DATA_ROOT`` into ``cases/``, ``config/``, ``seg/``, ``logs/``,
``reports/``, ``tmp/``, and ``demo_bundles/`` subdirectories and exports the
corresponding ``IVN_*`` / ``DIBIX_*`` / ``IMPLANTVN_*`` environment variables
only when they are not already set to a non-empty value.
"""
from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import sys
from typing import Dict, Mapping, MutableMapping, Optional, Union

DATA_ROOT_ENV: str = "DIBIX_DATA_ROOT"

ENV_CLINIC_CASE_DIR: str = "IVN_CLINIC_CASE_DIR"
ENV_REAL_CATALOG_FILE: str = "IVN_REAL_CATALOG_FILE"
ENV_REAL_UNLOCK_FILE: str = "IVN_REAL_UNLOCK_FILE"
ENV_REAL_PRICE_FILE: str = "IVN_REAL_PRICE_FILE"
ENV_SEG_HOME: str = "IVN_SEG_HOME"
ENV_DEMO_BUNDLE_DIR: str = "IMPLANTVN_DEMO_BUNDLE_DIR"
ENV_LOG_DIR: str = "DIBIX_LOG_DIR"
ENV_REPORTS_DIR: str = "DIBIX_REPORTS_DIR"

DEFAULT_CATALOG_FILENAME: str = "real_catalog.local.json"
DEFAULT_UNLOCK_FILENAME: str = "real_case_unlock.local.json"
DEFAULT_PRICE_FILENAME: str = "real_price_list.local.json"

_MAC_OS_ROOT_SYMLINKS = {
    "/var": "private/var",
    "/tmp": "private/tmp",
    "/etc": "private/etc",
}


def _is_allowed_os_root_symlink(path: Path) -> bool:
    if sys.platform != "darwin":
        return False
    expected = _MAC_OS_ROOT_SYMLINKS.get(path.as_posix())
    if expected is None:
        return False
    try:
        return str(os.readlink(path)).lstrip("/") == expected
    except (OSError, ValueError):
        return False


def _has_symlink_in_chain(path: Path) -> bool:
    """Return True if *path* or any existing parent is a symlink or reparse point."""
    try:
        cur = Path(os.path.abspath(os.fspath(path)))
    except (OSError, TypeError, ValueError):
        return True
    while True:
        parent = cur.parent
        if parent == cur:
            return False
        try:
            is_link = cur.is_symlink()
            if not is_link and os.path.lexists(os.fspath(cur)):
                st = cur.lstat()
                file_attrs = int(getattr(st, "st_file_attributes", 0) or 0)
                is_link = bool(file_attrs & 0x0400)
        except (OSError, ValueError):
            return True
        if is_link and not _is_allowed_os_root_symlink(cur):
            return True
        cur = parent


@dataclass(frozen=True)
class AppPaths:
    """Immutable directory layout derived from ``DIBIX_DATA_ROOT``."""

    data_root: Path
    cases_dir: Path
    config_dir: Path
    seg_dir: Path
    logs_dir: Path
    reports_dir: Path
    tmp_dir: Path
    demo_bundles_dir: Path

    @property
    def real_catalog_file(self) -> Path:
        return self.config_dir / DEFAULT_CATALOG_FILENAME

    @property
    def real_unlock_file(self) -> Path:
        return self.config_dir / DEFAULT_UNLOCK_FILENAME

    @property
    def real_price_file(self) -> Path:
        return self.config_dir / DEFAULT_PRICE_FILENAME

    def to_env(self) -> Dict[str, str]:
        """Return the derived environment variable mapping for existing modules."""
        return {
            ENV_CLINIC_CASE_DIR: str(self.cases_dir),
            ENV_REAL_CATALOG_FILE: str(self.real_catalog_file),
            ENV_REAL_UNLOCK_FILE: str(self.real_unlock_file),
            ENV_REAL_PRICE_FILE: str(self.real_price_file),
            ENV_SEG_HOME: str(self.seg_dir),
            ENV_DEMO_BUNDLE_DIR: str(self.demo_bundles_dir),
            ENV_LOG_DIR: str(self.logs_dir),
            ENV_REPORTS_DIR: str(self.reports_dir),
        }

    def ensure_dirs(self) -> None:
        """Create derived runtime directories safely, refusing symlinks in chain."""
        if _has_symlink_in_chain(self.data_root):
            raise ValueError("Invalid DIBIX_DATA_ROOT")
        for folder in (
            self.data_root,
            self.cases_dir,
            self.config_dir,
            self.seg_dir,
            self.logs_dir,
            self.reports_dir,
            self.tmp_dir,
        ):
            if _has_symlink_in_chain(folder):
                raise ValueError("Invalid DIBIX_DATA_ROOT")
            folder.mkdir(parents=True, exist_ok=True)
            if _has_symlink_in_chain(folder) or not folder.is_dir():
                raise ValueError("Invalid DIBIX_DATA_ROOT")


def resolve_app_paths(
    data_root: Union[str, Path, None] = None,
    env: Optional[Mapping[str, str]] = None,
) -> Optional[AppPaths]:
    """Resolve ``DIBIX_DATA_ROOT`` into an ``AppPaths`` layout, or ``None`` when unset."""
    source_env = os.environ if env is None else env
    raw = source_env.get(DATA_ROOT_ENV, "") if data_root is None else os.fspath(data_root)
    if raw is None:
        return None
    raw_str = str(raw).strip()
    if not raw_str:
        return None
    if "\x00" in raw_str:
        raise ValueError("Invalid DIBIX_DATA_ROOT")
    root = Path(os.path.abspath(os.path.expanduser(raw_str)))
    if _has_symlink_in_chain(root):
        raise ValueError("Invalid DIBIX_DATA_ROOT")
    return AppPaths(
        data_root=root,
        cases_dir=root / "cases",
        config_dir=root / "config",
        seg_dir=root / "seg",
        logs_dir=root / "logs",
        reports_dir=root / "reports",
        tmp_dir=root / "tmp",
        demo_bundles_dir=root / "demo_bundles",
    )


def apply_data_root_env(
    env: Optional[MutableMapping[str, str]] = None,
    *,
    data_root: Union[str, Path, None] = None,
    create_dirs: bool = False,
) -> Optional[AppPaths]:
    """Populate derived env vars from ``DIBIX_DATA_ROOT`` only when unset/empty.

    Does nothing and returns ``None`` when ``DIBIX_DATA_ROOT`` is not set.
    """
    target: MutableMapping[str, str] = os.environ if env is None else env
    paths = resolve_app_paths(data_root=data_root, env=target)
    if paths is None:
        return None
    if create_dirs:
        paths.ensure_dirs()
    for key, value in paths.to_env().items():
        existing = target.get(key)
        if existing is None or not str(existing).strip():
            target[key] = value
    return paths


__all__ = [
    "AppPaths",
    "DATA_ROOT_ENV",
    "DEFAULT_CATALOG_FILENAME",
    "DEFAULT_PRICE_FILENAME",
    "DEFAULT_UNLOCK_FILENAME",
    "ENV_CLINIC_CASE_DIR",
    "ENV_DEMO_BUNDLE_DIR",
    "ENV_LOG_DIR",
    "ENV_REAL_CATALOG_FILE",
    "ENV_REAL_PRICE_FILE",
    "ENV_REAL_UNLOCK_FILE",
    "ENV_REPORTS_DIR",
    "ENV_SEG_HOME",
    "apply_data_root_env",
    "resolve_app_paths",
]
