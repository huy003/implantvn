"""F01 — Hồ sơ ca: cấu trúc thư mục, nguồn gốc file (hash), quét định danh DICOM, cổng mục đích sử dụng.
WP-01c (giao implementation agent). Hợp đồng: tests/contracts/test_wp01c_case_store.py.
"""
from __future__ import annotations

from pathlib import Path

SOURCE_KINDS = ("cbct_dicom", "pano", "ios_upper", "ios_lower", "bite")
PANO_SOURCES = ("radiograph", "cbct_reconstruction")


class CaseError(Exception):
    pass


def create_case(root: Path, case_id: str) -> Path:
    raise NotImplementedError("WP-01c")


def register_source(case_dir: Path, kind: str, src: Path, *, pano_source: str | None = None) -> dict:
    raise NotImplementedError("WP-01c")


def verify_integrity(case_dir: Path) -> None:
    raise NotImplementedError("WP-01c")


def scan_dicom_identifiers(folder: Path, case_id: str) -> list[dict]:
    raise NotImplementedError("WP-01c")


def assert_purpose(case_dir: Path, purpose: str) -> None:
    raise NotImplementedError("WP-01c")
