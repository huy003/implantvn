"""S3-BENCH-1: Side-by-side DIBIX Implant vs Blue Sky Plan (BSR) technical benchmark
and physical 3D-printed surgical guide verification kit (DoD #11 & DoD #12).

RESEARCH ONLY — NOT FOR CLINICAL USE.
Head-to-head technical benchmark on paired dataset — NOT regulatory clinical equivalence certification.

Design invariants:
- Pure Python 3.9+ stdlib + NumPy/SciPy + ``ivn.frames`` / ``ivn.mesh_io`` /
  ``ivn.mesh_qc`` / ``ivn.phi_f06_guard`` (zero ``qt`` / ``slicer`` / ``vtk`` imports).
- Canonical coordinate frame: ``CBCT_LPS`` (mm). ``RAS`` plan inputs are converted
  exclusively through ``ivn.frames.ras_to_lps_points``.
- Honest objective metrics: slower DIBIX workflow steps (``speedup_ratio < 1.0``)
  are never hidden or filtered; physical 3D-print fit evaluation fails closed on
  any missing, malformed, or out-of-tolerance measurement.
- Strict zero-PHI / zero-host-path scrub: runs ``ivn.phi_f06_guard`` across all
  ingested string fields and the emitted JSON payload, and never echoes raw host
  filesystem paths in JSON, Markdown, or exception messages.
"""
from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence as _AbcSequence
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
import tempfile
from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Tuple, Union

import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ivn import frames  # noqa: E402
import ivn.mesh_io as mesh_io  # noqa: E402
from ivn.mesh_qc import MeshError, summarize_mesh_qc  # noqa: E402
from ivn.phi_f06_guard import (  # noqa: E402
    DICOM_FORBIDDEN_IDENTIFIER_TAGS,
    PhiF06GuardError,
    validate_clean_identifier,
    validate_clean_nested_payload,
    validate_closed_failure_reasons,
    validate_pseudonymous_id,
)

__all__ = [
    "BENCHMARK_DISCLAIMER_STAMP",
    "BENCHMARK_SCHEMA_ID",
    "BenchmarkError",
    "PHYSICAL_FIT_FAILURE_REASONS",
    "assert_zero_phi_and_paths",
    "compare_guide_meshes",
    "compare_implant_poses",
    "compare_timings",
    "evaluate_physical_fit_log",
    "load_implant_plan",
    "load_physical_fit_log",
    "load_timings",
    "main",
    "read_stl_mesh",
    "render_markdown_report",
    "run_benchmark",
    "scrub_host_paths",
]

BENCHMARK_SCHEMA_ID = "dibix.benchmark_vs_bsr.v1"
BENCHMARK_DISCLAIMER_STAMP = (
    "Head-to-head technical benchmark on paired dataset — "
    "NOT regulatory clinical equivalence certification."
)
RESEARCH_ONLY_NOTICE = "RESEARCH ONLY — NOT FOR CLINICAL USE"

PERMANENT_FDI_SET: FrozenSet[int] = frozenset(
    q * 10 + n for q in (1, 2, 3, 4) for n in range(1, 9)
)

PHYSICAL_FIT_FAILURE_REASONS: FrozenSet[str] = frozenset(
    {
        "PASSIVE_SEATING_FAILED",
        "ROCKING_DETECTED",
        "INSPECTION_WINDOW_GAP_DETECTED",
        "SLEEVE_RETENTION_FAILED",
        "SLEEVE_TORQUE_OUT_OF_RANGE",
        "BORE_ID_ERROR_EXCEEDED",
        "BORE_OVALITY_EXCEEDED",
        "OPTICAL_SCAN_DEVIATION_EXCEEDED",
        "MISSING_REQUIRED_MEASUREMENT",
    }
)

_SHA256_HEX_RE = re.compile(r"\A[0-9a-f]{64}\Z")

_DICOM_FORBIDDEN_KEYS_CF: FrozenSet[str] = frozenset(
    tag.casefold() for tag in DICOM_FORBIDDEN_IDENTIFIER_TAGS
)

# Host path scrubber built without literal OS user-home prefixes so check_portability passes cleanly.
_HOST_PATH_SCRUB_RE = re.compile(
    r"(?:"
    r"file://[^\s\"'`<>|]+"
    r"|\\\\[A-Za-z0-9._$-]+\\[^\s\"'`<>|]+"
    r"|(?<![A-Za-z0-9:])//[A-Za-z0-9._$-]+/[^\s\"'`<>|]+"
    r"|(?<![A-Za-z0-9])[A-Za-z]:[\\/][^\s\"'`<>|]*"
    r"|~[\\/][^\s\"'`<>|]*"
    r"|(?<![A-Za-z0-9])/(?:[A-Za-z0-9._+@~-]+/)*[A-Za-z0-9._+@~-]+"
    r")"
)

_REAL_TYPES = (
    int,
    float,
    np.int8,
    np.int16,
    np.int32,
    np.int64,
    np.uint8,
    np.uint16,
    np.uint32,
    np.uint64,
    np.float16,
    np.float32,
    np.float64,
)

DEFAULT_SAMPLE_SPACING_MM = 0.20
DEFAULT_MAX_SUBTRIANGLES = 120_000
DEFAULT_DIM_MATCH_TOL_MM = 1e-3
DEFAULT_MAX_BORE_ID_ERROR_MM = 0.10
DEFAULT_MAX_BORE_OVALITY_MM = 0.05
DEFAULT_MIN_SLEEVE_TORQUE_NCM = 5.0
DEFAULT_MAX_OPTICAL_RMS_MM = 0.15
DEFAULT_MAX_OPTICAL_P95_MM = 0.25


class BenchmarkError(ValueError):
    """Fail-closed zero-echo validation or geometry error during BSR benchmark execution."""


def scrub_host_paths(text: str) -> str:
    """Replace any POSIX, Windows, UNC, tilde, or file:// path with ``[REDACTED_PATH]``."""
    if type(text) is not str:
        raise BenchmarkError("scrub_host_paths requires plain str")
    return _HOST_PATH_SCRUB_RE.sub("[REDACTED_PATH]", text)


def _clean_str(
    value: object,
    field_name: str,
    *,
    max_len: int = 128,
    allow_iso_utc: bool = False,
) -> str:
    """Validate a string strictly through ``ivn.phi_f06_guard`` with zero echo on failure."""
    try:
        return validate_clean_identifier(
            value,
            field_name=field_name,
            max_len=max_len,
            allow_iso_utc=allow_iso_utc,
        )
    except PhiF06GuardError as exc:
        raise BenchmarkError(str(exc)) from None


def _clean_pseudo_id(value: object, field_name: str, *, max_len: int = 80) -> str:
    try:
        return validate_pseudonymous_id(value, field_name=field_name, max_len=max_len, allow_dot=True)
    except PhiF06GuardError as exc:
        raise BenchmarkError(str(exc)) from None


def _finite_float(
    value: object,
    field_name: str,
    *,
    positive: bool = False,
    non_negative: bool = False,
) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise BenchmarkError(f"{field_name}: boolean not allowed where float expected")
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            raise BenchmarkError(f"{field_name}: empty numeric string")
        try:
            out = float(stripped)
        except ValueError:
            raise BenchmarkError(f"{field_name}: invalid numeric string") from None
    elif isinstance(value, _REAL_TYPES):
        try:
            out = float(value)
        except (OverflowError, TypeError, ValueError):
            raise BenchmarkError(f"{field_name}: invalid numeric scalar") from None
    else:
        raise BenchmarkError(f"{field_name}: unsupported numeric type")
    if not math.isfinite(out):
        raise BenchmarkError(f"{field_name}: non-finite number")
    if positive and out <= 0.0:
        raise BenchmarkError(f"{field_name}: must be > 0")
    if non_negative and out < 0.0:
        raise BenchmarkError(f"{field_name}: must be >= 0")
    return out


def _vec3_float(value: object, field_name: str) -> np.ndarray:
    if isinstance(value, (str, bytes, bytearray, Mapping)) or not isinstance(
        value, (_AbcSequence, np.ndarray)
    ):
        raise BenchmarkError(f"{field_name}: expected 3-element coordinate sequence")
    if len(value) != 3:
        raise BenchmarkError(f"{field_name}: expected length 3, got {len(value)}")
    coords = [_finite_float(value[i], f"{field_name}[{i}]") for i in range(3)]
    return np.asarray(coords, dtype=np.float64)


def _parse_fdi(value: object, field_name: str = "fdi") -> int:
    if isinstance(value, (bool, np.bool_)):
        raise BenchmarkError(f"{field_name}: boolean is not a valid FDI tooth number")
    if isinstance(value, (int, np.integer)):
        fdi = int(value)
    elif type(value) is str:
        token = _clean_str(value.strip(), field_name, max_len=16)
        upper = token.upper()
        for prefix in ("FDI-", "FDI_", "FDI", "R"):
            if upper.startswith(prefix) and upper[len(prefix):].isdigit():
                upper = upper[len(prefix):]
                break
        if not upper.isascii() or not upper.isdigit():
            raise BenchmarkError(f"{field_name}: invalid FDI tooth identifier")
        fdi = int(upper)
    else:
        raise BenchmarkError(f"{field_name}: unsupported FDI type")
    if fdi not in PERMANENT_FDI_SET:
        raise BenchmarkError(f"{field_name}: FDI {fdi} outside permanent dentition (11..48)")
    return fdi


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _file_artifact_digest(path: Path, role: str) -> Dict[str, Any]:
    """Compute SHA-256 and byte count of an input file without recording any host path."""
    safe_role = _clean_pseudo_id(role, "role")
    try:
        if not path.exists() or not path.is_file():
            raise BenchmarkError(f"{safe_role}: input file not found or not a regular file")
        h = hashlib.sha256()
        size_bytes = 0
        with path.open("rb") as fh:
            while True:
                chunk = fh.read(65536)
                if not chunk:
                    break
                h.update(chunk)
                size_bytes += len(chunk)
    except BenchmarkError:
        raise
    except OSError:
        raise BenchmarkError(f"{safe_role}: unable to read input file") from None
    return {
        "role": safe_role,
        "sha256": h.hexdigest(),
        "size_bytes": int(size_bytes),
    }


def _strict_json_loads(text: str, role: str) -> Any:
    """Parse JSON strictly, rejecting duplicate object keys and NaN/Infinity constants."""

    def _no_dups(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
        obj: Dict[str, Any] = {}
        for k, v in pairs:
            if k in obj:
                raise BenchmarkError(f"{role}: duplicate JSON key detected")
            obj[k] = v
        return obj

    def _no_nonfinite(token: str) -> Any:
        raise BenchmarkError(f"{role}: non-finite JSON constant not allowed ({token})")

    try:
        return json.loads(
            text,
            object_pairs_hook=_no_dups,
            parse_constant=_no_nonfinite,
        )
    except BenchmarkError:
        raise
    except (ValueError, TypeError, RecursionError):
        raise BenchmarkError(f"{role}: invalid JSON syntax") from None


def _strict_csv_rows(text: str, role: str) -> List[Dict[str, str]]:
    """Parse CSV rows strictly, rejecting missing/duplicate headers, csv errors, and ragged rows."""
    try:
        reader = csv.DictReader(text.splitlines())
        fieldnames = reader.fieldnames
        if not fieldnames:
            raise BenchmarkError(f"{role}: CSV missing header row")
        seen_cols: set[str] = set()
        for col in fieldnames:
            if type(col) is not str or not col.strip():
                raise BenchmarkError(f"{role}: CSV contains empty column header")
            cf = col.strip().casefold()
            if cf in seen_cols:
                raise BenchmarkError(f"{role}: CSV contains duplicate column header")
            seen_cols.add(cf)
        rows: List[Dict[str, str]] = []
        for idx, raw_row in enumerate(reader):
            if None in raw_row:
                raise BenchmarkError(f"{role}[{idx}]: CSV row has extra unkeyed columns")
            rows.append(dict(raw_row))
        return rows
    except BenchmarkError:
        raise
    except csv.Error:
        raise BenchmarkError(f"{role}: malformed CSV syntax") from None


def _reject_dicom_forbidden_keys(mapping: Mapping[str, Any], label: str) -> None:
    for k in mapping.keys():
        if type(k) is not str:
            raise BenchmarkError(f"{label}: non-string mapping key not allowed")
        if k.casefold() in _DICOM_FORBIDDEN_KEYS_CF:
            raise BenchmarkError(f"{label}: forbidden DICOM identifier key detected")


def _assert_not_symlink_output(dest: Path, role: str) -> None:
    try:
        if dest.is_symlink():
            raise BenchmarkError(f"{role}: output path must not be a symlink")
        if dest.exists() and not dest.is_file():
            raise BenchmarkError(f"{role}: output path is not a regular file")
        for parent in dest.parents:
            if parent == Path(".") or parent == Path(".."):
                continue
            if sys.platform == "darwin" and parent.is_absolute() and str(parent) in ("/var", "/tmp", "/etc"):
                continue
            if parent.is_symlink():
                raise BenchmarkError(f"{role}: output parent directory must not be a symlink")
        if not dest.is_absolute():
            anchored = Path.cwd() / dest
            if anchored.is_symlink():
                raise BenchmarkError(f"{role}: output path must not be a symlink")
            for parent in anchored.parents:
                if sys.platform == "darwin" and parent.is_absolute() and str(parent) in ("/var", "/tmp", "/etc"):
                    continue
                if parent.is_symlink():
                    raise BenchmarkError(f"{role}: output parent directory must not be a symlink")
    except BenchmarkError:
        raise
    except OSError:
        raise BenchmarkError(f"{role}: invalid output path") from None


def _atomic_write_utf8(dest: Path, content: str, *, role: str) -> None:
    _assert_not_symlink_output(dest, role)
    try:
        dest.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(
            prefix=".bench_",
            suffix=".tmp",
            dir=str(dest.parent),
        )
    except OSError:
        raise BenchmarkError(f"{role}: unable to stage atomic output file") from None
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(str(tmp_path), str(dest))
    except OSError:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                sys.stderr.write("warning: unable to remove temporary output file\n")
        raise BenchmarkError(f"{role}: unable to write output file") from None
    except BaseException:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                sys.stderr.write("warning: unable to remove temporary output file\n")
        raise


# =============================================================================
# 1. Implant Pose Loader & Comparison (DoD #11)
# =============================================================================


def _resolve_plan_json_path(path: Path, role: str) -> Path:
    if path.is_dir():
        candidates = (
            "nav_plan_RESEARCH_ONLY.json",
            "plan.json",
            "case.json",
            "bsr_plan.json",
        )
        found = [path / name for name in candidates if (path / name).is_file()]
        if found:
            return found[0]
        raise BenchmarkError(f"{role}: export directory contains no recognized plan JSON")
    if not path.exists() or not path.is_file():
        raise BenchmarkError(f"{role}: plan JSON file not found")
    return path


def _normalize_frame_tag(raw_payload: Mapping[str, Any], role: str) -> str:
    present: List[str] = []
    for key in ("coordinate_frame", "coordinate_system", "frame"):
        if key in raw_payload and raw_payload[key] is not None:
            clean_frame = _clean_str(raw_payload[key], f"{role}.{key}", max_len=32).upper()
            if clean_frame in ("CBCT_LPS", "LPS", "DICOM_LPS"):
                present.append("CBCT_LPS")
            elif clean_frame in ("RAS", "SLICER_RAS", "MRML_RAS"):
                present.append("RAS")
            else:
                raise BenchmarkError(f"{role}: unsupported coordinate frame (expected CBCT_LPS or RAS)")
    if not present:
        return "CBCT_LPS"
    if len(set(present)) > 1:
        raise BenchmarkError(f"{role}: conflicting coordinate frame declarations")
    return present[0]


def _check_plan_units(raw_payload: Mapping[str, Any], role: str) -> None:
    present: List[str] = []
    for key in ("units", "unit"):
        if key in raw_payload and raw_payload[key] is not None:
            units_val = raw_payload[key]
            if isinstance(units_val, Mapping):
                len_u = units_val.get("length", "mm")
                clean_u = _clean_str(len_u, f"{role}.{key}.length", max_len=16).lower()
            else:
                clean_u = _clean_str(units_val, f"{role}.{key}", max_len=16).lower()
            if clean_u != "mm":
                raise BenchmarkError(f"{role}: unsupported length unit (expected mm)")
            present.append(clean_u)
    if len(set(present)) > 1:
        raise BenchmarkError(f"{role}: conflicting length unit declarations")


def _convert_point_to_lps(pt: np.ndarray, source_frame: str) -> np.ndarray:
    if source_frame == "RAS":
        return frames.ras_to_lps_points(pt).reshape(3)
    return pt.astype(np.float64, copy=True)


def _normalize_single_site(
    raw_site: Mapping[str, Any],
    *,
    role: str,
    idx: int,
    default_frame: str,
    fallback_fdi: Optional[int] = None,
) -> Dict[str, Any]:
    label = f"{role}.site[{idx}]"
    _reject_dicom_forbidden_keys(raw_site, label)

    # Unwrap K14 site_plan_spec {"fdi": 46, "plan": {...}} if present.
    inner: Mapping[str, Any] = raw_site
    if isinstance(raw_site.get("plan"), Mapping):
        inner = raw_site["plan"]
        _reject_dicom_forbidden_keys(inner, f"{label}.plan")

    _check_plan_units(raw_site, label)
    if inner is not raw_site:
        _check_plan_units(inner, f"{label}.plan")

    frame_keys = ("coordinate_frame", "coordinate_system", "frame")
    raw_has_frame = any(raw_site.get(k) is not None for k in frame_keys)
    inner_has_frame = inner is not raw_site and any(inner.get(k) is not None for k in frame_keys)
    if raw_has_frame and inner_has_frame:
        raw_f = _normalize_frame_tag(raw_site, label)
        inner_f = _normalize_frame_tag(inner, f"{label}.plan")
        if raw_f != inner_f:
            raise BenchmarkError(f"{label}: conflicting coordinate frame between site and plan")
        site_frame = raw_f
    elif inner_has_frame:
        site_frame = _normalize_frame_tag(inner, f"{label}.plan")
    elif raw_has_frame:
        site_frame = _normalize_frame_tag(raw_site, label)
    else:
        site_frame = default_frame

    fdi_candidates: List[int] = []
    if fallback_fdi is not None:
        fdi_candidates.append(_parse_fdi(fallback_fdi, f"{label}.fdi_key"))
    for src_map, src_lbl in ((raw_site, label), (inner, f"{label}.plan")):
        if src_map is raw_site or inner is not raw_site:
            for fk in ("fdi", "site_fdi"):
                if src_map.get(fk) is not None:
                    fdi_candidates.append(_parse_fdi(src_map[fk], f"{src_lbl}.{fk}"))
    if not fdi_candidates:
        raise BenchmarkError(f"{label}: missing FDI site identifier")
    if len(set(fdi_candidates)) > 1:
        raise BenchmarkError(f"{label}: conflicting FDI site identifiers")
    fdi = fdi_candidates[0]

    # Validate optional string metadata fields via ivn.phi_f06_guard (strict zero-PHI).
    for str_key in ("id", "implant_id", "manufacturer", "model", "implant_kind", "catalog_ref", "notes", "comment"):
        for container in (raw_site, inner):
            val = container.get(str_key)
            if val is not None:
                _clean_str(val, f"{label}.{str_key}", max_len=128)

    # Extract entry / platform point and check consistency across any duplicate aliases.
    entry_keys = ("entry_lps", "platform_lps", "entry", "platform", "coronal_lps")
    entry_vecs: List[np.ndarray] = []
    for k in entry_keys:
        if inner.get(k) is not None:
            entry_vecs.append(_vec3_float(inner[k], f"{label}.{k}"))
        if inner is not raw_site and raw_site.get(k) is not None:
            entry_vecs.append(_vec3_float(raw_site[k], f"{label}.{k}"))
    if len(entry_vecs) > 1:
        for other_e in entry_vecs[1:]:
            if float(np.linalg.norm(entry_vecs[0] - other_e)) > 1e-5:
                raise BenchmarkError(f"{label}: conflicting entry_lps / platform_lps coordinates (> 1e-5 mm)")
    entry_raw_vec: Optional[np.ndarray] = entry_vecs[0] if entry_vecs else None

    if (
        inner is not raw_site
        and inner.get("matrix_4x4") is not None
        and raw_site.get("matrix_4x4") is not None
    ):
        try:
            frames.assert_rigid(inner["matrix_4x4"], name=f"{label}.plan.matrix_4x4")
            frames.assert_rigid(raw_site["matrix_4x4"], name=f"{label}.matrix_4x4")
            m_inner = np.asarray(inner["matrix_4x4"], dtype=np.float64)
            m_outer = np.asarray(raw_site["matrix_4x4"], dtype=np.float64)
        except (frames.FrameError, TypeError, ValueError):
            raise BenchmarkError(f"{label}: non-rigid or invalid matrix_4x4") from None
        if float(np.max(np.abs(m_inner - m_outer))) > 1e-6:
            raise BenchmarkError(f"{label}: conflicting matrix_4x4 between site and plan")

    mat_raw = inner.get("matrix_4x4") if inner.get("matrix_4x4") is not None else raw_site.get("matrix_4x4")
    mat_4x4: Optional[np.ndarray] = None
    if mat_raw is not None:
        # Reject bools/strings before passing raw matrix to frames.assert_rigid.
        try:
            frames.assert_rigid(mat_raw, name=f"{label}.matrix_4x4")
            mat_arr = np.asarray(mat_raw, dtype=np.float64)
            mat_4x4 = frames.ras_to_lps_matrix(mat_arr) if site_frame == "RAS" else mat_arr
            frames.assert_rigid(mat_4x4, name=f"{label}.matrix_4x4_lps")
        except (frames.FrameError, TypeError, ValueError):
            raise BenchmarkError(f"{label}: non-rigid or invalid matrix_4x4") from None

    if entry_raw_vec is not None:
        entry_lps = _convert_point_to_lps(entry_raw_vec, site_frame)
        if mat_4x4 is not None:
            if float(np.linalg.norm(mat_4x4[:3, 3] - entry_lps)) > 5e-3:
                raise BenchmarkError(f"{label}: matrix_4x4 translation inconsistent with entry_lps")
    elif mat_4x4 is not None:
        entry_lps = mat_4x4[:3, 3].astype(np.float64, copy=True)
    else:
        raise BenchmarkError(f"{label}: missing entry_lps / platform_lps coordinate")

    apex_vecs: List[np.ndarray] = []
    for k in ("apex_lps", "apex", "apical_lps"):
        if inner.get(k) is not None:
            apex_vecs.append(_vec3_float(inner[k], f"{label}.{k}"))
        if inner is not raw_site and raw_site.get(k) is not None:
            apex_vecs.append(_vec3_float(raw_site[k], f"{label}.{k}"))
    if len(apex_vecs) > 1:
        for other_a in apex_vecs[1:]:
            if float(np.linalg.norm(apex_vecs[0] - other_a)) > 1e-5:
                raise BenchmarkError(f"{label}: conflicting apex_lps / apex coordinates (> 1e-5 mm)")
    apex_raw_vec: Optional[np.ndarray] = apex_vecs[0] if apex_vecs else None

    axis_vecs: List[np.ndarray] = []
    for k in ("axis_lps", "axis", "direction_lps"):
        if inner.get(k) is not None:
            axis_vecs.append(_vec3_float(inner[k], f"{label}.{k}"))
        if inner is not raw_site and raw_site.get(k) is not None:
            axis_vecs.append(_vec3_float(raw_site[k], f"{label}.{k}"))
    if len(axis_vecs) > 1:
        n0 = float(np.linalg.norm(axis_vecs[0]))
        if not math.isfinite(n0) or n0 <= 1e-9:
            raise BenchmarkError(f"{label}: zero-length axis vector")
        u0 = axis_vecs[0] / n0
        for other_ax in axis_vecs[1:]:
            n_o = float(np.linalg.norm(other_ax))
            if not math.isfinite(n_o) or n_o <= 1e-9:
                raise BenchmarkError(f"{label}: zero-length axis vector")
            u_o = other_ax / n_o
            if math.atan2(float(np.linalg.norm(np.cross(u0, u_o))), float(np.dot(u0, u_o))) > 1e-4:
                raise BenchmarkError(f"{label}: conflicting axis_lps / axis vectors")
    axis_raw_vec: Optional[np.ndarray] = axis_vecs[0] if axis_vecs else None

    len_vals: List[float] = []
    if inner.get("length_mm") is not None:
        len_vals.append(_finite_float(inner["length_mm"], f"{label}.length_mm", positive=True))
    if inner is not raw_site and raw_site.get("length_mm") is not None:
        len_vals.append(_finite_float(raw_site["length_mm"], f"{label}.length_mm", positive=True))
    if len(len_vals) > 1 and abs(len_vals[0] - len_vals[1]) > 1e-5:
        raise BenchmarkError(f"{label}: conflicting length_mm between site and plan")
    explicit_length_mm: Optional[float] = len_vals[0] if len_vals else None

    diam_vals: List[float] = []
    if inner.get("diameter_mm") is not None:
        diam_vals.append(_finite_float(inner["diameter_mm"], f"{label}.diameter_mm", positive=True))
    if inner is not raw_site and raw_site.get("diameter_mm") is not None:
        diam_vals.append(_finite_float(raw_site["diameter_mm"], f"{label}.diameter_mm", positive=True))
    if len(diam_vals) > 1 and abs(diam_vals[0] - diam_vals[1]) > 1e-5:
        raise BenchmarkError(f"{label}: conflicting diameter_mm between site and plan")
    diameter_mm: Optional[float] = diam_vals[0] if diam_vals else None

    if apex_raw_vec is not None:
        apex_lps = _convert_point_to_lps(apex_raw_vec, site_frame)
        vec = apex_lps - entry_lps
        geom_len = float(np.linalg.norm(vec))
        if not math.isfinite(geom_len) or geom_len <= 1e-6:
            raise BenchmarkError(f"{label}: degenerate implant (|apex - entry| <= 1e-6 mm)")
        axis_lps = vec / geom_len
        if explicit_length_mm is not None and abs(explicit_length_mm - geom_len) > 5e-3:
            raise BenchmarkError(f"{label}: length_mm inconsistent with |apex - entry|")
        if axis_raw_vec is not None:
            given_ax = _convert_point_to_lps(axis_raw_vec, site_frame)
            ax_norm = float(np.linalg.norm(given_ax))
            if not math.isfinite(ax_norm) or ax_norm <= 1e-9:
                raise BenchmarkError(f"{label}: zero-length axis vector")
            given_unit = given_ax / ax_norm
            ang = math.atan2(
                float(np.linalg.norm(np.cross(axis_lps, given_unit))),
                float(np.dot(axis_lps, given_unit)),
            )
            if ang > 1e-3:
                raise BenchmarkError(f"{label}: axis_lps inconsistent with (apex - entry)")
        if mat_4x4 is not None:
            mat_ax = mat_4x4[:3, 2].astype(np.float64, copy=False)
            mat_ang = math.atan2(
                float(np.linalg.norm(np.cross(axis_lps, mat_ax))),
                float(np.dot(axis_lps, mat_ax)),
            )
            if mat_ang > 1e-3:
                raise BenchmarkError(f"{label}: matrix_4x4 z-axis inconsistent with implant axis")
        length_mm = geom_len
    else:
        if explicit_length_mm is None:
            raise BenchmarkError(f"{label}: length_mm required when apex_lps is omitted")
        if axis_raw_vec is not None:
            given_ax = _convert_point_to_lps(axis_raw_vec, site_frame)
        elif mat_4x4 is not None:
            given_ax = mat_4x4[:3, 2].astype(np.float64, copy=True)
        else:
            raise BenchmarkError(f"{label}: missing apex_lps and axis_lps")
        ax_norm = float(np.linalg.norm(given_ax))
        if not math.isfinite(ax_norm) or ax_norm <= 1e-9:
            raise BenchmarkError(f"{label}: zero-length axis vector")
        axis_lps = given_ax / ax_norm
        if axis_raw_vec is not None and mat_4x4 is not None:
            mat_ax = mat_4x4[:3, 2].astype(np.float64, copy=False)
            mat_ang = math.atan2(
                float(np.linalg.norm(np.cross(axis_lps, mat_ax))),
                float(np.dot(axis_lps, mat_ax)),
            )
            if mat_ang > 1e-3:
                raise BenchmarkError(f"{label}: matrix_4x4 z-axis inconsistent with axis_lps")
        length_mm = explicit_length_mm
        apex_lps = entry_lps + length_mm * axis_lps

    # Optional sleeve hint for mesh bore comparison.
    sleeve_info: Optional[Dict[str, Any]] = None
    if inner is not raw_site and inner.get("sleeve") is not None and raw_site.get("sleeve") is not None:
        raise BenchmarkError(f"{label}: duplicate sleeve specification in both site and plan")
    raw_sleeve = inner.get("sleeve") if inner.get("sleeve") is not None else raw_site.get("sleeve")
    if isinstance(raw_sleeve, Mapping):
        d_vals: List[float] = []
        for dk in ("inner_diameter_mm", "bore_diameter_mm"):
            if raw_sleeve.get(dk) is not None:
                d_vals.append(_finite_float(raw_sleeve[dk], f"{label}.sleeve.{dk}", positive=True))
        if len(d_vals) > 1 and abs(d_vals[0] - d_vals[1]) > 1e-5:
            raise BenchmarkError(f"{label}: conflicting sleeve inner_diameter_mm / bore_diameter_mm")
        r_vals: List[float] = []
        for rk in ("inner_radius_mm", "bore_radius_mm"):
            if raw_sleeve.get(rk) is not None:
                r_vals.append(_finite_float(raw_sleeve[rk], f"{label}.sleeve.{rk}", positive=True))
        if len(r_vals) > 1 and abs(r_vals[0] - r_vals[1]) > 1e-5:
            raise BenchmarkError(f"{label}: conflicting sleeve inner_radius_mm / bore_radius_mm")
        height_s = raw_sleeve.get("height_mm", 5.0)
        offset_s = raw_sleeve.get("offset_from_platform_mm", 0.0)
        center_vecs: List[np.ndarray] = []
        for ck in ("center_lps", "center"):
            if raw_sleeve.get(ck) is not None:
                center_vecs.append(_vec3_float(raw_sleeve[ck], f"{label}.sleeve.{ck}"))
        if len(center_vecs) > 1 and float(np.linalg.norm(center_vecs[0] - center_vecs[1])) > 1e-5:
            raise BenchmarkError(f"{label}: conflicting sleeve center_lps / center")
        center_s = center_vecs[0] if center_vecs else None
        if r_vals and d_vals:
            nom_r = r_vals[0]
            nom_r_from_d = 0.5 * d_vals[0]
            if abs(nom_r - nom_r_from_d) > 1e-5:
                raise BenchmarkError(f"{label}: sleeve inner_radius_mm conflicts with inner_diameter_mm")
        elif r_vals:
            nom_r = r_vals[0]
        elif d_vals:
            nom_r = 0.5 * d_vals[0]
        else:
            nom_r = None
        if nom_r is not None:
            h_mm = _finite_float(height_s, f"{label}.sleeve.height_mm", positive=True)
            if center_s is not None:
                c_lps = _convert_point_to_lps(center_s, site_frame)
            else:
                off_mm = _finite_float(offset_s, f"{label}.sleeve.offset_from_platform_mm")
                c_lps = entry_lps - off_mm * axis_lps
            sleeve_info = {
                "fdi": fdi,
                "center_lps": [float(x) for x in c_lps],
                "axis_lps": [float(x) for x in axis_lps],
                "nominal_radius_mm": float(nom_r),
                "height_mm": float(h_mm),
            }

    return {
        "fdi": fdi,
        "source_frame": site_frame,
        "converted_from_ras": bool(site_frame == "RAS"),
        "entry_lps": entry_lps,
        "apex_lps": apex_lps,
        "axis_lps": axis_lps,
        "diameter_mm": diameter_mm,
        "length_mm": float(length_mm),
        "sleeve": sleeve_info,
    }


def load_implant_plan(
    source: Union[str, os.PathLike[str], Mapping[str, Any], Sequence[Mapping[str, Any]]],
    *,
    role: str = "plan",
) -> Dict[str, Any]:
    """Load and validate an implant plan from a JSON path, export directory, dict, or site list."""
    safe_role = _clean_pseudo_id(role, "role")
    artifact: Optional[Dict[str, Any]] = None

    if isinstance(source, (str, os.PathLike)):
        resolved = _resolve_plan_json_path(Path(source), safe_role)
        artifact = _file_artifact_digest(resolved, safe_role)
        try:
            plan_text = resolved.read_text(encoding="utf-8").lstrip("\ufeff")
        except (OSError, UnicodeDecodeError):
            raise BenchmarkError(f"{safe_role}: invalid or unreadable JSON plan") from None
        raw_data = _strict_json_loads(plan_text, safe_role)
    elif isinstance(source, Mapping):
        raw_data = dict(source)
    elif isinstance(source, _AbcSequence) and not isinstance(source, (bytes, bytearray)):
        raw_data = {"implants": list(source)}
    else:
        raise BenchmarkError(f"{safe_role}: unsupported plan input type")

    if isinstance(raw_data, list):
        raw_payload: Dict[str, Any] = {"implants": raw_data}
    elif isinstance(raw_data, Mapping):
        raw_payload = dict(raw_data)
    else:
        raise BenchmarkError(f"{safe_role}: plan JSON root must be an object or array")

    _reject_dicom_forbidden_keys(raw_payload, safe_role)
    for meta_str_key in ("case_id", "plan_id", "dataset_id", "label", "notes", "comment"):
        val = raw_payload.get(meta_str_key)
        if val is not None:
            _clean_str(val, f"{safe_role}.{meta_str_key}", max_len=128)

    _check_plan_units(raw_payload, safe_role)
    default_frame = _normalize_frame_tag(raw_payload, safe_role)

    raw_sites: List[Tuple[Mapping[str, Any], Optional[int]]] = []
    if isinstance(raw_payload.get("implants"), list):
        for item in raw_payload["implants"]:
            if not isinstance(item, Mapping):
                raise BenchmarkError(f"{safe_role}: each entry in 'implants' must be an object")
            raw_sites.append((item, None))
    elif isinstance(raw_payload.get("implant_sites"), list) and len(raw_payload["implant_sites"]) > 0:
        for item in raw_payload["implant_sites"]:
            if not isinstance(item, Mapping):
                raise BenchmarkError(f"{safe_role}: each entry in 'implant_sites' must be an object")
            raw_sites.append((item, None))
    elif isinstance(raw_payload.get("sites"), Mapping):
        for fdi_key, item in raw_payload["sites"].items():
            if not isinstance(item, Mapping):
                raise BenchmarkError(f"{safe_role}: each entry in 'sites' map must be an object")
            parsed_key = _parse_fdi(fdi_key, f"{safe_role}.sites_key")
            raw_sites.append((item, parsed_key))
    elif isinstance(raw_payload.get("implant"), Mapping):
        top_fdi = raw_payload.get("site_fdi", raw_payload.get("fdi"))
        fb_fdi = _parse_fdi(top_fdi, f"{safe_role}.site_fdi") if top_fdi is not None else None
        raw_sites.append((raw_payload["implant"], fb_fdi))
    elif "fdi" in raw_payload or "site_fdi" in raw_payload:
        raw_sites.append((raw_payload, None))
    else:
        raise BenchmarkError(f"{safe_role}: no implant sites found in plan")

    if len(raw_sites) == 0:
        raise BenchmarkError(f"{safe_role}: plan contains zero implant sites")

    sites_by_fdi: Dict[int, Dict[str, Any]] = {}
    for idx, (site_obj, fb_fdi) in enumerate(raw_sites):
        norm = _normalize_single_site(
            site_obj,
            role=safe_role,
            idx=idx,
            default_frame=default_frame,
            fallback_fdi=fb_fdi,
        )
        fdi = norm["fdi"]
        if fdi in sites_by_fdi:
            raise BenchmarkError(f"{safe_role}: duplicate FDI site {fdi} in plan")
        sites_by_fdi[fdi] = norm

    return {
        "role": safe_role,
        "source_frame": default_frame,
        "sites_by_fdi": sites_by_fdi,
        "artifact": artifact,
    }


def compare_implant_poses(
    dibix_plan: Union[str, os.PathLike[str], Mapping[str, Any], Sequence[Mapping[str, Any]]],
    bsr_plan: Union[str, os.PathLike[str], Mapping[str, Any], Sequence[Mapping[str, Any]]],
    *,
    dimension_tol_mm: float = DEFAULT_DIM_MATCH_TOL_MM,
) -> Dict[str, Any]:
    """Compare DIBIX Implant vs Blue Sky Plan 3D implant poses per matched FDI site in ``CBCT_LPS``."""
    dim_tol = _finite_float(dimension_tol_mm, "dimension_tol_mm", non_negative=True)
    dibix_loaded = (
        dibix_plan
        if isinstance(dibix_plan, Mapping) and "sites_by_fdi" in dibix_plan
        else load_implant_plan(dibix_plan, role="dibix_plan")
    )
    bsr_loaded = (
        bsr_plan
        if isinstance(bsr_plan, Mapping) and "sites_by_fdi" in bsr_plan
        else load_implant_plan(bsr_plan, role="bsr_plan")
    )

    dibix_sites: Dict[int, Dict[str, Any]] = dibix_loaded["sites_by_fdi"]
    bsr_sites: Dict[int, Dict[str, Any]] = bsr_loaded["sites_by_fdi"]

    dibix_fdis = sorted(dibix_sites.keys())
    bsr_fdis = sorted(bsr_sites.keys())
    matched_fdis = sorted(set(dibix_fdis) & set(bsr_fdis))
    unmatched_dibix = sorted(set(dibix_fdis) - set(bsr_fdis))
    unmatched_bsr = sorted(set(bsr_fdis) - set(dibix_fdis))

    per_site: List[Dict[str, Any]] = []
    for fdi in matched_fdis:
        d_site = dibix_sites[fdi]
        b_site = bsr_sites[fdi]

        d_entry = _vec3_float(d_site["entry_lps"], f"dibix_plan.site[{fdi}].entry_lps")
        b_entry = _vec3_float(b_site["entry_lps"], f"bsr_plan.site[{fdi}].entry_lps")
        d_apex = _vec3_float(d_site["apex_lps"], f"dibix_plan.site[{fdi}].apex_lps")
        b_apex = _vec3_float(b_site["apex_lps"], f"bsr_plan.site[{fdi}].apex_lps")
        d_axis_raw = _vec3_float(d_site["axis_lps"], f"dibix_plan.site[{fdi}].axis_lps")
        b_axis_raw = _vec3_float(b_site["axis_lps"], f"bsr_plan.site[{fdi}].axis_lps")
        d_ax_norm = float(np.linalg.norm(d_axis_raw))
        b_ax_norm = float(np.linalg.norm(b_axis_raw))
        if abs(d_ax_norm - 1.0) > 1e-6 or abs(b_ax_norm - 1.0) > 1e-6:
            raise BenchmarkError(f"compare_implant_poses: non-unit axis_lps at FDI {fdi}")
        d_axis = d_axis_raw / d_ax_norm
        b_axis = b_axis_raw / b_ax_norm

        delta_entry_vec = d_entry - b_entry
        entry_dev_mm = float(np.linalg.norm(delta_entry_vec))
        depth_delta_mm = float(np.dot(delta_entry_vec, b_axis))
        lateral_vec = delta_entry_vec - depth_delta_mm * b_axis
        entry_lateral_mm = float(np.linalg.norm(lateral_vec))

        apex_dev_mm = float(np.linalg.norm(d_apex - b_apex))

        cross_norm = float(np.linalg.norm(np.cross(d_axis, b_axis)))
        dot_val = float(np.dot(d_axis, b_axis))
        angular_dev_deg = math.degrees(math.atan2(cross_norm, dot_val))

        d_diam = d_site["diameter_mm"]
        b_diam = b_site["diameter_mm"]
        if d_diam is not None and b_diam is not None:
            diam_delta: Optional[float] = float(d_diam - b_diam)
            diam_match: Optional[bool] = bool(abs(diam_delta) <= dim_tol)
        else:
            diam_delta = None
            diam_match = None

        d_len = float(d_site["length_mm"])
        b_len = float(b_site["length_mm"])
        len_delta = float(d_len - b_len)
        len_match = bool(abs(len_delta) <= dim_tol)

        per_site.append(
            {
                "fdi": int(fdi),
                "entry_deviation_mm": entry_dev_mm,
                "entry_lateral_deviation_mm": entry_lateral_mm,
                "apex_deviation_mm": apex_dev_mm,
                "angular_deviation_deg": angular_dev_deg,
                "depth_delta_mm": depth_delta_mm,
                "abs_depth_delta_mm": abs(depth_delta_mm),
                "dibix_diameter_mm": d_diam,
                "bsr_diameter_mm": b_diam,
                "diameter_delta_mm": diam_delta,
                "diameter_match": diam_match,
                "dibix_length_mm": d_len,
                "bsr_length_mm": b_len,
                "length_delta_mm": len_delta,
                "length_match": len_match,
                "dibix_converted_from_ras": bool(d_site["converted_from_ras"]),
                "bsr_converted_from_ras": bool(b_site["converted_from_ras"]),
            }
        )

    if len(per_site) > 0:
        entry_vals = [s["entry_deviation_mm"] for s in per_site]
        apex_vals = [s["apex_deviation_mm"] for s in per_site]
        ang_vals = [s["angular_deviation_deg"] for s in per_site]
        abs_depth_vals = [s["abs_depth_delta_mm"] for s in per_site]
        known_diam_matches = [s["diameter_match"] for s in per_site if s["diameter_match"] is not None]
        if len(known_diam_matches) == len(per_site):
            all_dims_matched: Optional[bool] = bool(
                all(known_diam_matches) and all(s["length_match"] for s in per_site)
            )
        elif any(m is False for m in known_diam_matches) or any(not s["length_match"] for s in per_site):
            all_dims_matched = False
        else:
            all_dims_matched = None
        summary: Dict[str, Any] = {
            "max_entry_deviation_mm": float(max(entry_vals)),
            "mean_entry_deviation_mm": float(math.fsum(entry_vals) / len(entry_vals)),
            "max_apex_deviation_mm": float(max(apex_vals)),
            "mean_apex_deviation_mm": float(math.fsum(apex_vals) / len(apex_vals)),
            "max_angular_deviation_deg": float(max(ang_vals)),
            "mean_angular_deviation_deg": float(math.fsum(ang_vals) / len(ang_vals)),
            "max_abs_depth_delta_mm": float(max(abs_depth_vals)),
            "all_dimensions_matched": all_dims_matched,
        }
    else:
        # Fail closed: never substitute 0.0 when zero FDI sites match.
        summary = {
            "max_entry_deviation_mm": None,
            "mean_entry_deviation_mm": None,
            "max_apex_deviation_mm": None,
            "mean_apex_deviation_mm": None,
            "max_angular_deviation_deg": None,
            "mean_angular_deviation_deg": None,
            "max_abs_depth_delta_mm": None,
            "all_dimensions_matched": None,
        }

    return {
        "coordinate_frame": "CBCT_LPS",
        "units": "mm",
        "dimension_match_tolerance_mm": dim_tol,
        "matched_fdi_sites": matched_fdis,
        "unmatched_dibix_fdi_sites": unmatched_dibix,
        "unmatched_bsr_fdi_sites": unmatched_bsr,
        "all_sites_matched": bool(
            len(matched_fdis) > 0 and len(unmatched_dibix) == 0 and len(unmatched_bsr) == 0
        ),
        "n_matched_sites": len(matched_fdis),
        "sites": per_site,
        "summary": summary,
    }


# =============================================================================
# 2. Surgical Guide STL Geometry & Optional Sleeve-Bore Comparison (DoD #11)
# =============================================================================


def _validate_mesh_arrays(
    raw_v: object,
    raw_f: object,
    safe_role: str,
) -> Tuple[np.ndarray, np.ndarray]:
    """Validate mesh vertex/face arrays strictly without coercing bools, strings, or floats."""
    if not isinstance(raw_v, np.ndarray) or not isinstance(raw_f, np.ndarray):
        raise BenchmarkError(f"{safe_role}: vertices and faces must be numpy ndarrays")
    if raw_v.dtype == bool or raw_v.dtype.kind not in "fiu":
        raise BenchmarkError(f"{safe_role}: vertices must have real numeric dtype (no bool/string/object)")
    if raw_f.dtype == bool or raw_f.dtype.kind not in "iu":
        raise BenchmarkError(f"{safe_role}: faces must have integer dtype (no bool/float/object)")
    if raw_v.ndim != 2 or raw_v.shape[1] != 3 or len(raw_v) < 3:
        raise BenchmarkError(f"{safe_role}: invalid vertex array shape")
    if raw_f.ndim != 2 or raw_f.shape[1] != 3 or len(raw_f) < 1:
        raise BenchmarkError(f"{safe_role}: invalid face array shape")
    if int(raw_f.min()) < 0 or int(raw_f.max()) >= len(raw_v):
        raise BenchmarkError(f"{safe_role}: face vertex index out of bounds")
    v = np.ascontiguousarray(raw_v, dtype=np.float64)
    if not bool(np.all(np.isfinite(v))) or float(np.max(np.abs(v))) > 1e100:
        raise BenchmarkError(f"{safe_role}: vertices contain non-finite or out-of-range coordinates")
    f = np.ascontiguousarray(raw_f, dtype=np.int64)
    return v, f


def read_stl_mesh(
    source: Union[str, os.PathLike[str], Tuple[np.ndarray, np.ndarray]],
    *,
    role: str = "guide_stl",
) -> Tuple[np.ndarray, np.ndarray, Optional[Dict[str, Any]]]:
    """Load an ASCII or binary STL mesh via ``ivn.mesh_io`` without echoing host paths."""
    safe_role = _clean_pseudo_id(role, "role")
    if (
        isinstance(source, tuple)
        and len(source) == 2
        and isinstance(source[0], np.ndarray)
        and isinstance(source[1], np.ndarray)
    ):
        v, f = _validate_mesh_arrays(source[0], source[1], safe_role)
        return v, f, None

    if not isinstance(source, (str, os.PathLike)):
        raise BenchmarkError(f"{safe_role}: expected STL file path or (vertices, faces) tuple")

    path = Path(source)
    if path.is_dir():
        stl_candidate = path / "guide.stl"
        if stl_candidate.is_file():
            path = stl_candidate
        else:
            stl_files = sorted(
                p for p in path.iterdir() if p.is_file() and p.suffix.lower() == ".stl"
            )
            if len(stl_files) == 1:
                path = stl_files[0]
            else:
                raise BenchmarkError(
                    f"{safe_role}: directory must contain guide.stl or a single unambiguous .stl file"
                )

    if path.suffix.lower() != ".stl":
        raise BenchmarkError(f"{safe_role}: expected .stl mesh extension")

    artifact = _file_artifact_digest(path, safe_role)
    stl_loader = getattr(mesh_io, "read_stl", mesh_io.load_mesh)
    try:
        v_loaded, f_loaded = stl_loader(path)
    except (mesh_io.MeshIOError, MeshError, OSError, ValueError):
        raise BenchmarkError(f"{safe_role}: failed to load valid STL mesh") from None
    v, f = _validate_mesh_arrays(v_loaded, f_loaded, safe_role)
    return v, f, artifact


def _barycentric_templates(k: int) -> Tuple[np.ndarray, np.ndarray]:
    """Return ``(centroid_bary[k^2, 3], grid_bary[(k+1)(k+2)//2, 3])`` for subdivision ``k >= 1``."""
    if k <= 1:
        c_bary = np.array([[1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]], dtype=np.float64)
        g_bary = np.array(
            [
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        return c_bary, g_bary

    inv_k = 1.0 / float(k)
    c_rows: List[Tuple[float, float, float]] = []
    for i in range(k):
        j_max = k - i
        js = np.arange(j_max, dtype=np.float64)
        a_up = np.full(j_max, (i + 1.0 / 3.0) * inv_k, dtype=np.float64)
        b_up = (js + 1.0 / 3.0) * inv_k
        g_up = 1.0 - a_up - b_up
        for m in range(j_max):
            c_rows.append((float(g_up[m]), float(a_up[m]), float(b_up[m])))
        if j_max > 1:
            js_inv = np.arange(j_max - 1, dtype=np.float64)
            a_dn = np.full(j_max - 1, (i + 2.0 / 3.0) * inv_k, dtype=np.float64)
            b_dn = (js_inv + 2.0 / 3.0) * inv_k
            g_dn = 1.0 - a_dn - b_dn
            for m in range(j_max - 1):
                c_rows.append((float(g_dn[m]), float(a_dn[m]), float(b_dn[m])))

    g_rows: List[Tuple[float, float, float]] = []
    for i in range(k + 1):
        for j in range(k + 1 - i):
            a_val = i * inv_k
            b_val = j * inv_k
            g_rows.append((1.0 - a_val - b_val, a_val, b_val))

    return np.asarray(c_rows, dtype=np.float64), np.asarray(g_rows, dtype=np.float64)


def _point_to_triangle_dist(
    pts: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
) -> np.ndarray:
    """Exact vectorized 3D Euclidean distance from ``pts[N, 3]`` to triangles ``(a, b, c)[N, 3]``."""
    ab = b - a
    ac = c - a
    ap = pts - a

    d1 = np.einsum("ij,ij->i", ab, ap)
    d2 = np.einsum("ij,ij->i", ac, ap)

    bp = pts - b
    d3 = np.einsum("ij,ij->i", ab, bp)
    d4 = np.einsum("ij,ij->i", ac, bp)

    cp = pts - c
    d5 = np.einsum("ij,ij->i", ab, cp)
    d6 = np.einsum("ij,ij->i", ac, cp)

    vc = d1 * d4 - d3 * d2
    vb = d5 * d2 - d1 * d6
    va = d3 * d6 - d5 * d4

    denom = np.maximum(va + vb + vc, 1e-30)
    v_face = vb / denom
    w_face = vc / denom
    closest = a + ab * v_face[:, None] + ac * w_face[:, None]

    mask_bc = (va <= 0.0) & ((d4 - d3) >= 0.0) & ((d5 - d6) >= 0.0)
    w_bc = (d4 - d3) / np.maximum((d4 - d3) + (d5 - d6), 1e-30)
    closest = np.where(mask_bc[:, None], b + (c - b) * w_bc[:, None], closest)

    mask_ac = (vb <= 0.0) & (d2 >= 0.0) & (d6 <= 0.0)
    w_ac = d2 / np.maximum(d2 - d6, 1e-30)
    closest = np.where(mask_ac[:, None], a + ac * w_ac[:, None], closest)

    mask_c = (d6 >= 0.0) & (d5 <= d6)
    closest = np.where(mask_c[:, None], c, closest)

    mask_ab = (vc <= 0.0) & (d1 >= 0.0) & (d3 <= 0.0)
    v_ab = d1 / np.maximum(d1 - d3, 1e-30)
    closest = np.where(mask_ab[:, None], a + ab * v_ab[:, None], closest)

    mask_b = (d3 >= 0.0) & (d4 <= d3)
    closest = np.where(mask_b[:, None], b, closest)

    mask_a = (d1 <= 0.0) & (d2 <= 0.0)
    closest = np.where(mask_a[:, None], a, closest)

    return np.linalg.norm(pts - closest, axis=1)


def _sample_surface_deterministic(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    target_spacing_mm: float,
    max_subtriangles: int,
    sampling_mode: str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Deterministically sample triangle surface for symmetric ``cKDTree`` queries.

    Returns ``(query_points, area_weights, kdtree_points, kdtree_face_ids, effective_spacing_mm)``.
    """
    if sampling_mode == "vertices_only":
        ref_idx = np.unique(faces)
        ref_v = vertices[ref_idx]
        uniq_v, uniq_pos = np.unique(ref_v, axis=0, return_index=True)
        vert_to_face = np.zeros(len(vertices), dtype=np.int64)
        vert_to_face[faces.ravel()] = np.repeat(np.arange(len(faces), dtype=np.int64), 3)
        weights = np.ones(len(uniq_v), dtype=np.float64)
        return uniq_v, weights, uniq_v, vert_to_face[ref_idx[uniq_pos]], 0.0

    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]

    e01 = np.linalg.norm(v1 - v0, axis=1)
    e12 = np.linalg.norm(v2 - v1, axis=1)
    e20 = np.linalg.norm(v0 - v2, axis=1)
    max_edge = np.maximum(e01, np.maximum(e12, e20))
    areas = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)

    valid = areas > 1e-12
    if not bool(np.any(valid)):
        raise BenchmarkError("guide_stl: mesh has zero non-degenerate surface area")

    valid_face_indices = np.flatnonzero(valid).astype(np.int64)
    v0_v = v0[valid]
    v1_v = v1[valid]
    v2_v = v2[valid]
    max_edge_v = max_edge[valid]
    areas_v = areas[valid]

    est_k = np.maximum(1.0, np.ceil(max_edge_v / target_spacing_mm))
    est_subtris = float(np.sum(est_k * est_k))
    if est_subtris > float(max_subtriangles) and est_subtris > float(len(areas_v)):
        scale = math.sqrt(est_subtris / float(max_subtriangles))
        eff_spacing = float(target_spacing_mm * scale)
    else:
        eff_spacing = float(target_spacing_mm)

    k_per_tri = np.clip(np.ceil(max_edge_v / eff_spacing).astype(np.int64), 1, 256)

    query_chunks: List[np.ndarray] = []
    weight_chunks: List[np.ndarray] = []
    tree_chunks: List[np.ndarray] = []
    tree_fids: List[np.ndarray] = []

    for k_val in np.unique(k_per_tri):
        k_int = int(k_val)
        mask = k_per_tri == k_int
        c_bary, g_bary = _barycentric_templates(k_int)

        t_fids = valid_face_indices[mask]
        t_v0 = v0_v[mask]
        t_v1 = v1_v[mask]
        t_v2 = v2_v[mask]
        t_areas = areas_v[mask]

        c_pts = (
            t_v0[:, None, :] * c_bary[None, :, 0:1]
            + t_v1[:, None, :] * c_bary[None, :, 1:2]
            + t_v2[:, None, :] * c_bary[None, :, 2:3]
        ).reshape(-1, 3)
        c_weights = np.repeat(t_areas / float(k_int * k_int), k_int * k_int)
        c_fids = np.repeat(t_fids, len(c_bary))

        query_chunks.append(c_pts)
        weight_chunks.append(c_weights)
        tree_chunks.append(c_pts)
        tree_fids.append(c_fids)

        g_pts = (
            t_v0[:, None, :] * g_bary[None, :, 0:1]
            + t_v1[:, None, :] * g_bary[None, :, 1:2]
            + t_v2[:, None, :] * g_bary[None, :, 2:3]
        ).reshape(-1, 3)
        g_fids = np.repeat(t_fids, len(g_bary))
        tree_chunks.append(g_pts)
        tree_fids.append(g_fids)

    query_pts = np.vstack(query_chunks)
    area_weights = np.concatenate(weight_chunks)
    tree_pts = np.vstack(tree_chunks)
    tree_face_ids = np.concatenate(tree_fids)
    return query_pts, area_weights, tree_pts, tree_face_ids, eff_spacing


def _build_scale_bucket_trees(
    tree_pts: np.ndarray,
    tree_face_ids: np.ndarray,
    target_vertices: np.ndarray,
    target_faces: np.ndarray,
    *,
    sampling_mode: str,
) -> List[Tuple[cKDTree, np.ndarray, float]]:
    """Build multi-scale ``cKDTree`` buckets so dense tiny triangles cannot hide large nearby faces.

    Returns list of ``(tree, face_ids, max_subtri_edge_mm)`` covering all sampled faces.
    """
    full_tree = cKDTree(tree_pts)
    if sampling_mode == "vertices_only" or len(tree_pts) == 0:
        return [(full_tree, tree_face_ids, 0.0)]

    # Compute true subtriangle edge scale per face sample using face edge length and sample multiplicity.
    v0 = target_vertices[target_faces[:, 0]]
    v1 = target_vertices[target_faces[:, 1]]
    v2 = target_vertices[target_faces[:, 2]]
    face_max_edge = np.maximum(
        np.linalg.norm(v1 - v0, axis=1),
        np.maximum(np.linalg.norm(v2 - v1, axis=1), np.linalg.norm(v0 - v2, axis=1)),
    )
    sample_edge = face_max_edge[tree_face_ids]
    h_max = float(np.max(sample_edge))
    h_min = float(np.min(sample_edge))
    if h_max <= 0.0 or h_min >= 0.25 * h_max:
        return [(full_tree, tree_face_ids, h_max)]

    # Logarithmic factor-of-4 scale bands prevent a single distant giant sliver from shifting
    # the lower bucket threshold and hiding medium faces behind dense tiny triangles.
    safe_min = max(h_min, 1e-12)
    n_bands = min(16, max(2, int(math.ceil(math.log(h_max / safe_min) / math.log(4.0)))))
    edges = np.geomspace(safe_min, h_max * (1.0 + 1e-12), n_bands + 1)

    buckets: List[Tuple[cKDTree, np.ndarray, float]] = [(full_tree, tree_face_ids, h_max)]
    for b_idx in range(1, n_bands):
        lo = float(edges[b_idx])
        hi = float(edges[b_idx + 1])
        mask = (sample_edge >= lo) & (sample_edge < hi)
        if bool(np.any(mask)):
            buckets.append((cKDTree(tree_pts[mask]), tree_face_ids[mask], float(np.max(sample_edge[mask]))))
    return buckets


def _query_nearest_surface_dist(
    query_pts: np.ndarray,
    target_tree: Union[cKDTree, Sequence[Tuple[cKDTree, np.ndarray, float]]],
    target_tree_face_ids: np.ndarray,
    target_vertices: np.ndarray,
    target_faces: np.ndarray,
    *,
    sampling_mode: str,
) -> np.ndarray:
    """Query nearest surface distance in mm via multi-scale ``cKDTree`` + exact triangle projection."""
    if isinstance(target_tree, cKDTree):
        trees: List[Tuple[cKDTree, np.ndarray, float]] = [(target_tree, target_tree_face_ids, 0.0)]
    else:
        trees = list(target_tree)

    if sampling_mode == "vertices_only":
        dists_v, _ = trees[0][0].query(query_pts)
        out_v = np.asarray(dists_v, dtype=np.float64)
        if not bool(np.all(np.isfinite(out_v))):
            raise BenchmarkError("guide_stl: non-finite surface distance encountered")
        return out_v

    best: Optional[np.ndarray] = None
    for b_idx, (tree_obj, fids_map, _b_edge) in enumerate(trees):
        k_neighbors = min(8 if b_idx > 0 else 16, int(tree_obj.n))
        kd_dists, kd_idx = tree_obj.query(query_pts, k=k_neighbors)
        kd_dists_arr = np.asarray(kd_dists, dtype=np.float64)
        kd_idx_arr = np.asarray(kd_idx, dtype=np.int64)
        if kd_dists_arr.ndim == 1:
            kd_dists_arr = kd_dists_arr[:, None]
            kd_idx_arr = kd_idx_arr[:, None]

        cand_best = kd_dists_arr[:, 0].copy()
        if best is None:
            best = cand_best
        else:
            best = np.minimum(best, cand_best)
        nonzero = best > 1e-13
        if not bool(np.any(nonzero)):
            return np.zeros(len(query_pts), dtype=np.float64)

        pts_nz = query_pts[nonzero]
        idx_nz = kd_idx_arr[nonzero]
        best_nz = best[nonzero]

        for col in range(idx_nz.shape[1]):
            fids = fids_map[idx_nz[:, col]]
            tri = target_faces[fids]
            tri_d = _point_to_triangle_dist(
                pts_nz,
                target_vertices[tri[:, 0]],
                target_vertices[tri[:, 1]],
                target_vertices[tri[:, 2]],
            )
            best_nz = np.minimum(best_nz, tri_d)
        best[nonzero] = best_nz

    assert best is not None
    if not bool(np.all(np.isfinite(best))):
        raise BenchmarkError("guide_stl: non-finite surface distance encountered")
    return best


def _weighted_quantiles(values: np.ndarray, weights: np.ndarray, qs: Sequence[float]) -> List[float]:
    order = np.argsort(values, kind="mergesort")
    v_sorted = values[order]
    w_sorted = weights[order]
    cum_w = np.cumsum(w_sorted)
    total_w = float(cum_w[-1])
    if total_w <= 0.0:
        raise BenchmarkError("guide_stl: non-positive surface weight sum")
    out: List[float] = []
    for q in qs:
        target = float(q) * total_w
        idx = int(np.searchsorted(cum_w, target, side="left"))
        idx = max(0, min(idx, len(v_sorted) - 1))
        out.append(float(v_sorted[idx]))
    return out


def _directional_stats(
    query_dists: np.ndarray,
    weights: np.ndarray,
    vertex_dists: np.ndarray,
) -> Dict[str, float]:
    if (
        len(query_dists) == 0
        or len(vertex_dists) == 0
        or not bool(np.all(np.isfinite(query_dists)))
        or not bool(np.all(np.isfinite(vertex_dists)))
        or not bool(np.all(np.isfinite(weights)))
    ):
        raise BenchmarkError("guide_stl: non-finite or empty surface distance statistics")
    total_w = float(np.sum(weights))
    if not math.isfinite(total_w) or total_w <= 0.0:
        raise BenchmarkError("guide_stl: non-positive or non-finite surface weight sum")
    with np.errstate(over="ignore", invalid="ignore"):
        sq = query_dists * query_dists
        mean_mm = float(np.sum(weights * query_dists) / total_w)
        rms_sq = float(np.sum(weights * sq) / total_w)
    if not (math.isfinite(mean_mm) and math.isfinite(rms_sq) and rms_sq >= 0.0):
        raise BenchmarkError("guide_stl: surface distance summary overflow")
    rms_mm = float(math.sqrt(rms_sq))
    p95_mm, p99_mm = _weighted_quantiles(query_dists, weights, (0.95, 0.99))
    max_mm = float(max(float(np.max(query_dists)), float(np.max(vertex_dists))))
    if not all(math.isfinite(x) for x in (mean_mm, rms_mm, p95_mm, p99_mm, max_mm)):
        raise BenchmarkError("guide_stl: non-finite surface distance metric")
    return {
        "mean_mm": mean_mm,
        "rms_mm": rms_mm,
        "p95_mm": p95_mm,
        "p99_mm": p99_mm,
        "max_mm": max_mm,
    }


def _clean_qc_summary(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    check_self_intersections: bool,
    role: str = "guide_stl",
) -> Dict[str, Any]:
    try:
        raw_qc = summarize_mesh_qc(vertices, faces, check_self_intersections=check_self_intersections)
    except (MeshError, ValueError, TypeError):
        raise BenchmarkError(f"{role}: mesh QC validation failed") from None
    return {
        "n_vertices": int(raw_qc["n_vertices"]),
        "n_faces": int(raw_qc["n_faces"]),
        "is_watertight": bool(raw_qc["is_watertight"]),
        "is_closed_manifold": bool(raw_qc["is_closed_manifold"]),
        "is_oriented": bool(raw_qc["is_oriented"]),
        "positive_signed_volume": raw_qc["positive_signed_volume"],
        "orientation_status": str(raw_qc["orientation_status"]),
        "degenerate_faces": int(raw_qc["degenerate_faces"]),
        "non_manifold_edges": int(raw_qc["non_manifold_edges"]),
        "non_manifold_vertices": int(raw_qc["non_manifold_vertices"]),
        "n_boundary_edges": int(raw_qc["n_boundary_edges"]),
        "n_components": int(raw_qc["n_components"]),
        "euler_characteristic": int(raw_qc["euler_characteristic"]),
        "genus": raw_qc["genus"],
        "surface_area_mm2": float(raw_qc["surface_area_mm2"]),
        "signed_volume_mm3": raw_qc["signed_volume_mm3"],
        "self_intersections": raw_qc["self_intersections"],
        "bbox_mm": {
            "min": [float(x) for x in raw_qc["bbox_mm"]["min"]],
            "max": [float(x) for x in raw_qc["bbox_mm"]["max"]],
            "size": [float(x) for x in raw_qc["bbox_mm"]["size"]],
        },
        "units_mm_status": str(raw_qc["units_mm_status"]),
        "units_verified_mm": bool(raw_qc["units_verified_mm"]),
        "geometry_manifold_ok": bool(raw_qc["geometry_manifold_ok"]),
        "strict_cad_ok": bool(raw_qc["strict_cad_ok"]),
    }


def _orthonormal_plane_basis(axis_unit: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    ref = (
        np.array([1.0, 0.0, 0.0], dtype=np.float64)
        if abs(float(axis_unit[0])) < 0.9
        else np.array([0.0, 1.0, 0.0], dtype=np.float64)
    )
    e1 = np.cross(axis_unit, ref)
    e1 /= float(np.linalg.norm(e1))
    e2 = np.cross(axis_unit, e1)
    e2 /= float(np.linalg.norm(e2))
    return e1, e2


def _extract_bore_cylinder(
    vertices: np.ndarray,
    faces: np.ndarray,
    spec: Mapping[str, Any],
    *,
    require_inward: bool = False,
) -> Optional[Dict[str, Any]]:
    """Estimate cylindrical sleeve-bore axis, center, and inner radius from guide STL faces."""
    for req_k in ("center_lps", "axis_lps", "nominal_radius_mm"):
        if req_k not in spec or spec[req_k] is None:
            raise BenchmarkError(f"sleeve_spec: missing required field '{req_k}'")
    c0 = _vec3_float(spec["center_lps"], "sleeve_spec.center_lps")
    u_raw = _vec3_float(spec["axis_lps"], "sleeve_spec.axis_lps")
    u_norm = float(np.linalg.norm(u_raw))
    if not math.isfinite(u_norm) or u_norm <= 1e-9:
        raise BenchmarkError("sleeve_spec.axis_lps: zero-length vector")
    u0 = u_raw / u_norm

    nom_r = _finite_float(spec["nominal_radius_mm"], "sleeve_spec.nominal_radius_mm", positive=True)
    height_mm = _finite_float(spec.get("height_mm", 5.0), "sleeve_spec.height_mm", positive=True)
    radial_tol = _finite_float(
        spec.get("radial_tolerance_mm", max(0.60, 0.35 * nom_r)),
        "sleeve_spec.radial_tolerance_mm",
        positive=True,
    )

    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]
    cr = np.cross(v1 - v0, v2 - v0)
    cr_norm = np.linalg.norm(cr, axis=1)
    valid = cr_norm > 1e-12
    if not bool(np.any(valid)):
        return None

    fn = cr[valid] / cr_norm[valid, None]
    fa = 0.5 * cr_norm[valid]
    f_v = faces[valid]
    tc = (v0[valid] + v1[valid] + v2[valid]) / 3.0

    rel = tc - c0[None, :]
    axial_s = rel @ u0
    radial_vec = rel - axial_s[:, None] * u0[None, :]
    radial_dist = np.linalg.norm(radial_vec, axis=1)

    safe_r = np.maximum(radial_dist[:, None], 1e-12)
    r_hat = radial_vec / safe_r
    radial_dot = np.einsum("ij,ij->i", fn, r_hat)

    cand = (
        (np.abs(axial_s) <= 0.48 * height_mm)
        & (radial_dist > 1e-4)
        & (np.abs(radial_dist - nom_r) <= radial_tol)
        & (np.abs(fn @ u0) <= 0.30)
        & (np.abs(radial_dot) >= 0.80)
    )
    inward = cand & (radial_dot <= -0.80)
    if int(np.count_nonzero(inward)) >= 6:
        mask = inward
    elif require_inward:
        return None
    else:
        mask = cand
    if int(np.count_nonzero(mask)) < 6:
        return None

    # Check circumferential octant coverage around u0 to ensure a real cylindrical bore.
    e1_0, e2_0 = _orthonormal_plane_basis(u0)
    angles = np.arctan2(rel[mask] @ e2_0, rel[mask] @ e1_0)
    octants = np.unique(np.floor((angles + math.pi) / (0.25 * math.pi)).astype(np.int64) % 8)
    if len(octants) < 5:
        return None

    # Exact cylinder axis = minimum-eigenvalue eigenvector of area-weighted normal scatter matrix.
    fn_b = fn[mask]
    fa_b = fa[mask]
    scatter = (fn_b * fa_b[:, None]).T @ fn_b
    eigvals, eigvecs = np.linalg.eigh(scatter)
    if float(eigvals[2]) <= 1e-12 or float(eigvals[1]) <= 0.05 * float(eigvals[2]):
        return None
    axis_est = eigvecs[:, 0].astype(np.float64, copy=True)
    ax_est_norm = float(np.linalg.norm(axis_est))
    if not math.isfinite(ax_est_norm) or ax_est_norm <= 1e-12:
        return None
    axis_est /= ax_est_norm
    if float(np.dot(axis_est, u0)) < 0.0:
        axis_est = -axis_est

    bore_vert_indices = np.unique(f_v[mask])
    pts = vertices[bore_vert_indices]
    pts_s = (pts - c0[None, :]) @ axis_est
    pts = pts[np.abs(pts_s) <= 0.52 * height_mm + 1e-6]
    if len(pts) < 6:
        return None

    e1, e2 = _orthonormal_plane_basis(axis_est)
    u_coords = (pts - c0[None, :]) @ e1
    v_coords = (pts - c0[None, :]) @ e2

    design = np.column_stack((u_coords, v_coords, np.ones(len(pts), dtype=np.float64)))
    rhs = u_coords * u_coords + v_coords * v_coords
    coeffs, _res, rank, _sv = np.linalg.lstsq(design, rhs, rcond=None)
    if int(rank) < 3:
        return None

    uc = 0.5 * float(coeffs[0])
    vc = 0.5 * float(coeffs[1])
    rad_sq = float(coeffs[2]) + uc * uc + vc * vc
    if not math.isfinite(rad_sq) or rad_sq <= 1e-8:
        return None
    radius_est = math.sqrt(rad_sq)
    radial_errs = np.hypot(u_coords - uc, v_coords - vc) - radius_est
    fit_rms = float(math.sqrt(float(np.mean(radial_errs * radial_errs))))
    if fit_rms > 0.25 * nom_r:
        return None

    center_est = c0 + uc * e1 + vc * e2
    return {
        "axis_lps": axis_est,
        "center_lps": center_est,
        "radius_mm": float(radius_est),
        "diameter_mm": float(2.0 * radius_est),
        "fit_rms_mm": fit_rms,
        "n_bore_faces": int(np.count_nonzero(mask)),
        "n_bore_vertices": int(len(pts)),
    }


def _compare_sleeve_bores(
    dibix_v: np.ndarray,
    dibix_f: np.ndarray,
    bsr_v: np.ndarray,
    bsr_f: np.ndarray,
    sleeve_specs: Sequence[Mapping[str, Any]],
    *,
    dibix_require_inward: bool = False,
    bsr_require_inward: bool = False,
) -> List[Dict[str, Any]]:
    results: List[Dict[str, Any]] = []
    seen_ids: set[str] = set()
    for idx, spec in enumerate(sleeve_specs):
        if not isinstance(spec, Mapping):
            raise BenchmarkError(f"sleeve_specs[{idx}]: expected mapping")
        if "fdi" in spec and spec["fdi"] is not None:
            fdi_val: Optional[int] = _parse_fdi(spec["fdi"], f"sleeve_specs[{idx}].fdi")
            sleeve_id = f"FDI-{fdi_val}"
        else:
            fdi_val = None
            raw_id = spec.get("sleeve_id", f"SLEEVE-{idx + 1}")
            sleeve_id = _clean_pseudo_id(raw_id, f"sleeve_specs[{idx}].sleeve_id")
        if sleeve_id in seen_ids:
            raise BenchmarkError(f"sleeve_specs[{idx}]: duplicate sleeve identifier")
        seen_ids.add(sleeve_id)

        d_cyl = _extract_bore_cylinder(dibix_v, dibix_f, spec, require_inward=dibix_require_inward)
        b_cyl = _extract_bore_cylinder(bsr_v, bsr_f, spec, require_inward=bsr_require_inward)

        if d_cyl is None or b_cyl is None:
            results.append(
                {
                    "sleeve_id": sleeve_id,
                    "fdi": fdi_val,
                    "status": "UNVERIFIABLE",
                    "dibix_radius_mm": None if d_cyl is None else d_cyl["radius_mm"],
                    "bsr_radius_mm": None if b_cyl is None else b_cyl["radius_mm"],
                    "radius_delta_mm": None,
                    "diameter_delta_mm": None,
                    "axis_angle_deg": None,
                    "center_lateral_delta_mm": None,
                    "dibix_fit_rms_mm": None if d_cyl is None else d_cyl["fit_rms_mm"],
                    "bsr_fit_rms_mm": None if b_cyl is None else b_cyl["fit_rms_mm"],
                }
            )
            continue

        d_ax: np.ndarray = d_cyl["axis_lps"]
        b_ax: np.ndarray = b_cyl["axis_lps"]
        # Bore cylinder axis is undirected if flipped, align orientation before angle calculation.
        if float(np.dot(d_ax, b_ax)) < 0.0:
            d_ax = -d_ax
        axis_angle_deg = math.degrees(
            math.atan2(
                float(np.linalg.norm(np.cross(d_ax, b_ax))),
                float(np.dot(d_ax, b_ax)),
            )
        )
        dc = d_cyl["center_lps"] - b_cyl["center_lps"]
        lat_vec = dc - float(np.dot(dc, b_ax)) * b_ax
        lat_mm = float(np.linalg.norm(lat_vec))
        r_delta = float(d_cyl["radius_mm"] - b_cyl["radius_mm"])

        results.append(
            {
                "sleeve_id": sleeve_id,
                "fdi": fdi_val,
                "status": "MEASURED",
                "dibix_radius_mm": float(d_cyl["radius_mm"]),
                "bsr_radius_mm": float(b_cyl["radius_mm"]),
                "radius_delta_mm": r_delta,
                "diameter_delta_mm": float(2.0 * r_delta),
                "axis_angle_deg": float(axis_angle_deg),
                "center_lateral_delta_mm": lat_mm,
                "dibix_fit_rms_mm": float(d_cyl["fit_rms_mm"]),
                "bsr_fit_rms_mm": float(b_cyl["fit_rms_mm"]),
            }
        )
    return results


def compare_guide_meshes(
    dibix_stl: Union[str, os.PathLike[str], Tuple[np.ndarray, np.ndarray]],
    bsr_stl: Union[str, os.PathLike[str], Tuple[np.ndarray, np.ndarray]],
    *,
    sample_spacing_mm: float = DEFAULT_SAMPLE_SPACING_MM,
    max_subtriangles: int = DEFAULT_MAX_SUBTRIANGLES,
    sampling_mode: str = "dense_surface",
    check_self_intersections: bool = True,
    sleeve_specs: Optional[Sequence[Mapping[str, Any]]] = None,
) -> Dict[str, Any]:
    """Compare DIBIX Implant vs Blue Sky Plan surgical guide STL geometry in ``CBCT_LPS`` (mm)."""
    spacing = _finite_float(sample_spacing_mm, "sample_spacing_mm", positive=True)
    if isinstance(max_subtriangles, bool) or not isinstance(max_subtriangles, int) or max_subtriangles < 100:
        raise BenchmarkError("max_subtriangles: must be int >= 100")
    if sampling_mode not in ("dense_surface", "vertices_only"):
        raise BenchmarkError("sampling_mode: expected 'dense_surface' or 'vertices_only'")
    if type(check_self_intersections) is not bool:
        raise BenchmarkError("check_self_intersections: must be bool")

    dibix_v, dibix_f, _dibix_art = read_stl_mesh(dibix_stl, role="dibix_stl")
    bsr_v, bsr_f, _bsr_art = read_stl_mesh(bsr_stl, role="bsr_stl")

    dibix_qc = _clean_qc_summary(
        dibix_v, dibix_f, check_self_intersections=check_self_intersections, role="dibix_stl"
    )
    bsr_qc = _clean_qc_summary(
        bsr_v, bsr_f, check_self_intersections=check_self_intersections, role="bsr_stl"
    )

    q_a, w_a, tree_pts_a, tree_fids_a, eff_a = _sample_surface_deterministic(
        dibix_v,
        dibix_f,
        target_spacing_mm=spacing,
        max_subtriangles=max_subtriangles,
        sampling_mode=sampling_mode,
    )
    q_b, w_b, tree_pts_b, tree_fids_b, eff_b = _sample_surface_deterministic(
        bsr_v,
        bsr_f,
        target_spacing_mm=spacing,
        max_subtriangles=max_subtriangles,
        sampling_mode=sampling_mode,
    )

    trees_a = _build_scale_bucket_trees(
        tree_pts_a, tree_fids_a, dibix_v, dibix_f, sampling_mode=sampling_mode
    )
    trees_b = _build_scale_bucket_trees(
        tree_pts_b, tree_fids_b, bsr_v, bsr_f, sampling_mode=sampling_mode
    )

    dibix_ref_v = np.unique(dibix_v[np.unique(dibix_f)], axis=0)
    bsr_ref_v = np.unique(bsr_v[np.unique(bsr_f)], axis=0)

    d_a2b_arr = _query_nearest_surface_dist(
        q_a,
        trees_b,
        tree_fids_b,
        bsr_v,
        bsr_f,
        sampling_mode=sampling_mode,
    )
    d_va2b_arr = _query_nearest_surface_dist(
        dibix_ref_v,
        trees_b,
        tree_fids_b,
        bsr_v,
        bsr_f,
        sampling_mode=sampling_mode,
    )
    d_b2a_arr = _query_nearest_surface_dist(
        q_b,
        trees_a,
        tree_fids_a,
        dibix_v,
        dibix_f,
        sampling_mode=sampling_mode,
    )
    d_vb2a_arr = _query_nearest_surface_dist(
        bsr_ref_v,
        trees_a,
        tree_fids_a,
        dibix_v,
        dibix_f,
        sampling_mode=sampling_mode,
    )

    stats_a2b = _directional_stats(d_a2b_arr, w_a, d_va2b_arr)
    stats_b2a = _directional_stats(d_b2a_arr, w_b, d_vb2a_arr)

    sym_dists = np.concatenate((d_a2b_arr, d_b2a_arr))
    sym_weights = np.concatenate((w_a, w_b))
    sym_total_w = float(np.sum(sym_weights))
    if not math.isfinite(sym_total_w) or sym_total_w <= 0.0:
        raise BenchmarkError("guide_stl: non-positive symmetric surface weight sum")
    with np.errstate(over="ignore", invalid="ignore"):
        sym_mean = float(np.sum(sym_weights * sym_dists) / sym_total_w)
        sym_rms_sq = float(np.sum(sym_weights * (sym_dists * sym_dists)) / sym_total_w)
    if not (math.isfinite(sym_mean) and math.isfinite(sym_rms_sq) and sym_rms_sq >= 0.0):
        raise BenchmarkError("guide_stl: symmetric surface distance overflow")
    sym_rms = float(math.sqrt(sym_rms_sq))
    sym_p95, sym_p99 = _weighted_quantiles(sym_dists, sym_weights, (0.95, 0.99))
    sym_hausdorff = float(max(stats_a2b["max_mm"], stats_b2a["max_mm"]))
    if not all(math.isfinite(x) for x in (sym_mean, sym_rms, sym_p95, sym_p99, sym_hausdorff)):
        raise BenchmarkError("guide_stl: non-finite symmetric surface distance metric")

    vol_a = dibix_qc["signed_volume_mm3"]
    vol_b = bsr_qc["signed_volume_mm3"]
    vol_delta: Optional[float] = (
        float(vol_a - vol_b) if (vol_a is not None and vol_b is not None) else None
    )
    bbox_size_delta = [
        float(dibix_qc["bbox_mm"]["size"][i] - bsr_qc["bbox_mm"]["size"][i])
        for i in range(3)
    ]

    method_name = (
        "cKDTree_dense_barycentric_surface"
        if sampling_mode == "dense_surface"
        else "cKDTree_vertices_only"
    )
    disclosure_text = (
        "ESTIMATED — Dense barycentric surface sampling via scipy.spatial.cKDTree in CBCT_LPS (mm)."
        if sampling_mode == "dense_surface"
        else "ESTIMATED — Vertices-only sampling via scipy.spatial.cKDTree in CBCT_LPS (mm)."
    )
    sleeve_comparisons: Optional[List[Dict[str, Any]]] = (
        _compare_sleeve_bores(
            dibix_v,
            dibix_f,
            bsr_v,
            bsr_f,
            sleeve_specs,
            dibix_require_inward=bool(
                dibix_qc["is_closed_manifold"] and dibix_qc["positive_signed_volume"] is True
            ),
            bsr_require_inward=bool(
                bsr_qc["is_closed_manifold"] and bsr_qc["positive_signed_volume"] is True
            ),
        )
        if sleeve_specs is not None
        else None
    )

    return {
        "coordinate_frame": "CBCT_LPS",
        "units": "mm",
        "evidence_tier": "ESTIMATED",
        "dibix_mesh": dibix_qc,
        "bsr_mesh": bsr_qc,
        "face_count_delta": int(dibix_qc["n_faces"] - bsr_qc["n_faces"]),
        "bbox_size_delta_mm": bbox_size_delta,
        "signed_volume_delta_mm3": vol_delta,
        "symmetric_surface_distance_mm": {
            "evidence_tier": "ESTIMATED",
            "rms_mm": sym_rms,
            "mean_mm": sym_mean,
            "p95_mm": sym_p95,
            "p99_mm": sym_p99,
            "hausdorff_max_mm": sym_hausdorff,
        },
        "dibix_to_bsr_distance_mm": stats_a2b,
        "bsr_to_dibix_distance_mm": stats_b2a,
        "sampling_disclosure": {
            "evidence_tier": "ESTIMATED",
            "method": method_name,
            "target_sample_spacing_mm": spacing,
            "dibix_effective_spacing_mm": eff_a,
            "bsr_effective_spacing_mm": eff_b,
            "dibix_query_samples": int(len(q_a)),
            "bsr_query_samples": int(len(q_b)),
            "dibix_kdtree_points": int(len(tree_pts_a)),
            "bsr_kdtree_points": int(len(tree_pts_b)),
            "disclosure": disclosure_text,
        },
        "sleeve_bore_comparisons": sleeve_comparisons,
    }


# =============================================================================
# 3. Per-Stage Workflow Timing Comparison (DoD #11)
# =============================================================================


def load_timings(
    source: Union[str, os.PathLike[str], Mapping[str, Any], Sequence[Mapping[str, Any]]],
) -> Tuple[List[Dict[str, Any]], Optional[Dict[str, Any]]]:
    """Load per-stage DIBIX vs BSR wall-clock timings from CSV, JSON, dict, or list."""
    artifact: Optional[Dict[str, Any]] = None
    if isinstance(source, (str, os.PathLike)):
        path = Path(source)
        artifact = _file_artifact_digest(path, "timings")
        ext = path.suffix.lower()
        try:
            text = path.read_text(encoding="utf-8").lstrip("\ufeff")
        except (OSError, UnicodeDecodeError):
            raise BenchmarkError("timings: unable to read timings file") from None
        if ext == ".csv":
            raw_rows: List[Mapping[str, Any]] = _strict_csv_rows(text, "timings")
            return _normalize_timing_rows(raw_rows), artifact
        if ext == ".json":
            parsed = _strict_json_loads(text, "timings")
            return _normalize_timing_container(parsed), artifact
        raise BenchmarkError("timings: unsupported extension (expected .csv or .json)")

    return _normalize_timing_container(source), None


def _normalize_timing_container(raw: Any) -> List[Dict[str, Any]]:
    if isinstance(raw, list) or (
        isinstance(raw, _AbcSequence) and not isinstance(raw, (str, bytes, bytearray))
    ):
        return _normalize_timing_rows(list(raw))
    if isinstance(raw, Mapping):
        if isinstance(raw.get("steps"), list):
            return _normalize_timing_rows(raw["steps"])
        if isinstance(raw.get("dibix"), Mapping) and isinstance(raw.get("bsr"), Mapping):
            d_map: Mapping[str, Any] = raw["dibix"]
            b_map: Mapping[str, Any] = raw["bsr"]
            if set(d_map.keys()) != set(b_map.keys()):
                raise BenchmarkError("timings: dibix and bsr step key sets must match")
            rows = [
                {"step": k, "dibix_seconds": d_map[k], "bsr_seconds": b_map[k]}
                for k in d_map.keys()
            ]
            return _normalize_timing_rows(rows)
        rows_from_map: List[Dict[str, Any]] = []
        for k, val in raw.items():
            if not isinstance(val, Mapping):
                raise BenchmarkError("timings: unrecognized timing mapping layout")
            entry = dict(val)
            entry.setdefault("step", k)
            rows_from_map.append(entry)
        return _normalize_timing_rows(rows_from_map)
    raise BenchmarkError("timings: unsupported timings input type")


def _normalize_timing_rows(rows: Sequence[Any]) -> List[Dict[str, Any]]:
    if len(rows) == 0:
        raise BenchmarkError("timings: timing table contains zero steps")
    normalized: List[Dict[str, Any]] = []
    seen_steps: set[str] = set()
    for idx, row in enumerate(rows):
        if not isinstance(row, Mapping):
            raise BenchmarkError(f"timings[{idx}]: each step row must be an object")
        step_candidates: List[str] = []
        for sk in ("step", "stage", "step_id", "name"):
            raw_step = row.get(sk)
            if raw_step is not None and raw_step != "":
                cleaned_step = _clean_str(
                    raw_step.strip() if type(raw_step) is str else raw_step,
                    f"timings[{idx}].{sk}",
                )
                step_candidates.append(cleaned_step)
        if not step_candidates:
            raise BenchmarkError(f"timings[{idx}]: missing step name")
        if len(set(step_candidates)) > 1:
            raise BenchmarkError(f"timings[{idx}]: conflicting step name aliases")
        step_name = step_candidates[0]
        dup_key = step_name.casefold()
        if dup_key in seen_steps:
            raise BenchmarkError(f"timings[{idx}]: duplicate step name")
        seen_steps.add(dup_key)

        d_vals: List[float] = []
        for k in ("dibix_seconds", "dibix_s", "dibix_sec", "dibix_wall_s"):
            raw_d = row.get(k)
            if raw_d is not None and raw_d != "":
                if type(raw_d) is str and not raw_d.strip():
                    continue
                d_vals.append(_finite_float(raw_d, f"timings[{idx}].{k}", positive=True))
        b_vals: List[float] = []
        for k in ("bsr_seconds", "bsr_s", "bsr_sec", "bsr_wall_s"):
            raw_b = row.get(k)
            if raw_b is not None and raw_b != "":
                if type(raw_b) is str and not raw_b.strip():
                    continue
                b_vals.append(_finite_float(raw_b, f"timings[{idx}].{k}", positive=True))
        if not d_vals or not b_vals:
            raise BenchmarkError(f"timings[{idx}]: both dibix_seconds and bsr_seconds are required")
        for other_d in d_vals[1:]:
            if abs(d_vals[0] - other_d) > 1e-9 * max(1.0, abs(d_vals[0]), abs(other_d)):
                raise BenchmarkError(f"timings[{idx}]: conflicting dibix_seconds alias columns")
        for other_b in b_vals[1:]:
            if abs(b_vals[0] - other_b) > 1e-9 * max(1.0, abs(b_vals[0]), abs(other_b)):
                raise BenchmarkError(f"timings[{idx}]: conflicting bsr_seconds alias columns")

        d_sec = d_vals[0]
        b_sec = b_vals[0]

        if row.get("notes") not in (None, ""):
            _clean_str(row["notes"], f"timings[{idx}].notes", max_len=128)

        normalized.append(
            {
                "step": step_name,
                "dibix_seconds": d_sec,
                "bsr_seconds": b_sec,
            }
        )
    return normalized


def compare_timings(
    timings_input: Union[str, os.PathLike[str], Mapping[str, Any], Sequence[Mapping[str, Any]]],
) -> Dict[str, Any]:
    """Compare per-step DIBIX vs BSR wall-clock timings honestly without hiding slowdowns.

    ``speedup_ratio = bsr_seconds / dibix_seconds``:
    - ``> 1.0``: DIBIX faster than BSR
    - ``< 1.0``: DIBIX slower than BSR (honestly flagged in ``slower_steps``)
    """
    rows, _art = load_timings(timings_input)
    step_reports: List[Dict[str, Any]] = []
    slower_steps: List[str] = []
    faster_steps: List[str] = []

    for row in rows:
        step = row["step"]
        d_sec = float(row["dibix_seconds"])
        b_sec = float(row["bsr_seconds"])
        delta_s = float(d_sec - b_sec)
        ratio = float(b_sec / d_sec)
        if not (math.isfinite(delta_s) and math.isfinite(ratio) and ratio > 0.0):
            raise BenchmarkError(f"timings[{step}]: non-finite or underflowed speedup ratio")
        tol = 1e-9 * max(1.0, b_sec, d_sec)
        if d_sec > b_sec + tol:
            outcome = "SLOWER"
            is_slowdown = True
            slower_steps.append(step)
        elif b_sec > d_sec + tol:
            outcome = "FASTER"
            is_slowdown = False
            faster_steps.append(step)
        else:
            outcome = "EQUAL"
            is_slowdown = False

        step_reports.append(
            {
                "step": step,
                "dibix_seconds": d_sec,
                "bsr_seconds": b_sec,
                "delta_seconds": delta_s,
                "speedup_ratio": ratio,
                "ratio": ratio,
                "outcome": outcome,
                "is_slowdown": is_slowdown,
            }
        )

    total_dibix = float(math.fsum(s["dibix_seconds"] for s in step_reports))
    total_bsr = float(math.fsum(s["bsr_seconds"] for s in step_reports))
    total_delta = float(total_dibix - total_bsr)
    overall_ratio = float(total_bsr / total_dibix)
    if not (
        math.isfinite(total_dibix)
        and math.isfinite(total_bsr)
        and math.isfinite(total_delta)
        and math.isfinite(overall_ratio)
        and overall_ratio > 0.0
    ):
        raise BenchmarkError("timings: non-finite or underflowed total timing summary")

    return {
        "units": "seconds",
        "ratio_definition": "bsr_seconds_divided_by_dibix_seconds",
        "n_steps": len(step_reports),
        "steps": step_reports,
        "total_dibix_seconds": total_dibix,
        "total_bsr_seconds": total_bsr,
        "total_delta_seconds": total_delta,
        "overall_speedup_ratio": overall_ratio,
        "slower_steps": slower_steps,
        "faster_steps": faster_steps,
        "n_slower_steps": len(slower_steps),
        "n_faster_steps": len(faster_steps),
    }


# =============================================================================
# 4. Physical 3D-Printed Guide Verification (DoD #12)
# =============================================================================


def load_physical_fit_log(
    source: Union[str, os.PathLike[str], Mapping[str, Any], Sequence[Mapping[str, Any]]],
) -> Tuple[List[Dict[str, Any]], Optional[Dict[str, Any]]]:
    """Load physical 3D-printed guide caliper and optical-scan fit records from CSV, JSON, or Python."""
    artifact: Optional[Dict[str, Any]] = None
    if isinstance(source, (str, os.PathLike)):
        path = Path(source)
        artifact = _file_artifact_digest(path, "physical_log")
        ext = path.suffix.lower()
        try:
            text = path.read_text(encoding="utf-8").lstrip("\ufeff")
        except (OSError, UnicodeDecodeError):
            raise BenchmarkError("physical_log: unable to read physical fit log") from None
        if ext == ".csv":
            return _strict_csv_rows(text, "physical_log"), artifact
        if ext == ".json":
            parsed = _strict_json_loads(text, "physical_log")
            return _unwrap_physical_container(parsed), artifact
        raise BenchmarkError("physical_log: unsupported extension (expected .csv or .json)")

    return _unwrap_physical_container(source), None


def _unwrap_physical_container(raw: Any) -> List[Dict[str, Any]]:
    if isinstance(raw, list) or (
        isinstance(raw, _AbcSequence) and not isinstance(raw, (str, bytes, bytearray))
    ):
        out = []
        for idx, item in enumerate(raw):
            if not isinstance(item, Mapping):
                raise BenchmarkError(f"physical_log[{idx}]: expected mapping row")
            out.append(dict(item))
        return out
    if isinstance(raw, Mapping):
        for list_key in ("samples", "records", "rows", "guides"):
            if isinstance(raw.get(list_key), list):
                return _unwrap_physical_container(raw[list_key])
        return [dict(raw)]
    raise BenchmarkError("physical_log: unsupported input type")


def _parse_pass_fail_token(
    raw_val: object,
    *,
    pass_tokens: FrozenSet[str],
    fail_tokens: FrozenSet[str],
    invert_bool: bool = False,
    allow_bool_tokens: bool = True,
) -> Optional[bool]:
    """Parse pass/fail token strictly; returns ``None`` on missing/unrecognized values (fail closed)."""
    if raw_val is None:
        return None
    if allow_bool_tokens and type(raw_val) is bool:
        return (not raw_val) if invert_bool else raw_val
    if allow_bool_tokens and isinstance(raw_val, np.bool_):
        val_b = bool(raw_val)
        return (not val_b) if invert_bool else val_b
    if type(raw_val) is str:
        tok = raw_val.strip().upper()
        if not tok:
            return None
        if tok in pass_tokens:
            return True
        if tok in fail_tokens:
            return False
        if allow_bool_tokens:
            if tok in ("TRUE", "YES", "1"):
                return False if invert_bool else True
            if tok in ("FALSE", "NO", "0"):
                return True if invert_bool else False
    return None


def _optional_csv_float(row: Mapping[str, Any], keys: Sequence[str], label: str) -> Tuple[bool, Optional[float]]:
    """Return ``(present_valid, float_or_none)``.

    Returns ``(False, None)`` if any populated alias is malformed, and raises
    ``BenchmarkError`` if two populated aliases disagree by more than ``1e-6``.
    """
    vals: List[float] = []
    for k in keys:
        if k in row and row[k] is not None:
            raw = row[k]
            if type(raw) is str and not raw.strip():
                continue
            try:
                vals.append(_finite_float(raw, f"{label}.{k}"))
            except BenchmarkError:
                return False, None
    if not vals:
        return True, None
    for other in vals[1:]:
        if abs(vals[0] - other) > 1e-6 * max(1.0, abs(vals[0]), abs(other)):
            raise BenchmarkError(f"{label}: contradictory numeric alias columns for {keys[0]}")
    return True, vals[0]


def _consistent_pass_fail_aliases(
    row: Mapping[str, Any],
    keys: Sequence[str],
    *,
    pass_tokens: FrozenSet[str],
    fail_tokens: FrozenSet[str],
    label: str,
    allow_bool_tokens: bool = True,
) -> Tuple[bool, Optional[bool]]:
    """Return ``(present, bool_or_none)`` across alias columns; raise on contradictory values."""
    present = False
    parsed: List[Optional[bool]] = []
    for k in keys:
        raw = row.get(k)
        if raw is None or (type(raw) is str and not raw.strip()):
            continue
        present = True
        parsed.append(
            _parse_pass_fail_token(
                raw,
                pass_tokens=pass_tokens,
                fail_tokens=fail_tokens,
                allow_bool_tokens=allow_bool_tokens,
            )
        )
    if not present:
        return False, None
    if any(v is None for v in parsed):
        return True, None
    if len(set(parsed)) > 1:
        raise BenchmarkError(f"{label}: contradictory status alias columns for {keys[0]}")
    return True, parsed[0]


def evaluate_physical_fit_log(
    physical_input: Union[str, os.PathLike[str], Mapping[str, Any], Sequence[Mapping[str, Any]]],
    *,
    max_abs_bore_id_error_mm: float = DEFAULT_MAX_BORE_ID_ERROR_MM,
    max_bore_ovality_mm: float = DEFAULT_MAX_BORE_OVALITY_MM,
    min_sleeve_torque_ncm: float = DEFAULT_MIN_SLEEVE_TORQUE_NCM,
    max_optical_scan_rms_mm: float = DEFAULT_MAX_OPTICAL_RMS_MM,
    max_optical_scan_p95_mm: float = DEFAULT_MAX_OPTICAL_P95_MM,
    require_optical_scan: bool = False,
) -> Dict[str, Any]:
    """Evaluate DoD #12 physical 3D-printed surgical guide caliper & optical-scan verification log.

    Fails closed: missing, ambiguous, malformed, or out-of-tolerance measurements mark the
    sample and overall verification ``FAIL`` with deterministic closed failure reason codes.
    """
    max_bore_err = _finite_float(max_abs_bore_id_error_mm, "max_abs_bore_id_error_mm", positive=True)
    max_ovality = _finite_float(max_bore_ovality_mm, "max_bore_ovality_mm", positive=True)
    min_torque = _finite_float(min_sleeve_torque_ncm, "min_sleeve_torque_ncm", positive=True)
    max_opt_rms = _finite_float(max_optical_scan_rms_mm, "max_optical_scan_rms_mm", positive=True)
    max_opt_p95 = _finite_float(max_optical_scan_p95_mm, "max_optical_scan_p95_mm", positive=True)
    if type(require_optical_scan) is not bool:
        raise BenchmarkError("require_optical_scan: must be bool")

    rows, _art = load_physical_fit_log(physical_input)
    if len(rows) == 0:
        raise BenchmarkError("physical_log: physical fit log contains zero records")

    pass_std = frozenset({"PASS", "OK", "PASSED", "SEATED"})
    fail_std = frozenset({"FAIL", "FAILED", "GAP", "WEDGED", "UNSEATED"})
    rocking_pass_toks = frozenset({"PASS", "OK", "PASSED", "NONE", "NO_ROCKING", "STABLE"})
    rocking_fail_toks = frozenset({"FAIL", "FAILED", "ROCKING", "DETECTED", "PRESENT", "UNSTABLE"})
    sleeve_pass_toks = frozenset({"PASS", "OK", "PASSED", "SEATED", "FIRM", "SNUG"})
    sleeve_fail_toks = frozenset(
        {"FAIL", "FAILED", "LOOSE", "SPINNING", "CRACKED", "TOO_TIGHT", "UNSEATED"}
    )

    evaluated_samples: List[Dict[str, Any]] = []
    seen_ids: set[str] = set()

    for idx, row in enumerate(rows):
        label = f"physical_log[{idx}]"
        raw_id = None
        for id_k in ("sample_id", "guide_id", "site_id", "fdi", "id"):
            if row.get(id_k) not in (None, ""):
                raw_id = row[id_k]
                break
        if raw_id is None or isinstance(raw_id, (bool, np.bool_)):
            raise BenchmarkError(f"{label}: missing or invalid sample_id / guide_id")
        sample_id = _clean_pseudo_id(str(raw_id).strip(), f"{label}.sample_id")
        if sample_id.casefold() in seen_ids:
            raise BenchmarkError(f"{label}: duplicate sample_id")
        seen_ids.add(sample_id.casefold())

        # Screen any extra string fields in the row against PHI/F06/paths!
        for k, v in row.items():
            if type(k) is not str:
                raise BenchmarkError(f"{label}: non-string column key not allowed")
            _clean_str(k, f"{label}.col", max_len=64)
            if type(v) is str and v.strip():
                _clean_str(v.strip(), f"{label}.{k}", max_len=128)

        reasons: List[str] = []

        # 1. Passive seating check (required; reject conflicting alias columns).
        _seating_present, seating_ok = _consistent_pass_fail_aliases(
            row,
            ("passive_seating", "passive_seating_pass"),
            pass_tokens=pass_std,
            fail_tokens=fail_std,
            label=label,
        )
        if seating_ok is None:
            reasons.append("MISSING_REQUIRED_MEASUREMENT")
        elif not seating_ok:
            reasons.append("PASSIVE_SEATING_FAILED")

        # 2. Rocking stability check (required; reject ambiguous bool/YES/NO on bare "rocking" key).
        rocking_vals: List[Optional[bool]] = []
        if "rocking_detected" in row and row["rocking_detected"] not in (None, ""):
            rocking_vals.append(
                _parse_pass_fail_token(
                    row["rocking_detected"],
                    pass_tokens=frozenset({"NONE", "FALSE", "NO", "0"}),
                    fail_tokens=frozenset({"DETECTED", "PRESENT", "TRUE", "YES", "1", "ROCKING"}),
                    invert_bool=True,
                )
            )
        for rk in ("rocking_pass", "no_rocking"):
            if rk in row and row[rk] not in (None, ""):
                rocking_vals.append(
                    _parse_pass_fail_token(
                        row[rk],
                        pass_tokens=rocking_pass_toks,
                        fail_tokens=rocking_fail_toks,
                    )
                )
        if "rocking" in row and row["rocking"] not in (None, ""):
            rocking_vals.append(
                _parse_pass_fail_token(
                    row["rocking"],
                    pass_tokens=rocking_pass_toks,
                    fail_tokens=rocking_fail_toks,
                    allow_bool_tokens=False,
                )
            )
        if not rocking_vals or any(v is None for v in rocking_vals):
            rocking_ok: Optional[bool] = None
            reasons.append("MISSING_REQUIRED_MEASUREMENT")
        elif len(set(rocking_vals)) > 1:
            raise BenchmarkError(f"{label}: contradictory rocking stability columns")
        else:
            rocking_ok = rocking_vals[0]
            if not rocking_ok:
                reasons.append("ROCKING_DETECTED")

        # Optional inspection window check (reject conflicting alias columns).
        win_present, window_ok = _consistent_pass_fail_aliases(
            row,
            ("inspection_window", "inspection_window_pass"),
            pass_tokens=pass_std,
            fail_tokens=fail_std,
            label=label,
        )
        if win_present:
            if window_ok is None:
                reasons.append("MISSING_REQUIRED_MEASUREMENT")
            elif not window_ok:
                reasons.append("INSPECTION_WINDOW_GAP_DETECTED")

        # 3. Sleeve press-fit retention / torque check (required: categorical status and/or numeric torque).
        sleeve_cat_present, sleeve_cat_ok = _consistent_pass_fail_aliases(
            row,
            ("sleeve_press_fit", "sleeve_retention", "sleeve_fit"),
            pass_tokens=sleeve_pass_toks,
            fail_tokens=sleeve_fail_toks,
            label=label,
        )
        if sleeve_cat_present:
            if sleeve_cat_ok is None:
                reasons.append("MISSING_REQUIRED_MEASUREMENT")
            elif not sleeve_cat_ok:
                reasons.append("SLEEVE_RETENTION_FAILED")

        torque_valid, torque_ncm = _optional_csv_float(
            row,
            ("sleeve_torque_ncm", "press_fit_torque_ncm", "sleeve_retention_ncm"),
            label,
        )
        if not torque_valid:
            reasons.append("MISSING_REQUIRED_MEASUREMENT")
        elif torque_ncm is not None:
            if torque_ncm < min_torque - 1e-12:
                reasons.append("SLEEVE_TORQUE_OUT_OF_RANGE")

        if not sleeve_cat_present and torque_ncm is None and torque_valid:
            reasons.append("MISSING_REQUIRED_MEASUREMENT")

        # 4. Printed bore inner diameter error in mm (required: direct error OR measured - nominal).
        err_valid, direct_bore_err = _optional_csv_float(
            row,
            ("bore_id_error_mm", "printed_bore_id_error_mm", "bore_diameter_error_mm"),
            label,
        )
        meas_valid, meas_id = _optional_csv_float(
            row,
            ("measured_bore_id_mm", "printed_bore_id_mm"),
            label,
        )
        nom_valid, nom_id = _optional_csv_float(
            row,
            ("nominal_bore_id_mm", "cad_bore_id_mm"),
            label,
        )

        bore_err_mm: Optional[float] = None
        if not (err_valid and meas_valid and nom_valid):
            reasons.append("MISSING_REQUIRED_MEASUREMENT")
        elif direct_bore_err is not None and meas_id is not None and nom_id is not None:
            if meas_id <= 0.0 or nom_id <= 0.0:
                reasons.append("MISSING_REQUIRED_MEASUREMENT")
            else:
                calc_err = float(meas_id - nom_id)
                if abs(direct_bore_err - calc_err) > 1e-3:
                    raise BenchmarkError(
                        f"{label}: bore_id_error_mm conflicts with (measured_bore_id_mm - nominal_bore_id_mm)"
                    )
                bore_err_mm = direct_bore_err
        elif direct_bore_err is not None:
            bore_err_mm = direct_bore_err
        elif meas_id is not None and nom_id is not None:
            if meas_id <= 0.0 or nom_id <= 0.0:
                reasons.append("MISSING_REQUIRED_MEASUREMENT")
            else:
                bore_err_mm = float(meas_id - nom_id)
        else:
            reasons.append("MISSING_REQUIRED_MEASUREMENT")

        if bore_err_mm is not None and abs(bore_err_mm) > max_bore_err + 1e-12:
            reasons.append("BORE_ID_ERROR_EXCEEDED")

        # Optional bore ovality check (|ID_x - ID_y| in mm).
        oval_valid, bore_ovality_mm = _optional_csv_float(
            row,
            ("bore_ovality_mm", "printed_bore_ovality_mm"),
            label,
        )
        if not oval_valid or (bore_ovality_mm is not None and bore_ovality_mm < 0.0):
            reasons.append("MISSING_REQUIRED_MEASUREMENT")
        elif bore_ovality_mm is not None and bore_ovality_mm > max_ovality + 1e-12:
            reasons.append("BORE_OVALITY_EXCEEDED")

        # 5. Optional optical scan deviation check (RMS / P95 in mm).
        opt_rms_valid, opt_rms_mm = _optional_csv_float(
            row,
            ("optical_scan_rms_mm", "scan_rms_mm"),
            label,
        )
        opt_p95_valid, opt_p95_mm = _optional_csv_float(
            row,
            ("optical_scan_p95_mm", "scan_p95_mm"),
            label,
        )
        if not (opt_rms_valid and opt_p95_valid):
            reasons.append("MISSING_REQUIRED_MEASUREMENT")
        elif (opt_rms_mm is not None and opt_rms_mm < 0.0) or (opt_p95_mm is not None and opt_p95_mm < 0.0):
            reasons.append("MISSING_REQUIRED_MEASUREMENT")
        else:
            if require_optical_scan and opt_rms_mm is None and opt_p95_mm is None:
                reasons.append("MISSING_REQUIRED_MEASUREMENT")
            if (opt_rms_mm is not None and opt_rms_mm > max_opt_rms + 1e-12) or (
                opt_p95_mm is not None and opt_p95_mm > max_opt_p95 + 1e-12
            ):
                reasons.append("OPTICAL_SCAN_DEVIATION_EXCEEDED")

        dedup_reasons: List[str] = []
        for code in reasons:
            if code not in dedup_reasons:
                dedup_reasons.append(code)
        try:
            closed_tuple = validate_closed_failure_reasons(
                tuple(dedup_reasons),
                PHYSICAL_FIT_FAILURE_REASONS,
                field_name="physical_fit.failure_reasons",
            )
        except PhiF06GuardError as exc:
            raise BenchmarkError(str(exc)) from None

        sample_passed = len(closed_tuple) == 0
        evaluated_samples.append(
            {
                "sample_id": sample_id,
                "status": "PASS" if sample_passed else "FAIL",
                "passed": sample_passed,
                "passive_seating_pass": seating_ok,
                "rocking_pass": rocking_ok,
                "inspection_window_pass": window_ok,
                "sleeve_press_fit_pass": sleeve_cat_ok,
                "sleeve_torque_ncm": torque_ncm,
                "bore_id_error_mm": bore_err_mm,
                "bore_ovality_mm": bore_ovality_mm,
                "optical_scan_rms_mm": opt_rms_mm,
                "optical_scan_p95_mm": opt_p95_mm,
                "failure_reasons": list(closed_tuple),
            }
        )

    n_passed = sum(1 for s in evaluated_samples if s["passed"])
    n_failed = len(evaluated_samples) - n_passed
    overall_passed = n_failed == 0 and len(evaluated_samples) > 0

    measured_bore_errs = [
        abs(float(s["bore_id_error_mm"]))
        for s in evaluated_samples
        if s["bore_id_error_mm"] is not None
    ]
    max_abs_measured_bore_err: Optional[float] = (
        float(max(measured_bore_errs)) if measured_bore_errs else None
    )

    return {
        "evidence_tier": "ESTIMATED",
        "overall_status": "PASS" if overall_passed else "FAIL",
        "passed": overall_passed,
        "n_samples": len(evaluated_samples),
        "n_passed": n_passed,
        "n_failed": n_failed,
        "max_abs_measured_bore_id_error_mm": max_abs_measured_bore_err,
        "thresholds": {
            "evidence_tier": "ESTIMATED",
            "max_abs_bore_id_error_mm": max_bore_err,
            "max_bore_ovality_mm": max_ovality,
            "min_sleeve_torque_ncm": min_torque,
            "max_optical_scan_rms_mm": max_opt_rms,
            "max_optical_scan_p95_mm": max_opt_p95,
            "require_optical_scan": require_optical_scan,
        },
        "samples": evaluated_samples,
    }


# =============================================================================
# 5. Zero-PHI / Zero-Path Payload Gate & Report Rendering
# =============================================================================


_ALLOWED_INPUT_ROLES: FrozenSet[str] = frozenset(
    {"dibix_stl", "bsr_stl", "dibix_plan", "bsr_plan", "timings", "physical_log"}
)


def _replace_verified_sha256_tokens(
    obj: Any,
    *,
    _depth: int = 0,
    _allow_sha256_key: bool = False,
) -> Any:
    """Verify 64-hex SHA-256 digests strictly under ``report['inputs'][<role>]['sha256']``.

    Never calls ``copy.deepcopy`` (so malicious subclasses cannot run custom ``__deepcopy__``)
    and preserves non-plain container subclasses (``EvilDict``, ``EvilList``, ``EvilStr``) so
    ``validate_clean_nested_payload`` still rejects them strictly.
    """
    if _depth > 32:
        raise BenchmarkError("report: maximum nesting depth exceeded")
    if type(obj) is dict:
        out: Dict[str, Any] = {}
        for k, v in obj.items():
            if _depth == 0 and k == "inputs" and type(v) is dict:
                sanitized_inputs: Dict[str, Any] = {}
                for role_k, role_v in v.items():
                    if role_k in _ALLOWED_INPUT_ROLES and type(role_v) is dict:
                        sanitized_inputs[role_k] = _replace_verified_sha256_tokens(
                            role_v, _depth=_depth + 2, _allow_sha256_key=True
                        )
                    else:
                        sanitized_inputs[role_k] = _replace_verified_sha256_tokens(
                            role_v, _depth=_depth + 2, _allow_sha256_key=False
                        )
                out[k] = sanitized_inputs
            elif _allow_sha256_key and type(k) is str and k == "sha256":
                if type(v) is not str or _SHA256_HEX_RE.fullmatch(v) is None:
                    raise BenchmarkError("report: invalid sha256 digest format")
                out[k] = "verified_sha256_64hex_digest"
            else:
                out[k] = _replace_verified_sha256_tokens(v, _depth=_depth + 1)
        return out
    if type(obj) is list:
        return [_replace_verified_sha256_tokens(x, _depth=_depth + 1) for x in obj]
    if type(obj) is tuple:
        return tuple(_replace_verified_sha256_tokens(x, _depth=_depth + 1) for x in obj)
    return obj


def assert_zero_phi_and_paths(report: Dict[str, Any]) -> None:
    """Fail-closed ``ivn.phi_f06_guard`` validation over the entire emitted JSON report."""
    if type(report) is not dict:
        raise BenchmarkError("report: root payload must be plain dict")
    if report.get("disclaimer") != BENCHMARK_DISCLAIMER_STAMP:
        raise BenchmarkError("report: missing mandatory benchmark disclaimer stamp")
    sanitized_copy = _replace_verified_sha256_tokens(report)
    try:
        validate_clean_nested_payload(sanitized_copy, allow_iso_utc=True)
    except PhiF06GuardError as exc:
        raise BenchmarkError(str(exc)) from None


def _fmt_num(val: Optional[float], digits: int = 3) -> str:
    if val is None:
        return "UNKNOWN"
    return f"{val:.{digits}f}"


def render_markdown_report(report: Mapping[str, Any]) -> str:
    """Render a zero-PHI, zero-host-path Markdown summary report stamped with the mandatory notice."""
    if type(report) is not dict:
        raise BenchmarkError("render_markdown_report: expected plain report dict")
    assert_zero_phi_and_paths(report)
    for req_key in ("schema", "generated_utc", "coordinate_frame", "units"):
        if req_key not in report or type(report[req_key]) is not str or not report[req_key]:
            raise BenchmarkError(f"render_markdown_report: missing or invalid '{req_key}'")
    if report["schema"] != BENCHMARK_SCHEMA_ID:
        raise BenchmarkError("render_markdown_report: unsupported benchmark schema")

    lines: List[str] = [
        "# DIBIX Implant vs Blue Sky Plan — Technical Benchmark & 3D-Print Verification Report",
        "",
        f"> **{BENCHMARK_DISCLAIMER_STAMP}**",
        f"> **{RESEARCH_ONLY_NOTICE}** (`evidence_tier: ESTIMATED`)",
        "",
        f"- **Schema:** `{report['schema']}`",
        f"- **Generated UTC:** `{report['generated_utc']}`",
        f"- **Coordinate Frame / Units:** `{report['coordinate_frame']}` / `{report['units']}`",
    ]
    if report.get("case_label") is not None:
        lines.append(f"- **Case Label:** `{report['case_label']}`")

    inputs = report.get("inputs") or {}
    if inputs:
        lines.extend(
            [
                "",
                "## Input Artifact Digests (Zero Host Paths)",
                "",
                "| Role | SHA-256 | Size (bytes) |",
                "|---|---|---:|",
            ]
        )
        for role_key in sorted(inputs.keys()):
            art = inputs[role_key]
            lines.append(f"| `{art['role']}` | `{art['sha256']}` | {art['size_bytes']} |")

    poses = report.get("implant_pose_comparison")
    if isinstance(poses, Mapping):
        lines.extend(
            [
                "",
                "## 1. Implant Pose Comparison (`CBCT_LPS`, mm / deg)",
                "",
                f"- **Matched FDI Sites:** `{poses['matched_fdi_sites']}` "
                f"(All matched: `{poses['all_sites_matched']}`)",
            ]
        )
        if poses["unmatched_dibix_fdi_sites"] or poses["unmatched_bsr_fdi_sites"]:
            lines.append(
                f"- **Unmatched FDI Sites:** DIBIX-only `{poses['unmatched_dibix_fdi_sites']}`, "
                f"BSR-only `{poses['unmatched_bsr_fdi_sites']}`"
            )
        lines.extend(
            [
                "",
                "| FDI | Entry 3D (mm) | Entry Lat (mm) | Apex 3D (mm) | Axis Angle (deg) | Depth Delta (mm) | Ø Match | L Match |",
                "|---:|---:|---:|---:|---:|---:|:---:|:---:|",
            ]
        )
        for s in poses["sites"]:
            d_m = "UNKNOWN" if s["diameter_match"] is None else ("PASS" if s["diameter_match"] else "MISMATCH")
            l_m = "PASS" if s["length_match"] else "MISMATCH"
            lines.append(
                f"| {s['fdi']} | {_fmt_num(s['entry_deviation_mm'])} | "
                f"{_fmt_num(s['entry_lateral_deviation_mm'])} | {_fmt_num(s['apex_deviation_mm'])} | "
                f"{_fmt_num(s['angular_deviation_deg'])} | {_fmt_num(s['depth_delta_mm'])} | "
                f"{d_m} | {l_m} |"
            )

    mesh_cmp = report.get("guide_mesh_comparison")
    if isinstance(mesh_cmp, Mapping):
        sym = mesh_cmp["symmetric_surface_distance_mm"]
        disc = mesh_cmp["sampling_disclosure"]
        d_m = mesh_cmp["dibix_mesh"]
        b_m = mesh_cmp["bsr_mesh"]
        lines.extend(
            [
                "",
                "## 2. Surgical Guide STL Geometry Comparison (`ESTIMATED`)",
                "",
                f"- **Sampling Disclosure:** `{disc['method']}` (`evidence_tier: {disc['evidence_tier']}`, "
                f"target `{_fmt_num(disc['target_sample_spacing_mm'])} mm`, "
                f"DIBIX `{disc['dibix_query_samples']}` samples, BSR `{disc['bsr_query_samples']}` samples)",
                "",
                "| Metric | Symmetric Surface Delta (mm) |",
                "|---|---:|",
                f"| Mean | {_fmt_num(sym['mean_mm'], 4)} |",
                f"| RMS | {_fmt_num(sym['rms_mm'], 4)} |",
                f"| P95 | {_fmt_num(sym['p95_mm'], 4)} |",
                f"| P99 | {_fmt_num(sym['p99_mm'], 4)} |",
                f"| Hausdorff Max | {_fmt_num(sym['hausdorff_max_mm'], 4)} |",
                "",
                "| Topology / Mesh QC | DIBIX Guide STL | BSR Guide STL |",
                "|---|---:|---:|",
                f"| Faces | {d_m['n_faces']} | {b_m['n_faces']} |",
                f"| Vertices | {d_m['n_vertices']} | {b_m['n_vertices']} |",
                f"| Watertight | `{d_m['is_watertight']}` | `{b_m['is_watertight']}` |",
                f"| Closed Manifold | `{d_m['is_closed_manifold']}` | `{b_m['is_closed_manifold']}` |",
                f"| Non-Manifold Edges | {d_m['non_manifold_edges']} | {b_m['non_manifold_edges']} |",
                f"| Non-Manifold Vertices | {d_m['non_manifold_vertices']} | {b_m['non_manifold_vertices']} |",
                f"| Degenerate Faces | {d_m['degenerate_faces']} | {b_m['degenerate_faces']} |",
                f"| Self-Intersections | `{d_m['self_intersections']}` | `{b_m['self_intersections']}` |",
                f"| Geometry Manifold OK | `{d_m['geometry_manifold_ok']}` | `{b_m['geometry_manifold_ok']}` |",
                f"| Strict CAD OK | `{d_m['strict_cad_ok']}` | `{b_m['strict_cad_ok']}` |",
            ]
        )
        bores = mesh_cmp.get("sleeve_bore_comparisons")
        if isinstance(bores, list) and len(bores) > 0:
            lines.extend(
                [
                    "",
                    "### Sleeve-Bore Cylinder Comparison",
                    "",
                    "| Sleeve | Status | DIBIX Radius (mm) | BSR Radius (mm) | Radius Delta (mm) | Axis Angle (deg) |",
                    "|---|:---:|---:|---:|---:|---:|",
                ]
            )
            for b_row in bores:
                lines.append(
                    f"| `{b_row['sleeve_id']}` | `{b_row['status']}` | "
                    f"{_fmt_num(b_row['dibix_radius_mm'])} | {_fmt_num(b_row['bsr_radius_mm'])} | "
                    f"{_fmt_num(b_row['radius_delta_mm'])} | {_fmt_num(b_row['axis_angle_deg'])} |"
                )

    tim = report.get("timing_comparison")
    if isinstance(tim, Mapping):
        lines.extend(
            [
                "",
                "## 3. Workflow Timing Comparison (Honest Speedup & Slowdown)",
                "",
                "| Step | DIBIX (s) | BSR (s) | Delta (s) | Ratio (BSR / DIBIX) | Outcome |",
                "|---|---:|---:|---:|---:|:---:|",
            ]
        )
        for st in tim["steps"]:
            lines.append(
                f"| `{st['step']}` | {_fmt_num(st['dibix_seconds'], 2)} | "
                f"{_fmt_num(st['bsr_seconds'], 2)} | {_fmt_num(st['delta_seconds'], 2)} | "
                f"{_fmt_num(st['speedup_ratio'], 3)}x | **{st['outcome']}** |"
            )
        tot_tol = 1e-9 * max(1.0, tim["total_bsr_seconds"], tim["total_dibix_seconds"])
        if tim["total_dibix_seconds"] > tim["total_bsr_seconds"] + tot_tol:
            tot_outcome = "**SLOWER**"
        elif tim["total_bsr_seconds"] > tim["total_dibix_seconds"] + tot_tol:
            tot_outcome = "**FASTER**"
        else:
            tot_outcome = "**EQUAL**"
        lines.append(
            f"| **TOTAL** | **{_fmt_num(tim['total_dibix_seconds'], 2)}** | "
            f"**{_fmt_num(tim['total_bsr_seconds'], 2)}** | "
            f"**{_fmt_num(tim['total_delta_seconds'], 2)}** | "
            f"**{_fmt_num(tim['overall_speedup_ratio'], 3)}x** | {tot_outcome} |"
        )
        if tim["slower_steps"]:
            slower_joined = ", ".join(f"`{name}`" for name in tim["slower_steps"])
            lines.extend(["", f"- **Slower Steps (`ratio < 1.0`):** {slower_joined}"])

    phys = report.get("physical_fit_verification")
    if isinstance(phys, Mapping):
        lines.extend(
            [
                "",
                "## 4. Physical 3D-Printed Guide Verification (DoD #12)",
                "",
                f"- **Overall Verdict:** **{phys['overall_status']}** "
                f"(`{phys['n_passed']}/{phys['n_samples']}` passed)",
                "",
                "| Sample | Verdict | Passive Seating | Rocking Check | Bore ID Error (mm) | Failure Reasons |",
                "|---|:---:|:---:|:---:|---:|---|",
            ]
        )
        for sp in phys["samples"]:
            reasons_txt = ", ".join(f"`{r}`" for r in sp["failure_reasons"]) if sp["failure_reasons"] else "—"
            lines.append(
                f"| `{sp['sample_id']}` | **{sp['status']}** | `{sp['passive_seating_pass']}` | "
                f"`{sp['rocking_pass']}` | {_fmt_num(sp['bore_id_error_mm'], 3)} | {reasons_txt} |"
            )

    rendered = "\n".join(lines) + "\n"
    if _HOST_PATH_SCRUB_RE.search(rendered):
        raise BenchmarkError("render_markdown_report: host filesystem path detected in output")
    return rendered


# =============================================================================
# 6. High-Level Orchestrator & CLI Entry Point
# =============================================================================


def run_benchmark(
    *,
    dibix_stl: Optional[Union[str, os.PathLike[str], Tuple[np.ndarray, np.ndarray]]] = None,
    bsr_stl: Optional[Union[str, os.PathLike[str], Tuple[np.ndarray, np.ndarray]]] = None,
    dibix_plan: Optional[Union[str, os.PathLike[str], Mapping[str, Any], Sequence[Mapping[str, Any]]]] = None,
    bsr_plan: Optional[Union[str, os.PathLike[str], Mapping[str, Any], Sequence[Mapping[str, Any]]]] = None,
    timings: Optional[Union[str, os.PathLike[str], Mapping[str, Any], Sequence[Mapping[str, Any]]]] = None,
    physical_log: Optional[Union[str, os.PathLike[str], Mapping[str, Any], Sequence[Mapping[str, Any]]]] = None,
    case_label: Optional[str] = None,
    sample_spacing_mm: float = DEFAULT_SAMPLE_SPACING_MM,
    max_abs_bore_id_error_mm: float = DEFAULT_MAX_BORE_ID_ERROR_MM,
    min_sleeve_torque_ncm: float = DEFAULT_MIN_SLEEVE_TORQUE_NCM,
    max_optical_scan_rms_mm: float = DEFAULT_MAX_OPTICAL_RMS_MM,
    sleeve_specs: Optional[Sequence[Mapping[str, Any]]] = None,
) -> Dict[str, Any]:
    """Execute requested side-by-side benchmark sections and return a zero-PHI report payload."""
    if (dibix_stl is None) != (bsr_stl is None):
        raise BenchmarkError("Both --dibix-stl and --bsr-stl must be provided together")
    if (dibix_plan is None) != (bsr_plan is None):
        raise BenchmarkError("Both --dibix-plan and --bsr-plan must be provided together")
    if dibix_stl is None and dibix_plan is None and timings is None and physical_log is None:
        raise BenchmarkError(
            "At least one comparison input (--dibix-stl/--bsr-stl, --dibix-plan/--bsr-plan, "
            "--timings, or --physical-log) is required"
        )

    clean_case_label = (
        _clean_pseudo_id(case_label, "case_label") if case_label is not None else None
    )

    inputs: Dict[str, Dict[str, Any]] = {}
    pose_report: Optional[Dict[str, Any]] = None
    inferred_sleeves: List[Dict[str, Any]] = []

    if dibix_plan is not None and bsr_plan is not None:
        d_plan_loaded = load_implant_plan(dibix_plan, role="dibix_plan")
        b_plan_loaded = load_implant_plan(bsr_plan, role="bsr_plan")
        if d_plan_loaded["artifact"] is not None:
            inputs["dibix_plan"] = d_plan_loaded["artifact"]
        if b_plan_loaded["artifact"] is not None:
            inputs["bsr_plan"] = b_plan_loaded["artifact"]
        pose_report = compare_implant_poses(d_plan_loaded, b_plan_loaded)

        for fdi in pose_report["matched_fdi_sites"]:
            b_slv = b_plan_loaded["sites_by_fdi"][fdi].get("sleeve")
            d_slv = d_plan_loaded["sites_by_fdi"][fdi].get("sleeve")
            chosen = b_slv if b_slv is not None else d_slv
            if chosen is not None:
                inferred_sleeves.append(chosen)

    mesh_report: Optional[Dict[str, Any]] = None
    if dibix_stl is not None and bsr_stl is not None:
        d_v, d_f, d_art = read_stl_mesh(dibix_stl, role="dibix_stl")
        b_v, b_f, b_art = read_stl_mesh(bsr_stl, role="bsr_stl")
        if d_art is not None:
            inputs["dibix_stl"] = d_art
        if b_art is not None:
            inputs["bsr_stl"] = b_art
        effective_sleeves = (
            sleeve_specs
            if sleeve_specs is not None
            else (inferred_sleeves if len(inferred_sleeves) > 0 else None)
        )
        mesh_report = compare_guide_meshes(
            (d_v, d_f),
            (b_v, b_f),
            sample_spacing_mm=sample_spacing_mm,
            sleeve_specs=effective_sleeves,
        )

    timing_report: Optional[Dict[str, Any]] = None
    if timings is not None:
        if isinstance(timings, (str, os.PathLike)):
            inputs["timings"] = _file_artifact_digest(Path(timings), "timings")
        timing_report = compare_timings(timings)

    physical_report: Optional[Dict[str, Any]] = None
    if physical_log is not None:
        if isinstance(physical_log, (str, os.PathLike)):
            inputs["physical_log"] = _file_artifact_digest(Path(physical_log), "physical_log")
        physical_report = evaluate_physical_fit_log(
            physical_log,
            max_abs_bore_id_error_mm=max_abs_bore_id_error_mm,
            min_sleeve_torque_ncm=min_sleeve_torque_ncm,
            max_optical_scan_rms_mm=max_optical_scan_rms_mm,
        )

    report: Dict[str, Any] = {
        "schema": BENCHMARK_SCHEMA_ID,
        "disclaimer": BENCHMARK_DISCLAIMER_STAMP,
        "research_notice": RESEARCH_ONLY_NOTICE,
        "evidence_tier": "ESTIMATED",
        "coordinate_frame": "CBCT_LPS",
        "units": "mm",
        "generated_utc": _utc_now_iso(),
        "case_label": clean_case_label,
        "inputs": inputs,
        "implant_pose_comparison": pose_report,
        "guide_mesh_comparison": mesh_report,
        "timing_comparison": timing_report,
        "physical_fit_verification": physical_report,
    }
    assert_zero_phi_and_paths(report)
    return report


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Side-by-side DIBIX Implant vs Blue Sky Plan (BSR) technical benchmark "
            "and physical 3D-print verification kit (DoD #11 & DoD #12)."
        )
    )
    parser.add_argument("--dibix-stl", type=Path, default=None, help="DIBIX guide STL file or export directory.")
    parser.add_argument("--bsr-stl", type=Path, default=None, help="Blue Sky Plan reference guide STL file.")
    parser.add_argument("--dibix-plan", type=Path, default=None, help="DIBIX implant plan JSON or export directory.")
    parser.add_argument("--bsr-plan", type=Path, default=None, help="Blue Sky Plan reference implant pose JSON.")
    parser.add_argument("--timings", type=Path, default=None, help="Per-stage DIBIX vs BSR timings CSV or JSON.")
    parser.add_argument("--physical-log", type=Path, default=None, help="Physical 3D-print cast fit CSV or JSON.")
    parser.add_argument("--out-json", type=Path, default=None, help="Output path for zero-PHI JSON benchmark report.")
    parser.add_argument("--out-md", type=Path, default=None, help="Output path for zero-PHI Markdown summary report.")
    parser.add_argument("--case-label", type=str, default=None, help="Optional pseudonymous benchmark case ID.")
    parser.add_argument(
        "--sample-spacing-mm",
        type=float,
        default=DEFAULT_SAMPLE_SPACING_MM,
        help="Target barycentric surface sample spacing in mm (default: 0.20).",
    )
    parser.add_argument(
        "--max-bore-id-error-mm",
        type=float,
        default=DEFAULT_MAX_BORE_ID_ERROR_MM,
        help="Max allowed absolute printed bore inner diameter error in mm (default: 0.10).",
    )
    parser.add_argument(
        "--min-sleeve-torque-ncm",
        type=float,
        default=DEFAULT_MIN_SLEEVE_TORQUE_NCM,
        help="Min sleeve press-fit retention torque in N*cm when torque is logged (default: 5.0).",
    )
    parser.add_argument(
        "--max-optical-rms-mm",
        type=float,
        default=DEFAULT_MAX_OPTICAL_RMS_MM,
        help="Max optical scan surface RMS deviation in mm when logged (default: 0.15).",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        report = run_benchmark(
            dibix_stl=args.dibix_stl,
            bsr_stl=args.bsr_stl,
            dibix_plan=args.dibix_plan,
            bsr_plan=args.bsr_plan,
            timings=args.timings,
            physical_log=args.physical_log,
            case_label=args.case_label,
            sample_spacing_mm=args.sample_spacing_mm,
            max_abs_bore_id_error_mm=args.max_bore_id_error_mm,
            min_sleeve_torque_ncm=args.min_sleeve_torque_ncm,
            max_optical_scan_rms_mm=args.max_optical_rms_mm,
        )
        assert_zero_phi_and_paths(report)
        serialized_json = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
        if _HOST_PATH_SCRUB_RE.search(serialized_json):
            raise BenchmarkError("report: host path detected in serialized JSON")
        md_text = render_markdown_report(report)

        # Pre-validate both output targets before writing either (no partial output pair).
        if args.out_json is not None:
            _assert_not_symlink_output(args.out_json, "out_json")
        if args.out_md is not None:
            _assert_not_symlink_output(args.out_md, "out_md")
        if args.out_json is not None and args.out_md is not None:
            if args.out_json.resolve() == args.out_md.resolve():
                raise BenchmarkError("out_json and out_md must refer to distinct files")

        if args.out_json is not None:
            _atomic_write_utf8(args.out_json, serialized_json, role="out_json")
        if args.out_md is not None:
            _atomic_write_utf8(args.out_md, md_text, role="out_md")
        if args.out_json is None and args.out_md is None:
            sys.stdout.write(serialized_json)
        return 0
    except BenchmarkError as exc:
        safe_msg = scrub_host_paths(str(exc))
        sys.stderr.write(f"error: {safe_msg}\n")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
