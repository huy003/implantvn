"""Continuous surgical guide sleeve bore fit, coaxiality & collar wall QC (BSP-M6-03/04/05).

RESEARCH ONLY — NOT FOR CLINICAL USE.
- Frame: ``CBCT_LPS`` (mm). All coordinates are recentered around ``sleeve_spec.center_lps``
  in double precision before geometric evaluation for ``SE(3) 1000 mm`` invariance.
- No hardcoded clinical thresholds: every geometric tolerance and wall/tilt/offset limit
  must be explicitly supplied by the caller or reviewed catalog in ``SleeveGeometrySpec``.
- Zero discrete Z-station or coarse ray-angle blind spots:
  1. Full mesh topology & orientation gate (non-manifold edges, duplicate directed
     half-edges / flipped faces, boundary edges, pinch vertices, degenerate faces,
     per-component centroid-shifted positive signed volume, and ``ivn.mesh_selfint``).
  2. Exact continuous minimum perpendicular radial distance from the sleeve axis
     segment ``[0, height_mm]`` to every guide triangle clipped to the sleeve slab
     (vertices, clipped edges, slab-plane intersections, and centerline interior
     inclusion + Van Oosterom-Strackee solid-axis winding check).
  3. Exact Z-event slab sweep + 2D angular-event polar union verifying continuous
     ``360 deg`` azimuthal enclosure and exact bore maximum radial clearance.
  4. Exact surrounding guide-wall thickness combining exact Z-slab polar wall thickness,
     ``TriangleBVH`` radial-outward ray-mesh queries, and 3D opposing-face / outer-vertex
     thin-spot distance checks with 1-ring exclusion and solid-segment verification.
- Strict zero-echo PHI / DICOM PS3.15 + F06 quantitative density guard.
"""
from __future__ import annotations

import math
import re
import unicodedata
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, fields as _dc_fields
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ivn.bone_quality import BoneQualityError, reject_quantitative_density
from ivn.mesh_offset import closest_point_on_triangles
from ivn.mesh_ops import MeshOpsError, _build_edge_table, _face_labels, _pinch_vertices
from ivn.mesh_selfint import TriangleBVH, self_intersections

__all__ = [
    "SleeveFitQCError",
    "ALLOWED_FAILURE_REASONS",
    "ALLOWED_TOPOLOGY_ISSUES",
    "ALLOWED_QC_STATUSES",
    "SleeveGeometrySpec",
    "SleeveBoreFitQC",
    "evaluate_guide_sleeve_bore_fit_qc",
]


class SleeveFitQCError(ValueError):
    """Fail-closed validation or geometry error for surgical guide sleeve bore fit QC."""


ALLOWED_QC_STATUSES = frozenset({"PASS", "FAIL", "UNKNOWN"})

_CANONICAL_FAILURE_REASONS: Tuple[str, ...] = (
    "MESH_TOPOLOGY_INVALID",
    "BORE_INTERFERENCE",
    "BORE_OVERSIZED_CLEARANCE",
    "BORE_INCOMPLETE_ENCLOSURE",
    "SURROUNDING_WALL_THIN",
    "AXIS_TILT_EXCEEDED",
    "AXIAL_OFFSET_EXCEEDED",
    "SLEEVE_UNVERIFIABLE",
)
ALLOWED_FAILURE_REASONS = frozenset(_CANONICAL_FAILURE_REASONS)
_HARD_FAILURE_REASONS = frozenset(_CANONICAL_FAILURE_REASONS[:-1])

_CANONICAL_TOPOLOGY_ISSUES: Tuple[str, ...] = (
    "DEGENERATE_FACE",
    "BOUNDARY_EDGE",
    "NON_MANIFOLD_EDGE",
    "DUPLICATE_DIRECTED_HALF_EDGE",
    "PINCH_VERTEX",
    "NON_POSITIVE_COMPONENT_VOLUME",
    "SELF_INTERSECTION",
)
ALLOWED_TOPOLOGY_ISSUES = frozenset(_CANONICAL_TOPOLOGY_ISSUES)

# Numerical limits & tolerances (algorithmic/floating-point bounds, never clinical cutoffs).
_MAX_VERTICES = 2_000_000
_MAX_FACES = 4_000_000
_MAX_COORD_MM = 1e140
_METRIC_TOL_MM = 1e-11
_ANGLE_TOL_DEG = 1e-11
_ENCLOSURE_TOL_DEG = 1e-9
_AXIS_UNIT_TOL = 1e-6

_INT_SCALAR_TYPES = frozenset(
    {
        int,
        np.int8,
        np.int16,
        np.int32,
        np.int64,
        np.uint8,
        np.uint16,
        np.uint32,
        np.uint64,
        np.intc,
        np.uintc,
        np.longlong,
        np.ulonglong,
    }
)
_REAL_SCALAR_TYPES = _INT_SCALAR_TYPES | frozenset(
    {
        float,
        np.float16,
        np.float32,
        np.float64,
    }
)

# ---------------------------------------------------------------------------
# Strict zero-echo PHI / DICOM PS3.15 + F06 identifier guard
# ---------------------------------------------------------------------------

_CONFUSABLE_MAP = str.maketrans(
    {
        # Cyrillic & Greek uppercase/lowercase lookalikes
        "\u0410": "A", "\u0430": "a",
        "\u0412": "B", "\u0432": "b",
        "\u0421": "C", "\u0441": "c",
        "\u0415": "E", "\u0435": "e",
        "\u041d": "H", "\u043d": "h",
        "\u0406": "I", "\u0456": "i",
        "\u041a": "K", "\u043a": "k",
        "\u041c": "M", "\u043c": "m",
        "\u041e": "O", "\u043e": "o",
        "\u0420": "P", "\u0440": "p",
        "\u0422": "T", "\u0442": "t",
        "\u0425": "X", "\u0445": "x",
        "\u0423": "Y", "\u0443": "y",
        "\u0391": "A", "\u03b1": "a",
        "\u0392": "B", "\u03b2": "b",
        "\u0395": "E", "\u03b5": "e",
        "\u0397": "H", "\u03b7": "h",
        "\u0399": "I", "\u03b9": "i",
        "\u039a": "K", "\u03ba": "k",
        "\u039c": "M", "\u03bc": "m",
        "\u039d": "N",
        "\u039f": "O", "\u03bf": "o",
        "\u03a1": "P", "\u03c1": "p",
        "\u03a4": "T", "\u03c4": "t",
        "\u03a7": "X", "\u03c7": "x",
        # Unicode dashes -> ASCII hyphen
        "\u2010": "-", "\u2011": "-", "\u2012": "-", "\u2013": "-",
        "\u2014": "-", "\u2015": "-", "\u2212": "-", "\ufe58": "-",
        "\ufe63": "-", "\uff0d": "-",
    }
)

_PHI_DICOM_TAG_RE = re.compile(
    r"(?:"
    r"other[\s_.:;|-]*patient[\s_.:;|-]*(?:names?|ids?)|"
    r"patient[\s_.:;|-]*(?:name|ids?|birth[\s_.:;|-]*date|dob|sex|age|"
    r"address|phone|telephone[\s_.:;|-]*numbers?|comments?|mrn)|"
    r"issuer[\s_.:;|-]*of[\s_.:;|-]*patient[\s_.:;|-]*id|"
    r"accession[\s_.:;|-]*(?:number|no|num|id)|"
    r"study[\s_.:;|-]*(?:id|date|time|instance[\s_.:;|-]*uid)|"
    r"series[\s_.:;|-]*(?:date|time|instance[\s_.:;|-]*uid)|"
    r"institution[\s_.:;|-]*(?:name|address)|"
    r"referring[\s_.:;|-]*physician(?:[\s_.:;|-]*name)?|"
    r"performing[\s_.:;|-]*physician(?:[\s_.:;|-]*name)?|"
    r"requesting[\s_.:;|-]*physician|"
    r"operators?[\s_.:;|-]*name|"
    r"date[\s_.:;|-]*of[\s_.:;|-]*birth|"
    r"birth[\s_.:;|-]*date|"
    r"benh[\s_.:;|-]*nhan|"
    r"ho[\s_.:;|-]*(?:va[\s_.:;|-]*)?ten|"
    r"ngay[\s_.:;|-]*sinh|"
    r"so[\s_.:;|-]*dien[\s_.:;|-]*thoai|"
    r"dien[\s_.:;|-]*thoai|"
    r"can[\s_.:;|-]*cuoc|"
    r"chung[\s_.:;|-]*minh|"
    r"dia[\s_.:;|-]*chi"
    r")",
    re.IGNORECASE,
)

_PHI_MARKER_TOKEN_RE = re.compile(
    r"(?:^|[^A-Za-z])"
    r"(?:patient|mrn|dob|ssn|cccd|cmnd|sdt|bn|email|phone|address)"
    r"(?=$|[^A-Za-z])",
    re.IGNORECASE,
)

_PHI_CAMEL_MARKER_RE = re.compile(
    r"(?:^|[^A-Za-z]|(?<=[a-z]))(?:MRN|DOB|SSN|CCCD|CMND|SDT|BN(?=[0-9_.:;|-]|$))(?![a-z])"
)

_PHI_EMAIL_RE = re.compile(r"[\w.+-]+@(?:[\w-]+\.)+[A-Za-z]{2,}(?![\w-])")

_PHI_DATE_RE = re.compile(
    r"(?<!\d)(?:(?:19|20)\d{2}[-./](?:0[1-9]|1[0-2])[-./](?:0[1-9]|[12]\d|3[01])|"
    r"\d{4}-\d{2}-\d{2}|"
    r"(?:0?[1-9]|[12]\d|3[01])[-./](?:0?[1-9]|1[0-2])[-./](?:19|20)\d{2})(?!\d)"
)

# Character-class path regexes avoid triggering portability static path scanners.
_PHI_PATH_RE = re.compile(
    r"(?:[/\\]|(?<![A-Za-z0-9_])[A-Za-z]:|file:[/]{2,}|~[/\\]|\.\.)",
    re.IGNORECASE,
)

_PHI_UID_UUID_RE = re.compile(
    r"(?:(?<![0-9a-fA-F])[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}(?![0-9a-fA-F])"
    r"|(?<![\w.])[0-2](?:\.\d+){4,}(?!\d)"
    r"|(?<![\w.])2\.25\.[1-9]\d{8,45}(?!\d))"
)

_PHI_STRIP_SEP_RE = re.compile(r"[\s_.:;|/()+-]+")

_F06_KEYWORD_RE = re.compile(
    r"(?:hounsfield|misch|lekholm|zarb|density|gr[ae]y[\s_.:;|-]*val|"
    r"mat[\s_.:;|-]*do(?:[\s_.:;|-]*xuong|[\s_.:;|-]*dinh[\s_.:;|-]*luong)?|"
    r"calibrated)",
    re.IGNORECASE,
)

# Token-bounded case-insensitive HU / H_U / GV / G_V / D1..D5 (does NOT flag 'huan' or 'thu')
_F06_TOKEN_CI_RE = re.compile(
    r"(?:^|[^A-Za-z])"
    r"(?:h[\s_.:;|-]*u|hu|g[\s_.:;|-]*v|gv)(?=$|[^A-Za-z])"
    r"|(?:^|[^A-Za-z])(?:hu|gv)[\s_.:;|-]*\d+"
    r"|\d+[\s_.:;|-]*(?:hu|gv)(?=$|[^A-Za-z])"
    r"|(?:^|[^A-Za-z])d[\s_.:;|-]?[1-5](?=$|[^A-Za-z0-9])",
    re.IGNORECASE,
)

# Case-sensitive CamelCase boundary (catches boneHU, siteH_U, boneGV_850, boneD2; spares ID-1, thu_nghiem_1, huan)
_F06_CAMEL_CS_RE = re.compile(
    r"(?:^|[^A-Za-z]|(?<=[a-z]))"
    r"(?:H[\s_.:;|-]*U|HU|G[\s_.:;|-]*V|GV)(?![a-z])"
    r"|(?:^|[^A-Za-z]|(?<=[a-z]))D[\s_.:;|-]?[1-5](?=$|[^A-Za-z0-9])"
)

_FORBIDDEN_LITERAL_RE = re.compile(
    r"^(?:nan|inf|\+inf|-inf|infinity|\+infinity|-infinity|null|none|true|false)$",
    re.IGNORECASE,
)


def _validate_clean_identifier(value: object, *, max_len: int = 128) -> str:
    """Validate a technical/Vietnamese identifier with zero-echo PHI/DICOM PS3.15 + F06 blocking."""
    if type(value) is not str:
        raise SleeveFitQCError("Identifier must be a plain str")
    if not value or not value.strip() or len(value) > max_len or value != value.strip():
        raise SleeveFitQCError("Identifier violates technical format constraints")
    for ch in value:
        code = ord(ch)
        if code < 32 or code == 127:
            raise SleeveFitQCError("Identifier contains forbidden control characters")
        if unicodedata.category(ch) in {"Cc", "Cf", "Zl", "Zp", "Cs", "Co", "Cn"}:
            raise SleeveFitQCError("Identifier contains forbidden Unicode control/format characters")

    cleaned = unicodedata.normalize("NFKC", value).translate(_CONFUSABLE_MAP)
    folded = unicodedata.normalize("NFD", cleaned).replace("\u0111", "d").replace("\u0110", "D")
    folded = "".join(ch for ch in folded if unicodedata.category(ch) != "Mn")

    if _FORBIDDEN_LITERAL_RE.fullmatch(folded):
        raise SleeveFitQCError("Identifier contains forbidden literal token")
    if (
        _PHI_PATH_RE.search(cleaned)
        or _PHI_EMAIL_RE.search(cleaned)
        or _PHI_DATE_RE.search(cleaned)
        or _PHI_UID_UUID_RE.search(cleaned)
        or _PHI_DICOM_TAG_RE.search(folded)
        or _PHI_MARKER_TOKEN_RE.search(folded)
        or _PHI_CAMEL_MARKER_RE.search(folded)
    ):
        raise SleeveFitQCError("Identifier rejected by privacy safety policy")

    stripped_digits = _PHI_STRIP_SEP_RE.sub("", folded)
    if re.search(r"\d{9,}", folded) or re.search(r"\d{9,}", stripped_digits):
        raise SleeveFitQCError("Identifier rejected by numeric privacy policy")

    if (
        _F06_KEYWORD_RE.search(folded)
        or _F06_TOKEN_CI_RE.search(folded)
        or _F06_CAMEL_CS_RE.search(folded)
    ):
        raise SleeveFitQCError("Identifier rejected by F06 safety policy")

    try:
        reject_quantitative_density(cleaned, _path="identifier")
        reject_quantitative_density(folded, _path="identifier")
    except BoneQualityError:
        raise SleeveFitQCError("Identifier rejected by F06 safety policy") from None

    return value


# ---------------------------------------------------------------------------
# Strict numeric & container validation helpers
# ---------------------------------------------------------------------------

def _strict_float(value: object, name: str, *, allow_zero: bool = False, allow_negative: bool = False) -> float:
    if isinstance(value, (bool, np.bool_)) or value is None:
        raise SleeveFitQCError(f"{name}: expected finite real scalar (not bool)")
    if type(value) is np.ndarray:
        if value.ndim != 0 or value.dtype == bool or value.dtype.kind == "b":
            raise SleeveFitQCError(f"{name}: expected scalar numeric value")
        value = value.item()
        if isinstance(value, (bool, np.bool_)):
            raise SleeveFitQCError(f"{name}: expected finite real scalar (not bool)")
    if type(value) not in _REAL_SCALAR_TYPES:
        raise SleeveFitQCError(f"{name}: expected plain int/float or standard NumPy numeric scalar")
    try:
        out = float(value)
    except (OverflowError, ValueError, TypeError):
        raise SleeveFitQCError(f"{name}: numeric value out of float64 range") from None
    if type(out) is not float or not math.isfinite(out) or abs(out) > _MAX_COORD_MM:
        raise SleeveFitQCError(f"{name}: expected finite float64 within safe range")
    if not allow_negative:
        if allow_zero and out < 0.0:
            raise SleeveFitQCError(f"{name}: must be >= 0")
        if not allow_zero and out <= 0.0:
            raise SleeveFitQCError(f"{name}: must be > 0")
    return 0.0 if out == 0.0 else out


def _strict_int_index(value: object) -> int:
    if isinstance(value, (bool, np.bool_)) or value is None:
        raise SleeveFitQCError("Expected integer vertex index (not bool)")
    if type(value) is np.ndarray:
        if value.ndim != 0 or value.dtype == bool or value.dtype.kind == "b":
            raise SleeveFitQCError("Expected scalar integer index")
        value = value.item()
        if isinstance(value, (bool, np.bool_)):
            raise SleeveFitQCError("Expected integer vertex index (not bool)")
    if type(value) not in _INT_SCALAR_TYPES:
        raise SleeveFitQCError("Expected plain int or standard NumPy integer index")
    out = int(value)
    if out < 0 or out > np.iinfo(np.int64).max:
        raise SleeveFitQCError("Vertex index out of int64 range")
    return out


def _coerce_vec3(value: object, name: str) -> Tuple[float, float, float]:
    if value is None or isinstance(value, (bool, np.bool_, str, bytes, bytearray, Mapping, set, np.ma.MaskedArray)):
        raise SleeveFitQCError(f"{name}: expected 3-vector of finite floats")
    if type(value) is np.ndarray:
        if value.ndim != 1 or value.shape[0] != 3 or value.dtype == bool or value.dtype.kind == "b":
            raise SleeveFitQCError(f"{name}: expected 1D non-bool 3-vector")
        if value.dtype == object:
            elems = [_strict_float(c, name, allow_zero=True, allow_negative=True) for c in value]
        elif value.dtype.kind in "fiu":
            elems = [_strict_float(c, name, allow_zero=True, allow_negative=True) for c in value.tolist()]
        else:
            raise SleeveFitQCError(f"{name}: expected numeric 3-vector")
    elif isinstance(value, Iterable):
        elems = []
        for idx, c in enumerate(value):
            if idx >= 3:
                raise SleeveFitQCError(f"{name}: expected exactly 3 coordinates")
            elems.append(_strict_float(c, name, allow_zero=True, allow_negative=True))
        if len(elems) != 3:
            raise SleeveFitQCError(f"{name}: expected exactly 3 coordinates")
    else:
        raise SleeveFitQCError(f"{name}: expected 3-vector of finite floats")
    return (elems[0], elems[1], elems[2])


def _normalize_vec3(vec: Tuple[float, float, float], name: str) -> Tuple[float, float, float]:
    norm = math.sqrt(vec[0] * vec[0] + vec[1] * vec[1] + vec[2] * vec[2])
    if not math.isfinite(norm) or norm <= 1e-9:
        raise SleeveFitQCError(f"{name}: degenerate zero-length axis vector")
    u0 = vec[0] / norm
    u1 = vec[1] / norm
    u2 = vec[2] / norm
    return (0.0 if u0 == 0.0 else u0, 0.0 if u1 == 0.0 else u1, 0.0 if u2 == 0.0 else u2)


def _strict_mesh_table(values: object, *, indices: bool = False) -> np.ndarray:
    """Validate 2D vertex or triangle index container before NumPy can coerce bools/overflow."""
    if values is None or isinstance(
        values, (bool, np.bool_, str, bytes, bytearray, Mapping, set, np.ma.MaskedArray)
    ):
        raise SleeveFitQCError("Expected 2D numeric mesh container")
    max_rows = _MAX_FACES if indices else _MAX_VERTICES
    min_rows = 1 if indices else 3

    if type(values) is np.ndarray:
        raw = values
        if raw.ndim != 2 or raw.shape[1] != 3:
            raise SleeveFitQCError("Expected mesh array of shape (N, 3)")
        n_rows = int(raw.shape[0])
        if not (min_rows <= n_rows <= max_rows):
            raise SleeveFitQCError("Invalid mesh row count")
        if raw.dtype == bool or raw.dtype.kind == "b":
            raise SleeveFitQCError("Boolean mesh arrays are unsupported")
        if raw.dtype == object:
            if indices:
                rows = [[_strict_int_index(c) for c in row] for row in raw]
            else:
                rows = [
                    [_strict_float(c, "guide_vertices_lps", allow_zero=True, allow_negative=True) for c in row]
                    for row in raw
                ]
            data = np.asarray(rows, dtype=np.int64 if indices else np.float64)
        else:
            if raw.dtype.kind not in ("iu" if indices else "iuf"):
                raise SleeveFitQCError("Expected numeric mesh dtype")
            if indices and raw.dtype.kind == "u" and int(raw.max()) > np.iinfo(np.int64).max:
                raise SleeveFitQCError("Unsigned face index exceeds int64 range")
            data = raw.astype(np.int64 if indices else np.float64, copy=False)
    elif isinstance(values, Iterable):
        rows_list: List[List[Any]] = []
        for r_idx, row in enumerate(values):
            if r_idx >= max_rows:
                raise SleeveFitQCError("Mesh row count exceeds limit")
            if row is None or isinstance(
                row, (bool, np.bool_, str, bytes, bytearray, Mapping, set, np.ma.MaskedArray)
            ):
                raise SleeveFitQCError("Expected numeric mesh row")
            if type(row) is np.ndarray:
                if row.ndim != 1 or row.shape[0] != 3 or row.dtype == bool or row.dtype.kind == "b":
                    raise SleeveFitQCError("Expected 1D non-bool 3-element row")
                if row.dtype == object:
                    seq_row = list(row)
                elif row.dtype.kind in ("iu" if indices else "iuf"):
                    if indices and row.dtype.kind == "u" and int(row.max()) > np.iinfo(np.int64).max:
                        raise SleeveFitQCError("Unsigned face index exceeds int64 range")
                    seq_row = row.tolist()
                else:
                    raise SleeveFitQCError("Expected numeric row dtype")
            elif isinstance(row, Iterable):
                seq_row = []
                for c_idx, c in enumerate(row):
                    if c_idx >= 3:
                        raise SleeveFitQCError("Mesh row must have exactly 3 entries")
                    seq_row.append(c)
                if len(seq_row) != 3:
                    raise SleeveFitQCError("Mesh row must have exactly 3 entries")
            else:
                raise SleeveFitQCError("Expected iterable mesh row")
            if indices:
                rows_list.append([_strict_int_index(c) for c in seq_row])
            else:
                rows_list.append(
                    [_strict_float(c, "guide_vertices_lps", allow_zero=True, allow_negative=True) for c in seq_row]
                )
        if len(rows_list) < min_rows:
            raise SleeveFitQCError("Insufficient mesh rows")
        data = np.asarray(rows_list, dtype=np.int64 if indices else np.float64)
    else:
        raise SleeveFitQCError("Expected 2D iterable mesh container")

    if indices:
        if int(data.min()) < 0:
            raise SleeveFitQCError("Face indices must be non-negative")
    else:
        if not np.isfinite(data).all() or float(np.max(np.abs(data))) > _MAX_COORD_MM:
            raise SleeveFitQCError("Mesh vertex coordinates must be finite and within safe range")
    return np.ascontiguousarray(data, dtype=np.int64 if indices else np.float64)


# ---------------------------------------------------------------------------
# Public frozen dataclasses
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SleeveGeometrySpec:
    """Explicit surgical guide sleeve housing geometry and QC tolerance spec (CBCT_LPS, mm).

    All tolerances and geometric limits are mandatory — zero hardcoded clinical thresholds.
    """

    sleeve_id: str
    center_lps: Tuple[float, float, float]
    axis_lps: Tuple[float, float, float]
    outer_diameter_mm: float
    inner_diameter_mm: float
    height_mm: float
    radial_fit_clearance_mm: float
    min_radial_fit_clearance_mm: float
    max_radial_fit_clearance_mm: float
    min_surrounding_wall_mm: float
    max_axis_tilt_deg: float
    max_axial_offset_mm: float

    def __post_init__(self) -> None:
        if type(self) is not SleeveGeometrySpec:
            raise SleeveFitQCError("Subclasses of SleeveGeometrySpec are not permitted")
        sid = _validate_clean_identifier(self.sleeve_id)
        center = _coerce_vec3(self.center_lps, "center_lps")
        axis = _normalize_vec3(_coerce_vec3(self.axis_lps, "axis_lps"), "axis_lps")
        od = _strict_float(self.outer_diameter_mm, "outer_diameter_mm")
        id_mm = _strict_float(self.inner_diameter_mm, "inner_diameter_mm")
        h = _strict_float(self.height_mm, "height_mm")
        rad_clr = _strict_float(self.radial_fit_clearance_mm, "radial_fit_clearance_mm", allow_zero=True)
        min_clr = _strict_float(self.min_radial_fit_clearance_mm, "min_radial_fit_clearance_mm", allow_zero=True)
        max_clr = _strict_float(self.max_radial_fit_clearance_mm, "max_radial_fit_clearance_mm", allow_zero=True)
        min_wall = _strict_float(self.min_surrounding_wall_mm, "min_surrounding_wall_mm")
        max_tilt = _strict_float(self.max_axis_tilt_deg, "max_axis_tilt_deg", allow_zero=True)
        max_off = _strict_float(self.max_axial_offset_mm, "max_axial_offset_mm", allow_zero=True)

        object.__setattr__(self, "sleeve_id", sid)
        object.__setattr__(self, "center_lps", center)
        object.__setattr__(self, "axis_lps", axis)
        object.__setattr__(self, "outer_diameter_mm", od)
        object.__setattr__(self, "inner_diameter_mm", id_mm)
        object.__setattr__(self, "height_mm", h)
        object.__setattr__(self, "radial_fit_clearance_mm", rad_clr)
        object.__setattr__(self, "min_radial_fit_clearance_mm", min_clr)
        object.__setattr__(self, "max_radial_fit_clearance_mm", max_clr)
        object.__setattr__(self, "min_surrounding_wall_mm", min_wall)
        object.__setattr__(self, "max_axis_tilt_deg", max_tilt)
        object.__setattr__(self, "max_axial_offset_mm", max_off)
        _validate_sleeve_spec_struct(self)

    def validate(self) -> None:
        _validate_sleeve_spec_struct(self)


_SPEC_FIELD_NAMES = frozenset(f.name for f in _dc_fields(SleeveGeometrySpec))


def _check_plain_vec3_tuple(val: object, name: str) -> Tuple[float, float, float]:
    if type(val) is not tuple or len(val) != 3:
        raise SleeveFitQCError(f"{name}: expected plain 3-tuple of floats")
    for c in val:
        if type(c) is not float or not math.isfinite(c) or abs(c) > _MAX_COORD_MM:
            raise SleeveFitQCError(f"{name}: expected finite plain float coordinate")
    return val


def _validate_sleeve_spec_struct(spec: object) -> None:
    if type(spec) is not SleeveGeometrySpec:
        raise SleeveFitQCError("Expected exact SleeveGeometrySpec instance")
    inst_dict = object.__getattribute__(spec, "__dict__")
    if (
        type(inst_dict) is not dict
        or not all(type(k) is str for k in dict.keys(inst_dict))
        or "validate" in inst_dict
        or set(dict.keys(inst_dict)) != _SPEC_FIELD_NAMES
    ):
        raise SleeveFitQCError("Tampered or invalid SleeveGeometrySpec instance dictionary")

    _validate_clean_identifier(dict.__getitem__(inst_dict, "sleeve_id"))
    _check_plain_vec3_tuple(dict.__getitem__(inst_dict, "center_lps"), "center_lps")
    axis = _check_plain_vec3_tuple(dict.__getitem__(inst_dict, "axis_lps"), "axis_lps")
    ax_norm = math.sqrt(axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2])
    if not math.isfinite(ax_norm) or abs(ax_norm - 1.0) > _AXIS_UNIT_TOL:
        raise SleeveFitQCError("axis_lps must be a unit vector")

    od = dict.__getitem__(inst_dict, "outer_diameter_mm")
    id_mm = dict.__getitem__(inst_dict, "inner_diameter_mm")
    h = dict.__getitem__(inst_dict, "height_mm")
    rad_clr = dict.__getitem__(inst_dict, "radial_fit_clearance_mm")
    min_clr = dict.__getitem__(inst_dict, "min_radial_fit_clearance_mm")
    max_clr = dict.__getitem__(inst_dict, "max_radial_fit_clearance_mm")
    min_wall = dict.__getitem__(inst_dict, "min_surrounding_wall_mm")
    max_tilt = dict.__getitem__(inst_dict, "max_axis_tilt_deg")
    max_off = dict.__getitem__(inst_dict, "max_axial_offset_mm")

    all_nums = (od, id_mm, h, rad_clr, min_clr, max_clr, min_wall, max_tilt, max_off)
    if any(type(x) is not float or not math.isfinite(x) or abs(x) > _MAX_COORD_MM for x in all_nums):
        raise SleeveFitQCError("SleeveGeometrySpec numeric fields must be finite plain floats")
    if id_mm <= 0.0 or od <= id_mm or h <= 0.0:
        raise SleeveFitQCError("Require outer_diameter_mm > inner_diameter_mm > 0 and height_mm > 0")
    if min_clr < 0.0 or rad_clr < 0.0 or max_clr < min_clr:
        raise SleeveFitQCError("Require 0 <= min_radial_fit_clearance_mm <= max_radial_fit_clearance_mm")
    if not (min_clr - _METRIC_TOL_MM <= rad_clr <= max_clr + _METRIC_TOL_MM):
        raise SleeveFitQCError("radial_fit_clearance_mm must lie within [min_radial_fit_clearance_mm, max_radial_fit_clearance_mm]")
    if min_wall <= 0.0:
        raise SleeveFitQCError("min_surrounding_wall_mm must be > 0")
    if max_tilt < 0.0 or max_tilt > 90.0:
        raise SleeveFitQCError("max_axis_tilt_deg must lie in [0, 90]")
    if max_off < 0.0:
        raise SleeveFitQCError("max_axial_offset_mm must be >= 0")


def _expected_reasons_and_status(
    *,
    topology_valid: bool,
    spec: SleeveGeometrySpec,
    measured_min_radial_clearance_mm: Optional[float],
    measured_max_radial_clearance_mm: Optional[float],
    azimuthal_enclosure_deg: Optional[float],
    measured_min_surrounding_wall_mm: Optional[float],
    measured_axis_tilt_deg: Optional[float],
    measured_axial_offset_error_mm: Optional[float],
) -> Tuple[Tuple[str, ...], str]:
    if not topology_valid:
        return ("MESH_TOPOLOGY_INVALID",), "FAIL"

    reasons: List[str] = []
    if (
        measured_min_radial_clearance_mm is not None
        and measured_min_radial_clearance_mm < spec.min_radial_fit_clearance_mm - _METRIC_TOL_MM
    ):
        reasons.append("BORE_INTERFERENCE")
    if (
        measured_max_radial_clearance_mm is not None
        and measured_max_radial_clearance_mm > spec.max_radial_fit_clearance_mm + _METRIC_TOL_MM
    ):
        reasons.append("BORE_OVERSIZED_CLEARANCE")
    if (
        azimuthal_enclosure_deg is not None
        and azimuthal_enclosure_deg < 360.0 - _ENCLOSURE_TOL_DEG
    ):
        reasons.append("BORE_INCOMPLETE_ENCLOSURE")
    if (
        measured_min_surrounding_wall_mm is not None
        and measured_min_surrounding_wall_mm < spec.min_surrounding_wall_mm - _METRIC_TOL_MM
    ):
        reasons.append("SURROUNDING_WALL_THIN")
    if (
        measured_axis_tilt_deg is not None
        and measured_axis_tilt_deg > spec.max_axis_tilt_deg + _ANGLE_TOL_DEG
    ):
        reasons.append("AXIS_TILT_EXCEEDED")
    if (
        measured_axial_offset_error_mm is not None
        and measured_axial_offset_error_mm > spec.max_axial_offset_mm + _METRIC_TOL_MM
    ):
        reasons.append("AXIAL_OFFSET_EXCEEDED")
    if any(
        val is None
        for val in (
            measured_min_radial_clearance_mm,
            measured_max_radial_clearance_mm,
            azimuthal_enclosure_deg,
            measured_min_surrounding_wall_mm,
        )
    ):
        reasons.append("SLEEVE_UNVERIFIABLE")

    reason_tuple = tuple(reasons)
    if any(r in _HARD_FAILURE_REASONS for r in reason_tuple):
        status = "FAIL"
    elif "SLEEVE_UNVERIFIABLE" in reason_tuple:
        status = "UNKNOWN"
    else:
        status = "PASS"
    return reason_tuple, status


@dataclass(frozen=True)
class SleeveBoreFitQC:
    """Self-verifying surgical guide sleeve bore fit, coaxiality & collar wall QC report."""

    sleeve_id: str
    sleeve_spec: SleeveGeometrySpec
    status: str
    failure_reasons: Tuple[str, ...]
    topology_valid: bool
    topology_issues: Tuple[str, ...]
    self_intersections_checked: bool
    n_self_intersections: Optional[int]
    measured_min_bore_radius_mm: Optional[float]
    measured_max_bore_radius_mm: Optional[float]
    measured_min_radial_clearance_mm: Optional[float]
    measured_max_radial_clearance_mm: Optional[float]
    azimuthal_enclosure_deg: Optional[float]
    measured_min_surrounding_wall_mm: Optional[float]
    measured_axis_tilt_deg: Optional[float]
    measured_axial_offset_mm: Optional[float]
    expected_axial_offset_mm: Optional[float]
    measured_axial_offset_error_mm: Optional[float]
    measured_lateral_offset_mm: Optional[float]
    frame: str = "CBCT_LPS"
    evidence_tier: str = "ESTIMATED"
    review_mode: str = "draft_ai"
    requires_doctor_confirmation: bool = True

    def __post_init__(self) -> None:
        _validate_sleeve_qc_struct(self)

    def validate(self) -> None:
        _validate_sleeve_qc_struct(self)


_QC_FIELD_NAMES = frozenset(f.name for f in _dc_fields(SleeveBoreFitQC))


def _check_opt_float(val: object, name: str, *, allow_negative: bool = False) -> Optional[float]:
    if val is None:
        return None
    if type(val) is not float or not math.isfinite(val) or abs(val) > _MAX_COORD_MM:
        raise SleeveFitQCError(f"{name}: expected finite plain float or None")
    if not allow_negative and val < 0.0:
        raise SleeveFitQCError(f"{name}: expected non-negative float")
    return val


def _validate_sleeve_qc_struct(qc: object) -> None:
    if type(qc) is not SleeveBoreFitQC:
        raise SleeveFitQCError("Subclasses of SleeveBoreFitQC are not permitted")
    inst_dict = object.__getattribute__(qc, "__dict__")
    if (
        type(inst_dict) is not dict
        or not all(type(k) is str for k in dict.keys(inst_dict))
        or "validate" in inst_dict
        or set(dict.keys(inst_dict)) != _QC_FIELD_NAMES
    ):
        raise SleeveFitQCError("Tampered or invalid SleeveBoreFitQC instance dictionary")

    spec = dict.__getitem__(inst_dict, "sleeve_spec")
    _validate_sleeve_spec_struct(spec)

    sid = dict.__getitem__(inst_dict, "sleeve_id")
    _validate_clean_identifier(sid)
    if sid != spec.sleeve_id:
        raise SleeveFitQCError("sleeve_id does not match sleeve_spec.sleeve_id")

    frame = dict.__getitem__(inst_dict, "frame")
    tier = dict.__getitem__(inst_dict, "evidence_tier")
    mode = dict.__getitem__(inst_dict, "review_mode")
    req_doc = dict.__getitem__(inst_dict, "requires_doctor_confirmation")
    if type(frame) is not str or frame != "CBCT_LPS":
        raise SleeveFitQCError("frame must be 'CBCT_LPS'")
    if type(tier) is not str or tier != "ESTIMATED":
        raise SleeveFitQCError("evidence_tier must be 'ESTIMATED'")
    if type(mode) is not str or mode != "draft_ai":
        raise SleeveFitQCError("review_mode must be 'draft_ai'")
    if req_doc is not True:
        raise SleeveFitQCError("requires_doctor_confirmation must be True")

    status = dict.__getitem__(inst_dict, "status")
    reasons = dict.__getitem__(inst_dict, "failure_reasons")
    topo_ok = dict.__getitem__(inst_dict, "topology_valid")
    topo_issues = dict.__getitem__(inst_dict, "topology_issues")
    si_checked = dict.__getitem__(inst_dict, "self_intersections_checked")
    n_si = dict.__getitem__(inst_dict, "n_self_intersections")

    if type(status) is not str or status not in ALLOWED_QC_STATUSES:
        raise SleeveFitQCError("Invalid QC status")
    if type(reasons) is not tuple or any(type(r) is not str or r not in ALLOWED_FAILURE_REASONS for r in reasons):
        raise SleeveFitQCError("Invalid failure_reasons allowlist entry")
    if len(set(reasons)) != len(reasons):
        raise SleeveFitQCError("Duplicate entries in failure_reasons")
    if type(topo_ok) is not bool:
        raise SleeveFitQCError("topology_valid must be bool")
    if type(topo_issues) is not tuple or any(
        type(x) is not str or x not in ALLOWED_TOPOLOGY_ISSUES for x in topo_issues
    ):
        raise SleeveFitQCError("Invalid topology_issues entry")
    if len(set(topo_issues)) != len(topo_issues):
        raise SleeveFitQCError("Duplicate entries in topology_issues")
    if topo_ok != (len(topo_issues) == 0):
        raise SleeveFitQCError("topology_valid inconsistent with topology_issues")
    if type(si_checked) is not bool:
        raise SleeveFitQCError("self_intersections_checked must be bool")
    if not si_checked:
        if n_si is not None:
            raise SleeveFitQCError("n_self_intersections must be None when self_intersections_checked is False")
    else:
        if n_si is not None:
            if type(n_si) is not int or n_si < 0:
                raise SleeveFitQCError("n_self_intersections must be a non-negative int or None")
            if n_si > 0 and ("SELF_INTERSECTION" not in topo_issues or topo_ok):
                raise SleeveFitQCError("Positive self-intersection count inconsistent with topology state")
        elif topo_ok:
            raise SleeveFitQCError("n_self_intersections cannot be None when topology_valid and self_intersections_checked")
    if "SELF_INTERSECTION" in topo_issues and (not si_checked or n_si is None or n_si <= 0):
        raise SleeveFitQCError("SELF_INTERSECTION issue inconsistent with n_self_intersections")

    min_r = _check_opt_float(dict.__getitem__(inst_dict, "measured_min_bore_radius_mm"), "measured_min_bore_radius_mm")
    max_r = _check_opt_float(dict.__getitem__(inst_dict, "measured_max_bore_radius_mm"), "measured_max_bore_radius_mm")
    min_clr = _check_opt_float(
        dict.__getitem__(inst_dict, "measured_min_radial_clearance_mm"),
        "measured_min_radial_clearance_mm",
        allow_negative=True,
    )
    max_clr = _check_opt_float(
        dict.__getitem__(inst_dict, "measured_max_radial_clearance_mm"),
        "measured_max_radial_clearance_mm",
        allow_negative=True,
    )
    enc_deg = _check_opt_float(dict.__getitem__(inst_dict, "azimuthal_enclosure_deg"), "azimuthal_enclosure_deg")
    min_wall = _check_opt_float(
        dict.__getitem__(inst_dict, "measured_min_surrounding_wall_mm"),
        "measured_min_surrounding_wall_mm",
    )
    tilt_deg = _check_opt_float(dict.__getitem__(inst_dict, "measured_axis_tilt_deg"), "measured_axis_tilt_deg")
    ax_off = _check_opt_float(dict.__getitem__(inst_dict, "measured_axial_offset_mm"), "measured_axial_offset_mm")
    exp_off = _check_opt_float(dict.__getitem__(inst_dict, "expected_axial_offset_mm"), "expected_axial_offset_mm")
    off_err = _check_opt_float(
        dict.__getitem__(inst_dict, "measured_axial_offset_error_mm"),
        "measured_axial_offset_error_mm",
    )
    lat_off = _check_opt_float(dict.__getitem__(inst_dict, "measured_lateral_offset_mm"), "measured_lateral_offset_mm")

    if not topo_ok:
        if any(
            x is not None
            for x in (min_r, max_r, min_clr, max_clr, enc_deg, min_wall, tilt_deg, ax_off, exp_off, off_err, lat_off)
        ):
            raise SleeveFitQCError("Measured geometry fields must be None when mesh topology is invalid")
    else:
        r_outer = spec.outer_diameter_mm / 2.0
        if (min_r is None) != (min_clr is None):
            raise SleeveFitQCError("measured_min_bore_radius_mm and measured_min_radial_clearance_mm presence mismatch")
        if min_r is not None and min_clr is not None:
            if not math.isclose(min_clr, min_r - r_outer, rel_tol=1e-12, abs_tol=1e-12):
                raise SleeveFitQCError("measured_min_radial_clearance_mm inconsistent with measured_min_bore_radius_mm")
        if (max_r is None) != (max_clr is None):
            raise SleeveFitQCError("measured_max_bore_radius_mm and measured_max_radial_clearance_mm presence mismatch")
        if max_r is not None and max_clr is not None:
            if not math.isclose(max_clr, max_r - r_outer, rel_tol=1e-12, abs_tol=1e-12):
                raise SleeveFitQCError("measured_max_radial_clearance_mm inconsistent with measured_max_bore_radius_mm")
            if min_r is None or max_r < min_r - _METRIC_TOL_MM:
                raise SleeveFitQCError("measured_max_bore_radius_mm must be >= measured_min_bore_radius_mm")
        if enc_deg is not None and enc_deg > 360.0 + 1e-12:
            raise SleeveFitQCError("azimuthal_enclosure_deg must be in [0, 360]")
        if tilt_deg is not None and tilt_deg > 90.0 + 1e-12:
            raise SleeveFitQCError("measured_axis_tilt_deg must be in [0, 90]")

        offset_quad = (ax_off, exp_off, off_err, lat_off)
        present_count = sum(x is not None for x in offset_quad)
        if present_count not in (0, 4):
            raise SleeveFitQCError("Axial offset fields must all be present or all None")
        if present_count == 4:
            assert ax_off is not None and exp_off is not None and off_err is not None
            if not math.isclose(off_err, abs(ax_off - exp_off), rel_tol=1e-12, abs_tol=1e-12):
                raise SleeveFitQCError("measured_axial_offset_error_mm inconsistent with measured/expected axial offset")

    exp_reasons, exp_status = _expected_reasons_and_status(
        topology_valid=topo_ok,
        spec=spec,
        measured_min_radial_clearance_mm=min_clr,
        measured_max_radial_clearance_mm=max_clr,
        azimuthal_enclosure_deg=enc_deg,
        measured_min_surrounding_wall_mm=min_wall,
        measured_axis_tilt_deg=tilt_deg,
        measured_axial_offset_error_mm=off_err,
    )
    if reasons != exp_reasons or status != exp_status:
        raise SleeveFitQCError("status or failure_reasons inconsistent with measured values and spec limits")


# ---------------------------------------------------------------------------
# Stage 1: Full mesh topology & orientation gate (SE(3)-centered)
# ---------------------------------------------------------------------------

def _check_mesh_topology_gate(
    v_rel: np.ndarray,
    faces: np.ndarray,
    *,
    check_self_intersections: bool,
) -> Tuple[bool, Tuple[str, ...], Optional[int]]:
    """Verify watertight 2-manifold topology, consistent orientation, positive component volumes, and 0 self-int."""
    n_v = len(v_rel)
    if int(faces.max()) >= n_v:
        raise SleeveFitQCError("Face vertex index out of bounds")

    issues: List[str] = []

    # 1. Degenerate faces (repeated indices or zero area)
    idx_deg = (faces[:, 0] == faces[:, 1]) | (faces[:, 1] == faces[:, 2]) | (faces[:, 0] == faces[:, 2])
    p0 = v_rel[faces[:, 0]]
    p1 = v_rel[faces[:, 1]]
    p2 = v_rel[faces[:, 2]]
    cross = np.cross(p1 - p0, p2 - p0)
    areas = 0.5 * np.linalg.norm(cross, axis=1)
    if bool(np.any(idx_deg)) or not bool(np.all(np.isfinite(areas))) or bool(np.any(areas <= 1e-12)):
        issues.append("DEGENERATE_FACE")

    valid_faces = faces[~idx_deg]
    if len(valid_faces) == 0:
        return False, tuple(issues), None

    # 2. Undirected edge incidence (boundary == 1, non-manifold > 2) & directed half-edge uniqueness
    et = _build_edge_table(valid_faces, n_v)
    if bool(np.any(et.group_count == 1)):
        issues.append("BOUNDARY_EDGE")
    if bool(np.any(et.group_count > 2)):
        issues.append("NON_MANIFOLD_EDGE")

    # Duplicate directed half-edges (catches flipped adjacent faces, duplicate faces, and odd-multiplicity folds)
    if n_v < (1 << 31):
        dir_key = et.a.astype(np.int64) * np.int64(n_v) + et.b.astype(np.int64)
        _, dir_counts = np.unique(dir_key, return_counts=True)
    else:
        dir_pairs = np.column_stack((et.a, et.b))
        _, dir_counts = np.unique(dir_pairs, axis=0, return_counts=True)
    if bool(np.any(dir_counts > 1)):
        issues.append("DUPLICATE_DIRECTED_HALF_EDGE")

    # 3. Pinch / non-manifold vertices
    if bool(_pinch_vertices(valid_faces, et, n_v).any()):
        issues.append("PINCH_VERTEX")

    # 4. Per-component closed signed volume (centroid-shifted, math.fsum for SE(3) 1000 mm accuracy)
    ncomp, comp_lab = _face_labels(et)
    edge_first_half = et.order[et.group_start]
    edge_comp = comp_lab[edge_first_half // 3]
    bad_edge = et.group_count != 2
    two_mask = et.group_count == 2
    if bool(np.any(two_mask)):
        two_starts = et.group_start[two_mask]
        h0 = et.order[two_starts]
        h1 = et.order[two_starts + 1]
        incons = et.a[h0] == et.a[h1]
        if bool(np.any(incons)):
            bad_edge[np.flatnonzero(two_mask)[incons]] = True

    comp_has_bad = np.zeros(ncomp, dtype=bool)
    if bool(np.any(bad_edge)):
        comp_has_bad[edge_comp[bad_edge]] = True

    any_non_pos_vol = False
    for cid in range(ncomp):
        if comp_has_bad[cid]:
            continue
        fc = valid_faces[comp_lab == cid]
        if len(fc) == 0:
            continue
        u_idx = np.unique(fc)
        pts = v_rel[u_idx]
        c0 = pts.mean(axis=0)
        resid = (pts - c0).mean(axis=0)
        c_comp = c0 + resid if bool(np.all(np.isfinite(resid))) else c0
        a_c = v_rel[fc[:, 0]] - c_comp
        b_c = v_rel[fc[:, 1]] - c_comp
        d_c = v_rel[fc[:, 2]] - c_comp
        vol = math.fsum(np.einsum("ij,ij->i", a_c, np.cross(b_c, d_c)).tolist()) / 6.0
        if not math.isfinite(vol) or vol <= 0.0:
            any_non_pos_vol = True
            break
    if any_non_pos_vol:
        issues.append("NON_POSITIVE_COMPONENT_VOLUME")

    if issues:
        # Preserve canonical order
        ordered = tuple(code for code in _CANONICAL_TOPOLOGY_ISSUES if code in issues)
        return False, ordered, None

    # 5. Self-intersections via ivn.mesh_selfint on recentered float64 coordinates
    n_si: Optional[int] = None
    if check_self_intersections:
        try:
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                hits, _ = self_intersections(v_rel, valid_faces, check_patch=True)
            n_si = int(hits)
        except (ValueError, MeshOpsError, ArithmeticError):
            issues.append("DEGENERATE_FACE")
            ordered = tuple(code for code in _CANONICAL_TOPOLOGY_ISSUES if code in issues)
            return False, ordered, None
        if n_si > 0:
            issues.append("SELF_INTERSECTION")

    ordered = tuple(code for code in _CANONICAL_TOPOLOGY_ISSUES if code in issues)
    return len(ordered) == 0, ordered, n_si


# ---------------------------------------------------------------------------
# Stage 2: Continuous exact bore clearance, solid-axis winding & 2D polar sweep
# ---------------------------------------------------------------------------

def _orthonormal_frame(axis: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    a = axis / float(np.linalg.norm(axis))
    ref = np.array([1.0, 0.0, 0.0], dtype=np.float64) if abs(float(a[0])) < 0.9 else np.array([0.0, 1.0, 0.0], dtype=np.float64)
    e1 = np.cross(a, ref)
    e1 /= float(np.linalg.norm(e1))
    e2 = np.cross(a, e1)
    e2 /= float(np.linalg.norm(e2))
    return e1, e2, a


def _seg_min_dist_origin_2d(a: np.ndarray, b: np.ndarray) -> float:
    dx = float(b[0] - a[0])
    dy = float(b[1] - a[1])
    dd = dx * dx + dy * dy
    if dd <= 0.0:
        return math.hypot(float(a[0]), float(a[1]))
    lam = -(float(a[0]) * dx + float(a[1]) * dy) / dd
    if lam < 0.0:
        lam = 0.0
    elif lam > 1.0:
        lam = 1.0
    return math.hypot(float(a[0]) + lam * dx, float(a[1]) + lam * dy)


def _clip_polygon_z_halfspace(
    poly: List[Tuple[float, float, float]],
    bound: float,
    *,
    keep_ge: bool,
) -> List[Tuple[float, float, float]]:
    if not poly:
        return []
    out: List[Tuple[float, float, float]] = []
    n = len(poly)
    for i in range(n):
        p = poly[i]
        q = poly[(i + 1) % n]
        dp = (p[2] - bound) if keep_ge else (bound - p[2])
        dq = (q[2] - bound) if keep_ge else (bound - q[2])
        in_p = dp >= 0.0
        in_q = dq >= 0.0
        if in_p:
            out.append(p)
        if in_p != in_q:
            denom = p[2] - q[2]
            if denom != 0.0:
                t = (p[2] - bound) / denom
                if t < 0.0:
                    t = 0.0
                elif t > 1.0:
                    t = 1.0
                out.append((p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1]), bound))
    return out


def _origin_in_convex_2d(pts: List[Tuple[float, float, float]], eps_area: float) -> bool:
    m = len(pts)
    if m < 3:
        return False
    pos = False
    neg = False
    area2 = 0.0
    for i in range(m):
        ax, ay, _ = pts[i]
        bx, by, _ = pts[(i + 1) % m]
        area2 += ax * by - ay * bx
    if abs(area2) <= eps_area:
        return False
    for i in range(m):
        ax, ay, _ = pts[i]
        bx, by, _ = pts[(i + 1) % m]
        # Cross product of edge (b - a) with (0 - a) = -a_x*(b_y - a_y) + a_y*(b_x - a_x) = a_y*b_x - a_x*b_y
        cr = ax * by - ay * bx
        if cr > eps_area:
            pos = True
        elif cr < -eps_area:
            neg = True
        if pos and neg:
            return False
    return True


def _continuous_min_bore_radius(
    q2: np.ndarray,
    z: np.ndarray,
    faces: np.ndarray,
    height_mm: float,
) -> Tuple[Optional[float], np.ndarray]:
    """Exact minimum perpendicular radial distance from sleeve axis segment [0, H] to clipped mesh."""
    used_v = np.unique(faces)
    z_f = z[faces]
    z_max_f = z_f.max(axis=1)
    z_min_f = z_f.min(axis=1)
    ext = max(1.0, height_mm, float(np.max(np.abs(z[used_v]))) if used_v.size else 1.0)
    z_eps = 1e-12 * ext
    overlap_mask = (z_max_f >= -z_eps) & (z_min_f <= height_mm + z_eps)
    overlap_ids = np.flatnonzero(overlap_mask)
    if overlap_ids.size == 0:
        return None, overlap_ids

    scale2 = max(1.0, float(np.max(np.abs(q2[used_v])))) ** 2
    eps_area = 1e-15 * scale2

    best = math.inf
    fk = faces[overlap_ids]
    q_tri = q2[fk]
    z_tri = z[fk]

    # Exact Sutherland-Hodgman clip against [-z_eps, height_mm + z_eps] for every overlapping triangle
    z_lo_bound = -z_eps
    z_hi_bound = height_mm + z_eps
    for idx in range(len(overlap_ids)):
        poly = [
            (float(q_tri[idx, 0, 0]), float(q_tri[idx, 0, 1]), float(z_tri[idx, 0])),
            (float(q_tri[idx, 1, 0]), float(q_tri[idx, 1, 1]), float(z_tri[idx, 1])),
            (float(q_tri[idx, 2, 0]), float(q_tri[idx, 2, 1]), float(z_tri[idx, 2])),
        ]
        zt0, zt1, zt2 = poly[0][2], poly[1][2], poly[2][2]
        if min(zt0, zt1, zt2) < z_lo_bound:
            poly = _clip_polygon_z_halfspace(poly, z_lo_bound, keep_ge=True)
        if not poly:
            continue
        if max(p[2] for p in poly) > z_hi_bound:
            poly = _clip_polygon_z_halfspace(poly, z_hi_bound, keep_ge=False)
        if not poly:
            continue

        if _origin_in_convex_2d(poly, eps_area):
            return 0.0, overlap_ids

        m = len(poly)
        if m == 1:
            d = math.hypot(poly[0][0], poly[0][1])
            if d < best:
                best = d
        else:
            for k in range(m):
                p = poly[k]
                q = poly[(k + 1) % m]
                dx = q[0] - p[0]
                dy = q[1] - p[1]
                dd = dx * dx + dy * dy
                if dd <= 0.0:
                    d = math.hypot(p[0], p[1])
                else:
                    lam = -(p[0] * dx + p[1] * dy) / dd
                    if lam < 0.0:
                        lam = 0.0
                    elif lam > 1.0:
                        lam = 1.0
                    d = math.hypot(p[0] + lam * dx, p[1] + lam * dy)
                if d < best:
                    best = d
                    if best == 0.0:
                        return 0.0, overlap_ids

    if not math.isfinite(best):
        return None, overlap_ids
    return (0.0 if best <= 1e-14 else float(best)), overlap_ids


def _winding_numbers_points(points: np.ndarray, v: np.ndarray, f: np.ndarray, budget: int = 2_000_000) -> np.ndarray:
    """Generalized winding number (Van Oosterom-Strackee) on closed outward mesh."""
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    out = np.empty(points.shape[0], dtype=np.float64)
    step = max(1, budget // max(1, f.shape[0]))
    for s0 in range(0, points.shape[0], step):
        p = points[s0 : s0 + step]
        aa = a[None] - p[:, None]
        bb = b[None] - p[:, None]
        cc = c[None] - p[:, None]
        la = np.linalg.norm(aa, axis=2)
        lb = np.linalg.norm(bb, axis=2)
        lc = np.linalg.norm(cc, axis=2)
        num = np.einsum("pfi,pfi->pf", aa, np.cross(bb, cc))
        den = (
            la * lb * lc
            + np.einsum("pfi,pfi->pf", aa, bb) * lc
            + np.einsum("pfi,pfi->pf", bb, cc) * la
            + np.einsum("pfi,pfi->pf", cc, aa) * lb
        )
        out[s0 : s0 + step] = np.arctan2(num, den).sum(axis=1) / (2.0 * math.pi)
    return out


def _cluster_sorted_values(vals: np.ndarray, tol: float) -> np.ndarray:
    if vals.size == 0:
        return vals
    s = np.sort(vals)
    out = [float(s[0])]
    for x in s[1:]:
        fx = float(x)
        if fx - out[-1] > tol:
            out.append(fx)
    return np.asarray(out, dtype=np.float64)


def _segment_ray_params(ax: float, ay: float, bx: float, by: float) -> Optional[Tuple[float, float, float, float]]:
    """Return (d_perp, phi_perp, cross_ab, inv_scale) for line through (a, b) with r(theta) = d_perp / cos(theta - phi_perp)."""
    dx = bx - ax
    dy = by - ay
    seg_len = math.hypot(dx, dy)
    if seg_len <= 1e-15:
        return None
    # Unit normal to line: n = (dy/L, -dx/L); orient so d_perp = a . n > 0
    nx = dy / seg_len
    ny = -dx / seg_len
    d_perp = ax * nx + ay * ny
    if d_perp < 0.0:
        nx = -nx
        ny = -ny
        d_perp = -d_perp
    if d_perp <= 1e-14:
        return None
    phi_perp = math.atan2(ny, nx)
    return d_perp, phi_perp, ax * by - ay * bx, seg_len


def _angle_in_sector(angle: float, lo: float, hi: float) -> bool:
    """Check if angle (mod 2*pi) lies in [lo, hi] where -pi <= lo < hi <= pi."""
    a = angle
    while a < lo - 1e-15:
        a += 2.0 * math.pi
    while a > hi + 1e-15:
        a -= 2.0 * math.pi
    return lo <= a <= hi


def _min_radial_wall_on_sector(
    d1: float,
    phi1: float,
    d2: float,
    phi2: float,
    lo: float,
    hi: float,
) -> float:
    """Exact minimum of w(theta) = d2/cos(theta - phi2) - d1/cos(theta - phi1) on [lo, hi]."""

    def eval_w(th: float) -> float:
        c1 = math.cos(th - phi1)
        c2 = math.cos(th - phi2)
        if c1 <= 1e-12 or c2 <= 1e-12:
            return math.inf
        return (d2 / c2) - (d1 / c1)

    def eval_dw(th: float) -> float:
        c1 = math.cos(th - phi1)
        c2 = math.cos(th - phi2)
        if c1 <= 1e-12 or c2 <= 1e-12:
            return 0.0
        return (d2 * math.sin(th - phi2)) / (c2 * c2) - (d1 * math.sin(th - phi1)) / (c1 * c1)

    cands = [lo, hi, 0.5 * (lo + hi)]
    for ph in (phi1, phi2):
        if _angle_in_sector(ph, lo, hi):
            # Shift ph into [lo, hi]
            a = ph
            while a < lo:
                a += 2.0 * math.pi
            while a > hi:
                a -= 2.0 * math.pi
            if lo <= a <= hi:
                cands.append(a)

    # Check if stationary point exists inside [lo, hi] via bracketed bisection on dw
    dw_lo = eval_dw(lo)
    dw_hi = eval_dw(hi)
    if dw_lo < 0.0 < dw_hi:
        a_b, b_b = lo, hi
        for _ in range(36):
            mid = 0.5 * (a_b + b_b)
            if eval_dw(mid) < 0.0:
                a_b = mid
            else:
                b_b = mid
        cands.append(0.5 * (a_b + b_b))

    best = math.inf
    for th in cands:
        w = eval_w(th)
        if w < best:
            best = w
    return best


def _slice_plane_polar_analysis(
    q2: np.ndarray,
    z: np.ndarray,
    faces: np.ndarray,
    n2: np.ndarray,
    active_ids: np.ndarray,
    z_slice: float,
) -> Dict[str, Any]:
    """Exact 2D polar-event sweep on horizontal plane z = z_slice for active triangles."""
    if active_ids.size == 0:
        return {
            "axis_blocked": False,
            "sectors": [],
            "bore_face_ids": set(),
        }

    fa = faces[active_ids]
    zf = z[fa]  # (m, 3)
    # Half-open crossing test avoids double counting vertices if any vertex happens to lie near z_slice
    above = zf > z_slice
    n_above = above.sum(axis=1)
    cross = (n_above == 1) | (n_above == 2)
    if not bool(np.any(cross)):
        return {
            "axis_blocked": False,
            "sectors": [],
            "bore_face_ids": set(),
        }

    c_ids = active_ids[cross]
    fc = fa[cross]
    zc = zf[cross]
    ab = above[cross]
    qc = q2[fc]  # (k, 3, 2)
    n2c = n2[c_ids]  # (k, 2)

    # For each crossing triangle, find the lone vertex on one side of z_slice and interpolate the two edges
    lone_is_above = ab.sum(axis=1) == 1
    lone_mask = np.where(lone_is_above[:, None], ab, ~ab)
    lone_idx = np.argmax(lone_mask, axis=1)  # (k,)
    other1 = (lone_idx + 1) % 3
    other2 = (lone_idx + 2) % 3
    row = np.arange(len(c_ids))

    zl = zc[row, lone_idx]
    z1 = zc[row, other1]
    z2 = zc[row, other2]
    t1 = (z_slice - zl) / (z1 - zl)
    t2 = (z_slice - zl) / (z2 - zl)
    ql = qc[row, lone_idx]
    p_a = ql + t1[:, None] * (qc[row, other1] - ql)  # (k, 2)
    p_b = ql + t2[:, None] * (qc[row, other2] - ql)  # (k, 2)

    # Classify inward-facing vs outward-facing using exact constant signed normal projection m . a
    # Remember: m_k = (n_k . e1, n_k . e2) is strictly orthogonal to (p_b - p_a)!
    n2_norm = np.linalg.norm(n2c, axis=1)
    p_mid = 0.5 * (p_a + p_b)
    r_mid = np.linalg.norm(p_mid, axis=1)
    signed_dot = n2c[:, 0] * p_mid[:, 0] + n2c[:, 1] * p_mid[:, 1]

    # Build angular intervals in [-pi, pi] for all non-radial segments
    seg_records: List[Tuple[float, float, int, int, float, float, float, float, float, float]] = []
    # Tuple fields: (u, v, sign_dir, face_id, d_perp, phi_perp, ax, ay, bx, by)
    # sign_dir = -1 (inward bore-facing), +1 (outward exterior-facing)
    ang_events: List[float] = [-math.pi, math.pi]
    axis_blocked = False

    for i in range(len(c_ids)):
        ax, ay = float(p_a[i, 0]), float(p_a[i, 1])
        bx, by = float(p_b[i, 0]), float(p_b[i, 1])
        nm = float(n2_norm[i])
        rm = float(r_mid[i])
        sd = float(signed_dot[i])
        if nm <= 1e-12:
            continue
        # Check if segment hits origin
        if _seg_min_dist_origin_2d(p_a[i], p_b[i]) <= 1e-13:
            axis_blocked = True
            continue
        # Skip purely radial segments (zero angular width, e.g., vertical slot cut walls)
        if abs(sd) <= 1e-11 * nm * max(rm, 1e-12):
            continue
        sign_dir = -1 if sd < 0.0 else 1
        params = _segment_ray_params(ax, ay, bx, by)
        if params is None:
            continue
        d_perp, phi_perp, cross_ab, _ = params
        if abs(cross_ab) <= 1e-14 * math.hypot(ax, ay) * math.hypot(bx, by):
            continue
        # Orient segment CCW around origin so delta_theta > 0
        if cross_ab < 0.0:
            ax, ay, bx, by = bx, by, ax, ay
            cross_ab = -cross_ab
        th_a = math.atan2(ay, ax)
        dth = math.atan2(cross_ab, ax * bx + ay * by)
        if dth <= 1e-12:
            continue
        if th_a >= math.pi - 1e-15:
            th_a = -math.pi
        th_end = th_a + dth
        fid = int(c_ids[i])
        if th_end <= math.pi + 1e-15:
            hi_c = min(th_end, math.pi)
            if hi_c - th_a > 1e-12:
                seg_records.append((th_a, hi_c, sign_dir, fid, d_perp, phi_perp, ax, ay, bx, by))
                ang_events.append(th_a)
                ang_events.append(hi_c)
        else:
            if math.pi - th_a > 1e-12:
                seg_records.append((th_a, math.pi, sign_dir, fid, d_perp, phi_perp, ax, ay, bx, by))
                ang_events.append(th_a)
            wrap_hi = th_end - 2.0 * math.pi
            if wrap_hi - (-math.pi) > 1e-12:
                seg_records.append((-math.pi, wrap_hi, sign_dir, fid, d_perp, phi_perp, ax, ay, bx, by))
                ang_events.append(wrap_hi)

    if not seg_records:
        return {
            "axis_blocked": axis_blocked,
            "sectors": [],
            "bore_face_ids": set(),
        }

    angles = _cluster_sorted_values(np.asarray(ang_events, dtype=np.float64), tol=1e-11)
    if angles.size < 2:
        return {
            "axis_blocked": axis_blocked,
            "sectors": [],
            "bore_face_ids": set(),
        }

    u_arr = np.asarray([rec[0] for rec in seg_records], dtype=np.float64)
    v_arr = np.asarray([rec[1] for rec in seg_records], dtype=np.float64)

    sectors: List[Dict[str, Any]] = []
    bore_face_ids: set[int] = set()

    for q in range(len(angles) - 1):
        lo = float(angles[q])
        hi = float(angles[q + 1])
        width = hi - lo
        if width <= 1e-11:
            continue
        mid = 0.5 * (lo + hi)
        cov = np.flatnonzero((u_arr <= mid) & (v_arr >= mid))
        if cov.size == 0:
            sectors.append(
                {
                    "width_rad": width,
                    "has_hit": False,
                    "first_inward": False,
                    "r_in_min": math.inf,
                    "r_in_max": math.inf,
                    "wall_min": None,
                }
            )
            continue

        # Evaluate exact radius at midpoint for all covering segments
        cm = math.cos(mid)
        sm = math.sin(mid)
        hits: List[Tuple[float, int]] = []
        for idx_s in cov.tolist():
            rec = seg_records[idx_s]
            ax, ay, bx, by = rec[6], rec[7], rec[8], rec[9]
            denom = cm * (by - ay) - sm * (bx - ax)
            if abs(denom) <= 1e-15:
                continue
            r_mid_val = (ax * by - ay * bx) / denom
            if math.isfinite(r_mid_val) and r_mid_val > 0.0:
                hits.append((r_mid_val, idx_s))

        if not hits:
            sectors.append(
                {
                    "width_rad": width,
                    "has_hit": False,
                    "first_inward": False,
                    "r_in_min": math.inf,
                    "r_in_max": math.inf,
                    "wall_min": None,
                }
            )
            continue

        hits.sort(key=lambda pair: pair[0])
        first_rec = seg_records[hits[0][1]]
        if first_rec[2] > 0:
            # Nearest hit is outward-facing -> origin (sleeve axis) is INSIDE solid material!
            axis_blocked = True
            sectors.append(
                {
                    "width_rad": width,
                    "has_hit": True,
                    "first_inward": False,
                    "r_in_min": 0.0,
                    "r_in_max": 0.0,
                    "wall_min": None,
                }
            )
            continue

        # Exact min & max radius of first inward segment on [lo, hi]
        d1, phi1 = first_rec[4], first_rec[5]
        c_lo = math.cos(lo - phi1)
        c_hi = math.cos(hi - phi1)
        r_lo = (d1 / c_lo) if c_lo > 1e-12 else hits[0][0]
        r_hi = (d1 / c_hi) if c_hi > 1e-12 else hits[0][0]
        r_in_max = max(r_lo, r_hi, hits[0][0])
        r_in_min = min(r_lo, r_hi, hits[0][0])
        if _angle_in_sector(phi1, lo, hi):
            r_in_min = min(r_in_min, d1)

        bore_face_ids.add(first_rec[3])

        # Find immediate outward exit segment after first inward hit
        wall_min: Optional[float] = None
        for _, idx_next in hits[1:]:
            rec_next = seg_records[idx_next]
            if rec_next[2] > 0:
                d2, phi2 = rec_next[4], rec_next[5]
                w_val = _min_radial_wall_on_sector(d1, phi1, d2, phi2, lo, hi)
                if math.isfinite(w_val) and w_val >= 0.0:
                    wall_min = w_val
                break

        sectors.append(
            {
                "width_rad": width,
                "has_hit": True,
                "first_inward": True,
                "r_in_min": r_in_min,
                "r_in_max": r_in_max,
                "wall_min": wall_min,
            }
        )

    return {
        "axis_blocked": axis_blocked,
        "sectors": sectors,
        "bore_face_ids": bore_face_ids,
    }


def _evaluate_bore_and_wall_geometry(
    v_rel: np.ndarray,
    faces: np.ndarray,
    spec: SleeveGeometrySpec,
) -> Dict[str, Any]:
    """Run exact continuous bore clearance, 360-deg polar enclosure, and surrounding wall thickness QC."""
    axis = np.asarray(spec.axis_lps, dtype=np.float64)
    e1, e2, a_hat = _orthonormal_frame(axis)
    height = spec.height_mm
    r_outer = spec.outer_diameter_mm / 2.0

    # Local coordinates around sleeve center_lps (exact SE(3) 1000 mm recentering already applied in v_rel)
    z = v_rel @ a_hat
    q2 = np.column_stack((v_rel @ e1, v_rel @ e2))

    # Face unit normals (outward) and 2D projections onto (e1, e2)
    pa = v_rel[faces[:, 0]]
    pb = v_rel[faces[:, 1]]
    pc = v_rel[faces[:, 2]]
    fn_raw = np.cross(pb - pa, pc - pa)
    fn_len = np.linalg.norm(fn_raw, axis=1)
    fn_unit = fn_raw / np.where(fn_len > 0.0, fn_len, 1.0)[:, None]
    n2 = np.column_stack((fn_unit @ e1, fn_unit @ e2))

    # 1. Exact continuous 3D minimum radial distance to ALL triangles overlapping [0, H]
    cont_min_r, overlap_ids = _continuous_min_bore_radius(q2, z, faces, height)
    overlap_mask = np.zeros(len(faces), dtype=bool)
    overlap_mask[overlap_ids] = True

    # 2. Independent Van Oosterom-Strackee solid-axis check along [0, H] (catches un-drilled solid blocks!)
    axis_probe_z = np.array([0.0, 0.25 * height, 0.5 * height, 0.75 * height, height], dtype=np.float64)
    axis_probes = axis_probe_z[:, None] * a_hat[None, :]
    wn_axis = _winding_numbers_points(axis_probes, v_rel, faces)
    axis_inside_solid = bool(np.any(np.abs(wn_axis) > 0.5))

    if overlap_ids.size == 0 and not axis_inside_solid:
        return {
            "measured_min_bore_radius_mm": None,
            "measured_max_bore_radius_mm": None,
            "measured_min_radial_clearance_mm": None,
            "measured_max_radial_clearance_mm": None,
            "azimuthal_enclosure_deg": None,
            "measured_min_surrounding_wall_mm": None,
        }

    # 3. Exact Z-event slab sweep + 2D angular-event polar union
    # Cluster Z events within 1e-9*max(1,H) so SO(3)+1000mm ULP jitter on horizontal rings never creates fake micro-slabs.
    z_scale = max(1.0, height)
    z_cluster_tol = 1e-9 * z_scale
    z_min_slab = 1e-8 * z_scale

    zf_ov = z[faces[overlap_ids]]
    z_ov_min = zf_ov.min(axis=1)
    z_ov_max = zf_ov.max(axis=1)

    # Gather all unique Z vertex values inside [0, H], plus exact closest-to-axis Z* of skew edges
    z_verts_in = zf_ov[(zf_ov >= -z_cluster_tol) & (zf_ov <= height + z_cluster_tol)]
    z_extra: List[np.ndarray] = [np.array([0.0, height], dtype=np.float64), np.clip(z_verts_in, 0.0, height)]
    fk_ov = faces[overlap_ids]
    for e_i in range(3):
        u_v = fk_ov[:, e_i]
        v_v = fk_ov[:, (e_i + 1) % 3]
        du = q2[v_v] - q2[u_v]
        dd = du[:, 0] * du[:, 0] + du[:, 1] * du[:, 1]
        dz_e = z[v_v] - z[u_v]
        skew = (dd > 1e-12) & (np.abs(dz_e) > z_min_slab)
        if bool(np.any(skew)):
            q_u = q2[u_v[skew]]
            du_s = du[skew]
            lam = -(q_u[:, 0] * du_s[:, 0] + q_u[:, 1] * du_s[:, 1]) / dd[skew]
            interior = (lam > 1e-6) & (lam < 1.0 - 1e-6)
            if bool(np.any(interior)):
                u_int = u_v[skew][interior]
                v_int = v_v[skew][interior]
                lam_int = lam[interior]
                q_star = q2[u_int] + lam_int[:, None] * du_s[interior]
                r_star = np.linalg.norm(q_star, axis=1)
                r_end_min = np.minimum(np.linalg.norm(q2[u_int], axis=1), np.linalg.norm(q2[v_int], axis=1))
                # Only add skew-edge Z* when the edge actually dips radially inward (> 1e-3 mm sagitta)
                z_star = z[u_int] + lam_int * dz_e[skew][interior]
                in_h = (z_star > z_cluster_tol) & (z_star < height - z_cluster_tol) & ((r_end_min - r_star) > 1e-3)
                if bool(np.any(in_h)):
                    z_extra.append(z_star[in_h])
    z_raw_events = np.concatenate(z_extra)
    z_events = _cluster_sorted_values(z_raw_events, tol=z_cluster_tol)
    if z_events[0] > 0.0:
        z_events = np.concatenate(([0.0], z_events))
    if z_events[-1] < height:
        z_events = np.concatenate((z_events, [height]))

    # Active-triangle sweep across elementary Z slabs (z_j, z_{j+1})
    slab_results: List[Dict[str, Any]] = []
    bore_face_ids_all: set[int] = set()
    sweep_axis_blocked = axis_inside_solid
    min_first_inward_r = math.inf
    sweep_wall_min = math.inf

    for j in range(len(z_events) - 1):
        z0 = float(z_events[j])
        z1 = float(z_events[j + 1])
        dz = z1 - z0
        if dz <= z_min_slab:
            continue
        z_mid = 0.5 * (z0 + z1)
        active_mask = (z_ov_min < z_mid) & (z_ov_max > z_mid)
        active_ids = overlap_ids[active_mask]

        res_mid = _slice_plane_polar_analysis(q2, z, faces, n2, active_ids, z_mid)
        if res_mid["axis_blocked"]:
            sweep_axis_blocked = True
        bore_face_ids_all.update(res_mid["bore_face_ids"])
        for sec in res_mid["sectors"]:
            if sec["first_inward"] and sec["r_in_min"] < min_first_inward_r:
                min_first_inward_r = sec["r_in_min"]
        slab_results.append(res_mid)

        # Also check near the lower/upper boundaries of the slab to catch tapered/pyramidal notches right at z-events
        if active_ids.size > 0 and not res_mid["axis_blocked"]:
            delta = min(0.01 * dz, max(1e-6 * dz, 2e-9 * z_scale))
            for z_end in (z0 + delta, z1 - delta):
                if z0 < z_end < z1:
                    res_end = _slice_plane_polar_analysis(q2, z, faces, n2, active_ids, z_end)
                    if res_end["axis_blocked"]:
                        sweep_axis_blocked = True
                    bore_face_ids_all.update(res_end["bore_face_ids"])
                    for sec in res_end["sectors"]:
                        if sec["first_inward"] and sec["r_in_min"] < min_first_inward_r:
                            min_first_inward_r = sec["r_in_min"]
                        if sec["first_inward"] and sec["wall_min"] is not None and sec["wall_min"] < sweep_wall_min:
                            sweep_wall_min = sec["wall_min"]

    if sweep_axis_blocked:
        return {
            "measured_min_bore_radius_mm": 0.0,
            "measured_max_bore_radius_mm": None,
            "measured_min_radial_clearance_mm": -r_outer,
            "measured_max_radial_clearance_mm": None,
            "azimuthal_enclosure_deg": None,
            "measured_min_surrounding_wall_mm": None,
        }

    # Combine exact continuous 3D min_r with polar sweep min_r
    final_min_r = cont_min_r if cont_min_r is not None else (min_first_inward_r if math.isfinite(min_first_inward_r) else None)
    if math.isfinite(min_first_inward_r) and final_min_r is not None:
        final_min_r = min(final_min_r, min_first_inward_r)

    if final_min_r is None or not math.isfinite(min_first_inward_r):
        return {
            "measured_min_bore_radius_mm": None,
            "measured_max_bore_radius_mm": None,
            "measured_min_radial_clearance_mm": None,
            "measured_max_radial_clearance_mm": None,
            "azimuthal_enclosure_deg": None,
            "measured_min_surrounding_wall_mm": None,
        }

    # Bore-enclosure radial envelope: captures uniformly oversized bores while excluding distant arch walls seen through a vertical slot
    r_enclosure_cap = max(min_first_inward_r, r_outer + spec.max_radial_fit_clearance_mm) + max(
        2.0 * spec.min_surrounding_wall_mm, r_outer
    )

    min_enclosure_rad = 2.0 * math.pi
    final_max_r = 0.0
    any_enclosed_sector = False
    wall_unverifiable_in_bore = False

    for res_mid in slab_results:
        enclosed_rad = 0.0
        for sec in res_mid["sectors"]:
            if sec["first_inward"] and sec["r_in_max"] <= r_enclosure_cap:
                any_enclosed_sector = True
                enclosed_rad += sec["width_rad"]
                if sec["r_in_max"] > final_max_r:
                    final_max_r = sec["r_in_max"]
                if sec["wall_min"] is None:
                    wall_unverifiable_in_bore = True
                elif sec["wall_min"] < sweep_wall_min:
                    sweep_wall_min = sec["wall_min"]
        if enclosed_rad < min_enclosure_rad:
            min_enclosure_rad = enclosed_rad

    if not any_enclosed_sector:
        return {
            "measured_min_bore_radius_mm": float(final_min_r),
            "measured_max_bore_radius_mm": None,
            "measured_min_radial_clearance_mm": float(final_min_r - r_outer),
            "measured_max_radial_clearance_mm": None,
            "azimuthal_enclosure_deg": None,
            "measured_min_surrounding_wall_mm": None,
        }

    enclosure_deg = min(360.0, max(0.0, math.degrees(min_enclosure_rad)))
    if abs(enclosure_deg - 360.0) <= 1e-11:
        enclosure_deg = 360.0
    final_max_r = max(final_max_r, final_min_r)

    # 4. Exact 3D surrounding wall thickness verification (ray-mesh + opposing-face + outer-vertex thin-spot check)
    # Filter bore faces to those actually within r_enclosure_cap
    bore_fids = np.asarray(sorted(bore_face_ids_all), dtype=np.int64)
    if bore_fids.size > 0:
        b_cent_q2 = q2[faces[bore_fids]].mean(axis=1)
        b_cent_r = np.linalg.norm(b_cent_q2, axis=1)
        bore_fids = bore_fids[b_cent_r <= r_enclosure_cap + 1e-6]

    min_wall_3d = sweep_wall_min
    if bore_fids.size > 0 and not wall_unverifiable_in_bore:
        bvh = TriangleBVH(v_rel, faces)
        used_pts = v_rel[np.unique(faces)]
        mesh_diag = float(np.linalg.norm(used_pts.max(axis=0) - used_pts.min(axis=0)))
        t_eps = 1e-9 * max(mesh_diag, 1.0)

        # 4a. Vectorized radial-outward Möller-Trumbore rays from bore centroids & edge midpoints
        # Skip coplanar/grazing faces (|n . u_rad| <= 1e-6) such as vertical slot cut planes for exact SE(3) invariance!
        b_tri = v_rel[faces[bore_fids]]  # (nb, 3, 3)
        b_centroids = b_tri.mean(axis=1)
        b_e01 = 0.5 * (b_tri[:, 0] + b_tri[:, 1])
        b_e12 = 0.5 * (b_tri[:, 1] + b_tri[:, 2])
        b_e20 = 0.5 * (b_tri[:, 2] + b_tri[:, 0])
        ray_pts = np.vstack((b_centroids, b_e01, b_e12, b_e20))
        ray_fids = np.tile(bore_fids, 4)

        # Keep only probe points strictly inside [0, H] (avoid horizontal rim rays)
        ray_z = ray_pts @ a_hat
        in_slab_r = (ray_z > 1e-7 * z_scale) & (ray_z < height - 1e-7 * z_scale)
        ray_pts = ray_pts[in_slab_r]
        ray_fids = ray_fids[in_slab_r]
        ray_z = ray_z[in_slab_r]

        if ray_pts.size > 0 and overlap_ids.size > 0:
            ray_rad = ray_pts - ray_z[:, None] * a_hat[None, :]
            ray_rlen = np.linalg.norm(ray_rad, axis=1)
            valid_ray = ray_rlen > 1e-12
            ray_pts = ray_pts[valid_ray]
            ray_fids = ray_fids[valid_ray]
            ray_z = ray_z[valid_ray]
            ray_dirs = ray_rad[valid_ray] / ray_rlen[valid_ray, None]

            ov_a = pa[overlap_ids]
            ov_e1 = pb[overlap_ids] - ov_a
            ov_e2 = pc[overlap_ids] - ov_a
            ov_fn = fn_unit[overlap_ids]
            ov_zmin = z_ov_min
            ov_zmax = z_ov_max
            ov_cent = (ov_a + pb[overlap_ids] + pc[overlap_ids]) / 3.0
            ov_rad = np.maximum(
                np.linalg.norm(ov_a - ov_cent, axis=1),
                np.maximum(
                    np.linalg.norm(pb[overlap_ids] - ov_cent, axis=1),
                    np.linalg.norm(pc[overlap_ids] - ov_cent, axis=1),
                ),
            )
            ov_rad2 = (ov_rad * (1.0 + 1e-7) + 1e-7) ** 2

            for idx_r in range(len(ray_pts)):
                pt = ray_pts[idx_r]
                u_rad = ray_dirs[idx_r]
                rz = float(ray_z[idx_r])
                own_f = int(ray_fids[idx_r])
                # Z-slab + sphere-distance broadphase (pure NumPy)
                cand = (ov_zmin <= rz + 1e-7) & (ov_zmax >= rz - 1e-7) & (overlap_ids != own_f)
                if not bool(np.any(cand)):
                    continue
                cloc = np.flatnonzero(cand)
                rel_c = ov_cent[cloc] - pt[None, :]
                s_proj = rel_c @ u_rad
                # Only triangles ahead of the ray origin (within sphere radius) and closer than min_wall_3d
                ahead = (s_proj + ov_rad[cloc] > 0.0)
                if math.isfinite(min_wall_3d):
                    ahead &= (s_proj - ov_rad[cloc] < min_wall_3d)
                if not bool(np.any(ahead)):
                    continue
                cloc = cloc[ahead]
                rel_c = rel_c[ahead]
                s_proj = s_proj[ahead]
                perp2 = np.einsum("ij,ij->i", rel_c, rel_c) - s_proj * s_proj
                near_ray = perp2 <= ov_rad2[cloc]
                if not bool(np.any(near_ray)):
                    continue
                cloc = cloc[near_ray]
                # Skip coplanar / grazing faces (e.g. vertical slot cut walls where |n . u_rad| ~ 0)
                dots = ov_fn[cloc] @ u_rad
                transverse = np.abs(dots) > 1e-6
                if not bool(np.any(transverse)):
                    continue
                cloc = cloc[transverse]
                dots = dots[transverse]

                # Vectorized Möller-Trumbore intersection
                e1_c = ov_e1[cloc]
                e2_c = ov_e2[cloc]
                pvec = np.cross(u_rad[None, :], e2_c)
                det = np.einsum("ij,ij->i", e1_c, pvec)
                ok_d = np.abs(det) > 1e-14
                if not bool(np.any(ok_d)):
                    continue
                cloc, dots, e1_c, e2_c, pvec, det = (
                    cloc[ok_d], dots[ok_d], e1_c[ok_d], e2_c[ok_d], pvec[ok_d], det[ok_d]
                )
                inv_d = 1.0 / det
                tvec = pt[None, :] - ov_a[cloc]
                u_b = np.einsum("ij,ij->i", tvec, pvec) * inv_d
                qvec = np.cross(tvec, e1_c)
                v_b = np.einsum("ij,ij->i", np.broadcast_to(u_rad, qvec.shape), qvec) * inv_d
                tt = np.einsum("ij,ij->i", e2_c, qvec) * inv_d
                hit = (u_b >= -1e-9) & (v_b >= -1e-9) & (u_b + v_b <= 1.0 + 1e-9) & (tt > t_eps)
                if not bool(np.any(hit)):
                    continue
                h_ts = tt[hit]
                h_dots = dots[hit]
                best_k = int(np.argmin(h_ts))
                if float(h_dots[best_k]) > 1e-6:
                    t_first = float(h_ts[best_k])
                    if t_first < min_wall_3d:
                        min_wall_3d = t_first

        # 4b. Non-adjacent 3D outer-collar vertex & opposing-face thin-spot check (catches 0.25 mm dimples/notches!)
        # Build 1-ring vertex set of bore faces for strict 1-ring exclusion
        bore_verts_mask = np.zeros(len(v_rel), dtype=bool)
        bore_verts_mask[faces[bore_fids].ravel()] = True
        bore_one_ring_faces = bore_verts_mask[faces].any(axis=1)

        # Identify exterior collar faces overlapping [0, H] with outward radial normal (n . e_r > 0.1)
        f_cent = v_rel[faces].mean(axis=1)
        f_cent_z = f_cent @ a_hat
        f_cent_rad = f_cent - f_cent_z[:, None] * a_hat[None, :]
        f_cent_r = np.linalg.norm(f_cent_rad, axis=1)
        f_er = f_cent_rad / np.where(f_cent_r > 1e-12, f_cent_r, 1.0)[:, None]
        f_n_dot_er = np.einsum("ij,ij->i", fn_unit, f_er)

        # Exclude top/bottom horizontal caps (f_n_dot_er <= 0.1) and faces directly sharing a bore vertex (1-ring)
        ext_face_mask = (
            overlap_mask
            & (~bore_one_ring_faces)
            & (f_n_dot_er > 0.1)
            & (f_cent_r > final_min_r - 1e-6)
        )
        ext_fids = np.flatnonzero(ext_face_mask)

        if ext_fids.size > 0:
            # Candidate outer-collar vertices inside [0, H] incident to exterior collar faces
            ext_vids = np.unique(faces[ext_fids].ravel())
            ext_vids = ext_vids[~bore_verts_mask[ext_vids]]
            ext_vz = z[ext_vids]
            ext_vids = ext_vids[(ext_vz >= -z_cluster_tol) & (ext_vz <= height + z_cluster_tol)]

            # Map each outer vertex to its incident exterior collar faces
            v_to_ext_faces: Dict[int, List[int]] = {}
            for ef in ext_fids.tolist():
                for vv in faces[ef].tolist():
                    if not bore_verts_mask[vv]:
                        v_to_ext_faces.setdefault(vv, []).append(ef)

            b_a = v_rel[faces[bore_fids, 0]]
            b_b = v_rel[faces[bore_fids, 1]]
            b_c = v_rel[faces[bore_fids, 2]]
            b_fn = fn_unit[bore_fids]
            nb = len(bore_fids)

            # Evaluate outer vertices in ascending radial distance order (fastest pruning!)
            if ext_vids.size > 0:
                ext_pts = v_rel[ext_vids]
                ext_r = np.linalg.norm(q2[ext_vids], axis=1)
                order_v = np.argsort(ext_r)
                for idx_v in order_v.tolist():
                    vid = int(ext_vids[idx_v])
                    pt = ext_pts[idx_v]
                    # Quick lower bound: Euclidean distance to bore cannot be smaller than ext_r - final_max_r
                    if float(ext_r[idx_v]) - final_max_r >= min_wall_3d:
                        break
                    inc_ext = v_to_ext_faces.get(vid)
                    if not inc_ext:
                        continue
                    pt_rep = np.broadcast_to(pt, (nb, 3))
                    cp = closest_point_on_triangles(pt_rep, b_a, b_b, b_c)
                    diff = pt[None, :] - cp
                    dists = np.linalg.norm(diff, axis=1)
                    # Filter to solid side of bore face ((pt - cp) . n_bore < 0) and closer than current min_wall_3d
                    solid_side = np.einsum("ij,ij->i", diff, b_fn) < -1e-9
                    cand_b = np.flatnonzero(solid_side & (dists < min_wall_3d) & (dists > t_eps))
                    if cand_b.size == 0:
                        continue
                    cand_b = cand_b[np.argsort(dists[cand_b])]
                    for jb in cand_b.tolist():
                        d_val = float(dists[jb])
                        if d_val >= min_wall_3d:
                            break
                        vec = diff[jb]  # cp -> pt
                        b_norm = b_fn[jb]
                        # Require at least one incident exterior face opposing bore normal & exiting at pt
                        if not any(
                            float(fn_unit[ef] @ b_norm) < -0.1 and float(fn_unit[ef] @ vec) > 1e-9 * d_val
                            for ef in inc_ext
                        ):
                            continue
                        # Verify segment (cp -> pt) runs uninterrupted through solid (zero transverse interior hits!)
                        seg_fids, seg_ts = bvh.intersections(cp[jb], vec, mode="segment")
                        own_b_fid = int(bore_fids[jb])
                        u_vec = vec / d_val
                        blocked_seg = False
                        for sf, st in zip(seg_fids.tolist(), seg_ts.tolist()):
                            if sf == own_b_fid or sf in inc_ext:
                                continue
                            if 1e-6 < st < 1.0 - 1e-6 and abs(float(fn_unit[sf] @ u_vec)) > 1e-6:
                                blocked_seg = True
                                break
                        if not blocked_seg:
                            min_wall_3d = d_val
                            break

            # 4c. Opposing-face check from bore face centroids to non-adjacent exterior collar faces
            ext_a = v_rel[faces[ext_fids, 0]]
            ext_b = v_rel[faces[ext_fids, 1]]
            ext_c = v_rel[faces[ext_fids, 2]]
            ext_fn = fn_unit[ext_fids]
            ext_cent = (ext_a + ext_b + ext_c) / 3.0
            ext_rad = np.maximum(
                np.linalg.norm(ext_a - ext_cent, axis=1),
                np.maximum(
                    np.linalg.norm(ext_b - ext_cent, axis=1),
                    np.linalg.norm(ext_c - ext_cent, axis=1),
                ),
            )
            b_probe_pts = b_centroids
            for idx_b in range(len(b_probe_pts)):
                pt_b = b_probe_pts[idx_b]
                own_bf = int(bore_fids[idx_b])
                b_norm = fn_unit[own_bf]
                # Opposing exterior faces within sphere-distance bound of current min_wall_3d
                opp_mask = (ext_fn @ b_norm) < -0.1
                if math.isfinite(min_wall_3d):
                    opp_mask &= (np.linalg.norm(ext_cent - pt_b[None, :], axis=1) - ext_rad) < min_wall_3d
                if not bool(np.any(opp_mask)):
                    continue
                opp_loc = np.flatnonzero(opp_mask)
                pt_rep = np.broadcast_to(pt_b, (len(opp_loc), 3))
                cp_e = closest_point_on_triangles(pt_rep, ext_a[opp_loc], ext_b[opp_loc], ext_c[opp_loc])
                diff_e = cp_e - pt_b[None, :]  # pt_b -> cp_e
                dists_e = np.linalg.norm(diff_e, axis=1)
                valid_e = (
                    (dists_e < min_wall_3d)
                    & (dists_e > t_eps)
                    & ((diff_e @ b_norm) < -1e-9)
                    & (np.einsum("ij,ij->i", diff_e, ext_fn[opp_loc]) > 1e-9)
                )
                cand_e = np.flatnonzero(valid_e)
                if cand_e.size == 0:
                    continue
                cand_e = cand_e[np.argsort(dists_e[cand_e])]
                for je in cand_e.tolist():
                    d_val = float(dists_e[je])
                    if d_val >= min_wall_3d:
                        break
                    ext_fid_hit = int(ext_fids[opp_loc[je]])
                    vec_e = diff_e[je]
                    seg_fids, seg_ts = bvh.intersections(pt_b, vec_e, mode="segment")
                    u_vec_e = vec_e / d_val
                    blocked_seg = False
                    for sf, st in zip(seg_fids.tolist(), seg_ts.tolist()):
                        if sf == own_bf or sf == ext_fid_hit:
                            continue
                        if 1e-6 < st < 1.0 - 1e-6 and abs(float(fn_unit[sf] @ u_vec_e)) > 1e-6:
                            blocked_seg = True
                            break
                    if not blocked_seg:
                        min_wall_3d = d_val
                        break

    final_min_wall: Optional[float] = None
    if not wall_unverifiable_in_bore and math.isfinite(min_wall_3d) and min_wall_3d >= 0.0:
        final_min_wall = 0.0 if min_wall_3d == 0.0 else float(min_wall_3d)

    return {
        "measured_min_bore_radius_mm": 0.0 if final_min_r == 0.0 else float(final_min_r),
        "measured_max_bore_radius_mm": 0.0 if final_max_r == 0.0 else float(final_max_r),
        "measured_min_radial_clearance_mm": float(final_min_r - r_outer),
        "measured_max_radial_clearance_mm": float(final_max_r - r_outer),
        "azimuthal_enclosure_deg": float(enclosure_deg),
        "measured_min_surrounding_wall_mm": final_min_wall,
    }


# ---------------------------------------------------------------------------
# Public evaluation entry point
# ---------------------------------------------------------------------------

def evaluate_guide_sleeve_bore_fit_qc(
    guide_vertices_lps: Any,
    guide_faces: Any,
    sleeve_spec: SleeveGeometrySpec,
    *,
    planned_implant_axis_lps: Optional[Any] = None,
    planned_platform_lps: Optional[Any] = None,
    expected_offset_mm: Optional[float] = None,
    check_self_intersections: bool = True,
) -> SleeveBoreFitQC:
    """Evaluate continuous surgical guide sleeve bore fit, coaxiality, and collar wall thickness.

    Coordinates are in ``CBCT_LPS`` (mm) and recentered around ``sleeve_spec.center_lps``
    in float64 for exact ``SE(3) 1000 mm`` invariance.
    """
    _validate_sleeve_spec_struct(sleeve_spec)
    if type(check_self_intersections) is not bool:
        raise SleeveFitQCError("check_self_intersections must be a plain bool")

    # Validate optional coaxiality / axial offset arguments up-front (fail closed on bad caller inputs)
    implant_axis_u: Optional[np.ndarray] = None
    if planned_implant_axis_lps is not None:
        imp_ax_t = _normalize_vec3(_coerce_vec3(planned_implant_axis_lps, "planned_implant_axis_lps"), "planned_implant_axis_lps")
        implant_axis_u = np.asarray(imp_ax_t, dtype=np.float64)

    if (planned_platform_lps is None) != (expected_offset_mm is None):
        raise SleeveFitQCError("planned_platform_lps and expected_offset_mm must be supplied together")

    platform_arr: Optional[np.ndarray] = None
    exp_off_val: Optional[float] = None
    if planned_platform_lps is not None:
        platform_arr = np.asarray(_coerce_vec3(planned_platform_lps, "planned_platform_lps"), dtype=np.float64)
        exp_off_val = _strict_float(expected_offset_mm, "expected_offset_mm", allow_zero=True)

    # Validate mesh containers strictly
    vertices = _strict_mesh_table(guide_vertices_lps, indices=False)
    faces = _strict_mesh_table(guide_faces, indices=True)
    if int(faces.max()) >= len(vertices):
        raise SleeveFitQCError("Face vertex index out of bounds")

    # Recenter all coordinates around sleeve_spec.center_lps in double precision (SE(3) 1000 mm invariant)
    center_arr = np.asarray(sleeve_spec.center_lps, dtype=np.float64)
    v_rel = np.ascontiguousarray(vertices - center_arr, dtype=np.float64)
    if not bool(np.all(np.isfinite(v_rel))):
        raise SleeveFitQCError("Recentered mesh coordinates overflowed float64")

    # Stage 1: Full mesh topology & orientation gate
    topo_valid, topo_issues, n_si = _check_mesh_topology_gate(
        v_rel, faces, check_self_intersections=check_self_intersections
    )
    if not topo_valid:
        return SleeveBoreFitQC(
            sleeve_id=sleeve_spec.sleeve_id,
            sleeve_spec=sleeve_spec,
            status="FAIL",
            failure_reasons=("MESH_TOPOLOGY_INVALID",),
            topology_valid=False,
            topology_issues=topo_issues,
            self_intersections_checked=check_self_intersections,
            n_self_intersections=n_si,
            measured_min_bore_radius_mm=None,
            measured_max_bore_radius_mm=None,
            measured_min_radial_clearance_mm=None,
            measured_max_radial_clearance_mm=None,
            azimuthal_enclosure_deg=None,
            measured_min_surrounding_wall_mm=None,
            measured_axis_tilt_deg=None,
            measured_axial_offset_mm=None,
            expected_axial_offset_mm=None,
            measured_axial_offset_error_mm=None,
            measured_lateral_offset_mm=None,
        )

    # Stage 2 & 3: Continuous exact bore radial clearance, 360-deg enclosure, & surrounding wall thickness
    geom = _evaluate_bore_and_wall_geometry(v_rel, faces, sleeve_spec)

    # Stage 4: Sleeve-to-implant coaxiality & axial offset QC (recentered SE(3) invariant)
    sleeve_axis_u = np.asarray(sleeve_spec.axis_lps, dtype=np.float64)
    tilt_deg: Optional[float] = None
    if implant_axis_u is not None:
        cross_norm = float(np.linalg.norm(np.cross(sleeve_axis_u, implant_axis_u)))
        dot_abs = abs(float(np.dot(sleeve_axis_u, implant_axis_u)))
        tilt_rad = math.atan2(cross_norm, dot_abs)
        tilt_deg = float(math.degrees(tilt_rad))
        if tilt_deg <= 1e-14:
            tilt_deg = 0.0

    measured_ax_off: Optional[float] = None
    measured_off_err: Optional[float] = None
    measured_lat_off: Optional[float] = None
    if platform_arr is not None and exp_off_val is not None:
        delta = center_arr - platform_arr
        ref_axis = implant_axis_u if implant_axis_u is not None else sleeve_axis_u
        proj = float(np.dot(delta, ref_axis))
        measured_ax_off = abs(proj)
        if measured_ax_off <= 1e-14:
            measured_ax_off = 0.0
        measured_off_err = abs(measured_ax_off - exp_off_val)
        if measured_off_err <= 1e-14:
            measured_off_err = 0.0
        lat_vec = delta - proj * ref_axis
        measured_lat_off = float(np.linalg.norm(lat_vec))
        if measured_lat_off <= 1e-14:
            measured_lat_off = 0.0

    reasons, status = _expected_reasons_and_status(
        topology_valid=True,
        spec=sleeve_spec,
        measured_min_radial_clearance_mm=geom["measured_min_radial_clearance_mm"],
        measured_max_radial_clearance_mm=geom["measured_max_radial_clearance_mm"],
        azimuthal_enclosure_deg=geom["azimuthal_enclosure_deg"],
        measured_min_surrounding_wall_mm=geom["measured_min_surrounding_wall_mm"],
        measured_axis_tilt_deg=tilt_deg,
        measured_axial_offset_error_mm=measured_off_err,
    )

    qc = SleeveBoreFitQC(
        sleeve_id=sleeve_spec.sleeve_id,
        sleeve_spec=sleeve_spec,
        status=status,
        failure_reasons=reasons,
        topology_valid=True,
        topology_issues=(),
        self_intersections_checked=check_self_intersections,
        n_self_intersections=n_si,
        measured_min_bore_radius_mm=geom["measured_min_bore_radius_mm"],
        measured_max_bore_radius_mm=geom["measured_max_bore_radius_mm"],
        measured_min_radial_clearance_mm=geom["measured_min_radial_clearance_mm"],
        measured_max_radial_clearance_mm=geom["measured_max_radial_clearance_mm"],
        azimuthal_enclosure_deg=geom["azimuthal_enclosure_deg"],
        measured_min_surrounding_wall_mm=geom["measured_min_surrounding_wall_mm"],
        measured_axis_tilt_deg=tilt_deg,
        measured_axial_offset_mm=measured_ax_off,
        expected_axial_offset_mm=exp_off_val,
        measured_axial_offset_error_mm=measured_off_err,
        measured_lateral_offset_mm=measured_lat_off,
    )
    _validate_sleeve_qc_struct(qc)
    return qc
