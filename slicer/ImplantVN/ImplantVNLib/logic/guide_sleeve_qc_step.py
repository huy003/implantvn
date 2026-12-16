"""Chairside Slicer logic wrapper for surgical guide sleeve bore fit & wall QC (BSP-M6-03/04/05).

RESEARCH ONLY — NOT FOR CLINICAL USE.
- Strictly read-only, PHI-free, F06-compliant, ``allow_nan=False`` JSON-serializable summary.
- NEVER mutates ``ReviewGraph`` or approves any clinical artifact.
- Independently re-validates every ``SleeveBoreFitQC`` and nested ``SleeveGeometrySpec``
  struct (immune to instance ``.validate`` shadowing and class-level ``.validate`` monkeypatching).
"""
from __future__ import annotations

import json
import math
import re
import unicodedata
from typing import Any, Dict, List, Optional, Tuple

from ivn.bone_quality import BoneQualityError, reject_quantitative_density
from ivn.review import ReviewGraph
from ivn.sleeve_fit_qc import (
    SleeveBoreFitQC,
    SleeveFitQCError,
    SleeveGeometrySpec,
)

__all__ = [
    "GuideSleeveQCError",
    "sleeve_bore_fit_diagnostics",
]


class GuideSleeveQCError(ValueError):
    """Fail-closed error raised when sleeve bore fit QC diagnostics cannot be trusted."""


_EXPECTED_SPEC_FIELDS = frozenset(
    {
        "sleeve_id",
        "center_lps",
        "axis_lps",
        "outer_diameter_mm",
        "inner_diameter_mm",
        "height_mm",
        "radial_fit_clearance_mm",
        "min_radial_fit_clearance_mm",
        "max_radial_fit_clearance_mm",
        "min_surrounding_wall_mm",
        "max_axis_tilt_deg",
        "max_axial_offset_mm",
    }
)

_EXPECTED_QC_FIELDS = frozenset(
    {
        "sleeve_id",
        "sleeve_spec",
        "status",
        "failure_reasons",
        "topology_valid",
        "topology_issues",
        "self_intersections_checked",
        "n_self_intersections",
        "measured_min_bore_radius_mm",
        "measured_max_bore_radius_mm",
        "measured_min_radial_clearance_mm",
        "measured_max_radial_clearance_mm",
        "azimuthal_enclosure_deg",
        "measured_min_surrounding_wall_mm",
        "measured_axis_tilt_deg",
        "measured_axial_offset_mm",
        "expected_axial_offset_mm",
        "measured_axial_offset_error_mm",
        "measured_lateral_offset_mm",
        "frame",
        "evidence_tier",
        "review_mode",
        "requires_doctor_confirmation",
    }
)

_CANONICAL_REASONS: Tuple[str, ...] = (
    "MESH_TOPOLOGY_INVALID",
    "BORE_INTERFERENCE",
    "BORE_OVERSIZED_CLEARANCE",
    "BORE_INCOMPLETE_ENCLOSURE",
    "SURROUNDING_WALL_THIN",
    "AXIS_TILT_EXCEEDED",
    "AXIAL_OFFSET_EXCEEDED",
    "SLEEVE_UNVERIFIABLE",
)
_ALLOWED_REASONS = frozenset(_CANONICAL_REASONS)
_HARD_REASONS = frozenset(_CANONICAL_REASONS[:-1])
_ALLOWED_TOPO_ISSUES = frozenset(
    {
        "DEGENERATE_FACE",
        "BOUNDARY_EDGE",
        "NON_MANIFOLD_EDGE",
        "DUPLICATE_DIRECTED_HALF_EDGE",
        "PINCH_VERTEX",
        "NON_POSITIVE_COMPONENT_VOLUME",
        "SELF_INTERSECTION",
    }
)
_ALLOWED_STATUSES = frozenset({"PASS", "FAIL", "UNKNOWN"})

_MAX_COORD_MM = 1e140
_METRIC_TOL_MM = 1e-11
_ANGLE_TOL_DEG = 1e-11
_ENCLOSURE_TOL_DEG = 1e-9
_AXIS_UNIT_TOL = 1e-6

# Independent zero-echo PHI / DICOM PS3.15 + F06 identifier sanitizer (tamper-proof against ivn monkeypatching)
_CONFUSABLE_MAP = str.maketrans(
    {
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
_F06_TOKEN_CI_RE = re.compile(
    r"(?:^|[^A-Za-z])"
    r"(?:h[\s_.:;|-]*u|hu|g[\s_.:;|-]*v|gv)(?=$|[^A-Za-z])"
    r"|(?:^|[^A-Za-z])(?:hu|gv)[\s_.:;|-]*\d+"
    r"|\d+[\s_.:;|-]*(?:hu|gv)(?=$|[^A-Za-z])"
    r"|(?:^|[^A-Za-z])d[\s_.:;|-]?[1-5](?=$|[^A-Za-z0-9])",
    re.IGNORECASE,
)
_F06_CAMEL_CS_RE = re.compile(
    r"(?:^|[^A-Za-z]|(?<=[a-z]))"
    r"(?:H[\s_.:;|-]*U|HU|G[\s_.:;|-]*V|GV)(?![a-z])"
    r"|(?:^|[^A-Za-z]|(?<=[a-z]))D[\s_.:;|-]?[1-5](?=$|[^A-Za-z0-9])"
)
_FORBIDDEN_LITERAL_RE = re.compile(
    r"^(?:nan|inf|\+inf|-inf|infinity|\+infinity|-infinity|null|none|true|false)$",
    re.IGNORECASE,
)


def _check_clean_id_independent(value: object) -> str:
    if type(value) is not str:
        raise GuideSleeveQCError("Identifier must be a plain str")
    if not value or not value.strip() or len(value) > 128 or value != value.strip():
        raise GuideSleeveQCError("Identifier violates technical format constraints")
    for ch in value:
        code = ord(ch)
        if code < 32 or code == 127:
            raise GuideSleeveQCError("Identifier contains forbidden control characters")
        if unicodedata.category(ch) in {"Cc", "Cf", "Zl", "Zp", "Cs", "Co", "Cn"}:
            raise GuideSleeveQCError("Identifier contains forbidden Unicode control/format characters")

    cleaned = unicodedata.normalize("NFKC", value).translate(_CONFUSABLE_MAP)
    folded = unicodedata.normalize("NFD", cleaned).replace("\u0111", "d").replace("\u0110", "D")
    folded = "".join(ch for ch in folded if unicodedata.category(ch) != "Mn")

    if _FORBIDDEN_LITERAL_RE.fullmatch(folded):
        raise GuideSleeveQCError("Identifier contains forbidden literal token")
    if (
        _PHI_PATH_RE.search(cleaned)
        or _PHI_EMAIL_RE.search(cleaned)
        or _PHI_DATE_RE.search(cleaned)
        or _PHI_UID_UUID_RE.search(cleaned)
        or _PHI_DICOM_TAG_RE.search(folded)
        or _PHI_MARKER_TOKEN_RE.search(folded)
        or _PHI_CAMEL_MARKER_RE.search(folded)
    ):
        raise GuideSleeveQCError("Identifier rejected by privacy safety policy")

    stripped_digits = _PHI_STRIP_SEP_RE.sub("", folded)
    if re.search(r"\d{9,}", folded) or re.search(r"\d{9,}", stripped_digits):
        raise GuideSleeveQCError("Identifier rejected by numeric privacy policy")

    if (
        _F06_KEYWORD_RE.search(folded)
        or _F06_TOKEN_CI_RE.search(folded)
        or _F06_CAMEL_CS_RE.search(folded)
    ):
        raise GuideSleeveQCError("Identifier rejected by F06 safety policy")

    try:
        reject_quantitative_density(cleaned, _path="identifier")
        reject_quantitative_density(folded, _path="identifier")
    except BoneQualityError:
        raise GuideSleeveQCError("Identifier rejected by F06 safety policy") from None

    return value


def _check_plain_vec3(val: object) -> Tuple[float, float, float]:
    if type(val) is not tuple or len(val) != 3:
        raise GuideSleeveQCError("Expected plain 3-tuple of finite floats")
    for c in val:
        if type(c) is not float or not math.isfinite(c) or abs(c) > _MAX_COORD_MM:
            raise GuideSleeveQCError("Expected finite plain float coordinate")
    return val


def _check_opt_float(val: object, *, allow_negative: bool = False) -> Optional[float]:
    if val is None:
        return None
    if type(val) is not float or not math.isfinite(val) or abs(val) > _MAX_COORD_MM:
        raise GuideSleeveQCError("Expected finite plain float or None")
    if not allow_negative and val < 0.0:
        raise GuideSleeveQCError("Expected non-negative float")
    return val


def _independently_verify_qc(obj: object) -> Dict[str, Any]:
    """Independently verify SleeveBoreFitQC and nested SleeveGeometrySpec without trusting .validate()."""
    if type(obj) is not SleeveBoreFitQC:
        raise GuideSleeveQCError("Expected exact SleeveBoreFitQC instance")
    qc_dict = object.__getattribute__(obj, "__dict__")
    if (
        type(qc_dict) is not dict
        or not all(type(k) is str for k in dict.keys(qc_dict))
        or "validate" in qc_dict
        or set(dict.keys(qc_dict)) != _EXPECTED_QC_FIELDS
    ):
        raise GuideSleeveQCError("Tampered or invalid SleeveBoreFitQC instance dictionary")

    spec = dict.__getitem__(qc_dict, "sleeve_spec")
    if type(spec) is not SleeveGeometrySpec:
        raise GuideSleeveQCError("Expected exact SleeveGeometrySpec instance")
    spec_dict = object.__getattribute__(spec, "__dict__")
    if (
        type(spec_dict) is not dict
        or not all(type(k) is str for k in dict.keys(spec_dict))
        or "validate" in spec_dict
        or set(dict.keys(spec_dict)) != _EXPECTED_SPEC_FIELDS
    ):
        raise GuideSleeveQCError("Tampered or invalid SleeveGeometrySpec instance dictionary")

    spec_sid = _check_clean_id_independent(dict.__getitem__(spec_dict, "sleeve_id"))
    center = _check_plain_vec3(dict.__getitem__(spec_dict, "center_lps"))
    axis = _check_plain_vec3(dict.__getitem__(spec_dict, "axis_lps"))
    ax_norm = math.sqrt(axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2])
    if not math.isfinite(ax_norm) or abs(ax_norm - 1.0) > _AXIS_UNIT_TOL:
        raise GuideSleeveQCError("Sleeve axis_lps must be a unit vector")

    od = dict.__getitem__(spec_dict, "outer_diameter_mm")
    id_mm = dict.__getitem__(spec_dict, "inner_diameter_mm")
    h = dict.__getitem__(spec_dict, "height_mm")
    rad_clr = dict.__getitem__(spec_dict, "radial_fit_clearance_mm")
    min_clr_lim = dict.__getitem__(spec_dict, "min_radial_fit_clearance_mm")
    max_clr_lim = dict.__getitem__(spec_dict, "max_radial_fit_clearance_mm")
    min_wall_lim = dict.__getitem__(spec_dict, "min_surrounding_wall_mm")
    max_tilt_lim = dict.__getitem__(spec_dict, "max_axis_tilt_deg")
    max_off_lim = dict.__getitem__(spec_dict, "max_axial_offset_mm")

    spec_nums = (od, id_mm, h, rad_clr, min_clr_lim, max_clr_lim, min_wall_lim, max_tilt_lim, max_off_lim)
    if any(type(x) is not float or not math.isfinite(x) or abs(x) > _MAX_COORD_MM for x in spec_nums):
        raise GuideSleeveQCError("Invalid numeric values in SleeveGeometrySpec")
    if (
        id_mm <= 0.0
        or od <= id_mm
        or h <= 0.0
        or min_clr_lim < 0.0
        or rad_clr < 0.0
        or max_clr_lim < min_clr_lim
        or not (min_clr_lim - _METRIC_TOL_MM <= rad_clr <= max_clr_lim + _METRIC_TOL_MM)
        or min_wall_lim <= 0.0
        or max_tilt_lim < 0.0
        or max_tilt_lim > 90.0
        or max_off_lim < 0.0
    ):
        raise GuideSleeveQCError("Inconsistent limits in SleeveGeometrySpec")

    sid = _check_clean_id_independent(dict.__getitem__(qc_dict, "sleeve_id"))
    if sid != spec_sid:
        raise GuideSleeveQCError("sleeve_id mismatch between QC result and sleeve_spec")

    frame = dict.__getitem__(qc_dict, "frame")
    tier = dict.__getitem__(qc_dict, "evidence_tier")
    mode = dict.__getitem__(qc_dict, "review_mode")
    req_doc = dict.__getitem__(qc_dict, "requires_doctor_confirmation")
    if (
        type(frame) is not str
        or frame != "CBCT_LPS"
        or type(tier) is not str
        or tier != "ESTIMATED"
        or type(mode) is not str
        or mode != "draft_ai"
        or req_doc is not True
    ):
        raise GuideSleeveQCError("Tampered governance or frame attributes on SleeveBoreFitQC")

    status = dict.__getitem__(qc_dict, "status")
    reasons = dict.__getitem__(qc_dict, "failure_reasons")
    topo_ok = dict.__getitem__(qc_dict, "topology_valid")
    topo_issues = dict.__getitem__(qc_dict, "topology_issues")
    si_checked = dict.__getitem__(qc_dict, "self_intersections_checked")
    n_si = dict.__getitem__(qc_dict, "n_self_intersections")

    if (
        type(status) is not str
        or status not in _ALLOWED_STATUSES
        or type(reasons) is not tuple
        or any(type(r) is not str or r not in _ALLOWED_REASONS for r in reasons)
        or len(set(reasons)) != len(reasons)
        or type(topo_ok) is not bool
        or type(topo_issues) is not tuple
        or any(type(x) is not str or x not in _ALLOWED_TOPO_ISSUES for x in topo_issues)
        or len(set(topo_issues)) != len(topo_issues)
        or topo_ok != (len(topo_issues) == 0)
        or type(si_checked) is not bool
    ):
        raise GuideSleeveQCError("Invalid status, failure_reasons, or topology metadata")

    if not si_checked:
        if n_si is not None:
            raise GuideSleeveQCError("Inconsistent self_intersections metadata")
    else:
        if n_si is not None:
            if type(n_si) is not int or n_si < 0:
                raise GuideSleeveQCError("Invalid n_self_intersections value")
            if n_si > 0 and ("SELF_INTERSECTION" not in topo_issues or topo_ok):
                raise GuideSleeveQCError("Inconsistent self-intersection topology failure")
        elif topo_ok:
            raise GuideSleeveQCError("Missing n_self_intersections on valid checked mesh")
    if "SELF_INTERSECTION" in topo_issues and (not si_checked or n_si is None or n_si <= 0):
        raise GuideSleeveQCError("Inconsistent SELF_INTERSECTION issue")

    min_r = _check_opt_float(dict.__getitem__(qc_dict, "measured_min_bore_radius_mm"))
    max_r = _check_opt_float(dict.__getitem__(qc_dict, "measured_max_bore_radius_mm"))
    min_clr = _check_opt_float(dict.__getitem__(qc_dict, "measured_min_radial_clearance_mm"), allow_negative=True)
    max_clr = _check_opt_float(dict.__getitem__(qc_dict, "measured_max_radial_clearance_mm"), allow_negative=True)
    enc_deg = _check_opt_float(dict.__getitem__(qc_dict, "azimuthal_enclosure_deg"))
    min_wall = _check_opt_float(dict.__getitem__(qc_dict, "measured_min_surrounding_wall_mm"))
    tilt_deg = _check_opt_float(dict.__getitem__(qc_dict, "measured_axis_tilt_deg"))
    ax_off = _check_opt_float(dict.__getitem__(qc_dict, "measured_axial_offset_mm"))
    exp_off = _check_opt_float(dict.__getitem__(qc_dict, "expected_axial_offset_mm"))
    off_err = _check_opt_float(dict.__getitem__(qc_dict, "measured_axial_offset_error_mm"))
    lat_off = _check_opt_float(dict.__getitem__(qc_dict, "measured_lateral_offset_mm"))

    if not topo_ok:
        if any(
            x is not None
            for x in (min_r, max_r, min_clr, max_clr, enc_deg, min_wall, tilt_deg, ax_off, exp_off, off_err, lat_off)
        ):
            raise GuideSleeveQCError("Measured geometry must be None when mesh topology is invalid")
        exp_reasons: Tuple[str, ...] = ("MESH_TOPOLOGY_INVALID",)
        exp_status = "FAIL"
    else:
        r_outer = od / 2.0
        if (min_r is None) != (min_clr is None):
            raise GuideSleeveQCError("Inconsistent minimum bore radius / clearance fields")
        if min_r is not None and min_clr is not None:
            if not math.isclose(min_clr, min_r - r_outer, rel_tol=1e-12, abs_tol=1e-12):
                raise GuideSleeveQCError("Forged measured_min_radial_clearance_mm")
        if (max_r is None) != (max_clr is None):
            raise GuideSleeveQCError("Inconsistent maximum bore radius / clearance fields")
        if max_r is not None and max_clr is not None:
            if not math.isclose(max_clr, max_r - r_outer, rel_tol=1e-12, abs_tol=1e-12):
                raise GuideSleeveQCError("Forged measured_max_radial_clearance_mm")
            if min_r is None or max_r < min_r - _METRIC_TOL_MM:
                raise GuideSleeveQCError("Inconsistent min/max bore radius ordering")
        if enc_deg is not None and enc_deg > 360.0 + 1e-12:
            raise GuideSleeveQCError("azimuthal_enclosure_deg out of [0, 360]")
        if tilt_deg is not None and tilt_deg > 90.0 + 1e-12:
            raise GuideSleeveQCError("measured_axis_tilt_deg out of [0, 90]")

        offset_quad = (ax_off, exp_off, off_err, lat_off)
        n_off = sum(x is not None for x in offset_quad)
        if n_off not in (0, 4):
            raise GuideSleeveQCError("Inconsistent axial offset field presence")
        if n_off == 4:
            assert ax_off is not None and exp_off is not None and off_err is not None
            if not math.isclose(off_err, abs(ax_off - exp_off), rel_tol=1e-12, abs_tol=1e-12):
                raise GuideSleeveQCError("Forged measured_axial_offset_error_mm")

        recomp: List[str] = []
        if min_clr is not None and min_clr < min_clr_lim - _METRIC_TOL_MM:
            recomp.append("BORE_INTERFERENCE")
        if max_clr is not None and max_clr > max_clr_lim + _METRIC_TOL_MM:
            recomp.append("BORE_OVERSIZED_CLEARANCE")
        if enc_deg is not None and enc_deg < 360.0 - _ENCLOSURE_TOL_DEG:
            recomp.append("BORE_INCOMPLETE_ENCLOSURE")
        if min_wall is not None and min_wall < min_wall_lim - _METRIC_TOL_MM:
            recomp.append("SURROUNDING_WALL_THIN")
        if tilt_deg is not None and tilt_deg > max_tilt_lim + _ANGLE_TOL_DEG:
            recomp.append("AXIS_TILT_EXCEEDED")
        if off_err is not None and off_err > max_off_lim + _METRIC_TOL_MM:
            recomp.append("AXIAL_OFFSET_EXCEEDED")
        if any(v is None for v in (min_clr, max_clr, enc_deg, min_wall)):
            recomp.append("SLEEVE_UNVERIFIABLE")
        exp_reasons = tuple(recomp)
        if any(r in _HARD_REASONS for r in exp_reasons):
            exp_status = "FAIL"
        elif "SLEEVE_UNVERIFIABLE" in exp_reasons:
            exp_status = "UNKNOWN"
        else:
            exp_status = "PASS"

    if reasons != exp_reasons or status != exp_status:
        raise GuideSleeveQCError("Forged status or failure_reasons on SleeveBoreFitQC")

    # Also invoke class-level validator (defense in depth)
    try:
        SleeveBoreFitQC.validate(obj)
        SleeveGeometrySpec.validate(spec)
    except (SleeveFitQCError, TypeError, ValueError, AttributeError):
        raise GuideSleeveQCError("Class-level sleeve QC validation failed") from None

    return {
        "sleeve_id": sid,
        "status": status,
        "failure_reasons": list(reasons),
        "topology_valid": topo_ok,
        "topology_issues": list(topo_issues),
        "self_intersections_checked": si_checked,
        "n_self_intersections": n_si,
        "measured_min_bore_radius_mm": min_r,
        "measured_max_bore_radius_mm": max_r,
        "measured_min_radial_clearance_mm": min_clr,
        "measured_max_radial_clearance_mm": max_clr,
        "azimuthal_enclosure_deg": enc_deg,
        "measured_min_surrounding_wall_mm": min_wall,
        "measured_axis_tilt_deg": tilt_deg,
        "measured_axial_offset_mm": ax_off,
        "expected_axial_offset_mm": exp_off,
        "measured_axial_offset_error_mm": off_err,
        "measured_lateral_offset_mm": lat_off,
        "spec": {
            "sleeve_id": spec_sid,
            "center_lps": [center[0], center[1], center[2]],
            "axis_lps": [axis[0], axis[1], axis[2]],
            "outer_diameter_mm": od,
            "inner_diameter_mm": id_mm,
            "height_mm": h,
            "radial_fit_clearance_mm": rad_clr,
            "min_radial_fit_clearance_mm": min_clr_lim,
            "max_radial_fit_clearance_mm": max_clr_lim,
            "min_surrounding_wall_mm": min_wall_lim,
            "max_axis_tilt_deg": max_tilt_lim,
            "max_axial_offset_mm": max_off_lim,
        },
    }


def _inspect_review_graph_readonly(review_graph: object) -> Tuple[bool, Optional[int], Optional[bool]]:
    if review_graph is None:
        return False, None, None
    if not isinstance(review_graph, ReviewGraph):
        raise GuideSleeveQCError("review_graph must be a ReviewGraph instance or None")
    artifacts = review_graph.a
    n_arts = len(artifacts)
    all_approved = bool(n_arts > 0 and all(art.state == "approved" for art in artifacts.values()))
    return True, int(n_arts), all_approved


def sleeve_bore_fit_diagnostics(
    qc_results: Any,
    *,
    case_tag: str = "case",
    review_graph: Optional[Any] = None,
) -> Dict[str, Any]:
    """Build a tamper-proof, PHI-free, ``allow_nan=False`` JSON summary for sleeve bore fit QC.

    Independently re-validates every ``SleeveBoreFitQC`` struct (immune to ``.validate``
    shadowing or class-level monkeypatching) and NEVER mutates ``review_graph``.
    """
    clean_tag = _check_clean_id_independent(case_tag)
    rg_checked, rg_count, rg_all_approved = _inspect_review_graph_readonly(review_graph)

    if type(qc_results) is SleeveBoreFitQC:
        items_raw: Tuple[Any, ...] = (qc_results,)
    elif type(qc_results) in (list, tuple):
        if len(qc_results) == 0:
            raise GuideSleeveQCError("qc_results must contain at least one SleeveBoreFitQC result")
        items_raw = tuple(qc_results)
    else:
        raise GuideSleeveQCError("qc_results must be a SleeveBoreFitQC or non-empty list/tuple thereof")

    per_sleeve: List[Dict[str, Any]] = []
    seen_ids: set[str] = set()
    for item in items_raw:
        entry = _independently_verify_qc(item)
        sid = entry["sleeve_id"]
        if sid in seen_ids:
            raise GuideSleeveQCError("Duplicate sleeve_id in qc_results batch")
        seen_ids.add(sid)
        per_sleeve.append(entry)

    statuses = [s["status"] for s in per_sleeve]
    n_passed = sum(1 for st in statuses if st == "PASS")
    n_failed = sum(1 for st in statuses if st == "FAIL")
    n_unknown = sum(1 for st in statuses if st == "UNKNOWN")

    if n_failed > 0:
        overall_status = "FAIL"
    elif n_unknown > 0:
        overall_status = "UNKNOWN"
    else:
        overall_status = "PASS"

    def _agg_min(key: str) -> Optional[float]:
        vals = [s[key] for s in per_sleeve]
        if any(v is None for v in vals):
            return None
        return float(min(vals))

    def _agg_max(key: str, *, require_all: bool = True) -> Optional[float]:
        vals = [s[key] for s in per_sleeve]
        if require_all:
            if any(v is None for v in vals):
                return None
            return float(max(vals))
        present = [v for v in vals if v is not None]
        return float(max(present)) if present else None

    all_reasons_set = {r for s in per_sleeve for r in s["failure_reasons"]}
    ordered_reasons = [r for r in _CANONICAL_REASONS if r in all_reasons_set]

    payload: Dict[str, Any] = {
        "case_tag": clean_tag,
        "frame": "CBCT_LPS",
        "evidence_tier": "ESTIMATED",
        "review_mode": "draft_ai",
        "requires_doctor_confirmation": True,
        "phi_free": True,
        "overall_status": overall_status,
        "n_sleeves": len(per_sleeve),
        "n_passed": n_passed,
        "n_failed": n_failed,
        "n_unknown": n_unknown,
        "min_radial_clearance_mm": _agg_min("measured_min_radial_clearance_mm"),
        "max_radial_clearance_mm": _agg_max("measured_max_radial_clearance_mm", require_all=True),
        "min_azimuthal_enclosure_deg": _agg_min("azimuthal_enclosure_deg"),
        "min_surrounding_wall_mm": _agg_min("measured_min_surrounding_wall_mm"),
        "max_axis_tilt_deg": _agg_max("measured_axis_tilt_deg", require_all=False),
        "max_axial_offset_error_mm": _agg_max("measured_axial_offset_error_mm", require_all=False),
        "failure_reasons": ordered_reasons,
        "review_graph_checked": rg_checked,
        "review_graph_artifact_count": rg_count,
        "review_graph_all_approved": rg_all_approved,
        "sleeves": per_sleeve,
    }

    try:
        json.dumps(payload, allow_nan=False, ensure_ascii=False, sort_keys=True)
    except (TypeError, ValueError):
        raise GuideSleeveQCError("Diagnostics summary failed allow_nan=False JSON validation") from None

    return payload
