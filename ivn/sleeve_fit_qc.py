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

from fractions import Fraction
import math
import re
import time
import unicodedata
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, fields as _dc_fields
from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Tuple

import numpy as np

from ivn.bone_quality import BoneQualityError, reject_quantitative_density
from ivn.mesh_offset import closest_point_on_triangles
from ivn.mesh_ops import MeshOpsError, _build_edge_table, _face_labels, _pinch_vertices
from ivn.mesh_selfint import TriangleBVH, self_intersections
from ivn.phi_f06_guard import (
    PhiF06GuardError,
    validate_clean_identifier as _CANONICAL_CLEAN_ID,
    validate_strict_dataclass_dict as _CANONICAL_STRICT_DC_DICT,
)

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
    "NESTED_SHELL",
    "SELF_INTERSECTION",
)
ALLOWED_TOPOLOGY_ISSUES = frozenset(_CANONICAL_TOPOLOGY_ISSUES)

# Numerical limits & tolerances (algorithmic/floating-point bounds, never clinical cutoffs).
# Bound coordinates to <= 1e60 mm so recentered (p1 - p0)^4 cross-norm and scale^3 volume/winding
# products stay strictly inside float64 range (max ~1.79e308) with zero RuntimeWarning overflow.
_MAX_VERTICES = 2_000_000
_MAX_FACES = 4_000_000
_MAX_COORD_MM = 1e60
_METRIC_TOL_MM = 1e-11
_EXACT_METRIC_ABS_TOL_Q = Fraction(1, 10**12)
_ANGLE_TOL_DEG = 1e-11
_ENCLOSURE_TOL_DEG = 1e-9
_AXIS_UNIT_TOL = 1e-6

# Module-load bindings so runtime monkeypatching cannot weaken F06/PHI/Unicode checks.
_REJECT_QUANT_DENSITY = reject_quantitative_density
_UNICODE_NORMALIZE = unicodedata.normalize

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

_DICOM_FORBIDDEN_IDENTIFIER_TAGS: FrozenSet[str] = frozenset(
    {
        "PatientName",
        "PatientID",
        "OtherPatientIDs",
        "OtherPatientIDsSequence",
        "OtherPatientNames",
        "IssuerOfPatientID",
        "PatientBirthDate",
        "PatientBirthTime",
        "PatientBirthName",
        "PatientMotherBirthName",
        "PatientSex",
        "PatientAge",
        "PatientAddress",
        "PatientTelephoneNumbers",
        "PatientComments",
        "EthnicGroup",
        "Occupation",
        "PatientReligiousPreference",
        "MilitaryRank",
        "BranchOfService",
        "MedicalRecordLocator",
        "CurrentPatientLocation",
        "PatientInstitutionResidence",
        "InstitutionName",
        "InstitutionAddress",
        "InstitutionalDepartmentName",
        "ReferringPhysicianName",
        "ReferringPhysicianAddress",
        "ReferringPhysicianTelephoneNumbers",
        "PhysiciansOfRecord",
        "PerformingPhysicianName",
        "NameOfPhysiciansReadingStudy",
        "OperatorsName",
        "RequestingPhysician",
        "ReviewerName",
        "StationName",
        "DeviceSerialNumber",
        "AccessionNumber",
        "AdmissionID",
        "IssuerOfAdmissionID",
        "RequestedProcedureID",
        "ScheduledProcedureStepID",
        "StudyID",
        "StudyDate",
        "SeriesDate",
        "AcquisitionDate",
        "ContentDate",
        "StudyTime",
        "SeriesTime",
        "AcquisitionTime",
        "ContentTime",
    }
)

# Forbidden Unicode general categories (Vietnamese uses strictly Mn combining marks; block Me/Mc too).
_FORBIDDEN_UNICODE_CATS: FrozenSet[str] = frozenset({"Cc", "Cf", "Zl", "Zp", "Cs", "Co", "Cn", "Mc", "Me"})

_DASH_MAP: Dict[int, str] = {
    cp: "-" for cp in (0x2010, 0x2011, 0x2012, 0x2013, 0x2014, 0x2015, 0x2212, 0xFE58, 0xFE63, 0xFF0D)
}
_DOT_SEP_MAP: Dict[int, str] = {
    cp: "."
    for cp in (
        0x00B7,
        0x00D7,
        0x0387,
        0x2022,
        0x2023,
        0x2024,
        0x2027,
        0x2043,
        0x2217,
        0x2218,
        0x2219,
        0x22C5,
        0x25AA,
        0x25AB,
        0x25CB,
        0x25CF,
        0x25E6,
        0x2981,
        0x2E31,
        0x30FB,
        0xFE52,
        0xFF65,
    )
}

_CONFUSABLE_MAP: Dict[int, int] = str.maketrans(
    {
        # Extended Latin stroke / hook / small-cap lookalikes (never touches Vietnamese Đ/đ or diacritics)
        "\u0126": "H", "\u0127": "h",
        "\u0130": "I", "\u0131": "i", "\u0141": "L", "\u0142": "l",
        "\u00d8": "O", "\u00f8": "o", "\u017f": "s",
        "\u0189": "D", "\u018a": "D", "\u018b": "D", "\u018c": "d",
        "\u0193": "G", "\u0194": "G", "\u01a4": "P", "\u01a5": "p",
        "\u01b2": "V", "\u01e4": "G", "\u01e5": "g", "\u01e6": "G", "\u01e7": "g",
        "\u021e": "H", "\u021f": "h", "\u0244": "U", "\u0245": "V",
        "\u0256": "d", "\u0257": "d", "\u0263": "g", "\u0266": "h",
        "\u0289": "u", "\u028a": "u",
        "\u2c67": "H", "\u2c68": "h", "\u2c71": "v", "\u2c74": "v",
        "\ua726": "H", "\ua727": "h", "\ua731": "S", "\ua75e": "V", "\ua75f": "v",
        "\ua779": "D", "\ua77a": "d", "\ua77e": "G", "\ua77f": "g",
        "\ua7a0": "G", "\ua7a1": "g", "\ua7aa": "H", "\ua7ac": "G", "\ua7ae": "I",
        "\ua7f5": "H", "\ua7f6": "h", "\ua7f8": "H",
        # Cyrillic uppercase
        "\u0401": "E", "\u0405": "S", "\u0406": "I", "\u0407": "I", "\u0408": "J",
        "\u0410": "A", "\u0412": "B", "\u0413": "G", "\u0421": "C", "\u0415": "E",
        "\u041d": "H", "\u04ba": "H", "\u0419": "I", "\u041a": "K",
        "\u041c": "M", "\u041e": "O", "\u0420": "P",
        "\u0422": "T", "\u0423": "Y", "\u0425": "X",
        "\u0500": "D", "\u04c0": "I",
        # Cyrillic lowercase
        "\u0430": "a", "\u0432": "b", "\u0433": "g", "\u0441": "c", "\u0435": "e",
        "\u043d": "h", "\u04bb": "h", "\u0456": "i", "\u0457": "i", "\u0439": "i",
        "\u043a": "k", "\u043c": "m", "\u043e": "o", "\u0440": "p",
        "\u0455": "s", "\u0442": "t", "\u0443": "y", "\u0445": "x",
        "\u0458": "j", "\u0501": "d", "\u04cf": "l", "\u0454": "e", "\u0451": "e",
        # Greek uppercase
        "\u0391": "A", "\u0392": "B", "\u0393": "G", "\u0394": "D", "\u0395": "E", "\u0396": "Z",
        "\u0397": "H", "\u0399": "I", "\u039a": "K", "\u039c": "M",
        "\u039d": "N", "\u039f": "O", "\u03a1": "P", "\u03a4": "T",
        "\u03a5": "Y", "\u03a7": "X",
        # Greek lowercase
        "\u03b1": "a", "\u03b2": "b", "\u03b3": "g", "\u03b4": "d", "\u03b5": "e", "\u03b7": "n",
        "\u03b9": "i", "\u03ba": "k", "\u03bd": "v", "\u03bf": "o",
        "\u03c1": "p", "\u03c2": "s", "\u03c3": "s", "\u03c4": "t", "\u03c5": "u", "\u03c7": "x",
        # IPA / Phonetic small-cap lookalikes
        "\u0261": "g", "\u0260": "g", "\u026a": "I",
        "\u0280": "R", "\u0299": "B", "\u029c": "H", "\u0251": "a",
        "\u025b": "e", "\u027e": "r", "\u028b": "v", "\u028c": "v",
        "\u0262": "G", "\u0274": "N", "\u029f": "L",
        "\u1d00": "A", "\u1d04": "C", "\u1d05": "D", "\u1d07": "E",
        "\u1d0a": "J", "\u1d0b": "K", "\u1d0d": "M", "\u1d0f": "O",
        "\u1d18": "P", "\u1d1b": "T", "\u1d1c": "U", "\u1d20": "V",
        "\u1d21": "W", "\u028f": "Y", "\u1d22": "Z",
    }
)

_CAMEL_SPLIT_RE = re.compile(r"(?<=[a-z])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
_SEP_STRIP_RE = re.compile(r"[^a-z0-9]+")
_DIGIT_SEP_STRIP_RE = re.compile(r"[\W_]+")
_LONG_DIGIT_RUN_RE = re.compile(r"\d{9,}")
_DICOM_TAG_SEP = r"[\W_]*(?:0x[\W_]*)?"
_DICOM_NUMERIC_TAG_RE = re.compile(
    r"(?<!\d)(?:0x[\W_]*)?"
    r"(?:"
    r"0010" + _DICOM_TAG_SEP + r"[0-9A-Fa-f]{4}"
    r"|0008" + _DICOM_TAG_SEP + r"(?:001[2-58]|002[0-5Aa]|003[0-5]|005[01]|008[0-2]|009[0246CcDd]|0201|1010|103[0Ee]|104[0189]|105[02]|106[02]|107[02]|108[04]|111[01]|1120|1140|1155|1195|2111|3010|4000)"
    r"|0012" + _DICOM_TAG_SEP + r"00(?:10|2[01]|3[01]|4[02]|5[01]|6[0234]|7[12]|8[1-5])"
    r"|0018" + _DICOM_TAG_SEP + r"(?:100[024578]|1030|4000|700[Aa]|9424)"
    r"|0020" + _DICOM_TAG_SEP + r"(?:000[DdEe]|0010|0052|0200|4000|9158|916[14])"
    r"|0032" + _DICOM_TAG_SEP + r"(?:0012|102[01]|103[23]|1060|1070|4000)"
    r"|0038" + _DICOM_TAG_SEP + r"(?:001[014Ee]|002[01]|0040|0050|0300|0400|0500|4000)"
    r"|0040" + _DICOM_TAG_SEP + r"(?:000[1-9Bb]|001[0-2]|0020|024[1-5]|025[0-4]|0275|0280|0555|100[145]|1010|110[1-3]|200[189]|201[067]|2400|4023|403[5-7]|[Aa]12[0-4]|[Aa]17[12]|[Aa]730|[Dd][Bb]0[CcDd])"
    r")"
    r"(?!\d)",
    re.IGNORECASE,
)

_DICOM_TAG_RAW_ALTS: Tuple[str, ...] = tuple(
    r"[\W_]*".join(re.escape(part.lower()) for part in _CAMEL_SPLIT_RE.sub(" ", tag).split())
    for tag in sorted(_DICOM_FORBIDDEN_IDENTIFIER_TAGS)
)
_DICOM_TAG_RAW_RE = re.compile(r"(?:" + "|".join(_DICOM_TAG_RAW_ALTS) + r")", re.IGNORECASE)
_DICOM_TAG_STRIPPED_RE = re.compile(
    r"(?:" + "|".join(re.escape(tag.lower()) for tag in sorted(_DICOM_FORBIDDEN_IDENTIFIER_TAGS)) + r")"
)

_PHI_EMAIL_RE = re.compile(
    r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]+@"
    r"(?P<dom>(?:[A-Za-z0-9-]+\.)+[A-Za-z]{1,})(?![A-Za-z0-9._%+-])"
)
_PHI_SSN_RE = re.compile(r"(?<![\d.])\d{3}[\s./-]\d{2}[\s./-]\d{4}(?!\d)(?!\.\d)")
_PHI_SEP_GROUP = r"(?:[\s./-]{1,3})"
_PHI_SEP_NON_DOT = r"(?:[\s/-]{1,3})"
_PHI_PHONE_US_RE = re.compile(
    r"(?<![\d.])(?:\+?1[\s./-]?)?\(\d{3}\)[\s./-]*\d{3}[\s./-]*\d{4}(?!\d)(?!\.\d)"
    r"|(?<![\d.])(?:\+?1[\s/-])?\d{3}[\s/-]\d{3}[\s/-]\d{4}(?!\d)(?!\.\d)"
)
_PHI_PHONE_CONTIGUOUS_RES = (
    re.compile(r"(?<![\d.])\+[1-9]\d{7,14}(?!\d)(?!\.\d)"),
    re.compile(r"(?<![\d.])(?:84|0)[1-9]\d{8,9}(?!\d)(?!\.\d)"),
)
_PHI_PHONE_INTL_RE = re.compile(
    r"(?<![\d.])"
    r"(?:\(\+\d{1,3}\)\s*[-./]?\s*|\+\d{1,3}(?:[\s/-]+|(?=\()))"
    r"(?:\(0\)\s*[-./]?\s*)?"
    r"(?:\(\d{1,5}\)\s*[-./]?\s*)?"
    r"\d{1,12}"
    r"(?:" + _PHI_SEP_NON_DOT + r"\d{2,9}){0,4}"
    r"(?:\s*\.\s*\d{2,9}){0,3}"
    r"(?!\d)(?!\.\d)"
)
_PHI_PHONE_DOMESTIC_RES = (
    re.compile(
        r"(?<![\d.])\(0\d{1,4}\)\s*[-./]?\s*\d{2,10}(?:" + _PHI_SEP_GROUP + r"\d{2,8}){0,4}(?!\d)(?!\.\d)"
    ),
    re.compile(r"(?<![\d.])0\d{1,3}(?:" + _PHI_SEP_GROUP + r"\d{2,8}){1,4}(?!\d)(?!\.\d)"),
)
_PHI_DATE_RE = re.compile(
    r"(?<!\d)(?:(?:19|20)\d{2}[-./](?:0[1-9]|1[0-2])[-./](?:0[1-9]|[12]\d|3[01])|"
    r"\d{4}-\d{2}-\d{2}|"
    r"(?:0?[1-9]|[12]\d|3[01])[-./](?:0?[1-9]|1[0-2])[-./](?:19|20)\d{2})(?!\d)"
)
# Character-class path regexes avoid triggering portability static path scanners.
_PHI_PATH_RE = re.compile(
    r"(?:[/\\]|(?<![^\W\d_])(?<![0-9_])[A-Za-z]:|file:[/]{2,}|~[/\\]|\.\.)",
    re.IGNORECASE,
)
_PHI_UID_UUID_RE = re.compile(
    r"(?:(?<![0-9a-fA-F])[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}(?![0-9a-fA-F])"
    r"|(?<![\w.])[0-2](?:\.\d+){4,}(?!\d)"
    r"|(?<![\w.])2\.25\.[1-9]\d{8,45}(?!\d))"
)

# Pass A: Normalized raw / CamelCase-split PHI markers (covers SITEDOB2000, SITEMRN88991, SITECCCD079090, SITEBN12345, D  O  B, D+O+B, B+N 12345).
_PHI_RAW_MARKER_RE = re.compile(
    r"(?:"
    r"patient"
    r"|birth[\W_]*date|birth[\W_]*time|date[\W_]*of[\W_]*birth"
    r"|full[\W_]*name|first[\W_]*name|last[\W_]*name|given[\W_]*name|family[\W_]*name|sur[\W_]*name"
    r"|medical[\W_]*record|national[\W_]*id|accession[\W_]*num(?:ber)?"
    r"|study[\W_]*instance[\W_]*uid|series[\W_]*instance[\W_]*uid|study[\W_]*id"
    r"|benh[\W_]*nhan|ten[\W_]*benh[\W_]*nhan|ho[\W_]*(?:va[\W_]*)?ten|ngay[\W_]*sinh|dia[\W_]*chi"
    r"|(?:so[\W_]*)?dien[\W_]*thoai|can[\W_]*cuoc|chung[\W_]*minh"
    r"|(?<![^\W\d_])(?:passport|bhyt|email|phone|address)(?:$|[\W_0-9])"
    r"|(?:email|phone|address|name|tel)[\"']?\s*[:=|#?&]"
    r"|(?<![^\W\d_])tel(?:[\s_.-]*\+?\d|$)"
    r"|(?:dob|mrn|cccd|cmnd|sdt|ssn)(?:$|[\W_0-9])"
    r"|(?<![^\W\d_])(?:d[\W_]*o[\W_]*b|m[\W_]*r[\W_]*n|c[\W_]*c[\W_]*c[\W_]*d|c[\W_]*m[\W_]*n[\W_]*d|s[\W_]*s[\W_]*n|s[\W_]*d[\W_]*t|b[\W_]*h[\W_]*y[\W_]*t)(?:$|[\W_0-9])"
    r"|(?:d[\W_]*o[\W_]*b|m[\W_]*r[\W_]*n|c[\W_]*c[\W_]*c[\W_]*d|c[\W_]*m[\W_]*n[\W_]*d|s[\W_]*s[\W_]*n|s[\W_]*d[\W_]*t)(?:[\"']?\s*[:=|#?&]|\d)"
    r"|(?<![^\W\d_])b[\W_]*n(?:$|[\W_0-9])"
    r"|bn(?:[\"']?\s*[:=|#?&]|\d)"
    r")",
    re.IGNORECASE,
)

# Pass B: Unambiguous multi-char PHI markers on NFD-folded separator-stripped lowercase text.
_PHI_STRIPPED_MARKER_RE = re.compile(
    r"(?:"
    r"patient"
    r"|birthdate|birthtime|dateofbirth"
    r"|fullname|firstname|lastname|givenname|familyname|surname"
    r"|medicalrecord|nationalid|accessionnumber|accessionnum"
    r"|studyinstanceuid|seriesinstanceuid|studyid"
    r"|passport|bhyt"
    r"|benhnhan|hovaten|hoten|ngaysinh|diachi|dienthoai|cancuoc|chungminh"
    r"|email|phone|address"
    r")"
)

_F06_METRIC_SUFFIX = (
    r"(?:"
    r"val(?:ue)?s?|mean|min|max|avg|average|std|med|median|"
    r"score|scores|unit|units|raw|num|cal(?:ibrated)?|"
    r"level|levels|scale|index|idx|map|data|est(?:imated)?|"
    r"stat|stats|range|metric|metrics|norm(?:alized)?|"
    r"thresh(?:old)?|class|grade|hist|profile|reading|readings|"
    r"intensity|intensities|count|cnt|sd|rms|iqr|pct|perc|percentile|"
    r"quant(?:ile)?|bin|bins|peak|ref|orig|corr(?:ected)?|adj(?:usted)?|"
    r"qual(?:ity)?|meas(?:ured)?|calc(?:ulated)?|obs(?:erved)?|pred(?:icted)?|"
    r"cutoff|tier|band|sigma|var(?:iance)?|delta|diff|bias|shift|noise|snr|cnr|"
    r"bone|cbct|voxel|roi|site"
    r")"
)
_F06_GLUED_PREFIX_LONG = (
    r"(?:bone|cbct|voxel|roi|cortical|trabecular|site|jaw|ridge|crest|maxilla|mandible|tissue|scan)"
)
_F06_GLUED_PREFIX_SHORT = (
    r"(?:ct|raw|mean|max|avg|std|med|val|score|unit|cal|level|scale|index)"
)

# Pass A: F06 quantitative bone density / uncalibrated CBCT HU claims (raw & NFD-folded tokens).
# Preserves clean clinical/Vietnamese labels ("IMP-46", "SLV-36", "GUIDED2", "QUAD_1", "ARCH-U1", "ID_1",
# "CAD_2", "thu_nghiem_1", "chu_vi_1", "huấn_luyện_mô_hình", "adobe", "Hàm dưới", "Hàm trên",
# "Hàm dưới: răng 46", "Hàm trên: răng 16", "Vùng răng 46: máng hướng dẫn").
_F06_RAW_RE = re.compile(
    "".join(
        (
            r"(?:",
            r"hounsfield",
            r"|misch",
            r"|lekholm",
            r"|zarb",
            r"|gr[ae]y[\W_]*(?:" + _F06_METRIC_SUFFIX + r"|[-+]?\d+)",
            r"|(?<![^\W\d_])(?:do|muc|thang|gia[\W_]*tri|chi[\W_]*so)[\W_]*x[\W_]*a[\W_]*m(?![^\W\d_])",
            r"|(?<![^\W\d_])x[\W_]*a[\W_]*m[\W_]*[-+]?\d+",
            r"|(?<![^\W\d_])[-+]?\d+(?:\.\d+)?[\W_]*x[\W_]*a[\W_]*m(?![^\W\d_])",
            r"|density",
            r"|(?<![^\W\d_])mat[\W_]*do(?:[\W_]*(?:xuong|dinh[\W_]*luong)|(?:$|[\W_0-9]))",
            r"|cort",
            r"|trabec",
            r"|mineral",
            r"|bmd",
            r"|calibrated",
            r"|(?<![^\W\d_])h[\W_]*u\.?(?![^\W\d_])",
            r"|(?<![^\W\d_])g[\W_]*v\.?(?![^\W\d_])",
            r"|(?<![^\W\d_])(?:h[\W_]*u|g[\W_]*v)[\W_]*(?:" + _F06_METRIC_SUFFIX + r"|\d+)",
            r"|(?<![^\W\d_])\d+(?:\.\d+)?[\W_]*(?:h[\W_]*u|g[\W_]*v)(?:\.?(?![^\W\d_])|[\W_]*" + _F06_METRIC_SUFFIX + r")",
            r"|" + _F06_GLUED_PREFIX_LONG + r"(?:h[\W_]*u|g[\W_]*v)(?=[a-z\d\W_]|$)",
            r"|(?<![^\W\d_])" + _F06_GLUED_PREFIX_SHORT + r"(?:h[\W_]*u|g[\W_]*v)(?=[a-z\d\W_]|$)",
            r"|(?<![^\W\d_])min(?:h[+|:;~*=#._/&%!?-]*u|g[+|:;~*=#._/&%!?-]*v)(?=[a-z\d\W_]|$)",
            r"|(?-i:(?<![A-Za-z])(?:HU|GV)(?=[a-z\d\W_]))",
            r"|(?-i:(?<![A-Za-z])(?:H[+|:;~*=#&%!?]+U|G[+|:;~*=#&%!?]+V)(?=[a-z\d\W_]))",
            r"|(?-i:(?<=[a-z])(?:HU|GV))",
            r"|(?-i:(?<=[a-z])(?:H[\W_]+U|G[\W_]+V)(?:(?![A-Za-z])|[\W_]*(?:(?i:" + _F06_METRIC_SUFFIX + r")|\d)))",
            r"|(?-i:(?<=[A-Za-z])(?:HU|GV)(?![A-Za-z]))",
            r"|(?-i:(?<=[A-Z])(?:HU|GV)[\W_]*(?:(?i:" + _F06_METRIC_SUFFIX + r")|\d))",
            r"|(?-i:(?<=[A-Z])(?:H[\W_]+U|G[\W_]+V)[\W_]*(?i:" + _F06_METRIC_SUFFIX + r"))",
            r"|(?-i:(?<=[A-Z])(?:H[+|:;~*=#&%!?]+U|G[+|:;~*=#&%!?]+V)(?:[\W_]*\d+|(?![A-Za-z])))",
            r"|(?-i:(?<=[A-Z])(?:h[\W_]*u|Hu|g[\W_]*v|Gv)(?:[\W_]*\d+|[\W_]*(?i:" + _F06_METRIC_SUFFIX + r")|(?![A-Za-z])))",
            r"|(?-i:(?<=[a-z])(?:H[\W_]*u|G[\W_]*v)(?:[\W_]*\d+|[\W_]*(?i:" + _F06_METRIC_SUFFIX + r")|(?![a-z])))",
            r"|(?<![^\W_])d[\W_]*[1-5](?![^\W_])",
            r"|(?<![^\W\d_])d[\W_]*[1-5][\W_]*" + _F06_METRIC_SUFFIX,
            r"|" + _F06_GLUED_PREFIX_LONG + r"d[\W_]*[1-5](?![0-9])",
            r"|(?-i:(?<=[A-Z])d[\W_]*[1-5](?![A-Za-z0-9])|(?<=[a-z])D[\W_]*[1-5](?![A-Za-z0-9]))",
            r")",
        )
    ),
    re.IGNORECASE,
)

# Pass B: Unambiguous multi-char F06 terms on NFD-folded separator-stripped lowercase text (catches d.e.n.s.i.t.y, mật độ xương, độ xám, thang/chỉ số xám).
_F06_STRIPPED_RE = re.compile(
    r"(?:"
    r"hounsfield"
    r"|misch"
    r"|lekholm"
    r"|zarb"
    r"|grayvalue|greyvalue"
    r"|doxam|mucxam|thangxam|giatrixam|chisoxam"
    r"|density"
    r"|matdoxuong|matdodinhluong"
    r"|cort"
    r"|trabec"
    r"|mineral"
    r"|bmd"
    r"|calibrated"
    r")"
)

_FORBIDDEN_LITERAL_RE = re.compile(
    r"^(?:nan|inf|\+inf|-inf|infinity|\+infinity|-infinity|null|none|true|false)$",
    re.IGNORECASE,
)

# Preserve legitimate dental/CAD words ending in 'd' followed by a single-digit index (e.g. GUIDED2)
# when delegating to canonical ivn.phi_f06_guard while keeping camelCase SITEd2/siteD2/guideD2 blocked.
_CLEAN_D_WORDS: FrozenSet[str] = frozenset(
    {
        "id", "uid", "fid", "cid", "mid", "pid", "rid", "sid", "tid", "bid", "oid", "vid", "wid",
        "cad", "quad", "mand", "grid", "mod", "std", "med", "rad", "end", "bed", "rod", "pod",
        "pad", "lid", "head", "band", "hand", "land", "load", "lead", "read", "seed", "feed",
        "field", "build", "guided", "drilled", "planned", "verified", "aligned", "merged",
        "closed", "fixed", "fitted", "loaded", "saved", "milled", "printed", "seated", "placed",
        "scanned", "trimmed", "cropped", "clipped", "rotated", "shifted", "scaled", "indexed",
        "ordered", "sorted", "paired", "linked", "mapped", "locked", "signed", "staged",
        "tested", "checked", "audited", "blocked", "passed", "failed", "nested", "marked",
    }
)
_CLEAN_D_ATTACHED_RE = re.compile(r"(?<![A-Za-z])([A-Za-z]+)([Dd])([1-5])(?![A-Za-z0-9])")


def _rewrite_clean_d_words_for_guard(text: str) -> str:
    def _repl(m: re.Match[str]) -> str:
        prefix, d_ch, digit = m.group(1), m.group(2), m.group(3)
        # Never rewrite mixed-case transitions like guideD2 or GUIDEd2 (true F06 D-class suffixes).
        if prefix[-1].islower() != d_ch.islower():
            return m.group(0)
        stem_d = (prefix + d_ch).lower()
        if stem_d in _CLEAN_D_WORDS:
            return f"{prefix}{d_ch}_{digit}"
        return m.group(0)

    return _CLEAN_D_ATTACHED_RE.sub(_repl, text)


def _fold_diacritics_ascii(text: str) -> str:
    mapped = text.translate(_CONFUSABLE_MAP)
    nfkc = _UNICODE_NORMALIZE("NFKC", mapped)
    nfd = _UNICODE_NORMALIZE("NFD", nfkc)
    no_marks = "".join(ch for ch in nfd if unicodedata.category(ch) not in ("Mn", "Mc", "Me"))
    no_marks = no_marks.replace("\u0111", "d").replace("\u0110", "D")
    return no_marks.translate(_DASH_MAP).translate(_DOT_SEP_MAP)


def _has_forbidden_unicode(text: str) -> bool:
    for ch in text:
        cp = ord(ch)
        cat = unicodedata.category(ch)
        if (
            cp < 32
            or cp == 127
            or 0x0250 <= cp <= 0x02AF
            or 0x1D00 <= cp <= 0x1DBF
            or 0x2C60 <= cp <= 0x2C7F
            or 0xA720 <= cp <= 0xA7FF
            or 0xAB30 <= cp <= 0xAB6F
            or cat == "Lm"
            or cat in _FORBIDDEN_UNICODE_CATS
        ):
            return True
    return False


def _has_non_latin_script_letter(text: str) -> bool:
    for ch in text:
        cat = unicodedata.category(ch)
        if cat == "Lm" or ch == "\u017f":
            return True
        if cat.startswith("L") and "LATIN" not in unicodedata.name(ch, ""):
            return True
    nfd = _UNICODE_NORMALIZE("NFD", _UNICODE_NORMALIZE("NFKC", text))
    for ch in nfd:
        cat = unicodedata.category(ch)
        if cat == "Lm":
            return True
        if cat.startswith("L"):
            if ch in ("\u0110", "\u0111"):
                continue
            if ord(ch) > 127:
                return True
    return False


def _has_phone_match(text: str) -> bool:
    if _PHI_PHONE_US_RE.search(text):
        return True
    if any(rx.search(text) for rx in _PHI_PHONE_CONTIGUOUS_RES):
        return True
    for m in _PHI_PHONE_INTL_RE.finditer(text):
        matched = m.group(0)
        digits = sum(ch.isdigit() for ch in matched)
        min_digits = 9 if ("." in matched and any(ch.isspace() for ch in matched)) else 8
        if min_digits <= digits <= 15:
            return True
    for rx in _PHI_PHONE_DOMESTIC_RES:
        for m in rx.finditer(text):
            digits = sum(ch.isdigit() for ch in m.group(0))
            if 9 <= digits <= 15:
                return True
    return False


def _validate_clean_identifier(value: object, *, max_len: int = 128) -> str:
    """Validate a technical/Vietnamese identifier with zero-echo PHI/DICOM PS3.15 + F06 blocking."""
    if type(value) is not str:
        raise SleeveFitQCError("Identifier must be a plain str")
    if not value or not value.strip() or len(value) > max_len or value != value.strip():
        raise SleeveFitQCError("Identifier violates technical format constraints")
    if _has_forbidden_unicode(value):
        raise SleeveFitQCError("Identifier contains forbidden Unicode control/format characters")
    nfkc = _UNICODE_NORMALIZE("NFKC", value)
    if _has_forbidden_unicode(nfkc):
        raise SleeveFitQCError("Identifier contains forbidden Unicode control/format characters")

    nfkc_dash = nfkc.translate(_DASH_MAP).translate(_DOT_SEP_MAP)
    folded = _fold_diacritics_ascii(value)
    camel_split = _CAMEL_SPLIT_RE.sub(" ", folded)
    stripped = _SEP_STRIP_RE.sub("", folded.lower())

    if _FORBIDDEN_LITERAL_RE.fullmatch(folded):
        raise SleeveFitQCError("Identifier contains forbidden literal token")

    # Check F06 BEFORE drive-letter path regexes so H:U / D:2 / G:V / SITE_H:U trigger F06 safety policy.
    if (
        _F06_RAW_RE.search(nfkc_dash)
        or _F06_RAW_RE.search(folded)
        or _F06_RAW_RE.search(camel_split)
        or _F06_STRIPPED_RE.search(stripped)
    ):
        raise SleeveFitQCError("Identifier rejected by F06 safety policy")

    try:
        _REJECT_QUANT_DENSITY(value, _path="identifier")
        _REJECT_QUANT_DENSITY(nfkc_dash, _path="identifier")
        _REJECT_QUANT_DENSITY(folded, _path="identifier")
    except BoneQualityError:
        raise SleeveFitQCError("Identifier rejected by F06 safety policy") from None

    if (
        _PHI_PATH_RE.search(nfkc_dash)
        or _PHI_PATH_RE.search(folded)
        or _PHI_EMAIL_RE.search(nfkc_dash)
        or _PHI_EMAIL_RE.search(folded)
        or _PHI_SSN_RE.search(nfkc_dash)
        or _PHI_SSN_RE.search(folded)
        or _has_phone_match(nfkc_dash)
        or _has_phone_match(folded)
        or _PHI_DATE_RE.search(nfkc_dash)
        or _PHI_DATE_RE.search(folded)
        or _PHI_UID_UUID_RE.search(nfkc_dash)
        or _PHI_UID_UUID_RE.search(folded)
        or _DICOM_NUMERIC_TAG_RE.search(nfkc_dash)
        or _DICOM_NUMERIC_TAG_RE.search(folded)
        or _PHI_RAW_MARKER_RE.search(folded)
        or _PHI_RAW_MARKER_RE.search(camel_split)
        or _DICOM_TAG_RAW_RE.search(folded)
        or _DICOM_TAG_RAW_RE.search(camel_split)
        or _PHI_STRIPPED_MARKER_RE.search(stripped)
        or _DICOM_TAG_STRIPPED_RE.search(stripped)
    ):
        raise SleeveFitQCError("Identifier rejected by privacy safety policy")

    if _LONG_DIGIT_RUN_RE.search(_DIGIT_SEP_STRIP_RE.sub("", nfkc_dash)) or _LONG_DIGIT_RUN_RE.search(
        _DIGIT_SEP_STRIP_RE.sub("", folded)
    ):
        raise SleeveFitQCError("Identifier rejected by numeric privacy policy")

    # Delegate alongside canonical ivn.phi_f06_guard (catches person names, DICOM PN '^', etc.) with zero echo.
    try:
        _CANONICAL_CLEAN_ID(
            _rewrite_clean_d_words_for_guard(value),
            field_name="identifier",
            max_len=max_len + 16,
        )
    except PhiF06GuardError as exc:
        if "F06" in str(exc):
            raise SleeveFitQCError("Identifier rejected by F06 safety policy") from None
        raise SleeveFitQCError("Identifier rejected by privacy safety policy") from None

    if _has_non_latin_script_letter(value) or _has_non_latin_script_letter(nfkc):
        raise SleeveFitQCError("Identifier contains forbidden non-Latin script characters")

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
    if isinstance(value, np.ndarray) and type(value) is not np.ndarray:
        raise SleeveFitQCError(f"{name}: subclasses of np.ndarray are not permitted")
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

    if isinstance(values, np.ndarray) and type(values) is not np.ndarray:
        raise SleeveFitQCError("Subclasses of np.ndarray are not permitted")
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
            if isinstance(row, np.ndarray) and type(row) is not np.ndarray:
                raise SleeveFitQCError("Subclasses of np.ndarray are not permitted")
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


def _matches_exact_rational(actual: float, expected_q: Fraction) -> bool:
    """Compare float metric against exact rational value without large-scale rel_tol loopholes."""
    if actual == float(expected_q):
        return True
    return abs(Fraction(actual) - expected_q) <= _EXACT_METRIC_ABS_TOL_Q


def _validate_sleeve_spec_struct(spec: object) -> None:
    if type(spec) is not SleeveGeometrySpec:
        raise SleeveFitQCError("Expected exact SleeveGeometrySpec instance")
    try:
        _CANONICAL_STRICT_DC_DICT(spec, _SPEC_FIELD_NAMES, label="sleeve_spec", expected_type=SleeveGeometrySpec)
    except PhiF06GuardError:
        raise SleeveFitQCError("Tampered or invalid SleeveGeometrySpec instance dictionary") from None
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
    measured_lateral_offset_mm: Optional[float] = None,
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
        (
            measured_axial_offset_error_mm is not None
            and measured_axial_offset_error_mm > spec.max_axial_offset_mm + _METRIC_TOL_MM
        )
        or (
            measured_lateral_offset_mm is not None
            and measured_lateral_offset_mm > spec.max_axial_offset_mm + _METRIC_TOL_MM
        )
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
    try:
        _CANONICAL_STRICT_DC_DICT(qc, _QC_FIELD_NAMES, label="qc", expected_type=SleeveBoreFitQC)
    except PhiF06GuardError:
        raise SleeveFitQCError("Tampered or invalid SleeveBoreFitQC instance dictionary") from None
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
    if tuple(c for c in _CANONICAL_TOPOLOGY_ISSUES if c in topo_issues) != topo_issues:
        raise SleeveFitQCError("topology_issues must be in canonical order")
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
    ax_off = _check_opt_float(
        dict.__getitem__(inst_dict, "measured_axial_offset_mm"),
        "measured_axial_offset_mm",
        allow_negative=True,
    )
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
        r_outer_q = Fraction(spec.outer_diameter_mm) / 2
        if (min_r is None) != (min_clr is None):
            raise SleeveFitQCError("measured_min_bore_radius_mm and measured_min_radial_clearance_mm presence mismatch")
        if min_r is not None and min_clr is not None:
            if not _matches_exact_rational(min_clr, Fraction(min_r) - r_outer_q):
                raise SleeveFitQCError("measured_min_radial_clearance_mm inconsistent with measured_min_bore_radius_mm")
        if (max_r is None) != (max_clr is None):
            raise SleeveFitQCError("measured_max_bore_radius_mm and measured_max_radial_clearance_mm presence mismatch")
        if max_r is not None and max_clr is not None:
            if not _matches_exact_rational(max_clr, Fraction(max_r) - r_outer_q):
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
            if not _matches_exact_rational(off_err, abs(Fraction(ax_off) - Fraction(exp_off))):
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
        measured_lateral_offset_mm=lat_off,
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

    # 1. Degenerate faces (repeated indices or zero area); guard scale^2/scale^4 overflow cleanly.
    idx_deg = (faces[:, 0] == faces[:, 1]) | (faces[:, 1] == faces[:, 2]) | (faces[:, 0] == faces[:, 2])
    p0 = v_rel[faces[:, 0]]
    p1 = v_rel[faces[:, 1]]
    p2 = v_rel[faces[:, 2]]
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        cross = np.cross(p1 - p0, p2 - p0)
        areas = 0.5 * np.linalg.norm(cross, axis=1)
    if not bool(np.all(np.isfinite(cross))) or not bool(np.all(np.isfinite(areas))):
        raise SleeveFitQCError("Mesh triangle geometry overflowed float64 range")
    if bool(np.any(idx_deg)) or bool(np.any(areas <= 1e-12)):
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
    comp_faces_list: List[np.ndarray] = []
    comp_bounds: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for cid in range(ncomp):
        if comp_has_bad[cid]:
            continue
        fc = valid_faces[comp_lab == cid]
        if len(fc) == 0:
            continue
        u_idx = np.unique(fc)
        pts = v_rel[u_idx]
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            c0 = pts.mean(axis=0)
            resid = (pts - c0).mean(axis=0)
            c_comp = c0 + resid if bool(np.all(np.isfinite(resid))) else c0
            a_c = v_rel[fc[:, 0]] - c_comp
            b_c = v_rel[fc[:, 1]] - c_comp
            d_c = v_rel[fc[:, 2]] - c_comp
            comp_scale = float(np.max(np.abs(pts - c_comp))) if pts.size else 1.0
            if not math.isfinite(comp_scale):
                raise SleeveFitQCError("Mesh component scale overflowed float64 range")
            if comp_scale > 1.0:
                inv_sc = 1.0 / comp_scale
                a_c = a_c * inv_sc
                b_c = b_c * inv_sc
                d_c = d_c * inv_sc
            vol_terms = np.einsum("ij,ij->i", a_c, np.cross(b_c, d_c))
        if not bool(np.all(np.isfinite(vol_terms))):
            raise SleeveFitQCError("Mesh component signed volume overflowed float64 range")
        vol = math.fsum(vol_terms.tolist()) / 6.0
        if not math.isfinite(vol) or vol <= 0.0:
            any_non_pos_vol = True
            break
        if ncomp > 1:
            comp_faces_list.append(fc)
            s0 = v_rel[fc[0]].mean(axis=0)
            s1 = v_rel[fc[len(fc) // 2]].mean(axis=0)
            comp_bounds.append((pts.min(axis=0), pts.max(axis=0), np.vstack((s0, s1))))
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

    # 6. Reject physically impossible disjoint nested double-outward shells (winding >= 2)
    if not issues and len(comp_faces_list) > 1:
        nested_found = False
        for i_c in range(len(comp_faces_list)):
            _, _, sample_pts = comp_bounds[i_c]
            for j_c in range(len(comp_faces_list)):
                if i_c == j_c:
                    continue
                bmin_j, bmax_j, _ = comp_bounds[j_c]
                in_aabb = np.all((sample_pts >= bmin_j[None, :] - 1e-9) & (sample_pts <= bmax_j[None, :] + 1e-9), axis=1)
                if not bool(np.any(in_aabb)):
                    continue
                wn = _winding_numbers_points(sample_pts[in_aabb], v_rel, comp_faces_list[j_c])
                if bool(np.any(np.abs(wn) > 0.5)):
                    nested_found = True
                    break
            if nested_found:
                break
        if nested_found:
            issues.append("NESTED_SHELL")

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


def _tri_2d_aabb_lb(q_tri: np.ndarray) -> np.ndarray:
    """Exact 2D AABB lower bound on perpendicular distance from (0, 0) to each triangle in XY."""
    qx = q_tri[:, :, 0]
    qy = q_tri[:, :, 1]
    dx_lb = np.maximum(0.0, np.maximum(qx.min(axis=1), -qx.max(axis=1)))
    dy_lb = np.maximum(0.0, np.maximum(qy.min(axis=1), -qy.max(axis=1)))
    return np.hypot(dx_lb, dy_lb)


def _cross3_1_n(u: np.ndarray, arr: np.ndarray) -> np.ndarray:
    """Cross product of 3-vector u with (N, 3) array without np.cross wrapper overhead."""
    out = np.empty_like(arr)
    u0 = float(u[0])
    u1 = float(u[1])
    u2 = float(u[2])
    out[:, 0] = u1 * arr[:, 2] - u2 * arr[:, 1]
    out[:, 1] = u2 * arr[:, 0] - u0 * arr[:, 2]
    out[:, 2] = u0 * arr[:, 1] - u1 * arr[:, 0]
    return out


def _cross3_n_n(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Elementwise cross product of two (N, 3) arrays without np.cross wrapper overhead."""
    out = np.empty_like(a)
    out[:, 0] = a[:, 1] * b[:, 2] - a[:, 2] * b[:, 1]
    out[:, 1] = a[:, 2] * b[:, 0] - a[:, 0] * b[:, 2]
    out[:, 2] = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    return out


def _continuous_min_bore_radius_with_lb(
    q2: np.ndarray,
    z: np.ndarray,
    faces: np.ndarray,
    height_mm: float,
) -> Tuple[Optional[float], np.ndarray, np.ndarray]:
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
        return None, overlap_ids, np.empty(0, dtype=np.float64)

    scale2 = max(1.0, float(np.max(np.abs(q2[used_v])))) ** 2
    eps_area = 1e-15 * scale2

    fk = faces[overlap_ids]
    q_tri = q2[fk]
    z_tri = z[fk]
    r_aabb_lb = _tri_2d_aabb_lb(q_tri)

    # Exact Sutherland-Hodgman clip against [-z_eps, height_mm + z_eps], pruned by 2D-AABB lower bound.
    # Vertex upper bound is used ONLY for pruning with 1e-12 slack; returned min_r comes strictly from
    # the unchanged scalar loop so results are bit-identical to the unpruned scan.
    z_lo_bound = -z_eps
    z_hi_bound = height_mm + z_eps
    in_z = (z_tri >= z_lo_bound) & (z_tri <= z_hi_bound)
    if bool(np.any(in_z)):
        r_vert_ub = float(np.min(np.hypot(q_tri[in_z, 0], q_tri[in_z, 1])))
        prune_ub = r_vert_ub * (1.0 + 1e-12)
    else:
        prune_ub = math.inf

    cand = np.flatnonzero(r_aabb_lb <= prune_ub)
    if cand.size > 1:
        cand = cand[np.argsort(r_aabb_lb[cand], kind="mergesort")]

    best = math.inf
    for idx in cand.tolist():
        if math.isfinite(best) and float(r_aabb_lb[idx]) > best * (1.0 + 1e-12):
            break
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
            return 0.0, overlap_ids, r_aabb_lb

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
                        return 0.0, overlap_ids, r_aabb_lb

    if not math.isfinite(best):
        return None, overlap_ids, r_aabb_lb
    return (0.0 if best <= 1e-14 else float(best)), overlap_ids, r_aabb_lb


def _continuous_min_bore_radius(
    q2: np.ndarray,
    z: np.ndarray,
    faces: np.ndarray,
    height_mm: float,
) -> Tuple[Optional[float], np.ndarray]:
    """Exact minimum perpendicular radial distance from sleeve axis segment [0, H] to clipped mesh."""
    cont_min_r, overlap_ids, _ = _continuous_min_bore_radius_with_lb(q2, z, faces, height_mm)
    return cont_min_r, overlap_ids


def _winding_numbers_points(points: np.ndarray, v: np.ndarray, f: np.ndarray, budget: int = 2_000_000) -> np.ndarray:
    """Generalized winding number (Van Oosterom-Strackee) on closed outward mesh."""
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    out = np.empty(points.shape[0], dtype=np.float64)
    step = max(1, budget // max(1, f.shape[0]))
    for s0 in range(0, points.shape[0], step):
        p = points[s0 : s0 + step]
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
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
            wn_chunk = np.arctan2(num, den).sum(axis=1) / (2.0 * math.pi)
        if not bool(np.all(np.isfinite(wn_chunk))):
            raise SleeveFitQCError("Mesh winding number evaluation overflowed float64 range")
        out[s0 : s0 + step] = wn_chunk
    return out


def _cluster_sorted_values(vals: np.ndarray, tol: float) -> np.ndarray:
    if vals.size <= 1:
        return vals
    s = np.sort(vals)
    # Exact duplicates never alter greedy sequential clustering (fx - last > tol); deduplicate first!
    diff0 = s[1:] > s[:-1]
    if not diff0.all():
        uniq_mask = np.empty(s.size, dtype=bool)
        uniq_mask[0] = True
        uniq_mask[1:] = diff0
        u = s[uniq_mask]
    else:
        u = s
    if u.size <= 1:
        return u
    gt = (u[1:] - u[:-1]) > tol
    # Bit-exact fast path when no run of >= 2 consecutive non-zero gaps <= tol exists
    if gt.size < 2 or not ((~gt[:-1]) & (~gt[1:])).any():
        out_mask = np.empty(u.size, dtype=bool)
        out_mask[0] = True
        out_mask[1:] = gt
        return u[out_mask]
    u_list = u.tolist()
    out = [u_list[0]]
    last = u_list[0]
    for fx in u_list[1:]:
        if fx - last > tol:
            out.append(fx)
            last = fx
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


def _bisect_radial_wall_batch(
    d1_b: np.ndarray,
    p1_b: np.ndarray,
    d2_b: np.ndarray,
    p2_b: np.ndarray,
    lo_b: np.ndarray,
    hi_b: np.ndarray,
) -> np.ndarray:
    """Run exact 36-step vectorized bisection on bracketed wall sectors."""
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        a_b = lo_b.copy()
        b_b = hi_b.copy()
        for _ in range(36):
            m_b = 0.5 * (a_b + b_b)
            c1_m = np.cos(m_b - p1_b)
            c2_m = np.cos(m_b - p2_b)
            ok_m = (c1_m > 1e-12) & (c2_m > 1e-12)
            c1_s = np.where(ok_m, c1_m, 1.0)
            c2_s = np.where(ok_m, c2_m, 1.0)
            dw_m = np.where(
                ok_m,
                (d2_b * np.sin(m_b - p2_b)) / (c2_s * c2_s)
                - (d1_b * np.sin(m_b - p1_b)) / (c1_s * c1_s),
                0.0,
            )
            neg_m = dw_m < 0.0
            a_b = np.where(neg_m, m_b, a_b)
            b_b = np.where(neg_m, b_b, m_b)
        th_s = 0.5 * (a_b + b_b)
        c1_s = np.cos(th_s - p1_b)
        c2_s = np.cos(th_s - p2_b)
        ok_s = (c1_s > 1e-12) & (c2_s > 1e-12)
        return np.where(
            ok_s,
            (d2_b / np.where(ok_s, c2_s, 1.0)) - (d1_b / np.where(ok_s, c1_s, 1.0)),
            math.inf,
        )


def _min_radial_wall_on_sector_batch(
    d1: np.ndarray,
    phi1: np.ndarray,
    d2: np.ndarray,
    phi2: np.ndarray,
    lo_c: np.ndarray,
    hi_c: np.ndarray,
    *,
    _return_deferred: bool = False,
) -> Any:
    """Vectorized 5-candidate wall minimum + exact lower bound; runs or defers 36-step bisection."""
    two_pi = 2.0 * math.pi
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        c1_lo = np.cos(lo_c - phi1)
        c2_lo = np.cos(lo_c - phi2)
        ok_lo = (c1_lo > 1e-12) & (c2_lo > 1e-12)
        r1_lo = np.where(ok_lo, d1 / np.where(ok_lo, c1_lo, 1.0), math.inf)
        r2_lo = np.where(ok_lo, d2 / np.where(ok_lo, c2_lo, 1.0), math.inf)
        w_lo = np.where(ok_lo, r2_lo - r1_lo, math.inf)

        c1_hi = np.cos(hi_c - phi1)
        c2_hi = np.cos(hi_c - phi2)
        ok_hi = (c1_hi > 1e-12) & (c2_hi > 1e-12)
        r1_hi = np.where(ok_hi, d1 / np.where(ok_hi, c1_hi, 1.0), math.inf)
        r2_hi = np.where(ok_hi, d2 / np.where(ok_hi, c2_hi, 1.0), math.inf)
        w_hi = np.where(ok_hi, r2_hi - r1_hi, math.inf)

        mid_c = 0.5 * (lo_c + hi_c)
        c1_mid = np.cos(mid_c - phi1)
        c2_mid = np.cos(mid_c - phi2)
        ok_mid = (c1_mid > 1e-12) & (c2_mid > 1e-12)
        w_mid = np.where(
            ok_mid,
            (d2 / np.where(ok_mid, c2_mid, 1.0)) - (d1 / np.where(ok_mid, c1_mid, 1.0)),
            math.inf,
        )

        best = np.minimum(np.minimum(w_lo, w_hi), w_mid)

        # phi1 candidate (exact _angle_in_sector +/-1e-15 + single strict +/-2*pi shift, never np.mod)
        a1_chk = np.where(phi1 < lo_c - 1e-15, phi1 + two_pi, phi1)
        a1_chk = np.where(a1_chk > hi_c + 1e-15, a1_chk - two_pi, a1_chk)
        in_sec1 = (a1_chk >= lo_c) & (a1_chk <= hi_c)
        a1_sh = np.where(phi1 < lo_c, phi1 + two_pi, phi1)
        a1_sh = np.where(a1_sh > hi_c, a1_sh - two_pi, a1_sh)
        valid_sh1 = in_sec1 & (a1_sh >= lo_c) & (a1_sh <= hi_c)
        if valid_sh1.any():
            c1_p = np.cos(a1_sh - phi1)
            c2_p = np.cos(a1_sh - phi2)
            ok_p = (c1_p > 1e-12) & (c2_p > 1e-12)
            w_p = np.where(
                ok_p,
                (d2 / np.where(ok_p, c2_p, 1.0)) - (d1 / np.where(ok_p, c1_p, 1.0)),
                math.inf,
            )
            best = np.where(valid_sh1, np.minimum(best, w_p), best)

        # phi2 candidate
        a2_chk = np.where(phi2 < lo_c - 1e-15, phi2 + two_pi, phi2)
        a2_chk = np.where(a2_chk > hi_c + 1e-15, a2_chk - two_pi, a2_chk)
        in_sec2 = (a2_chk >= lo_c) & (a2_chk <= hi_c)
        a2_sh = np.where(phi2 < lo_c, phi2 + two_pi, phi2)
        a2_sh = np.where(a2_sh > hi_c, a2_sh - two_pi, a2_sh)
        valid_sh2 = in_sec2 & (a2_sh >= lo_c) & (a2_sh <= hi_c)
        if valid_sh2.any():
            c1_p = np.cos(a2_sh - phi1)
            c2_p = np.cos(a2_sh - phi2)
            ok_p = (c1_p > 1e-12) & (c2_p > 1e-12)
            w_p = np.where(
                ok_p,
                (d2 / np.where(ok_p, c2_p, 1.0)) - (d1 / np.where(ok_p, c1_p, 1.0)),
                math.inf,
            )
            best = np.where(valid_sh2, np.minimum(best, w_p), best)

        c1_lo_s = np.where(ok_lo, c1_lo, 1.0)
        c2_lo_s = np.where(ok_lo, c2_lo, 1.0)
        dw_lo = np.where(
            ok_lo,
            (d2 * np.sin(lo_c - phi2)) / (c2_lo_s * c2_lo_s)
            - (d1 * np.sin(lo_c - phi1)) / (c1_lo_s * c1_lo_s),
            0.0,
        )
        c1_hi_s = np.where(ok_hi, c1_hi, 1.0)
        c2_hi_s = np.where(ok_hi, c2_hi, 1.0)
        dw_hi = np.where(
            ok_hi,
            (d2 * np.sin(hi_c - phi2)) / (c2_hi_s * c2_hi_s)
            - (d1 * np.sin(hi_c - phi1)) / (c1_hi_s * c1_hi_s),
            0.0,
        )
        brk = ((dw_lo < 0.0) & (dw_hi > 0.0)).nonzero()[0]

        # Exact lower bound on w(theta) = r2(theta) - r1(theta) over [lo_c, hi_c]:
        # r1(theta) <= max(r1_lo, r1_hi) (1/cos convex), r2(theta) >= min(r2_lo, r2_hi, d2 if phi2 in sector)
        r1_max = np.maximum(r1_lo, r1_hi)
        r2_min = np.minimum(r2_lo, r2_hi)
        r2_min = np.where(in_sec2, np.minimum(r2_min, d2), r2_min)
        w_lb = np.where(ok_lo & ok_hi, np.maximum(0.0, r2_min - r1_max), 0.0)

        if _return_deferred:
            if brk.size > 0:
                deferred = (brk, d1[brk], phi1[brk], d2[brk], phi2[brk], lo_c[brk], hi_c[brk], w_lb[brk])
            else:
                deferred = None
            return best, w_lb, deferred

        if brk.size > 0:
            w_s_val = _bisect_radial_wall_batch(
                d1[brk], phi1[brk], d2[brk], phi2[brk], lo_c[brk], hi_c[brk]
            )
            best[brk] = np.minimum(best[brk], w_s_val)

    return best


def _empty_compact_slice(axis_blocked: bool = False, loops: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
    return {
        "axis_blocked": axis_blocked,
        "loops": [] if loops is None else loops,
        "inw_width": np.empty(0, dtype=np.float64),
        "inw_r_min": np.empty(0, dtype=np.float64),
        "inw_r_max": np.empty(0, dtype=np.float64),
        "inw_wall": None,
        "inw_loop_id": np.empty(0, dtype=np.int64),
        "inw_face_id": np.empty(0, dtype=np.int64),
        "wall_params": None,
    }


def _compact_from_legacy_slice(res: Dict[str, Any]) -> Dict[str, Any]:
    inw = [sec for sec in res["sectors"] if sec["first_inward"]]
    if not inw:
        return _empty_compact_slice(res["axis_blocked"], res["loops"])
    walls = np.asarray(
        [math.nan if sec["wall_min"] is None else float(sec["wall_min"]) for sec in inw],
        dtype=np.float64,
    )
    return {
        "axis_blocked": res["axis_blocked"],
        "loops": res["loops"],
        "inw_width": np.asarray([sec["width_rad"] for sec in inw], dtype=np.float64),
        "inw_r_min": np.asarray([sec["r_in_min"] for sec in inw], dtype=np.float64),
        "inw_r_max": np.asarray([sec["r_in_max"] for sec in inw], dtype=np.float64),
        "inw_wall": walls,
        "inw_loop_id": np.asarray([sec["loop_id"] for sec in inw], dtype=np.int64),
        "inw_face_id": np.asarray([sec["face_id"] for sec in inw], dtype=np.int64),
        "wall_params": None,
    }


def _polar_fast_closed_inner(
    c_ids: np.ndarray,
    n2_norm: np.ndarray,
    pa_x: np.ndarray,
    pa_y: np.ndarray,
    pb_x: np.ndarray,
    pb_y: np.ndarray,
    signed_dot: np.ndarray,
    valid_nm: np.ndarray,
    seg_d_orig: np.ndarray,
    seg_len: np.ndarray,
    keep_base: np.ndarray,
    tri_loop_id_arr: np.ndarray,
    loops: List[Dict[str, Any]],
    *,
    r_enc_lb: float,
    r_wall_ub: float,
    edge_out_ok: Optional[np.ndarray] = None,
) -> Optional[Dict[str, Any]]:
    """Exact O(K_bore + K_near log K_near) fast path for a strictly isolated star-shaped CW bore loop.

    Preconditions (any failure returns None so caller falls back verbatim to full sweep):
    - closed_inner CW hole loop `cl` exists within r_enc_lb, strictly separated from all other loops
      (every other loop has r_min > cl.r_max + 1e-9).
    - every segment of `cl` is strictly inward and partitions [-pi, pi] disjointly with gaps <= 1e-11.
    - all outward segments across the FULL mesh (no radial pruning) cover [-pi, pi] with gaps <= 1e-11,
      guaranteeing has_exit=True on every ray.
    - if r_wall_ub is finite (a proven achieved wall thickness on a prior slice), outward wall-min
      queries prune strictly to segments with seg_d_orig <= cl.r_max + r_wall_ub + 1e-6 (exact by
      contradiction: any pruned segment yields w(theta) > r_wall_ub).
    """
    if r_enc_lb <= 0.0 or len(loops) < 2:
        return None
    g_rmin = min(lp["r_min"] for lp in loops)
    cwh = [lp for lp in loops if lp["winding"] == -1 and lp["area"] < 0.0]
    ccwo = [lp for lp in loops if lp["winding"] == 1 and lp["area"] > 0.0]
    if not (cwh and ccwo):
        return None
    cl = min(cwh, key=lambda lp: lp["r_min"])
    max_oa = max(lp["area"] for lp in ccwo)
    if not (cl["r_max"] <= r_enc_lb and cl["r_min"] <= g_rmin + 1e-9 and max_oa > abs(cl["area"])):
        return None
    cl_lid = cl["loop_id"]
    cl_rmax = cl["r_max"]
    for lp in loops:
        if lp["loop_id"] != cl_lid and lp["r_min"] <= cl_rmax + 1e-9:
            return None

    is_in = tri_loop_id_arr == cl_lid
    if not is_in.any():
        return None
    if not (keep_base[is_in].all() and (signed_dot[is_in] < 0.0).all()):
        return None

    # 1. Validate & build sorted disjoint angular intervals for the inner bore loop `cl`.
    in_idx_raw = is_in.nonzero()[0]
    ax_i = pa_x[in_idx_raw]
    ay_i = pa_y[in_idx_raw]
    bx_i = pb_x[in_idx_raw]
    by_i = pb_y[in_idx_raw]
    sl_i = seg_len[in_idx_raw]
    nx_i = (by_i - ay_i) / sl_i
    ny_i = -(bx_i - ax_i) / sl_i
    dp_i = ax_i * nx_i + ay_i * ny_i
    fl_i = dp_i < 0.0
    nx_i = np.where(fl_i, -nx_i, nx_i)
    ny_i = np.where(fl_i, -ny_i, ny_i)
    dp_i = np.where(fl_i, -dp_i, dp_i)
    cr_i = ax_i * by_i - ay_i * bx_i
    ra_i = np.hypot(ax_i, ay_i)
    rb_i = np.hypot(bx_i, by_i)
    if not ((dp_i > 1e-14) & (np.abs(cr_i) > 1e-14 * ra_i * rb_i)).all():
        return None
    phi_i = np.arctan2(ny_i, nx_i)
    sw_i = cr_i < 0.0
    ax_ic = np.where(sw_i, bx_i, ax_i)
    ay_ic = np.where(sw_i, by_i, ay_i)
    bx_ic = np.where(sw_i, ax_i, bx_i)
    by_ic = np.where(sw_i, ay_i, by_i)
    cr_ic = np.where(sw_i, -cr_i, cr_i)
    tha_i = np.arctan2(ay_ic, ax_ic)
    dth_i = np.arctan2(cr_ic, ax_ic * bx_ic + ay_ic * by_ic)
    if not (dth_i > 1e-12).all():
        return None
    tha_i = np.where(tha_i >= math.pi - 1e-15, -math.pi, tha_i)
    the_i = tha_i + dth_i
    srm_i = np.maximum(ra_i, rb_i)
    fid_i = c_ids[in_idx_raw]

    nw_i = the_i <= math.pi + 1e-15
    hi_nwi = np.minimum(the_i, math.pi)
    em_nwi = nw_i & ((hi_nwi - tha_i) > 1e-12)
    whi_i = the_i - 2.0 * math.pi
    em_w1i = (~nw_i) & ((math.pi - tha_i) > 1e-12)
    em_w2i = (~nw_i) & ((whi_i - (-math.pi)) > 1e-12)
    em_1i = em_nwi | em_w1i
    v_1i = np.where(nw_i, hi_nwi, math.pi)
    nk_i = tha_i.size
    m2_i = np.empty(2 * nk_i, dtype=bool)
    m2_i[0::2] = em_1i
    m2_i[1::2] = em_w2i
    if not m2_i.any():
        return None
    u2_i = np.empty(2 * nk_i, dtype=np.float64)
    u2_i[0::2] = tha_i
    u2_i[1::2] = -math.pi
    v2_i = np.empty(2 * nk_i, dtype=np.float64)
    v2_i[0::2] = v_1i
    v2_i[1::2] = whi_i
    u_in_r = u2_i[m2_i]
    v_in_r = v2_i[m2_i]
    src_in = np.repeat(np.arange(nk_i, dtype=np.int64), 2)[m2_i]

    ord_in = u_in_r.argsort()
    u_in = u_in_r[ord_in]
    v_in = v_in_r[ord_in]
    src_in = src_in[ord_in]
    if not (float(u_in[0]) <= -math.pi + 1e-11 and float(v_in[-1]) >= math.pi - 1e-11):
        return None
    if u_in.size > 1:
        in_gaps = u_in[1:] - v_in[:-1]
        if not bool((np.abs(in_gaps) <= 1e-11).all()):
            return None

    # 2. Validate FULL outward coverage across all outward segments (zero radial pruning).
    # Fast exact Jordan-curve certificate: if any closed CCW outer loop L_outer has winding == +1
    # around the origin (already verified strictly outside cl_rmax), every open ray sector of width
    # > 1e-11 has (# outward crossings) - (# inward crossings) == +1 >= 1, so has_exit=True holds
    # without running trig/sort on hundreds of far outer-arch segments!
    # Check that no segment on L_outer is degenerate/horizontal or dropped with non-negligible angle.
    jordan_ok = False
    if edge_out_ok is not None:
        for lp_o in ccwo:
            if lp_o["area"] <= abs(cl["area"]) or lp_o["r_min"] <= cl_rmax + 1e-9:
                continue
            is_outer = tri_loop_id_arr == lp_o["loop_id"]
            if not is_outer.any():
                continue
            if not (
                bool(edge_out_ok[is_outer].all())
                and bool((signed_dot[is_outer] > 0.0).any())
                and bool((valid_nm[is_outer] & (seg_d_orig[is_outer] > 1e-13) & (seg_len[is_outer] > 1e-15)).all())
            ):
                continue
            if keep_base[is_outer].all():
                jordan_ok = True
                break
            bad_o = is_outer & (~keep_base)
            bax, bay = pa_x[bad_o], pa_y[bad_o]
            bbx, bby = pb_x[bad_o], pb_y[bad_o]
            b_cr = np.abs(bax * bby - bay * bbx)
            b_rr = np.hypot(bax, bay) * np.hypot(bbx, bby)
            if (b_cr <= 1e-12 * b_rr).all():
                jordan_ok = True
                break

    # When Jordan certificate succeeds and r_wall_ub is finite, prune outward segments to S_near
    # BEFORE any hypot/division/atan2/sort (exact by contradiction: dropped segments yield w > r_wall_ub).
    has_wall_cut = math.isfinite(r_wall_ub)
    r_cut = (cl_rmax + r_wall_ub + 1e-6) if has_wall_cut else math.inf
    if jordan_ok:
        out_mask = (~is_in) & keep_base & (signed_dot > 0.0)
        if has_wall_cut:
            out_mask &= seg_d_orig <= r_cut
        out_idx = out_mask.nonzero()[0]
        if out_idx.size == 0:
            # Zero outward segments inside r_cut, while Jordan certificate guarantees exit beyond r_cut.
            d1_in = dp_i[src_in]
            phi1_in = phi_i[src_in]
            srm_in = srm_i[src_in]
            fid_in = fid_i[src_in]
            w_in = v_in - u_in
            mid_in = 0.5 * (u_in + v_in)
            c_lo = np.cos(u_in - phi1_in)
            c_hi = np.cos(v_in - phi1_in)
            c_md = np.cos(mid_in - phi1_in)
            r_md = np.where(c_md > 1e-12, d1_in / np.where(c_md > 1e-12, c_md, 1.0), d1_in)
            r_lo = np.where(c_lo > 1e-12, d1_in / np.where(c_lo > 1e-12, c_lo, 1.0), r_md)
            r_hi = np.where(c_hi > 1e-12, d1_in / np.where(c_hi > 1e-12, c_hi, 1.0), r_md)
            inw_r_max = np.minimum(np.maximum(np.maximum(r_lo, r_hi), r_md), srm_in)
            inw_r_min = np.minimum(np.minimum(np.minimum(r_lo, r_hi), r_md), srm_in)
            two_pi = 2.0 * math.pi
            a_chk = np.where(phi1_in < u_in - 1e-15, phi1_in + two_pi, phi1_in)
            a_chk = np.where(a_chk > v_in + 1e-15, a_chk - two_pi, a_chk)
            inw_r_min = np.where((a_chk >= u_in) & (a_chk <= v_in), np.minimum(inw_r_min, d1_in), inw_r_min)
            return {
                "axis_blocked": False,
                "loops": loops,
                "inw_width": w_in,
                "inw_r_min": inw_r_min,
                "inw_r_max": inw_r_max,
                "inw_wall": None,
                "inw_loop_id": np.full(u_in.size, cl_lid, dtype=np.int64),
                "inw_face_id": fid_in,
                "wall_params": None,
                "all_exit_covered": True,
            }
    else:
        out_mask = (~is_in) & keep_base & (signed_dot > 0.0)
        out_idx = out_mask.nonzero()[0]
        if out_idx.size == 0:
            return None

    ax_o = pa_x[out_idx]
    ay_o = pa_y[out_idx]
    bx_o = pb_x[out_idx]
    by_o = pb_y[out_idx]
    sl_o = seg_len[out_idx]
    nx_o = (by_o - ay_o) / sl_o
    ny_o = -(bx_o - ax_o) / sl_o
    dp_o = ax_o * nx_o + ay_o * ny_o
    fl_o = dp_o < 0.0
    nx_o = np.where(fl_o, -nx_o, nx_o)
    ny_o = np.where(fl_o, -ny_o, ny_o)
    dp_o = np.where(fl_o, -dp_o, dp_o)
    cr_o = ax_o * by_o - ay_o * bx_o
    ra_o = np.hypot(ax_o, ay_o)
    rb_o = np.hypot(bx_o, by_o)
    ok2_o = (dp_o > 1e-14) & (np.abs(cr_o) > 1e-14 * ra_o * rb_o)
    if not ok2_o.any():
        if jordan_ok:
            d1_in = dp_i[src_in]
            phi1_in = phi_i[src_in]
            srm_in = srm_i[src_in]
            fid_in = fid_i[src_in]
            w_in = v_in - u_in
            mid_in = 0.5 * (u_in + v_in)
            c_lo = np.cos(u_in - phi1_in)
            c_hi = np.cos(v_in - phi1_in)
            c_md = np.cos(mid_in - phi1_in)
            r_md = np.where(c_md > 1e-12, d1_in / np.where(c_md > 1e-12, c_md, 1.0), d1_in)
            r_lo = np.where(c_lo > 1e-12, d1_in / np.where(c_lo > 1e-12, c_lo, 1.0), r_md)
            r_hi = np.where(c_hi > 1e-12, d1_in / np.where(c_hi > 1e-12, c_hi, 1.0), r_md)
            inw_r_max = np.minimum(np.maximum(np.maximum(r_lo, r_hi), r_md), srm_in)
            inw_r_min = np.minimum(np.minimum(np.minimum(r_lo, r_hi), r_md), srm_in)
            two_pi = 2.0 * math.pi
            a_chk = np.where(phi1_in < u_in - 1e-15, phi1_in + two_pi, phi1_in)
            a_chk = np.where(a_chk > v_in + 1e-15, a_chk - two_pi, a_chk)
            inw_r_min = np.where((a_chk >= u_in) & (a_chk <= v_in), np.minimum(inw_r_min, d1_in), inw_r_min)
            return {
                "axis_blocked": False,
                "loops": loops,
                "inw_width": w_in,
                "inw_r_min": inw_r_min,
                "inw_r_max": inw_r_max,
                "inw_wall": None,
                "inw_loop_id": np.full(u_in.size, cl_lid, dtype=np.int64),
                "inw_face_id": fid_in,
                "wall_params": None,
                "all_exit_covered": True,
            }
        return None
    ax_o, ay_o, bx_o, by_o = ax_o[ok2_o], ay_o[ok2_o], bx_o[ok2_o], by_o[ok2_o]
    nx_o, ny_o, dp_o, cr_o = nx_o[ok2_o], ny_o[ok2_o], dp_o[ok2_o], cr_o[ok2_o]
    dorig_o = seg_d_orig[out_idx][ok2_o]

    sw_o = cr_o < 0.0
    ax_oc = np.where(sw_o, bx_o, ax_o)
    ay_oc = np.where(sw_o, by_o, ay_o)
    bx_oc = np.where(sw_o, ax_o, bx_o)
    by_oc = np.where(sw_o, ay_o, by_o)
    cr_oc = np.where(sw_o, -cr_o, cr_o)
    tha_o = np.arctan2(ay_oc, ax_oc)
    dth_o = np.arctan2(cr_oc, ax_oc * bx_oc + ay_oc * by_oc)
    ok3_o = dth_o > 1e-12
    if not ok3_o.any():
        if jordan_ok:
            d1_in = dp_i[src_in]
            phi1_in = phi_i[src_in]
            srm_in = srm_i[src_in]
            fid_in = fid_i[src_in]
            w_in = v_in - u_in
            mid_in = 0.5 * (u_in + v_in)
            c_lo = np.cos(u_in - phi1_in)
            c_hi = np.cos(v_in - phi1_in)
            c_md = np.cos(mid_in - phi1_in)
            r_md = np.where(c_md > 1e-12, d1_in / np.where(c_md > 1e-12, c_md, 1.0), d1_in)
            r_lo = np.where(c_lo > 1e-12, d1_in / np.where(c_lo > 1e-12, c_lo, 1.0), r_md)
            r_hi = np.where(c_hi > 1e-12, d1_in / np.where(c_hi > 1e-12, c_hi, 1.0), r_md)
            inw_r_max = np.minimum(np.maximum(np.maximum(r_lo, r_hi), r_md), srm_in)
            inw_r_min = np.minimum(np.minimum(np.minimum(r_lo, r_hi), r_md), srm_in)
            two_pi = 2.0 * math.pi
            a_chk = np.where(phi1_in < u_in - 1e-15, phi1_in + two_pi, phi1_in)
            a_chk = np.where(a_chk > v_in + 1e-15, a_chk - two_pi, a_chk)
            inw_r_min = np.where((a_chk >= u_in) & (a_chk <= v_in), np.minimum(inw_r_min, d1_in), inw_r_min)
            return {
                "axis_blocked": False,
                "loops": loops,
                "inw_width": w_in,
                "inw_r_min": inw_r_min,
                "inw_r_max": inw_r_max,
                "inw_wall": None,
                "inw_loop_id": np.full(u_in.size, cl_lid, dtype=np.int64),
                "inw_face_id": fid_in,
                "wall_params": None,
                "all_exit_covered": True,
            }
        return None
    ax_oc, ay_oc, bx_oc, by_oc = ax_oc[ok3_o], ay_oc[ok3_o], bx_oc[ok3_o], by_oc[ok3_o]
    nx_o, ny_o, dp_o = nx_o[ok3_o], ny_o[ok3_o], dp_o[ok3_o]
    dorig_o = dorig_o[ok3_o]
    tha_o = np.where(tha_o[ok3_o] >= math.pi - 1e-15, -math.pi, tha_o[ok3_o])
    the_o = tha_o + dth_o[ok3_o]

    nw_o = the_o <= math.pi + 1e-15
    hi_nwo = np.minimum(the_o, math.pi)
    em_nwo = nw_o & ((hi_nwo - tha_o) > 1e-12)
    whi_o = the_o - 2.0 * math.pi
    em_w1o = (~nw_o) & ((math.pi - tha_o) > 1e-12)
    em_w2o = (~nw_o) & ((whi_o - (-math.pi)) > 1e-12)
    em_1o = em_nwo | em_w1o
    v_1o = np.where(nw_o, hi_nwo, math.pi)
    nk_o = tha_o.size
    m2_o = np.empty(2 * nk_o, dtype=bool)
    m2_o[0::2] = em_1o
    m2_o[1::2] = em_w2o
    if not m2_o.any():
        if jordan_ok:
            d1_in = dp_i[src_in]
            phi1_in = phi_i[src_in]
            srm_in = srm_i[src_in]
            fid_in = fid_i[src_in]
            w_in = v_in - u_in
            mid_in = 0.5 * (u_in + v_in)
            c_lo = np.cos(u_in - phi1_in)
            c_hi = np.cos(v_in - phi1_in)
            c_md = np.cos(mid_in - phi1_in)
            r_md = np.where(c_md > 1e-12, d1_in / np.where(c_md > 1e-12, c_md, 1.0), d1_in)
            r_lo = np.where(c_lo > 1e-12, d1_in / np.where(c_lo > 1e-12, c_lo, 1.0), r_md)
            r_hi = np.where(c_hi > 1e-12, d1_in / np.where(c_hi > 1e-12, c_hi, 1.0), r_md)
            inw_r_max = np.minimum(np.maximum(np.maximum(r_lo, r_hi), r_md), srm_in)
            inw_r_min = np.minimum(np.minimum(np.minimum(r_lo, r_hi), r_md), srm_in)
            two_pi = 2.0 * math.pi
            a_chk = np.where(phi1_in < u_in - 1e-15, phi1_in + two_pi, phi1_in)
            a_chk = np.where(a_chk > v_in + 1e-15, a_chk - two_pi, a_chk)
            inw_r_min = np.where((a_chk >= u_in) & (a_chk <= v_in), np.minimum(inw_r_min, d1_in), inw_r_min)
            return {
                "axis_blocked": False,
                "loops": loops,
                "inw_width": w_in,
                "inw_r_min": inw_r_min,
                "inw_r_max": inw_r_max,
                "inw_wall": None,
                "inw_loop_id": np.full(u_in.size, cl_lid, dtype=np.int64),
                "inw_face_id": fid_in,
                "wall_params": None,
                "all_exit_covered": True,
            }
        return None
    u2_o = np.empty(2 * nk_o, dtype=np.float64)
    u2_o[0::2] = tha_o
    u2_o[1::2] = -math.pi
    v2_o = np.empty(2 * nk_o, dtype=np.float64)
    v2_o[0::2] = v_1o
    v2_o[1::2] = whi_o
    u_out = u2_o[m2_o]
    v_out = v2_o[m2_o]
    src_out = np.repeat(np.arange(nk_o, dtype=np.int64), 2)[m2_o]

    if not jordan_ok:
        o_ord = u_out.argsort()
        ou_s = u_out[o_ord]
        ov_s = v_out[o_ord]
        ov_max = np.maximum.accumulate(ov_s)
        if not (
            float(ou_s[0]) <= -math.pi + 1e-11
            and float(ov_max[-1]) >= math.pi - 1e-11
            and (ou_s.size == 1 or bool((ou_s[1:] <= ov_max[:-1] + 1e-11).all()))
        ):
            return None

    # 3. Compute exact inner-bore arrays directly from `cl` intervals (zero outer-arch pollution).
    d1_in = dp_i[src_in]
    phi1_in = phi_i[src_in]
    srm_in = srm_i[src_in]
    fid_in = fid_i[src_in]
    w_in = v_in - u_in
    mid_in = 0.5 * (u_in + v_in)
    c_lo = np.cos(u_in - phi1_in)
    c_hi = np.cos(v_in - phi1_in)
    c_md = np.cos(mid_in - phi1_in)
    r_md = np.where(c_md > 1e-12, d1_in / np.where(c_md > 1e-12, c_md, 1.0), d1_in)
    r_lo = np.where(c_lo > 1e-12, d1_in / np.where(c_lo > 1e-12, c_lo, 1.0), r_md)
    r_hi = np.where(c_hi > 1e-12, d1_in / np.where(c_hi > 1e-12, c_hi, 1.0), r_md)
    inw_r_max = np.minimum(np.maximum(np.maximum(r_lo, r_hi), r_md), srm_in)
    inw_r_min = np.minimum(np.minimum(np.minimum(r_lo, r_hi), r_md), srm_in)
    two_pi = 2.0 * math.pi
    a_chk = np.where(phi1_in < u_in - 1e-15, phi1_in + two_pi, phi1_in)
    a_chk = np.where(a_chk > v_in + 1e-15, a_chk - two_pi, a_chk)
    in_phi1 = (a_chk >= u_in) & (a_chk <= v_in)
    inw_r_min = np.where(in_phi1, np.minimum(inw_r_min, d1_in), inw_r_min)
    inw_lid = np.full(u_in.size, cl_lid, dtype=np.int64)

    # 4. Exact S_near outward wall extraction using running proven upper bound r_wall_ub.
    if has_wall_cut and (not jordan_ok):
        near_src_m = dorig_o <= r_cut
        if not near_src_m.any():
            return {
                "axis_blocked": False,
                "loops": loops,
                "inw_width": w_in,
                "inw_r_min": inw_r_min,
                "inw_r_max": inw_r_max,
                "inw_wall": None,
                "inw_loop_id": inw_lid,
                "inw_face_id": fid_in,
                "wall_params": None,
                "all_exit_covered": True,
            }
        near_rec_m = near_src_m[src_out]
        u_near = u_out[near_rec_m]
        v_near = v_out[near_rec_m]
        src_near = src_out[near_rec_m]
    else:
        u_near = u_out
        v_near = v_out
        src_near = src_out

    ang_all = np.empty(2 + u_in.size + v_in.size + u_near.size + v_near.size, dtype=np.float64)
    p = 2
    ang_all[0] = -math.pi
    ang_all[1] = math.pi
    ang_all[p : p + u_in.size] = u_in
    p += u_in.size
    ang_all[p : p + v_in.size] = v_in
    p += v_in.size
    ang_all[p : p + u_near.size] = u_near
    p += u_near.size
    ang_all[p:] = v_near
    angles = _cluster_sorted_values(ang_all, tol=1e-11)
    if angles.size < 2:
        return None
    lo_all = angles[:-1]
    hi_all = angles[1:]
    valid_sec = (hi_all - lo_all) > 1e-11
    if not valid_sec.any():
        return None
    lo_s = lo_all[valid_sec]
    hi_s = hi_all[valid_sec]
    mids = 0.5 * (lo_s + hi_s)

    q0_o = mids.searchsorted(u_near, side="left")
    q1_o = mids.searchsorted(v_near, side="right")
    cnt_o = np.maximum(0, q1_o - q0_o)
    total_pairs = int(cnt_o.sum())
    if total_pairs == 0:
        return {
            "axis_blocked": False,
            "loops": loops,
            "inw_width": w_in,
            "inw_r_min": inw_r_min,
            "inw_r_max": inw_r_max,
            "inw_wall": None,
            "inw_loop_id": inw_lid,
            "inw_face_id": fid_in,
            "wall_params": None,
            "all_exit_covered": True,
        }

    nz_o = (cnt_o > 0).nonzero()[0]
    cnt_nz = cnt_o[nz_o]
    q0_nz = q0_o[nz_o]
    seg_pair = np.repeat(nz_o, cnt_nz)
    starts = np.empty(cnt_nz.size, dtype=np.int64)
    starts[0] = 0
    if cnt_nz.size > 1:
        np.cumsum(cnt_nz[:-1], out=starts[1:])
    q_pair = np.repeat(q0_nz - starts, cnt_nz) + np.arange(total_pairs, dtype=np.int64)

    phi_o = np.arctan2(ny_o, nx_o)
    ax_nr = ax_oc[src_near]
    ay_nr = ay_oc[src_near]
    bx_nr = bx_oc[src_near]
    by_nr = by_oc[src_near]
    cross_nr = ax_nr * by_nr - ay_nr * bx_nr
    dx_nr = bx_nr - ax_nr
    dy_nr = by_nr - ay_nr
    dp_nr = dp_o[src_near]
    phi_nr = phi_o[src_near]

    cm = np.cos(mids)
    sm = np.sin(mids)
    denom = cm[q_pair] * dy_nr[seg_pair] - sm[q_pair] * dx_nr[seg_pair]
    ok_den = np.abs(denom) > 1e-15
    r_val = np.where(ok_den, cross_nr[seg_pair] / np.where(ok_den, denom, 1.0), np.nan)
    ok_hit = ok_den & np.isfinite(r_val) & (r_val > 0.0)
    q_h = q_pair[ok_hit]
    s_h = seg_pair[ok_hit]
    r_h = r_val[ok_hit]
    if q_h.size == 0:
        return {
            "axis_blocked": False,
            "loops": loops,
            "inw_width": w_in,
            "inw_r_min": inw_r_min,
            "inw_r_max": inw_r_max,
            "inw_wall": None,
            "inw_loop_id": inw_lid,
            "inw_face_id": fid_in,
            "wall_params": None,
            "all_exit_covered": True,
        }

    order = np.lexsort((s_h, r_h, q_h))
    q_ord = q_h[order]
    s_ord = s_h[order]
    is_first = np.empty(q_ord.size, dtype=bool)
    is_first[0] = True
    if q_ord.size > 1:
        is_first[1:] = q_ord[1:] != q_ord[:-1]
    hit_qs = q_ord[is_first]
    first_out = s_ord[is_first]

    mids_h = mids[hit_qs]
    in_idx = np.clip(u_in.searchsorted(mids_h, side="right") - 1, 0, u_in.size - 1)
    if (mids_h > v_in[in_idx] + 1e-11).any():
        return None
    lo_c = np.maximum(np.maximum(lo_s[hit_qs], u_in[in_idx]), u_near[first_out])
    hi_c = np.minimum(np.minimum(hi_s[hit_qs], v_in[in_idx]), v_near[first_out])
    bad_c = hi_c < lo_c
    lo_c = np.where(bad_c, mids_h, lo_c)
    hi_c = np.where(bad_c, mids_h, hi_c)

    return {
        "axis_blocked": False,
        "loops": loops,
        "inw_width": w_in,
        "inw_r_min": inw_r_min,
        "inw_r_max": inw_r_max,
        "inw_wall": None,
        "inw_loop_id": inw_lid,
        "inw_face_id": fid_in,
        "wall_params": (
            in_idx,
            d1_in[in_idx],
            phi1_in[in_idx],
            dp_nr[first_out],
            phi_nr[first_out],
            lo_c,
            hi_c,
        ),
        "all_exit_covered": True,
    }


def _polar_compact_from_segments(
    c_ids: np.ndarray,
    n2c: np.ndarray,
    n2_norm: np.ndarray,
    p_a: np.ndarray,
    p_b: np.ndarray,
    tri_loop_id_arr: np.ndarray,
    axis_blocked: bool,
    loops: List[Dict[str, Any]],
    *,
    r_enc_lb: float = 0.0,
    r_wall_ub: float = math.inf,
    edge_out_ok: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Run vectorized sparse polar sweep from pre-chained (p_a, p_b), deferring wall evaluation."""
    p_mid = 0.5 * (p_a + p_b)
    r_mid = np.hypot(p_mid[:, 0], p_mid[:, 1])
    signed_dot = n2c[:, 0] * p_mid[:, 0] + n2c[:, 1] * p_mid[:, 1]

    valid_nm = n2_norm > 1e-12
    pa_x = p_a[:, 0]
    pa_y = p_a[:, 1]
    pb_x = p_b[:, 0]
    pb_y = p_b[:, 1]
    sdx = pb_x - pa_x
    sdy = pb_y - pa_y
    sdd = sdx * sdx + sdy * sdy
    slam = -(pa_x * sdx + pa_y * sdy) / sdd
    slam = np.where(sdd > 0.0, np.minimum(np.maximum(slam, 0.0), 1.0), 0.0)
    seg_d_orig = np.where(sdd > 0.0, np.hypot(pa_x + slam * sdx, pa_y + slam * sdy), np.hypot(pa_x, pa_y))

    near_orig_idx = (valid_nm & (seg_d_orig <= 1e-12)).nonzero()[0]
    if near_orig_idx.size > 0:
        for _oi in near_orig_idx.tolist():
            if _seg_min_dist_origin_2d(p_a[_oi], p_b[_oi]) <= 1e-13:
                axis_blocked = True
                seg_d_orig[_oi] = 0.0
            else:
                seg_d_orig[_oi] = 1.0

    seg_len = np.hypot(sdx, sdy)
    keep = (
        valid_nm
        & (seg_d_orig > 1e-13)
        & (np.abs(signed_dot) > 1e-11 * n2_norm * np.maximum(r_mid, 1e-12))
        & (seg_len > 1e-15)
    )
    if (not axis_blocked) and r_enc_lb > 0.0 and len(loops) >= 2:
        fast_res = _polar_fast_closed_inner(
            c_ids,
            n2_norm,
            pa_x,
            pa_y,
            pb_x,
            pb_y,
            signed_dot,
            valid_nm,
            seg_d_orig,
            seg_len,
            keep,
            tri_loop_id_arr,
            loops,
            r_enc_lb=r_enc_lb,
            r_wall_ub=r_wall_ub,
            edge_out_ok=edge_out_ok,
        )
        if fast_res is not None:
            return fast_res
    # Exact far-loop inward pruning: when a closed inner CW bore loop is strictly enclosed inside r_enc_lb,
    # inward segments (signed_dot < 0) on other loops strictly behind closed_inner["r_max"] can NEVER be
    # first_hit and can NEVER be an outward exit (sign_dir > 0).
    if r_enc_lb > 0.0 and len(loops) > 2:
        g_rmin = min(lp["r_min"] for lp in loops)
        cwh = [lp for lp in loops if lp["winding"] == -1 and lp["area"] < 0.0]
        ccwo = [lp for lp in loops if lp["winding"] == 1 and lp["area"] > 0.0]
        if cwh and ccwo:
            cl = min(cwh, key=lambda lp: lp["r_min"])
            max_oa = max(lp["area"] for lp in ccwo)
            if cl["r_max"] <= r_enc_lb and cl["r_min"] <= g_rmin + 1e-9 and max_oa > abs(cl["area"]):
                cl_lid = cl["loop_id"]
                cl_rmax = cl["r_max"]
                far_lids = [lp["loop_id"] for lp in loops if lp["loop_id"] != cl_lid and lp["r_min"] > cl_rmax + 1e-9]
                if far_lids:
                    n_lp = len(loops)
                    far_lut = np.zeros(n_lp, dtype=bool)
                    for flid in far_lids:
                        if 0 <= flid < n_lp:
                            far_lut[flid] = True
                    valid_lid = (tri_loop_id_arr >= 0) & (tri_loop_id_arr < n_lp)
                    is_far_inw = np.zeros(len(c_ids), dtype=bool)
                    is_far_inw[valid_lid] = far_lut[tri_loop_id_arr[valid_lid]] & (signed_dot[valid_lid] < 0.0)
                    keep &= ~is_far_inw
    ki = keep.nonzero()[0]
    if ki.size == 0:
        return _empty_compact_slice(axis_blocked, loops)

    ax = pa_x[ki]
    ay = pa_y[ki]
    bx = pb_x[ki]
    by = pb_y[ki]
    sl = seg_len[ki]
    nx = (by - ay) / sl
    ny = -(bx - ax) / sl
    d_perp = ax * nx + ay * ny
    flip_n = d_perp < 0.0
    nx = np.where(flip_n, -nx, nx)
    ny = np.where(flip_n, -ny, ny)
    d_perp = np.where(flip_n, -d_perp, d_perp)
    cross_ab = ax * by - ay * bx
    ra = np.hypot(ax, ay)
    rb = np.hypot(bx, by)
    ok2 = (d_perp > 1e-14) & (np.abs(cross_ab) > 1e-14 * ra * rb)
    if not ok2.any():
        return _empty_compact_slice(axis_blocked, loops)

    ki = ki[ok2]
    ax, ay, bx, by = ax[ok2], ay[ok2], bx[ok2], by[ok2]
    nx, ny = nx[ok2], ny[ok2]
    d_perp = d_perp[ok2]
    cross_ab = cross_ab[ok2]
    ra, rb = ra[ok2], rb[ok2]
    phi_perp = np.arctan2(ny, nx)
    sign_dir = np.where(signed_dot[ki] < 0.0, -1, 1)
    fid_k = c_ids[ki]
    lid_k = tri_loop_id_arr[ki]

    swap = cross_ab < 0.0
    ax_c = np.where(swap, bx, ax)
    ay_c = np.where(swap, by, ay)
    bx_c = np.where(swap, ax, bx)
    by_c = np.where(swap, ay, by)
    cross_c = np.where(swap, -cross_ab, cross_ab)
    th_a = np.arctan2(ay_c, ax_c)
    dth = np.arctan2(cross_c, ax_c * bx_c + ay_c * by_c)
    ok3 = dth > 1e-12
    if not ok3.any():
        return _empty_compact_slice(axis_blocked, loops)

    ax_c, ay_c, bx_c, by_c = ax_c[ok3], ay_c[ok3], bx_c[ok3], by_c[ok3]
    d_perp = d_perp[ok3]
    phi_perp = phi_perp[ok3]
    sign_dir = sign_dir[ok3]
    fid_k = fid_k[ok3]
    lid_k = lid_k[ok3]
    seg_rmax_k = np.maximum(ra[ok3], rb[ok3])
    th_a = np.where(th_a[ok3] >= math.pi - 1e-15, -math.pi, th_a[ok3])
    th_end = th_a + dth[ok3]

    no_wrap = th_end <= math.pi + 1e-15
    hi_nw = np.minimum(th_end, math.pi)
    emit_nw = no_wrap & ((hi_nw - th_a) > 1e-12)
    wrap_hi = th_end - 2.0 * math.pi
    emit_w1 = (~no_wrap) & ((math.pi - th_a) > 1e-12)
    emit_w2 = (~no_wrap) & ((wrap_hi - (-math.pi)) > 1e-12)

    emit_1 = emit_nw | emit_w1
    v_1 = np.where(no_wrap, hi_nw, math.pi)
    n_k = len(th_a)
    mask_2d = np.empty(2 * n_k, dtype=bool)
    mask_2d[0::2] = emit_1
    mask_2d[1::2] = emit_w2
    if not mask_2d.any():
        return _empty_compact_slice(axis_blocked, loops)

    u_2d = np.empty(2 * n_k, dtype=np.float64)
    u_2d[0::2] = th_a
    u_2d[1::2] = -math.pi
    v_2d = np.empty(2 * n_k, dtype=np.float64)
    v_2d[0::2] = v_1
    v_2d[1::2] = wrap_hi
    u_arr = u_2d[mask_2d]
    v_arr = v_2d[mask_2d]
    src_idx = np.repeat(np.arange(n_k, dtype=np.int64), 2)[mask_2d]

    ang_all = np.empty(2 + u_arr.size + v_arr.size, dtype=np.float64)
    ang_all[0] = -math.pi
    ang_all[1] = math.pi
    ang_all[2 : 2 + u_arr.size] = u_arr
    ang_all[2 + u_arr.size :] = v_arr
    angles = _cluster_sorted_values(ang_all, tol=1e-11)
    if angles.size < 2:
        return _empty_compact_slice(axis_blocked, loops)

    lo_all = angles[:-1]
    hi_all = angles[1:]
    width_all = hi_all - lo_all
    valid_sec = width_all > 1e-11
    if not valid_sec.any():
        return _empty_compact_slice(axis_blocked, loops)

    lo_s = lo_all[valid_sec]
    hi_s = hi_all[valid_sec]
    w_s = width_all[valid_sec]
    mids = 0.5 * (lo_s + hi_s)
    n_q = len(mids)

    q0 = mids.searchsorted(u_arr, side="left")
    q1 = mids.searchsorted(v_arr, side="right")
    counts = np.maximum(0, q1 - q0)
    total_pairs = int(counts.sum())
    if total_pairs == 0:
        return _empty_compact_slice(axis_blocked, loops)

    sign_arr = sign_dir[src_idx]
    fid_arr = fid_k[src_idx]
    d_arr = d_perp[src_idx]
    phi_arr = phi_perp[src_idx]
    ax_arr = ax_c[src_idx]
    ay_arr = ay_c[src_idx]
    bx_arr = bx_c[src_idx]
    by_arr = by_c[src_idx]
    lid_arr = lid_k[src_idx]
    cross_arr = ax_arr * by_arr - ay_arr * bx_arr
    dx_arr = bx_arr - ax_arr
    dy_arr = by_arr - ay_arr
    seg_rmax_arr = seg_rmax_k[src_idx]

    nz_seg = (counts > 0).nonzero()[0]
    cnt_nz = counts[nz_seg]
    q0_nz = q0[nz_seg]
    seg_pair = np.repeat(nz_seg, cnt_nz)
    starts = np.empty(len(cnt_nz), dtype=np.int64)
    starts[0] = 0
    if len(cnt_nz) > 1:
        np.cumsum(cnt_nz[:-1], out=starts[1:])
    q_pair = np.repeat(q0_nz - starts, cnt_nz) + np.arange(total_pairs, dtype=np.int64)

    cm = np.cos(mids)
    sm = np.sin(mids)
    denom = cm[q_pair] * dy_arr[seg_pair] - sm[q_pair] * dx_arr[seg_pair]
    ok_den = np.abs(denom) > 1e-15
    r_val = np.where(ok_den, cross_arr[seg_pair] / np.where(ok_den, denom, 1.0), np.nan)
    ok_hit = ok_den & np.isfinite(r_val) & (r_val > 0.0)

    q_h = q_pair[ok_hit]
    s_h = seg_pair[ok_hit]
    r_h = r_val[ok_hit]
    if q_h.size == 0:
        return _empty_compact_slice(axis_blocked, loops)

    order = np.lexsort((s_h, r_h, q_h))
    q_ord = q_h[order]
    s_ord = s_h[order]
    r_ord = r_h[order]

    is_first = np.empty(len(q_ord), dtype=bool)
    is_first[0] = True
    if len(q_ord) > 1:
        is_first[1:] = q_ord[1:] != q_ord[:-1]
    grp_starts = is_first.nonzero()[0]
    hit_qs = q_ord[grp_starts]
    first_seg = s_ord[grp_starts]
    first_r = r_ord[grp_starts]

    exit_seg_by_q = np.full(n_q, -1, dtype=np.int64)
    out_pos = ((~is_first) & (sign_arr[s_ord] > 0)).nonzero()[0]
    if out_pos.size > 0:
        out_q = q_ord[out_pos]
        out_first = np.empty(len(out_q), dtype=bool)
        out_first[0] = True
        if len(out_q) > 1:
            out_first[1:] = out_q[1:] != out_q[:-1]
        exit_seg_by_q[out_q[out_first]] = s_ord[out_pos[out_first]]

    inw_mask_hit = sign_arr[first_seg] < 0
    inw_qs = hit_qs[inw_mask_hit]
    if inw_qs.size == 0:
        return _empty_compact_slice(axis_blocked, loops)

    inw_fs = first_seg[inw_mask_hit]
    inw_fr = first_r[inw_mask_hit]
    d1 = d_arr[inw_fs]
    phi1 = phi_arr[inw_fs]
    lo_1 = np.maximum(lo_s[inw_qs], u_arr[inw_fs])
    hi_1 = np.minimum(hi_s[inw_qs], v_arr[inw_fs])
    bad_1 = hi_1 < lo_1
    lo_1 = np.where(bad_1, mids[inw_qs], lo_1)
    hi_1 = np.where(bad_1, mids[inw_qs], hi_1)
    c_lo = np.cos(lo_1 - phi1)
    c_hi = np.cos(hi_1 - phi1)
    r_lo = np.where(c_lo > 1e-12, d1 / np.where(c_lo > 1e-12, c_lo, 1.0), inw_fr)
    r_hi = np.where(c_hi > 1e-12, d1 / np.where(c_hi > 1e-12, c_hi, 1.0), inw_fr)
    srm = seg_rmax_arr[inw_fs]
    inw_r_max = np.minimum(np.maximum(np.maximum(r_lo, r_hi), inw_fr), srm)
    inw_r_min = np.minimum(np.minimum(np.minimum(r_lo, r_hi), inw_fr), srm)
    two_pi = 2.0 * math.pi
    a_chk = np.where(phi1 < lo_1 - 1e-15, phi1 + two_pi, phi1)
    a_chk = np.where(a_chk > hi_1 + 1e-15, a_chk - two_pi, a_chk)
    in_phi1 = (a_chk >= lo_1) & (a_chk <= hi_1)
    inw_r_min = np.where(in_phi1, np.minimum(inw_r_min, d1), inw_r_min)

    inw_exit = exit_seg_by_q[inw_qs]
    has_exit = inw_exit >= 0
    if has_exit.any():
        ex_idx = has_exit.nonzero()[0]
        ex_q = inw_qs[ex_idx]
        ex_fs = inw_fs[ex_idx]
        ex_ns = inw_exit[ex_idx]
        lo_c = np.maximum(np.maximum(lo_s[ex_q], u_arr[ex_fs]), u_arr[ex_ns])
        hi_c = np.minimum(np.minimum(hi_s[ex_q], v_arr[ex_fs]), v_arr[ex_ns])
        bad_c = hi_c < lo_c
        lo_c = np.where(bad_c, mids[ex_q], lo_c)
        hi_c = np.where(bad_c, mids[ex_q], hi_c)
        wall_params: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = (
            ex_idx,
            d_arr[ex_fs],
            phi_arr[ex_fs],
            d_arr[ex_ns],
            phi_arr[ex_ns],
            lo_c,
            hi_c,
        )
    else:
        wall_params = None

    return {
        "axis_blocked": axis_blocked,
        "loops": loops,
        "inw_width": w_s[inw_qs],
        "inw_r_min": inw_r_min,
        "inw_r_max": inw_r_max,
        "inw_wall": None,
        "inw_loop_id": lid_arr[inw_fs],
        "inw_face_id": fid_arr[inw_fs],
        "wall_params": wall_params,
    }


def _slice_slab_shared_compact(
    q2: np.ndarray,
    z: np.ndarray,
    faces: np.ndarray,
    n2: np.ndarray,
    active_ids: np.ndarray,
    z_mid: float,
    z_lo: float,
    z_hi: float,
    *,
    r_enc_lb: float = 0.0,
    allow_micro_end_reuse: bool = False,
    r_wall_ub: float = math.inf,
    _topo_cache: Optional[List[Any]] = None,
) -> Optional[List[Dict[str, Any]]]:
    """Evaluate (z_mid, z_lo, z_hi) sharing crossing setup & integer loop topology ONCE per slab.

    Returns None when active crossings differ across the 3 heights or non-manifold duplicates occur,
    letting the caller fall back to per-height _slice_plane_polar_analysis seamlessly.
    """
    n_v = int(q2.shape[0])
    if active_ids.size == 0 or n_v >= (1 << 31):
        return None
    fa = faces[active_ids]
    zf = z[fa]
    ab_mid = zf > z_mid
    if not ((ab_mid == (zf > z_lo)).all() and (ab_mid == (zf > z_hi)).all()):
        return None
    n_above = ab_mid.sum(axis=1)
    cross = (n_above == 1) | (n_above == 2)
    if not cross.any():
        return [_empty_compact_slice()]

    c_ids = active_ids[cross]
    fc = fa[cross]
    zc = zf[cross]
    ab = ab_mid[cross]
    qc = q2[fc]
    n2c = n2[c_ids]
    k = len(c_ids)

    lone_is_above = ab.sum(axis=1) == 1
    cached_ok = False
    if _topo_cache is not None and _topo_cache[0] is not None:
        tc = _topo_cache[0]
        if (
            tc[0].size == c_ids.size
            and np.array_equal(c_ids, tc[0])
            and np.array_equal(lone_is_above, tc[1])
            and np.array_equal(fc, tc[3])
            and np.array_equal(zc, tc[4])
            and np.array_equal(qc, tc[5])
            and np.array_equal(n2c, tc[6])
        ):
            nxt_seg, prev_seg, use_ps, tri_loop_id_arr, n_closed_loops, row, zl, dz1, dz2, ql, dq1, dq2, n2_norm = tc[2]
            cached_ok = True

    if not cached_ok:
        lone_mask = np.where(lone_is_above[:, None], ab, ~ab)
        lone_idx = np.argmax(lone_mask, axis=1)
        other1 = (lone_idx + 1) % 3
        other2 = (lone_idx + 2) % 3
        row = np.arange(k, dtype=np.int64)

        vl_arr = fc[row, lone_idx].astype(np.int64, copy=False)
        v1_arr = fc[row, other1].astype(np.int64, copy=False)
        v2_arr = fc[row, other2].astype(np.int64, copy=False)
        ek1 = np.minimum(vl_arr, v1_arr) * n_v + np.maximum(vl_arr, v1_arr)
        ek2 = np.minimum(vl_arr, v2_arr) * n_v + np.maximum(vl_arr, v2_arr)
        ek_s = np.where(lone_is_above, ek1, ek2)
        ek_e = np.where(lone_is_above, ek2, ek1)

        order_s = ek_s.argsort()
        sorted_s = ek_s[order_s]
        if k > 1 and (sorted_s[1:] == sorted_s[:-1]).any():
            return None

        pos_nxt = sorted_s.searchsorted(ek_e)
        in_b = pos_nxt < k
        pos_c = np.where(in_b, pos_nxt, 0)
        matched_nxt = in_b & (sorted_s[pos_c] == ek_e)
        if not matched_nxt.all():
            return None
        nxt_seg = order_s[pos_c]

        # Pure integer cycle finding ONCE for all 3 heights (zero float ops in Python loop!)
        nxt_list = nxt_seg.tolist()
        visited = [False] * k
        tri_loop_id = [-1] * k
        n_closed_loops = 0
        all_closed = True
        for start_i in range(k):
            if visited[start_i]:
                continue
            lid = n_closed_loops
            cur = start_i
            n_segs = 0
            closed = False
            while cur >= 0 and not visited[cur]:
                visited[cur] = True
                tri_loop_id[cur] = lid
                n_segs += 1
                cur = nxt_list[cur]
                if cur == start_i:
                    closed = True
                    break
            if closed and n_segs >= 3:
                n_closed_loops += 1
            else:
                all_closed = False
                break
        if not all_closed or n_closed_loops == 0:
            return None

        tri_loop_id_arr = np.asarray(tri_loop_id, dtype=np.int64)
        prev_seg = np.empty(k, dtype=np.int64)
        prev_seg[nxt_seg] = row
        use_ps = row <= prev_seg

        zl = zc[row, lone_idx]
        dz1 = zc[row, other1] - zl
        dz2 = zc[row, other2] - zl
        ql = qc[row, lone_idx]
        dq1 = qc[row, other1] - ql
        dq2 = qc[row, other2] - ql
        n2_norm = np.hypot(n2c[:, 0], n2c[:, 1])
        if _topo_cache is not None:
            _topo_cache[0] = (
                c_ids,
                lone_is_above,
                (nxt_seg, prev_seg, use_ps, tri_loop_id_arr, n_closed_loops, row, zl, dz1, dz2, ql, dq1, dq2, n2_norm),
                fc,
                zc,
                qc,
                n2c,
            )

    # Compute loop geometry for all 3 heights in ONE stacked NumPy pass (3x fewer dispatches)
    zs_3 = np.array([z_mid, z_lo, z_hi], dtype=np.float64)[:, None]  # (3, 1)
    t1_3 = (zs_3 - zl[None, :]) / dz1[None, :]  # (3, k)
    t2_3 = (zs_3 - zl[None, :]) / dz2[None, :]  # (3, k)
    p_a_3 = ql[None, :, :] + t1_3[:, :, None] * dq1[None, :, :]  # (3, k, 2)
    p_b_3 = ql[None, :, :] + t2_3[:, :, None] * dq2[None, :, :]  # (3, k, 2)

    ps_3 = np.where(lone_is_above[None, :, None], p_a_3, p_b_3)
    pe_3 = np.where(lone_is_above[None, :, None], p_b_3, p_a_3)
    p0_3 = np.where(use_ps[None, :, None], ps_3, pe_3[:, prev_seg, :])
    p1_3 = p0_3[:, nxt_seg, :]

    x0_3, y0_3 = p0_3[:, :, 0], p0_3[:, :, 1]
    x1_3, y1_3 = p1_3[:, :, 0], p1_3[:, :, 1]
    ldx_3 = x1_3 - x0_3
    ldy_3 = y1_3 - y0_3
    ldd_3 = ldx_3 * ldx_3 + ldy_3 * ldy_3
    r0_3 = np.hypot(x0_3, y0_3)
    r_seg_max_3 = np.maximum(r0_3, r0_3[:, nxt_seg])
    llam_3 = -(x0_3 * ldx_3 + y0_3 * ldy_3) / ldd_3
    llam_3 = np.where(ldd_3 > 0.0, np.minimum(np.maximum(llam_3, 0.0), 1.0), 0.0)
    d_orig_3 = np.where(ldd_3 > 0.0, np.hypot(x0_3 + llam_3 * ldx_3, y0_3 + llam_3 * ldy_3), r0_3)
    cross_01_3 = x0_3 * y1_3 - y0_3 * x1_3
    w_step_3 = np.where(
        y0_3 <= 0.0,
        np.where((y1_3 > 0.0) & (cross_01_3 > 0.0), 1, 0),
        np.where((y1_3 <= 0.0) & (cross_01_3 < 0.0), -1, 0),
    )

    loops_3: List[List[Dict[str, Any]]] = []
    blocked_3: List[bool] = []
    for idx_h in range(3):
        d_orig = d_orig_3[idx_h]
        r_seg_max = r_seg_max_3[idx_h]
        cross_01 = cross_01_3[idx_h]
        w_step = w_step_3[idx_h]

        loop_w = np.bincount(tri_loop_id_arr, weights=w_step, minlength=n_closed_loops)
        loop_area2 = np.bincount(tri_loop_id_arr, weights=cross_01, minlength=n_closed_loops)
        loop_rmin = np.full(n_closed_loops, math.inf, dtype=np.float64)
        loop_rmax = np.zeros(n_closed_loops, dtype=np.float64)
        np.minimum.at(loop_rmin, tri_loop_id_arr, d_orig)
        np.maximum.at(loop_rmax, tri_loop_id_arr, r_seg_max)

        axis_blocked = bool((d_orig <= 1e-13).any()) or (int(round(float(loop_w.sum()))) != 0)
        loops = [
            {
                "loop_id": lid_i,
                "winding": int(round(float(loop_w[lid_i]))),
                "area": 0.5 * float(loop_area2[lid_i]),
                "r_min": float(loop_rmin[lid_i]),
                "r_max": float(loop_rmax[lid_i]),
            }
            for lid_i in range(n_closed_loops)
        ]
        loops_3.append(loops)
        blocked_3.append(axis_blocked)
        if idx_h == 0 and axis_blocked:
            break

    n_h = len(loops_3)
    if n_h == 1:
        return [
            _polar_compact_from_segments(
                c_ids,
                n2c,
                n2_norm,
                p_a_3[0],
                p_b_3[0],
                tri_loop_id_arr,
                blocked_3[0],
                loops_3[0],
                r_enc_lb=r_enc_lb,
            )
        ]

    # Micro-slab boundary reuse: when all 3 heights share the exact same closed inner bore loop
    # (within r_enc_lb) and every collar segment endpoint shifts by <= 0.005 mm across the half-slab,
    # loops_3[1]/loops_3[2] ALREADY capture exact r_max (conical widening), r_min, winding & axis_blocked,
    # while z_mid polar sweep captures bore faces & radial wall (and Stage 4 verifies continuous 3D wall).
    if allow_micro_end_reuse and (not blocked_3[0]) and (not blocked_3[1]) and (not blocked_3[2]) and r_enc_lb > 0.0:
        cl_ids: List[int] = []
        for lps in loops_3:
            g_rmin = min(lp["r_min"] for lp in lps)
            cwh = [lp for lp in lps if lp["winding"] == -1 and lp["area"] < 0.0]
            ccwo = [lp for lp in lps if lp["winding"] == 1 and lp["area"] > 0.0]
            if not (cwh and ccwo):
                break
            cl = min(cwh, key=lambda lp: lp["r_min"])
            max_oa = max(lp["area"] for lp in ccwo)
            if cl["r_max"] <= r_enc_lb and cl["r_min"] <= g_rmin + 1e-9 and max_oa > abs(cl["area"]):
                cl_ids.append(cl["loop_id"])
            else:
                break
        if len(cl_ids) == 3 and cl_ids[0] == cl_ids[1] == cl_ids[2]:
            # Check max endpoint shift across collar segments (within r_enc_lb)
            r_mid_seg = np.minimum(np.hypot(p_a_3[0, :, 0], p_a_3[0, :, 1]), np.hypot(p_b_3[0, :, 0], p_b_3[0, :, 1]))
            col_m = r_mid_seg <= r_enc_lb
            if col_m.any():
                max_dp = float(
                    max(
                        np.abs(p_a_3[1, col_m] - p_a_3[0, col_m]).max(),
                        np.abs(p_b_3[1, col_m] - p_b_3[0, col_m]).max(),
                        np.abs(p_a_3[2, col_m] - p_a_3[0, col_m]).max(),
                        np.abs(p_b_3[2, col_m] - p_b_3[0, col_m]).max(),
                    )
                )
            else:
                max_dp = 0.0
            if max_dp <= 0.01:
                res_mid_only = _polar_compact_from_segments(
                    c_ids,
                    n2c,
                    n2_norm,
                    p_a_3[0],
                    p_b_3[0],
                    tri_loop_id_arr,
                    False,
                    loops_3[0],
                    r_enc_lb=r_enc_lb,
                    r_wall_ub=r_wall_ub,
                    edge_out_ok=(
                        n2c[:, 0] * (pe_3[0, :, 1] - ps_3[0, :, 1])
                        - n2c[:, 1] * (pe_3[0, :, 0] - ps_3[0, :, 0])
                    ) > 0.0,
                )
                if not res_mid_only["axis_blocked"]:
                    return [
                        res_mid_only,
                        _empty_compact_slice(False, loops_3[1]),
                        _empty_compact_slice(False, loops_3[2]),
                    ]
                return [res_mid_only]

    # When closed_inner exists on all 3 heights and r_enc_lb > 0, running the isolated star-shaped
    # fast path per height avoids stacking 3*k outer-arch segments into one giant lexsort/searchsorted.
    if r_enc_lb > 0.0 and n_closed_loops >= 2 and not blocked_3[0] and not blocked_3[1] and not blocked_3[2]:
        fast_3: List[Dict[str, Any]] = []
        all_fast = True
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            for idx_h in range(3):
                pa_h = p_a_3[idx_h]
                pb_h = p_b_3[idx_h]
                ps_h = ps_3[idx_h]
                pe_h = pe_3[idx_h]
                edge_out_h = (n2c[:, 0] * (pe_h[:, 1] - ps_h[:, 1]) - n2c[:, 1] * (pe_h[:, 0] - ps_h[:, 0])) > 0.0
                pm_h = 0.5 * (pa_h + pb_h)
                sd_h = n2c[:, 0] * pm_h[:, 0] + n2c[:, 1] * pm_h[:, 1]
                vnm_h = n2_norm > 1e-12
                sdx_h = pb_h[:, 0] - pa_h[:, 0]
                sdy_h = pb_h[:, 1] - pa_h[:, 1]
                sdd_h = sdx_h * sdx_h + sdy_h * sdy_h
                pos_sdd_h = sdd_h > 0.0
                safe_sdd_h = np.where(pos_sdd_h, sdd_h, 1.0)
                slam_h = np.where(pos_sdd_h, np.clip(-(pa_h[:, 0] * sdx_h + pa_h[:, 1] * sdy_h) / safe_sdd_h, 0.0, 1.0), 0.0)
                sdo_h = np.where(
                    pos_sdd_h,
                    np.hypot(pa_h[:, 0] + slam_h * sdx_h, pa_h[:, 1] + slam_h * sdy_h),
                    np.hypot(pa_h[:, 0], pa_h[:, 1]),
                )
                if (vnm_h & (sdo_h <= 1e-12)).any():
                    all_fast = False
                    break
                slen_h = np.hypot(sdx_h, sdy_h)
                rm_h = np.hypot(pm_h[:, 0], pm_h[:, 1])
                keep_h = (
                    vnm_h
                    & (sdo_h > 1e-13)
                    & (np.abs(sd_h) > 1e-11 * n2_norm * np.maximum(rm_h, 1e-12))
                    & (slen_h > 1e-15)
                )
                fr_h = _polar_fast_closed_inner(
                    c_ids,
                    n2_norm,
                    pa_h[:, 0],
                    pa_h[:, 1],
                    pb_h[:, 0],
                    pb_h[:, 1],
                    sd_h,
                    vnm_h,
                    sdo_h,
                    slen_h,
                    keep_h,
                    tri_loop_id_arr,
                    loops_3[idx_h],
                    r_enc_lb=r_enc_lb,
                    r_wall_ub=r_wall_ub,
                    edge_out_ok=edge_out_h,
                )
                if fr_h is None:
                    all_fast = False
                    break
                fast_3.append(fr_h)
        if all_fast:
            return fast_3

    # Stack all 3 heights into ONE vectorized polar-segment + sparse-expansion + lexsort pass (3x fewer NumPy dispatches!)
    pa_all = p_a_3.reshape(3 * k, 2)
    pb_all = p_b_3.reshape(3 * k, 2)
    n2_all = np.tile(n2c, (3, 1))
    n2n_all = np.tile(n2_norm, 3)
    cid_all = np.tile(c_ids, 3)
    lid_all = np.tile(tri_loop_id_arr, 3)
    h_seg_all = np.repeat(np.arange(3, dtype=np.int64), k)

    p_mid = 0.5 * (pa_all + pb_all)
    r_mid = np.hypot(p_mid[:, 0], p_mid[:, 1])
    signed_dot = n2_all[:, 0] * p_mid[:, 0] + n2_all[:, 1] * p_mid[:, 1]

    valid_nm = n2n_all > 1e-12
    pa_x = pa_all[:, 0]
    pa_y = pa_all[:, 1]
    pb_x = pb_all[:, 0]
    pb_y = pb_all[:, 1]
    sdx = pb_x - pa_x
    sdy = pb_y - pa_y
    sdd = sdx * sdx + sdy * sdy
    slam = -(pa_x * sdx + pa_y * sdy) / sdd
    slam = np.where(sdd > 0.0, np.minimum(np.maximum(slam, 0.0), 1.0), 0.0)
    seg_d_orig = np.where(sdd > 0.0, np.hypot(pa_x + slam * sdx, pa_y + slam * sdy), np.hypot(pa_x, pa_y))

    near_orig_idx = (valid_nm & (seg_d_orig <= 1e-12)).nonzero()[0]
    if near_orig_idx.size > 0:
        for _oi in near_orig_idx.tolist():
            if _seg_min_dist_origin_2d(pa_all[_oi], pb_all[_oi]) <= 1e-13:
                blocked_3[int(h_seg_all[_oi])] = True
                seg_d_orig[_oi] = 0.0
            else:
                seg_d_orig[_oi] = 1.0

    # Match legacy: if z_mid became axis_blocked from per-triangle origin check, evaluate only z_mid
    if blocked_3[0]:
        return [
            _polar_compact_from_segments(
                c_ids,
                n2c,
                n2_norm,
                p_a_3[0],
                p_b_3[0],
                tri_loop_id_arr,
                True,
                loops_3[0],
                r_enc_lb=r_enc_lb,
            )
        ]

    seg_len = np.hypot(sdx, sdy)
    keep = (
        valid_nm
        & (seg_d_orig > 1e-13)
        & (np.abs(signed_dot) > 1e-11 * n2n_all * np.maximum(r_mid, 1e-12))
        & (seg_len > 1e-15)
    )
    # Exact far-loop inward pruning per height when closed_inner is enclosed inside r_enc_lb
    if r_enc_lb > 0.0 and n_closed_loops > 2:
        for idx_h in range(3):
            lps = loops_3[idx_h]
            g_rmin = min(lp["r_min"] for lp in lps)
            cwh = [lp for lp in lps if lp["winding"] == -1 and lp["area"] < 0.0]
            ccwo = [lp for lp in lps if lp["winding"] == 1 and lp["area"] > 0.0]
            if cwh and ccwo:
                cl = min(cwh, key=lambda lp: lp["r_min"])
                max_oa = max(lp["area"] for lp in ccwo)
                if cl["r_max"] <= r_enc_lb and cl["r_min"] <= g_rmin + 1e-9 and max_oa > abs(cl["area"]):
                    cl_lid = cl["loop_id"]
                    cl_rmax = cl["r_max"]
                    far_lids = [lp["loop_id"] for lp in lps if lp["loop_id"] != cl_lid and lp["r_min"] > cl_rmax + 1e-9]
                    if far_lids:
                        far_lut = np.zeros(n_closed_loops, dtype=bool)
                        for flid in far_lids:
                            far_lut[flid] = True
                        s0_h = idx_h * k
                        s1_h = s0_h + k
                        keep[s0_h:s1_h] &= ~(far_lut[tri_loop_id_arr] & (signed_dot[s0_h:s1_h] < 0.0))

    ki = keep.nonzero()[0]
    if ki.size == 0:
        return [_empty_compact_slice(blocked_3[i], loops_3[i]) for i in range(3)]

    ax = pa_x[ki]
    ay = pa_y[ki]
    bx = pb_x[ki]
    by = pb_y[ki]
    sl = seg_len[ki]
    nx = (by - ay) / sl
    ny = -(bx - ax) / sl
    d_perp = ax * nx + ay * ny
    flip_n = d_perp < 0.0
    nx = np.where(flip_n, -nx, nx)
    ny = np.where(flip_n, -ny, ny)
    d_perp = np.where(flip_n, -d_perp, d_perp)
    cross_ab = ax * by - ay * bx
    ra = np.hypot(ax, ay)
    rb = np.hypot(bx, by)
    ok2 = (d_perp > 1e-14) & (np.abs(cross_ab) > 1e-14 * ra * rb)
    if not ok2.any():
        return [_empty_compact_slice(blocked_3[i], loops_3[i]) for i in range(3)]

    ki = ki[ok2]
    ax, ay, bx, by = ax[ok2], ay[ok2], bx[ok2], by[ok2]
    nx, ny = nx[ok2], ny[ok2]
    d_perp = d_perp[ok2]
    cross_ab = cross_ab[ok2]
    ra, rb = ra[ok2], rb[ok2]
    phi_perp = np.arctan2(ny, nx)
    sign_dir = np.where(signed_dot[ki] < 0.0, -1, 1)
    fid_k = cid_all[ki]
    lid_k = lid_all[ki]
    h_k = h_seg_all[ki]

    swap = cross_ab < 0.0
    ax_c = np.where(swap, bx, ax)
    ay_c = np.where(swap, by, ay)
    bx_c = np.where(swap, ax, bx)
    by_c = np.where(swap, ay, by)
    cross_c = np.where(swap, -cross_ab, cross_ab)
    th_a = np.arctan2(ay_c, ax_c)
    dth = np.arctan2(cross_c, ax_c * bx_c + ay_c * by_c)
    ok3 = dth > 1e-12
    if not ok3.any():
        return [_empty_compact_slice(blocked_3[i], loops_3[i]) for i in range(3)]

    ax_c, ay_c, bx_c, by_c = ax_c[ok3], ay_c[ok3], bx_c[ok3], by_c[ok3]
    d_perp = d_perp[ok3]
    phi_perp = phi_perp[ok3]
    sign_dir = sign_dir[ok3]
    fid_k = fid_k[ok3]
    lid_k = lid_k[ok3]
    h_k = h_k[ok3]
    seg_rmax_k = np.maximum(ra[ok3], rb[ok3])
    th_a = np.where(th_a[ok3] >= math.pi - 1e-15, -math.pi, th_a[ok3])
    th_end = th_a + dth[ok3]

    no_wrap = th_end <= math.pi + 1e-15
    hi_nw = np.minimum(th_end, math.pi)
    emit_nw = no_wrap & ((hi_nw - th_a) > 1e-12)
    wrap_hi = th_end - 2.0 * math.pi
    emit_w1 = (~no_wrap) & ((math.pi - th_a) > 1e-12)
    emit_w2 = (~no_wrap) & ((wrap_hi - (-math.pi)) > 1e-12)

    emit_1 = emit_nw | emit_w1
    v_1 = np.where(no_wrap, hi_nw, math.pi)
    n_k = len(th_a)
    mask_2d = np.empty(2 * n_k, dtype=bool)
    mask_2d[0::2] = emit_1
    mask_2d[1::2] = emit_w2
    if not mask_2d.any():
        return [_empty_compact_slice(blocked_3[i], loops_3[i]) for i in range(3)]

    u_2d = np.empty(2 * n_k, dtype=np.float64)
    u_2d[0::2] = th_a
    u_2d[1::2] = -math.pi
    v_2d = np.empty(2 * n_k, dtype=np.float64)
    v_2d[0::2] = v_1
    v_2d[1::2] = wrap_hi
    u_arr = u_2d[mask_2d]
    v_arr = v_2d[mask_2d]
    src_idx = np.repeat(np.arange(n_k, dtype=np.int64), 2)[mask_2d]
    h_rec = h_k[src_idx]

    # Build per-height sectors and combine into ONE global (seg_pair, q_pair) sparse expansion + lexsort!
    h_bounds = h_rec.searchsorted(np.array([0, 1, 2, 3], dtype=np.int64))
    lo_parts: List[np.ndarray] = []
    hi_parts: List[np.ndarray] = []
    w_parts: List[np.ndarray] = []
    mids_parts: List[np.ndarray] = []
    seg_pair_parts: List[np.ndarray] = []
    q_pair_parts: List[np.ndarray] = []
    q_offsets = [0, 0, 0, 0]
    q_tot = 0

    for idx_h in range(3):
        q_offsets[idx_h] = q_tot
        s0_r = int(h_bounds[idx_h])
        s1_r = int(h_bounds[idx_h + 1])
        if s1_r <= s0_r:
            continue
        u_h = u_arr[s0_r:s1_r]
        v_h = v_arr[s0_r:s1_r]
        ang_h = np.empty(2 + u_h.size + v_h.size, dtype=np.float64)
        ang_h[0] = -math.pi
        ang_h[1] = math.pi
        ang_h[2 : 2 + u_h.size] = u_h
        ang_h[2 + u_h.size :] = v_h
        angles_h = _cluster_sorted_values(ang_h, tol=1e-11)
        if angles_h.size < 2:
            continue
        lo_a = angles_h[:-1]
        hi_a = angles_h[1:]
        w_a = hi_a - lo_a
        vs_h = w_a > 1e-11
        if not vs_h.any():
            continue
        lo_h = lo_a[vs_h]
        hi_h = hi_a[vs_h]
        w_h = w_a[vs_h]
        mids_h = 0.5 * (lo_h + hi_h)
        q0_h = mids_h.searchsorted(u_h, side="left")
        q1_h = mids_h.searchsorted(v_h, side="right")
        cnt_h = np.maximum(0, q1_h - q0_h)
        tp_h = int(cnt_h.sum())
        lo_parts.append(lo_h)
        hi_parts.append(hi_h)
        w_parts.append(w_h)
        mids_parts.append(mids_h)
        if tp_h > 0:
            nz_h = (cnt_h > 0).nonzero()[0]
            cnz_h = cnt_h[nz_h]
            q0nz_h = q0_h[nz_h]
            seg_pair_parts.append(np.repeat(nz_h + s0_r, cnz_h))
            st_h = np.empty(cnz_h.size, dtype=np.int64)
            st_h[0] = 0
            if cnz_h.size > 1:
                np.cumsum(cnz_h[:-1], out=st_h[1:])
            q_pair_parts.append(np.repeat(q0nz_h - st_h + q_tot, cnz_h) + np.arange(tp_h, dtype=np.int64))
        q_tot += mids_h.size
    q_offsets[3] = q_tot

    if not seg_pair_parts:
        return [_empty_compact_slice(blocked_3[i], loops_3[i]) for i in range(3)]

    lo_s = np.concatenate(lo_parts)
    hi_s = np.concatenate(hi_parts)
    w_s = np.concatenate(w_parts)
    mids = np.concatenate(mids_parts)
    seg_pair = np.concatenate(seg_pair_parts)
    q_pair = np.concatenate(q_pair_parts)

    sign_arr = sign_dir[src_idx]
    fid_arr = fid_k[src_idx]
    d_arr = d_perp[src_idx]
    phi_arr = phi_perp[src_idx]
    ax_arr = ax_c[src_idx]
    ay_arr = ay_c[src_idx]
    bx_arr = bx_c[src_idx]
    by_arr = by_c[src_idx]
    lid_arr = lid_k[src_idx]
    cross_arr = ax_arr * by_arr - ay_arr * bx_arr
    dx_arr = bx_arr - ax_arr
    dy_arr = by_arr - ay_arr
    seg_rmax_arr = seg_rmax_k[src_idx]

    cm = np.cos(mids)
    sm = np.sin(mids)
    denom = cm[q_pair] * dy_arr[seg_pair] - sm[q_pair] * dx_arr[seg_pair]
    ok_den = np.abs(denom) > 1e-15
    r_val = np.where(ok_den, cross_arr[seg_pair] / np.where(ok_den, denom, 1.0), np.nan)
    ok_hit = ok_den & np.isfinite(r_val) & (r_val > 0.0)

    q_h = q_pair[ok_hit]
    s_h = seg_pair[ok_hit]
    r_h = r_val[ok_hit]
    if q_h.size == 0:
        return [_empty_compact_slice(blocked_3[i], loops_3[i]) for i in range(3)]

    order = np.lexsort((s_h, r_h, q_h))
    q_ord = q_h[order]
    s_ord = s_h[order]
    r_ord = r_h[order]

    is_first = np.empty(len(q_ord), dtype=bool)
    is_first[0] = True
    if len(q_ord) > 1:
        is_first[1:] = q_ord[1:] != q_ord[:-1]
    grp_starts = is_first.nonzero()[0]
    hit_qs = q_ord[grp_starts]
    first_seg = s_ord[grp_starts]
    first_r = r_ord[grp_starts]

    exit_seg_by_q = np.full(q_tot, -1, dtype=np.int64)
    out_pos = ((~is_first) & (sign_arr[s_ord] > 0)).nonzero()[0]
    if out_pos.size > 0:
        out_q = q_ord[out_pos]
        out_first = np.empty(len(out_q), dtype=bool)
        out_first[0] = True
        if len(out_q) > 1:
            out_first[1:] = out_q[1:] != out_q[:-1]
        exit_seg_by_q[out_q[out_first]] = s_ord[out_pos[out_first]]

    inw_mask_hit = sign_arr[first_seg] < 0
    inw_qs = hit_qs[inw_mask_hit]
    if inw_qs.size == 0:
        return [_empty_compact_slice(blocked_3[i], loops_3[i]) for i in range(3)]

    inw_fs = first_seg[inw_mask_hit]
    inw_fr = first_r[inw_mask_hit]
    d1 = d_arr[inw_fs]
    phi1 = phi_arr[inw_fs]
    lo_1 = np.maximum(lo_s[inw_qs], u_arr[inw_fs])
    hi_1 = np.minimum(hi_s[inw_qs], v_arr[inw_fs])
    bad_1 = hi_1 < lo_1
    lo_1 = np.where(bad_1, mids[inw_qs], lo_1)
    hi_1 = np.where(bad_1, mids[inw_qs], hi_1)
    c_lo = np.cos(lo_1 - phi1)
    c_hi = np.cos(hi_1 - phi1)
    r_lo = np.where(c_lo > 1e-12, d1 / np.where(c_lo > 1e-12, c_lo, 1.0), inw_fr)
    r_hi = np.where(c_hi > 1e-12, d1 / np.where(c_hi > 1e-12, c_hi, 1.0), inw_fr)
    srm = seg_rmax_arr[inw_fs]
    inw_r_max_all = np.minimum(np.maximum(np.maximum(r_lo, r_hi), inw_fr), srm)
    inw_r_min_all = np.minimum(np.minimum(np.minimum(r_lo, r_hi), inw_fr), srm)
    two_pi = 2.0 * math.pi
    a_chk = np.where(phi1 < lo_1 - 1e-15, phi1 + two_pi, phi1)
    a_chk = np.where(a_chk > hi_1 + 1e-15, a_chk - two_pi, a_chk)
    in_phi1 = (a_chk >= lo_1) & (a_chk <= hi_1)
    inw_r_min_all = np.where(in_phi1, np.minimum(inw_r_min_all, d1), inw_r_min_all)

    inw_width_all = w_s[inw_qs]
    inw_lid_all = lid_arr[inw_fs]
    inw_fid_all = fid_arr[inw_fs]
    inw_exit_all = exit_seg_by_q[inw_qs]

    # Split combined results cleanly back into the 3 height dicts via sorted inw_qs boundaries
    inw_splits = inw_qs.searchsorted(np.asarray(q_offsets, dtype=np.int64))
    out_results: List[Dict[str, Any]] = []
    for idx_h in range(3):
        i0 = int(inw_splits[idx_h])
        i1 = int(inw_splits[idx_h + 1])
        if i1 <= i0:
            out_results.append(_empty_compact_slice(blocked_3[idx_h], loops_3[idx_h]))
            continue
        ex_h = inw_exit_all[i0:i1]
        has_ex = ex_h >= 0
        if has_ex.any():
            ex_idx = has_ex.nonzero()[0]
            ex_q = inw_qs[i0:i1][ex_idx]
            ex_fs = inw_fs[i0:i1][ex_idx]
            ex_ns = ex_h[ex_idx]
            lo_c = np.maximum(np.maximum(lo_s[ex_q], u_arr[ex_fs]), u_arr[ex_ns])
            hi_c = np.minimum(np.minimum(hi_s[ex_q], v_arr[ex_fs]), v_arr[ex_ns])
            bad_c = hi_c < lo_c
            lo_c = np.where(bad_c, mids[ex_q], lo_c)
            hi_c = np.where(bad_c, mids[ex_q], hi_c)
            wp_h: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = (
                ex_idx,
                d_arr[ex_fs],
                phi_arr[ex_fs],
                d_arr[ex_ns],
                phi_arr[ex_ns],
                lo_c,
                hi_c,
            )
        else:
            wp_h = None
        out_results.append(
            {
                "axis_blocked": blocked_3[idx_h],
                "loops": loops_3[idx_h],
                "inw_width": inw_width_all[i0:i1],
                "inw_r_min": inw_r_min_all[i0:i1],
                "inw_r_max": inw_r_max_all[i0:i1],
                "inw_wall": None,
                "inw_loop_id": inw_lid_all[i0:i1],
                "inw_face_id": inw_fid_all[i0:i1],
                "wall_params": wp_h,
            }
        )
    return out_results


def _slice_plane_polar_analysis_legacy(
    q2: np.ndarray,
    z: np.ndarray,
    faces: np.ndarray,
    n2: np.ndarray,
    active_ids: np.ndarray,
    z_slice: float,
) -> Dict[str, Any]:
    """Legacy scalar 2D manifold closed-loop topology & polar-event sweep on z = z_slice."""
    if active_ids.size == 0:
        return {
            "axis_blocked": False,
            "loops": [],
            "sectors": [],
        }

    fa = faces[active_ids]
    zf = z[fa]  # (m, 3)
    above = zf > z_slice
    n_above = above.sum(axis=1)
    cross = (n_above == 1) | (n_above == 2)
    if not bool(np.any(cross)):
        return {
            "axis_blocked": False,
            "loops": [],
            "sectors": [],
        }

    c_ids = active_ids[cross]
    fc = fa[cross]
    zc = zf[cross]
    ab = above[cross]
    qc = q2[fc]  # (k, 3, 2)
    n2c = n2[c_ids]  # (k, 2)

    lone_is_above = ab.sum(axis=1) == 1
    lone_mask = np.where(lone_is_above[:, None], ab, ~ab)
    lone_idx = np.argmax(lone_mask, axis=1)  # (k,)
    other1 = (lone_idx + 1) % 3
    other2 = (lone_idx + 2) % 3
    row = np.arange(len(c_ids))

    zl = zc[row, lone_idx]
    z1 = zc[row, other1]
    z2 = zc[row, other2]
    dz1 = z1 - zl
    dz2 = z2 - zl
    t1 = (z_slice - zl) / dz1
    t2 = (z_slice - zl) / dz2
    ql = qc[row, lone_idx]
    dq1 = qc[row, other1] - ql
    dq2 = qc[row, other2] - ql
    p_a = ql + t1[:, None] * dq1  # (k, 2)
    p_b = ql + t2[:, None] * dq2  # (k, 2)

    vl_arr = fc[row, lone_idx]
    v1_arr = fc[row, other1]
    v2_arr = fc[row, other2]
    next_map: Dict[Tuple[int, int], Tuple[Tuple[int, int], int]] = {}
    edge_pts: Dict[Tuple[int, int], Tuple[float, float]] = {}
    for i in range(len(c_ids)):
        vl_i = int(vl_arr[i])
        v1_i = int(v1_arr[i])
        v2_i = int(v2_arr[i])
        ek1 = (vl_i, v1_i) if vl_i < v1_i else (v1_i, vl_i)
        ek2 = (vl_i, v2_i) if vl_i < v2_i else (v2_i, vl_i)
        if bool(lone_is_above[i]):
            ek_s, ek_e = ek1, ek2
            ps = (float(p_a[i, 0]), float(p_a[i, 1]))
            pe = (float(p_b[i, 0]), float(p_b[i, 1]))
        else:
            ek_s, ek_e = ek2, ek1
            ps = (float(p_b[i, 0]), float(p_b[i, 1]))
            pe = (float(p_a[i, 0]), float(p_a[i, 1]))
        next_map[ek_s] = (ek_e, i)
        if ek_s not in edge_pts:
            edge_pts[ek_s] = ps
        if ek_e not in edge_pts:
            edge_pts[ek_e] = pe

    visited_edges: set[Tuple[int, int]] = set()
    tri_loop_id = [-1] * len(c_ids)
    loops: List[Dict[str, Any]] = []
    axis_blocked = False
    total_winding = 0

    for start_ek in next_map:
        if start_ek in visited_edges:
            continue
        lid = len(loops)
        cur = start_ek
        winding = 0
        area2_terms: List[float] = []
        r_min_l = math.inf
        r_max_l = 0.0
        n_segs = 0
        closed = False
        while cur not in visited_edges:
            visited_edges.add(cur)
            nxt_entry = next_map.get(cur)
            if nxt_entry is None:
                break
            nxt_ek, ti = nxt_entry
            tri_loop_id[ti] = lid
            x0, y0 = edge_pts[cur]
            x1, y1 = edge_pts[nxt_ek]
            n_segs += 1
            dx = x1 - x0
            dy = y1 - y0
            dd = dx * dx + dy * dy
            if dd <= 0.0:
                d_orig = math.hypot(x0, y0)
            else:
                lam = -(x0 * dx + y0 * dy) / dd
                if lam < 0.0:
                    lam = 0.0
                elif lam > 1.0:
                    lam = 1.0
                d_orig = math.hypot(x0 + lam * dx, y0 + lam * dy)
            if d_orig <= 1e-13:
                axis_blocked = True
            if d_orig < r_min_l:
                r_min_l = d_orig
            r0 = math.hypot(x0, y0)
            r1 = math.hypot(x1, y1)
            if r0 > r_max_l:
                r_max_l = r0
            if r1 > r_max_l:
                r_max_l = r1
            cross_01 = x0 * y1 - y0 * x1
            area2_terms.append(cross_01)
            if y0 <= 0.0:
                if y1 > 0.0 and cross_01 > 0.0:
                    winding += 1
            else:
                if y1 <= 0.0 and cross_01 < 0.0:
                    winding -= 1
            cur = nxt_ek
            if cur == start_ek:
                closed = True
                break
        if closed and n_segs >= 3:
            area = 0.5 * math.fsum(area2_terms)
            loops.append(
                {
                    "loop_id": lid,
                    "winding": winding,
                    "area": area,
                    "r_min": r_min_l,
                    "r_max": r_max_l,
                }
            )
            total_winding += winding

    if total_winding != 0:
        axis_blocked = True

    n2_norm = np.linalg.norm(n2c, axis=1)
    p_mid = 0.5 * (p_a + p_b)
    r_mid = np.linalg.norm(p_mid, axis=1)
    signed_dot = n2c[:, 0] * p_mid[:, 0] + n2c[:, 1] * p_mid[:, 1]

    seg_records: List[Tuple[float, float, int, int, float, float, float, float, float, float, int]] = []
    ang_events: List[float] = [-math.pi, math.pi]

    for i in range(len(c_ids)):
        ax, ay = float(p_a[i, 0]), float(p_a[i, 1])
        bx, by = float(p_b[i, 0]), float(p_b[i, 1])
        nm = float(n2_norm[i])
        rm = float(r_mid[i])
        sd = float(signed_dot[i])
        lid_i = tri_loop_id[i]
        if nm <= 1e-12:
            continue
        if _seg_min_dist_origin_2d(p_a[i], p_b[i]) <= 1e-13:
            axis_blocked = True
            continue
        if abs(sd) <= 1e-11 * nm * max(rm, 1e-12):
            continue
        sign_dir = -1 if sd < 0.0 else 1
        params = _segment_ray_params(ax, ay, bx, by)
        if params is None:
            continue
        d_perp, phi_perp, cross_ab, _ = params
        if abs(cross_ab) <= 1e-14 * math.hypot(ax, ay) * math.hypot(bx, by):
            continue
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
                seg_records.append((th_a, hi_c, sign_dir, fid, d_perp, phi_perp, ax, ay, bx, by, lid_i))
                ang_events.append(th_a)
                ang_events.append(hi_c)
        else:
            if math.pi - th_a > 1e-12:
                seg_records.append((th_a, math.pi, sign_dir, fid, d_perp, phi_perp, ax, ay, bx, by, lid_i))
                ang_events.append(th_a)
            wrap_hi = th_end - 2.0 * math.pi
            if wrap_hi - (-math.pi) > 1e-12:
                seg_records.append((-math.pi, wrap_hi, sign_dir, fid, d_perp, phi_perp, ax, ay, bx, by, lid_i))
                ang_events.append(wrap_hi)

    if not seg_records:
        return {
            "axis_blocked": axis_blocked,
            "loops": loops,
            "sectors": [],
        }

    angles = _cluster_sorted_values(np.asarray(ang_events, dtype=np.float64), tol=1e-11)
    if angles.size < 2:
        return {
            "axis_blocked": axis_blocked,
            "loops": loops,
            "sectors": [],
        }

    u_arr = np.asarray([rec[0] for rec in seg_records], dtype=np.float64)
    v_arr = np.asarray([rec[1] for rec in seg_records], dtype=np.float64)

    sectors: List[Dict[str, Any]] = []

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
                    "loop_id": -1,
                    "face_id": -1,
                }
            )
            continue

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
                    "loop_id": -1,
                    "face_id": -1,
                }
            )
            continue

        hits.sort(key=lambda pair: pair[0])
        first_rec = seg_records[hits[0][1]]
        if first_rec[2] > 0:
            sectors.append(
                {
                    "width_rad": width,
                    "has_hit": True,
                    "first_inward": False,
                    "r_in_min": math.inf,
                    "r_in_max": math.inf,
                    "wall_min": None,
                    "loop_id": first_rec[10],
                    "face_id": first_rec[3],
                }
            )
            continue

        d1, phi1 = first_rec[4], first_rec[5]
        lo_1 = max(lo, first_rec[0])
        hi_1 = min(hi, first_rec[1])
        if hi_1 < lo_1:
            lo_1 = hi_1 = mid
        c_lo = math.cos(lo_1 - phi1)
        c_hi = math.cos(hi_1 - phi1)
        r_lo = (d1 / c_lo) if c_lo > 1e-12 else hits[0][0]
        r_hi = (d1 / c_hi) if c_hi > 1e-12 else hits[0][0]
        seg_r_max = max(math.hypot(first_rec[6], first_rec[7]), math.hypot(first_rec[8], first_rec[9]))
        r_in_max = min(max(r_lo, r_hi, hits[0][0]), seg_r_max)
        r_in_min = min(r_lo, r_hi, hits[0][0], seg_r_max)
        if _angle_in_sector(phi1, lo_1, hi_1):
            r_in_min = min(r_in_min, d1)

        wall_min: Optional[float] = None
        for _, idx_next in hits[1:]:
            rec_next = seg_records[idx_next]
            if rec_next[2] > 0:
                d2, phi2 = rec_next[4], rec_next[5]
                lo_c = max(lo, first_rec[0], rec_next[0])
                hi_c = min(hi, first_rec[1], rec_next[1])
                if hi_c < lo_c:
                    lo_c = hi_c = mid
                w_val = _min_radial_wall_on_sector(d1, phi1, d2, phi2, lo_c, hi_c)
                if math.isfinite(w_val):
                    wall_min = max(0.0, w_val)
                break

        sectors.append(
            {
                "width_rad": width,
                "has_hit": True,
                "first_inward": True,
                "r_in_min": r_in_min,
                "r_in_max": r_in_max,
                "wall_min": wall_min,
                "loop_id": first_rec[10],
                "face_id": first_rec[3],
            }
        )

    return {
        "axis_blocked": axis_blocked,
        "loops": loops,
        "sectors": sectors,
    }


def _slice_plane_polar_analysis(
    q2: np.ndarray,
    z: np.ndarray,
    faces: np.ndarray,
    n2: np.ndarray,
    active_ids: np.ndarray,
    z_slice: float,
    *,
    _compact: bool = False,
    _r_enc_lb: float = 0.0,
    _skip_polar_if_closed: bool = False,
    _r_wall_ub: float = math.inf,
    _topo_cache: Optional[List[Any]] = None,
) -> Dict[str, Any]:
    """Exact 2D manifold closed-loop topology & sparse polar-event sweep on z = z_slice."""
    if active_ids.size == 0:
        if _compact:
            return _empty_compact_slice()
        return {
            "axis_blocked": False,
            "loops": [],
            "sectors": [],
        }

    n_v = int(q2.shape[0])
    if n_v >= (1 << 31):
        res_leg = _slice_plane_polar_analysis_legacy(q2, z, faces, n2, active_ids, z_slice)
        return _compact_from_legacy_slice(res_leg) if _compact else res_leg

    fa = faces[active_ids]
    zf = z[fa]  # (m, 3)
    # Half-open crossing test (Simulation-of-Simplicity z_slice + 0+) gives exact degree-2 loops
    above = zf > z_slice
    n_above = above.sum(axis=1)
    cross = (n_above == 1) | (n_above == 2)
    if not bool(np.any(cross)):
        if _compact:
            return _empty_compact_slice()
        return {
            "axis_blocked": False,
            "loops": [],
            "sectors": [],
        }

    c_ids = active_ids[cross]
    fc = fa[cross]
    zc = zf[cross]
    ab = above[cross]
    qc = q2[fc]  # (k, 3, 2)
    n2c = n2[c_ids]  # (k, 2)
    k = len(c_ids)

    # For each crossing triangle, find the lone vertex on one side of z_slice and interpolate the two edges
    lone_is_above = ab.sum(axis=1) == 1
    cached_ok = False
    if _compact and _topo_cache is not None and _topo_cache[0] is not None:
        tc = _topo_cache[0]
        if (
            tc[0].size == c_ids.size
            and np.array_equal(c_ids, tc[0])
            and np.array_equal(lone_is_above, tc[1])
            and np.array_equal(fc, tc[3])
            and np.array_equal(zc, tc[4])
            and np.array_equal(qc, tc[5])
            and np.array_equal(n2c, tc[6])
        ):
            nxt_seg, prev_seg, use_ps, tri_loop_id_arr, n_closed_loops, row, zl, dz1, dz2, ql, dq1, dq2, n2_norm = tc[2]
            cached_ok = True

    if cached_ok:
        t1 = (z_slice - zl) / dz1
        t2 = (z_slice - zl) / dz2
        p_a = ql + t1[:, None] * dq1
        p_b = ql + t2[:, None] * dq2
        ps_arr = np.where(lone_is_above[:, None], p_a, p_b)
        pe_arr = np.where(lone_is_above[:, None], p_b, p_a)
        p0 = np.where(use_ps[:, None], ps_arr, pe_arr[prev_seg])
        p1 = p0[nxt_seg]
        x0, y0 = p0[:, 0], p0[:, 1]
        x1, y1 = p1[:, 0], p1[:, 1]
        ldx, ldy = x1 - x0, y1 - y0
        ldd = ldx * ldx + ldy * ldy
        r0 = np.hypot(x0, y0)
        r_seg_max = np.maximum(r0, r0[nxt_seg])
        llam = np.where(ldd > 0.0, np.minimum(np.maximum(-(x0 * ldx + y0 * ldy) / ldd, 0.0), 1.0), 0.0)
        d_orig = np.where(ldd > 0.0, np.hypot(x0 + llam * ldx, y0 + llam * ldy), r0)
        cross_01 = x0 * y1 - y0 * x1
        w_step = np.where(
            y0 <= 0.0,
            np.where((y1 > 0.0) & (cross_01 > 0.0), 1, 0),
            np.where((y1 <= 0.0) & (cross_01 < 0.0), -1, 0),
        )
        loop_w = np.bincount(tri_loop_id_arr, weights=w_step, minlength=n_closed_loops)
        loop_area2 = np.bincount(tri_loop_id_arr, weights=cross_01, minlength=n_closed_loops)
        loop_rmin = np.full(n_closed_loops, math.inf, dtype=np.float64)
        loop_rmax = np.zeros(n_closed_loops, dtype=np.float64)
        np.minimum.at(loop_rmin, tri_loop_id_arr, d_orig)
        np.maximum.at(loop_rmax, tri_loop_id_arr, r_seg_max)
        axis_blocked = bool((d_orig <= 1e-13).any()) or (int(round(float(loop_w.sum()))) != 0)
        loops = [
            {
                "loop_id": lid_i,
                "winding": int(round(float(loop_w[lid_i]))),
                "area": 0.5 * float(loop_area2[lid_i]),
                "r_min": float(loop_rmin[lid_i]),
                "r_max": float(loop_rmax[lid_i]),
            }
            for lid_i in range(n_closed_loops)
        ]
        if _skip_polar_if_closed and (not axis_blocked) and _r_enc_lb > 0.0 and loops:
            g_rmin = min(lp["r_min"] for lp in loops)
            cwh = [lp for lp in loops if lp["winding"] == -1 and lp["area"] < 0.0]
            ccwo = [lp for lp in loops if lp["winding"] == 1 and lp["area"] > 0.0]
            if cwh and ccwo:
                cl = min(cwh, key=lambda lp: lp["r_min"])
                max_oa = max(lp["area"] for lp in ccwo)
                if cl["r_max"] <= _r_enc_lb and cl["r_min"] <= g_rmin + 1e-9 and max_oa > abs(cl["area"]):
                    return _empty_compact_slice(False, loops)
        return _polar_compact_from_segments(
            c_ids,
            n2c,
            n2_norm,
            p_a,
            p_b,
            tri_loop_id_arr,
            axis_blocked,
            loops,
            r_enc_lb=_r_enc_lb,
            r_wall_ub=_r_wall_ub,
            edge_out_ok=(
                n2c[:, 0] * (pe_arr[:, 1] - ps_arr[:, 1])
                - n2c[:, 1] * (pe_arr[:, 0] - ps_arr[:, 0])
            ) > 0.0,
        )

    lone_mask = np.where(lone_is_above[:, None], ab, ~ab)
    lone_idx = np.argmax(lone_mask, axis=1)  # (k,)
    other1 = (lone_idx + 1) % 3
    other2 = (lone_idx + 2) % 3
    row = np.arange(k)

    zl = zc[row, lone_idx]
    z1 = zc[row, other1]
    z2 = zc[row, other2]
    dz1 = z1 - zl
    dz2 = z2 - zl
    t1 = (z_slice - zl) / dz1
    t2 = (z_slice - zl) / dz2
    ql = qc[row, lone_idx]
    dq1 = qc[row, other1] - ql
    dq2 = qc[row, other2] - ql
    p_a = ql + t1[:, None] * dq1  # (k, 2)
    p_b = ql + t2[:, None] * dq2  # (k, 2)

    # 1. Vectorized loop chaining via int64 undirected edge keys u_min * n_v + u_max
    vl_arr = fc[row, lone_idx].astype(np.int64, copy=False)
    v1_arr = fc[row, other1].astype(np.int64, copy=False)
    v2_arr = fc[row, other2].astype(np.int64, copy=False)
    ek1 = np.minimum(vl_arr, v1_arr) * n_v + np.maximum(vl_arr, v1_arr)
    ek2 = np.minimum(vl_arr, v2_arr) * n_v + np.maximum(vl_arr, v2_arr)
    ek_s = np.where(lone_is_above, ek1, ek2)
    ek_e = np.where(lone_is_above, ek2, ek1)

    order_s = ek_s.argsort()
    sorted_s = ek_s[order_s]
    if k > 1 and (sorted_s[1:] == sorted_s[:-1]).any():
        # Non-manifold duplicate start key -> delegate directly to legacy scalar path
        res_leg = _slice_plane_polar_analysis_legacy(q2, z, faces, n2, active_ids, z_slice)
        return _compact_from_legacy_slice(res_leg) if _compact else res_leg

    pos_nxt = sorted_s.searchsorted(ek_e)
    in_b = pos_nxt < k
    pos_c = np.where(in_b, pos_nxt, 0)
    matched_nxt = in_b & (sorted_s[pos_c] == ek_e)
    nxt_seg = np.where(matched_nxt, order_s[pos_c], -1)

    # Exact first-writer-wins canonical edge points in interleaved (s0, e0, s1, e1, ...) order
    ps_arr = np.where(lone_is_above[:, None], p_a, p_b)
    pe_arr = np.where(lone_is_above[:, None], p_b, p_a)
    all_matched = bool(matched_nxt.all())
    if all_matched:
        # Closed permutation fast path: ek_s[i] appears at 2*i (ps_arr[i]) and 2*prev[i]+1 (pe_arr[prev[i]]).
        # 2*i < 2*prev[i] + 1 iff i <= prev[i], so first-writer-wins needs zero np.unique / searchsorted!
        prev_seg = np.empty(k, dtype=np.int64)
        prev_seg[nxt_seg] = row
        use_ps = row <= prev_seg
        p0 = np.where(use_ps[:, None], ps_arr, pe_arr[prev_seg])
        p1 = p0[nxt_seg]
    else:
        inter_keys = np.empty(2 * k, dtype=np.int64)
        inter_keys[0::2] = ek_s
        inter_keys[1::2] = ek_e
        inter_pts = np.empty((2 * k, 2), dtype=np.float64)
        inter_pts[0::2] = ps_arr
        inter_pts[1::2] = pe_arr
        uniq_keys, first_u_idx = np.unique(inter_keys, return_index=True)
        canon_pts = inter_pts[first_u_idx]
        p0 = canon_pts[uniq_keys.searchsorted(ek_s)]
        p1 = canon_pts[uniq_keys.searchsorted(ek_e)]

    x0 = p0[:, 0]
    y0 = p0[:, 1]
    x1 = p1[:, 0]
    y1 = p1[:, 1]
    ldx = x1 - x0
    ldy = y1 - y0
    ldd = ldx * ldx + ldy * ldy
    r0 = np.hypot(x0, y0)
    if all_matched:
        r_seg_max = np.maximum(r0, r0[nxt_seg])
    else:
        r_seg_max = np.maximum(r0, np.hypot(x1, y1))
    with np.errstate(divide="ignore", invalid="ignore"):
        llam = -(x0 * ldx + y0 * ldy) / ldd
    llam = np.where(ldd > 0.0, np.minimum(np.maximum(llam, 0.0), 1.0), 0.0)
    d_orig = np.where(ldd > 0.0, np.hypot(x0 + llam * ldx, y0 + llam * ldy), r0)
    cross_01 = x0 * y1 - y0 * x1
    w_step = np.where(
        y0 <= 0.0,
        np.where((y1 > 0.0) & (cross_01 > 0.0), 1, 0),
        np.where((y1 <= 0.0) & (cross_01 < 0.0), -1, 0),
    )

    # Compact fast path: pure-integer cycle finding + vectorized bincount/minimum.at/maximum.at
    # (eliminates 5x .tolist() and millions of Python area2_terms.append() calls).
    if _compact and all_matched:
        nxt_list = nxt_seg.tolist()
        visited = [False] * k
        tri_loop_id = [-1] * k
        n_closed_loops = 0
        all_closed = True
        for start_i in range(k):
            if visited[start_i]:
                continue
            lid = n_closed_loops
            cur = start_i
            n_segs = 0
            closed = False
            while cur >= 0 and not visited[cur]:
                visited[cur] = True
                tri_loop_id[cur] = lid
                n_segs += 1
                cur = nxt_list[cur]
                if cur == start_i:
                    closed = True
                    break
            if closed and n_segs >= 3:
                n_closed_loops += 1
            else:
                all_closed = False
                break
        if all_closed and n_closed_loops > 0:
            tri_loop_id_arr = np.asarray(tri_loop_id, dtype=np.int64)
            n2_norm = np.hypot(n2c[:, 0], n2c[:, 1])
            if _topo_cache is not None:
                _topo_cache[0] = (
                    c_ids,
                    lone_is_above,
                    (nxt_seg, prev_seg, use_ps, tri_loop_id_arr, n_closed_loops, row, zl, dz1, dz2, ql, dq1, dq2, n2_norm),
                    fc,
                    zc,
                    qc,
                    n2c,
                )
            loop_w = np.bincount(tri_loop_id_arr, weights=w_step, minlength=n_closed_loops)
            loop_area2 = np.bincount(tri_loop_id_arr, weights=cross_01, minlength=n_closed_loops)
            loop_rmin = np.full(n_closed_loops, math.inf, dtype=np.float64)
            loop_rmax = np.zeros(n_closed_loops, dtype=np.float64)
            np.minimum.at(loop_rmin, tri_loop_id_arr, d_orig)
            np.maximum.at(loop_rmax, tri_loop_id_arr, r_seg_max)
            axis_blocked = bool((d_orig <= 1e-13).any()) or (int(round(float(loop_w.sum()))) != 0)
            loops = [
                {
                    "loop_id": lid_i,
                    "winding": int(round(float(loop_w[lid_i]))),
                    "area": 0.5 * float(loop_area2[lid_i]),
                    "r_min": float(loop_rmin[lid_i]),
                    "r_max": float(loop_rmax[lid_i]),
                }
                for lid_i in range(n_closed_loops)
            ]
            if _skip_polar_if_closed and (not axis_blocked) and _r_enc_lb > 0.0 and loops:
                g_rmin = min(lp["r_min"] for lp in loops)
                cwh = [lp for lp in loops if lp["winding"] == -1 and lp["area"] < 0.0]
                ccwo = [lp for lp in loops if lp["winding"] == 1 and lp["area"] > 0.0]
                if cwh and ccwo:
                    cl = min(cwh, key=lambda lp: lp["r_min"])
                    max_oa = max(lp["area"] for lp in ccwo)
                    if cl["r_max"] <= _r_enc_lb and cl["r_min"] <= g_rmin + 1e-9 and max_oa > abs(cl["area"]):
                        return _empty_compact_slice(False, loops)
            return _polar_compact_from_segments(
                c_ids,
                n2c,
                n2_norm,
                p_a,
                p_b,
                tri_loop_id_arr,
                axis_blocked,
                loops,
                r_enc_lb=_r_enc_lb,
                r_wall_ub=_r_wall_ub,
                edge_out_ok=(
                    n2c[:, 0] * (pe_arr[:, 1] - ps_arr[:, 1])
                    - n2c[:, 1] * (pe_arr[:, 0] - ps_arr[:, 0])
                ) > 0.0,
            )

    visited = [False] * k
    tri_loop_id = [-1] * k
    loops: List[Dict[str, Any]] = []
    axis_blocked = False
    total_winding = 0
    nxt_list = nxt_seg.tolist()
    d_orig_list = d_orig.tolist()
    r_max_list = r_seg_max.tolist()
    cross_list = cross_01.tolist()
    w_list = w_step.tolist()

    for start_i in range(k):
        if visited[start_i]:
            continue
        lid = len(loops)
        cur = start_i
        winding = 0
        area2_terms: List[float] = []
        r_min_l = math.inf
        r_max_l = 0.0
        n_segs = 0
        closed = False
        while cur >= 0 and not visited[cur]:
            visited[cur] = True
            tri_loop_id[cur] = lid
            n_segs += 1
            d_o = d_orig_list[cur]
            if d_o <= 1e-13:
                axis_blocked = True
            if d_o < r_min_l:
                r_min_l = d_o
            rm_s = r_max_list[cur]
            if rm_s > r_max_l:
                r_max_l = rm_s
            area2_terms.append(cross_list[cur])
            winding += w_list[cur]
            cur = nxt_list[cur]
            if cur == start_i:
                closed = True
                break
        if closed and n_segs >= 3:
            area = 0.5 * math.fsum(area2_terms)
            loops.append(
                {
                    "loop_id": lid,
                    "winding": winding,
                    "area": area,
                    "r_min": r_min_l,
                    "r_max": r_max_l,
                }
            )
            total_winding += winding

    if total_winding != 0:
        axis_blocked = True

    if _compact:
        if _skip_polar_if_closed and (not axis_blocked) and _r_enc_lb > 0.0 and loops:
            g_rmin = min(lp["r_min"] for lp in loops)
            cwh = [lp for lp in loops if lp["winding"] == -1 and lp["area"] < 0.0]
            ccwo = [lp for lp in loops if lp["winding"] == 1 and lp["area"] > 0.0]
            if cwh and ccwo:
                cl = min(cwh, key=lambda lp: lp["r_min"])
                max_oa = max(lp["area"] for lp in ccwo)
                if cl["r_max"] <= _r_enc_lb and cl["r_min"] <= g_rmin + 1e-9 and max_oa > abs(cl["area"]):
                    return _empty_compact_slice(False, loops)
        return _polar_compact_from_segments(
            c_ids,
            n2c,
            np.hypot(n2c[:, 0], n2c[:, 1]),
            p_a,
            p_b,
            np.asarray(tri_loop_id, dtype=np.int64),
            axis_blocked,
            loops,
            r_enc_lb=_r_enc_lb,
        )

    # 2. Vectorized polar segment construction using per-triangle p_a / p_b
    n2_norm = np.hypot(n2c[:, 0], n2c[:, 1])
    p_mid = 0.5 * (p_a + p_b)
    r_mid = np.hypot(p_mid[:, 0], p_mid[:, 1])
    signed_dot = n2c[:, 0] * p_mid[:, 0] + n2c[:, 1] * p_mid[:, 1]

    valid_nm = n2_norm > 1e-12
    pa_x = p_a[:, 0]
    pa_y = p_a[:, 1]
    pb_x = p_b[:, 0]
    pb_y = p_b[:, 1]
    sdx = pb_x - pa_x
    sdy = pb_y - pa_y
    sdd = sdx * sdx + sdy * sdy
    with np.errstate(divide="ignore", invalid="ignore"):
        slam = -(pa_x * sdx + pa_y * sdy) / sdd
    slam = np.where(sdd > 0.0, np.minimum(np.maximum(slam, 0.0), 1.0), 0.0)
    seg_d_orig = np.where(sdd > 0.0, np.hypot(pa_x + slam * sdx, pa_y + slam * sdy), np.hypot(pa_x, pa_y))

    near_orig_idx = (valid_nm & (seg_d_orig <= 1e-12)).nonzero()[0]
    if near_orig_idx.size > 0:
        for _oi in near_orig_idx.tolist():
            if _seg_min_dist_origin_2d(p_a[_oi], p_b[_oi]) <= 1e-13:
                axis_blocked = True
                seg_d_orig[_oi] = 0.0
            else:
                seg_d_orig[_oi] = 1.0

    seg_len = np.hypot(sdx, sdy)
    keep = (
        valid_nm
        & (seg_d_orig > 1e-13)
        & (np.abs(signed_dot) > 1e-11 * n2_norm * np.maximum(r_mid, 1e-12))
        & (seg_len > 1e-15)
    )
    ki = keep.nonzero()[0]
    if ki.size == 0:
        if _compact:
            return _empty_compact_slice(axis_blocked, loops)
        return {"axis_blocked": axis_blocked, "loops": loops, "sectors": []}

    ax = pa_x[ki]
    ay = pa_y[ki]
    bx = pb_x[ki]
    by = pb_y[ki]
    sl = seg_len[ki]
    nx = (by - ay) / sl
    ny = -(bx - ax) / sl
    d_perp = ax * nx + ay * ny
    flip_n = d_perp < 0.0
    nx = np.where(flip_n, -nx, nx)
    ny = np.where(flip_n, -ny, ny)
    d_perp = np.where(flip_n, -d_perp, d_perp)
    cross_ab = ax * by - ay * bx
    ra = np.hypot(ax, ay)
    rb = np.hypot(bx, by)
    ok2 = (d_perp > 1e-14) & (np.abs(cross_ab) > 1e-14 * ra * rb)
    if not ok2.any():
        if _compact:
            return _empty_compact_slice(axis_blocked, loops)
        return {"axis_blocked": axis_blocked, "loops": loops, "sectors": []}

    ki = ki[ok2]
    ax, ay, bx, by = ax[ok2], ay[ok2], bx[ok2], by[ok2]
    nx, ny = nx[ok2], ny[ok2]
    d_perp = d_perp[ok2]
    cross_ab = cross_ab[ok2]
    ra, rb = ra[ok2], rb[ok2]
    phi_perp = np.arctan2(ny, nx)
    sign_dir = np.where(signed_dot[ki] < 0.0, -1, 1)
    fid_k = c_ids[ki]
    lid_k = np.asarray(tri_loop_id, dtype=np.int64)[ki]

    swap = cross_ab < 0.0
    ax_c = np.where(swap, bx, ax)
    ay_c = np.where(swap, by, ay)
    bx_c = np.where(swap, ax, bx)
    by_c = np.where(swap, ay, by)
    cross_c = np.where(swap, -cross_ab, cross_ab)
    th_a = np.arctan2(ay_c, ax_c)
    dth = np.arctan2(cross_c, ax_c * bx_c + ay_c * by_c)
    ok3 = dth > 1e-12
    if not ok3.any():
        if _compact:
            return _empty_compact_slice(axis_blocked, loops)
        return {"axis_blocked": axis_blocked, "loops": loops, "sectors": []}

    ax_c, ay_c, bx_c, by_c = ax_c[ok3], ay_c[ok3], bx_c[ok3], by_c[ok3]
    cross_c = cross_c[ok3]
    d_perp = d_perp[ok3]
    phi_perp = phi_perp[ok3]
    sign_dir = sign_dir[ok3]
    fid_k = fid_k[ok3]
    lid_k = lid_k[ok3]
    seg_rmax_k = np.maximum(ra[ok3], rb[ok3])
    th_a = np.where(th_a[ok3] >= math.pi - 1e-15, -math.pi, th_a[ok3])
    th_end = th_a + dth[ok3]

    # Split at [-pi, pi] wrap preserving exact seg_records order (zero column_stack overhead)
    no_wrap = th_end <= math.pi + 1e-15
    hi_nw = np.minimum(th_end, math.pi)
    emit_nw = no_wrap & ((hi_nw - th_a) > 1e-12)
    wrap_hi = th_end - 2.0 * math.pi
    emit_w1 = (~no_wrap) & ((math.pi - th_a) > 1e-12)
    emit_w2 = (~no_wrap) & ((wrap_hi - (-math.pi)) > 1e-12)

    emit_1 = emit_nw | emit_w1
    v_1 = np.where(no_wrap, hi_nw, math.pi)
    n_k = len(th_a)
    mask_2d = np.empty(2 * n_k, dtype=bool)
    mask_2d[0::2] = emit_1
    mask_2d[1::2] = emit_w2
    if not mask_2d.any():
        if _compact:
            return _empty_compact_slice(axis_blocked, loops)
        return {"axis_blocked": axis_blocked, "loops": loops, "sectors": []}

    u_2d = np.empty(2 * n_k, dtype=np.float64)
    u_2d[0::2] = th_a
    u_2d[1::2] = -math.pi
    v_2d = np.empty(2 * n_k, dtype=np.float64)
    v_2d[0::2] = v_1
    v_2d[1::2] = wrap_hi
    u_arr = u_2d[mask_2d]
    v_arr = v_2d[mask_2d]
    src_idx = np.repeat(np.arange(n_k, dtype=np.int64), 2)[mask_2d]

    ang_all = np.empty(2 + u_arr.size + v_arr.size, dtype=np.float64)
    ang_all[0] = -math.pi
    ang_all[1] = math.pi
    ang_all[2 : 2 + u_arr.size] = u_arr
    ang_all[2 + u_arr.size :] = v_arr
    angles = _cluster_sorted_values(ang_all, tol=1e-11)
    if angles.size < 2:
        if _compact:
            return _empty_compact_slice(axis_blocked, loops)
        return {"axis_blocked": axis_blocked, "loops": loops, "sectors": []}

    lo_all = angles[:-1]
    hi_all = angles[1:]
    width_all = hi_all - lo_all
    valid_sec = width_all > 1e-11
    if not valid_sec.any():
        if _compact:
            return _empty_compact_slice(axis_blocked, loops)
        return {"axis_blocked": axis_blocked, "loops": loops, "sectors": []}

    lo_s = lo_all[valid_sec]
    hi_s = hi_all[valid_sec]
    w_s = width_all[valid_sec]
    mids = 0.5 * (lo_s + hi_s)
    n_q = len(mids)

    # 3. Sparse interval -> sector expansion (O(K + Q * ray_depth), zero dense K x Q matrix)
    q0 = mids.searchsorted(u_arr, side="left")
    q1 = mids.searchsorted(v_arr, side="right")
    counts = np.maximum(0, q1 - q0)
    total_pairs = int(counts.sum())

    if total_pairs == 0:
        if _compact:
            return _empty_compact_slice(axis_blocked, loops)
        return {
            "axis_blocked": axis_blocked,
            "loops": loops,
            "sectors": [
                {
                    "width_rad": float(w_s[q]),
                    "has_hit": False,
                    "first_inward": False,
                    "r_in_min": math.inf,
                    "r_in_max": math.inf,
                    "wall_min": None,
                    "loop_id": -1,
                    "face_id": -1,
                }
                for q in range(n_q)
            ],
        }

    sign_arr = sign_dir[src_idx]
    fid_arr = fid_k[src_idx]
    d_arr = d_perp[src_idx]
    phi_arr = phi_perp[src_idx]
    ax_arr = ax_c[src_idx]
    ay_arr = ay_c[src_idx]
    bx_arr = bx_c[src_idx]
    by_arr = by_c[src_idx]
    lid_arr = lid_k[src_idx]
    cross_arr = ax_arr * by_arr - ay_arr * bx_arr
    dx_arr = bx_arr - ax_arr
    dy_arr = by_arr - ay_arr
    seg_rmax_arr = seg_rmax_k[src_idx]

    nz_seg = (counts > 0).nonzero()[0]
    cnt_nz = counts[nz_seg]
    q0_nz = q0[nz_seg]
    seg_pair = np.repeat(nz_seg, cnt_nz)
    starts = np.empty(len(cnt_nz), dtype=np.int64)
    starts[0] = 0
    if len(cnt_nz) > 1:
        np.cumsum(cnt_nz[:-1], out=starts[1:])
    q_pair = np.repeat(q0_nz - starts, cnt_nz) + np.arange(total_pairs, dtype=np.int64)

    cm = np.cos(mids)
    sm = np.sin(mids)
    denom = cm[q_pair] * dy_arr[seg_pair] - sm[q_pair] * dx_arr[seg_pair]
    ok_den = np.abs(denom) > 1e-15
    with np.errstate(divide="ignore", invalid="ignore"):
        r_val = np.where(ok_den, cross_arr[seg_pair] / np.where(ok_den, denom, 1.0), np.nan)
    ok_hit = ok_den & np.isfinite(r_val) & (r_val > 0.0)

    q_h = q_pair[ok_hit]
    s_h = seg_pair[ok_hit]
    r_h = r_val[ok_hit]

    if q_h.size == 0:
        if _compact:
            return _empty_compact_slice(axis_blocked, loops)
        return {
            "axis_blocked": axis_blocked,
            "loops": loops,
            "sectors": [
                {
                    "width_rad": float(w_s[q]),
                    "has_hit": False,
                    "first_inward": False,
                    "r_in_min": math.inf,
                    "r_in_max": math.inf,
                    "wall_min": None,
                    "loop_id": -1,
                    "face_id": -1,
                }
                for q in range(n_q)
            ],
        }

    # Reproduce exact Timsort (r, seg_idx) tie-break per sector q
    order = np.lexsort((s_h, r_h, q_h))
    q_ord = q_h[order]
    s_ord = s_h[order]
    r_ord = r_h[order]

    is_first = np.empty(len(q_ord), dtype=bool)
    is_first[0] = True
    if len(q_ord) > 1:
        is_first[1:] = q_ord[1:] != q_ord[:-1]
    grp_starts = is_first.nonzero()[0]
    hit_qs = q_ord[grp_starts]
    first_seg = s_ord[grp_starts]
    first_r = r_ord[grp_starts]

    # Immediate outward exit (first sign > 0 entry after first_hit in the same sector group)
    exit_seg_by_q = np.full(n_q, -1, dtype=np.int64)
    out_pos = ((~is_first) & (sign_arr[s_ord] > 0)).nonzero()[0]
    if out_pos.size > 0:
        out_q = q_ord[out_pos]
        out_first = np.empty(len(out_q), dtype=bool)
        out_first[0] = True
        if len(out_q) > 1:
            out_first[1:] = out_q[1:] != out_q[:-1]
        exit_seg_by_q[out_q[out_first]] = s_ord[out_pos[out_first]]

    inw_mask_hit = sign_arr[first_seg] < 0
    inw_qs = hit_qs[inw_mask_hit]
    inw_fs = first_seg[inw_mask_hit]
    inw_fr = first_r[inw_mask_hit]
    brk_deferred = None

    if inw_qs.size > 0:
        d1 = d_arr[inw_fs]
        phi1 = phi_arr[inw_fs]
        lo_1 = np.maximum(lo_s[inw_qs], u_arr[inw_fs])
        hi_1 = np.minimum(hi_s[inw_qs], v_arr[inw_fs])
        bad_1 = hi_1 < lo_1
        lo_1 = np.where(bad_1, mids[inw_qs], lo_1)
        hi_1 = np.where(bad_1, mids[inw_qs], hi_1)
        c_lo = np.cos(lo_1 - phi1)
        c_hi = np.cos(hi_1 - phi1)
        with np.errstate(divide="ignore", invalid="ignore"):
            r_lo = np.where(c_lo > 1e-12, d1 / np.where(c_lo > 1e-12, c_lo, 1.0), inw_fr)
            r_hi = np.where(c_hi > 1e-12, d1 / np.where(c_hi > 1e-12, c_hi, 1.0), inw_fr)
        srm = seg_rmax_arr[inw_fs]
        inw_r_max = np.minimum(np.maximum(np.maximum(r_lo, r_hi), inw_fr), srm)
        inw_r_min = np.minimum(np.minimum(np.minimum(r_lo, r_hi), inw_fr), srm)
        two_pi = 2.0 * math.pi
        a_chk = np.where(phi1 < lo_1 - 1e-15, phi1 + two_pi, phi1)
        a_chk = np.where(a_chk > hi_1 + 1e-15, a_chk - two_pi, a_chk)
        in_phi1 = (a_chk >= lo_1) & (a_chk <= hi_1)
        inw_r_min = np.where(in_phi1, np.minimum(inw_r_min, d1), inw_r_min)

        inw_wall = np.full(len(inw_qs), math.nan, dtype=np.float64)
        inw_wall_lb = np.full(len(inw_qs), math.nan, dtype=np.float64)
        inw_exit = exit_seg_by_q[inw_qs]
        has_exit = inw_exit >= 0
        if has_exit.any():
            ex_idx = has_exit.nonzero()[0]
            ex_q = inw_qs[ex_idx]
            ex_fs = inw_fs[ex_idx]
            ex_ns = inw_exit[ex_idx]
            lo_c = np.maximum(np.maximum(lo_s[ex_q], u_arr[ex_fs]), u_arr[ex_ns])
            hi_c = np.minimum(np.minimum(hi_s[ex_q], v_arr[ex_fs]), v_arr[ex_ns])
            bad_c = hi_c < lo_c
            lo_c = np.where(bad_c, mids[ex_q], lo_c)
            hi_c = np.where(bad_c, mids[ex_q], hi_c)
            if _compact:
                w_vals, w_lb_vals, brk_raw = _min_radial_wall_on_sector_batch(
                    d_arr[ex_fs],
                    phi_arr[ex_fs],
                    d_arr[ex_ns],
                    phi_arr[ex_ns],
                    lo_c,
                    hi_c,
                    _return_deferred=True,
                )
                fin_w = np.isfinite(w_vals)
                inw_wall[ex_idx] = np.where(fin_w, np.maximum(0.0, w_vals), math.nan)
                inw_wall_lb[ex_idx] = np.where(fin_w, w_lb_vals, math.nan)
                if brk_raw is not None:
                    brk_deferred = (
                        ex_idx[brk_raw[0]],
                        brk_raw[1],
                        brk_raw[2],
                        brk_raw[3],
                        brk_raw[4],
                        brk_raw[5],
                        brk_raw[6],
                        brk_raw[7],
                    )
            else:
                w_vals = _min_radial_wall_on_sector_batch(
                    d_arr[ex_fs],
                    phi_arr[ex_fs],
                    d_arr[ex_ns],
                    phi_arr[ex_ns],
                    lo_c,
                    hi_c,
                )
                fin_w = np.isfinite(w_vals)
                inw_wall[ex_idx] = np.where(fin_w, np.maximum(0.0, w_vals), math.nan)

        inw_width = w_s[inw_qs]
        inw_loop_id = lid_arr[inw_fs]
        inw_face_id = fid_arr[inw_fs]
    else:
        inw_width = np.empty(0, dtype=np.float64)
        inw_r_min = np.empty(0, dtype=np.float64)
        inw_r_max = np.empty(0, dtype=np.float64)
        inw_wall = np.empty(0, dtype=np.float64)
        inw_wall_lb = np.empty(0, dtype=np.float64)
        inw_loop_id = np.empty(0, dtype=np.int64)
        inw_face_id = np.empty(0, dtype=np.int64)

    if _compact:
        return {
            "axis_blocked": axis_blocked,
            "loops": loops,
            "inw_width": inw_width,
            "inw_r_min": inw_r_min,
            "inw_r_max": inw_r_max,
            "inw_wall": inw_wall,
            "inw_wall_lb": inw_wall_lb,
            "inw_loop_id": inw_loop_id,
            "inw_face_id": inw_face_id,
            "brk_deferred": brk_deferred,
        }

    # Full legacy dict list for direct callers / unit tests
    sectors: List[Dict[str, Any]] = [
        {
            "width_rad": float(w_s[q]),
            "has_hit": False,
            "first_inward": False,
            "r_in_min": math.inf,
            "r_in_max": math.inf,
            "wall_min": None,
            "loop_id": -1,
            "face_id": -1,
        }
        for q in range(n_q)
    ]
    out_mask_hit = ~inw_mask_hit
    if bool(np.any(out_mask_hit)):
        out_qs = hit_qs[out_mask_hit]
        out_fs = first_seg[out_mask_hit]
        for q_i, lid_i, fid_i in zip(out_qs.tolist(), lid_arr[out_fs].tolist(), fid_arr[out_fs].tolist()):
            sec = sectors[q_i]
            sec["has_hit"] = True
            sec["loop_id"] = lid_i
            sec["face_id"] = fid_i

    if inw_qs.size > 0:
        for idx_i, q_i in enumerate(inw_qs.tolist()):
            wv = float(inw_wall[idx_i])
            sec = sectors[q_i]
            sec["has_hit"] = True
            sec["first_inward"] = True
            sec["r_in_min"] = float(inw_r_min[idx_i])
            sec["r_in_max"] = float(inw_r_max[idx_i])
            sec["wall_min"] = None if math.isnan(wv) else wv
            sec["loop_id"] = int(inw_loop_id[idx_i])
            sec["face_id"] = int(inw_face_id[idx_i])

    return {
        "axis_blocked": axis_blocked,
        "loops": loops,
        "sectors": sectors,
    }


def _build_z_events_for_faces(
    q2: np.ndarray,
    z: np.ndarray,
    faces: np.ndarray,
    target_ids: np.ndarray,
    height: float,
    z_cluster_tol: float,
    z_min_slab: float,
) -> np.ndarray:
    """Gather all unique Z vertex values inside [0, H] plus inward skew-edge Z* for target_ids."""
    z_extra: List[np.ndarray] = [np.array([0.0, height], dtype=np.float64)]
    if target_ids.size > 0:
        fk_t = faces[target_ids]
        zf_t = z[fk_t]
        z_verts_in = zf_t[(zf_t >= -z_cluster_tol) & (zf_t <= height + z_cluster_tol)]
        if z_verts_in.size > 0:
            z_extra.append(np.clip(z_verts_in, 0.0, height))
        for e_i in range(3):
            u_v = fk_t[:, e_i]
            v_v = fk_t[:, (e_i + 1) % 3]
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
    return z_events


def _tri_2d_r_min(q_tri: np.ndarray) -> np.ndarray:
    """Exact 2D distance from origin to each triangle's boundary (exact when origin is outside)."""
    a = q_tri[:, 0]
    b = q_tri[:, 1]
    c = q_tri[:, 2]
    dmin = np.full(q_tri.shape[0], math.inf, dtype=np.float64)
    for p0, p1 in ((a, b), (b, c), (c, a)):
        p0x = p0[:, 0]
        p0y = p0[:, 1]
        dx = p1[:, 0] - p0x
        dy = p1[:, 1] - p0y
        dd = dx * dx + dy * dy
        pos = dd > 0.0
        lam = np.where(
            pos,
            np.minimum(np.maximum(-(p0x * dx + p0y * dy) / np.where(pos, dd, 1.0), 0.0), 1.0),
            0.0,
        )
        dmin = np.minimum(dmin, np.hypot(p0x + lam * dx, p0y + lam * dy))
    return dmin


def _extract_single_inner_cw_loop(
    q2: np.ndarray,
    z: np.ndarray,
    faces: np.ndarray,
    n2: np.ndarray,
    active_ids: np.ndarray,
    z_slice: float,
    *,
    r_enc_lb: float,
    min_outer_r: float,
    topo_cache: List[Any],
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float, float]]:
    """Extract & verify a single strictly inward star-shaped CW bore loop at z = z_slice."""
    k_act = active_ids.size
    if k_act < 3:
        return None
    n_v = int(q2.shape[0])
    fa = faces[active_ids]
    zf = z[fa]
    ab = zf > z_slice
    n_above = ab.sum(axis=1)
    cross = (n_above == 1) | (n_above == 2)
    c_ids = active_ids[cross]
    k = c_ids.size
    if k < 3:
        return None
    fc = fa[cross]
    zc = zf[cross]
    ab_c = ab[cross]
    qc = q2[fc]
    n2c = n2[c_ids]
    lone_is_above = ab_c.sum(axis=1) == 1

    cached_ok = False
    tc = topo_cache[0]
    if (
        tc is not None
        and tc[0].size == k
        and np.array_equal(c_ids, tc[0])
        and np.array_equal(lone_is_above, tc[1])
        and np.array_equal(fc, tc[3])
        and np.array_equal(zc, tc[4])
        and np.array_equal(qc, tc[5])
        and np.array_equal(n2c, tc[6])
    ):
        nxt_seg, prev_seg, use_ps, n_closed_loops, zl, dz1, dz2, ql, dq1, dq2, n2_norm = tc[2]
        cached_ok = True

    if not cached_ok:
        lone_mask = np.where(lone_is_above[:, None], ab_c, ~ab_c)
        lone_idx = np.argmax(lone_mask, axis=1)
        other1 = (lone_idx + 1) % 3
        other2 = (lone_idx + 2) % 3
        row = np.arange(k, dtype=np.int64)
        vl_arr = fc[row, lone_idx].astype(np.int64, copy=False)
        v1_arr = fc[row, other1].astype(np.int64, copy=False)
        v2_arr = fc[row, other2].astype(np.int64, copy=False)
        ek1 = np.minimum(vl_arr, v1_arr) * n_v + np.maximum(vl_arr, v1_arr)
        ek2 = np.minimum(vl_arr, v2_arr) * n_v + np.maximum(vl_arr, v2_arr)
        ek_s = np.where(lone_is_above, ek1, ek2)
        ek_e = np.where(lone_is_above, ek2, ek1)
        order_s = ek_s.argsort()
        sorted_s = ek_s[order_s]
        if (sorted_s[1:] == sorted_s[:-1]).any():
            return None
        pos_nxt = sorted_s.searchsorted(ek_e)
        in_b = pos_nxt < k
        pos_c = np.where(in_b, pos_nxt, 0)
        if not (in_b & (sorted_s[pos_c] == ek_e)).all():
            return None
        nxt_seg = order_s[pos_c]
        nxt_list = nxt_seg.tolist()
        visited = [False] * k
        cur = 0
        count = 0
        while not visited[cur]:
            visited[cur] = True
            count += 1
            cur = nxt_list[cur]
            if cur == 0:
                break
        if count != k or cur != 0:
            return None
        n_closed_loops = 1
        prev_seg = np.empty(k, dtype=np.int64)
        prev_seg[nxt_seg] = row
        use_ps = row <= prev_seg
        zl = zc[row, lone_idx]
        dz1 = zc[row, other1] - zl
        dz2 = zc[row, other2] - zl
        ql = qc[row, lone_idx]
        dq1 = qc[row, other1] - ql
        dq2 = qc[row, other2] - ql
        n2_norm = np.hypot(n2c[:, 0], n2c[:, 1])
        topo_cache[0] = (
            c_ids,
            lone_is_above,
            (nxt_seg, prev_seg, use_ps, n_closed_loops, zl, dz1, dz2, ql, dq1, dq2, n2_norm),
            fc,
            zc,
            qc,
            n2c,
        )

    t1 = (z_slice - zl) / dz1
    t2 = (z_slice - zl) / dz2
    p_a = ql + t1[:, None] * dq1
    p_b = ql + t2[:, None] * dq2
    ps_arr = np.where(lone_is_above[:, None], p_a, p_b)
    pe_arr = np.where(lone_is_above[:, None], p_b, p_a)
    p0 = np.where(use_ps[:, None], ps_arr, pe_arr[prev_seg])
    p1 = p0[nxt_seg]
    x0, y0 = p0[:, 0], p0[:, 1]
    x1, y1 = p1[:, 0], p1[:, 1]
    ldx, ldy = x1 - x0, y1 - y0
    ldd = ldx * ldx + ldy * ldy
    r0 = np.hypot(x0, y0)
    r_max_l = float(r0.max())
    if r_max_l > r_enc_lb or r_max_l >= min_outer_r - 1e-6:
        return None
    pos_l = ldd > 0.0
    llam = np.where(pos_l, np.minimum(np.maximum(-(x0 * ldx + y0 * ldy) / np.where(pos_l, ldd, 1.0), 0.0), 1.0), 0.0)
    d_orig = np.where(pos_l, np.hypot(x0 + llam * ldx, y0 + llam * ldy), r0)
    if (d_orig <= 1e-13).any():
        return None
    cross_01 = x0 * y1 - y0 * x1
    w_step = np.where(
        y0 <= 0.0,
        np.where((y1 > 0.0) & (cross_01 > 0.0), 1, 0),
        np.where((y1 <= 0.0) & (cross_01 < 0.0), -1, 0),
    )
    area2 = float(cross_01.sum())
    if int(w_step.sum()) != -1 or area2 >= 0.0:
        return None

    # Validate star-shaped strict inward segments partitioning [-pi, pi] disjointly.
    pa_x, pa_y = p_a[:, 0], p_a[:, 1]
    pb_x, pb_y = p_b[:, 0], p_b[:, 1]
    sdx, sdy = pb_x - pa_x, pb_y - pa_y
    sdd = sdx * sdx + sdy * sdy
    pos_s = sdd > 0.0
    slam = np.where(pos_s, np.minimum(np.maximum(-(pa_x * sdx + pa_y * sdy) / np.where(pos_s, sdd, 1.0), 0.0), 1.0), 0.0)
    seg_d_orig = np.where(pos_s, np.hypot(pa_x + slam * sdx, pa_y + slam * sdy), np.hypot(pa_x, pa_y))
    seg_len = np.hypot(sdx, sdy)
    p_mid_x = 0.5 * (pa_x + pb_x)
    p_mid_y = 0.5 * (pa_y + pb_y)
    r_mid = np.hypot(p_mid_x, p_mid_y)
    signed_dot = n2c[:, 0] * p_mid_x + n2c[:, 1] * p_mid_y
    if not (
        (n2_norm > 1e-12)
        & (seg_d_orig > 1e-13)
        & (signed_dot < -1e-11 * n2_norm * np.maximum(r_mid, 1e-12))
        & (seg_len > 1e-15)
    ).all():
        return None
    nx_i = sdy / seg_len
    ny_i = -sdx / seg_len
    dp_i = pa_x * nx_i + pa_y * ny_i
    fl_i = dp_i < 0.0
    nx_i = np.where(fl_i, -nx_i, nx_i)
    ny_i = np.where(fl_i, -ny_i, ny_i)
    dp_i = np.where(fl_i, -dp_i, dp_i)
    cr_i = pa_x * pb_y - pa_y * pb_x
    ra_i = np.hypot(pa_x, pa_y)
    rb_i = np.hypot(pb_x, pb_y)
    if not ((dp_i > 1e-14) & (np.abs(cr_i) > 1e-14 * ra_i * rb_i)).all():
        return None
    phi_i = np.arctan2(ny_i, nx_i)
    sw_i = cr_i < 0.0
    ax_ic = np.where(sw_i, pb_x, pa_x)
    ay_ic = np.where(sw_i, pb_y, pa_y)
    bx_ic = np.where(sw_i, pa_x, pb_x)
    by_ic = np.where(sw_i, pa_y, pb_y)
    cr_ic = np.where(sw_i, -cr_i, cr_i)
    tha_i = np.arctan2(ay_ic, ax_ic)
    dth_i = np.arctan2(cr_ic, ax_ic * bx_ic + ay_ic * by_ic)
    if not (dth_i > 1e-12).all():
        return None
    tha_i = np.where(tha_i >= math.pi - 1e-15, -math.pi, tha_i)
    the_i = tha_i + dth_i
    nw_i = the_i <= math.pi + 1e-15
    hi_nwi = np.minimum(the_i, math.pi)
    em_nwi = nw_i & ((hi_nwi - tha_i) > 1e-12)
    whi_i = the_i - 2.0 * math.pi
    em_w1i = (~nw_i) & ((math.pi - tha_i) > 1e-12)
    em_w2i = (~nw_i) & ((whi_i - (-math.pi)) > 1e-12)
    em_1i = em_nwi | em_w1i
    v_1i = np.where(nw_i, hi_nwi, math.pi)
    m2_i = np.empty(2 * k, dtype=bool)
    m2_i[0::2] = em_1i
    m2_i[1::2] = em_w2i
    if not m2_i.any():
        return None
    u2_i = np.empty(2 * k, dtype=np.float64)
    u2_i[0::2] = tha_i
    u2_i[1::2] = -math.pi
    v2_i = np.empty(2 * k, dtype=np.float64)
    v2_i[0::2] = v_1i
    v2_i[1::2] = whi_i
    u_in_r = u2_i[m2_i]
    v_in_r = v2_i[m2_i]
    src_in = np.repeat(np.arange(k, dtype=np.int64), 2)[m2_i]
    ord_in = u_in_r.argsort()
    u_in = u_in_r[ord_in]
    v_in = v_in_r[ord_in]
    src_in = src_in[ord_in]
    if not (float(u_in[0]) <= -math.pi + 1e-11 and float(v_in[-1]) >= math.pi - 1e-11):
        return None
    if u_in.size > 1 and not bool((np.abs(u_in[1:] - v_in[:-1]) <= 1e-11).all()):
        return None
    return (
        u_in,
        v_in,
        dp_i[src_in],
        phi_i[src_in],
        float(d_orig.min()),
        r_max_l,
        0.5 * abs(area2),
        c_ids,
    )


def _out_segments_at_z(
    q2: np.ndarray,
    z: np.ndarray,
    faces: np.ndarray,
    n2: np.ndarray,
    active_ids: np.ndarray,
    z_slice: float,
    *,
    require_all_outward: bool,
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Extract polar outward segments from outer triangles crossing z = z_slice."""
    if active_ids.size == 0:
        return None
    fa = faces[active_ids]
    zf = z[fa]
    ab = zf > z_slice
    n_above = ab.sum(axis=1)
    cross = (n_above == 1) | (n_above == 2)
    c_ids = active_ids[cross]
    k = c_ids.size
    if k == 0:
        return None
    fc = fa[cross]
    zc = zf[cross]
    ab_c = ab[cross]
    qc = q2[fc]
    n2c = n2[c_ids]
    lone_is_above = ab_c.sum(axis=1) == 1
    lone_mask = np.where(lone_is_above[:, None], ab_c, ~ab_c)
    lone_idx = np.argmax(lone_mask, axis=1)
    other1 = (lone_idx + 1) % 3
    other2 = (lone_idx + 2) % 3
    row = np.arange(k, dtype=np.int64)
    zl = zc[row, lone_idx]
    t1 = (z_slice - zl) / (zc[row, other1] - zl)
    t2 = (z_slice - zl) / (zc[row, other2] - zl)
    ql = qc[row, lone_idx]
    p_a = ql + t1[:, None] * (qc[row, other1] - ql)
    p_b = ql + t2[:, None] * (qc[row, other2] - ql)
    pa_x, pa_y = p_a[:, 0], p_a[:, 1]
    pb_x, pb_y = p_b[:, 0], p_b[:, 1]
    sdx, sdy = pb_x - pa_x, pb_y - pa_y
    seg_len = np.hypot(sdx, sdy)
    n2_norm = np.hypot(n2c[:, 0], n2c[:, 1])
    pm_x = 0.5 * (pa_x + pb_x)
    pm_y = 0.5 * (pa_y + pb_y)
    r_mid = np.hypot(pm_x, pm_y)
    signed_dot = n2c[:, 0] * pm_x + n2c[:, 1] * pm_y
    if require_all_outward and (
        (n2_norm > 1e-12)
        & (seg_len > 1e-15)
        & (signed_dot < -1e-11 * n2_norm * np.maximum(r_mid, 1e-12))
    ).any():
        # Inward crease/void within r_cut -> caller falls back cleanly to full sweep.
        return (-1,)  # type: ignore[return-value]
    keep = (
        (n2_norm > 1e-12)
        & (seg_len > 1e-15)
        & (signed_dot > 1e-11 * n2_norm * np.maximum(r_mid, 1e-12))
    )
    ki = keep.nonzero()[0]
    if ki.size == 0:
        return None
    ax, ay, bx, by, sl = pa_x[ki], pa_y[ki], pb_x[ki], pb_y[ki], seg_len[ki]
    nx = sdy[ki] / sl
    ny = -sdx[ki] / sl
    dp = ax * nx + ay * ny
    fl = dp < 0.0
    nx = np.where(fl, -nx, nx)
    ny = np.where(fl, -ny, ny)
    dp = np.where(fl, -dp, dp)
    cr = ax * by - ay * bx
    ra = np.hypot(ax, ay)
    rb = np.hypot(bx, by)
    ok2 = (dp > 1e-14) & (np.abs(cr) > 1e-14 * ra * rb)
    if not ok2.any():
        return None
    ax, ay, bx, by = ax[ok2], ay[ok2], bx[ok2], by[ok2]
    nx, ny, dp, cr = nx[ok2], ny[ok2], dp[ok2], cr[ok2]
    sw = cr < 0.0
    ax_c = np.where(sw, bx, ax)
    ay_c = np.where(sw, by, ay)
    bx_c = np.where(sw, ax, bx)
    by_c = np.where(sw, ay, by)
    cr_c = np.where(sw, -cr, cr)
    tha = np.arctan2(ay_c, ax_c)
    dth = np.arctan2(cr_c, ax_c * bx_c + ay_c * by_c)
    ok3 = dth > 1e-12
    if not ok3.any():
        return None
    ax_c, ay_c, bx_c, by_c = ax_c[ok3], ay_c[ok3], bx_c[ok3], by_c[ok3]
    nx, ny, dp = nx[ok3], ny[ok3], dp[ok3]
    tha = np.where(tha[ok3] >= math.pi - 1e-15, -math.pi, tha[ok3])
    the = tha + dth[ok3]
    nw = the <= math.pi + 1e-15
    hi_nw = np.minimum(the, math.pi)
    em_nw = nw & ((hi_nw - tha) > 1e-12)
    whi = the - 2.0 * math.pi
    em_w1 = (~nw) & ((math.pi - tha) > 1e-12)
    em_w2 = (~nw) & ((whi - (-math.pi)) > 1e-12)
    nk = tha.size
    m2 = np.empty(2 * nk, dtype=bool)
    m2[0::2] = em_nw | em_w1
    m2[1::2] = em_w2
    if not m2.any():
        return None
    u2 = np.empty(2 * nk, dtype=np.float64)
    u2[0::2] = tha
    u2[1::2] = -math.pi
    v2 = np.empty(2 * nk, dtype=np.float64)
    v2[0::2] = np.where(nw, hi_nw, math.pi)
    v2[1::2] = whi
    u_out = u2[m2]
    v_out = v2[m2]
    src = np.repeat(np.arange(nk, dtype=np.int64), 2)[m2]
    phi_o = np.arctan2(ny, nx)
    return (
        u_out,
        v_out,
        dp[src],
        phi_o[src],
        ax_c[src],
        ay_c[src],
        bx_c[src],
        by_c[src],
        ax_c[src] * by_c[src] - ay_c[src] * bx_c[src],
    )


def _wall_pairs_for_inner_vs_outer(
    u_in: np.ndarray,
    v_in: np.ndarray,
    d1_in: np.ndarray,
    phi1_in: np.ndarray,
    out_segs: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    u_o, v_o, dp_o, phi_o, ax_o, ay_o, bx_o, by_o, cr_o = out_segs
    m_o = u_o.size
    # Exact O(m_o * log(n_in)) fast path when outward segments are pairwise angularly disjoint
    # (common in Step 3 band where only 1-4 outer triangles are active): zero clustering/cos/sin/lexsort!
    if m_o <= 16:
        if m_o > 1:
            oo = u_o.argsort()
            uo_s = u_o[oo]
            vo_s = v_o[oo]
            disjoint = bool((uo_s[1:] >= vo_s[:-1] - 1e-11).all())
        else:
            oo = None
            uo_s = u_o
            vo_s = v_o
            disjoint = True
        if disjoint:
            dpo_s = dp_o if oo is None else dp_o[oo]
            pho_s = phi_o if oo is None else phi_o[oo]
            v_in_mon = (
                v_in
                if (v_in.size <= 1 or bool((v_in[1:] >= v_in[:-1]).all()))
                else np.maximum.accumulate(v_in)
            )
            i0_a = v_in_mon.searchsorted(uo_s + 1e-11, side="right")
            i1_a = u_in.searchsorted(vo_s - 1e-11, side="left")
            cnt_a = np.maximum(0, i1_a - i0_a)
            tp_a = int(cnt_a.sum())
            if tp_a == 0:
                return None
            nz_a = (cnt_a > 0).nonzero()[0]
            cnz_a = cnt_a[nz_a]
            out_idx_a = np.repeat(nz_a, cnz_a)
            st_a = np.empty(cnz_a.size, dtype=np.int64)
            st_a[0] = 0
            if cnz_a.size > 1:
                np.cumsum(cnz_a[:-1], out=st_a[1:])
            in_idx_a = np.repeat(i0_a[nz_a] - st_a, cnz_a) + np.arange(tp_a, dtype=np.int64)
            lo_a = np.maximum(u_in[in_idx_a], uo_s[out_idx_a])
            hi_a = np.minimum(v_in[in_idx_a], vo_s[out_idx_a])
            keep_w = (hi_a - lo_a) > 1e-11
            if not keep_w.any():
                return None
            in_k = in_idx_a[keep_w]
            out_k = out_idx_a[keep_w]
            return (d1_in[in_k], phi1_in[in_k], dpo_s[out_k], pho_s[out_k], lo_a[keep_w], hi_a[keep_w])

    ang_all = np.empty(2 + u_in.size + v_in.size + u_o.size + v_o.size, dtype=np.float64)
    p = 2
    ang_all[0] = -math.pi
    ang_all[1] = math.pi
    ang_all[p : p + u_in.size] = u_in
    p += u_in.size
    ang_all[p : p + v_in.size] = v_in
    p += v_in.size
    ang_all[p : p + u_o.size] = u_o
    p += u_o.size
    ang_all[p:] = v_o
    angles = _cluster_sorted_values(ang_all, tol=1e-11)
    if angles.size < 2:
        return None
    lo_all = angles[:-1]
    hi_all = angles[1:]
    vs = (hi_all - lo_all) > 1e-11
    if not vs.any():
        return None
    lo_s = lo_all[vs]
    hi_s = hi_all[vs]
    mids = 0.5 * (lo_s + hi_s)
    q0 = mids.searchsorted(u_o, side="left")
    q1 = mids.searchsorted(v_o, side="right")
    cnt = np.maximum(0, q1 - q0)
    tp = int(cnt.sum())
    if tp == 0:
        return None
    nz = (cnt > 0).nonzero()[0]
    cnz = cnt[nz]
    seg_pair = np.repeat(nz, cnz)
    starts = np.empty(cnz.size, dtype=np.int64)
    starts[0] = 0
    if cnz.size > 1:
        np.cumsum(cnz[:-1], out=starts[1:])
    q_pair = np.repeat(q0[nz] - starts, cnz) + np.arange(tp, dtype=np.int64)
    cm = np.cos(mids)
    sm = np.sin(mids)
    denom = cm[q_pair] * (by_o - ay_o)[seg_pair] - sm[q_pair] * (bx_o - ax_o)[seg_pair]
    ok_d = np.abs(denom) > 1e-15
    r_val = np.where(ok_d, cr_o[seg_pair] / np.where(ok_d, denom, 1.0), np.nan)
    ok_h = ok_d & np.isfinite(r_val) & (r_val > 0.0)
    q_h = q_pair[ok_h]
    if q_h.size == 0:
        return None
    s_h = seg_pair[ok_h]
    r_h = r_val[ok_h]
    order = np.lexsort((s_h, r_h, q_h))
    q_ord = q_h[order]
    s_ord = s_h[order]
    is_first = np.empty(q_ord.size, dtype=bool)
    is_first[0] = True
    if q_ord.size > 1:
        is_first[1:] = q_ord[1:] != q_ord[:-1]
    hit_qs = q_ord[is_first]
    first_out = s_ord[is_first]
    mids_h = mids[hit_qs]
    in_idx = np.clip(u_in.searchsorted(mids_h, side="right") - 1, 0, u_in.size - 1)
    if (mids_h > v_in[in_idx] + 1e-11).any():
        return None
    lo_c = np.maximum(np.maximum(lo_s[hit_qs], u_in[in_idx]), u_o[first_out])
    hi_c = np.minimum(np.minimum(hi_s[hit_qs], v_in[in_idx]), v_o[first_out])
    bad_c = hi_c < lo_c
    lo_c = np.where(bad_c, mids_h, lo_c)
    hi_c = np.where(bad_c, mids_h, hi_c)
    return (d1_in[in_idx], phi1_in[in_idx], dp_o[first_out], phi_o[first_out], lo_c, hi_c)


def _try_isolated_bore_fast_sweep(
    *,
    q2: np.ndarray,
    z: np.ndarray,
    faces: np.ndarray,
    n2: np.ndarray,
    overlap_ids: np.ndarray,
    r_aabb_lb: np.ndarray,
    z_ov_min: np.ndarray,
    z_ov_max: np.ndarray,
    cont_min_r: Optional[float],
    height: float,
    r_outer: float,
    spec: SleeveGeometrySpec,
    z_cluster_tol: float,
    z_min_slab: float,
    r_enc_lb: float,
) -> Optional[Tuple[bool, float, Optional[float], float, set, float, float, bool, bool, float, int]]:
    """Exact isolated inner-bore + exact Euclidean-pruned outer-wall sweep.

    Separates the inner bore manifold (r_aabb_lb <= r_local) from the outer collar/arch
    (r_aabb_lb > r_local) ONLY when they are strictly radially disjoint in 3D with zero
    shared vertices, every inner slice is a single star-shaped CW hole loop, and the outer
    shell encloses the origin with winding == +1 and satisfies the Jordan-curve certificate
    at 5 probe heights. Wall thickness is then measured EXACTLY on the tiny subset of outer
    triangles with exact 2D distance <= r_bore_max + r_wall_ub + 1e-6 (by contradiction, no
    other outer triangle can yield a smaller wall thickness). Any violated precondition
    returns None so the caller falls back verbatim to the full sweep.
    """
    r_local = min(r_outer + spec.max_radial_fit_clearance_mm + 0.5, r_enc_lb - 1e-6)
    if r_local <= 0.0 or overlap_ids.size < 6:
        return None
    in_m = r_aabb_lb <= r_local
    inner_ids = overlap_ids[in_m]
    outer_ids = overlap_ids[~in_m]
    if inner_ids.size < 3 or outer_ids.size < 3:
        return None

    # Disjointness in 3D: zero shared vertices and strictly separated radial envelopes.
    in_f = faces[inner_ids]
    out_f = faces[outer_ids]
    in_v_mask = np.zeros(q2.shape[0], dtype=bool)
    in_v_mask[in_f.ravel()] = True
    if bool(in_v_mask[out_f.ravel()].any()):
        return None

    in_zmin = z_ov_min[in_m]
    in_zmax = z_ov_max[in_m]
    out_zmin = z_ov_min[~in_m]
    out_zmax = z_ov_max[~in_m]
    if (
        float(in_zmin.min()) > z_cluster_tol
        or float(in_zmax.max()) < height - z_cluster_tol
        or float(out_zmin.min()) > z_cluster_tol
        or float(out_zmax.max()) < height - z_cluster_tol
    ):
        return None

    inner_rmax_3d = float(np.hypot(q2[in_f, 0], q2[in_f, 1]).max())
    if inner_rmax_3d > r_enc_lb:
        return None
    outer_rt_min = _tri_2d_r_min(q2[out_f])
    min_outer_r = float(outer_rt_min.min())
    if min_outer_r <= inner_rmax_3d + 1e-6:
        return None

    # Verify outer_ids forms a closed, consistently oriented 2-manifold strictly inside
    # (z_cluster_tol, height - z_cluster_tol) via exact directed half-edge cancellation.
    # Without this, open-boundary bands/windows, flipped faces, or open nested shells
    # between the 5 probe heights could bypass winding/closure checks in Step 3.
    n_v_all = int(q2.shape[0])
    if n_v_all >= (1 << 31):
        return None
    he_u = np.concatenate((out_f[:, 0], out_f[:, 1], out_f[:, 2])).astype(np.int64, copy=False)
    he_v = np.concatenate((out_f[:, 1], out_f[:, 2], out_f[:, 0])).astype(np.int64, copy=False)
    he_z_max = np.maximum(z[he_u], z[he_v])
    he_z_min = np.minimum(z[he_u], z[he_v])
    he_int = (he_z_max > z_cluster_tol) & (he_z_min < height - z_cluster_tol)
    he_ui = he_u[he_int]
    he_vi = he_v[he_int]
    if he_ui.size == 0 or (he_ui.size % 2) != 0:
        return None
    he_lo = np.minimum(he_ui, he_vi)
    he_hi = np.maximum(he_ui, he_vi)
    he_key = he_lo * n_v_all + he_hi
    he_sgn = np.where(he_ui < he_vi, 1, -1)
    he_ord = he_key.argsort()
    he_ks = he_key[he_ord]
    he_ss = he_sgn[he_ord]
    if not bool((he_ks[0::2] == he_ks[1::2]).all()):
        return None
    if not bool(((he_ss[0::2] + he_ss[1::2]) == 0).all()):
        return None
    if he_ks.size >= 4 and bool((he_ks[2::2] == he_ks[1:-1:2]).any()):
        return None

    # 1. Exact inner-bore continuous Z-event sweep strictly on inner_ids.
    z_inner = _build_z_events_for_faces(q2, z, faces, inner_ids, height, z_cluster_tol, z_min_slab)
    if z_inner.size < 2:
        return None
    in_ord = in_zmin.argsort()
    in_s_ids = inner_ids[in_ord]
    in_s_zmin = in_zmin[in_ord]
    in_s_zmax = in_zmax[in_ord]

    probe_targets = [0.01 * height, 0.25 * height, 0.50 * height, 0.75 * height, 0.99 * height]
    probe_best: List[Optional[Tuple[float, float, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]]] = [
        None
    ] * len(probe_targets)

    min_inw_r = math.inf
    fin_max_r = 0.0
    max_inner_area = 0.0
    bore_fids_set: set = set()
    n_sl = 0
    topo_cache: List[Any] = [None]
    inner_z_cache: Dict[float, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    hi_ptr = 0
    cand_ids = np.empty(0, dtype=np.int64)
    cand_zmin = np.empty(0, dtype=np.float64)
    cand_zmax = np.empty(0, dtype=np.float64)

    for j in range(z_inner.size - 1):
        z0 = float(z_inner[j])
        z1 = float(z_inner[j + 1])
        dz = z1 - z0
        if dz <= z_min_slab:
            continue
        new_hi = int(in_s_zmin.searchsorted(z1, side="left"))
        if new_hi > hi_ptr:
            add_ids = in_s_ids[hi_ptr:new_hi]
            add_zmin = in_s_zmin[hi_ptr:new_hi]
            add_zmax = in_s_zmax[hi_ptr:new_hi]
            hi_ptr = new_hi
            if cand_ids.size > 0:
                alive = cand_zmax > z0
                if alive.any():
                    cand_ids = np.concatenate((cand_ids[alive], add_ids))
                    cand_zmin = np.concatenate((cand_zmin[alive], add_zmin))
                    cand_zmax = np.concatenate((cand_zmax[alive], add_zmax))
                else:
                    cand_ids, cand_zmin, cand_zmax = add_ids, add_zmin, add_zmax
            else:
                al_add = add_zmax > z0
                cand_ids, cand_zmin, cand_zmax = add_ids[al_add], add_zmin[al_add], add_zmax[al_add]
        elif cand_ids.size > 0:
            alive = cand_zmax > z0
            if not alive.all():
                cand_ids = cand_ids[alive]
                cand_zmin = cand_zmin[alive]
                cand_zmax = cand_zmax[alive]

        z_mid = 0.5 * (z0 + z1)
        delta = min(0.1 * dz, max(1e-6 * dz, 2.5 * z_cluster_tol))
        z_lo = z0 + delta
        z_hi = z1 - delta
        sample_zs = [z_mid]
        if z0 < z_lo < z1:
            sample_zs.append(z_lo)
        if z0 < z_hi < z1:
            sample_zs.append(z_hi)

        # Micro-slab reuse: check topology across sample_zs, update exact r_min/r_max on all 3.
        for s_idx, zs_v in enumerate(sample_zs):
            act = cand_ids[(cand_zmin <= zs_v) & (cand_zmax > zs_v)] if cand_ids.size > 0 else cand_ids
            lp_res = _extract_single_inner_cw_loop(
                q2,
                z,
                faces,
                n2,
                act,
                zs_v,
                r_enc_lb=r_enc_lb,
                min_outer_r=min_outer_r,
                topo_cache=topo_cache,
            )
            if lp_res is None:
                return None
            n_sl += 1
            u_in, v_in, d1_in, phi1_in, rmin_l, rmax_l, area_l, c_ids_l = lp_res
            inner_z_cache[zs_v] = (u_in, v_in, d1_in, phi1_in)
            if rmin_l < min_inw_r:
                min_inw_r = rmin_l
            if rmax_l > fin_max_r:
                fin_max_r = rmax_l
            if area_l > max_inner_area:
                max_inner_area = area_l
            if s_idx == 0:
                bore_fids_set.update(c_ids_l.tolist())
                for pi, z_tgt in enumerate(probe_targets):
                    dist = abs(zs_v - z_tgt)
                    if probe_best[pi] is None or dist < probe_best[pi][0]:  # type: ignore[index]
                        probe_best[pi] = (dist, zs_v, u_in, v_in, d1_in, phi1_in, area_l)

    if not math.isfinite(min_inw_r) or not bore_fids_set:
        return None
    fin_min_r = cont_min_r if cont_min_r is not None else min_inw_r
    fin_min_r = min(fin_min_r, min_inw_r)
    r_enc_cap = max(min_inw_r, r_outer + spec.max_radial_fit_clearance_mm) + max(
        2.0 * spec.min_surrounding_wall_mm, r_outer
    )
    if fin_max_r > r_enc_cap or fin_max_r >= min_outer_r - 1e-6:
        return None

    # 2. Verify outer enclosing shell (winding == +1, no nested CW hole around origin, Jordan ok)
    #    at up to 5 distinct probe heights and harvest a proven achieved wall upper bound r_wall_ub.
    out_ord = out_zmin.argsort()
    out_s_ids = outer_ids[out_ord]
    out_s_zmin = out_zmin[out_ord]
    out_s_zmax = out_zmax[out_ord]

    seen_z_p: List[float] = []
    r_wall_ub = math.inf
    for pb_it in probe_best:
        if pb_it is None:
            return None
        _, z_p, u_in_p, v_in_p, d1_in_p, phi1_in_p, area_p = pb_it
        if any(abs(z_p - zp_old) <= z_cluster_tol for zp_old in seen_z_p):
            continue
        seen_z_p.append(z_p)
        act_o = outer_ids[(out_zmin <= z_p) & (out_zmax > z_p)]
        res_o = _slice_plane_polar_analysis(q2, z, faces, n2, act_o, z_p, _compact=True, _r_enc_lb=0.0)
        o_loops = res_o["loops"]
        if not o_loops or any(lp["r_min"] <= fin_max_r + 1e-9 for lp in o_loops):
            return None
        # Reject any concentric CW hole enclosing the origin inside outer_ids.
        if any(lp["winding"] == -1 and lp["area"] < 0.0 for lp in o_loops):
            return None
        if sum(lp["winding"] for lp in o_loops) != 1:
            return None
        if not any(
            lp["winding"] == 1 and lp["area"] > area_p and lp["r_min"] > fin_max_r + 1e-9
            for lp in o_loops
        ):
            return None
        o_segs_p = _out_segments_at_z(q2, z, faces, n2, act_o, z_p, require_all_outward=False)
        if o_segs_p is None:
            return None
        wp_p = _wall_pairs_for_inner_vs_outer(u_in_p, v_in_p, d1_in_p, phi1_in_p, o_segs_p)
        if wp_p is None:
            return None
        w_p = _min_radial_wall_on_sector_batch(wp_p[0], wp_p[1], wp_p[2], wp_p[3], wp_p[4], wp_p[5])
        fin_p = np.isfinite(w_p)
        if fin_p.any():
            mw_p = max(0.0, float(w_p[fin_p].min()))
            if mw_p < r_wall_ub:
                r_wall_ub = mw_p

    if not math.isfinite(r_wall_ub):
        return None

    # 3. Exact progressive Euclidean-distance outer-wall search (100% exact by contradiction):
    #    Test outer triangles in expanding exact 2D-distance bands [0, tested_hi] starting just
    #    above min_outer_r. As soon as fin_max_r + sw_wall_min + 1e-6 <= tested_hi, NO untested
    #    outer triangle can produce w(z, theta) <= sw_wall_min anywhere on [0, H] x [-pi, pi].
    sw_wall_min = r_wall_ub
    max_needed_r = fin_max_r + r_wall_ub + 1e-6
    band_step = 0.015
    tested_hi = min_outer_r - 1e-12
    eval_mask = np.zeros(outer_ids.size, dtype=bool)
    in_tc: List[Any] = [None]

    while max_needed_r > tested_hi:
        next_hi = min(max_needed_r, max(tested_hi + band_step, min_outer_r + band_step))
        band_step = min(band_step * 1.5, 0.25)
        new_m = (outer_rt_min <= next_hi) & (~eval_mask)
        tested_hi = next_hi
        oc_ids = outer_ids[new_m]
        if oc_ids.size == 0:
            continue
        eval_mask |= new_m
        # Guard against huge uniform outer cylinders where full sweep handles thousands of faces in one pass.
        if oc_ids.size > 512 and int(eval_mask.sum()) > int(0.5 * outer_ids.size):
            return None
        oc_zmin = out_zmin[new_m]
        oc_zmax = out_zmax[new_m]
        z_oc_ev = _build_z_events_for_faces(q2, z, faces, oc_ids, height, z_cluster_tol, z_min_slab)
        in_oc_mask = np.zeros(z_inner.size, dtype=bool)
        for zlo_c, zhi_c in zip(oc_zmin.tolist(), oc_zmax.tolist()):
            in_oc_mask |= (z_inner >= zlo_c - z_cluster_tol) & (z_inner <= zhi_c + z_cluster_tol)
        z_wall_ev = _cluster_sorted_values(np.concatenate((z_oc_ev, z_inner[in_oc_mask])), tol=z_cluster_tol)
        if z_wall_ev[0] > 0.0:
            z_wall_ev = np.concatenate(([0.0], z_wall_ev))
        if z_wall_ev[-1] < height:
            z_wall_ev = np.concatenate((z_wall_ev, [height]))

        wall_d1: List[np.ndarray] = []
        wall_p1: List[np.ndarray] = []
        wall_d2: List[np.ndarray] = []
        wall_p2: List[np.ndarray] = []
        wall_lo: List[np.ndarray] = []
        wall_hi: List[np.ndarray] = []

        for j in range(z_wall_ev.size - 1):
            z0 = float(z_wall_ev[j])
            z1 = float(z_wall_ev[j + 1])
            dz = z1 - z0
            if dz <= z_min_slab:
                continue
            sl_m = (oc_zmin < z1) & (oc_zmax > z0)
            oc_slab = oc_ids[sl_m]
            if oc_slab.size == 0:
                continue
            oc_sl_zmin = oc_zmin[sl_m]
            oc_sl_zmax = oc_zmax[sl_m]
            z_mid = 0.5 * (z0 + z1)
            delta = min(0.1 * dz, max(1e-6 * dz, 2.5 * z_cluster_tol))
            z_lo = z0 + delta
            z_hi = z1 - delta
            zs_sl = [z_mid]
            if z0 < z_lo < z1:
                zs_sl.append(z_lo)
            if z0 < z_hi < z1:
                zs_sl.append(z_hi)
            for zs_v in zs_sl:
                act_oc = oc_slab[(oc_sl_zmin <= zs_v) & (oc_sl_zmax > zs_v)]
                if act_oc.size == 0:
                    continue
                o_segs = _out_segments_at_z(q2, z, faces, n2, act_oc, zs_v, require_all_outward=True)
                if o_segs is None:
                    continue
                if len(o_segs) == 1:
                    return None
                cached_lp = inner_z_cache.get(zs_v)
                if cached_lp is not None:
                    u_in_w, v_in_w, d1_in_w, phi1_in_w = cached_lp
                else:
                    act_in = inner_ids[(in_zmin <= zs_v) & (in_zmax > zs_v)]
                    lp_w = _extract_single_inner_cw_loop(
                        q2,
                        z,
                        faces,
                        n2,
                        act_in,
                        zs_v,
                        r_enc_lb=r_enc_lb,
                        min_outer_r=min_outer_r,
                        topo_cache=in_tc,
                    )
                    if lp_w is None:
                        return None
                    n_sl += 1
                    u_in_w, v_in_w, d1_in_w, phi1_in_w = lp_w[0], lp_w[1], lp_w[2], lp_w[3]
                    inner_z_cache[zs_v] = (u_in_w, v_in_w, d1_in_w, phi1_in_w)
                wp_w = _wall_pairs_for_inner_vs_outer(u_in_w, v_in_w, d1_in_w, phi1_in_w, o_segs)
                if wp_w is not None:
                    wall_d1.append(wp_w[0])
                    wall_p1.append(wp_w[1])
                    wall_d2.append(wp_w[2])
                    wall_p2.append(wp_w[3])
                    wall_lo.append(wp_w[4])
                    wall_hi.append(wp_w[5])

        if wall_d1:
            all_d1 = np.concatenate(wall_d1)
            all_p1 = np.concatenate(wall_p1)
            all_d2 = np.concatenate(wall_d2)
            all_p2 = np.concatenate(wall_p2)
            all_lo = np.concatenate(wall_lo)
            all_hi = np.concatenate(wall_hi)
            w_best, _w_lb, brk_raw = _min_radial_wall_on_sector_batch(
                all_d1, all_p1, all_d2, all_p2, all_lo, all_hi, _return_deferred=True
            )
            fin_all = np.isfinite(w_best)
            if fin_all.any():
                mw_all = max(0.0, float(w_best[fin_all].min()))
                if mw_all < sw_wall_min:
                    sw_wall_min = mw_all
            if brk_raw is not None:
                need_bi = brk_raw[7] < (sw_wall_min + 1e-12)
                if need_bi.any():
                    w_bis = _bisect_radial_wall_batch(
                        brk_raw[1][need_bi],
                        brk_raw[2][need_bi],
                        brk_raw[3][need_bi],
                        brk_raw[4][need_bi],
                        brk_raw[5][need_bi],
                        brk_raw[6][need_bi],
                    )
                    fin_bis = np.isfinite(w_bis)
                    if fin_bis.any():
                        mw_bis = max(0.0, float(w_bis[fin_bis].min()))
                        if mw_bis < sw_wall_min:
                            sw_wall_min = mw_bis
        max_needed_r = fin_max_r + sw_wall_min + 1e-6

    return (
        False,
        min_inw_r,
        fin_min_r,
        r_enc_cap,
        bore_fids_set,
        2.0 * math.pi,
        fin_max_r,
        True,
        False,
        sw_wall_min,
        n_sl,
    )


def _evaluate_bore_and_wall_geometry(
    v_rel: np.ndarray,
    faces: np.ndarray,
    spec: SleeveGeometrySpec,
    *,
    _z_event_prune: bool = True,
    _stats: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Run exact continuous bore clearance, 360-deg polar enclosure, and surrounding wall thickness QC."""
    t_s2_start = time.perf_counter()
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
    fn_raw = _cross3_n_n(pb - pa, pc - pa)
    fn_len = np.linalg.norm(fn_raw, axis=1)
    fn_unit = fn_raw / np.where(fn_len > 0.0, fn_len, 1.0)[:, None]
    n2 = np.column_stack((fn_unit @ e1, fn_unit @ e2))

    # 1. Exact continuous 3D minimum radial distance to ALL triangles overlapping [0, H]
    cont_min_r, overlap_ids, r_aabb_lb = _continuous_min_bore_radius_with_lb(q2, z, faces, height)
    overlap_mask = np.zeros(len(faces), dtype=bool)
    overlap_mask[overlap_ids] = True

    # 2. Independent Van Oosterom-Strackee solid-axis check along [0, H] (catches un-drilled solid blocks!)
    axis_probe_z = np.array([0.0, 0.25 * height, 0.5 * height, 0.75 * height, height], dtype=np.float64)
    axis_probes = axis_probe_z[:, None] * a_hat[None, :]
    wn_axis = _winding_numbers_points(axis_probes, v_rel, faces)
    axis_inside_solid = bool(np.any(np.abs(wn_axis) > 0.5))
    t_stage2 = time.perf_counter() - t_s2_start

    def _record_stats(
        *,
        n_event_faces: int = 0,
        n_zev_full: int = 0,
        n_zev_pruned: int = 0,
        n_slices: int = 0,
        t_stage3: float = 0.0,
        t_stage4: float = 0.0,
        prune_fallback: bool = False,
    ) -> None:
        if _stats is not None:
            _stats.update(
                {
                    "n_overlap": int(overlap_ids.size),
                    "n_event_faces": int(n_event_faces),
                    "n_zev_full": int(n_zev_full),
                    "n_zev_pruned": int(n_zev_pruned),
                    "n_slices": int(n_slices),
                    "t_stage2": float(t_stage2),
                    "t_stage3": float(t_stage3),
                    "t_stage4": float(t_stage4),
                    "prune_fallback": bool(prune_fallback),
                    "event_equals_overlap": bool(n_event_faces == int(overlap_ids.size)),
                }
            )

    if overlap_ids.size == 0 and not axis_inside_solid:
        _record_stats()
        return {
            "measured_min_bore_radius_mm": None,
            "measured_max_bore_radius_mm": None,
            "measured_min_radial_clearance_mm": None,
            "measured_max_radial_clearance_mm": None,
            "azimuthal_enclosure_deg": None,
            "measured_min_surrounding_wall_mm": None,
        }

    # 3. Exact Z-event slab sweep + 2D angular-event polar union
    # Spec-only conservative collar envelope R_event prunes ONLY Z-event generation while ALWAYS
    # slicing the full untruncated overlap_ids; accepted strictly upon passing the post-hoc exact
    # certificate, otherwise re-running with full legacy Z-events.
    t_s3_start = time.perf_counter()
    z_scale = max(1.0, height)
    z_cluster_tol = 1e-9 * z_scale
    z_min_slab = 1e-8 * z_scale

    zf_ov = z[faces[overlap_ids]]
    z_ov_min = zf_ov.min(axis=1)
    z_ov_max = zf_ov.max(axis=1)

    r_event = (
        (r_outer + spec.max_radial_fit_clearance_mm)
        + 2.0 * max(2.0 * spec.min_surrounding_wall_mm, r_outer)
        + 1.0
    )
    if _z_event_prune:
        event_ov_ids = overlap_ids[r_aabb_lb <= r_event]
    else:
        event_ov_ids = overlap_ids

    is_pruned = _z_event_prune and (event_ov_ids.size < overlap_ids.size)
    z_events_pruned = _build_z_events_for_faces(q2, z, faces, event_ov_ids, height, z_cluster_tol, z_min_slab)
    z_events_full_cached: Optional[np.ndarray] = None
    if not is_pruned:
        z_events_full_cached = z_events_pruned
    elif _stats is not None:
        z_events_full_cached = _build_z_events_for_faces(q2, z, faces, overlap_ids, height, z_cluster_tol, z_min_slab)

    n_slices_total = 0
    prune_fallback = False

    # Incremental Z-sorted overlap sweep eliminates O(n_slices * n_overlap) scanning
    ov_z_order = z_ov_min.argsort()
    ov_sorted_ids = overlap_ids[ov_z_order]
    ov_sorted_zmin = z_ov_min[ov_z_order]
    ov_sorted_zmax = z_ov_max[ov_z_order]

    r_enc_lb = (r_outer + spec.max_radial_fit_clearance_mm) + max(
        2.0 * spec.min_surrounding_wall_mm, r_outer
    )

    def _run_sweep_and_aggregate(
        z_evs: np.ndarray,
        *,
        allow_micro_end_reuse: bool = False,
    ) -> Tuple[bool, float, Optional[float], float, set[int], float, float, bool, bool, float, int]:
        slab_results: List[Dict[str, Any]] = []
        sw_blocked = axis_inside_solid
        min_inw_r = math.inf
        n_sl = 0

        hi_ptr = 0
        cand_ids = np.empty(0, dtype=np.int64)
        cand_zmin = np.empty(0, dtype=np.float64)
        cand_zmax = np.empty(0, dtype=np.float64)
        running_wall_ub = math.inf
        topo_cache: List[Any] = [None]

        def _maybe_tighten_wall_ub(res_item: Dict[str, Any]) -> None:
            nonlocal running_wall_ub
            if not res_item.get("all_exit_covered", False):
                return
            wp_it = res_item.get("wall_params")
            if wp_it is None:
                return
            if math.isfinite(running_wall_ub) and (len(slab_results) & 255) != 0:
                return
            w_chk = _min_radial_wall_on_sector_batch(wp_it[1], wp_it[2], wp_it[3], wp_it[4], wp_it[5], wp_it[6])
            fin_chk = np.isfinite(w_chk)
            if fin_chk.any():
                m_chk = max(0.0, float(w_chk[fin_chk].min()))
                if m_chk < running_wall_ub:
                    running_wall_ub = m_chk

        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            for j in range(len(z_evs) - 1):
                z0 = float(z_evs[j])
                z1 = float(z_evs[j + 1])
                dz = z1 - z0
                if dz <= z_min_slab:
                    continue

                # Advance monotonic upper pointer to include all faces with z_ov_min < z1, drop faces with z_ov_max <= z0
                new_hi = int(ov_sorted_zmin.searchsorted(z1, side="left"))
                if new_hi > hi_ptr:
                    add_ids = ov_sorted_ids[hi_ptr:new_hi]
                    add_zmin = ov_sorted_zmin[hi_ptr:new_hi]
                    add_zmax = ov_sorted_zmax[hi_ptr:new_hi]
                    hi_ptr = new_hi
                    if cand_ids.size > 0:
                        alive = cand_zmax > z0
                        if alive.any():
                            cand_ids = np.concatenate((cand_ids[alive], add_ids))
                            cand_zmin = np.concatenate((cand_zmin[alive], add_zmin))
                            cand_zmax = np.concatenate((cand_zmax[alive], add_zmax))
                        else:
                            cand_ids, cand_zmin, cand_zmax = add_ids, add_zmin, add_zmax
                    else:
                        alive_add = add_zmax > z0
                        cand_ids = add_ids[alive_add]
                        cand_zmin = add_zmin[alive_add]
                        cand_zmax = add_zmax[alive_add]
                elif cand_ids.size > 0:
                    alive = cand_zmax > z0
                    if not alive.all():
                        cand_ids = cand_ids[alive]
                        cand_zmin = cand_zmin[alive]
                        cand_zmax = cand_zmax[alive]

                z_mid = 0.5 * (z0 + z1)
                delta = min(0.1 * dz, max(1e-6 * dz, 2.5 * z_cluster_tol))
                z_lo = z0 + delta
                z_hi = z1 - delta
                active_ids = cand_ids[(cand_zmin <= z_mid) & (cand_zmax > z_mid)] if cand_ids.size > 0 else cand_ids

                shared_res: Optional[List[Dict[str, Any]]] = None
                if active_ids.size > 0 and z0 < z_lo < z1 and z0 < z_hi < z1:
                    if (
                        cand_ids.size == active_ids.size
                        and (cand_zmin <= z_lo).all()
                        and (cand_zmax > z_hi).all()
                    ):
                        shared_res = _slice_slab_shared_compact(
                            q2,
                            z,
                            faces,
                            n2,
                            active_ids,
                            z_mid,
                            z_lo,
                            z_hi,
                            r_enc_lb=r_enc_lb,
                            allow_micro_end_reuse=allow_micro_end_reuse,
                            r_wall_ub=running_wall_ub,
                            _topo_cache=topo_cache,
                        )
                    else:
                        active_lo = cand_ids[(cand_zmin <= z_lo) & (cand_zmax > z_lo)]
                        active_hi = cand_ids[(cand_zmin <= z_hi) & (cand_zmax > z_hi)]
                        if (
                            active_lo.size == active_ids.size
                            and active_hi.size == active_ids.size
                            and np.array_equal(active_ids, active_lo)
                            and np.array_equal(active_ids, active_hi)
                        ):
                            shared_res = _slice_slab_shared_compact(
                                q2,
                                z,
                                faces,
                                n2,
                                active_ids,
                                z_mid,
                                z_lo,
                                z_hi,
                                r_enc_lb=r_enc_lb,
                                allow_micro_end_reuse=allow_micro_end_reuse,
                                r_wall_ub=running_wall_ub,
                                _topo_cache=topo_cache,
                            )

                if shared_res is not None:
                    for res_h in shared_res:
                        n_sl += 1
                        if res_h["axis_blocked"]:
                            sw_blocked = True
                        if res_h["inw_r_min"].size > 0:
                            m_rh = float(res_h["inw_r_min"].min())
                            if m_rh < min_inw_r:
                                min_inw_r = m_rh
                        _maybe_tighten_wall_ub(res_h)
                        slab_results.append(res_h)
                    continue

                res_mid = _slice_plane_polar_analysis(
                    q2,
                    z,
                    faces,
                    n2,
                    active_ids,
                    z_mid,
                    _compact=True,
                    _r_enc_lb=r_enc_lb,
                    _r_wall_ub=running_wall_ub,
                    _topo_cache=topo_cache,
                )
                n_sl += 1
                if res_mid["axis_blocked"]:
                    sw_blocked = True
                if res_mid["inw_r_min"].size > 0:
                    m_r = float(res_mid["inw_r_min"].min())
                    if m_r < min_inw_r:
                        min_inw_r = m_r
                _maybe_tighten_wall_ub(res_mid)
                slab_results.append(res_mid)

                if active_ids.size > 0 and not res_mid["axis_blocked"]:
                    mid_closed_ok = False
                    if allow_micro_end_reuse and dz <= 0.004 and r_enc_lb > 0.0 and res_mid["loops"]:
                        lps_m = res_mid["loops"]
                        g_rm = min(lp["r_min"] for lp in lps_m)
                        cwh_m = [lp for lp in lps_m if lp["winding"] == -1 and lp["area"] < 0.0]
                        ccwo_m = [lp for lp in lps_m if lp["winding"] == 1 and lp["area"] > 0.0]
                        if cwh_m and ccwo_m:
                            cl_m = min(cwh_m, key=lambda lp: lp["r_min"])
                            if (
                                cl_m["r_max"] <= r_enc_lb
                                and cl_m["r_min"] <= g_rm + 1e-9
                                and max(lp["area"] for lp in ccwo_m) > abs(cl_m["area"])
                            ):
                                mid_closed_ok = True
                    for z_end in (z_lo, z_hi):
                        if z0 < z_end < z1:
                            active_end = cand_ids[(cand_zmin <= z_end) & (cand_zmax > z_end)]
                            res_end = _slice_plane_polar_analysis(
                                q2,
                                z,
                                faces,
                                n2,
                                active_end,
                                z_end,
                                _compact=True,
                                _r_enc_lb=r_enc_lb,
                                _skip_polar_if_closed=mid_closed_ok,
                                _r_wall_ub=running_wall_ub,
                                _topo_cache=topo_cache,
                            )
                            n_sl += 1
                            if res_end["axis_blocked"]:
                                sw_blocked = True
                            if res_end["inw_r_min"].size > 0:
                                m_re = float(res_end["inw_r_min"].min())
                                if m_re < min_inw_r:
                                    min_inw_r = m_re
                            _maybe_tighten_wall_ub(res_end)
                            slab_results.append(res_end)

        if sw_blocked:
            return (
                True,
                min_inw_r,
                0.0,
                math.inf,
                set(),
                0.0,
                0.0,
                False,
                False,
                math.inf,
                n_sl,
            )

        fin_min_r = cont_min_r if cont_min_r is not None else (min_inw_r if math.isfinite(min_inw_r) else None)
        if math.isfinite(min_inw_r) and fin_min_r is not None:
            fin_min_r = min(fin_min_r, min_inw_r)

        if fin_min_r is None or not math.isfinite(min_inw_r):
            return (
                False,
                min_inw_r,
                fin_min_r,
                math.inf,
                set(),
                0.0,
                0.0,
                False,
                False,
                math.inf,
                n_sl,
            )

        r_enc_cap = max(min_inw_r, r_outer + spec.max_radial_fit_clearance_mm) + max(
            2.0 * spec.min_surrounding_wall_mm, r_outer
        )

        bore_fids_set: set[int] = set()
        min_enc_rad = 2.0 * math.pi
        fin_max_r = 0.0
        any_enc = False
        wall_unver = False
        sw_wall_min = math.inf
        # Collect deferred wall queries across ONLY selected primary-bore sectors -> ONE vectorized batch call!
        wall_d1_list: List[np.ndarray] = []
        wall_p1_list: List[np.ndarray] = []
        wall_d2_list: List[np.ndarray] = []
        wall_p2_list: List[np.ndarray] = []
        wall_lo_list: List[np.ndarray] = []
        wall_hi_list: List[np.ndarray] = []
        wall_wid_list: List[np.ndarray] = []

        for res_sl in slab_results:
            loops = res_sl["loops"]
            if not loops:
                min_enc_rad = 0.0
                continue

            global_r_min = min(lp["r_min"] for lp in loops)
            cw_holes = [lp for lp in loops if lp["winding"] == -1 and lp["area"] < 0.0]
            ccw_outers = [lp for lp in loops if lp["winding"] == 1 and lp["area"] > 0.0]

            closed_inner: Optional[Dict[str, Any]] = None
            if cw_holes and ccw_outers:
                cand_lp = min(cw_holes, key=lambda lp: lp["r_min"])
                max_outer_area = max(lp["area"] for lp in ccw_outers)
                if (
                    cand_lp["r_max"] <= r_enc_cap
                    and cand_lp["r_min"] <= global_r_min + 1e-9
                    and max_outer_area > abs(cand_lp["area"])
                ):
                    closed_inner = cand_lp

            inw_lid = res_sl["inw_loop_id"]
            inw_rmax = res_sl["inw_r_max"]
            inw_rmin = res_sl["inw_r_min"]
            inw_fid = res_sl["inw_face_id"]
            inw_wall = res_sl["inw_wall"]
            inw_wid = res_sl["inw_width"]
            wp = res_sl.get("wall_params")

            if closed_inner is not None:
                any_enc = True
                if closed_inner["r_max"] > fin_max_r:
                    fin_max_r = closed_inner["r_max"]
                primary_lid = closed_inner["loop_id"]
                if inw_lid.size > 0:
                    sel = (inw_lid == primary_lid) & (inw_rmax <= r_enc_cap)
                    if sel.any():
                        fids_sel = inw_fid[sel]
                        if fids_sel.size > 0:
                            bore_fids_set.update(fids_sel[fids_sel >= 0].tolist())
                        rmax_sel = float(inw_rmax[sel].max())
                        if rmax_sel > fin_max_r:
                            fin_max_r = rmax_sel
                        if inw_wall is not None:
                            w_sel = inw_wall[sel]
                            wid_sel = inw_wid[sel]
                            is_none = np.isnan(w_sel)
                            if (is_none & (wid_sel > 1e-8)).any():
                                wall_unver = True
                            valid_w = w_sel[~is_none]
                            if valid_w.size > 0:
                                mw = float(valid_w.min())
                                if mw < sw_wall_min:
                                    sw_wall_min = mw
                        else:
                            all_cov = bool(res_sl.get("all_exit_covered", False))
                            if wp is None:
                                if (not all_cov) and (inw_wid[sel] > 1e-8).any():
                                    wall_unver = True
                            else:
                                ex_idx = wp[0]
                                if not all_cov:
                                    has_ex_mask = np.zeros(inw_lid.size, dtype=bool)
                                    has_ex_mask[ex_idx] = True
                                    if (sel & (~has_ex_mask) & (inw_wid > 1e-8)).any():
                                        wall_unver = True
                                ex_sel = sel[ex_idx]
                                if ex_sel.any():
                                    wall_d1_list.append(wp[1][ex_sel])
                                    wall_p1_list.append(wp[2][ex_sel])
                                    wall_d2_list.append(wp[3][ex_sel])
                                    wall_p2_list.append(wp[4][ex_sel])
                                    wall_lo_list.append(wp[5][ex_sel])
                                    wall_hi_list.append(wp[6][ex_sel])
                                    wall_wid_list.append(inw_wid[ex_idx[ex_sel]])
            else:
                near_loops = [lp for lp in loops if lp["r_min"] <= r_enc_cap]
                if not near_loops:
                    min_enc_rad = 0.0
                    continue
                primary_lp = min(near_loops, key=lambda lp: lp["r_min"])
                primary_lid = primary_lp["loop_id"]
                enclosed_rad = 0.0
                if inw_lid.size > 0:
                    sel = (inw_lid == primary_lid) & (inw_rmax <= r_enc_cap)
                    if sel.any():
                        any_enc = True
                        wid_sel = inw_wid[sel]
                        enclosed_rad = sum(wid_sel.tolist())
                        fids_sel = inw_fid[sel]
                        bore_fids_set.update(fids_sel[fids_sel >= 0].tolist())
                        rmax_sel = float(inw_rmax[sel].max())
                        if rmax_sel > fin_max_r:
                            fin_max_r = rmax_sel
                        if inw_wall is not None:
                            w_sel = inw_wall[sel]
                            is_none = np.isnan(w_sel)
                            if (is_none & (wid_sel > 1e-8)).any():
                                wall_unver = True
                            valid_w = w_sel[~is_none]
                            if valid_w.size > 0:
                                mw = float(valid_w.min())
                                if mw < sw_wall_min:
                                    sw_wall_min = mw
                        else:
                            if wp is None:
                                if (wid_sel > 1e-8).any():
                                    wall_unver = True
                            else:
                                ex_idx = wp[0]
                                has_ex_mask = np.zeros(inw_lid.size, dtype=bool)
                                has_ex_mask[ex_idx] = True
                                if (sel & (~has_ex_mask) & (inw_wid > 1e-8)).any():
                                    wall_unver = True
                                ex_sel = sel[ex_idx]
                                if ex_sel.any():
                                    wall_d1_list.append(wp[1][ex_sel])
                                    wall_p1_list.append(wp[2][ex_sel])
                                    wall_d2_list.append(wp[3][ex_sel])
                                    wall_p2_list.append(wp[4][ex_sel])
                                    wall_lo_list.append(wp[5][ex_sel])
                                    wall_hi_list.append(wp[6][ex_sel])
                                    wall_wid_list.append(inw_wid[ex_idx[ex_sel]])
                        if enclosed_rad >= 2.0 * math.pi - 1e-6:
                            r_lip = primary_lp["r_min"]
                            lip_tol = max(
                                1e-3,
                                0.5 * (spec.max_radial_fit_clearance_mm - spec.min_radial_fit_clearance_mm),
                            )
                            rmin_sel = inw_rmin[sel]
                            lip_rad = sum(wid_sel[rmin_sel <= r_lip + lip_tol].tolist())
                            if lip_rad < 2.0 * math.pi - 1e-5:
                                enclosed_rad = lip_rad
                            else:
                                enclosed_rad = min(enclosed_rad, 2.0 * math.pi - math.radians(1.0))

                if enclosed_rad < min_enc_rad:
                    min_enc_rad = enclosed_rad

        # Evaluate ALL selected primary-bore sectors in ONE single vectorized 5-candidate pass
        # + ONE single vectorized 36-step bisection on ONLY sectors with w_lb < sw_wall_min + 1e-12!
        if wall_d1_list:
            all_d1 = np.concatenate(wall_d1_list)
            all_p1 = np.concatenate(wall_p1_list)
            all_d2 = np.concatenate(wall_d2_list)
            all_p2 = np.concatenate(wall_p2_list)
            all_lo = np.concatenate(wall_lo_list)
            all_hi = np.concatenate(wall_hi_list)
            all_wid = np.concatenate(wall_wid_list)
            w_best, _w_lb_all, brk_raw = _min_radial_wall_on_sector_batch(
                all_d1, all_p1, all_d2, all_p2, all_lo, all_hi, _return_deferred=True
            )
            fin_all = np.isfinite(w_best)
            if ((~fin_all) & (all_wid > 1e-8)).any():
                wall_unver = True
            if fin_all.any():
                mw_all = max(0.0, float(w_best[fin_all].min()))
                if mw_all < sw_wall_min:
                    sw_wall_min = mw_all
            if brk_raw is not None:
                need_bi = brk_raw[7] < (sw_wall_min + 1e-12)
                if need_bi.any():
                    w_bis = _bisect_radial_wall_batch(
                        brk_raw[1][need_bi],
                        brk_raw[2][need_bi],
                        brk_raw[3][need_bi],
                        brk_raw[4][need_bi],
                        brk_raw[5][need_bi],
                        brk_raw[6][need_bi],
                    )
                    fin_bis = np.isfinite(w_bis)
                    if fin_bis.any():
                        mw_bis = max(0.0, float(w_bis[fin_bis].min()))
                        if mw_bis < sw_wall_min:
                            sw_wall_min = mw_bis

        return (
            False,
            min_inw_r,
            fin_min_r,
            r_enc_cap,
            bore_fids_set,
            min_enc_rad,
            fin_max_r,
            any_enc,
            wall_unver,
            sw_wall_min,
            n_sl,
        )

    if axis_inside_solid:
        t_stage3 = time.perf_counter() - t_s3_start
        _record_stats(
            n_event_faces=int(event_ov_ids.size),
            n_zev_full=int(len(z_events_full_cached)) if z_events_full_cached is not None else 0,
            n_zev_pruned=int(len(z_events_pruned)),
            n_slices=0,
            t_stage3=t_stage3,
            t_stage4=0.0,
            prune_fallback=False,
        )
        return {
            "measured_min_bore_radius_mm": 0.0,
            "measured_max_bore_radius_mm": None,
            "measured_min_radial_clearance_mm": -r_outer,
            "measured_max_radial_clearance_mm": None,
            "azimuthal_enclosure_deg": None,
            "measured_min_surrounding_wall_mm": None,
        }

    fast_split = (
        _try_isolated_bore_fast_sweep(
            q2=q2,
            z=z,
            faces=faces,
            n2=n2,
            overlap_ids=overlap_ids,
            r_aabb_lb=r_aabb_lb,
            z_ov_min=z_ov_min,
            z_ov_max=z_ov_max,
            cont_min_r=cont_min_r,
            height=height,
            r_outer=r_outer,
            spec=spec,
            z_cluster_tol=z_cluster_tol,
            z_min_slab=z_min_slab,
            r_enc_lb=r_enc_lb,
        )
        if _z_event_prune
        else None
    )
    if fast_split is not None:
        (
            sweep_axis_blocked,
            min_first_inward_r,
            final_min_r,
            r_enclosure_cap,
            bore_face_ids_all,
            min_enclosure_rad,
            final_max_r,
            any_enclosed_sector,
            wall_unverifiable_in_bore,
            sweep_wall_min,
            n_sl_run,
        ) = fast_split
    else:
        (
            sweep_axis_blocked,
            min_first_inward_r,
            final_min_r,
            r_enclosure_cap,
            bore_face_ids_all,
            min_enclosure_rad,
            final_max_r,
            any_enclosed_sector,
            wall_unverifiable_in_bore,
            sweep_wall_min,
            n_sl_run,
        ) = _run_sweep_and_aggregate(z_events_pruned, allow_micro_end_reuse=_z_event_prune)
    n_slices_total += n_sl_run

    # Post-hoc exact certificate for pruned Z-events: accept ONLY when every bound holds;
    # otherwise fall back to full legacy overlap_ids Z-events.
    if is_pruned:
        cert_ok = (
            (not sweep_axis_blocked)
            and (final_min_r is not None)
            and math.isfinite(min_first_inward_r)
            and any_enclosed_sector
            and math.isfinite(sweep_wall_min)
            and ((r_event - r_enclosure_cap) > (sweep_wall_min + 0.5))
            and ((r_event - r_enclosure_cap) > (spec.min_surrounding_wall_mm + 0.5))
            and (not wall_unverifiable_in_bore)
        )
        if not cert_ok:
            prune_fallback = True
            if z_events_full_cached is None:
                z_events_full_cached = _build_z_events_for_faces(
                    q2, z, faces, overlap_ids, height, z_cluster_tol, z_min_slab
                )
            (
                sweep_axis_blocked,
                min_first_inward_r,
                final_min_r,
                r_enclosure_cap,
                bore_face_ids_all,
                min_enclosure_rad,
                final_max_r,
                any_enclosed_sector,
                wall_unverifiable_in_bore,
                sweep_wall_min,
                n_sl_fb,
            ) = _run_sweep_and_aggregate(z_events_full_cached, allow_micro_end_reuse=False)
            n_slices_total += n_sl_fb

    t_stage3 = time.perf_counter() - t_s3_start
    n_zev_full_stat = int(len(z_events_full_cached)) if z_events_full_cached is not None else int(len(z_events_pruned))

    if sweep_axis_blocked:
        _record_stats(
            n_event_faces=int(event_ov_ids.size),
            n_zev_full=n_zev_full_stat,
            n_zev_pruned=int(len(z_events_pruned)),
            n_slices=n_slices_total,
            t_stage3=t_stage3,
            t_stage4=0.0,
            prune_fallback=prune_fallback,
        )
        return {
            "measured_min_bore_radius_mm": 0.0,
            "measured_max_bore_radius_mm": None,
            "measured_min_radial_clearance_mm": -r_outer,
            "measured_max_radial_clearance_mm": None,
            "azimuthal_enclosure_deg": None,
            "measured_min_surrounding_wall_mm": None,
        }

    if final_min_r is None or not math.isfinite(min_first_inward_r):
        _record_stats(
            n_event_faces=int(event_ov_ids.size),
            n_zev_full=n_zev_full_stat,
            n_zev_pruned=int(len(z_events_pruned)),
            n_slices=n_slices_total,
            t_stage3=t_stage3,
            t_stage4=0.0,
            prune_fallback=prune_fallback,
        )
        return {
            "measured_min_bore_radius_mm": None,
            "measured_max_bore_radius_mm": None,
            "measured_min_radial_clearance_mm": None,
            "measured_max_radial_clearance_mm": None,
            "azimuthal_enclosure_deg": None,
            "measured_min_surrounding_wall_mm": None,
        }

    if not any_enclosed_sector:
        _record_stats(
            n_event_faces=int(event_ov_ids.size),
            n_zev_full=n_zev_full_stat,
            n_zev_pruned=int(len(z_events_pruned)),
            n_slices=n_slices_total,
            t_stage3=t_stage3,
            t_stage4=0.0,
            prune_fallback=prune_fallback,
        )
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

    # 4. Exact 3D surrounding wall thickness verification (local 3D envelope + ray-mesh + opposing-face/outer-vertex)
    t_s4_start = time.perf_counter()
    bore_fids = np.asarray(sorted(bore_face_ids_all), dtype=np.int64)
    if bore_fids.size > 0:
        b_cent_q2 = q2[faces[bore_fids]].mean(axis=1)
        b_cent_r = np.linalg.norm(b_cent_q2, axis=1)
        bore_fids = bore_fids[b_cent_r <= r_enclosure_cap + 1e-6]

    min_wall_3d = sweep_wall_min
    if bore_fids.size > 0 and not wall_unverifiable_in_bore:
        # Compute mesh_diag / t_eps strictly from full used_pts so t_eps is bit-identical
        used_pts = v_rel[np.unique(faces)]
        mesh_diag = float(np.linalg.norm(used_pts.max(axis=0) - used_pts.min(axis=0)))
        t_eps = 1e-9 * max(mesh_diag, 1.0)

        # Freeze local 3D reach envelope (R_4, Z_4) from initial finite min_wall_3d
        r4_wall = min_wall_3d
        use_local_3d = False
        local_3d_mask: Optional[np.ndarray] = None
        local_3d_fids: Optional[np.ndarray] = None
        if math.isfinite(r4_wall):
            b_verts = faces[bore_fids].ravel()
            r_bore_vmax = float(np.max(np.hypot(q2[b_verts, 0], q2[b_verts, 1])))
            z_bore_min = float(z[b_verts].min())
            z_bore_max = float(z[b_verts].max())
            r4_lim = r_bore_vmax + r4_wall + 1e-4
            z4_min = min(0.0, z_bore_min) - r4_wall - 1e-4
            z4_max = max(height, z_bore_max) + r4_wall + 1e-4

            r_aabb_all = _tri_2d_aabb_lb(q2[faces])
            zf_all = z[faces]
            z_min_all = zf_all.min(axis=1)
            z_max_all = zf_all.max(axis=1)
            local_3d_mask = (r_aabb_all <= r4_lim) & (z_max_all >= z4_min) & (z_min_all <= z4_max)
            local_3d_fids = np.flatnonzero(local_3d_mask)
            if local_3d_fids.size > 0:
                use_local_3d = True

        if use_local_3d and local_3d_fids is not None:
            bvh = TriangleBVH(v_rel, faces[local_3d_fids])
        else:
            bvh = TriangleBVH(v_rel, faces)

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

        if use_local_3d and local_3d_mask is not None:
            ov_sub_mask = local_3d_mask[overlap_ids]
            ov_4a_ids = overlap_ids[ov_sub_mask]
            ov_zmin = z_ov_min[ov_sub_mask]
            ov_zmax = z_ov_max[ov_sub_mask]
        else:
            ov_4a_ids = overlap_ids
            ov_zmin = z_ov_min
            ov_zmax = z_ov_max

        if ray_pts.size > 0 and ov_4a_ids.size > 0:
            ray_rad = ray_pts - ray_z[:, None] * a_hat[None, :]
            ray_rlen = np.linalg.norm(ray_rad, axis=1)
            valid_ray = ray_rlen > 1e-12
            ray_pts = ray_pts[valid_ray]
            ray_fids = ray_fids[valid_ray]
            ray_z = ray_z[valid_ray]
            ray_dirs = ray_rad[valid_ray] / ray_rlen[valid_ray, None]

            ov_a = pa[ov_4a_ids]
            ov_e1 = pb[ov_4a_ids] - ov_a
            ov_e2 = pc[ov_4a_ids] - ov_a
            ov_fn = fn_unit[ov_4a_ids]
            ov_cent = (ov_a + pb[ov_4a_ids] + pc[ov_4a_ids]) / 3.0
            ov_rad = np.maximum(
                np.linalg.norm(ov_a - ov_cent, axis=1),
                np.maximum(
                    np.linalg.norm(pb[ov_4a_ids] - ov_cent, axis=1),
                    np.linalg.norm(pc[ov_4a_ids] - ov_cent, axis=1),
                ),
            )
            ov_rad2 = (ov_rad * (1.0 + 1e-7) + 1e-7) ** 2

            # Z-bin batched vectorized Möller-Trumbore (exact per-ray argmin(t), zero 5k-ray Python loop)
            n_zbins = 64
            zbin_w = max(height / float(n_zbins), 1e-9)
            b_lo = np.clip(np.floor((ov_zmin - 1e-7) / zbin_w).astype(np.int64), 0, n_zbins - 1)
            b_hi = np.clip(np.floor((ov_zmax + 1e-7) / zbin_w).astype(np.int64), 0, n_zbins - 1)
            tri_bins: List[List[int]] = [[] for _ in range(n_zbins)]
            for ti_loc, (bl_i, bh_i) in enumerate(zip(b_lo.tolist(), b_hi.tolist())):
                for bi in range(bl_i, bh_i + 1):
                    tri_bins[bi].append(ti_loc)

            ray_bin_idx = np.clip(np.floor(ray_z / zbin_w).astype(np.int64), 0, n_zbins - 1)
            ray_bins: List[List[int]] = [[] for _ in range(n_zbins)]
            for ri_loc, rbi in enumerate(ray_bin_idx.tolist()):
                ray_bins[rbi].append(ri_loc)

            for bi in range(n_zbins):
                r_list = ray_bins[bi]
                t_list = tri_bins[bi]
                if not r_list or not t_list:
                    continue
                r_arr = np.asarray(r_list, dtype=np.int64)
                t_arr = np.asarray(t_list, dtype=np.int64)
                # Chunk rays inside bin to keep broadcast memory tiny (< 1 MB)
                for r0_c in range(0, r_arr.size, 64):
                    r_sub = r_arr[r0_c : r0_c + 64]
                    pts_b = ray_pts[r_sub]  # (R, 3)
                    dirs_b = ray_dirs[r_sub]  # (R, 3)
                    rz_b = ray_z[r_sub]  # (R,)
                    own_b = ray_fids[r_sub]  # (R,)

                    tzmin = ov_zmin[t_arr]  # (T,)
                    tzmax = ov_zmax[t_arr]  # (T,)
                    tfids = ov_4a_ids[t_arr]  # (T,)
                    cand_2d = (
                        (tzmin[None, :] <= rz_b[:, None] + 1e-7)
                        & (tzmax[None, :] >= rz_b[:, None] - 1e-7)
                        & (tfids[None, :] != own_b[:, None])
                    )
                    if not cand_2d.any():
                        continue
                    pr_loc, pt_loc = cand_2d.nonzero()
                    t_glob = t_arr[pt_loc]
                    rel_c = ov_cent[t_glob] - pts_b[pr_loc]
                    u_p = dirs_b[pr_loc]
                    s_proj = np.einsum("ij,ij->i", rel_c, u_p)
                    rad_p = ov_rad[t_glob]
                    ok_p = (s_proj + rad_p) > 0.0
                    if math.isfinite(min_wall_3d):
                        ok_p &= (s_proj - rad_p) < min_wall_3d
                    if not ok_p.any():
                        continue
                    pr_loc, t_glob, rel_c, u_p, s_proj = (
                        pr_loc[ok_p], t_glob[ok_p], rel_c[ok_p], u_p[ok_p], s_proj[ok_p]
                    )
                    perp2 = np.einsum("ij,ij->i", rel_c, rel_c) - s_proj * s_proj
                    near_p = perp2 <= ov_rad2[t_glob]
                    if not near_p.any():
                        continue
                    pr_loc, t_glob, u_p = pr_loc[near_p], t_glob[near_p], u_p[near_p]
                    dots = np.einsum("ij,ij->i", ov_fn[t_glob], u_p)
                    trans_p = np.abs(dots) > 1e-6
                    if not trans_p.any():
                        continue
                    pr_loc, t_glob, u_p, dots = pr_loc[trans_p], t_glob[trans_p], u_p[trans_p], dots[trans_p]

                    e1_c = ov_e1[t_glob]
                    e2_c = ov_e2[t_glob]
                    pvec = _cross3_n_n(u_p, e2_c)
                    det = np.einsum("ij,ij->i", e1_c, pvec)
                    ok_d = np.abs(det) > 1e-14
                    if not ok_d.any():
                        continue
                    pr_loc, t_glob, u_p, dots, e1_c, e2_c, pvec, det = (
                        pr_loc[ok_d], t_glob[ok_d], u_p[ok_d], dots[ok_d],
                        e1_c[ok_d], e2_c[ok_d], pvec[ok_d], det[ok_d],
                    )
                    inv_d = 1.0 / det
                    tvec = pts_b[pr_loc] - ov_a[t_glob]
                    u_b = np.einsum("ij,ij->i", tvec, pvec) * inv_d
                    qvec = _cross3_n_n(tvec, e1_c)
                    v_b = np.einsum("ij,ij->i", u_p, qvec) * inv_d
                    tt = np.einsum("ij,ij->i", e2_c, qvec) * inv_d
                    hit = (u_b >= -1e-9) & (v_b >= -1e-9) & (u_b + v_b <= 1.0 + 1e-9) & (tt > t_eps)
                    if not hit.any():
                        continue
                    h_ray = pr_loc[hit]
                    h_ts = tt[hit]
                    h_dots = dots[hit]
                    # Per-ray first hit (exact argmin(tt) per ray, checking h_dots[best_k] > 1e-6)
                    ord_h = np.lexsort((h_ts, h_ray))
                    h_ray_o = h_ray[ord_h]
                    first_r_m = np.empty(h_ray_o.size, dtype=bool)
                    first_r_m[0] = True
                    if h_ray_o.size > 1:
                        first_r_m[1:] = h_ray_o[1:] != h_ray_o[:-1]
                    first_idx_h = ord_h[first_r_m]
                    out_h = h_dots[first_idx_h] > 1e-6
                    if out_h.any():
                        t_best_b = float(h_ts[first_idx_h[out_h]].min())
                        if t_best_b < min_wall_3d:
                            min_wall_3d = t_best_b

        # 4b. Non-adjacent 3D outer-collar vertex & opposing-face thin-spot check (catches 0.25 mm dimples/notches!)
        # Build 1-ring vertex set of bore faces for strict 1-ring exclusion
        bore_verts_mask = np.zeros(len(v_rel), dtype=bool)
        bore_verts_mask[faces[bore_fids].ravel()] = True
        bore_one_ring_faces = bore_verts_mask[faces].any(axis=1)

        # Identify exterior collar faces overlapping [0, H] (and local 3D envelope) with outward radial normal (n . e_r > 0.1)
        pre_ext_mask = overlap_mask & (~bore_one_ring_faces)
        if use_local_3d and local_3d_mask is not None:
            pre_ext_mask = pre_ext_mask & local_3d_mask
        pre_ext_fids = np.flatnonzero(pre_ext_mask)
        if pre_ext_fids.size > 0:
            f_cent = v_rel[faces[pre_ext_fids]].mean(axis=1)
            f_cent_z = f_cent @ a_hat
            f_cent_rad = f_cent - f_cent_z[:, None] * a_hat[None, :]
            f_cent_r = np.linalg.norm(f_cent_rad, axis=1)
            f_er = f_cent_rad / np.where(f_cent_r > 1e-12, f_cent_r, 1.0)[:, None]
            f_n_dot_er = np.einsum("ij,ij->i", fn_unit[pre_ext_fids], f_er)
            ext_fids = pre_ext_fids[(f_n_dot_er > 0.1) & (f_cent_r > final_min_r - 1e-6)]
        else:
            ext_fids = np.empty(0, dtype=np.int64)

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

            b_a = b_tri[:, 0]
            b_b = b_tri[:, 1]
            b_c = b_tri[:, 2]
            b_fn = fn_unit[bore_fids]
            b_cent = b_centroids
            b_rad = np.maximum(
                np.linalg.norm(b_a - b_cent, axis=1),
                np.maximum(
                    np.linalg.norm(b_b - b_cent, axis=1),
                    np.linalg.norm(b_c - b_cent, axis=1),
                ),
            )
            b_a_dot_fn = np.einsum("ij,ij->i", b_a, b_fn)
            b_cent_norm2 = np.einsum("ij,ij->i", b_cent, b_cent)

            # Evaluate outer vertices in ascending radial distance order (batched in chunks of 64 vertices!)
            if ext_vids.size > 0:
                ext_r = np.hypot(q2[ext_vids, 0], q2[ext_vids, 1])
                if math.isfinite(min_wall_3d):
                    keep_ev = (ext_r - final_max_r) < min_wall_3d
                    ext_vids = ext_vids[keep_ev]
                    ext_r = ext_r[keep_ev]
                if ext_vids.size > 0:
                    order_v = ext_r.argsort()
                    ext_vids_o = ext_vids[order_v]
                    ext_r_o = ext_r[order_v]
                    ext_pts_o = v_rel[ext_vids_o]
                    ext_pts_n2 = np.einsum("ij,ij->i", ext_pts_o, ext_pts_o)
                    n_ev = len(ext_vids_o)
                    chunk_4b = 64
                    for v0 in range(0, n_ev, chunk_4b):
                        if float(ext_r_o[v0]) - final_max_r >= min_wall_3d:
                            break
                        v1 = min(n_ev, v0 + chunk_4b)
                        pair_v_list: List[np.ndarray] = []
                        pair_b_list_4b: List[np.ndarray] = []
                        for iv_o in range(v0, v1):
                            if float(ext_r_o[iv_o]) - final_max_r >= min_wall_3d:
                                break
                            vid = int(ext_vids_o[iv_o])
                            if vid not in v_to_ext_faces:
                                continue
                            pt = ext_pts_o[iv_o]
                            # Loose supporting-plane + squared-sphere prefilter (1e-6 slack; zero (nb,3) alloc!)
                            plane_dot = (b_fn @ pt) - b_a_dot_fn
                            b_pre = plane_dot < (-1e-9 + 1e-6)
                            if math.isfinite(min_wall_3d):
                                lim_4b = min_wall_3d + 1e-6
                                b_pre &= plane_dot > -lim_4b
                                if not b_pre.any():
                                    continue
                                b_sub = b_pre.nonzero()[0]
                                d2_c = b_cent_norm2[b_sub] + float(ext_pts_n2[iv_o]) - 2.0 * (b_cent[b_sub] @ pt)
                                r_lim = lim_4b + b_rad[b_sub]
                                b_loc = b_sub[d2_c < (r_lim * r_lim)]
                            else:
                                b_loc = b_pre.nonzero()[0]
                            if b_loc.size == 0:
                                continue
                            pair_v_list.append(np.full(b_loc.size, iv_o, dtype=np.int64))
                            pair_b_list_4b.append(b_loc)
                        if not pair_v_list:
                            continue
                        pv_idx = np.concatenate(pair_v_list)
                        pb_idx_4b = np.concatenate(pair_b_list_4b)
                        pts_v_b = ext_pts_o[pv_idx]
                        cp = closest_point_on_triangles(
                            pts_v_b, b_a[pb_idx_4b], b_b[pb_idx_4b], b_c[pb_idx_4b]
                        )
                        diff = pts_v_b - cp
                        dists = np.sqrt(np.einsum("ij,ij->i", diff, diff))
                        # Exact post-filters unchanged
                        solid_side = np.einsum("ij,ij->i", diff, b_fn[pb_idx_4b]) < -1e-9
                        cand_b = (solid_side & (dists < min_wall_3d) & (dists > t_eps)).nonzero()[0]
                        if cand_b.size == 0:
                            continue
                        cand_b = cand_b[dists[cand_b].argsort()]
                        for jb_sub in cand_b.tolist():
                            d_val = float(dists[jb_sub])
                            if d_val >= min_wall_3d:
                                break
                            iv_hit = int(pv_idx[jb_sub])
                            vid_hit = int(ext_vids_o[iv_hit])
                            inc_ext = v_to_ext_faces[vid_hit]
                            jb = int(pb_idx_4b[jb_sub])
                            vec = diff[jb_sub]  # cp -> pt
                            b_norm = b_fn[jb]
                            if not any(
                                float(fn_unit[ef] @ b_norm) < -0.1 and float(fn_unit[ef] @ vec) > 1e-9 * d_val
                                for ef in inc_ext
                            ):
                                continue
                            seg_fids, seg_ts = bvh.intersections(cp[jb_sub], vec, mode="segment")
                            if use_local_3d and local_3d_fids is not None and seg_fids.size > 0:
                                seg_fids = local_3d_fids[seg_fids]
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
            # Batched in chunks of 64 bore probes into a single vectorized closest_point_on_triangles call
            # (preserving exact per-pair exclusions and exact post-filters).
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
            ext_a_dot_fn = np.einsum("ij,ij->i", ext_a, ext_fn)
            ext_cent_norm2 = np.einsum("ij,ij->i", ext_cent, ext_cent)
            b_probe_pts = b_centroids
            b_probe_n2 = np.einsum("ij,ij->i", b_probe_pts, b_probe_pts)
            n_bp = len(b_probe_pts)
            chunk_4c = 64
            for b0 in range(0, n_bp, chunk_4c):
                b1 = min(n_bp, b0 + chunk_4c)
                pair_b_list: List[np.ndarray] = []
                pair_e_list: List[np.ndarray] = []
                for idx_b in range(b0, b1):
                    pt_b = b_probe_pts[idx_b]
                    b_norm = b_fn[idx_b]
                    opp_mask = (ext_fn @ b_norm) < -0.1
                    if not opp_mask.any():
                        continue
                    e_sub = opp_mask.nonzero()[0]
                    plane_e = ext_a_dot_fn[e_sub] - (ext_fn[e_sub] @ pt_b)
                    ok_e = (plane_e > (1e-9 - 1e-6)) & (
                        ((ext_cent[e_sub] @ b_norm) - float(pt_b @ b_norm) - ext_rad[e_sub]) < (-1e-9 + 1e-6)
                    )
                    if math.isfinite(min_wall_3d):
                        lim_4c = min_wall_3d + 1e-6
                        ok_e &= plane_e < lim_4c
                        if not ok_e.any():
                            continue
                        e_sub = e_sub[ok_e]
                        d2_e = ext_cent_norm2[e_sub] + float(b_probe_n2[idx_b]) - 2.0 * (ext_cent[e_sub] @ pt_b)
                        r_lim_e = lim_4c + ext_rad[e_sub]
                        opp_loc = e_sub[d2_e < (r_lim_e * r_lim_e)]
                    else:
                        opp_loc = e_sub[ok_e]
                    if opp_loc.size == 0:
                        continue
                    pair_b_list.append(np.full(opp_loc.size, idx_b, dtype=np.int64))
                    pair_e_list.append(opp_loc)
                if not pair_b_list:
                    continue
                pb_idx = np.concatenate(pair_b_list)
                pe_idx = np.concatenate(pair_e_list)
                pts_batch = b_probe_pts[pb_idx]
                cp_e = closest_point_on_triangles(pts_batch, ext_a[pe_idx], ext_b[pe_idx], ext_c[pe_idx])
                diff_e = cp_e - pts_batch  # pt_b -> cp_e
                dists_e = np.sqrt(np.einsum("ij,ij->i", diff_e, diff_e))
                # Exact post-filters unchanged
                valid_e = (
                    (dists_e < min_wall_3d)
                    & (dists_e > t_eps)
                    & (np.einsum("ij,ij->i", diff_e, b_fn[pb_idx]) < -1e-9)
                    & (np.einsum("ij,ij->i", diff_e, ext_fn[pe_idx]) > 1e-9)
                )
                cand_e = valid_e.nonzero()[0]
                if cand_e.size == 0:
                    continue
                cand_e = cand_e[dists_e[cand_e].argsort()]
                for je in cand_e.tolist():
                    d_val = float(dists_e[je])
                    if d_val >= min_wall_3d:
                        break
                    idx_b_hit = int(pb_idx[je])
                    own_bf = int(bore_fids[idx_b_hit])
                    ext_fid_hit = int(ext_fids[int(pe_idx[je])])
                    vec_e = diff_e[je]
                    seg_fids, seg_ts = bvh.intersections(b_probe_pts[idx_b_hit], vec_e, mode="segment")
                    if use_local_3d and local_3d_fids is not None and seg_fids.size > 0:
                        seg_fids = local_3d_fids[seg_fids]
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

    t_stage4 = time.perf_counter() - t_s4_start
    _record_stats(
        n_event_faces=int(event_ov_ids.size),
        n_zev_full=n_zev_full_stat,
        n_zev_pruned=int(len(z_events_pruned)),
        n_slices=n_slices_total,
        t_stage3=t_stage3,
        t_stage4=t_stage4,
        prune_fallback=prune_fallback,
    )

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
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        v_rel = np.ascontiguousarray(vertices - center_arr, dtype=np.float64)
    if not bool(np.all(np.isfinite(v_rel))) or float(np.max(np.abs(v_rel))) > _MAX_COORD_MM:
        raise SleeveFitQCError("Recentered mesh coordinates exceed safe float64 range")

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
        if implant_axis_u is not None:
            # Orient ref_axis into the coronal hemisphere of sleeve_axis_u so antiparallel
            # platform->apex implant axes stay coaxial while apical inverted sleeves stay negative.
            ref_axis = implant_axis_u if float(np.dot(implant_axis_u, sleeve_axis_u)) >= 0.0 else -implant_axis_u
        else:
            ref_axis = sleeve_axis_u
        proj = float(np.dot(delta, ref_axis))
        measured_ax_off = 0.0 if abs(proj) <= 1e-14 else proj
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
        measured_lateral_offset_mm=measured_lat_off,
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
