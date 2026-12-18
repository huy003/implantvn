"""Chairside Slicer logic wrapper for surgical guide sleeve bore fit & wall QC (BSP-M6-03/04/05).

RESEARCH ONLY — NOT FOR CLINICAL USE.
- Strictly read-only, PHI-free, F06-compliant, ``allow_nan=False`` JSON-serializable summary.
- NEVER mutates ``ReviewGraph`` or approves any clinical artifact.
- Independently re-validates every ``SleeveBoreFitQC`` and nested ``SleeveGeometrySpec``
  struct (immune to instance ``.validate`` shadowing and class-level ``.validate`` monkeypatching).
"""
from __future__ import annotations

from dataclasses import fields as _dc_fields
from fractions import Fraction
import json
import math
import os
from pathlib import Path
import re
import stat
import sys
import unicodedata
from typing import Any, Dict, FrozenSet, List, Mapping, NamedTuple, Optional, Tuple, Union

import numpy as np

from ivn.bone_quality import BoneQualityError, reject_quantitative_density
from ivn.phi_f06_guard import (
    PhiF06GuardError,
    has_explicit_phi_text as _CANONICAL_EXPLICIT_PHI,
    validate_clean_identifier as _CANONICAL_CLEAN_ID,
    validate_strict_dataclass_dict as _CANONICAL_STRICT_DC_DICT,
)
from ivn.review import (
    ALLOWED as _REVIEW_ALLOWED_STATES,
    Artifact as _ARTIFACT_CLS,
    ReviewGraph as _REVIEW_GRAPH_CLS,
    _AuditLogList as _AUDIT_LOG_LIST_CLS,
)
from ivn.sleeve_fit_qc import (
    SleeveBoreFitQC,
    SleeveFitQCError,
    SleeveGeometrySpec,
    evaluate_guide_sleeve_bore_fit_qc,
)

__all__ = [
    "DEFAULT_GUIDE_SLEEVE_FIT_QC_PRESET",
    "GuideSleeveFitQCProfile",
    "GuideSleeveFitQCPreset",
    "GuideSleeveQCError",
    "evaluate_guide_result_sleeve_qc",
    "format_guide_sleeve_qc_status",
    "load_guide_sleeve_fit_qc_preset",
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
_CANONICAL_TOPO_ISSUES: Tuple[str, ...] = (
    "DEGENERATE_FACE",
    "BOUNDARY_EDGE",
    "NON_MANIFOLD_EDGE",
    "DUPLICATE_DIRECTED_HALF_EDGE",
    "PINCH_VERTEX",
    "NON_POSITIVE_COMPONENT_VOLUME",
    "NESTED_SHELL",
    "SELF_INTERSECTION",
)
_ALLOWED_TOPO_ISSUES = frozenset(_CANONICAL_TOPO_ISSUES)
_ALLOWED_STATUSES = frozenset({"PASS", "FAIL", "UNKNOWN"})

_MAX_COORD_MM = 1e60
_METRIC_TOL_MM = 1e-11
_EXACT_METRIC_ABS_TOL_Q = Fraction(1, 10**12)
_ANGLE_TOL_DEG = 1e-11
_ENCLOSURE_TOL_DEG = 1e-9
_AXIS_UNIT_TOL = 1e-6

# Module-load immutable bindings (immune to runtime monkeypatching of upstream modules/classes).
_JSON_DUMPS = json.dumps
_JSON_LOADS = json.loads
_UNICODE_NORMALIZE = unicodedata.normalize
_REJECT_QUANT_DENSITY = reject_quantitative_density
_SPEC_CLS = SleeveGeometrySpec
_QC_CLS = SleeveBoreFitQC
_EVAL_SLEEVE_QC = evaluate_guide_sleeve_bore_fit_qc
_SPEC_VALIDATE_ORIG = SleeveGeometrySpec.validate
_QC_VALIDATE_ORIG = SleeveBoreFitQC.validate
_ARTIFACT_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(_ARTIFACT_CLS))
_REVIEW_GRAPH_FIELDS: FrozenSet[str] = frozenset(_REVIEW_GRAPH_CLS().__dict__.keys())
_REVIEW_GRAPH_LEGACY_FIELDS: FrozenSet[str] = frozenset({"a", "log"})
_RG_ALLOWED_STATES: FrozenSet[str] = frozenset(_REVIEW_ALLOWED_STATES.keys())

# Independent zero-echo PHI / DICOM PS3.15 + F06 identifier sanitizer (tamper-proof against ivn monkeypatching)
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
_PHI_PATH_RE = re.compile(
    r"(?:[/\\]|(?<![^\W\d_])(?<![0-9_])[A-Za-z]:|file:[/]{2,}|~[/\\]|\.\.)",
    re.IGNORECASE,
)
_PHI_UID_UUID_RE = re.compile(
    r"(?:(?<![0-9a-fA-F])[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}(?![0-9a-fA-F])"
    r"|(?<![\w.])[0-2](?:\.\d+){4,}(?!\d)"
    r"|(?<![\w.])2\.25\.[1-9]\d{8,45}(?!\d))"
)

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
        if prefix[-1].islower() != d_ch.islower():
            return m.group(0)
        stem_d = (prefix + d_ch).lower()
        if stem_d in _CLEAN_D_WORDS:
            return f"{prefix}{d_ch}_{digit}"
        return m.group(0)

    return _CLEAN_D_ATTACHED_RE.sub(_repl, text)


def _canonical_sleeve_dedup_key(sid: str) -> str:
    return _UNICODE_NORMALIZE("NFKC", sid).translate(_DASH_MAP).translate(_DOT_SEP_MAP)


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


def _check_clean_id_independent(value: object) -> str:
    if type(value) is not str:
        raise GuideSleeveQCError("Identifier must be a plain str")
    if not value or not value.strip() or len(value) > 128 or value != value.strip():
        raise GuideSleeveQCError("Identifier violates technical format constraints")
    if _has_forbidden_unicode(value):
        raise GuideSleeveQCError("Identifier contains forbidden Unicode control/format characters")
    nfkc = _UNICODE_NORMALIZE("NFKC", value)
    if _has_forbidden_unicode(nfkc):
        raise GuideSleeveQCError("Identifier contains forbidden Unicode control/format characters")

    nfkc_dash = nfkc.translate(_DASH_MAP).translate(_DOT_SEP_MAP)
    folded = _fold_diacritics_ascii(value)
    camel_split = _CAMEL_SPLIT_RE.sub(" ", folded)
    stripped = _SEP_STRIP_RE.sub("", folded.lower())

    if _FORBIDDEN_LITERAL_RE.fullmatch(folded):
        raise GuideSleeveQCError("Identifier contains forbidden literal token")

    # Check F06 BEFORE drive-letter path regexes so H:U / D:2 / G:V / SITE_H:U trigger F06 safety policy.
    if (
        _F06_RAW_RE.search(nfkc_dash)
        or _F06_RAW_RE.search(folded)
        or _F06_RAW_RE.search(camel_split)
        or _F06_STRIPPED_RE.search(stripped)
    ):
        raise GuideSleeveQCError("Identifier rejected by F06 safety policy")

    try:
        _REJECT_QUANT_DENSITY(value, _path="identifier")
        _REJECT_QUANT_DENSITY(nfkc_dash, _path="identifier")
        _REJECT_QUANT_DENSITY(folded, _path="identifier")
    except BoneQualityError:
        raise GuideSleeveQCError("Identifier rejected by F06 safety policy") from None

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
        raise GuideSleeveQCError("Identifier rejected by privacy safety policy")

    if _LONG_DIGIT_RUN_RE.search(_DIGIT_SEP_STRIP_RE.sub("", nfkc_dash)) or _LONG_DIGIT_RUN_RE.search(
        _DIGIT_SEP_STRIP_RE.sub("", folded)
    ):
        raise GuideSleeveQCError("Identifier rejected by numeric privacy policy")

    # Delegate alongside canonical ivn.phi_f06_guard (bound at import time) with zero echo.
    try:
        _CANONICAL_CLEAN_ID(
            _rewrite_clean_d_words_for_guard(value),
            field_name="identifier",
            max_len=144,
        )
    except PhiF06GuardError as exc:
        if "F06" in str(exc):
            raise GuideSleeveQCError("Identifier rejected by F06 safety policy") from None
        raise GuideSleeveQCError("Identifier rejected by privacy safety policy") from None

    if _has_non_latin_script_letter(value) or _has_non_latin_script_letter(nfkc):
        raise GuideSleeveQCError("Identifier contains forbidden non-Latin script characters")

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


def _matches_exact_rational(actual: float, expected_q: Fraction) -> bool:
    """Compare float metric against exact rational value without large-scale rel_tol loopholes."""
    if actual == float(expected_q):
        return True
    return abs(Fraction(actual) - expected_q) <= _EXACT_METRIC_ABS_TOL_Q


def _independently_verify_qc(obj: object) -> Dict[str, Any]:
    """Independently verify SleeveBoreFitQC and nested SleeveGeometrySpec without trusting .validate()."""
    if type(obj) is not _QC_CLS:
        raise GuideSleeveQCError("Expected exact SleeveBoreFitQC instance")
    try:
        _CANONICAL_STRICT_DC_DICT(obj, _EXPECTED_QC_FIELDS, label="qc", expected_type=_QC_CLS)
    except PhiF06GuardError:
        raise GuideSleeveQCError("Tampered or invalid SleeveBoreFitQC instance dictionary") from None
    qc_dict = object.__getattribute__(obj, "__dict__")
    if (
        type(qc_dict) is not dict
        or not all(type(k) is str for k in dict.keys(qc_dict))
        or "validate" in qc_dict
        or set(dict.keys(qc_dict)) != _EXPECTED_QC_FIELDS
    ):
        raise GuideSleeveQCError("Tampered or invalid SleeveBoreFitQC instance dictionary")

    spec = dict.__getitem__(qc_dict, "sleeve_spec")
    if type(spec) is not _SPEC_CLS:
        raise GuideSleeveQCError("Expected exact SleeveGeometrySpec instance")
    try:
        _CANONICAL_STRICT_DC_DICT(spec, _EXPECTED_SPEC_FIELDS, label="sleeve_spec", expected_type=_SPEC_CLS)
    except PhiF06GuardError:
        raise GuideSleeveQCError("Tampered or invalid SleeveGeometrySpec instance dictionary") from None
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
        or tuple(c for c in _CANONICAL_TOPO_ISSUES if c in topo_issues) != topo_issues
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
    ax_off = _check_opt_float(dict.__getitem__(qc_dict, "measured_axial_offset_mm"), allow_negative=True)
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
        r_outer_q = Fraction(od) / 2
        if (min_r is None) != (min_clr is None):
            raise GuideSleeveQCError("Inconsistent minimum bore radius / clearance fields")
        if min_r is not None and min_clr is not None:
            if not _matches_exact_rational(min_clr, Fraction(min_r) - r_outer_q):
                raise GuideSleeveQCError("Forged measured_min_radial_clearance_mm")
        if (max_r is None) != (max_clr is None):
            raise GuideSleeveQCError("Inconsistent maximum bore radius / clearance fields")
        if max_r is not None and max_clr is not None:
            if not _matches_exact_rational(max_clr, Fraction(max_r) - r_outer_q):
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
            if not _matches_exact_rational(off_err, abs(Fraction(ax_off) - Fraction(exp_off))):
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
        if (off_err is not None and off_err > max_off_lim + _METRIC_TOL_MM) or (
            lat_off is not None and lat_off > max_off_lim + _METRIC_TOL_MM
        ):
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

    # Also invoke both import-bound and current class-level validators (defense in depth)
    try:
        _QC_VALIDATE_ORIG(obj)
        _SPEC_VALIDATE_ORIG(spec)
        _QC_CLS.validate(obj)
        _SPEC_CLS.validate(spec)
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
    if type(review_graph) is not _REVIEW_GRAPH_CLS:
        raise GuideSleeveQCError("review_graph must be an exact ReviewGraph instance or None")
    try:
        rg_dict = object.__getattribute__(review_graph, "__dict__")
    except AttributeError:
        raise GuideSleeveQCError("review_graph has malformed state") from None
    if (
        type(rg_dict) is not dict
        or not all(type(k) is str for k in dict.keys(rg_dict))
        or set(dict.keys(rg_dict)) not in (_REVIEW_GRAPH_FIELDS, _REVIEW_GRAPH_LEGACY_FIELDS)
    ):
        raise GuideSleeveQCError("review_graph has tampered or unexpected attributes")
    artifacts = dict.__getitem__(rg_dict, "a")
    log_entries = (
        dict.__getitem__(rg_dict, "_log_entries")
        if "_log_entries" in rg_dict
        else dict.__getitem__(rg_dict, "log")
    )
    if type(artifacts) is not dict or type(log_entries) not in (list, _AUDIT_LOG_LIST_CLS):
        raise GuideSleeveQCError("review_graph internals must be exact dict and list/_AuditLogList")
    # Also verify @property log getter without mutating ReviewGraph
    log_view = getattr(review_graph, "log", None)
    if type(log_view) not in (list, _AUDIT_LOG_LIST_CLS):
        raise GuideSleeveQCError("review_graph.log must be an exact list or _AuditLogList")

    all_approved_flag = len(artifacts) > 0
    for k_art, art_obj in dict.items(artifacts):
        if type(k_art) is not str or type(art_obj) is not _ARTIFACT_CLS:
            raise GuideSleeveQCError("review_graph contains invalid Artifact entry")
        try:
            art_dict = object.__getattribute__(art_obj, "__dict__")
        except AttributeError:
            raise GuideSleeveQCError("review_graph Artifact has malformed state") from None
        if (
            type(art_dict) is not dict
            or not all(type(ak) is str for ak in dict.keys(art_dict))
            or set(dict.keys(art_dict)) != _ARTIFACT_FIELDS
        ):
            raise GuideSleeveQCError("review_graph Artifact has invalid __dict__")
        st = dict.__getitem__(art_dict, "state")
        if type(st) is not str or st not in _RG_ALLOWED_STATES:
            raise GuideSleeveQCError("review_graph Artifact has invalid state")
        if st != "approved":
            all_approved_flag = False
    return True, int(len(artifacts)), bool(all_approved_flag)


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

    if type(qc_results) is _QC_CLS:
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
        canon_sid = _canonical_sleeve_dedup_key(entry["sleeve_id"])
        if canon_sid in seen_ids:
            raise GuideSleeveQCError("Duplicate sleeve_id in qc_results batch")
        seen_ids.add(canon_sid)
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
        _JSON_DUMPS(payload, allow_nan=False, ensure_ascii=False, sort_keys=True)
    except (TypeError, ValueError):
        raise GuideSleeveQCError("Diagnostics summary failed allow_nan=False JSON validation") from None

    return payload


# ---------------------------------------------------------------------------
# Wave 23 (#195): Preset loader, GuidePipelineResult adapter & chairside text
# ---------------------------------------------------------------------------

DEFAULT_GUIDE_SLEEVE_FIT_QC_PRESET: Path = (
    Path(__file__).resolve().parents[4] / "config" / "presets" / "guide_sleeve_fit_qc_ivn.json"
)
_MAX_PRESET_BYTES: int = 65536
_MAX_DISCLAIMER_CHARS: int = 512
_MAX_PRESET_SLAB_MM: float = 100.0
_MAX_PRESET_METRIC_MM: float = 1000.0
_PLAIN_BORE_VALIDATION_INNER_RATIO: float = 0.5  # Validation-only constant for unstepped bores (inner < outer_ref)
_SEAT_MATCH_TOL_MM: float = 1e-12

_PRESET_TOKEN_RE = re.compile(r"\A[A-Za-z0-9][A-Za-z0-9_.-]{0,63}\Z")
_ALLOWED_PRESET_SOURCES: FrozenSet[str] = frozenset({"bsr_observed", "ivn_estimated"})
_PRESET_TOP_KEYS: FrozenSet[str] = frozenset(
    {
        "schema_version",
        "preset_id",
        "preset_source",
        "frame",
        "units",
        "evidence_tier",
        "review_mode",
        "requires_doctor_confirmation",
        "disclaimer_vi",
        "slab",
        "profiles",
    }
)
_PRESET_SLAB_KEYS: FrozenSet[str] = frozenset(
    {
        "axial_end_trim_voxels",
        "min_axial_end_trim_mm",
        "min_eval_slab_height_mm",
    }
)
_PRESET_PROFILES_KEYS: FrozenSet[str] = frozenset({"export", "preview"})
_PRESET_PROFILE_KEYS: FrozenSet[str] = frozenset(
    {
        "check_self_intersections",
        "min_radial_fit_clearance_mm",
        "max_radial_fit_clearance_mm",
        "min_surrounding_wall_mm",
        "max_axis_tilt_deg",
        "max_axial_offset_mm",
    }
)
_EXPECTED_SEAT_DICT_KEYS: FrozenSet[str] = frozenset(
    {
        "seat_diameter_mm",
        "channel_diameter_mm",
        "opening_side",
        "shoulder_from_bottom_mm",
    }
)
_ALLOWED_OPENING_SIDES: FrozenSet[str] = frozenset({"coronal", "apical"})

_UNKNOWN_SLEEVE_QC_STATUS: str = (
    "QC độ khít hốc so với thiết kế CAD (đường bao vành lip): UNKNOWN (QC_UNAVAILABLE) · "
    "ESTIMATED · draft_ai · cần bác sĩ xác nhận"
)


class GuideSleeveFitQCProfile(NamedTuple):
    """Validated per-profile tolerance and self-intersection settings (ESTIMATED)."""

    check_self_intersections: bool
    min_radial_fit_clearance_mm: float
    max_radial_fit_clearance_mm: float
    min_surrounding_wall_mm: float
    max_axis_tilt_deg: float
    max_axial_offset_mm: float


class GuideSleeveFitQCPreset(NamedTuple):
    """Validated chairside preset for Step 7 surgical guide sleeve pocket/collar QC.

    Measures carved-pocket conformance against the CAD nominal lip/flange outline
    (``seat_diameter_mm - bore_gap_mm``) on voxel-derived STL meshes — ESTIMATED,
    NOT a physical metal-sleeve body fit check.
    """

    schema_version: int
    preset_id: str
    preset_source: str
    frame: str
    units: str
    evidence_tier: str
    review_mode: str
    requires_doctor_confirmation: bool
    disclaimer_vi: str
    axial_end_trim_voxels: float
    min_axial_end_trim_mm: float
    min_eval_slab_height_mm: float
    export_profile: GuideSleeveFitQCProfile
    preview_profile: GuideSleeveFitQCProfile

    def profile(self, name: str) -> GuideSleeveFitQCProfile:
        if name == "export":
            return self.export_profile
        if name == "preview":
            return self.preview_profile
        raise GuideSleeveQCError("guide_sleeve_fit_qc_preset: unknown profile name")


def _reject_non_finite_preset_constant(_token: str) -> Any:
    raise GuideSleeveQCError("guide_sleeve_fit_qc_preset: non-finite JSON constant rejected")


def _reject_duplicate_preset_keys(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key, val in pairs:
        if key in out:
            raise GuideSleeveQCError("guide_sleeve_fit_qc_preset: duplicate JSON key rejected")
        out[key] = val
    return out


def _preset_exact_float(
    value: object,
    *,
    allow_zero: bool = False,
    max_value: float = _MAX_PRESET_METRIC_MM,
) -> float:
    """Validate built-in int/float (rejecting bool/subclasses/NaN/Inf/-0.0) with static error."""
    if type(value) not in (int, float):
        raise GuideSleeveQCError("guide_sleeve_fit_qc_preset: invalid numeric parameter")
    try:
        fv = float(value)
    except OverflowError:
        raise GuideSleeveQCError("guide_sleeve_fit_qc_preset: numeric parameter overflow") from None
    if not math.isfinite(fv):
        raise GuideSleeveQCError("guide_sleeve_fit_qc_preset: non-finite numeric parameter")
    if fv == 0.0 and math.copysign(1.0, fv) < 0.0:
        raise GuideSleeveQCError("guide_sleeve_fit_qc_preset: negative zero parameter rejected")
    if abs(fv) > max_value:
        raise GuideSleeveQCError("guide_sleeve_fit_qc_preset: numeric parameter out of range")
    if allow_zero:
        if fv < 0.0:
            raise GuideSleeveQCError("guide_sleeve_fit_qc_preset: negative parameter rejected")
    else:
        if fv <= 0.0:
            raise GuideSleeveQCError("guide_sleeve_fit_qc_preset: non-positive parameter rejected")
    return 0.0 if fv == 0.0 else fv


def _validate_preset_disclaimer(value: object) -> str:
    """Validate Vietnamese disclaimer text against control chars, F06, and PHI/DICOM with zero echo."""
    if type(value) is not str:
        raise GuideSleeveQCError("guide_sleeve_fit_qc_preset: invalid disclaimer_vi")
    if not value or not value.strip() or value != value.strip() or len(value) > _MAX_DISCLAIMER_CHARS:
        raise GuideSleeveQCError("guide_sleeve_fit_qc_preset: invalid disclaimer_vi")
    if _has_forbidden_unicode(value):
        raise GuideSleeveQCError("guide_sleeve_fit_qc_preset: forbidden characters in disclaimer_vi")
    nfkc = _UNICODE_NORMALIZE("NFKC", value)
    if _has_forbidden_unicode(nfkc):
        raise GuideSleeveQCError("guide_sleeve_fit_qc_preset: forbidden characters in disclaimer_vi")

    nfkc_dash = nfkc.translate(_DASH_MAP).translate(_DOT_SEP_MAP)
    folded = _fold_diacritics_ascii(value)
    camel_split = _CAMEL_SPLIT_RE.sub(" ", folded)
    stripped = _SEP_STRIP_RE.sub("", folded.lower())

    if (
        _F06_RAW_RE.search(nfkc_dash)
        or _F06_RAW_RE.search(folded)
        or _F06_RAW_RE.search(camel_split)
        or _F06_STRIPPED_RE.search(stripped)
    ):
        raise GuideSleeveQCError("guide_sleeve_fit_qc_preset: disclaimer_vi rejected by F06 safety policy")
    try:
        _REJECT_QUANT_DENSITY(value, _path="disclaimer_vi")
        _REJECT_QUANT_DENSITY(nfkc_dash, _path="disclaimer_vi")
        _REJECT_QUANT_DENSITY(folded, _path="disclaimer_vi")
    except BoneQualityError:
        raise GuideSleeveQCError("guide_sleeve_fit_qc_preset: disclaimer_vi rejected by F06 safety policy") from None

    if (
        _CANONICAL_EXPLICIT_PHI(value)
        or _PHI_PATH_RE.search(nfkc_dash)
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
        or _LONG_DIGIT_RUN_RE.search(_DIGIT_SEP_STRIP_RE.sub("", nfkc_dash))
        or _LONG_DIGIT_RUN_RE.search(_DIGIT_SEP_STRIP_RE.sub("", folded))
    ):
        raise GuideSleeveQCError("guide_sleeve_fit_qc_preset: disclaimer_vi rejected by privacy safety policy")

    if _has_non_latin_script_letter(value) or _has_non_latin_script_letter(nfkc):
        raise GuideSleeveQCError("guide_sleeve_fit_qc_preset: non-Latin script in disclaimer_vi rejected")
    return value


def _is_macos_root_alias(p: Path) -> bool:
    """Only macOS system root symlinks (/var, /tmp, /etc -> /private/*) may be traversed."""
    return sys.platform == "darwin" and p.is_absolute() and str(p) in ("/var", "/tmp", "/etc")


def _check_no_symlink_node(cur: Path) -> None:
    if _is_macos_root_alias(cur):
        return
    try:
        if cur.is_symlink():
            raise GuideSleeveQCError("guide_sleeve_fit_qc_preset: symlink preset path rejected")
        isjunction = getattr(os.path, "isjunction", None)
        if callable(isjunction) and isjunction(cur):
            raise GuideSleeveQCError("guide_sleeve_fit_qc_preset: symlink preset path rejected")
        lst = os.lstat(cur)
    except GuideSleeveQCError:
        raise
    except OSError:
        raise GuideSleeveQCError("guide_sleeve_fit_qc_preset: symlink preset path rejected") from None
    if stat.S_ISLNK(lst.st_mode) or getattr(lst, "st_reparse_tag", 0) in (0xA000000C, 0xA0000003):
        raise GuideSleeveQCError("guide_sleeve_fit_qc_preset: symlink preset path rejected")


def _assert_no_symlink_chain(path: Path) -> None:
    """Reject symlinks/junctions anywhere in the lexical or anchored parent chain before resolve/open."""
    if not path.is_absolute():
        rel_cur: Optional[Path] = None
        for part in path.parts:
            if part in ("", "."):
                continue
            rel_cur = Path(part) if rel_cur is None else (rel_cur / part)
            if part == "..":
                continue
            _check_no_symlink_node(rel_cur)

    try:
        anchored = path if path.is_absolute() else (Path.cwd() / path)
    except OSError:
        raise GuideSleeveQCError("guide_sleeve_fit_qc_preset: symlink preset path rejected") from None

    if len(anchored.parts) > 1:
        cur = Path(anchored.anchor)
        for part in anchored.parts[1:]:
            if part in ("", "."):
                continue
            cur = cur / part
            if part == "..":
                continue
            _check_no_symlink_node(cur)


def _read_regular_preset_text(path: Path) -> str:
    """Read a regular non-symlink UTF-8 preset file <= 65536 bytes with zero-echo errors."""
    _assert_no_symlink_chain(path)
    try:
        if path.is_symlink():
            raise GuideSleeveQCError("guide_sleeve_fit_qc_preset: symlink preset path rejected")
        lst = os.lstat(path)
    except GuideSleeveQCError:
        raise
    except OSError:
        raise GuideSleeveQCError("guide_sleeve_fit_qc_preset: unreadable preset file") from None

    if stat.S_ISLNK(lst.st_mode) or not stat.S_ISREG(lst.st_mode):
        raise GuideSleeveQCError("guide_sleeve_fit_qc_preset: preset must be a regular non-symlink file")
    if lst.st_size > _MAX_PRESET_BYTES:
        raise GuideSleeveQCError("guide_sleeve_fit_qc_preset: preset file exceeds maximum size")

    try:
        resolved = path.resolve(strict=True)
        rst = os.lstat(resolved)
    except OSError:
        raise GuideSleeveQCError("guide_sleeve_fit_qc_preset: unreadable resolved preset file") from None
    if stat.S_ISLNK(rst.st_mode) or not stat.S_ISREG(rst.st_mode):
        raise GuideSleeveQCError("guide_sleeve_fit_qc_preset: resolved preset must be a regular non-symlink file")
    if rst.st_size > _MAX_PRESET_BYTES:
        raise GuideSleeveQCError("guide_sleeve_fit_qc_preset: preset file exceeds maximum size")

    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(os.fspath(path), flags)
    except OSError:
        raise GuideSleeveQCError("guide_sleeve_fit_qc_preset: unable to open preset file") from None

    try:
        fst = os.fstat(fd)
        if not stat.S_ISREG(fst.st_mode) or fst.st_size > _MAX_PRESET_BYTES:
            raise GuideSleeveQCError("guide_sleeve_fit_qc_preset: invalid preset file descriptor")
        chunks: List[bytes] = []
        total = 0
        while True:
            chunk = os.read(fd, _MAX_PRESET_BYTES - total + 1)
            if not chunk:
                break
            total += len(chunk)
            if total > _MAX_PRESET_BYTES:
                raise GuideSleeveQCError("guide_sleeve_fit_qc_preset: preset file exceeds maximum size")
            chunks.append(chunk)
        raw_bytes = b"".join(chunks)
    except GuideSleeveQCError:
        raise
    except OSError:
        raise GuideSleeveQCError("guide_sleeve_fit_qc_preset: unreadable preset file") from None
    finally:
        try:
            os.close(fd)
        except OSError:
            pass

    try:
        return raw_bytes.decode("utf-8")
    except UnicodeError:
        raise GuideSleeveQCError("guide_sleeve_fit_qc_preset: invalid UTF-8 encoding") from None


def _parse_qc_profile(raw_profile: object) -> GuideSleeveFitQCProfile:
    if type(raw_profile) is not dict:
        raise GuideSleeveQCError("guide_sleeve_fit_qc_preset: invalid profile object")
    if set(raw_profile.keys()) != _PRESET_PROFILE_KEYS:
        raise GuideSleeveQCError("guide_sleeve_fit_qc_preset: invalid profile key set")

    check_si = raw_profile["check_self_intersections"]
    if type(check_si) is not bool:
        raise GuideSleeveQCError("guide_sleeve_fit_qc_preset: check_self_intersections must be bool")
    min_clr = _preset_exact_float(raw_profile["min_radial_fit_clearance_mm"], allow_zero=True)
    max_clr = _preset_exact_float(raw_profile["max_radial_fit_clearance_mm"], allow_zero=True)
    if Fraction(str(min_clr)) > Fraction(str(max_clr)):
        raise GuideSleeveQCError("guide_sleeve_fit_qc_preset: inverted radial clearance bounds")
    min_wall = _preset_exact_float(raw_profile["min_surrounding_wall_mm"], allow_zero=False)
    max_tilt = _preset_exact_float(raw_profile["max_axis_tilt_deg"], allow_zero=True, max_value=90.0)
    max_off = _preset_exact_float(raw_profile["max_axial_offset_mm"], allow_zero=True)
    return GuideSleeveFitQCProfile(
        check_self_intersections=check_si,
        min_radial_fit_clearance_mm=min_clr,
        max_radial_fit_clearance_mm=max_clr,
        min_surrounding_wall_mm=min_wall,
        max_axis_tilt_deg=max_tilt,
        max_axial_offset_mm=max_off,
    )


def load_guide_sleeve_fit_qc_preset(
    preset_path: Optional[Union[Path, str]] = None,
) -> GuideSleeveFitQCPreset:
    """Fail-closed, zero-echo loader for ``config/presets/guide_sleeve_fit_qc_ivn.json``."""
    if preset_path is None:
        path = DEFAULT_GUIDE_SLEEVE_FIT_QC_PRESET
    elif isinstance(preset_path, Path):
        path = preset_path
    elif type(preset_path) is str:
        if not preset_path.strip():
            raise GuideSleeveQCError("guide_sleeve_fit_qc_preset: empty preset path rejected")
        path = Path(preset_path)
    else:
        raise GuideSleeveQCError("guide_sleeve_fit_qc_preset: invalid preset path type")

    text = _read_regular_preset_text(path)
    try:
        raw = _JSON_LOADS(
            text,
            parse_constant=_reject_non_finite_preset_constant,
            object_pairs_hook=_reject_duplicate_preset_keys,
        )
    except GuideSleeveQCError:
        raise
    except (json.JSONDecodeError, RecursionError, ValueError):
        raise GuideSleeveQCError("guide_sleeve_fit_qc_preset: invalid JSON syntax") from None

    if type(raw) is not dict:
        raise GuideSleeveQCError("guide_sleeve_fit_qc_preset: expected JSON object")
    if set(raw.keys()) != _PRESET_TOP_KEYS:
        raise GuideSleeveQCError("guide_sleeve_fit_qc_preset: invalid top-level key set")

    schema_version = raw["schema_version"]
    if type(schema_version) is not int or schema_version != 1:
        raise GuideSleeveQCError("guide_sleeve_fit_qc_preset: unsupported schema_version")

    preset_id = raw["preset_id"]
    if type(preset_id) is not str or _PRESET_TOKEN_RE.fullmatch(preset_id) is None:
        raise GuideSleeveQCError("guide_sleeve_fit_qc_preset: invalid preset_id")
    preset_id = _check_clean_id_independent(preset_id)

    preset_source = raw["preset_source"]
    if type(preset_source) is not str or preset_source not in _ALLOWED_PRESET_SOURCES:
        raise GuideSleeveQCError("guide_sleeve_fit_qc_preset: invalid preset_source")

    if type(raw["frame"]) is not str or raw["frame"] != "CBCT_LPS":
        raise GuideSleeveQCError("guide_sleeve_fit_qc_preset: frame must be CBCT_LPS")
    if type(raw["units"]) is not str or raw["units"] != "mm":
        raise GuideSleeveQCError("guide_sleeve_fit_qc_preset: units must be mm")
    if type(raw["evidence_tier"]) is not str or raw["evidence_tier"] != "ESTIMATED":
        raise GuideSleeveQCError("guide_sleeve_fit_qc_preset: evidence_tier must be ESTIMATED")
    if type(raw["review_mode"]) is not str or raw["review_mode"] != "draft_ai":
        raise GuideSleeveQCError("guide_sleeve_fit_qc_preset: review_mode must be draft_ai")
    if raw["requires_doctor_confirmation"] is not True:
        raise GuideSleeveQCError("guide_sleeve_fit_qc_preset: requires_doctor_confirmation must be True")

    disclaimer_vi = _validate_preset_disclaimer(raw["disclaimer_vi"])

    slab = raw["slab"]
    if type(slab) is not dict or set(slab.keys()) != _PRESET_SLAB_KEYS:
        raise GuideSleeveQCError("guide_sleeve_fit_qc_preset: invalid slab section")
    axial_end_trim_voxels = _preset_exact_float(
        slab["axial_end_trim_voxels"], allow_zero=True, max_value=_MAX_PRESET_SLAB_MM
    )
    min_axial_end_trim_mm = _preset_exact_float(
        slab["min_axial_end_trim_mm"], allow_zero=True, max_value=_MAX_PRESET_SLAB_MM
    )
    min_eval_slab_height_mm = _preset_exact_float(
        slab["min_eval_slab_height_mm"], allow_zero=False, max_value=_MAX_PRESET_SLAB_MM
    )

    profiles = raw["profiles"]
    if type(profiles) is not dict or set(profiles.keys()) != _PRESET_PROFILES_KEYS:
        raise GuideSleeveQCError("guide_sleeve_fit_qc_preset: invalid profiles section")
    export_profile = _parse_qc_profile(profiles["export"])
    preview_profile = _parse_qc_profile(profiles["preview"])

    return GuideSleeveFitQCPreset(
        schema_version=schema_version,
        preset_id=preset_id,
        preset_source=preset_source,
        frame="CBCT_LPS",
        units="mm",
        evidence_tier="ESTIMATED",
        review_mode="draft_ai",
        requires_doctor_confirmation=True,
        disclaimer_vi=disclaimer_vi,
        axial_end_trim_voxels=axial_end_trim_voxels,
        min_axial_end_trim_mm=min_axial_end_trim_mm,
        min_eval_slab_height_mm=min_eval_slab_height_mm,
        export_profile=export_profile,
        preview_profile=preview_profile,
    )


def _coerce_finite_scalar(value: object, *, allow_zero: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise GuideSleeveQCError("guide_sleeve_fit_qc: invalid numeric field in guide metadata")
    fv = float(value)
    if not math.isfinite(fv) or abs(fv) > _MAX_COORD_MM:
        raise GuideSleeveQCError("guide_sleeve_fit_qc: non-finite numeric field in guide metadata")
    if allow_zero:
        if fv < 0.0:
            raise GuideSleeveQCError("guide_sleeve_fit_qc: negative numeric field in guide metadata")
    else:
        if fv <= 0.0:
            raise GuideSleeveQCError("guide_sleeve_fit_qc: non-positive numeric field in guide metadata")
    return 0.0 if fv == 0.0 else fv


def _coerce_vec3_array(value: object) -> np.ndarray:
    if isinstance(value, (str, bytes)) or value is None:
        raise GuideSleeveQCError("guide_sleeve_fit_qc: invalid 3D vector in guide metadata")
    if isinstance(value, np.ndarray):
        if value.dtype == np.bool_ or value.shape != (3,):
            raise GuideSleeveQCError("guide_sleeve_fit_qc: invalid 3D vector array")
        arr = np.asarray(value, dtype=np.float64)
    elif isinstance(value, (list, tuple)):
        if len(value) != 3 or any(
            isinstance(c, bool) or not isinstance(c, (int, float, np.integer, np.floating)) for c in value
        ):
            raise GuideSleeveQCError("guide_sleeve_fit_qc: invalid 3D vector sequence")
        arr = np.asarray([float(c) for c in value], dtype=np.float64)
    else:
        raise GuideSleeveQCError("guide_sleeve_fit_qc: invalid 3D vector type")
    if arr.shape != (3,) or not bool(np.all(np.isfinite(arr))) or float(np.max(np.abs(arr))) > _MAX_COORD_MM:
        raise GuideSleeveQCError("guide_sleeve_fit_qc: non-finite 3D vector in guide metadata")
    return arr


def _cross_check_seat(seat_obj: Any, seat_md: Any) -> Optional[Tuple[float, float, str, float]]:
    """Verify ``result.guide.seats[i]`` matches ``metadata['guide_parameters']['seats'][i]``."""
    if seat_obj is None:
        if seat_md is not None:
            raise GuideSleeveQCError("guide_sleeve_fit_qc: seat metadata mismatch")
        return None
    if type(seat_md) is not dict or set(seat_md.keys()) != _EXPECTED_SEAT_DICT_KEYS:
        raise GuideSleeveQCError("guide_sleeve_fit_qc: seat metadata structure mismatch")

    try:
        obj_seat_d = _coerce_finite_scalar(getattr(seat_obj, "seat_diameter_mm"), allow_zero=False)
        obj_chan_d = _coerce_finite_scalar(getattr(seat_obj, "channel_diameter_mm"), allow_zero=False)
        obj_shoulder = _coerce_finite_scalar(getattr(seat_obj, "shoulder_from_bottom_mm"), allow_zero=True)
        obj_opening = getattr(seat_obj, "opening_side")
    except AttributeError:
        raise GuideSleeveQCError("guide_sleeve_fit_qc: invalid SleeveSeatSpec object") from None

    md_seat_d = _coerce_finite_scalar(seat_md["seat_diameter_mm"], allow_zero=False)
    md_chan_d = _coerce_finite_scalar(seat_md["channel_diameter_mm"], allow_zero=False)
    md_shoulder = _coerce_finite_scalar(seat_md["shoulder_from_bottom_mm"], allow_zero=True)
    md_opening = seat_md["opening_side"]

    if (
        type(obj_opening) is not str
        or obj_opening not in _ALLOWED_OPENING_SIDES
        or type(md_opening) is not str
        or obj_opening != md_opening
    ):
        raise GuideSleeveQCError("guide_sleeve_fit_qc: seat opening_side mismatch")
    if (
        abs(obj_seat_d - md_seat_d) > _SEAT_MATCH_TOL_MM
        or abs(obj_chan_d - md_chan_d) > _SEAT_MATCH_TOL_MM
        or abs(obj_shoulder - md_shoulder) > _SEAT_MATCH_TOL_MM
    ):
        raise GuideSleeveQCError("guide_sleeve_fit_qc: seat parameter mismatch between guide and metadata")
    if obj_seat_d <= obj_chan_d:
        raise GuideSleeveQCError("guide_sleeve_fit_qc: invalid stepped seat diameters")
    return obj_seat_d, obj_chan_d, obj_opening, obj_shoulder


def evaluate_guide_result_sleeve_qc(
    result: Any,
    *,
    preset_path: Optional[Union[Path, str]] = None,
    case_tag: str = "guide_step7",
    review_graph: Optional[Any] = None,
) -> Dict[str, Any]:
    """Evaluate Step 7 sleeve pocket/collar QC on a ``GuidePipelineResult``.

    Measures carved-pocket conformance against the CAD nominal lip/flange outline
    (``seat_diameter_mm - bore_gap_mm``) for stepped seats or ``inner_diameter_mm``
    for plain bores — ESTIMATED, NOT a physical metal-sleeve body fit check.

    Thread-safety: background workers MUST pass ``review_graph=None``; UI callers
    may pass the live ``ReviewGraph`` to ``sleeve_bore_fit_diagnostics`` on the UI
    thread (strictly read-only, zero mutation).
    """
    clean_tag = _check_clean_id_independent(case_tag)
    preset = load_guide_sleeve_fit_qc_preset(preset_path)

    guide = getattr(result, "guide", None)
    body = getattr(guide, "body", None)
    seats_guide = getattr(guide, "seats", None)
    md = getattr(result, "metadata", None)
    if guide is None or body is None or type(md) is not dict:
        raise GuideSleeveQCError("guide_sleeve_fit_qc: malformed GuidePipelineResult")

    vertices = getattr(body, "vertices", None)
    faces = getattr(body, "faces", None)
    if vertices is None or faces is None:
        raise GuideSleeveQCError("guide_sleeve_fit_qc: guide body mesh missing")

    gp = md.get("guide_parameters")
    if type(gp) is not dict:
        raise GuideSleeveQCError("guide_sleeve_fit_qc: missing guide_parameters metadata")
    spacing_mm = _coerce_finite_scalar(gp.get("spacing_mm"), allow_zero=False)
    bore_gap_mm = _coerce_finite_scalar(gp.get("bore_gap_mm"), allow_zero=True)
    n_sleeves_gp = gp.get("n_sleeves")
    if type(n_sleeves_gp) is not int or n_sleeves_gp < 1:
        raise GuideSleeveQCError("guide_sleeve_fit_qc: invalid n_sleeves in guide_parameters")

    if "preview_only" in md and type(md["preview_only"]) is not bool:
        raise GuideSleeveQCError("guide_sleeve_fit_qc: preview_only must be bool when present")
    is_preview = bool(md.get("preview_only", False))
    profile_name = "preview" if is_preview else "export"
    prof = preset.profile(profile_name)

    sleeves_md = md.get("sleeves")
    seats_gp = gp.get("seats")
    if (
        not isinstance(sleeves_md, (list, tuple))
        or not isinstance(seats_guide, (list, tuple))
        or not isinstance(seats_gp, (list, tuple))
        or len(sleeves_md) != n_sleeves_gp
        or len(seats_guide) != n_sleeves_gp
        or len(seats_gp) != n_sleeves_gp
    ):
        raise GuideSleeveQCError("guide_sleeve_fit_qc: sleeve and seat count mismatch")

    trim_mm = max(preset.min_axial_end_trim_mm, preset.axial_end_trim_voxels * spacing_mm)
    rad_clr_mm = 0.5 * bore_gap_mm
    qc_list: List[SleeveBoreFitQC] = []

    for idx in range(n_sleeves_gp):
        s_md = sleeves_md[idx]
        if type(s_md) is not dict:
            raise GuideSleeveQCError("guide_sleeve_fit_qc: invalid sleeve metadata entry")
        slv_dict = s_md.get("sleeve")
        if type(slv_dict) is not dict:
            raise GuideSleeveQCError("guide_sleeve_fit_qc: missing sleeve geometry metadata")

        inner_d = _coerce_finite_scalar(slv_dict.get("inner_diameter_mm"), allow_zero=False)
        _coerce_finite_scalar(slv_dict.get("outer_diameter_mm"), allow_zero=False)
        height_mm = _coerce_finite_scalar(slv_dict.get("height_mm"), allow_zero=False)
        offset_mm = _coerce_finite_scalar(slv_dict.get("offset_mm"), allow_zero=True)

        axis_arr = _coerce_vec3_array(s_md.get("axis_lps"))
        axis_norm = float(np.linalg.norm(axis_arr))
        if not math.isfinite(axis_norm) or abs(axis_norm - 1.0) > _AXIS_UNIT_TOL:
            raise GuideSleeveQCError("guide_sleeve_fit_qc: sleeve axis_lps must be unit length")
        axis_u = axis_arr / axis_norm
        u_cor = -axis_u  # SleeveGeometrySpec scans apex -> coronal (antiparallel to platform -> apex)

        platform_arr = _coerce_vec3_array(s_md.get("platform_lps"))
        bottom_arr = _coerce_vec3_array(s_md.get("bottom_center_lps"))

        seat_info = _cross_check_seat(seats_guide[idx], seats_gp[idx])
        if seat_info is not None:
            seat_d, chan_d, opening, shoulder = seat_info
            if opening == "coronal":
                z0 = shoulder + trim_mm
                z1 = height_mm - trim_mm
            else:
                z0 = trim_mm
                z1 = shoulder - trim_mm
            outer_ref_mm = seat_d - bore_gap_mm
            inner_ref_mm = chan_d
        else:
            z0 = trim_mm
            z1 = height_mm - trim_mm
            outer_ref_mm = inner_d
            inner_ref_mm = _PLAIN_BORE_VALIDATION_INNER_RATIO * outer_ref_mm

        slab_h = z1 - z0
        if (
            not math.isfinite(z0)
            or not math.isfinite(z1)
            or not math.isfinite(slab_h)
            or z0 < 0.0
            or z1 > height_mm
            or slab_h < preset.min_eval_slab_height_mm
            or inner_ref_mm <= 0.0
            or outer_ref_mm <= inner_ref_mm
        ):
            raise GuideSleeveQCError("guide_sleeve_fit_qc: invalid sleeve evaluation slab or diameter bounds")

        center_arr = bottom_arr + z0 * u_cor
        center_lps = (float(center_arr[0]), float(center_arr[1]), float(center_arr[2]))
        axis_lps = (float(u_cor[0]), float(u_cor[1]), float(u_cor[2]))
        planned_axis_lps = (float(axis_u[0]), float(axis_u[1]), float(axis_u[2]))
        planned_platform_lps = (float(platform_arr[0]), float(platform_arr[1]), float(platform_arr[2]))
        expected_offset_mm = float(offset_mm + z0)

        try:
            spec = _SPEC_CLS(
                sleeve_id=f"SLV-{idx + 1}",
                center_lps=center_lps,
                axis_lps=axis_lps,
                outer_diameter_mm=float(outer_ref_mm),
                inner_diameter_mm=float(inner_ref_mm),
                height_mm=float(slab_h),
                radial_fit_clearance_mm=float(rad_clr_mm),
                min_radial_fit_clearance_mm=prof.min_radial_fit_clearance_mm,
                max_radial_fit_clearance_mm=prof.max_radial_fit_clearance_mm,
                min_surrounding_wall_mm=prof.min_surrounding_wall_mm,
                max_axis_tilt_deg=prof.max_axis_tilt_deg,
                max_axial_offset_mm=prof.max_axial_offset_mm,
            )
            check_si = bool(prof.check_self_intersections and idx == 0)
            qc = _EVAL_SLEEVE_QC(
                vertices,
                faces,
                spec,
                planned_implant_axis_lps=planned_axis_lps,
                planned_platform_lps=planned_platform_lps,
                expected_offset_mm=expected_offset_mm,
                check_self_intersections=check_si,
            )
        except (SleeveFitQCError, ValueError, TypeError):
            raise GuideSleeveQCError("guide_sleeve_fit_qc: sleeve bore fit evaluation failed") from None
        qc_list.append(qc)

    diag = sleeve_bore_fit_diagnostics(qc_list, case_tag=clean_tag, review_graph=review_graph)
    si_scope = "mesh_once" if prof.check_self_intersections else "disabled"
    return {
        "qc_items": tuple(qc_list),
        "diagnostics": diag,
        "profile": profile_name,
        "preset_id": preset.preset_id,
        "preset_source": preset.preset_source,
        "self_intersection_scope": si_scope,
        "fit_reference_semantic": "cad_lip_envelope_estimated",
        "disclaimer_vi": preset.disclaimer_vi,
    }


def _fmt_opt_metric(value: object, fmt: str, unit: str) -> str:
    if value is None or type(value) is not float or not math.isfinite(value):
        return "—"
    return f"{format(value, fmt)}{unit}"


def format_guide_sleeve_qc_status(
    bundle: Optional[Mapping[str, Any]],
    *,
    error_code: Optional[str] = None,
) -> str:
    """Format a plain-text Vietnamese chairside status for Step 7 sleeve pocket/collar QC.

    Explicitly discloses that clearance measures carved-pocket conformance against the
    CAD lip/flange outline (ESTIMATED), never a physical metal-sleeve body fit.
    Fails closed to a static zero-echo ``UNKNOWN (QC_UNAVAILABLE)`` line on any error.
    """
    if bundle is None or error_code is not None or not isinstance(bundle, Mapping):
        return _UNKNOWN_SLEEVE_QC_STATUS

    diag = bundle.get("diagnostics")
    profile = bundle.get("profile")
    preset_source = bundle.get("preset_source")
    disclaimer_vi = bundle.get("disclaimer_vi")
    if (
        type(diag) is not dict
        or type(profile) is not str
        or profile not in _PRESET_PROFILES_KEYS
        or type(preset_source) is not str
        or preset_source not in _ALLOWED_PRESET_SOURCES
    ):
        return _UNKNOWN_SLEEVE_QC_STATUS
    try:
        clean_disclaimer = _validate_preset_disclaimer(disclaimer_vi)
    except GuideSleeveQCError:
        return _UNKNOWN_SLEEVE_QC_STATUS

    overall = diag.get("overall_status")
    if type(overall) is not str or overall not in _ALLOWED_STATUSES:
        return _UNKNOWN_SLEEVE_QC_STATUS

    reasons = diag.get("failure_reasons")
    if not isinstance(reasons, (list, tuple)) or any(
        type(r) is not str or r not in _ALLOWED_REASONS for r in reasons
    ):
        return _UNKNOWN_SLEEVE_QC_STATUS

    badge = "XEM TRƯỚC NHÁP" if profile == "preview" else "BẢN XUẤT"
    min_clr = _fmt_opt_metric(diag.get("min_radial_clearance_mm"), ".3f", "")
    max_clr = _fmt_opt_metric(diag.get("max_radial_clearance_mm"), ".3f", "")
    clr_txt = "—" if min_clr == "—" or max_clr == "—" else f"[{min_clr}..{max_clr}] mm"
    enc_txt = _fmt_opt_metric(diag.get("min_azimuthal_enclosure_deg"), ".1f", "°")
    wall_txt = _fmt_opt_metric(diag.get("min_surrounding_wall_mm"), ".2f", " mm")
    tilt_txt = _fmt_opt_metric(diag.get("max_axis_tilt_deg"), ".2f", "°")
    off_txt = _fmt_opt_metric(diag.get("max_axial_offset_error_mm"), ".3f", " mm")

    lines = [
        f"QC độ khít hốc so với thiết kế CAD (đường bao vành lip) [{badge}]: {overall} · "
        f"ESTIMATED · draft_ai · nguồn {preset_source} · cần bác sĩ xác nhận",
        f"Khe hở xuyên tâm: {clr_txt} · Bao quanh: {enc_txt} · Vách cổ tối thiểu: {wall_txt} · "
        f"Lệch trục/độ sâu: {tilt_txt} / {off_txt}",
    ]
    if reasons:
        lines.append(f"Lý do: {', '.join(reasons)}")
    lines.append(clean_disclaimer)
    return "\n".join(lines)
