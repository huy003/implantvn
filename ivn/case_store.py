"""F01 — Hồ sơ ca: cấu trúc thư mục, nguồn gốc file (hash), quét định danh DICOM, cổng mục đích sử dụng.
WP-01c (giao implementation agent). Hợp đồng: tests/contracts/test_wp01c_case_store.py.

Nguyên tắc:
- Mọi thao tác đường dẫn dùng ``pathlib.Path`` (tương thích Windows và macOS).
- File gốc copy vào ``raw/`` là bất biến; ``raw/manifest.json`` lưu SHA-256; không ghi đường dẫn
  thư mục bên ngoài của máy phòng khám vào manifest/log (tránh lộ tên bệnh nhân trong đường dẫn).
- ``audit.log`` ghi dạng JSONL append-only.
- ``.case_salt`` lưu salt bí mật 32 byte cục bộ theo ca (chỉ trên máy trạm, không ghi vào
  ``raw/manifest.json`` hay ``audit.log``) để tính HMAC-SHA256 cho ``original_name_sha256``.
- ``scan_dicom_identifiers`` không bao giờ in giá trị định danh thô (PHI) ra kết quả hay log.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import math
import os
import re
import secrets
import shutil
from datetime import datetime, timezone
from pathlib import Path

import pydicom

from ivn.atomic_io import atomic_replace_with_retry
from ivn.catalog import CatalogError, CatalogReview, review_catalog
from ivn.phi_f06_guard import has_explicit_phi_text as _guard_has_explicit_phi_text

SOURCE_KINDS = ("cbct_dicom", "pano", "ios_upper", "ios_lower", "bite")
PANO_SOURCES = ("radiograph", "cbct_reconstruction")
CASE_SALT_FILENAME = ".case_salt"
DEFAULT_KB_FILENAME = "ekb.jsonl"

_CASE_ID_RE = re.compile(r"\AIVN-[A-Z0-9]+(?:-[A-Z0-9]+)*\Z")
_MAX_CASE_REF_LEN = 64
_CASE_SUBDIRS = ("raw", "derived", "plan", "exports")
_CASE_SALT_BYTES = 32
_CASE_SALT_HEX_RE = re.compile(r"\A[0-9a-fA-F]{64}\Z")
_CASE_SALT_MAX_FILE_BYTES = 256
_KB_FILENAME_RE = re.compile(r"\A[A-Za-z0-9][A-Za-z0-9._-]{0,127}\Z")
_HASH_CHUNK_BYTES = 1 << 20
_SHA256_HEX_RE = re.compile(r"\A[0-9a-fA-F]{64}\Z")
_MANIFEST_HMAC_FIELD = "manifest_hmac_sha256"
_MANIFEST_HMAC_DOMAIN = b"ivn-manifest-v1:"
_DICOM_DEFER_SIZE = 65536
_COMPOUND_EXTS = (".nii.gz",)
_RECOGNIZED_FORMAT_EXTS = frozenset({
    ".dcm",
    ".dicom",
    ".ima",
    ".nii",
    ".nii.gz",
    ".nrrd",
    ".mha",
    ".mhd",
    ".stl",
    ".ply",
    ".obj",
    ".vtp",
    ".vtk",
    ".png",
    ".jpg",
    ".jpeg",
    ".tif",
    ".tiff",
    ".bmp",
    ".json",
    ".bin",
})

# Quy ước tên file/thư mục DICOM hợp lệ (không chứa họ tên/định danh bệnh nhân).
_DICOM_ALLOWED_EXTS = frozenset({"", ".dcm", ".dicom", ".ima"})
_DICOM_SLICE_INDEX_RE = re.compile(r"^\d{1,6}$")
_DICOM_DOTTED_UID_RE = re.compile(r"^[0-2](?:\.\d+){3,}$")
_DICOM_HEX_RE = re.compile(
    r"^(?:[0-9a-fA-F]{32}|(?=[0-9a-fA-F]{16,}\Z)(?=.*[a-fA-F])[0-9a-fA-F]{16,}|"
    r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12})$"
)
_DICOM_PREFIX_INDEX_RE = re.compile(
    r"^(?:im|img|image|ct|cbct|mr|dcm|dicom|slice|sl|frame|f|i|s)(?:[_-]?\d+)+$",
    re.IGNORECASE,
)
_DICOM_COMPOUND_INDEX_RE = re.compile(
    r"^(?:ser|series|study|st|s)[_-]?\d+[_-]+(?:im|img|image|slice|sl|frame|i)[_-]?\d+$",
    re.IGNORECASE,
)
_DICOM_DIR_CANONICAL_RE = re.compile(
    r"^(?:dicom|dcm|cbct|ct|mr|series|ser|slices|slice|images|imgs|img|raw|data)(?:[_-]?\d+)*$",
    re.IGNORECASE,
)

# Thẻ DICOM chỉ được phép rỗng hoặc khớp chính xác case_id ẩn danh.
_CASE_ID_MATCH_TAGS = frozenset({"PatientName", "PatientID"})
_CASE_ID_MATCH_NUMERIC = {
    (0x0010, 0x0010): "PatientName",
    (0x0010, 0x0020): "PatientID",
}
_PIXEL_DATA_TAGS = frozenset({
    (0x7FE0, 0x0008),  # FloatPixelData
    (0x7FE0, 0x0009),  # DoubleFloatPixelData
    (0x7FE0, 0x0010),  # PixelData
})

# Thẻ định danh bệnh nhân / cơ sở / bác sĩ / thiết bị / mốc thời gian theo DICOM PS3.15 Basic Profile.
_FORBIDDEN_IDENTIFIER_TAGS = frozenset({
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
    "StudyID",
    "StudyDate",
    "SeriesDate",
    "AcquisitionDate",
    "ContentDate",
    "StudyTime",
    "SeriesTime",
    "AcquisitionTime",
    "ContentTime",
})

# Numeric DICOM PS3.15 Table E.1-1 Basic Application Level Confidentiality Profile actions.
# Keyed by (group, element) so unlisted or explicit-VR attributes are caught without relying on keyword tables.
_PS315_NUMERIC_TAG_ACTIONS: dict[tuple[int, int], str] = {
    # File Meta
    (0x0002, 0x0016): "X",      # SourceApplicationEntityTitle
    # Group 0008 — Dates/Times/Facility/Physicians/Accession/Comments
    (0x0008, 0x0014): "U",      # InstanceCreatorUID
    (0x0008, 0x0020): "Z",      # StudyDate
    (0x0008, 0x0021): "X/D",    # SeriesDate
    (0x0008, 0x0022): "X/Z",    # AcquisitionDate
    (0x0008, 0x0023): "Z/D",    # ContentDate
    (0x0008, 0x0024): "X",      # OverlayDate
    (0x0008, 0x0025): "X",      # CurveDate
    (0x0008, 0x002A): "X/D",    # AcquisitionDateTime
    (0x0008, 0x0030): "Z",      # StudyTime
    (0x0008, 0x0031): "X/D",    # SeriesTime
    (0x0008, 0x0032): "X/Z",    # AcquisitionTime
    (0x0008, 0x0033): "Z/D",    # ContentTime
    (0x0008, 0x0034): "X",      # OverlayTime
    (0x0008, 0x0035): "X",      # CurveTime
    (0x0008, 0x0050): "Z",      # AccessionNumber
    (0x0008, 0x0051): "X",      # IssuerOfAccessionNumberSequence
    (0x0008, 0x0080): "X/Z/D",  # InstitutionName
    (0x0008, 0x0081): "X",      # InstitutionAddress
    (0x0008, 0x0082): "X/Z/D",  # InstitutionCodeSequence
    (0x0008, 0x0090): "Z",      # ReferringPhysicianName
    (0x0008, 0x0092): "X",      # ReferringPhysicianAddress
    (0x0008, 0x0094): "X",      # ReferringPhysicianTelephoneNumbers
    (0x0008, 0x0096): "X",      # ReferringPhysicianIdentificationSequence
    (0x0008, 0x009C): "Z",      # ConsultingPhysicianName
    (0x0008, 0x009D): "X",      # ConsultingPhysicianIdentificationSequence
    (0x0008, 0x1010): "X/Z/D",  # StationName
    (0x0008, 0x1030): "X",      # StudyDescription
    (0x0008, 0x1040): "X",      # InstitutionalDepartmentName
    (0x0008, 0x1041): "X",      # InstitutionalDepartmentTypeCodeSequence
    (0x0008, 0x1048): "X",      # PhysiciansOfRecord
    (0x0008, 0x1049): "X",      # PhysiciansOfRecordIdentificationSequence
    (0x0008, 0x1050): "X",      # PerformingPhysicianName
    (0x0008, 0x1052): "X",      # PerformingPhysicianIdentificationSequence
    (0x0008, 0x1060): "X",      # NameOfPhysiciansReadingStudy
    (0x0008, 0x1062): "X",      # PhysiciansReadingStudyIdentificationSequence
    (0x0008, 0x1070): "X/Z/D",  # OperatorsName
    (0x0008, 0x1072): "X/D",    # OperatorIdentificationSequence
    (0x0008, 0x1080): "X",      # AdmittingDiagnosesDescription
    (0x0008, 0x1084): "X",      # AdmittingDiagnosesCodeSequence
    (0x0008, 0x2111): "X",      # DerivationDescription
    (0x0008, 0x4000): "X",      # IdentifyingComments
    # Group 0010 — Patient Identification & Demographics
    (0x0010, 0x0021): "X",      # IssuerOfPatientID
    (0x0010, 0x0024): "X",      # IssuerOfPatientIDQualifiersSequence
    (0x0010, 0x0030): "Z",      # PatientBirthDate
    (0x0010, 0x0032): "X",      # PatientBirthTime
    (0x0010, 0x0033): "X",      # PatientBirthDateInAlternativeCalendar
    (0x0010, 0x0034): "X",      # PatientDeathDateInAlternativeCalendar
    (0x0010, 0x0035): "X",      # PatientAlternativeCalendar
    (0x0010, 0x0040): "Z",      # PatientSex
    (0x0010, 0x0050): "X",      # PatientInsurancePlanCodeSequence
    (0x0010, 0x0101): "X",      # PatientPrimaryLanguageCodeSequence
    (0x0010, 0x0102): "X",      # PatientPrimaryLanguageModifierCodeSequence
    (0x0010, 0x1000): "X",      # OtherPatientIDs
    (0x0010, 0x1001): "X",      # OtherPatientNames
    (0x0010, 0x1002): "X",      # OtherPatientIDsSequence
    (0x0010, 0x1005): "X",      # PatientBirthName
    (0x0010, 0x1010): "X",      # PatientAge
    (0x0010, 0x1020): "X",      # PatientSize
    (0x0010, 0x1030): "X",      # PatientWeight
    (0x0010, 0x1040): "X",      # PatientAddress
    (0x0010, 0x1050): "X",      # InsurancePlanIdentification
    (0x0010, 0x1060): "X",      # PatientMotherBirthName
    (0x0010, 0x1080): "X",      # MilitaryRank
    (0x0010, 0x1081): "X",      # BranchOfService
    (0x0010, 0x1090): "X",      # MedicalRecordLocator
    (0x0010, 0x1091): "X",      # ReferencedPatientPhotoSequence
    (0x0010, 0x2000): "X",      # MedicalAlerts
    (0x0010, 0x2110): "X",      # Allergies
    (0x0010, 0x2150): "X",      # CountryOfResidence
    (0x0010, 0x2152): "X",      # RegionOfResidence
    (0x0010, 0x2154): "X",      # PatientTelephoneNumbers
    (0x0010, 0x2155): "X",      # PatientTelecomInformation
    (0x0010, 0x2160): "X",      # EthnicGroup
    (0x0010, 0x2180): "X",      # Occupation
    (0x0010, 0x21A0): "X",      # SmokingStatus
    (0x0010, 0x21B0): "X",      # AdditionalPatientHistory
    (0x0010, 0x21C0): "X",      # PregnancyStatus
    (0x0010, 0x21D0): "X",      # LastMenstrualDate
    (0x0010, 0x21F0): "X",      # PatientReligiousPreference
    (0x0010, 0x2203): "X/Z",    # PatientSexNeutered
    (0x0010, 0x2297): "X",      # ResponsiblePerson
    (0x0010, 0x2299): "X",      # ResponsibleOrganization
    (0x0010, 0x4000): "X",      # PatientComments
    # Group 0018 — Device Serial / Hardware IDs / Comments
    (0x0018, 0x1000): "X/Z/D",  # DeviceSerialNumber
    (0x0018, 0x1002): "U",      # DeviceUID
    (0x0018, 0x1004): "X",      # PlateID
    (0x0018, 0x1005): "X",      # GeneratorID
    (0x0018, 0x1007): "X",      # CassetteID
    (0x0018, 0x1008): "X",      # GantryID
    (0x0018, 0x100A): "X",      # UDISequence
    (0x0018, 0x1030): "X",      # ProtocolName
    (0x0018, 0x4000): "X",      # AcquisitionComments
    (0x0018, 0xA003): "X",      # ContributionDescription
    # Group 0020 — StudyID / ImageComments
    (0x0020, 0x0010): "Z",      # StudyID
    (0x0020, 0x4000): "X",      # ImageComments
    # Group 0032 & 0038 — Requesting / Admission / Visit / Location
    (0x0032, 0x1020): "X",      # ScheduledStudyLocation
    (0x0032, 0x1021): "X",      # ScheduledStudyLocationAETitle
    (0x0032, 0x1032): "X",      # RequestingPhysician
    (0x0032, 0x1033): "X",      # RequestingService
    (0x0032, 0x1060): "X",      # RequestedProcedureDescription
    (0x0032, 0x4000): "X",      # StudyComments
    (0x0038, 0x0010): "X",      # AdmissionID
    (0x0038, 0x0011): "X",      # IssuerOfAdmissionID
    (0x0038, 0x0014): "X",      # IssuerOfAdmissionIDSequence
    (0x0038, 0x0020): "X",      # AdmittingDate
    (0x0038, 0x0021): "X",      # AdmittingTime
    (0x0038, 0x0300): "X",      # CurrentPatientLocation
    (0x0038, 0x0400): "X",      # PatientInstitutionResidence
    (0x0038, 0x4000): "X",      # VisitComments
    # Group 0040 — Procedure / Order / Verifying / SR PersonName
    (0x0040, 0x0001): "X",      # ScheduledStationAETitle
    (0x0040, 0x0002): "X",      # ScheduledProcedureStepStartDate
    (0x0040, 0x0003): "X",      # ScheduledProcedureStepStartTime
    (0x0040, 0x0004): "X",      # ScheduledProcedureStepEndDate
    (0x0040, 0x0005): "X",      # ScheduledProcedureStepEndTime
    (0x0040, 0x0006): "X",      # ScheduledPerformingPhysicianName
    (0x0040, 0x0007): "X",      # ScheduledProcedureStepDescription
    (0x0040, 0x0009): "X",      # ScheduledProcedureStepID
    (0x0040, 0x000B): "X",      # ScheduledPerformingPhysicianIdentificationSequence
    (0x0040, 0x0010): "X",      # ScheduledStationName
    (0x0040, 0x0011): "X",      # ScheduledProcedureStepLocation
    (0x0040, 0x0241): "X",      # PerformedStationAETitle
    (0x0040, 0x0242): "X",      # PerformedStationGeographicLocationCodeSequence
    (0x0040, 0x0243): "X",      # PerformedStationName
    (0x0040, 0x0244): "X",      # PerformedProcedureStepStartDate
    (0x0040, 0x0245): "X",      # PerformedProcedureStepStartTime
    (0x0040, 0x0250): "X",      # PerformedProcedureStepEndDate
    (0x0040, 0x0251): "X",      # PerformedProcedureStepEndTime
    (0x0040, 0x0253): "X",      # PerformedProcedureStepID
    (0x0040, 0x0254): "X",      # PerformedProcedureStepDescription
    (0x0040, 0x0275): "X",      # RequestAttributesSequence
    (0x0040, 0x0280): "X",      # CommentsOnThePerformedProcedureStep
    (0x0040, 0x1001): "X",      # RequestedProcedureID
    (0x0040, 0x1002): "X",      # ReasonForTheRequestedProcedure
    (0x0040, 0x1004): "X",      # PatientTransportArrangements
    (0x0040, 0x1005): "X",      # RequestedProcedureLocation
    (0x0040, 0x1010): "X",      # NamesOfIntendedRecipientsOfResults
    (0x0040, 0x1011): "X",      # IntendedRecipientsOfResultsIdentificationSequence
    (0x0040, 0x1101): "D",      # PersonIdentificationCodeSequence
    (0x0040, 0x1102): "X",      # PersonAddress
    (0x0040, 0x1103): "X",      # PersonTelephoneNumbers
    (0x0040, 0x1104): "X",      # PersonTelecomInformation
    (0x0040, 0x1400): "X",      # RequestedProcedureComments
    (0x0040, 0x2004): "X",      # IssueDateOfImagingServiceRequest
    (0x0040, 0x2005): "X",      # IssueTimeOfImagingServiceRequest
    (0x0040, 0x2008): "X",      # OrderEnteredBy
    (0x0040, 0x2009): "X",      # OrderEntererLocation
    (0x0040, 0x2010): "X",      # OrderCallbackPhoneNumber
    (0x0040, 0x2011): "X",      # OrderCallbackTelecomInformation
    (0x0040, 0x2016): "Z",      # PlacerOrderNumberImagingServiceRequest
    (0x0040, 0x2017): "Z",      # FillerOrderNumberImagingServiceRequest
    (0x0040, 0x2400): "X",      # ImagingServiceRequestComments
    (0x0040, 0x3001): "X",      # ConfidentialityConstraintOnPatientDataDescription
    (0x0040, 0x4023): "U",      # ReferencedGeneralPurposeScheduledProcedureStepTransactionUID
    (0x0040, 0x4025): "X",      # ScheduledStationNameCodeSequence
    (0x0040, 0x4027): "X",      # ScheduledStationGeographicLocationCodeSequence
    (0x0040, 0x4028): "X",      # PerformedStationNameCodeSequence
    (0x0040, 0x4030): "X",      # PerformedStationGeographicLocationCodeSequence
    (0x0040, 0x4034): "X",      # ScheduledHumanPerformersSequence
    (0x0040, 0x4035): "X",      # ActualHumanPerformersSequence
    (0x0040, 0x4036): "X",      # HumanPerformerOrganization
    (0x0040, 0x4037): "X",      # HumanPerformerName
    (0x0040, 0xA027): "X",      # VerifyingOrganization
    (0x0040, 0xA030): "D",      # VerificationDateTime
    (0x0040, 0xA032): "X/D",    # ObservationDateTime
    (0x0040, 0xA073): "D",      # VerifyingObserverSequence
    (0x0040, 0xA075): "D",      # VerifyingObserverName
    (0x0040, 0xA078): "X",      # AuthorObserverSequence
    (0x0040, 0xA07A): "X",      # ParticipantSequence
    (0x0040, 0xA07C): "X",      # CustodialOrganizationSequence
    (0x0040, 0xA088): "Z",      # VerifyingObserverIdentificationCodeSequence
    (0x0040, 0xA123): "D",      # PersonName
    (0x0040, 0xA124): "U",      # UID
    (0x0040, 0xA160): "D",      # TextValue (SR ContentSequence free-text narrative)
    (0x0040, 0xA171): "U",      # ObservationUID
    (0x0040, 0xA172): "U",      # ReferencedObservationUIDTrial
    (0x0040, 0xA352): "X",      # VerbalSourceTrial
    (0x0040, 0xA353): "X",      # AddressTrial
    (0x0040, 0xA354): "X",      # TelephoneNumberTrial
    (0x0040, 0xA358): "X",      # VerbalSourceIdentifierCodeSequenceTrial
    # Group 0042 — Encapsulated Document Titles / Identifiers
    (0x0042, 0x0010): "X",      # DocumentTitle
    (0x0042, 0x0014): "X",      # HL7InstanceIdentifier
    # Group 0070 / 0400 / 300E / 4008 — Presentation / Original Attributes / Review / Interpretation
    (0x0070, 0x0082): "X",      # PresentationCreationDate
    (0x0070, 0x0083): "X",      # PresentationCreationTime
    (0x0070, 0x0084): "Z/D",    # ContentCreatorsName
    (0x0070, 0x0086): "X",      # ContentCreatorsIdentificationCodeSequence
    (0x0400, 0x0550): "X",      # ModifiedAttributesSequence
    (0x0400, 0x0561): "X",      # OriginalAttributesSequence
    (0x300E, 0x0004): "Z",      # ReviewDate
    (0x300E, 0x0005): "Z",      # ReviewTime
    (0x300E, 0x0008): "Z",      # ReviewerName
    (0x4008, 0x010A): "X",      # InterpretationTranscriber
    (0x4008, 0x010B): "X",      # InterpretationText
    (0x4008, 0x010C): "X",      # InterpretationAuthor
    (0x4008, 0x0111): "X",      # InterpretationApproverSequence
    (0x4008, 0x0114): "X",      # PhysicianApprovingInterpretation
    (0x4008, 0x0115): "X",      # InterpretationDiagnosisDescription
    (0x4008, 0x0118): "X",      # ResultsDistributionListSequence
    (0x4008, 0x0119): "X",      # DistributionName
    (0x4008, 0x011A): "X",      # DistributionAddress
    (0x4008, 0x0202): "X",      # InterpretationIdIssuer
    (0x4008, 0x0300): "X",      # Impressions
    (0x4008, 0x4000): "X",      # ResultsComments
}

_OPAQUE_CONTAINER_TAGS: dict[tuple[int, int], str] = {
    (0x0400, 0x0500): "EncryptedAttributesSequence",
    (0xFFFA, 0xFFFA): "DigitalSignaturesSequence",
    (0x0088, 0x0200): "IconImageSequence",
}
_OPAQUE_BINARY_VRS = frozenset({"OB", "OW", "OB or OW", "OF", "OD", "OL", "OV", "UN"})
_FREE_TEXT_VRS = frozenset({"LO", "LT", "SH", "ST", "UC", "UT", "AE"})
_SYNTHETIC_SERIES_DISCLAIMER_RE = re.compile(r"\bnot\s+patient\s+data\b", re.IGNORECASE)
_OPAQUE_PAYLOAD_SUBTAGS: dict[tuple[int, int], str] = {
    (0x0042, 0x0011): "EncapsulatedDocument",
    (0x0400, 0x0115): "CertificateOfSigner",
    (0x0400, 0x0120): "Signature",
    (0x0400, 0x0310): "CertifiedTimestamp",
    (0x0400, 0x0404): "MAC",
    (0x0400, 0x0520): "EncryptedContent",
}


class CaseError(Exception):
    pass


def _no_duplicate_object_pairs(pairs: list[tuple[str, object]]) -> dict[str, object]:
    out: dict[str, object] = {}
    for key, val in pairs:
        if key in out:
            raise CaseError("JSON chứa khóa trùng lặp không hợp lệ")
        out[key] = val
    return out


def _reject_json_constant(_token: str) -> object:
    raise CaseError("JSON chứa hằng số không chuẩn RFC 8259 (NaN/Infinity)")


def _strict_json_float(token: str) -> float:
    val = float(token)
    if not math.isfinite(val):
        raise CaseError("JSON chứa số thực vượt ngưỡng hữu hạn float64")
    return val


def _strict_json_loads(raw_text: str) -> object:
    return json.loads(
        raw_text,
        object_pairs_hook=_no_duplicate_object_pairs,
        parse_constant=_reject_json_constant,
        parse_float=_strict_json_float,
    )


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _validate_case_id(case_id: object) -> str:
    if not isinstance(case_id, str) or not _CASE_ID_RE.fullmatch(case_id):
        raise CaseError(
            f"case_id không hợp lệ (phải khớp dạng IVN-[A-Z0-9-]+, không chứa tên bệnh nhân): {case_id!r}"
        )
    return case_id


def _append_audit(case_dir: Path, event: str, payload: dict) -> None:
    if case_dir.is_symlink():
        raise CaseError("Từ chối ghi audit.log trong thư mục ca là symlink")
    audit_path = case_dir / "audit.log"
    if audit_path.is_symlink():
        raise CaseError("Từ chối symlink cho audit.log")
    if audit_path.exists() and not audit_path.is_file():
        raise CaseError("Đường dẫn audit.log không phải file thường")
    record = {"t": _utc_now_iso(), "event": event, **payload}
    try:
        serialized = json.dumps(record, ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError):
        raise CaseError("Không thể tuần tự hóa bản ghi audit.log chuẩn RFC 8259") from None
    with audit_path.open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(serialized + "\n")


def _atomic_write_json(path: Path, data: dict) -> None:
    if path.is_symlink() or path.parent.is_symlink():
        raise CaseError("Từ chối ghi JSON qua symlink")
    try:
        serialized = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)
    except (TypeError, ValueError):
        raise CaseError("Không thể tuần tự hóa JSON chuẩn RFC 8259") from None
    tmp_path = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    if tmp_path.is_symlink():
        raise CaseError("Từ chối ghi file tạm JSON qua symlink")
    try:
        tmp_path.write_text(serialized + "\n", encoding="utf-8")
        atomic_replace_with_retry(tmp_path, path)
    except BaseException:
        # Never leak ``.<name>.tmp.<pid>`` when the write or the replace fails.
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(_HASH_CHUNK_BYTES)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _hmac_sha256_text(salt_bytes: bytes, text: str) -> str:
    return hmac.new(salt_bytes, text.encode("utf-8"), hashlib.sha256).hexdigest()


def _create_case_salt(case_dir: Path) -> None:
    """Tạo salt bí mật 32 byte cục bộ cho ca tại ``<case_dir>/.case_salt`` (0o600 trên POSIX)."""
    salt_hex = secrets.token_hex(_CASE_SALT_BYTES)
    salt_path = case_dir / CASE_SALT_FILENAME
    if os.name == "posix":
        fd = os.open(str(salt_path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        try:
            fh = os.fdopen(fd, "w", encoding="utf-8", newline="\n")
        except Exception:
            os.close(fd)
            raise
        with fh:
            fh.write(salt_hex + "\n")
        os.chmod(salt_path, 0o600)
    else:
        with salt_path.open("x", encoding="utf-8", newline="\n") as fh:
            fh.write(salt_hex + "\n")


def _load_case_salt(case_dir: Path) -> bytes:
    """Đọc salt bí mật cục bộ của ca từ ``<case_dir>/.case_salt``. Fail closed nếu thiếu/hỏng."""
    cdir = Path(case_dir)
    if not cdir.is_dir():
        raise CaseError("Thư mục ca không tồn tại")
    salt_path = cdir / CASE_SALT_FILENAME
    if salt_path.is_symlink():
        raise CaseError("Từ chối symlink cho file salt bí mật của ca (.case_salt)")
    if not salt_path.is_file():
        raise CaseError("Thiếu file salt bí mật của ca (.case_salt)")
    try:
        size = salt_path.stat().st_size
    except OSError as exc:
        raise CaseError(f"Không kiểm tra được file salt bí mật của ca: {exc}") from exc
    if size == 0 or size > _CASE_SALT_MAX_FILE_BYTES:
        raise CaseError("File salt bí mật của ca (.case_salt) rỗng hoặc kích thước bất thường")
    try:
        raw = salt_path.read_text(encoding="utf-8").strip()
    except UnicodeDecodeError:
        raise CaseError("Không giải mã được UTF-8 cho file salt bí mật của ca (.case_salt)") from None
    except OSError:
        raise CaseError("Không đọc được file salt bí mật của ca (.case_salt)") from None
    if not _CASE_SALT_HEX_RE.fullmatch(raw):
        raise CaseError("File salt bí mật của ca (.case_salt) bị hỏng (phải gồm đúng 64 ký tự hex)")
    return bytes.fromhex(raw)


def compute_original_name_hash(case_dir: Path, name: str) -> str:
    """Tính HMAC-SHA256 cho tên file/thư mục gốc bằng salt bí mật cục bộ của ca (.case_salt)."""
    if not isinstance(case_dir, (str, os.PathLike)):
        raise CaseError(f"case_dir phải là đường dẫn hợp lệ, không nhận {type(case_dir).__name__}")
    if isinstance(case_dir, str) and not case_dir.strip():
        raise CaseError("case_dir không được là chuỗi rỗng")
    if not isinstance(name, str) or not name:
        raise CaseError("name phải là chuỗi không rỗng")
    salt_bytes = _load_case_salt(Path(case_dir))
    return _hmac_sha256_text(salt_bytes, name)


def case_knowledge_base_path(case_dir: Path, *, filename: str = DEFAULT_KB_FILENAME) -> Path:
    """Trả đường dẫn kho tri thức ``<case_dir>/plan/<filename>`` sau khi kiểm tra hợp lệ.

    Fail closed (CaseError) nếu ``case_dir`` không mang mã ca ``IVN-...`` hợp lệ (<=64 ký tự),
    thiếu thư mục ``plan/``, là symlink, hoặc ``filename`` vượt ra ngoài ``plan/``.
    """
    if not isinstance(case_dir, (str, os.PathLike)):
        raise CaseError(f"case_dir phải là đường dẫn hợp lệ, không nhận {type(case_dir).__name__}")
    if isinstance(case_dir, str) and not case_dir.strip():
        raise CaseError("case_dir không được là chuỗi rỗng")
    if not isinstance(filename, str) or not _KB_FILENAME_RE.fullmatch(filename):
        raise CaseError(
            "Tên file kho tri thức không hợp lệ (chỉ nhận tên file đơn [A-Za-z0-9._-] trong plan/)"
        )

    cdir = Path(case_dir)
    if cdir.is_symlink():
        raise CaseError("Từ chối symlink làm thư mục ca")
    if not cdir.is_dir():
        raise CaseError("Thư mục ca không tồn tại")

    cdir_resolved = cdir.resolve()
    cid = cdir_resolved.name
    if not _CASE_ID_RE.fullmatch(cid) or len(cid) > _MAX_CASE_REF_LEN:
        raise CaseError(
            "Tên thư mục ca không hợp lệ (phải khớp dạng IVN-[A-Z0-9-]+ và <=64 ký tự, không chứa tên bệnh nhân)"
        )
    if cdir.name not in ("", ".", ".."):
        if not _CASE_ID_RE.fullmatch(cdir.name) or len(cdir.name) > _MAX_CASE_REF_LEN:
            raise CaseError(
                "Tên thư mục ca không hợp lệ (phải khớp dạng IVN-[A-Z0-9-]+ và <=64 ký tự, không chứa tên bệnh nhân)"
            )
        base_dir = cdir
    else:
        base_dir = cdir_resolved

    plan_dir = base_dir / "plan"
    if plan_dir.is_symlink():
        raise CaseError("Từ chối symlink cho thư mục plan/")
    if not plan_dir.is_dir():
        raise CaseError("Thư mục ca thiếu thư mục con bắt buộc 'plan/'")

    plan_resolved = plan_dir.resolve()
    target = plan_dir / filename
    if target.is_symlink():
        raise CaseError("Từ chối symlink cho file kho tri thức")
    if target.exists() and target.is_dir():
        raise CaseError("Đường dẫn kho tri thức không được là thư mục")
    target_resolved = (plan_resolved / filename).resolve()
    try:
        rel = target_resolved.relative_to(plan_resolved)
    except ValueError as exc:
        raise CaseError("Đường dẫn kho tri thức vượt ra ngoài plan/") from exc
    if len(rel.parts) != 1 or target_resolved.parent != plan_resolved:
        raise CaseError("Đường dẫn kho tri thức phải nằm trực tiếp trong plan/")

    return target


def _safe_ext(path: Path) -> str:
    """Trả phần mở rộng chuẩn y khoa/mesh chữ thường an toàn; '' nếu không có hậu tố, '.bin' nếu hậu tố lạ."""
    name_lower = path.name.lower()
    for compound in _COMPOUND_EXTS:
        if name_lower.endswith(compound):
            return compound
    ext = path.suffix.lower()
    if not ext:
        return ""
    if ext in _RECOGNIZED_FORMAT_EXTS:
        return ext
    return ".bin"


def _is_canonical_dicom_dirname(name: str) -> bool:
    if not name or not name.isascii() or any(ch.isspace() for ch in name):
        return False
    return bool(
        _DICOM_SLICE_INDEX_RE.fullmatch(name)
        or _DICOM_DOTTED_UID_RE.fullmatch(name)
        or _DICOM_HEX_RE.fullmatch(name)
        or _DICOM_DIR_CANONICAL_RE.fullmatch(name)
    )


def _is_canonical_dicom_filename(name: str) -> bool:
    if not name or not name.isascii() or any(ch.isspace() for ch in name):
        return False
    if name.upper() == "DICOMDIR":
        return True
    if _DICOM_DOTTED_UID_RE.fullmatch(name):
        return True
    p = Path(name)
    ext = p.suffix.lower()
    if ext not in _DICOM_ALLOWED_EXTS:
        return False
    stem = p.stem if ext else name
    if not stem:
        return False
    return bool(
        _DICOM_SLICE_INDEX_RE.fullmatch(stem)
        or _DICOM_DOTTED_UID_RE.fullmatch(stem)
        or _DICOM_HEX_RE.fullmatch(stem)
        or _DICOM_PREFIX_INDEX_RE.fullmatch(stem)
        or _DICOM_COMPOUND_INDEX_RE.fullmatch(stem)
    )


def _resolve_inside(base_dir: Path, rel_path: str) -> Path:
    if not isinstance(rel_path, str) or not rel_path.strip():
        raise CaseError(f"stored_path không hợp lệ: {rel_path!r}")
    rel = Path(rel_path)
    if rel.is_absolute():
        raise CaseError(f"stored_path không được là đường dẫn tuyệt đối: {rel_path!r}")
    base_resolved = base_dir.resolve()
    target = (base_resolved / rel).resolve()
    try:
        target.relative_to(base_resolved)
    except ValueError as exc:
        raise CaseError(f"stored_path vượt ra ngoài thư mục ca: {rel_path!r}") from exc
    return target


def _manifest_canonical_bytes(manifest: dict) -> bytes:
    core = {k: v for k, v in manifest.items() if k != _MANIFEST_HMAC_FIELD}
    try:
        return json.dumps(
            core, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
        ).encode("utf-8")
    except (TypeError, ValueError):
        raise CaseError("raw/manifest.json chứa giá trị không chuẩn RFC 8259") from None


def _manifest_sha256(manifest: dict) -> str:
    return hashlib.sha256(_manifest_canonical_bytes(manifest)).hexdigest()


def _manifest_hmac_sha256(salt_bytes: bytes, manifest: dict) -> str:
    return hmac.new(salt_bytes, _MANIFEST_HMAC_DOMAIN + _manifest_canonical_bytes(manifest), hashlib.sha256).hexdigest()


def _seal_manifest(manifest: dict, salt_bytes: bytes) -> tuple[dict, str, str]:
    sealed = {k: v for k, v in manifest.items() if k != _MANIFEST_HMAC_FIELD}
    m_sha = _manifest_sha256(sealed)
    m_hmac = _manifest_hmac_sha256(salt_bytes, sealed)
    sealed[_MANIFEST_HMAC_FIELD] = m_hmac
    return sealed, m_sha, m_hmac


def _load_manifest(case_dir: Path) -> dict:
    manifest_path = case_dir / "raw" / "manifest.json"
    if manifest_path.is_symlink():
        raise CaseError("Từ chối symlink cho raw/manifest.json")
    if not manifest_path.is_file():
        raise CaseError("Thiếu raw/manifest.json trong thư mục ca")
    try:
        data = _strict_json_loads(manifest_path.read_text(encoding="utf-8"))
    except CaseError:
        raise
    except UnicodeDecodeError:
        raise CaseError("Không giải mã được UTF-8 cho raw/manifest.json") from None
    except (OSError, json.JSONDecodeError, ValueError):
        raise CaseError("Không đọc được hoặc JSON hỏng trong raw/manifest.json") from None
    if not isinstance(data, dict) or not isinstance(data.get("sources"), list):
        raise CaseError("Cấu trúc raw/manifest.json không hợp lệ (thiếu danh sách 'sources')")
    return data


def compute_manifest_sha256(case_dir: Path) -> str:
    """Tính SHA-256 chuẩn hóa của raw/manifest.json (không gồm chữ ký HMAC) để ghim làm neo tin cậy ngoài."""
    if not isinstance(case_dir, (str, os.PathLike)):
        raise CaseError(f"case_dir phải là đường dẫn hợp lệ, không nhận {type(case_dir).__name__}")
    cdir = Path(case_dir)
    if cdir.is_symlink() or not cdir.is_dir():
        raise CaseError("Thư mục ca không tồn tại hoặc là symlink")
    manifest = _load_manifest(cdir)
    return _manifest_sha256(manifest)


def create_case(root: Path, case_id: str) -> Path:
    """Tạo cấu trúc thư mục hồ sơ ca ẩn danh mới. Fail closed nếu ca đã tồn tại hoặc ID không hợp lệ."""
    cid = _validate_case_id(case_id)
    root_path = Path(root)
    root_path.mkdir(parents=True, exist_ok=True)
    case_dir = root_path / cid
    if case_dir.exists():
        raise CaseError(f"Hồ sơ ca đã tồn tại, từ chối ghi đè: {cid}")

    try:
        case_dir.mkdir(exist_ok=False)
    except FileExistsError as exc:
        raise CaseError(f"Hồ sơ ca đã tồn tại, từ chối ghi đè: {cid}") from exc

    for sub in _CASE_SUBDIRS:
        (case_dir / sub).mkdir()

    _create_case_salt(case_dir)
    salt_bytes = _load_case_salt(case_dir)
    sealed_manifest, manifest_sha, manifest_hmac = _seal_manifest(
        {"case_id": cid, "created_at": _utc_now_iso(), "sources": []},
        salt_bytes,
    )
    _atomic_write_json(case_dir / "raw" / "manifest.json", sealed_manifest)
    _append_audit(
        case_dir,
        "create_case",
        {
            "case_id": cid,
            "manifest_sha256": manifest_sha,
            "manifest_hmac_sha256": manifest_hmac,
        },
    )
    return case_dir


def _copy_directory_source(src_dir: Path, dest_dir: Path, salt_bytes: bytes) -> tuple[list[dict], str, int, int]:
    if dest_dir.exists():
        raise CaseError(f"Thư mục nguồn đã tồn tại trong raw/, từ chối ghi đè: {dest_dir.name}")
    src_files: list[Path] = []
    suspicious_dirs: set[str] = set()
    for p in sorted(src_dir.rglob("*")):
        if p.is_symlink():
            raise CaseError("Từ chối symlink trong thư mục nguồn")
        if p.is_dir():
            rel_dir = p.relative_to(src_dir)
            if any(not _is_canonical_dicom_dirname(part) for part in rel_dir.parts):
                suspicious_dirs.add(rel_dir.as_posix())
        elif p.is_file():
            src_files.append(p)
    if not src_files:
        raise CaseError("Thư mục nguồn rỗng — không có file nào để đăng ký")

    dest_dir.mkdir(parents=True, exist_ok=False)
    file_records: list[dict] = []
    total_size = 0
    suspicious_files = 0
    for idx, src_file in enumerate(src_files, start=1):
        rel = src_file.relative_to(src_dir)
        ext = _safe_ext(src_file)
        dst_name = f"slice_{idx:04d}{ext}"
        dst_file = dest_dir / dst_name
        shutil.copy2(src_file, dst_file)
        file_hash = _sha256_file(dst_file)
        size = dst_file.stat().st_size
        total_size += size

        bad_file = not _is_canonical_dicom_filename(src_file.name)
        if bad_file:
            suspicious_files += 1
        bad_dir = any(not _is_canonical_dicom_dirname(part) for part in rel.parts[:-1])
        file_records.append({
            "rel_path": dst_name,
            "sha256": file_hash,
            "size_bytes": size,
            "original_name_sha256": _hmac_sha256_text(salt_bytes, src_file.name),
            "filename_warning": bad_file or bad_dir,
        })

    file_records.sort(key=lambda r: r["rel_path"])
    agg = hashlib.sha256()
    for item in file_records:
        agg.update(f"{item['rel_path']}:{item['sha256']}\n".encode("utf-8"))
    filename_warnings = len(suspicious_dirs) + suspicious_files
    return file_records, agg.hexdigest(), total_size, filename_warnings


def register_source(case_dir: Path, kind: str, src: Path, *, pano_source: str | None = None) -> dict:
    """Copy nguồn bất biến vào raw/<kind>/ theo tên chuẩn hóa, tính SHA-256, ghi raw/manifest.json và audit.log."""
    cdir = Path(case_dir)
    if cdir.is_symlink() or not cdir.is_dir() or (cdir / "raw").is_symlink() or not (cdir / "raw").is_dir():
        raise CaseError("Thư mục ca không hợp lệ hoặc là symlink")
    audit_log_path = cdir / "audit.log"
    if audit_log_path.is_symlink() or (audit_log_path.exists() and not audit_log_path.is_file()):
        raise CaseError("Từ chối symlink hoặc đường dẫn không hợp lệ cho audit.log")
    if kind not in SOURCE_KINDS:
        raise CaseError(f"Loại nguồn không hợp lệ '{kind}'; chỉ chấp nhận {SOURCE_KINDS}")

    if kind == "pano":
        if pano_source not in PANO_SOURCES:
            raise CaseError(f"Nguồn pano bắt buộc khai báo pano_source thuộc {PANO_SOURCES}, nhận {pano_source!r}")
    elif pano_source is not None:
        raise CaseError(f"pano_source chỉ dùng cho kind='pano', không áp dụng cho '{kind}'")

    src_path = Path(src)
    if not src_path.exists():
        raise CaseError("File/thư mục nguồn không tồn tại")
    if src_path.is_symlink():
        raise CaseError("Từ chối đăng ký symlink làm nguồn gốc")

    cdir_resolved = cdir.resolve()
    raw_resolved = (cdir / "raw").resolve()
    src_resolved = src_path.resolve()
    if src_resolved == raw_resolved or raw_resolved in src_resolved.parents or src_resolved in raw_resolved.parents:
        raise CaseError("Từ chối đăng ký nguồn nằm chồng lấn với thư mục raw/ của ca")

    manifest = _load_manifest(cdir)
    salt_bytes = _load_case_salt(cdir)
    if "case_id" in manifest:
        manifest_cid = _validate_case_id(manifest["case_id"])
        if cdir.name not in ("", ".", "..") and _CASE_ID_RE.fullmatch(cdir.name) and manifest_cid != cdir.name:
            raise CaseError("case_id trong raw/manifest.json không khớp tên thư mục ca")
    existing_hmac = manifest.get(_MANIFEST_HMAC_FIELD)
    if existing_hmac is not None or manifest["sources"]:
        if not isinstance(existing_hmac, str) or not _SHA256_HEX_RE.fullmatch(existing_hmac):
            raise CaseError("raw/manifest.json thiếu hoặc hỏng chữ ký toàn vẹn HMAC")
        expected_existing_hmac = _manifest_hmac_sha256(salt_bytes, manifest)
        if not hmac.compare_digest(existing_hmac.lower(), expected_existing_hmac):
            raise CaseError("Chữ ký HMAC của raw/manifest.json không hợp lệ (nghi bị thay thế trước khi đăng ký)")
    kind_dir = cdir / "raw" / kind
    if kind_dir.is_symlink():
        raise CaseError(f"Từ chối symlink tại raw/{kind}")

    # P2-23: Kiểm tra lồng nhau file <-> thư mục nguồn TRƯỚC khi tạo thư mục hay ghi dữ liệu ra đĩa.
    if src_path.is_dir():
        new_is_dir = True
        dest_file: Path | None = None
        dest_rel_parts: tuple[str, ...] = ("raw", kind)
    elif src_path.is_file():
        new_is_dir = False
        if kind_dir.exists() and not kind_dir.is_dir():
            raise CaseError(f"Đích raw/{kind} không phải thư mục hợp lệ")
        ext = _safe_ext(src_path)
        dest_file = kind_dir / f"{kind}{ext}"
        if kind_dir.exists() and (dest_file.exists() or dest_file.is_symlink()):
            n = 2
            while True:
                candidate = kind_dir / f"{kind}_{n}{ext}"
                if not candidate.exists() and not candidate.is_symlink():
                    dest_file = candidate
                    break
                n += 1
        dest_rel_parts = ("raw", kind, dest_file.name)
    else:
        raise CaseError("Nguồn không phải file thường hay thư mục")

    for existing_rec in manifest["sources"]:
        if not isinstance(existing_rec, dict):
            raise CaseError("Bản ghi nguồn hiện có trong manifest không hợp lệ")
        ex_stored = existing_rec.get("stored_path")
        ex_is_dir = existing_rec.get("is_dir")
        if type(ex_is_dir) is not bool:
            raise CaseError("Trường is_dir trong manifest hiện có không hợp lệ")
        ex_target = _resolve_inside(cdir, ex_stored)
        try:
            ex_target.relative_to(raw_resolved)
        except ValueError as exc:
            raise CaseError("stored_path hiện có trong manifest nằm ngoài raw/") from exc
        ex_rel_parts = ex_target.relative_to(cdir_resolved).parts
        if ex_rel_parts == dest_rel_parts:
            raise CaseError("Đường dẫn lưu trữ nguồn bị trùng với nguồn đã đăng ký")
        if ex_is_dir and len(ex_rel_parts) <= len(dest_rel_parts) and dest_rel_parts[: len(ex_rel_parts)] == ex_rel_parts:
            raise CaseError("Từ chối đăng ký file nằm bên trong thư mục nguồn đã đăng ký")
        if new_is_dir and len(dest_rel_parts) <= len(ex_rel_parts) and ex_rel_parts[: len(dest_rel_parts)] == dest_rel_parts:
            raise CaseError("Từ chối đăng ký thư mục chứa file nguồn đã đăng ký")

    if new_is_dir:
        if kind_dir.exists():
            raise CaseError(f"Thư mục nguồn đã tồn tại trong raw/, từ chối ghi đè: {kind_dir.name}")
    elif kind_dir.exists() and kind_dir.is_dir():
        known_in_kind = {
            _resolve_inside(cdir, r["stored_path"])
            for r in manifest["sources"]
            if isinstance(r, dict) and isinstance(r.get("stored_path"), str) and r.get("is_dir") is False
        }
        for existing_p in kind_dir.rglob("*"):
            if existing_p.is_symlink() or (existing_p.is_file() and existing_p.resolve() not in known_in_kind):
                raise CaseError(f"Thư mục raw/{kind} đang chứa file nguồn khác chưa khớp danh mục, từ chối ghi chồng lấn")

    registered_at = _utc_now_iso()
    orig_name_sha256 = _hmac_sha256_text(salt_bytes, src_path.name)

    if new_is_dir:
        file_records, agg_sha256, total_size, filename_warnings = _copy_directory_source(
            src_path, kind_dir, salt_bytes
        )
        stored_rel = kind_dir.relative_to(cdir).as_posix()
        record: dict = {
            "kind": kind,
            "stored_path": stored_rel,
            "is_dir": True,
            "sha256": agg_sha256,
            "size_bytes": total_size,
            "file_count": len(file_records),
            "files": file_records,
            "original_name_sha256": orig_name_sha256,
            "filename_warnings": filename_warnings,
            "pano_source": pano_source,
            "registered_at": registered_at,
        }
    else:
        assert dest_file is not None
        kind_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_path, dest_file)
        file_sha256 = _sha256_file(dest_file)
        stored_rel = dest_file.relative_to(cdir).as_posix()
        record = {
            "kind": kind,
            "stored_path": stored_rel,
            "is_dir": False,
            "sha256": file_sha256,
            "size_bytes": dest_file.stat().st_size,
            "original_name_sha256": orig_name_sha256,
            "pano_source": pano_source,
            "registered_at": registered_at,
        }

    manifest["sources"].append(record)
    sealed_manifest, manifest_sha, manifest_hmac = _seal_manifest(manifest, salt_bytes)
    _atomic_write_json(cdir / "raw" / "manifest.json", sealed_manifest)
    audit_payload: dict = {
        "kind": kind,
        "stored_path": record["stored_path"],
        "sha256": record["sha256"],
        "original_name_sha256": orig_name_sha256,
        "is_dir": record["is_dir"],
        "pano_source": pano_source,
        "manifest_sha256": manifest_sha,
        "manifest_hmac_sha256": manifest_hmac,
    }
    if record["is_dir"]:
        audit_payload["filename_warnings"] = record["filename_warnings"]
    _append_audit(cdir, "register_source", audit_payload)
    return dict(record)


def _expected_case_dir_id(cdir: Path) -> str:
    if cdir.is_symlink():
        raise CaseError("Từ chối symlink làm thư mục ca")
    if not cdir.is_dir():
        raise CaseError("Thư mục ca không tồn tại")
    resolved_name = cdir.resolve().name
    if not _CASE_ID_RE.fullmatch(resolved_name) or len(resolved_name) > _MAX_CASE_REF_LEN:
        raise CaseError("Tên thư mục ca không hợp lệ (phải khớp dạng IVN-[A-Z0-9-]+)")
    if cdir.name not in ("", ".", ".."):
        if cdir.name != resolved_name:
            raise CaseError("Tên thư mục ca không khớp đường dẫn thực")
    return resolved_name


def _verify_audit_log_binding(
    cdir: Path,
    manifest_cid: str,
    manifest_sha: str,
    manifest_hmac: str,
    sources: list,
) -> None:
    audit_path = cdir / "audit.log"
    if audit_path.is_symlink():
        raise CaseError("Từ chối symlink cho audit.log")
    if not audit_path.is_file():
        raise CaseError("Thiếu audit.log — không thể đối chiếu chuỗi sự kiện toàn vẹn của ca")
    try:
        raw_lines = [ln for ln in audit_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    except UnicodeDecodeError:
        raise CaseError("Không giải mã được UTF-8 cho audit.log") from None
    except OSError:
        raise CaseError("Không đọc được audit.log") from None
    if not raw_lines:
        raise CaseError("audit.log rỗng — không thể xác thực lịch sử manifest")

    create_events: list[dict] = []
    reg_events: list[dict] = []
    for line in raw_lines:
        try:
            entry = _strict_json_loads(line)
        except CaseError:
            raise
        except (json.JSONDecodeError, ValueError):
            raise CaseError("audit.log chứa dòng JSON hỏng") from None
        if not isinstance(entry, dict):
            raise CaseError("audit.log chứa bản ghi không phải JSON object")
        ev = entry.get("event")
        if ev == "create_case":
            create_events.append(entry)
        elif ev == "register_source":
            reg_events.append(entry)

    if len(create_events) != 1 or create_events[0].get("case_id") != manifest_cid:
        raise CaseError("audit.log thiếu sự kiện create_case khớp case_id của ca")
    if len(reg_events) != len(sources):
        raise CaseError("Số nguồn trong raw/manifest.json không khớp lịch sử register_source trong audit.log")
    for idx, (ev, rec) in enumerate(zip(reg_events, sources)):
        if ev.get("stored_path") != rec.get("stored_path") or ev.get("sha256") != rec.get("sha256"):
            raise CaseError(f"Nguồn thứ {idx} trong raw/manifest.json không khớp audit.log")

    latest = reg_events[-1] if reg_events else create_events[0]
    ev_sha = latest.get("manifest_sha256")
    ev_hmac = latest.get("manifest_hmac_sha256")
    if not isinstance(ev_sha, str) or not _SHA256_HEX_RE.fullmatch(ev_sha):
        raise CaseError("audit.log thiếu manifest_sha256 hợp lệ cho trạng thái manifest mới nhất")
    if not isinstance(ev_hmac, str) or not _SHA256_HEX_RE.fullmatch(ev_hmac):
        raise CaseError("audit.log thiếu manifest_hmac_sha256 hợp lệ cho trạng thái manifest mới nhất")
    if not hmac.compare_digest(ev_sha.lower(), manifest_sha):
        raise CaseError("manifest_sha256 hiện tại không khớp audit.log (nghi manifest bị thay thế)")
    if not hmac.compare_digest(ev_hmac.lower(), manifest_hmac):
        raise CaseError("manifest_hmac_sha256 hiện tại không khớp audit.log (nghi manifest bị thay thế)")


def verify_integrity(case_dir: Path, *, expected_manifest_sha256: str | None = None) -> None:
    """Kiểm tra toàn vẹn đa tầng (case_id, SHA-256 file/thư mục, đối soát toàn bộ raw/, HMAC .case_salt, audit.log).

    Fail closed nếu bất kỳ byte, đường dẫn, case_id, file phát sinh ngoài danh mục, hoặc chữ ký manifest sai lệch.
    Có thể truyền ``expected_manifest_sha256`` (neo tin cậy lưu ngoài máy trạm) để ghim chính xác manifest.
    """
    cdir = Path(case_dir)
    dir_cid = _expected_case_dir_id(cdir)
    raw_dir = cdir / "raw"
    if raw_dir.is_symlink() or not raw_dir.is_dir():
        raise CaseError("Thư mục raw/ thiếu hoặc là symlink trái phép")
    cdir_resolved = cdir.resolve()
    raw_resolved = raw_dir.resolve()

    manifest = _load_manifest(cdir)
    manifest_cid = manifest.get("case_id")
    if type(manifest_cid) is not str or not _CASE_ID_RE.fullmatch(manifest_cid):
        raise CaseError("raw/manifest.json thiếu hoặc sai định dạng case_id")
    if manifest_cid != dir_cid:
        raise CaseError("case_id trong raw/manifest.json không khớp tên thư mục ca")

    seen_stored_paths: set[str] = set()
    expected_raw_files: set[str] = set()
    for rec in manifest["sources"]:
        if not isinstance(rec, dict):
            raise CaseError("Bản ghi nguồn trong manifest không phải dict")
        stored_path = rec.get("stored_path")
        expected_sha = rec.get("sha256")
        if not isinstance(expected_sha, str) or not _SHA256_HEX_RE.fullmatch(expected_sha):
            raise CaseError(f"SHA-256 trong manifest không hợp lệ cho {stored_path!r}")
        expected_sha_norm = expected_sha.lower()

        target = _resolve_inside(cdir, stored_path)
        try:
            rel_to_raw = target.relative_to(raw_resolved)
        except ValueError as exc:
            raise CaseError(f"stored_path phải nằm bên trong raw/: {stored_path!r}") from exc
        rel_to_raw_posix = rel_to_raw.as_posix()
        if not rel_to_raw.parts or rel_to_raw_posix == "manifest.json":
            raise CaseError(f"stored_path không hợp lệ trong raw/: {stored_path!r}")

        norm_stored = target.relative_to(cdir_resolved).as_posix()
        if norm_stored in seen_stored_paths:
            raise CaseError(f"Phát hiện stored_path trùng lặp trong manifest: {norm_stored}")
        seen_stored_paths.add(norm_stored)

        kind = rec.get("kind")
        if type(kind) is not str or kind not in SOURCE_KINDS:
            raise CaseError(f"Loại nguồn không hợp lệ trong manifest cho {norm_stored}")
        is_dir = rec.get("is_dir")
        if type(is_dir) is not bool:
            raise CaseError(f"Trường is_dir trong manifest phải là boolean cho {norm_stored}")

        raw_target_link = cdir / Path(stored_path)
        if raw_target_link.is_symlink() or target.is_symlink():
            raise CaseError(f"Phát hiện symlink trái phép tại nguồn đã đăng ký: {norm_stored}")

        if is_dir:
            if not target.is_dir():
                raise CaseError(f"Thiếu thư mục nguồn đã đăng ký: {stored_path}")
            recorded_files = rec.get("files")
            if not isinstance(recorded_files, list) or not recorded_files:
                raise CaseError(f"Manifest thiếu danh sách 'files' cho thư mục nguồn: {stored_path}")
            expected_map: dict[str, tuple[str, int | None]] = {}
            for item in recorded_files:
                if (
                    not isinstance(item, dict)
                    or type(item.get("rel_path")) is not str
                    or not item["rel_path"].strip()
                    or type(item.get("sha256")) is not str
                    or not _SHA256_HEX_RE.fullmatch(item["sha256"])
                ):
                    raise CaseError(f"Bản ghi file không hợp lệ trong manifest cho {stored_path}")
                rpath = item["rel_path"]
                if rpath in expected_map:
                    raise CaseError(f"Phát hiện rel_path trùng lặp trong manifest cho {stored_path}")
                sz_val = item.get("size_bytes")
                if sz_val is not None and (type(sz_val) is not int or sz_val < 0):
                    raise CaseError(f"size_bytes không hợp lệ trong manifest cho {stored_path}/{rpath}")
                expected_map[rpath] = (item["sha256"].lower(), sz_val)
            actual_files = {}
            for p in sorted(target.rglob("*")):
                if p.is_symlink():
                    raise CaseError(f"Phát hiện symlink trái phép trong {stored_path}: {p.name}")
                if p.is_file():
                    actual_files[p.relative_to(target).as_posix()] = p
            if set(actual_files.keys()) != set(expected_map.keys()):
                raise CaseError(f"Danh sách file trong {stored_path} đã bị thay đổi (thiếu hoặc thêm file)")

            agg = hashlib.sha256()
            total_dir_size = 0
            for rel_path in sorted(expected_map.keys()):
                file_path = actual_files[rel_path]
                exp_fsha, exp_fsz = expected_map[rel_path]
                actual_sz = file_path.stat().st_size
                total_dir_size += actual_sz
                if exp_fsz is not None and actual_sz != exp_fsz:
                    raise CaseError(f"Sai lệch kích thước file tại {stored_path}/{rel_path}")
                actual_hash = _sha256_file(file_path)
                if not hmac.compare_digest(actual_hash, exp_fsha):
                    raise CaseError(f"Sai lệch SHA-256 (nghi bị sửa) tại {stored_path}/{rel_path}")
                agg.update(f"{rel_path}:{actual_hash}\n".encode("utf-8"))
                raw_entry_key = file_path.resolve().relative_to(raw_resolved).as_posix()
                if raw_entry_key in expected_raw_files:
                    raise CaseError(f"Phát hiện file nguồn chồng lấn trong raw/: {raw_entry_key}")
                expected_raw_files.add(raw_entry_key)
            if not hmac.compare_digest(agg.hexdigest(), expected_sha_norm):
                raise CaseError(f"Sai lệch SHA-256 tổng hợp của thư mục nguồn: {stored_path}")
            rec_sz = rec.get("size_bytes")
            if rec_sz is not None and (type(rec_sz) is not int or rec_sz != total_dir_size):
                raise CaseError(f"Sai lệch tổng kích thước thư mục nguồn: {stored_path}")
        else:
            if not target.is_file():
                raise CaseError(f"Thiếu file nguồn đã đăng ký: {stored_path}")
            rec_sz = rec.get("size_bytes")
            if rec_sz is not None and (type(rec_sz) is not int or target.stat().st_size != rec_sz):
                raise CaseError(f"Sai lệch kích thước file tại {stored_path}")
            actual_sha = _sha256_file(target)
            if not hmac.compare_digest(actual_sha, expected_sha_norm):
                raise CaseError(f"Sai lệch SHA-256 (nghi bị sửa) tại {stored_path}")
            if rel_to_raw_posix in expected_raw_files:
                raise CaseError(f"Phát hiện file nguồn chồng lấn trong raw/: {rel_to_raw_posix}")
            expected_raw_files.add(rel_to_raw_posix)

    # Đối soát toàn bộ cây raw/ trên đĩa: chặn file lạ/mồ côi còn sót khi nguồn bị xóa khỏi manifest.
    actual_raw_files: set[str] = set()
    for p in sorted(raw_dir.rglob("*")):
        if p.is_symlink():
            raise CaseError("Phát hiện symlink trái phép trong thư mục raw/")
        if p.is_file():
            rel_raw = p.resolve().relative_to(raw_resolved).as_posix()
            if rel_raw == "manifest.json":
                continue
            actual_raw_files.add(rel_raw)
    if actual_raw_files != expected_raw_files:
        raise CaseError("Phát hiện file lạ hoặc nguồn chưa được khai báo khớp với raw/manifest.json")

    manifest_sha = _manifest_sha256(manifest)
    if expected_manifest_sha256 is not None:
        if type(expected_manifest_sha256) is not str or not _SHA256_HEX_RE.fullmatch(expected_manifest_sha256):
            raise CaseError("expected_manifest_sha256 phải là chuỗi SHA-256 gồm đúng 64 ký tự hex")
        if not hmac.compare_digest(manifest_sha, expected_manifest_sha256.lower()):
            raise CaseError("SHA-256 của raw/manifest.json không khớp neo tin cậy expected_manifest_sha256")

    recorded_hmac = manifest.get(_MANIFEST_HMAC_FIELD)
    if type(recorded_hmac) is not str or not _SHA256_HEX_RE.fullmatch(recorded_hmac):
        raise CaseError("raw/manifest.json thiếu hoặc sai định dạng chữ ký toàn vẹn HMAC")
    salt_bytes = _load_case_salt(cdir)
    expected_hmac = _manifest_hmac_sha256(salt_bytes, manifest)
    if not hmac.compare_digest(recorded_hmac.lower(), expected_hmac):
        raise CaseError("Chữ ký HMAC của raw/manifest.json không hợp lệ (nghi bị sửa hoặc thay thế manifest)")

    _verify_audit_log_binding(cdir, manifest_cid, manifest_sha, expected_hmac, manifest["sources"])


def _ps315_tag_action(tag_pair: tuple[int, int]) -> str | None:
    """Return DICOM PS3.15 Basic Profile action for a numeric (group, element) tag, or None."""
    action = _PS315_NUMERIC_TAG_ACTIONS.get(tag_pair)
    if action is not None:
        return action
    group, element = tag_pair
    if (group & 0xFF00) == 0x5000:
        return "X"  # Curve Data (50xx,xxxx)
    if (group & 0xFF00) == 0x6000 and element in (0x3000, 0x4000):
        return "X"  # Overlay Data (60xx,3000) / Overlay Comments (60xx,4000)
    return None


def _is_non_empty_dicom_value(elem: pydicom.DataElement) -> bool:
    val = elem.value
    if val is None:
        return False
    if elem.VR == "SQ":
        return len(val) > 0
    if isinstance(val, bytes):
        return len(val.strip(b"\x00 ")) > 0
    return bool(str(val).strip())


def _is_non_empty_opaque_payload(elem: pydicom.DataElement) -> bool:
    val = elem.value
    if val is None:
        return False
    if elem.VR == "SQ":
        return len(val) > 0
    if isinstance(val, (bytes, bytearray, memoryview)):
        return len(val) > 0
    if isinstance(val, (list, tuple)):
        return any(
            (len(item) > 0 if isinstance(item, (bytes, bytearray, memoryview)) else bool(item))
            for item in val
        )
    return _is_non_empty_dicom_value(elem)


def _dicom_free_text_has_phi(elem: pydicom.DataElement, tag_pair: tuple[int, int]) -> bool:
    """Scan non-PS3.15-listed DICOM free-text VRs (e.g. SeriesDescription, DeidentificationMethod) for explicit PHI."""
    val = elem.value
    if val is None:
        return False
    if isinstance(val, (str, bytes, bytearray, memoryview)):
        raw_items = [val]
    elif hasattr(val, "__iter__"):
        raw_items = list(val)
    else:
        raw_items = [val]
    for item in raw_items:
        if item is None:
            continue
        if isinstance(item, (bytes, bytearray, memoryview)):
            text = bytes(item).decode("utf-8", errors="replace")
        else:
            text = str(item)
        if not text.strip():
            continue
        if tag_pair == (0x0008, 0x103E):
            # Allow the exact negated synthetic phantom disclaimer without masking appended PHI.
            text = _SYNTHETIC_SERIES_DISCLAIMER_RE.sub(" ", text)
        if _guard_has_explicit_phi_text(text):
            return True
    return False


def _scan_dataset(
    ds: pydicom.Dataset,
    file_label: str,
    case_id: str,
    findings: list[dict],
    *,
    in_opaque_container: bool = False,
) -> None:
    for tag in list(ds.keys()):
        tag_pair = (int(tag.group), int(tag.element))
        if tag_pair in _PIXEL_DATA_TAGS and not in_opaque_container:
            # Skip bulky main pixel payload without stopping before trailing elements/private tags.
            continue
        if tag.is_private:
            findings.append({
                "file": file_label,
                "tag": f"Private(({tag.group:04X},{tag.element:04X}))",
                "reason": "Chứa private tag có nguy cơ mang dữ liệu định danh",
            })
            continue

        raw_entry = ds._dict.get(tag)
        ps315_action = _ps315_tag_action(tag_pair)
        opaque_container_name = _OPAQUE_CONTAINER_TAGS.get(tag_pair)
        opaque_subtag_name = _OPAQUE_PAYLOAD_SUBTAGS.get(tag_pair)
        try:
            elem = ds[tag]
        except Exception:  # noqa: BLE001
            # Deferred non-pixel element whose stream is unavailable: fail closed whenever non-empty.
            raw_len = getattr(raw_entry, "length", 1)
            raw_vr = getattr(raw_entry, "VR", None)
            if raw_len != 0:
                kw_deferred = pydicom.datadict.keyword_for_tag(tag) or ""
                if (
                    ps315_action is not None
                    or raw_vr == "PN"
                    or tag_pair in _CASE_ID_MATCH_NUMERIC
                ) and opaque_container_name is None and opaque_subtag_name is None:
                    tag_label = _CASE_ID_MATCH_NUMERIC.get(tag_pair) or kw_deferred or f"({tag.group:04X},{tag.element:04X})"
                    findings.append({
                        "file": file_label,
                        "tag": tag_label,
                        "reason": f"Chứa thẻ định danh DICOM PS3.15 ({tag}) cần gỡ bỏ trước khi sử dụng",
                    })
                else:
                    tag_label = opaque_container_name or opaque_subtag_name or kw_deferred or f"({tag.group:04X},{tag.element:04X})"
                    findings.append({
                        "file": file_label,
                        "tag": tag_label,
                        "reason": (
                            f"Chứa vùng chứa/payload nhị phân DICOM mờ hoặc trì hoãn không đọc được "
                            f"({tag_label}, ({tag.group:04X},{tag.element:04X})) cần rà soát trước khi sử dụng"
                        ),
                    })
            continue

        if opaque_container_name is not None:
            if _is_non_empty_opaque_payload(elem):
                findings.append({
                    "file": file_label,
                    "tag": opaque_container_name,
                    "reason": (
                        f"Chứa vùng chứa DICOM mờ ({opaque_container_name}, "
                        f"({tag.group:04X},{tag.element:04X}), VR={elem.VR}) cần rà soát trước khi sử dụng"
                    ),
                })
            if elem.VR == "SQ":
                for item_ds in elem.value:
                    _scan_dataset(item_ds, file_label, case_id, findings, in_opaque_container=True)
            continue

        kw = elem.keyword
        if tag_pair in _CASE_ID_MATCH_NUMERIC or kw in _CASE_ID_MATCH_TAGS:
            label = _CASE_ID_MATCH_NUMERIC.get(tag_pair) or kw
            val_str = str(elem.value).strip() if elem.value is not None else ""
            if val_str and val_str != case_id:
                findings.append({
                    "file": file_label,
                    "tag": label,
                    "reason": f"{label} không khớp case_id ẩn danh",
                })
        elif tag_pair == (0x0028, 0x0301) or kw == "BurnedInAnnotation":
            val_str = str(elem.value).strip().upper() if elem.value is not None else ""
            if val_str == "YES":
                findings.append({
                    "file": file_label,
                    "tag": "BurnedInAnnotation",
                    "reason": "Ảnh có đánh dấu định danh gắn trực tiếp (BurnedInAnnotation=YES)",
                })
        elif ps315_action is not None or kw in _FORBIDDEN_IDENTIFIER_TAGS:
            if _is_non_empty_dicom_value(elem):
                tag_label = kw or f"({tag.group:04X},{tag.element:04X})"
                action_suffix = f", action={ps315_action}" if ps315_action else ""
                findings.append({
                    "file": file_label,
                    "tag": tag_label,
                    "reason": f"Chứa thẻ định danh DICOM PS3.15 ({tag}{action_suffix}) cần gỡ bỏ trước khi sử dụng",
                })
        elif elem.VR == "PN":
            if _is_non_empty_dicom_value(elem):
                tag_label = kw or f"({tag.group:04X},{tag.element:04X})"
                findings.append({
                    "file": file_label,
                    "tag": tag_label,
                    "reason": f"Chứa thẻ kiểu PersonName (VR=PN, {tag}) cần gỡ bỏ trước khi sử dụng",
                })
        elif opaque_subtag_name is not None or elem.VR == "UN" or (in_opaque_container and elem.VR in _OPAQUE_BINARY_VRS):
            if _is_non_empty_opaque_payload(elem):
                tag_label = opaque_subtag_name or kw or f"({tag.group:04X},{tag.element:04X})"
                findings.append({
                    "file": file_label,
                    "tag": tag_label,
                    "reason": (
                        f"Chứa payload nhị phân DICOM mờ ({tag_label}, "
                        f"({tag.group:04X},{tag.element:04X}), VR={elem.VR}) cần rà soát trước khi sử dụng"
                    ),
                })
        elif elem.VR in _FREE_TEXT_VRS:
            if _dicom_free_text_has_phi(elem, tag_pair):
                tag_label = kw or f"({tag.group:04X},{tag.element:04X})"
                findings.append({
                    "file": file_label,
                    "tag": tag_label,
                    "reason": (
                        f"Trường văn bản tự do DICOM ({tag_label}, "
                        f"({tag.group:04X},{tag.element:04X}), VR={elem.VR}) "
                        f"có dấu hiệu chứa thông tin định danh cần rà soát trước khi sử dụng"
                    ),
                })

        if elem.VR == "SQ":
            for item_ds in elem.value:
                _scan_dataset(item_ds, file_label, case_id, findings, in_opaque_container=in_opaque_container)


def _has_deid_evidence(ds: pydicom.Dataset) -> bool:
    """Return True iff DICOM PS3.15 de-identification evidence tags (0012,0062)+(0012,0063/0064) are valid."""
    rem_tag = pydicom.tag.Tag(0x0012, 0x0062)
    if rem_tag not in ds:
        return False
    rem_val = str(ds[rem_tag].value or "").strip().upper()
    if rem_val != "YES":
        return False
    method_tag = pydicom.tag.Tag(0x0012, 0x0063)
    method_seq_tag = pydicom.tag.Tag(0x0012, 0x0064)
    has_method = method_tag in ds and _is_non_empty_dicom_value(ds[method_tag])
    has_seq = method_seq_tag in ds and _is_non_empty_dicom_value(ds[method_seq_tag])
    return has_method or has_seq


def scan_dicom_identifiers(
    folder: Path,
    case_id: str,
    *,
    require_deid_evidence: bool = False,
) -> list[dict]:
    """Quét toàn bộ file DICOM tới EOF (bỏ qua payload ảnh) tìm thẻ PS3.15/private/PN còn sót.

    Không bao giờ in giá trị PHI thô hay tên file người dùng vào kết quả hay thông báo lỗi (luôn dùng nhãn mờ).
    Khi ``require_deid_evidence=True``, bắt buộc có ``PatientIdentityRemoved='YES'`` và ``DeidentificationMethod``.
    """
    if type(case_id) is not str or not case_id.strip():
        raise CaseError("case_id phải là chuỗi không rỗng")
    if type(require_deid_evidence) is not bool:
        raise CaseError("require_deid_evidence phải là bool")
    dir_path = Path(folder)
    if dir_path.is_symlink() or not dir_path.is_dir():
        raise CaseError("Thư mục DICOM không tồn tại hoặc là symlink")

    files: list[Path] = []
    for p in sorted(dir_path.rglob("*")):
        if p.is_symlink():
            raise CaseError("Từ chối symlink trong thư mục DICOM")
        if p.is_file():
            files.append(p)
    if not files:
        raise CaseError("Thư mục DICOM rỗng")

    findings: list[dict] = []
    clean_cid = case_id.strip()
    for idx, path in enumerate(files, start=1):
        rel = path.relative_to(dir_path)
        bad_name = (not _is_canonical_dicom_filename(path.name)) or any(
            not _is_canonical_dicom_dirname(part) for part in rel.parts[:-1]
        )
        # Always use an opaque indexed label so raw user filenames (e.g. 1234567890.dcm) never echo.
        file_label = f"file_{idx:04d}"
        if bad_name:
            findings.append({
                "file": file_label,
                "tag": "Filename",
                "reason": "Tên file/thư mục có dấu hiệu chứa thông tin định danh (không chuẩn DICOM)",
            })
        try:
            ds = pydicom.dcmread(path, stop_before_pixels=False, defer_size=_DICOM_DEFER_SIZE)
        except Exception as exc:  # noqa: BLE001
            raise CaseError(f"Không đọc được file DICOM {file_label} ({type(exc).__name__})") from None
        file_meta = getattr(ds, "file_meta", None)
        if file_meta is not None:
            _scan_dataset(file_meta, file_label, clean_cid, findings)
        _scan_dataset(ds, file_label, clean_cid, findings)
        if require_deid_evidence and not _has_deid_evidence(ds):
            findings.append({
                "file": file_label,
                "tag": "PatientIdentityRemoved",
                "reason": "Thiếu bằng chứng ẩn danh hóa DICOM PS3.15 (PatientIdentityRemoved=YES + DeidentificationMethod)",
            })
    return findings


def assert_purpose(case_dir: Path, purpose: str) -> None:
    """Cổng kiểm soát mục đích sử dụng dữ liệu theo consent_and_rights.json. Fail closed nếu thiếu/không khớp."""
    if type(purpose) is not str or not purpose.strip():
        raise CaseError("purpose phải là chuỗi không rỗng")
    cdir = Path(case_dir)
    if cdir.is_symlink() or not cdir.is_dir():
        raise CaseError("Thư mục ca không tồn tại hoặc là symlink")

    consent_path = cdir / "consent_and_rights.json"
    if consent_path.is_symlink():
        raise CaseError("Từ chối symlink cho consent_and_rights.json")
    if not consent_path.is_file():
        raise CaseError("Thiếu consent_and_rights.json — chặn sử dụng dữ liệu")
    try:
        data = _strict_json_loads(consent_path.read_text(encoding="utf-8"))
    except CaseError:
        raise
    except UnicodeDecodeError:
        raise CaseError("Không giải mã được UTF-8 cho consent_and_rights.json") from None
    except (OSError, json.JSONDecodeError, ValueError):
        raise CaseError("Không đọc được hoặc JSON hỏng trong consent_and_rights.json") from None

    if not isinstance(data, dict):
        raise CaseError("consent_and_rights.json phải là JSON object")
    if "revoked" in data:
        revoked = data["revoked"]
        if type(revoked) is not bool:
            raise CaseError("Trường 'revoked' trong consent_and_rights.json phải là JSON boolean (true/false)")
        if revoked is True:
            raise CaseError("Quyền sử dụng dữ liệu trong consent_and_rights.json đã bị thu hồi")

    allowed = data.get("purposes_allowed")
    if not isinstance(allowed, list) or not all(type(p) is str and p.strip() for p in allowed):
        raise CaseError("consent_and_rights.json thiếu danh sách hợp lệ 'purposes_allowed'")
    if purpose not in allowed:
        raise CaseError(f"Mục đích '{purpose}' không nằm trong purposes_allowed của ca")


def load_case_plan(case_dir: Path, catalog: dict) -> tuple[dict, CatalogReview]:
    """Read plan/plan.json unchanged and report every catalog discrepancy."""
    if not isinstance(case_dir, (str, os.PathLike)):
        raise CaseError("case_dir phải là đường dẫn hợp lệ")
    cdir = Path(case_dir)
    if cdir.is_symlink() or not cdir.is_dir():
        raise CaseError("Từ chối symlink hoặc thư mục ca không hợp lệ trong load_case_plan")
    path = cdir / "plan" / "plan.json"
    if path.parent.is_symlink() or path.is_symlink() or not path.is_file():
        raise CaseError("Từ chối symlink hoặc thiếu file trong đường dẫn plan")
    try:
        plan = _strict_json_loads(path.read_text(encoding="utf-8"))
        if not isinstance(plan, dict):
            raise CaseError("plan/plan.json phải là JSON object")
        return plan, review_catalog(plan, catalog)
    except CaseError:
        raise
    except UnicodeDecodeError:
        raise CaseError("Không giải mã được UTF-8 cho plan/plan.json") from None
    except CatalogError as exc:
        raise CaseError(f"Không thể đối chiếu plan: {exc}") from None
    except (OSError, ValueError):
        raise CaseError("Không thể đọc hoặc giải mã JSON cho plan/plan.json") from None
