"""Kiểm tra tính hợp lệ cho case.json (nguồn sự thật duy nhất của ImplantVN).

Hỗ trợ đầy đủ:
- Nạp JSON Schema Draft 2020-12 tại ``ivn/schema/case.schema.json``.
- Nếu ``jsonschema`` (>=4.23) đã được cài đặt trong môi trường: chạy ``Draft202012Validator``.
- Luôn chạy bộ kiểm tra cấu trúc (đọc trực tiếp ``case.schema.json``) + kiểm tra ngữ nghĩa
  fail-closed không phụ thuộc thư viện ngoài, đảm bảo hoạt động giống nhau trên macOS và Windows:
  1. Bắt buộc ``schema_version``, ``case_id`` ẩn danh (``IVN-...``), ``coordinate_frame == "CBCT_LPS"``,
     hệ đơn vị hợp lệ (``mm``, ``mm3``/``cm3``, ``deg``, ``VND``).
  2. Thực thi nghiêm ``null != 0``: trường đo ở trạng thái chưa đo (``not_started``, ``unmeasured``,
     ``pending``, ``failed``, ``unavailable``) hoặc trục ngoài xương có giá trị ``0``/số thay cho ``null``
     đều bị từ chối rõ ràng.
  3. Chặn mọi giá trị số không hữu hạn (``NaN``, ``Infinity``, ``-Infinity``).
  4. Chặn đệ quy khóa định danh bệnh nhân (PHI) và khóa/nhãn định lượng HU / D1–D4.
  5. Chặn AI/agent tự phê duyệt (đồng bộ trạng thái với ``ivn.review``).
  6. Tương thích vòng khép kín JSON (``dumps`` -> ``loads``) và ``ivn.report_guard``.
"""
from __future__ import annotations

import json
import math
import re
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Any

from ivn.review import ALLOWED as REVIEW_ALLOWED

try:
    import jsonschema
    from jsonschema import Draft202012Validator
except ImportError:  # pragma: no cover - optional dependency
    jsonschema = None  # type: ignore[assignment]
    Draft202012Validator = None  # type: ignore[assignment,misc]

SCHEMA_PATH: Path = Path(__file__).resolve().parent / "schema" / "case.schema.json"
SCHEMA_VERSION: str = "1.0.0"
COORDINATE_FRAME: str = "CBCT_LPS"

ALLOWED_UNITS: frozenset[str] = frozenset({"mm", "mm3", "cm3", "deg", "VND"})
ALLOWED_VOLUME_UNITS: frozenset[str] = frozenset({"mm3", "cm3"})
ALLOWED_MEASUREMENT_UNITS: frozenset[str] = frozenset({"mm", "deg"})

UNMEASURED_STATUSES: frozenset[str] = frozenset({
    "not_started",
    "unmeasured",
    "pending",
    "failed",
    "unavailable",
})
ARTIFACT_REVIEW_STATUSES: frozenset[str] = frozenset(REVIEW_ALLOWED.keys())
CASE_REVIEW_STATUSES: frozenset[str] = frozenset({"not_started", "pending"}) | ARTIFACT_REVIEW_STATUSES
MEASUREMENT_REVIEW_STATUSES: frozenset[str] = UNMEASURED_STATUSES | ARTIFACT_REVIEW_STATUSES

VALID_SITE_FDI: frozenset[int] = frozenset(
    {q * 10 + t for q in (1, 2, 3, 4) for t in range(1, 9)}
)

_SEMVER_RE = re.compile(r"^[0-9]+\.[0-9]+\.[0-9]+(?:[-+][A-Za-z0-9.-]+)?\Z")
_CASE_ID_RE = re.compile(r"^IVN-[A-Z0-9]+(?:-[A-Z0-9]+)*\Z")
_ISO_DATETIME_RE = re.compile(
    r"^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}(?:\.[0-9]+)?(?:Z|[+-][0-9]{2}:[0-9]{2})\Z"
)

# Khóa định danh bệnh nhân bị cấm (đồng bộ ivn/knowledge/store.py + DICOM PS3.15 + tiếng Việt).
_FORBIDDEN_PHI_KEYS_NORMALIZED: frozenset[str] = frozenset({
    "name",
    "patientname",
    "fullname",
    "hoten",
    "hovaten",
    "tenbenhnhan",
    "benhnhan",
    "dob",
    "birthdate",
    "dateofbirth",
    "patientbirthdate",
    "patientdob",
    "ngaysinh",
    "namsinh",
    "phone",
    "phonenumber",
    "patientphone",
    "patienttelephonenumbers",
    "telephone",
    "sdt",
    "sodienthoai",
    "dienthoai",
    "address",
    "patientaddress",
    "diachi",
    "email",
    "patientemail",
    "cccd",
    "socccd",
    "cmnd",
    "socmnd",
    "nationalid",
    "ssn",
    "passport",
    "patientid",
    "otherpatientids",
    "otherpatientnames",
    "mabenhnhan",
    "insuranceid",
    "bhyt",
    "mabhyt",
    "sobhyt",
    "mrn",
    "medicalrecordnumber",
    "medicalrecordlocator",
    "hosobenhan",
    "patientsex",
    "patientage",
    "tuoibenhnhan",
    "gioitinh",
})

# Khóa định lượng mật độ xương / HU / D1-D4 bị cấm theo F06 (CBCT gray value ≠ HU chuẩn).
_FORBIDDEN_HU_KEYS_NORMALIZED: frozenset[str] = frozenset({
    "hu",
    "hounsfield",
    "hounsfieldunit",
    "hounsfieldunits",
    "meanhu",
    "minhu",
    "maxhu",
    "medianhu",
    "bonehu",
    "bonedensityhu",
    "densityhu",
    "cbcthu",
    "gvhu",
    "grayvaluehu",
    "quantitativehu",
    "quantitativedensity",
    "mischclass",
    "mischdensity",
    "lekholmzarb",
    "lekholmzarbclass",
    "bonedensityclass",
    "bonedensitygrade",
})
_FORBIDDEN_D_CLASS_KEYS_NORMALIZED: frozenset[str] = frozenset({
    "d1",
    "d2",
    "d3",
    "d4",
    "d1d4",
    "boneclassd1d4",
})
_FORBIDDEN_HU_TOKENS: frozenset[str] = frozenset({
    "hu",
    "hounsfield",
    "hounsfieldunit",
    "hounsfieldunits",
    "misch",
    "lekholm",
    "lekholmzarb",
})
_FORBIDDEN_D_CLASS_TOKENS: frozenset[str] = frozenset({"d1", "d2", "d3", "d4", "d1d4"})
_IDENTIFIER_SPLIT_RE = re.compile(
    r"[\s_\-]+|(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])"
)
_UNIT_KEY_RE = re.compile(r"(?:^|_)(?:units?|currency)$|(?:Units?|Currency)$")
_CANDIDATE_D_ID_RE = re.compile(r"^[dD][1-4]\Z")
_FORBIDDEN_BONE_VALUE_RE = re.compile(
    r"(?:\bD[1-4]\b|\bHounsfield\b|(?:\b|\d)HU\b)", re.IGNORECASE
)
_CANDIDATE_ID_MAP_PATHS: frozenset[str] = frozenset({
    "$.decision.rejected",
    "$.decision.dominated_by",
})

_AI_EXACT_TOKENS: frozenset[str] = frozenset({
    "ai",
    "agent",
    "subagent",
    "claude",
    "gemini",
    "gpt",
    "chatgpt",
    "openai",
    "anthropic",
    "antigravity",
    "system",
    "llm",
    "bot",
    "auto",
    "automated",
})
_AI_LONG_PREFIXES: tuple[str, ...] = (
    "gemini",
    "claude",
    "gpt",
    "chatgpt",
    "openai",
    "anthropic",
    "antigravity",
    "system",
    "llm",
    "subagent",
    "agent",
)
_AI_SHORT_PREFIX_RE = re.compile(r"^(?:ai|auto|bot)(?:[\s_\-./:\d]|$)", re.IGNORECASE)
_AI_SHORT_CAMEL_RE = re.compile(r"^(?:ai|auto|bot)[A-Z]")


class SchemaValidationError(Exception):
    """Ngoại lệ fail-closed khi case JSON vi phạm schema hoặc ràng buộc ngữ nghĩa."""

    def __init__(self, errors: list[str] | str) -> None:
        if isinstance(errors, str):
            self.errors: list[str] = [errors]
        else:
            self.errors = [str(e) for e in errors]
        message = "; ".join(self.errors) if self.errors else "Dữ liệu case JSON không hợp lệ"
        super().__init__(message)


def _normalize_key(key: str) -> str:
    return re.sub(r"[\s_\-]+", "", key.strip().lower())


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _is_finite_number(value: Any) -> bool:
    if isinstance(value, bool):
        return False
    if isinstance(value, int):
        return True
    if isinstance(value, float):
        return math.isfinite(value)
    return False


def _is_zero_number(value: Any) -> bool:
    return _is_finite_number(value) and float(value) == 0.0


def _split_identifier_tokens(key: str) -> list[str]:
    return [tok.lower() for tok in _IDENTIFIER_SPLIT_RE.split(key.strip()) if tok]


def _is_forbidden_bone_key(raw_key: str, parent_path: str) -> bool:
    norm = _normalize_key(raw_key)
    tokens = _split_identifier_tokens(raw_key)
    # HU / Hounsfield / Misch / Lekholm bị cấm ở MỌI nơi (không miễn trừ kể cả trong decision maps).
    if norm in _FORBIDDEN_HU_KEYS_NORMALIZED or any(t in _FORBIDDEN_HU_TOKENS for t in tokens):
        return True
    # Chỉ miễn trừ mã ứng viên ngắn dạng 'd1'..'d4' trong decision.rejected / dominated_by.
    if parent_path in _CANDIDATE_ID_MAP_PATHS and _CANDIDATE_D_ID_RE.fullmatch(raw_key):
        return False
    return norm in _FORBIDDEN_D_CLASS_KEYS_NORMALIZED or any(t in _FORBIDDEN_D_CLASS_TOKENS for t in tokens)


def _is_ai_identity(who: str | None) -> bool:
    raw = (who or "").strip()
    if not raw:
        return True
    w = raw.lower()
    if w in _AI_EXACT_TOKENS or w.startswith(_AI_LONG_PREFIXES):
        return True
    if _AI_SHORT_PREFIX_RE.match(w) or _AI_SHORT_CAMEL_RE.match(raw):
        return True
    for raw_tok in re.split(r"[\s_\-./:]+", raw):
        if not raw_tok:
            continue
        low_tok = raw_tok.lower()
        if low_tok in _AI_EXACT_TOKENS or low_tok.startswith(_AI_LONG_PREFIXES):
            return True
        if _AI_SHORT_PREFIX_RE.match(low_tok) or _AI_SHORT_CAMEL_RE.match(raw_tok):
            return True
    return False


def _is_valid_iso_datetime(value: Any) -> bool:
    if not isinstance(value, str) or not _ISO_DATETIME_RE.fullmatch(value):
        return False
    # Python 3.10 datetime.fromisoformat không chấp nhận hậu tố 'Z' trực tiếp.
    normalized = f"{value[:-1]}+00:00" if value.endswith("Z") else value
    try:
        datetime.fromisoformat(normalized)
    except ValueError:
        return False
    return True


def _json_equal(a: Any, b: Any) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if not (_is_finite_number(a) and _is_finite_number(b)):
            return False
        return a == b
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_json_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_json_equal(a[k], b[k]) for k in a)
    return type(a) is type(b) and a == b


def _reject_json_constant(token: str) -> Any:
    raise SchemaValidationError(
        [f"$: giá trị JSON không hợp lệ ({token!r}) — cấm NaN/Infinity"]
    )


@lru_cache(maxsize=1)
def _load_schema_cached() -> dict[str, Any]:
    if not SCHEMA_PATH.is_file():
        raise SchemaValidationError([f"Không tìm thấy file schema: {SCHEMA_PATH}"])
    raw = SCHEMA_PATH.read_text(encoding="utf-8")
    data = json.loads(raw, parse_constant=_reject_json_constant)
    if not isinstance(data, dict):
        raise SchemaValidationError(["Schema gốc phải là JSON object"])
    return data


def load_schema() -> dict[str, Any]:
    """Đọc và trả về bản sao dict của ``ivn/schema/case.schema.json`` (UTF-8)."""
    return json.loads(json.dumps(_load_schema_cached(), ensure_ascii=False))


# ---------------------------------------------------------------------------
# Bộ kiểm tra cấu trúc theo JSON Schema Draft 2020-12 (zero-dependency)
# ---------------------------------------------------------------------------
def _resolve_ref(ref: str, root_schema: dict[str, Any]) -> dict[str, Any]:
    if not ref.startswith("#/"):
        raise SchemaValidationError([f"Không hỗ trợ $ref ngoài cục bộ: {ref!r}"])
    node: Any = root_schema
    for part in ref[2:].split("/"):
        unescaped = part.replace("~1", "/").replace("~0", "~")
        if not isinstance(node, dict) or unescaped not in node:
            raise SchemaValidationError([f"Không giải được $ref trong schema: {ref!r}"])
        node = node[unescaped]
    if not isinstance(node, dict):
        raise SchemaValidationError([f"$ref không trỏ tới schema object: {ref!r}"])
    return node


def _matches_json_type(instance: Any, expected: str) -> bool:
    if expected == "object":
        return isinstance(instance, dict)
    if expected == "array":
        return isinstance(instance, list)
    if expected == "string":
        return isinstance(instance, str)
    if expected == "boolean":
        return isinstance(instance, bool)
    if expected == "null":
        return instance is None
    if expected == "integer":
        return _is_strict_int(instance)
    if expected == "number":
        return _is_number(instance)
    return False


def _validate_against_schema(
    instance: Any,
    schema: dict[str, Any],
    root_schema: dict[str, Any],
    path: str,
    errors: list[str],
) -> None:
    if "$ref" in schema:
        target = _resolve_ref(schema["$ref"], root_schema)
        _validate_against_schema(instance, target, root_schema, path, errors)

    if "type" in schema:
        expected = schema["type"]
        types = [expected] if isinstance(expected, str) else list(expected)
        if not any(_matches_json_type(instance, t) for t in types):
            errors.append(
                f"{path}: kiểu dữ liệu không hợp lệ (nhận {type(instance).__name__}, yêu cầu {types})"
            )
            return

    if "const" in schema:
        if not _json_equal(instance, schema["const"]):
            errors.append(f"{path}: phải bằng {schema['const']!r}, nhận {instance!r}")

    if "enum" in schema:
        if not any(_json_equal(instance, opt) for opt in schema["enum"]):
            errors.append(f"{path}: giá trị {instance!r} không thuộc tập cho phép {schema['enum']!r}")

    if isinstance(instance, str):
        if "minLength" in schema and len(instance) < schema["minLength"]:
            errors.append(f"{path}: chuỗi quá ngắn (độ dài tối thiểu {schema['minLength']})")
        if "pattern" in schema:
            if "\n" in instance or re.search(schema["pattern"], instance) is None:
                errors.append(f"{path}: chuỗi {instance!r} không khớp mẫu {schema['pattern']!r}")
        if schema.get("format") == "date-time" and not _is_valid_iso_datetime(instance):
            errors.append(f"{path}: không phải thời điểm ISO-8601 hợp lệ: {instance!r}")

    if _is_finite_number(instance):
        if "minimum" in schema and instance < schema["minimum"]:
            errors.append(f"{path}: giá trị {instance} nhỏ hơn ngưỡng tối thiểu {schema['minimum']}")
        if "exclusiveMinimum" in schema and instance <= schema["exclusiveMinimum"]:
            errors.append(f"{path}: giá trị {instance} phải lớn hơn {schema['exclusiveMinimum']}")
        if "maximum" in schema and instance > schema["maximum"]:
            errors.append(f"{path}: giá trị {instance} lớn hơn ngưỡng tối đa {schema['maximum']}")
        if "exclusiveMaximum" in schema and instance >= schema["exclusiveMaximum"]:
            errors.append(f"{path}: giá trị {instance} phải nhỏ hơn {schema['exclusiveMaximum']}")

    if isinstance(instance, list):
        if "minItems" in schema and len(instance) < schema["minItems"]:
            errors.append(f"{path}: mảng cần ít nhất {schema['minItems']} phần tử, nhận {len(instance)}")
        if "maxItems" in schema and len(instance) > schema["maxItems"]:
            errors.append(f"{path}: mảng tối đa {schema['maxItems']} phần tử, nhận {len(instance)}")
        if "items" in schema and isinstance(schema["items"], dict):
            item_schema = schema["items"]
            for idx, elem in enumerate(instance):
                _validate_against_schema(elem, item_schema, root_schema, f"{path}[{idx}]", errors)

    if isinstance(instance, dict):
        for req_key in schema.get("required", ()):
            if req_key not in instance:
                errors.append(f"{path}.{req_key}: thiếu trường bắt buộc {req_key!r}")

        props = schema.get("properties", {})
        pat_props = schema.get("patternProperties", {})
        addl = schema.get("additionalProperties", True)
        prop_names_schema = schema.get("propertyNames")

        for k, v in instance.items():
            child_path = f"{path}.{k}"
            if prop_names_schema is not None:
                _validate_against_schema(k, prop_names_schema, root_schema, f"{child_path}(key)", errors)
            matched_schema = False
            if k in props:
                _validate_against_schema(v, props[k], root_schema, child_path, errors)
                matched_schema = True
            for pat, pat_schema in pat_props.items():
                if re.search(pat, k) is not None:
                    _validate_against_schema(v, pat_schema, root_schema, child_path, errors)
                    matched_schema = True
            if not matched_schema:
                if addl is False:
                    errors.append(f"{child_path}: khóa không được phép trong schema ({k!r})")
                elif isinstance(addl, dict):
                    _validate_against_schema(v, addl, root_schema, child_path, errors)

    if "allOf" in schema:
        for sub in schema["allOf"]:
            _validate_against_schema(instance, sub, root_schema, path, errors)

    if "anyOf" in schema:
        matched = False
        for sub in schema["anyOf"]:
            probe: list[str] = []
            _validate_against_schema(instance, sub, root_schema, path, probe)
            if not probe:
                matched = True
                break
        if not matched:
            errors.append(f"{path}: không thỏa mãn bất kỳ nhánh nào trong anyOf")

    if "oneOf" in schema:
        matches = 0
        for sub in schema["oneOf"]:
            probe = []
            _validate_against_schema(instance, sub, root_schema, path, probe)
            if not probe:
                matches += 1
        if matches != 1:
            errors.append(f"{path}: phải khớp đúng 1 nhánh trong oneOf (khớp {matches})")

    if "not" in schema:
        probe = []
        _validate_against_schema(instance, schema["not"], root_schema, path, probe)
        if not probe:
            errors.append(f"{path}: vi phạm điều kiện phủ định (not)")

    if "if" in schema:
        if_probe: list[str] = []
        _validate_against_schema(instance, schema["if"], root_schema, path, if_probe)
        if not if_probe:
            if "then" in schema:
                _validate_against_schema(instance, schema["then"], root_schema, path, errors)
        elif "else" in schema:
            _validate_against_schema(instance, schema["else"], root_schema, path, errors)


# ---------------------------------------------------------------------------
# Kiểm tra ngữ nghĩa fail-closed đặc thù ImplantVN
# ---------------------------------------------------------------------------
def _walk_global_guards(obj: Any, path: str, errors: list[str]) -> None:
    """Quét đệ quy: NaN/Infinity, khóa PHI, khóa HU/D1-D4, đơn vị lạ."""
    if isinstance(obj, float):
        if not math.isfinite(obj):
            errors.append(f"{path}: giá trị số không hữu hạn ({obj!r}) không hợp lệ trong JSON")
        return

    if isinstance(obj, dict):
        for raw_key, val in obj.items():
            if not isinstance(raw_key, str):
                errors.append(f"{path}: khóa JSON phải là chuỗi, nhận {type(raw_key).__name__}")
                continue
            child_path = f"{path}.{raw_key}"
            norm = _normalize_key(raw_key)

            if norm in _FORBIDDEN_PHI_KEYS_NORMALIZED:
                errors.append(f"{child_path}: khóa định danh bệnh nhân (PHI) bị cấm: {raw_key!r}")

            if _is_forbidden_bone_key(raw_key, path):
                errors.append(
                    f"{child_path}: khóa định lượng HU/D1–D4 bị cấm (CBCT gray value ≠ HU chuẩn): {raw_key!r}"
                )

            if _UNIT_KEY_RE.search(raw_key):
                if isinstance(val, str):
                    if val not in ALLOWED_UNITS:
                        errors.append(
                            f"{child_path}: đơn vị không được hỗ trợ {val!r} "
                            f"(chỉ chấp nhận {sorted(ALLOWED_UNITS)})"
                        )
                elif isinstance(val, dict):
                    for u_key, u_val in val.items():
                        if isinstance(u_val, str) and u_val not in ALLOWED_UNITS:
                            errors.append(
                                f"{child_path}.{u_key}: đơn vị không được hỗ trợ {u_val!r} "
                                f"(chỉ chấp nhận {sorted(ALLOWED_UNITS)})"
                            )

            if path.endswith(".metrics") and isinstance(val, str) and _FORBIDDEN_BONE_VALUE_RE.search(val):
                errors.append(
                    f"{child_path}: giá trị định lượng HU/D1–D4 bị cấm trong metrics ({val!r})"
                )

            _walk_global_guards(val, child_path, errors)
    elif isinstance(obj, (list, tuple)):
        for idx, elem in enumerate(obj):
            _walk_global_guards(elem, f"{path}[{idx}]", errors)


def _check_unmeasured_fields(
    section: dict[str, Any],
    section_path: str,
    numeric_fields: tuple[str, ...],
    extra_null_fields: tuple[str, ...],
    errors: list[str],
    *,
    reason_status: str,
) -> None:
    for fld in numeric_fields:
        if fld not in section:
            continue
        val = section[fld]
        if val is None:
            continue
        if _is_zero_number(val):
            errors.append(
                f"{section_path}.{fld}: giá trị đo = 0 ở trường chưa đo (phải là null), "
                f"review_status={reason_status!r}"
            )
        elif _is_number(val):
            errors.append(
                f"{section_path}.{fld}: trường chưa đo (review_status={reason_status!r}) "
                f"nhưng có giá trị số {val!r} (phải là null)"
            )
    for fld in extra_null_fields:
        if fld in section and section[fld] is not None:
            errors.append(
                f"{section_path}.{fld}: trường chưa đo (review_status={reason_status!r}) phải là null"
            )


def _check_semantic_rules(data: dict[str, Any], errors: list[str]) -> None:
    # 1. Metadata lõi
    sv = data.get("schema_version")
    if not isinstance(sv, str) or not _SEMVER_RE.fullmatch(sv):
        errors.append(f"$.schema_version: thiếu hoặc sai định dạng semver: {sv!r}")

    cid = data.get("case_id")
    if not isinstance(cid, str) or not _CASE_ID_RE.fullmatch(cid):
        errors.append(
            f"$.case_id: phải là mã ca ẩn danh khớp ^IVN-[A-Z0-9]+(?:-[A-Z0-9]+)*$, nhận {cid!r}"
        )

    cf = data.get("coordinate_frame")
    if cf != COORDINATE_FRAME:
        errors.append(f"$.coordinate_frame: hệ tọa độ bắt buộc là {COORDINATE_FRAME!r}, nhận {cf!r}")

    fdi = data.get("site_fdi")
    if fdi is not None and (not _is_strict_int(fdi) or fdi not in VALID_SITE_FDI):
        errors.append(f"$.site_fdi: mã răng FDI không hợp lệ (nhận {fdi!r}; nếu chưa chọn phải là null, cấm 0)")

    units = data.get("units")
    if not isinstance(units, dict):
        errors.append(f"$.units: phải là object khai báo đơn vị chuẩn (mm, mm3/cm3, deg, VND), nhận {units!r}")
    else:
        if units.get("length") != "mm":
            errors.append(f"$.units.length: đơn vị chiều dài bắt buộc là 'mm', nhận {units.get('length')!r}")
        if units.get("volume") not in ALLOWED_VOLUME_UNITS:
            errors.append(
                f"$.units.volume: đơn vị thể tích bắt buộc thuộc {sorted(ALLOWED_VOLUME_UNITS)}, "
                f"nhận {units.get('volume')!r}"
            )
        if units.get("angle") != "deg":
            errors.append(f"$.units.angle: đơn vị góc bắt buộc là 'deg', nhận {units.get('angle')!r}")
        if units.get("currency") != "VND":
            errors.append(f"$.units.currency: đơn vị tiền tệ bắt buộc là 'VND', nhận {units.get('currency')!r}")

    # 2. Source consistency
    source = data.get("source")
    if isinstance(source, dict):
        if source.get("pano") is None and source.get("pano_source") is not None:
            errors.append("$.source.pano_source: không có nguồn pano nhưng lại khai báo pano_source")

    # 3. QC: nếu registration_ok là null hoặc bị bỏ trống thì registration_tre_mm không được là 0 hay số
    qc = data.get("qc")
    if isinstance(qc, dict) and not isinstance(qc.get("registration_ok"), bool):
        tre = qc.get("registration_tre_mm")
        if tre is not None:
            if _is_zero_number(tre):
                errors.append("$.qc.registration_tre_mm: giá trị đo = 0 ở trường chưa đo (phải là null)")
            else:
                errors.append("$.qc.registration_tre_mm: registration_ok chưa xác nhận nên TRE phải là null")

    # 4. Measurements: null != 0, đơn vị khớp trường, trường suy dẫn phải null khi value_mm=null
    measurements = data.get("measurements")
    if isinstance(measurements, list):
        for idx, m in enumerate(measurements):
            mpath = f"$.measurements[{idx}]"
            if not isinstance(m, dict):
                continue
            has_mm = "value_mm" in m
            has_deg = "value_deg" in m
            if has_mm and has_deg:
                errors.append(f"{mpath}: một phép đo không được chứa đồng thời cả 'value_mm' và 'value_deg'")

            mstatus = m.get("review_status")
            if mstatus in UNMEASURED_STATUSES:
                _check_unmeasured_fields(
                    m,
                    mpath,
                    numeric_fields=("value_mm", "value_deg", "value_after_budget_mm", "discretization_mm"),
                    extra_null_fields=(
                        "collision",
                        "interior_overlap",
                        "contact_within_discretization",
                        "closest_implant_point_lps",
                    ),
                    errors=errors,
                    reason_status=str(mstatus),
                )
            elif mstatus == "approved":
                if m.get("value_mm") is None and m.get("value_deg") is None:
                    errors.append(f"{mpath}: không thể duyệt (approved) phép đo khi giá trị còn null")

            # Bất kể review_status (kể cả draft_ai/under_review): khi giá trị đo là null thì các trường suy dẫn phải null
            if (
                ((has_mm and m.get("value_mm") is None) or (has_deg and m.get("value_deg") is None))
                and mstatus not in UNMEASURED_STATUSES
            ):
                _check_unmeasured_fields(
                    m,
                    mpath,
                    numeric_fields=("value_after_budget_mm", "discretization_mm"),
                    extra_null_fields=(
                        "collision",
                        "interior_overlap",
                        "contact_within_discretization",
                        "closest_implant_point_lps",
                    ),
                    errors=errors,
                    reason_status="value=null",
                )

            # Kiểm tra unit khớp kiểu value (chặt chẽ: mm <-> value_mm, deg <-> value_deg)
            m_unit = m.get("unit")
            if isinstance(m_unit, str):
                if m_unit not in ALLOWED_MEASUREMENT_UNITS:
                    errors.append(
                        f"{mpath}.unit: đơn vị phép đo không hợp lệ {m_unit!r} "
                        f"(chỉ chấp nhận {sorted(ALLOWED_MEASUREMENT_UNITS)})"
                    )
                elif has_mm and not has_deg and m_unit != "mm":
                    errors.append(f"{mpath}.unit: phép đo dùng value_mm phải có unit='mm', nhận {m_unit!r}")
                elif has_deg and not has_mm and m_unit != "deg":
                    errors.append(f"{mpath}.unit: phép đo dùng value_deg phải có unit='deg', nhận {m_unit!r}")

            # Kiểm tra value_after_budget_mm = value_mm - error_budget_mm
            v_mm = m.get("value_mm")
            eb = m.get("error_budget_mm")
            v_after = m.get("value_after_budget_mm")
            if _is_finite_number(v_mm) and _is_finite_number(eb) and _is_finite_number(v_after):
                if abs((float(v_mm) - float(eb)) - float(v_after)) > 1e-2:
                    errors.append(
                        f"{mpath}.value_after_budget_mm: không khớp value_mm - error_budget_mm "
                        f"({v_mm} - {eb} != {v_after})"
                    )

    # 5. Width profile rows (width_before / width_after_target):
    #    - axis_in_bone=False -> width_mm, deficit_mm phải null
    #    - width_mm phải > 0 khi khác null (cấm 0.0)
    #    - width_mm=null -> deficit_mm phải null
    #    - kế thừa trạng thái chưa đo từ case.review_status nếu dòng bỏ trống review_status
    top_unmeasured = data.get("review_status") in UNMEASURED_STATUSES
    for wkey in ("width_before", "width_after_target"):
        rows = data.get(wkey)
        if not isinstance(rows, list):
            continue
        for idx, row in enumerate(rows):
            rpath = f"$.{wkey}[{idx}]"
            if not isinstance(row, dict):
                continue
            rstatus = row.get("review_status")
            effective_unmeasured = (rstatus in UNMEASURED_STATUSES) or (rstatus is None and top_unmeasured)
            if effective_unmeasured:
                _check_unmeasured_fields(
                    row,
                    rpath,
                    numeric_fields=("width_mm", "deficit_mm"),
                    extra_null_fields=(),
                    errors=errors,
                    reason_status=str(rstatus or data.get("review_status")),
                )
            if row.get("axis_in_bone") is False:
                for fld in ("width_mm", "deficit_mm"):
                    val = row.get(fld)
                    if val is not None:
                        if _is_zero_number(val):
                            errors.append(
                                f"{rpath}.{fld}: giá trị đo = 0 ở trường chưa đo (phải là null) khi axis_in_bone=False"
                            )
                        else:
                            errors.append(f"{rpath}.{fld}: phải là null khi axis_in_bone=False")
            w_val = row.get("width_mm")
            if _is_zero_number(w_val):
                errors.append(
                    f"{rpath}.width_mm: giá trị đo = 0 ở trường chưa đo (phải là null hoặc > 0 khi axis_in_bone=True)"
                )
            if w_val is None and row.get("deficit_mm") is not None:
                d_val = row.get("deficit_mm")
                if _is_zero_number(d_val):
                    errors.append(
                        f"{rpath}.deficit_mm: giá trị đo = 0 ở trường chưa đo (phải là null) khi width_mm=null"
                    )
                else:
                    errors.append(f"{rpath}.deficit_mm: phải là null khi width_mm=null")

    # 6. Implant
    implant = data.get("implant")
    if isinstance(implant, dict):
        istatus = implant.get("review_status")
        if istatus in UNMEASURED_STATUSES:
            _check_unmeasured_fields(
                implant,
                "$.implant",
                numeric_fields=("diameter_mm", "length_mm", "graft_volume_mm3"),
                extra_null_fields=("entry_lps", "platform_lps", "apex_lps", "axis_lps"),
                errors=errors,
                reason_status=str(istatus),
            )
        axis = implant.get("axis_lps")
        if isinstance(axis, list) and len(axis) == 3 and all(_is_finite_number(x) for x in axis):
            norm = math.sqrt(sum(float(x) ** 2 for x in axis))
            if norm < 1e-9:
                errors.append("$.implant.axis_lps: vector trục implant suy biến (độ dài = 0)")
        if implant.get("graft_type") == "none" and implant.get("graft_volume_mm3") is not None:
            gv = implant.get("graft_volume_mm3")
            if _is_zero_number(gv):
                errors.append(
                    "$.implant.graft_volume_mm3: giá trị đo = 0 ở trường chưa đo (phải là null) khi graft_type='none'"
                )
            else:
                errors.append("$.implant.graft_volume_mm3: graft_type='none' nên graft_volume_mm3 phải là null")

    # 7. Augmentation
    aug = data.get("augmentation")
    if isinstance(aug, dict):
        astatus = aug.get("review_status")
        if astatus in UNMEASURED_STATUSES:
            _check_unmeasured_fields(
                aug,
                "$.augmentation",
                numeric_fields=(
                    "planned_volume_mm3",
                    "planned_volume_cm3",
                    "discretization_uncertainty_mm3",
                    "voxel_count",
                    "voxel_volume_mm3",
                    "target_removes_existing_bone_voxels",
                ),
                extra_null_fields=(),
                errors=errors,
                reason_status=str(astatus),
            )
        if aug.get("clinician_indicated") in (False, None):
            for fld in ("planned_volume_mm3", "planned_volume_cm3", "discretization_uncertainty_mm3", "voxel_count"):
                val = aug.get(fld)
                if val is not None:
                    if _is_zero_number(val):
                        errors.append(
                            f"$.augmentation.{fld}: giá trị đo = 0 ở trường chưa đo (phải là null) "
                            f"khi clinician_indicated={aug.get('clinician_indicated')!r}"
                        )
                    else:
                        errors.append(
                            f"$.augmentation.{fld}: phải là null khi clinician_indicated={aug.get('clinician_indicated')!r}"
                        )
        v_mm3 = aug.get("planned_volume_mm3")
        v_cm3 = aug.get("planned_volume_cm3")
        if _is_finite_number(v_mm3) and _is_finite_number(v_cm3):
            expected_cm3 = float(v_mm3) / 1000.0
            if abs(float(v_cm3) - expected_cm3) > max(1e-3, 1e-4 * abs(expected_cm3)):
                errors.append(
                    f"$.augmentation.planned_volume_cm3: không khớp planned_volume_mm3 / 1000 "
                    f"({v_cm3} != {expected_cm3:.6f})"
                )

    # 8. Bone quality (chỉ định tính — cấm HU / D1-D4 và AI tự đánh giá)
    bq = data.get("bone_quality")
    if isinstance(bq, dict):
        for fld in ("cortical", "trabecular", "defect", "note"):
            val = bq.get(fld)
            if isinstance(val, str) and _FORBIDDEN_BONE_VALUE_RE.search(val):
                errors.append(
                    f"$.bone_quality.{fld}: cấm tuyên bố định lượng HU hoặc phân loại D1–D4 "
                    f"trong đánh giá chất lượng xương định tính ({val!r})"
                )
        ev_by = bq.get("evaluated_by")
        if ev_by is not None and _is_ai_identity(ev_by if isinstance(ev_by, str) else None):
            errors.append(
                f"$.bone_quality.evaluated_by: đánh giá chất lượng xương phải do bác sĩ thực hiện, không phải AI/agent ({ev_by!r})"
            )

    # 9. Options & Implant candidates
    for list_key in ("options", "implant_candidates"):
        items = data.get(list_key)
        if not isinstance(items, list):
            continue
        seen_ids: set[str] = set()
        for idx, item in enumerate(items):
            ipath = f"$.{list_key}[{idx}]"
            if not isinstance(item, dict):
                continue
            oid = item.get("id")
            if isinstance(oid, str):
                if oid in seen_ids:
                    errors.append(f"{ipath}.id: trùng id {oid!r} trong {list_key}")
                seen_ids.add(oid)
            plan = item.get("plan")
            if isinstance(plan, dict):
                axis = plan.get("axis_lps")
                if isinstance(axis, list) and len(axis) == 3 and all(_is_finite_number(x) for x in axis):
                    if math.sqrt(sum(float(x) ** 2 for x in axis)) < 1e-9:
                        errors.append(f"{ipath}.plan.axis_lps: vector trục implant suy biến (độ dài = 0)")
            cost_summary = item.get("cost_summary")
            if isinstance(cost_summary, dict):
                _check_priced_option_math(cost_summary, f"{ipath}.cost_summary", errors)

    # 10. Decision & Config human approver guards
    decision = data.get("decision")
    if isinstance(decision, dict):
        for fld in ("config_approved_by", "selected_by"):
            who = decision.get(fld)
            if who is not None and _is_ai_identity(who if isinstance(who, str) else None):
                errors.append(f"$.decision.{fld}: phải là người có chuyên môn, không phải AI/agent ({who!r})")

    cfg = data.get("config")
    if isinstance(cfg, dict):
        who = cfg.get("approved_by")
        if who is not None and _is_ai_identity(who if isinstance(who, str) else None):
            errors.append(f"$.config.approved_by: cấu hình ngưỡng phải do người duyệt, không phải AI/agent ({who!r})")

    # 11. Cost: null != 0 + nhất quán trạng thái duyệt + khớp tổng cấu phần
    cost = data.get("cost")
    if isinstance(cost, dict):
        cstatus = cost.get("review_status")
        total = cost.get("total_vnd")
        if cstatus in UNMEASURED_STATUSES:
            _check_unmeasured_fields(
                cost,
                "$.cost",
                numeric_fields=("total_vnd",),
                extra_null_fields=("has_uncertain_components", "within_budget"),
                errors=errors,
                reason_status=str(cstatus),
            )
        if cstatus == "approved":
            if total is None:
                errors.append("$.cost.total_vnd: cost ở trạng thái 'approved' bắt buộc có total_vnd (không được null)")
            if cost.get("approved") is not True:
                errors.append("$.cost.approved: cost ở trạng thái 'approved' bắt buộc có approved=True")
        if (
            cstatus in UNMEASURED_STATUSES
            or cstatus in {"rejected", "superseded"}
            or total is None
        ) and cost.get("approved") is True:
            errors.append(
                f"$.cost.approved: không được đặt approved=True khi review_status={cstatus!r} hoặc total_vnd=null"
            )
        comps = cost.get("components")
        if isinstance(comps, list) and comps and _is_strict_int(total):
            _check_components_sum(comps, total, "$.cost", errors)
        priced_opts = cost.get("options")
        if isinstance(priced_opts, list):
            for idx, po in enumerate(priced_opts):
                if isinstance(po, dict):
                    _check_priced_option_math(po, f"$.cost.options[{idx}]", errors)

    # 12. Clinician approval & top-level approval consistency (AGENTS.md luật 7 + ivn.review)
    approval = data.get("clinician_approval")
    if isinstance(approval, dict):
        ap_by = approval.get("approved_by")
        if ap_by is not None and _is_ai_identity(ap_by if isinstance(ap_by, str) else None):
            errors.append(
                f"$.clinician_approval.approved_by: AI/agent không được duyệt ca ({ap_by!r})"
            )
        if approval.get("status") == "approved":
            if not isinstance(ap_by, str) or _is_ai_identity(ap_by):
                errors.append("$.clinician_approval.approved_by: ca đã duyệt bắt buộc có người duyệt hợp lệ")
            if not _is_valid_iso_datetime(approval.get("approved_at")):
                errors.append("$.clinician_approval.approved_at: ca đã duyệt bắt buộc có thời điểm ISO-8601 hợp lệ")

    if data.get("review_status") == "approved":
        if not isinstance(approval, dict) or approval.get("status") != "approved":
            errors.append("$.clinician_approval.status: review_status='approved' đòi hỏi clinician_approval.status='approved'")
        if isinstance(measurements, list):
            for idx, m in enumerate(measurements):
                if isinstance(m, dict) and m.get("review_status") != "approved":
                    errors.append(
                        f"$.measurements[{idx}].review_status: ca đã duyệt (approved) "
                        f"nhưng phép đo có trạng thái {m.get('review_status')!r}"
                    )
        if isinstance(implant, dict) and implant.get("review_status") != "approved":
            errors.append(
                f"$.implant.review_status: ca đã duyệt (approved) "
                f"nhưng implant có trạng thái {implant.get('review_status')!r}"
            )
        if isinstance(aug, dict):
            if aug.get("review_status") != "approved":
                errors.append(
                    f"$.augmentation.review_status: ca đã duyệt (approved) "
                    f"nhưng augmentation có trạng thái {aug.get('review_status')!r}"
                )
            if aug.get("clinician_indicated") is True and aug.get("planned_volume_mm3") is None:
                errors.append(
                    "$.augmentation.planned_volume_mm3: ca đã duyệt với chỉ định ghép xương không được để null"
                )
        for sec_name, sec_obj, status_key in (
            ("cost", cost, "review_status"),
            ("decision", decision, "review_status"),
            ("bone_quality", bq, "review_status"),
            ("anatomy", data.get("anatomy"), "segmentation_review_status"),
            ("segmentation", data.get("segmentation"), "review_status"),
            ("prosthetic_plan", data.get("prosthetic_plan"), "review_status"),
        ):
            if isinstance(sec_obj, dict) and status_key in sec_obj:
                sec_status = sec_obj.get(status_key)
                if sec_status != "approved":
                    errors.append(
                        f"$.{sec_name}.{status_key}: ca đã duyệt (approved) "
                        f"nhưng mục {sec_name} có trạng thái {sec_status!r}"
                    )

    # 13. Artifacts DAG consistency với ivn.review
    artifacts = data.get("artifacts")
    if isinstance(artifacts, list):
        by_id: dict[str, dict[str, Any]] = {}
        for idx, art in enumerate(artifacts):
            if not isinstance(art, dict):
                continue
            aid = art.get("id")
            if isinstance(aid, str):
                if aid in by_id:
                    errors.append(f"$.artifacts[{idx}].id: trùng artifact id {aid!r}")
                by_id[aid] = art
        for idx, art in enumerate(artifacts):
            if not isinstance(art, dict):
                continue
            apath = f"$.artifacts[{idx}]"
            if data.get("review_status") == "approved" and art.get("state") != "approved":
                errors.append(
                    f"{apath}.state: ca đã duyệt (approved) nhưng artifact có trạng thái {art.get('state')!r}"
                )
            deps = art.get("depends_on")
            if not isinstance(deps, list):
                continue
            for dep in deps:
                if dep not in by_id:
                    errors.append(f"{apath}.depends_on: phụ thuộc {dep!r} không tồn tại trong artifacts")
                elif art.get("state") == "approved" and by_id[dep].get("state") != "approved":
                    errors.append(
                        f"{apath}.state: artifact 'approved' nhưng upstream {dep!r} "
                        f"đang ở trạng thái {by_id[dep].get('state')!r}"
                    )


def _check_components_sum(
    components: list[Any],
    total_vnd: int,
    base_path: str,
    errors: list[str],
) -> None:
    running = 0
    all_valid = True
    for idx, comp in enumerate(components):
        if not isinstance(comp, dict):
            all_valid = False
            continue
        qty = comp.get("quantity")
        unit_p = comp.get("unit_price_vnd")
        sub = comp.get("subtotal_vnd")
        if _is_strict_int(qty) and _is_strict_int(unit_p) and _is_strict_int(sub):
            if qty * unit_p != sub:
                errors.append(
                    f"{base_path}.components[{idx}].subtotal_vnd: "
                    f"{qty} * {unit_p} != {sub}"
                )
            running += sub
        else:
            all_valid = False
    if all_valid and running != total_vnd:
        errors.append(f"{base_path}.total_vnd: tổng cấu phần ({running}) != total_vnd ({total_vnd})")


def _check_priced_option_math(priced: dict[str, Any], base_path: str, errors: list[str]) -> None:
    comps = priced.get("components")
    total = priced.get("total_vnd")
    if isinstance(comps, list) and _is_strict_int(total):
        _check_components_sum(comps, total, base_path, errors)


def _format_jsonschema_error(err: Any) -> str:
    parts = ["$"]
    for p in err.absolute_path:
        if isinstance(p, int):
            parts.append(f"[{p}]")
        else:
            parts.append(f".{p}")
    return f"{''.join(parts)}: {err.message}"


def _dedupe(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


def validate_case(data: dict[str, Any]) -> None:
    """Kiểm tra ``data`` theo ``case.schema.json`` và các quy tắc fail-closed của ImplantVN.

    Raises:
        SchemaValidationError: kèm ``.errors`` liệt kê đầy đủ đường dẫn và lý do lỗi.
    """
    if not isinstance(data, dict):
        raise SchemaValidationError([f"$: gốc case JSON phải là object (dict), nhận {type(data).__name__}"])

    schema = _load_schema_cached()
    errors: list[str] = []

    # 1. Quét toàn cục: NaN/Inf, PHI, HU/D1-D4, đơn vị lạ
    _walk_global_guards(data, "$", errors)

    # 2. Kiểm tra ngữ nghĩa đặc thù (bao gồm null != 0)
    _check_semantic_rules(data, errors)

    # 3. Kiểm tra cấu trúc theo case.schema.json (zero-dependency built-in)
    _validate_against_schema(data, schema, schema, "$", errors)

    # 4. Nếu jsonschema có mặt trong môi trường, kiểm chéo thêm bằng Draft202012Validator
    if Draft202012Validator is not None:
        validator = Draft202012Validator(schema)
        for err in sorted(
            validator.iter_errors(data),
            key=lambda e: tuple((0, p) if isinstance(p, int) else (1, str(p)) for p in e.absolute_path),
        ):
            errors.append(_format_jsonschema_error(err))

    cleaned = _dedupe(errors)
    if cleaned:
        raise SchemaValidationError(cleaned)


def dumps_case(data: dict[str, Any], *, indent: int | None = 2) -> str:
    """Validate và tuần tự hóa case dict sang chuỗi JSON chuẩn (UTF-8, cấm NaN/Infinity)."""
    validate_case(data)
    try:
        return json.dumps(data, ensure_ascii=False, allow_nan=False, indent=indent)
    except (TypeError, ValueError) as exc:
        raise SchemaValidationError([f"$: không thể tuần tự hóa JSON hợp lệ: {exc}"]) from exc


def loads_case(raw_json: str) -> dict[str, Any]:
    """Đọc chuỗi JSON nghiêm ngặt (cấm NaN/Infinity) và validate theo schema."""
    if not isinstance(raw_json, str):
        raise SchemaValidationError([f"$: đầu vào phải là chuỗi JSON, nhận {type(raw_json).__name__}"])
    try:
        parsed = json.loads(raw_json, parse_constant=_reject_json_constant)
    except SchemaValidationError:
        raise
    except json.JSONDecodeError as exc:
        raise SchemaValidationError([f"$: JSON không hợp lệ tại dòng {exc.lineno}, cột {exc.colno}: {exc.msg}"]) from exc
    validate_case(parsed)
    return parsed


def validate_case_file(path: str | Path) -> dict[str, Any]:
    """Đọc file ``case.json`` (UTF-8), kiểm tra schema + ngữ nghĩa, trả về dict đã hợp lệ."""
    case_path = Path(path)
    if not case_path.is_file():
        raise SchemaValidationError([f"Không tìm thấy file case JSON: {case_path.name}"])
    try:
        text = case_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise SchemaValidationError([f"Không đọc được file {case_path.name}: {exc}"]) from exc
    return loads_case(text)


__all__ = [
    "ALLOWED_MEASUREMENT_UNITS",
    "ALLOWED_UNITS",
    "ALLOWED_VOLUME_UNITS",
    "ARTIFACT_REVIEW_STATUSES",
    "CASE_REVIEW_STATUSES",
    "COORDINATE_FRAME",
    "MEASUREMENT_REVIEW_STATUSES",
    "SCHEMA_PATH",
    "SCHEMA_VERSION",
    "UNMEASURED_STATUSES",
    "VALID_SITE_FDI",
    "SchemaValidationError",
    "dumps_case",
    "load_schema",
    "loads_case",
    "validate_case",
    "validate_case_file",
]
