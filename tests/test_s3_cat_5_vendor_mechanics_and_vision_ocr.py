"""Fictional vendor protocols and offline OCR boundaries for S3-CAT-5."""
from __future__ import annotations

from dataclasses import replace
import json
import math
from pathlib import Path
import subprocess
from types import SimpleNamespace

import pytest

from tests.test_s3_cat_3_multi_catalog_t24 import _make_legacy_unscoped_unlock
from tests.test_s3_cat_4_export_gate_wiring import _fake_session, _make_ready_bundle, _write_json
from tests.test_s3_cat_4_pdf_extract_and_gitignore import _build_two_page_synthetic_pdf, extractor
from tests.test_import_vendor_catalog import _populate_valid_staging, _write_csv, _write_synthetic_pdf, importer
from ImplantVNLib.logic import real_plan, real_unlock
from ImplantVNLib.logic.drill_sequence_qc_step import evaluate_drilling_sequence_with_preset
from ivn import catalog, real_setup, report_data
from ivn.drill_protocol import build_drilling_sequence, build_drill_stop_mesh
from ivn.guide import GuideError
from ivn.guide_window import WindowDrillStop, check_drill_stop, drill_stop_pocket, measure_window_stl
from ivn.kit_compatibility_matrix import KitCompatibilityError, build_kit_compatibility_matrix

RATIONALE = "Manufacturer instructions specify a pilot followed by the final drill."


def _bundle(mode="sleeve_in_sleeve", flat=False):
    data = _make_ready_bundle(flat_protocol=flat)
    kit = data["drill_kit"]
    kit["guidance_type"] = mode
    if mode != "c_stop":
        kit.pop("drill_stop")
    if mode == "sleeve_in_sleeve":
        kit.update(key_id_mm=4.1, key_od_mm=4.8, key_height_mm=1.0)
    if mode == "integrated_collar":
        kit["stopper_diameter_mm"] = 5.1
    audit = kit if flat else kit["drill_protocol"][0]
    audit.update(allow_two_step_protocol=True, two_step_rationale=RATIONALE)
    steps = kit["drill_protocol"] if flat else audit["steps"]
    steps.pop(1)
    steps[1]["step_index"] = 2
    # Nominal 19.8 mm plus 1 mm for a key. The pilot tip is 0.4 mm shorter.
    steps[0].update(tip_length_mm=0.3, collar_height_mm=0.9 if mode == "sleeve_in_sleeve" else 1.9)
    steps[1]["collar_height_mm"] = 0.5 if mode == "sleeve_in_sleeve" else 1.5
    return data


def _codes(data):
    return catalog._validate_commercial_dicts(data, strict_provenance=True)["summary"]["error_codes"]


def _install(tmp_path, monkeypatch, data):
    path = _write_json(tmp_path / "kit.json", data)
    monkeypatch.delenv(real_unlock.ENV_CATALOG_DIR, raising=False)
    monkeypatch.setenv(real_unlock.ENV_CATALOG_FILE, str(path))
    return path


@pytest.mark.parametrize("flat", [True, False])
@pytest.mark.parametrize("mode", catalog.ALLOWED_GUIDANCE_TYPES)
def test_verified_session_depth_qc_t24_and_report(tmp_path, monkeypatch, flat, mode):
    data = _bundle(mode, flat)
    assert not _codes(data)
    real_setup.validate_catalog(data)
    _install(tmp_path, monkeypatch, data)
    session = _fake_session()
    build = real_plan.build_verified_drilling_sequence_for_session_impl
    seq = build(session, selected_kit_ref="ALP-KIT-1")
    assert seq is not None and seq.kit.guidance_type == mode
    assert build(session, selected_kit_ref="other") is None
    keyed = mode == "sleeve_in_sleeve"
    assert [s.tip_depth_mm for s in seq.steps] == ([21.1, 21.5] if keyed else [20.1, 20.5])
    assert [s.collar_height_mm for s in seq.steps] == ([0.9, 0.5] if keyed else [1.9, 1.5])
    assert [s.tip_length_mm for s in seq.steps] == [0.3, 0.7]
    qc, _, _ = evaluate_drilling_sequence_with_preset(seq)
    assert [s.target_depth_mm for s in qc.steps] == [10.3, 10.7]
    sec = report_data.build_drill_protocol_section(seq)
    assert sec["tables"][0]["allow_two_step_protocol"] is True
    assert sec["tables"][0]["two_step_rationale"] == RATIONALE
    assert "0.30–0.70" in str(sec["items"])
    plan = dict(seq.plan.to_dict(), drill_depth_mm=seq.steps[-1].tip_depth_mm)
    report_data._site_protocol_table([{"plan": plan}], seq)
    plan["drill_depth_mm"] = seq.steps[0].tip_depth_mm
    with pytest.raises(GuideError):
        report_data._site_protocol_table([{"plan": plan}], seq)
    unlock = _make_legacy_unscoped_unlock(0.7)
    real_setup.check_pair(data, unlock, registered_catalog_count=1)
    with pytest.raises(real_setup.SetupError):
        real_setup.check_pair(data, _make_legacy_unscoped_unlock(0.3), registered_catalog_count=1)
    if mode != "c_stop":
        req = WindowDrillStop(seq, 1, (1.0, 0.0, 0.0))
        with pytest.raises(GuideError):
            build_drill_stop_mesh(seq, step_index=1, opening_direction_lps=req.opening_direction_lps)
        with pytest.raises(GuideError):
            drill_stop_pocket(req, 0.1, 0.1)
        with pytest.raises(GuideError):
            check_drill_stop(req, None, (), None, None)
        with pytest.raises(GuideError):
            measure_window_stl(tmp_path, None, (), (), minimum_clearance_mm=1, minimum_wall_mm=1, drill_stop=req)
        bad = replace(seq.kit, drills=seq.kit.drills[:1])
        blocked = report_data.resolve_drill_protocol_section(seq.plan, seq.sleeve, bad, seq.catalog_review)
        assert blocked["status_code"] == report_data.DRILL_CODE_INVALID_KIT


@pytest.mark.parametrize("value", [None, True, 1, "", "C_STOP", [], "unknown"])
def test_guidance_type_closed_set(value):
    data = _make_ready_bundle()
    data["drill_kit"]["guidance_type"] = value
    assert "INVALID_GUIDANCE_TYPE" in _codes(data)


@pytest.mark.parametrize("where", ["root", "sleeve", "protocol", "step"])
def test_guidance_type_only_on_kit(where):
    data = _bundle()
    p = data["drill_kit"]["drill_protocol"][0]
    target = dict(root=data, sleeve=data["components"][0], protocol=p, step=p["steps"][0])[where]
    target["guidance_type"] = "c_stop"
    assert "INVALID_GUIDANCE_TYPE" in _codes(data)


@pytest.mark.parametrize("field,value,code", [
    ("drill_stop", {}, "CONFLICTING_GUIDANCE_FIELDS"),
    ("key_id_mm", 0, "INVALID_KEY_GEOMETRY"),
    ("key_id_mm", True, "INVALID_KEY_GEOMETRY"),
    ("key_id_mm", 4.8, "INVALID_KEY_GEOMETRY"),
    ("key_od_mm", 5.0, "KEY_EXCEEDS_SLEEVE_ID"),
    ("key_id_mm", 3.8, "DRILL_EXCEEDS_KEY_ID"),
    ("key_height_mm", None, "INVALID_KEY_HEIGHT"),
    ("key_height_mm", 0, "INVALID_KEY_HEIGHT"),
    # Flush with a positive declared collar in a vendor mechanical-stop mode.
    ("key_height_mm", 1.5, "DRILL_COLLAR_HEIGHT_MISMATCH"),
    ("key_height_mm", math.nextafter(1.5, 2), "DRILL_WORKING_LENGTH_INSUFFICIENT"),
])
def test_exact_key_boundaries(field, value, code):
    data = _bundle()
    data["drill_kit"][field] = value
    assert code in _codes(data)


def test_key_priority_and_integrated_boundaries():
    data = _bundle()
    kit = data["drill_kit"]
    kit["key_od_mm"] = 5
    data["components"][0].update(key_id_mm=4.1, key_od_mm=4.8)
    assert not _codes(data)
    kit["drill_protocol"][0].update(key_id_mm=3.8, key_od_mm=4.8)
    assert "DRILL_EXCEEDS_KEY_ID" in _codes(data)
    data = _bundle("integrated_collar")
    kit = data["drill_kit"]
    kit["stopper_diameter_mm"] = 5
    assert "STOPPER_CANNOT_SEAT_ON_SLEEVE" in _codes(data)
    kit["stopper_diameter_mm"] = math.nextafter(5.0, 6.0)
    assert not _codes(data)
    data["components"][0]["inner_diameter_mm"] = 3.8
    assert "DRILL_EXCEEDS_SLEEVE_BORE" in _codes(data)
    kit["drill_stop"] = {}
    assert "CONFLICTING_GUIDANCE_FIELDS" in _codes(data)


@pytest.mark.parametrize("value", [True, 0, 0.049999, 10.01, math.nan, math.inf, "0.2"])
def test_invalid_step_tip(value):
    data = _bundle()
    data["drill_kit"]["drill_protocol"][0]["steps"][0]["tip_length_mm"] = value
    assert "INVALID_DRILL_TIP_LENGTH" in _codes(data)


def test_tip_envelope_and_detached_tampering(tmp_path, monkeypatch):
    data = _bundle()
    path = _install(tmp_path, monkeypatch, data)
    session = _fake_session()
    seq = real_plan.build_verified_drilling_sequence_for_session_impl(session)
    assert seq
    first, last = seq.kit.drills
    for tip in (True, math.inf, 0.04999, math.nextafter(0.7, 1.0)):
        with pytest.raises(GuideError):
            build_drilling_sequence(seq.plan, seq.sleeve, replace(
                seq.kit, drills=(replace(first, tip_length_mm=tip), last)), seq.catalog_review)
    for kit in (replace(seq.kit, key_height_mm=1.1), replace(seq.kit, allow_two_step_protocol=1),
                replace(seq.kit, drills=(replace(first, tip_length_mm=0.4), last)),
                replace(seq.kit, two_step_rationale="Changed after initial review.")):
        assert real_plan._verify_real_catalog_match(session.current_real_pose(), replace(seq, kit=kit))
    step = data["drill_kit"]["drill_protocol"][0]["steps"][0]
    step["tip_length_mm"] = math.nextafter(0.7, 1.0)
    assert "DRILL_STEP_TIP_EXCEEDS_KIT_ENVELOPE" in _codes(data)
    step.update(tip_length_mm=0.05, collar_height_mm=1.15)
    assert not _codes(data)
    _write_json(path, data)
    assert real_plan._verify_real_catalog_match(session.current_real_pose(), seq)


@pytest.mark.parametrize("value", [None, 42, "short", "x" * 501, "x" * 9 + " ", "invalid\nreason",
                                   "Reviewed 800 HU", "PatientName confidential", "TEMPLATE_PLACEHOLDER_NOT_CLINICAL"])
def test_two_step_requires_clean_rationale(value):
    data = _bundle()
    data["drill_kit"]["drill_protocol"][0]["two_step_rationale"] = value
    assert "MISSING_TWO_STEP_RATIONALE" in _codes(data)


def test_two_step_permission_and_roles():
    data = _bundle()
    proto = data["drill_kit"]["drill_protocol"][0]
    proto["allow_two_step_protocol"] = 1
    assert "INVALID_ALLOW_TWO_STEP_PROTOCOL" in _codes(data)
    proto["allow_two_step_protocol"] = False
    assert "SHORT_DRILL_PROTOCOL" in _codes(data)
    proto["allow_two_step_protocol"] = True
    proto["steps"][0]["role"] = "initial"
    assert not _codes(data)
    proto["steps"][1]["role"] = "shaping"
    assert "DRILL_PROTOCOL_BAD_ROLE_ORDER" in _codes(data)
    proto["steps"].pop()
    assert "INVALID_DRILL_PROTOCOL" in _codes(data)


def test_matrix_tip_height_and_clearance():
    data = _bundle()
    kit = data["drill_kit"]
    kit["handpiece_head_height_mm"] = 12
    matrix = build_kit_compatibility_matrix([data], stop_tolerance_mm=1)
    assert matrix.compatible_combos[0].required_reach_with_tip_exact == "43/2"
    assert matrix.compatible_combos[0].stop_collar_height_exact == "1/2"
    kit["key_od_mm"] = 5
    assert "KEY_EXCEEDS_SLEEVE_ID" in build_kit_compatibility_matrix([data]).blocked_combos[0].reason_codes
    kit.pop("drill_tip_length_mm")
    with pytest.raises(KitCompatibilityError, match="INVALID_DRILL_TIP_LENGTH"):
        build_kit_compatibility_matrix([data])


@pytest.mark.parametrize("kit_tip,step_tip,code", [
    (None, 0.2, "INVALID_DRILL_TIP_LENGTH"),
    (0, 0.2, "INVALID_DRILL_TIP_LENGTH"),
    (-0.1, None, "INVALID_DRILL_TIP_LENGTH"),
    (10.1, None, "INVALID_DRILL_TIP_LENGTH"),
    (0.7, 0, "INVALID_DRILL_TIP_LENGTH"),
    (0.7, True, "INVALID_DRILL_TIP_LENGTH"),
    (0.7, math.nextafter(0.7, 1), "DRILL_STEP_TIP_EXCEEDS_KIT_ENVELOPE"),
])
def test_matrix_requires_explicit_envelope_for_step_tips(kit_tip, step_tip, code):
    data = _make_ready_bundle()
    kit = data["drill_kit"]
    if kit_tip is None:
        del kit["drill_tip_length_mm"]
    else:
        kit["drill_tip_length_mm"] = kit_tip
    if step_tip is not None:
        kit["drill_protocol"][0]["steps"][-1]["tip_length_mm"] = step_tip
    with pytest.raises(KitCompatibilityError, match=code):
        build_kit_compatibility_matrix([data])


def test_exact_runtime_flush_and_nonzero_collar(tmp_path, monkeypatch):
    _install(tmp_path, monkeypatch, _bundle())
    seq = real_plan.build_verified_drilling_sequence_for_session_impl(_fake_session())
    assert seq is not None
    first, last = seq.kit.drills
    # W < R is rejected (exact -1 ULP); here the key height counts in R (21.5).
    short = math.nextafter(21.5, 0)
    kit = replace(seq.kit, available_drill_lengths_mm=(short, 22),
                  drills=(first, replace(last, working_length_mm=short)))
    with pytest.raises(GuideError):
        build_drilling_sequence(seq.plan, seq.sleeve, kit, seq.catalog_review)
    kit = replace(seq.kit, available_drill_lengths_mm=(21.6, 22),
                  drills=(first, replace(last, working_length_mm=21.6)))
    checked = build_drilling_sequence(seq.plan, seq.sleeve, kit, seq.catalog_review)
    assert checked.steps[-1].collar_height_mm == 0.1
    # A larger kit envelope must not replace either actual tip in the depth stack.
    shorter = replace(kit, drill_tip_length_mm=3.0, drills=(first, replace(last, tip_length_mm=0.7)))
    assert build_drilling_sequence(seq.plan, seq.sleeve, shorter, seq.catalog_review).steps == seq.steps


def test_runtime_flush_shoulder_allowed_for_vendor_mechanical_stops(tmp_path, monkeypatch):
    _install(tmp_path, monkeypatch, _bundle())
    seq = real_plan.build_verified_drilling_sequence_for_session_impl(_fake_session())
    assert seq is not None
    first, last = seq.kit.drills
    # sleeve_in_sleeve: reach of the last drill counts key_height (21.5 exact).
    kit = replace(seq.kit, available_drill_lengths_mm=(21.5, 22),
                  drills=(first, replace(last, working_length_mm=21.5)))
    checked = build_drilling_sequence(seq.plan, seq.sleeve, kit, seq.catalog_review)
    assert checked.steps[-1].collar_height_mm == 0.0
    assert checked.steps[-1].tip_depth_mm == 21.5


@pytest.mark.parametrize("mode", ["integrated_collar", "c_stop"])
def test_runtime_flush_shoulder_integrated_collar_ok_and_c_stop_rejected(tmp_path, monkeypatch, mode):
    _install(tmp_path, monkeypatch, _bundle(mode))
    seq = real_plan.build_verified_drilling_sequence_for_session_impl(_fake_session())
    assert seq is not None and seq.kit.guidance_type == mode
    first, last = seq.kit.drills

    def with_length(length):
        return replace(seq.kit, available_drill_lengths_mm=(length, 22),
                       drills=(first, replace(last, working_length_mm=length)))

    # W < R (exact -1 ULP) is rejected in both modes.
    with pytest.raises(GuideError):
        build_drilling_sequence(seq.plan, seq.sleeve, with_length(math.nextafter(20.5, 0)), seq.catalog_review)
    if mode == "integrated_collar":
        checked = build_drilling_sequence(seq.plan, seq.sleeve, with_length(20.5), seq.catalog_review)
        assert checked.steps[-1].collar_height_mm == 0.0
    else:
        with pytest.raises(GuideError):
            build_drilling_sequence(seq.plan, seq.sleeve, with_length(20.5), seq.catalog_review)


@pytest.mark.parametrize("mode", ["integrated_collar", "sleeve_in_sleeve"])
def test_catalog_flush_shoulder_valid_for_vendor_stops(mode):
    data = _bundle(mode)
    steps = data["drill_kit"]["drill_protocol"][0]["steps"]
    # Make the last step flush: reach is 20.5 (+1.0 key for sleeve_in_sleeve), W == R exactly.
    reach = 21.5 if mode == "sleeve_in_sleeve" else 20.5
    steps[-1].update(working_length_mm=reach, collar_height_mm=0.0)
    data["drill_kit"]["available_drill_lengths_mm"] = sorted(
        set(data["drill_kit"]["available_drill_lengths_mm"]) | {reach})
    codes = _codes(data)
    assert "DRILL_FLUSH_SHOULDER_NO_COLLAR" not in codes
    assert "DRILL_COLLAR_HEIGHT_MISMATCH" not in codes
    assert "DRILL_WORKING_LENGTH_INSUFFICIENT" not in codes
    del steps[-1]["collar_height_mm"]  # absent is equally valid
    assert not set(_codes(data)) & {"DRILL_FLUSH_SHOULDER_NO_COLLAR", "DRILL_COLLAR_HEIGHT_MISMATCH"}
    # A positive collar on a flush step is inconsistent.
    steps[-1]["collar_height_mm"] = 0.1
    assert "DRILL_COLLAR_HEIGHT_MISMATCH" in _codes(data)
    # W < R (exact -1 ULP) is insufficient.
    steps[-1].update(working_length_mm=math.nextafter(reach, 0), collar_height_mm=0.0)
    assert "DRILL_WORKING_LENGTH_INSUFFICIENT" in _codes(data)


def test_catalog_flush_shoulder_still_rejected_for_c_stop():
    data = _bundle("c_stop")
    steps = data["drill_kit"]["drill_protocol"][0]["steps"]
    steps[-1].update(working_length_mm=20.5, collar_height_mm=0.0)
    data["drill_kit"]["available_drill_lengths_mm"] = sorted(
        set(data["drill_kit"]["available_drill_lengths_mm"]) | {20.5})
    assert "DRILL_FLUSH_SHOULDER_NO_COLLAR" in _codes(data)
    steps[-1]["working_length_mm"] = math.nextafter(20.5, 0)
    assert "DRILL_WORKING_LENGTH_INSUFFICIENT" in _codes(data)


def test_metadata_swap_during_builder(tmp_path, monkeypatch):
    path = _install(tmp_path, monkeypatch, _bundle())
    original = catalog.load_catalog_metadata
    gate = real_unlock.real_catalog_guide_export_status
    armed = False

    def arm(**kwargs):
        nonlocal armed
        result = gate(**kwargs)
        armed = True
        return result

    def swap(file):
        meta = original(file)
        if armed:
            path.write_bytes(path.read_bytes() + b" ")
        return meta

    monkeypatch.setattr(real_unlock, "real_catalog_guide_export_status", arm)
    monkeypatch.setattr(catalog, "load_catalog_metadata", swap)
    assert real_plan.build_verified_drilling_sequence_for_session_impl(_fake_session()) is None
    assert armed and path.read_bytes().endswith(b" ")


def test_csv_import_lower_tip_and_audited_protocol(tmp_path):
    pdf, _, _ = _write_synthetic_pdf(tmp_path / "guide.pdf")
    files = _populate_valid_staging(tmp_path / "staging", pdf)
    meta = json.loads(files["meta"].read_text(encoding="utf-8"))
    kit = meta["drill_kit"]
    kit.pop("drill_stop")
    kit.update(guidance_type="integrated_collar", stopper_diameter_mm=6, allow_two_step_protocol=True,
               two_step_rationale=RATIONALE)
    _write_json(files["meta"], meta)
    ids = ["PROTO-4010-SLV50", "ACME-IMP-4010", "ACME-SLV-50"]
    _write_csv(files["drills"], importer.DRILL_STEP_CSV_COLUMNS, [
        ids + ["1", "ACME-DRL-20", "pilot", "2.0", "22.0", "1.9", "0.3", "9"],
        ids + ["2", "ACME-DRL-38", "final", "3.8", "22.0", "1.5", "0.7", "10"],
    ])
    dest = tmp_path / "vendor.json"
    args = [arg for key, path in files.items() for arg in ("--" + key, str(path))]
    assert importer.main(["build", *args, "--out", str(dest)]) == 0
    output = json.loads(dest.read_text(encoding="utf-8"))
    assert output["drill_kit"]["drill_protocol"][0]["two_step_rationale"] == RATIONALE
    assert output["provenance"]["human_verified"] is False


@pytest.fixture
def pdf_path(tmp_path):
    return _build_two_page_synthetic_pdf(tmp_path / "source.pdf", cross_backend_ascii=True)[0]


def _vision(monkeypatch, run):
    monkeypatch.setattr(extractor.sys, "platform", "darwin")
    monkeypatch.setattr(extractor.shutil, "which", lambda name: name if name == "swift" else None)
    monkeypatch.setattr(extractor.subprocess, "run", run)


@pytest.mark.parametrize("args", [["--ocr"], ["--backend", "vision-ocr"]])
def test_vision_opt_in_page_numbers_and_private_bytes(pdf_path, monkeypatch, args, capsys):
    temps = []

    def run(argv, **kwargs):
        assert argv[:2] == ["swift", "-e"] and argv[4:] == ["200", "2"]
        assert kwargs["timeout"] == 300 and kwargs["shell"] is False
        assert kwargs["env"]["PYTHONUTF8"] == "1"
        script = argv[2]
        assert script.index("w <= 6000, h <= 6000") < script.index("CGContext(")
        assert script.index("36_000_000") < script.index("CGContext(")
        assert ".accurate" in script and "usesLanguageCorrection = false" in script
        temp = Path(argv[3])
        assert temp != pdf_path and temp.read_bytes() == pdf_path.read_bytes()
        temps.append(temp)
        pages = [{"page": 2, "text": "Pilot\r\nFinal\r"}]
        return SimpleNamespace(returncode=0, stdout=json.dumps({"pages": pages}))

    _vision(monkeypatch, run)
    assert extractor.main(["--pdf", str(pdf_path), *args, "--ocr-pages", "2"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["backend"] == "macos-vision-ocr"
    assert payload["pages"] == [{"page": 2, "text": "Pilot\nFinal\n"}]
    assert payload["ocr_pages"] == [2]
    assert not temps[0].exists()


@pytest.mark.parametrize("pages", ["0", "-1", "2-1", "1,,2", "1-3,3", " ", "1.0", "3-"])
def test_ocr_pages_malformed(pdf_path, pages):
    with pytest.raises(extractor.PdfExtractError) as error:
        extractor.extract_pdf_pages(pdf_path, ocr=True, ocr_pages=pages)
    assert error.value.code == "INVALID_OCR_PAGES"


@pytest.mark.parametrize("dpi", [True, 72.5, 71, 401, 0, "bad"])
def test_ocr_dpi_rejected(pdf_path, dpi):
    with pytest.raises(extractor.PdfExtractError) as error:
        extractor.extract_pdf_pages(pdf_path, backend="vision-ocr", ocr_dpi=dpi)
    assert error.value.code == "INVALID_OCR_DPI"


def test_ocr_page_limit_and_unavailable(pdf_path, monkeypatch):
    assert extractor._parse_ocr_pages("1-49,50") == list(range(1, 51))
    monkeypatch.setattr(extractor.shutil, "which", lambda name: None)
    for pages, code in [("1-51", "OCR_PAGE_LIMIT"), ("1-999999999", "OCR_PAGE_LIMIT"),
                        ("1", "VISION_OCR_UNAVAILABLE")]:
        with pytest.raises(extractor.PdfExtractError) as error:
            extractor.extract_pdf_pages(pdf_path, ocr=True, ocr_pages=pages)
        assert error.value.code == code


@pytest.mark.parametrize("status,code", [
    (51, "OCR_PAGE_LIMIT"), (52, "INVALID_OCR_PAGES"), (53, "OCR_PAGE_TOO_LARGE"),
    (1, "VISION_OCR_UNAVAILABLE"), (None, "OCR_TIMEOUT"), (0, "OUTPUT_PATH_LEAK_BLOCKED"),
])
def test_vision_errors_never_echo_paths(pdf_path, monkeypatch, status, code):
    secret = "file:///private/temp/document.pdf"

    def run(argv, **kwargs):
        if status is None:
            raise subprocess.TimeoutExpired(argv, 300, stderr=secret)
        pages = [{"page": 1, "text": secret}]
        return SimpleNamespace(returncode=status, stderr=secret, stdout=json.dumps({"pages": pages}))

    _vision(monkeypatch, run)
    with pytest.raises(extractor.PdfExtractError) as error:
        extractor.extract_pdf_pages(pdf_path, ocr=True)
    assert error.value.code == code and secret not in str(error.value)


def test_auto_and_page_selector_alone_never_trigger_ocr(pdf_path, monkeypatch):
    def forbid(*args, **kwargs):
        pytest.fail("implicit OCR")

    monkeypatch.setattr(extractor, "_extract_with_vision_ocr_swift", forbid)
    monkeypatch.setattr(extractor, "_extract_with_pypdf", lambda data: ("pypdf", ["a", "b"]))
    result = extractor.extract_pdf_pages(pdf_path, ocr_pages="2")
    assert "ocr_pages" not in result and result["backend"] == "pypdf"
