"""A11-14: khóa Bước 4–9 ca thật theo giá trị đã duyệt. Chỉ dữ liệu GIẢ + SYNTHETIC-REVIEWER-1; không dữ liệu thật."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

_EXT = Path(__file__).resolve().parents[1]
_REPO = Path(__file__).resolve().parents[3]
for _p in (str(_EXT), str(_REPO)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ImplantVNLib.logic import real_sample as rs  # noqa: E402
from ImplantVNLib.logic import real_unlock as ru  # noqa: E402
from ImplantVNLib.logic.demo_case import MeshData  # noqa: E402
from ImplantVNLib.logic.implant_edit import EditContext, EditPose, evaluate_pose  # noqa: E402
from ImplantVNLib.logic.shell_logic import ShellSession  # noqa: E402
from ImplantVNLib.logic.workflow_gate import WorkflowGateError  # noqa: E402

DOC = "SYNTHETIC-REVIEWER-1"
TEMPLATE = _REPO / "config" / "presets" / "real_case_unlock_TEMPLATE.json"
# Giá trị thử nghiệm cho ngưỡng mà mẫu không đề xuất (không có nghĩa lâm sàng).
FILL = {"sinus.air_threshold": -400, "sinus.bone_threshold": 600, "prosthetic.cement_spacer_mm": 0.1,
        "prosthetic.screw_channel_diameter_mm": 2.0, "safety.drill_tip_length_mm": 3.0,
        "decision.min_bone_wall_effective_mm": 0.25}


def _write(path: Path, keys=None, *, by=DOC, at="2026-12-11T09:00:00", use_proposed_as_approved=True, proposed_only=False,
           source="REAL_CASE_UNLOCK_APPROVED"):
    t = json.loads(TEMPLATE.read_text(encoding="utf-8"))
    t["preset_source"] = source
    for e in t["thresholds"]:
        if keys is not None and e["key"] not in keys:
            continue
        val = e["proposed"]["value"] if e["proposed"]["value"] is not None else FILL[e["key"]]
        if proposed_only:
            continue  # giữ approved_value = null, 'proposed' vẫn có số
        e["approved_value"], e["approved_by"], e["approved_at"] = val, by, at
    path.write_text(json.dumps(t, ensure_ascii=False), encoding="utf-8")
    return path


def _bundle(pathway="mandible", with_masks=False):
    shape = (40, 40, 40)
    data = np.zeros(shape, np.int16)
    mesh = MeshData("m0", np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], float), np.array([[0, 1, 2]], np.int64))
    meta = {"dims_kji": list(shape), "spacing_mm": [0.5] * 3, "gray_min": 0.0, "gray_max": 1.0, "intensity_unit": "gray",
            "intensity_unit_basis": "x", "source_kind": "fake",
            "meshes": [{"name": "m0", "n_vertices": 3, "n_faces": 1, "qc_ok": True, "inside_fov_fraction": 1.0}]}
    aff = np.diag([0.5, 0.5, 0.5, 1.0])
    b = rs.RealSampleBundle(case_key="real_lower" if pathway == "mandible" else "real_upper", case_id="FAKE-LIKE-1",
                            pathway=pathway, data_kind=rs.REAL_DATA_KIND, disclaimer_vi=rs.REAL_BANNER_VI, volume_data=data,
                            volume_affine_lps=aff, meshes=[mesh], meta=meta, locks={})
    if with_masks:
        bone = np.zeros(shape, bool)
        bone[:, :, 5:35] = True
        canal = np.zeros(shape, bool)
        canal[10:12, 30:32, :] = True
        b.masks = {"mandible": bone, "maxilla_skull": bone, "mandibular_canal": canal}
    return b


@pytest.fixture()
def env(tmp_path, monkeypatch):
    f = tmp_path / "real_case_unlock.local.json"
    monkeypatch.setenv(ru.ENV_UNLOCK_FILE, str(f))
    monkeypatch.setenv(ru.ENV_CATALOG_FILE, str(tmp_path / "no_catalog.json"))
    monkeypatch.setenv(ru.ENV_PRICE_FILE, str(tmp_path / "no_price.json"))
    return SimpleNamespace(file=f, tmp=tmp_path, monkeypatch=monkeypatch)


def _session(pathway="mandible", with_masks=False):
    s = ShellSession()
    s.load_real_bundle(_bundle(pathway, with_masks))
    return s


def _lock(s, i):
    return s.step_lock_reason(i)


# ----------------------------------------------------------------- loader


def test_all_null_template_copy_locks_with_exact_missing_list(env):
    _write(env.file, keys=set())  # bản sao mẫu chưa điền gì
    s = _session()
    reg = [f"{ru.label_of(k)} chưa được duyệt" for k in ru.STEP_KEYS[4]]
    assert s.real_missing(4) == reg and len(reg) == 10
    assert _lock(s, 4) == ru.lock_text_vi(4, reg)
    assert s.real_missing(5) == [f"{ru.label_of(k)} chưa được duyệt" for k in ru.STEP_KEYS[5]] + ["Bước 4 (đăng ký IOS-CBCT) chưa được bác sĩ duyệt"]
    m7 = s.real_missing(7)
    assert any("Mốc L1" in x for x in m7) and any("Mốc L8" in x for x in m7) and any("Thiếu catalog implant thật" in x for x in m7)
    assert any("T20 safety.min_implant_nerve_distance_mm" in x for x in m7)
    assert not any("T20" in x for x in _session("maxilla").real_missing(7))  # T20 chỉ hàm dưới
    assert any("Mốc L2" in x and True for x in _session("maxilla").real_missing(7))
    assert any("bảng giá" in x for x in s.real_missing(9))
    for i in range(4, 10):
        assert not s.step_available(i)


def test_missing_file_template_and_proposed_never_count(env):
    s = _session()
    assert s.approved_values().values == {} and "Chưa có file" in s.approved_values().error
    assert "File giá trị đã duyệt" in s.real_missing(4)[0]
    tpl = ru.load_approved_values(TEMPLATE)  # file mẫu không bao giờ được nạp
    assert tpl.values == {} and "mẫu" in tpl.error
    _write(env.file, proposed_only=True)  # 'proposed' có số, approved_value = null
    assert ru.load_approved_values(env.file).values == {}
    copy = env.tmp / "x_TEMPLATE_copy.json"
    _write(copy)
    assert ru.load_approved_values(copy).values == {}


def test_three_fields_required_and_unknown_reviewer_rejected(env):
    _write(env.file, keys={"registration.max_heldout_tre_mm"}, by="Dr-Khong-Co")
    a = ru.load_approved_values(env.file)
    assert not a.has("registration.max_heldout_tre_mm")
    assert "reviewers.json" in a.rejected["registration.max_heldout_tre_mm"]
    _write(env.file, keys={"registration.max_heldout_tre_mm"}, by="ai")
    assert not ru.load_approved_values(env.file).values
    _write(env.file, keys={"registration.max_heldout_tre_mm"}, at="")
    assert "approved_at" in ru.load_approved_values(env.file).rejected["registration.max_heldout_tre_mm"]
    _write(env.file, keys={"registration.max_heldout_tre_mm"}, by=None)  # Huy 11/12: không bắt ghi mã
    a = ru.load_approved_values(env.file)
    assert a.has("registration.max_heldout_tre_mm")
    assert a.provenance["registration.max_heldout_tre_mm"]["approved_by"] == "BAC-SI-TAI-MAY"
    _write(env.file, keys={"registration.max_heldout_tre_mm"})
    d = json.loads(env.file.read_text(encoding="utf-8"))
    d["thresholds"][0]["approved_value"] = -1
    env.file.write_text(json.dumps(d), encoding="utf-8")
    assert "> 0" in ru.load_approved_values(env.file).rejected["registration.max_heldout_tre_mm"]
    d["thresholds"][0]["approved_value"] = True
    env.file.write_text(json.dumps(d), encoding="utf-8")
    assert not ru.load_approved_values(env.file).values
    env.file.write_text("{không phải json", encoding="utf-8")
    assert ru.load_approved_values(env.file).error


def test_rejected_reviewer_is_named_in_the_lock(env):
    _write(env.file, keys=set(ru.STEP_KEYS[4]), by="Dr-Khong-Co")
    s = _session()
    assert "bị từ chối" in _lock(s, 4) and "Dr-Khong-Co" in _lock(s, 4)


# ----------------------------------------------------------------- khóa từng bước


def _full_env(env, catalog=True, price=True):
    _write(env.file)
    if catalog:
        # Clean fictional commercial-format fixture (zero SYNTHETIC/placeholder tokens).
        cat = {
            "manufacturer": "TestDentalCorp",
            "system": "TestSys",
            "source_note": "Fixture datasheet rev 1",
            "catalog_version": "2026.12-test",
            "units": "mm",
            "items": [
                {
                    "manufacturer": "TestDentalCorp",
                    "model": "TD-Line",
                    "ref": "TDC-3.5x8.5",
                    "diameter_mm": 3.5,
                    "length_mm": 8.5,
                    "kind": "narrow",
                    "platform": "TDC-NP-3.5",
                },
                {
                    "manufacturer": "TestDentalCorp",
                    "model": "TD-Line",
                    "ref": "TDC-4.0x10.0",
                    "diameter_mm": 4.0,
                    "length_mm": 10.0,
                    "kind": "standard",
                    "platform": "TDC-RP-4.0",
                },
                {
                    "manufacturer": "TestDentalCorp",
                    "model": "TD-Line",
                    "ref": "TDC-4.5x10.0",
                    "diameter_mm": 4.5,
                    "length_mm": 10.0,
                    "kind": "standard",
                    "platform": "TDC-RP-4.5",
                },
            ],
        }
        p = env.tmp / "cat.json"
        p.write_text(json.dumps(cat), encoding="utf-8")
        env.monkeypatch.setenv(ru.ENV_CATALOG_FILE, str(p))
    if price:
        p = env.tmp / "price.json"
        p.write_text(json.dumps({"version": "TEST-1", "currency": "VND", "valid_from": "2020-01-01", "valid_to": "2099-01-01",
                                 "items": {"implant": 1000}}), encoding="utf-8")
        env.monkeypatch.setenv(ru.ENV_PRICE_FILE, str(p))


def test_partial_unlocks_only_the_covered_steps(env):
    _write(env.file, keys=set(ru.STEP_KEYS[4]))
    s = _session()
    assert _lock(s, 4) is None and s.step_available(4) is False  # cổng: Bước 1-3 chưa duyệt
    assert s.real_missing(4) == []
    assert _lock(s, 5) and "T15" in _lock(s, 5) and "T16" in _lock(s, 5)
    assert "T17" in _lock(s, 6) and "T19" in _lock(s, 6)
    # duyệt thêm 5,6 -> Bước 7 vẫn thiếu mốc/catalog
    keys = set(ru.STEP_KEYS[4]) | set(ru.STEP_KEYS[5]) | set(ru.STEP_KEYS[6])
    _write(env.file, keys=keys)
    s = _session()
    assert s.real_missing(5) == ["Bước 4 (đăng ký IOS-CBCT) chưa được bác sĩ duyệt"]
    assert any("T23" in x for x in s.real_missing(7))


def test_full_data_reaches_steps_4_to_9(env):
    _full_env(env)
    s = _session(with_masks=True)
    s.real_inputs.update(canal_points=lambda: 3)
    s.real_seed = None
    for i in (1, 2, 3):
        s.gate.approve_step(i, actor=DOC)
    assert s.real_missing(4) == [] and s.step_available(4)
    s.select_step(4)
    assert _lock(s, 5) is not None and "Bước 4" in _lock(s, 5)
    s.gate.approve_step(4, actor=DOC)
    assert s.step_available(5)
    s.select_step(5)
    # L8 chưa đặt: Bước 7 còn thiếu đúng 1 mục (sau khi duyệt 5, 6)
    s.gate.approve_step(5, actor=DOC)
    assert s.step_available(6)
    s.gate.approve_step(6, actor=DOC)
    assert s.real_missing(7) == ["Mốc L8: nền (platform) và trục implant chưa đặt (Bước 5, ô 'Đặt vị trí implant (ca thật)')"]
    with pytest.raises(WorkflowGateError):
        s.set_real_implant_seed([10, 10, 5], [0, 0, 1], 4, 10, "ai")
    s.set_real_implant_seed([10, 10, 5], [0, 0, 1], 4.0, 10.0, DOC)
    assert s.real_missing(7) == [] and s.step_available(7)
    s.select_step(7)
    s.gate.approve_step(7, actor=DOC)
    assert s.step_available(8) and s.real_missing(8) == []
    from ImplantVNLib.logic.real_plan import build_real_decision_context

    with pytest.raises(WorkflowGateError, match="FDI"):
        build_real_decision_context(s, DOC)
    s.site_fdi, s.real_fdi_confirmed, s.real_fdi_confirmed_by = 46, 46, DOC
    ctx = build_real_decision_context(s, DOC)
    assert ctx.decision_config.approved_by == DOC and len(ctx.candidates) == 1
    s.select_step(8)
    assert s.real_missing(9) == [] or s.real_missing(9) == ["Bước 8 (quyết định) chưa được bác sĩ duyệt"]
    # Bước 9: bản xuất chỉ khi cổng cho phép
    with pytest.raises(WorkflowGateError):
        s.export_demo_report(env.tmp, DOC)


def test_missing_catalog_or_price_blocks_only_7_or_9(env):
    _full_env(env, catalog=False, price=True)
    s = _session()
    assert any("Thiếu catalog" in x for x in s.real_missing(7)) and not any("bảng giá" in x for x in s.real_missing(9))
    env.monkeypatch.setenv(ru.ENV_PRICE_FILE, str(env.tmp / "no_price.json"))
    _full_env(env, catalog=True, price=False)
    s = _session()
    assert not any("Thiếu catalog" in x for x in s.real_missing(7)) and any("bảng giá" in x for x in s.real_missing(9))


def test_synthetic_catalog_is_refused_for_real_cases(env):
    env.monkeypatch.setenv(ru.ENV_CATALOG_FILE, str(_REPO / "config" / "catalogs" / "SYNTHETIC.json"))
    items, why = ru.real_catalog_status()
    assert items == () and "SYNTHETIC" in why


def test_stale_step4_text_gone_and_old_bundle_locks_ignored(env):
    _write(env.file, keys=set())
    b = _bundle()
    b.locks = {4: "Chưa đăng ký ... 8 ngưỡng cổng ... chưa có", 5: "cũ", 9: "cũ"}  # bundle lưu từ bản cũ
    s = ShellSession()
    s.load_real_bundle(b)
    for i in (4, 5, 9):
        assert "cũ" not in _lock(s, i) and "chưa có cả hai" not in _lock(s, i)
    assert "8 ngưỡng cổng" not in " ".join(s.demo_step_lines(4))
    assert any("T01" in x for x in s.demo_step_lines(4))


# ----------------------------------------------------------------- an toàn: UNKNOWN khi chưa duyệt


def test_editor_context_uses_only_approved_values(env):
    pose = EditPose((10.0, 10.0, 5.0), (0, 0, 1), 4.0, 8.0)
    _write(env.file, keys=set())
    s = _session(with_masks=True)
    ctx = EditContext.from_bundle(s.demo_bundle, (), s.approved_values())
    assert ctx.error_budget_mm is None and ctx.min_wall_mm is None and ctx.constraints == ()
    rep = evaluate_pose(ctx, pose)
    assert rep.verdict == "UNKNOWN" and rep.verdict != "PASS"
    _write(env.file, keys={"measurement.error_budget_mm", "measurement.min_wall_mm", "safety.min_implant_nerve_distance_mm",
                           "safety.min_adjacent_tooth_distance_mm", "decision.min_bone_wall_effective_mm"})
    s = _session(with_masks=True)
    ctx = EditContext.from_bundle(s.demo_bundle, (), s.approved_values())
    assert ctx.error_budget_mm == 0.5 and ctx.min_wall_mm == 1.5
    assert {c.id for c in ctx.constraints} == {"C-NERVE-EFF", "C-ROOT-EFF", "C-WALL-EFF"}
    assert all(DOC in c.source for c in ctx.constraints)
    rep = evaluate_pose(ctx, pose)
    assert rep.verdict in ("PASS", "FAIL", "UNKNOWN")
    # mask root không có -> hàng chân răng UNKNOWN, không bao giờ 0/PASS ngầm
    root = rep.row("clearance_root_effective_mm")
    assert root is None or root.status == "UNKNOWN"


def test_registration_preset_overridden_by_approved(env):
    from ImplantVNLib.logic import reg_step

    _write(env.file, keys=set(ru.STEP_KEYS[4]))
    a = ru.load_approved_values(env.file)
    p = reg_step.load_registration_preset(approved=a)
    assert p.registration.min_landmark_pairs == 4  # đề xuất 4 đã được duyệt (preset là 3)
    base = reg_step.load_registration_preset()
    assert base.registration.min_landmark_pairs == 3


def test_safety_margin_applied_only_when_approved(env):
    _write(env.file, keys={"layers.safety_margin_mm"})
    assert _session().layers.safety_margin_mm == 2.0
    _write(env.file, keys=set())
    assert _session().layers.safety_margin_mm is None
