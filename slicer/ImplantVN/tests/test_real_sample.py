"""Ca mau THAT: chi dung du lieu GIA (fake), khong co du lieu that trong test."""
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
from ImplantVNLib.logic.demo_case import MeshData  # noqa: E402
from ImplantVNLib.logic.shell_logic import ShellSession  # noqa: E402
from ImplantVNLib.logic.workflow_gate import WorkflowGateError  # noqa: E402
from ImplantVNLib.ui.main_shell import ImplantVNShellView  # noqa: E402


def _fake_bundle(key: str = "real_lower") -> rs.RealSampleBundle:
    data = (np.arange(4 * 5 * 6) % 200).reshape(4, 5, 6).astype(np.int16)
    mesh = MeshData("m0", np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], float), np.array([[0, 1, 2]], np.int64))
    meta = {
        "dims_kji": [4, 5, 6], "spacing_mm": [0.2, 0.2, 0.2], "gray_min": 0.0, "gray_max": 199.0,
        "intensity_unit": "gray", "intensity_unit_basis": "x", "source_kind": "fake",
        "meshes": [{"name": "m0", "n_vertices": 3, "n_faces": 1, "qc_ok": True, "inside_fov_fraction": 0.0}],
    }
    return rs.RealSampleBundle(
        case_key=key, case_id="FAKE-1", pathway="mandible", data_kind=rs.REAL_DATA_KIND,
        disclaimer_vi=rs.REAL_BANNER_VI, volume_data=data, volume_affine_lps=np.eye(4),
        meshes=[mesh], meta=meta, locks=rs._locks_for(key, {"m0": {"inside_fov_fraction": 0.0}}),
    )


def test_banner_and_data_kind_not_phantom():
    b = _fake_bundle()
    assert "NGƯỜI THẬT ĐÃ ẨN DANH" in b.disclaimer_vi and "CHỈ NỘI BỘ" in b.disclaimer_vi
    assert b.data_kind != "SYNTHETIC_PHANTOM"
    assert set(b.locks) == set(range(2, 10))  # chỉ Bước 1 mở; mọi bước thiếu dữ liệu đều có lý do


def test_roundtrip_and_tamper(tmp_path):
    b = _fake_bundle()
    d = rs.save_real_bundle(b, tmp_path / "real_lower")
    b2 = rs.load_real_bundle(d)
    assert np.array_equal(b2.volume_data, b.volume_data) and b2.locks == b.locks and b2.is_real
    (d / "arrays.npz").write_bytes((d / "arrays.npz").read_bytes() + b"x")
    with pytest.raises(rs.RealSampleError, match="sha256"):
        rs.load_real_bundle(d)


def test_load_rejects_phantom_kind(tmp_path):
    b = _fake_bundle()
    d = rs.save_real_bundle(b, tmp_path / "x")
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    meta["data_kind"] = "SYNTHETIC_PHANTOM"
    (d / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    man = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    man["sha256"]["meta.json"] = rs._sha256(d / "meta.json")
    (d / "manifest.json").write_text(json.dumps(man), encoding="utf-8")
    with pytest.raises(rs.RealSampleError, match="data_kind"):
        rs.load_real_bundle(d)


def test_external_dir_env(monkeypatch, tmp_path):
    monkeypatch.delenv(rs.ENV_VAR, raising=False)
    monkeypatch.setattr(rs, "_find_repo_root", lambda: tmp_path)
    assert rs.external_samples_dir() is None
    monkeypatch.setenv(rs.ENV_VAR, str(tmp_path))
    assert rs.external_samples_dir() == tmp_path


def test_find_case_files_fail_closed(tmp_path):
    base = tmp_path / "cases" / "lower" / "a"
    base.mkdir(parents=True)
    with pytest.raises(rs.RealSampleError, match="đúng 1 file .dcm"):
        rs.find_case_files(tmp_path, "real_lower")
    (base / "s.dcm").write_bytes(b"")
    (base / "m.ply").write_bytes(b"")
    (base / "x.bsp").write_bytes(b"")
    found = rs.find_case_files(tmp_path, "real_lower")
    assert found["dcm"].name == "s.dcm" and [p.name for p in found["meshes"]] == ["m.ply"]  # .bsp bị bỏ qua
    (base / "t.dcm").write_bytes(b"")
    with pytest.raises(rs.RealSampleError):
        rs.find_case_files(tmp_path, "real_lower")


def test_build_with_fake_readers(monkeypatch, tmp_path):
    base = tmp_path / "cases" / "upper"
    base.mkdir(parents=True)
    (base / "s.dcm").write_bytes(b"fake")
    (base / "m.stl").write_bytes(b"")
    from ivn.geom import dicom_io
    import ivn.mesh_io as mesh_io

    data = np.zeros((4, 5, 6), np.float32)
    vol = SimpleNamespace(
        data=data, affine=np.diag([0.5, 0.5, 0.5, 1.0]), spacing=(0.5, 0.5, 0.5),
        provenance={"intensity_unit": "gray", "intensity_unit_basis": "fake", "source_kind": "fake"},
        index_to_lps=lambda ijk: np.atleast_2d(ijk).astype(float) * 0.5,
    )
    monkeypatch.setattr(dicom_io, "load_series", lambda folder: vol)
    tri_v = np.array([[0.1, 0.1, 0.1], [1.0, 0.1, 0.1], [0.1, 1.0, 0.1]])
    monkeypatch.setattr(mesh_io, "load_mesh", lambda p: (tri_v, np.array([[0, 1, 2]])))
    b = rs.build_real_sample_bundle("real_upper", tmp_path)
    assert b.pathway == "maxilla" and b.volume_data.dtype == np.int16
    assert b.meta["meshes"][0]["inside_fov_fraction"] == 1.0
    assert "chưa được kiểm chứng" in b.locks[4]  # trong FOV nhưng KHÔNG coi là đã đăng ký
    assert 2 in b.locks and 3 in b.locks and "không tự đặt ngưỡng" in b.locks[3]


def test_session_locks_steps_but_never_loosens_gate():
    s = ShellSession()
    s.load_real_bundle(_fake_bundle())
    s.gate.approve_step(1, actor="SYNTHETIC-REVIEWER-1")
    assert s.gate.can_open_step(2)  # cổng vẫn mở...
    assert not s.step_available(2)  # ...nhưng thiếu dữ liệu nên khóa
    with pytest.raises(WorkflowGateError, match="thiếu dữ liệu"):
        s.select_step(2)
    assert "FDI" in s.locked_message(2)
    assert "khóa" in s.next_step_hint()
    assert s.bind_demo_decision_panel(object(), "SYNTHETIC-REVIEWER-1") is False
    with pytest.raises(WorkflowGateError, match="chưa có báo cáo"):
        s.export_demo_report(Path("."), "SYNTHETIC-REVIEWER-1")
    lines = s.demo_step_lines(1)
    assert lines[0] == rs.REAL_BANNER_VI and any("CBCT" in x for x in lines)
    assert any("ĐANG KHÓA" in x for x in s.demo_step_lines(3))


def test_shell_view_explains_lock_without_blocked_prefix():
    s = ShellSession()
    s.load_real_bundle(_fake_bundle())
    s.gate.approve_step(1, actor="SYNTHETIC-REVIEWER-1")

    class Label:
        text = ""

        def setText(self, t):
            self.text = t

    class Inp:
        text = "SYNTHETIC-REVIEWER-1"

    v = ImplantVNShellView(s)
    v.refresh = lambda: None
    v._status_label, v._clinician_input = Label(), Inp()
    for fn in (v._on_select_step, v._on_begin_review, v._on_approve_step):
        v._status_label.text = ""
        fn(2)
        assert "thiếu dữ liệu" in v._status_label.text and "BLOCKED" not in v._status_label.text
    assert s.gate.step_status(2).state != "approved"
    assert s.current_step == 1


def test_scene_visibility_and_remove(monkeypatch):
    from ImplantVNLib.logic.real_sample_scene import RealSampleSceneRefs

    removed = []
    fake = SimpleNamespace(mrmlScene=SimpleNamespace(RemoveNode=removed.append))
    monkeypatch.setitem(sys.modules, "slicer", fake)
    refs = RealSampleSceneRefs(volume_node="v", mesh_nodes=["a", "b"])
    assert refs.apply_gate_visibility(lambda i: False) == {"volume": True, "meshes": True}
    assert refs.layer_node_map() == {"cbct_volume": "v"}
    refs.remove_all()
    assert removed == ["v", "a", "b"]


# ----------------------------- A9-21: phân đoạn AI, gợi ý FDI, xác nhận bác sĩ -----------------------------
from ImplantVNLib.logic import real_fdi, real_segmentation as rseg  # noqa: E402


def _arch_mask(gap=None, shape=(30, 120, 120), sp=0.5):
    """Cung hàm hình móng ngựa giả (mm) trên lưới 0.5 mm; gap=(a_deg,b_deg) cắt một đoạn."""
    m = np.zeros(shape, bool)
    c = np.array([60.0, 40.0])  # (i, j)
    for deg in np.arange(-110, 110, 0.1):
        if gap and gap[0] <= deg <= gap[1]:
            continue
        t = np.deg2rad(deg)
        for r in np.arange(36, 46, 0.5):  # chiều dày cung ~5 mm
            i = int(round(c[0] + r * np.sin(t)))
            j = int(round(c[1] + 60 - r * np.cos(t)))
            m[10:16, j, i] = True
    aff = np.diag([sp, sp, sp, 1.0])
    return m, aff


def test_fdi_suggestion_finds_gap_and_labels_ai():
    m, aff = _arch_mask(gap=(40, 62))
    r = real_fdi.suggest_edentulous_site(m, aff, "lower")
    assert r["suggested_fdi"] is not None and r["suggested_fdi"] // 10 in (3, 4)
    assert real_fdi.SUGGEST_LABEL_VI in r["evidence_vi"] and "bác sĩ phải xác nhận" in r["evidence_vi"]
    assert any(g["plausible_missing_tooth"] for g in r["gaps"])


def test_fdi_no_gap_means_no_guess():
    m, aff = _arch_mask(gap=None)
    r = real_fdi.suggest_edentulous_site(m, aff, "upper")
    assert r["suggested_fdi"] is None and "tự chọn" in r["evidence_vi"]
    tiny = np.zeros((5, 5, 5), bool)
    assert real_fdi.suggest_edentulous_site(tiny, np.eye(4), "lower")["suggested_fdi"] is None


def _seg_bundle():
    b = _fake_bundle()
    m, aff = _arch_mask(gap=(40, 62))
    b.volume_affine_lps = aff
    seg = {"masks": {"lower_teeth": m, "mandible": m, "mandibular_canal": m},
           "meta": {"source": rseg.SEG_SOURCE_VI, "review_status": "draft_ai", "voxels": {"lower_teeth": int(m.sum())},
                    "sinus": "KHÔNG có"}}
    return rs.attach_segmentation(b, seg)


def test_attach_segmentation_unlocks_2_and_3_only():
    b = _seg_bundle()
    assert set(b.locks) == set(range(4, 10))  # 2,3 mở; 4..9 vẫn khóa
    assert "THAM_SO_MO" in b.locks[4] and "UNKNOWN" in b.locks[8]
    assert b.seg_meta["review_status"] == "draft_ai" and "AI, cần bác sĩ duyệt" in b.seg_meta["source"]
    lines2 = rs.step_lines(b, 2)
    assert any("gợi ý AI" in x for x in lines2)
    assert any("bản nháp" in x for x in rs.step_lines(b, 3))


def test_doctor_must_confirm_fdi_before_step2_and_ai_cannot():
    s = ShellSession()
    s.load_real_bundle(_seg_bundle())
    s.gate.approve_step(1, actor="SYNTHETIC-REVIEWER-1")
    assert s.step_available(2) and s.step_precondition_message(2) is not None
    with pytest.raises(Exception):
        s.confirm_real_fdi(46, "ai")
    with pytest.raises(Exception):
        s.confirm_real_fdi(99, "SYNTHETIC-REVIEWER-1")
    assert s.confirm_real_fdi(46, "SYNTHETIC-REVIEWER-1") == 46
    assert s.step_precondition_message(2) is None and s.site_fdi == 46

    class Label:
        text = ""

        def setText(self, t):
            self.text = t

    class Inp:
        text = "SYNTHETIC-REVIEWER-1"

    s2 = ShellSession()
    s2.load_real_bundle(_seg_bundle())
    s2.gate.approve_step(1, actor="SYNTHETIC-REVIEWER-1")
    v = ImplantVNShellView(s2)
    v.refresh = lambda: None
    v._status_label, v._clinician_input = Label(), Inp()
    v._on_approve_step(2)
    assert "Xác nhận vị trí mất răng" in v._status_label.text
    assert s2.gate.step_status(2).state != "approved"  # AI gợi ý không tự duyệt


def test_run_real_segmentation_with_fake_runner_is_draft_ai(monkeypatch, tmp_path):
    b = _fake_bundle()
    d = rs.save_real_bundle(b, tmp_path / "real_lower")
    monkeypatch.setattr(rseg, "real_bundle_dir", lambda k: d)
    raw = np.zeros(b.volume_data.shape, np.uint8)
    raw[1:3, 1:3, 1:3] = 2  # mandible
    raw[0, 0, 0] = 5  # canal (không bị lọc đảo)
    info = rseg.run_real_segmentation("real_lower", seg_home=tmp_path, runner_fn=lambda vol, dev, cfg: raw)
    assert info["review_status"] == "draft_ai" and "AI, cần bác sĩ duyệt" in info["source"]
    assert info["voxels"]["mandible"] == 8
    seg = rseg.load_segmentation(d)
    assert seg["masks"]["mandibular_canal"].sum() == 1
    (d / "seg.npz").write_bytes((d / "seg.npz").read_bytes() + b"x")
    with pytest.raises(rs.RealSampleError, match="sha256"):
        rseg.load_segmentation(d)


def test_segmentation_unavailable_is_fail_closed(tmp_path):
    with pytest.raises(rseg.SegmentationUnavailable, match="Chưa cài nnU-Net"):
        rseg._segmentator_paths(tmp_path)


def test_downsample_and_upsample_keep_world_geometry():
    from ivn.geom.dicom_io import Volume

    aff = np.diag([0.2, 0.2, 0.2, 1.0])
    aff[:3, 3] = [10, 20, 30]
    v = Volume(data=np.zeros((40, 50, 60), np.float32), affine=aff, spacing=(0.2, 0.2, 0.2), series_uid="x", provenance={})
    nv, shape = rseg._downsample_volume(v, 0.4)
    assert nv.data.shape == (20, 25, 30) and all(abs(s - 0.4) < 1e-9 for s in nv.spacing)
    assert np.allclose(nv.index_to_lps(np.array([[7, 7, 7]]))[0], v.index_to_lps(np.array([[14.5, 14.5, 14.5]]))[0])
    m = np.zeros(nv.data.shape, bool)
    m[5:10, 5:10, 5:10] = True
    assert rseg._upsample_mask(m, shape).sum() == 1000 and rseg._upsample_mask(m, shape).shape == shape
