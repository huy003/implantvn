"""Test ngoài Slicer cho ca demo R46/R16: bundle, cảnh MRML (fake slicer/vtk), cổng duyệt, nội dung bước.

Phantom tổng hợp, không dữ liệu bệnh nhân. Các lệnh slicer/vtk thật chỉ kiểm được trong Slicer
(scripts/slicer_smoke.py: demo_scene_r46 / demo_scene_r16).
"""
from __future__ import annotations

import sys
import types
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pytest

_EXT_DIR = Path(__file__).resolve().parents[1]
_REPO_ROOT = _EXT_DIR.parents[1]
for _p in (_EXT_DIR, _REPO_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

pytest.importorskip("matplotlib")

from ImplantVNLib.decision_panel import DecisionPanelPlaceholder  # noqa: E402
from ImplantVNLib.logic.demo_case import (  # noqa: E402
    DEMO_DISCLAIMER_VI,
    SEGMENT_SPECS,
    DemoCaseBundle,
    build_demo_bundle,
)
from ImplantVNLib.logic.demo_scene import build_implant_cylinder_mesh, load_demo_scene  # noqa: E402
from ImplantVNLib.logic.demo_steps import step_lines  # noqa: E402
from ImplantVNLib.logic.mrml_bridge import ijk_ras_to_ijk_lps, points_ras_to_lps  # noqa: E402
from ImplantVNLib.logic.shell_logic import ShellSession  # noqa: E402
from ImplantVNLib.logic.view_fit import fit_views  # noqa: E402
from ImplantVNLib.logic.workflow_gate import WorkflowGateError  # noqa: E402


def test_fit_views_targets_cbct_center_in_world_ras(monkeypatch) -> None:
    calls = {}

    def make_widget(name):
        node = types.SimpleNamespace(
            GetDimensions=lambda: (600, 450, 1),
            JumpSliceByCentering=lambda *ras: calls[name].append(ras),
            UpdateMatrices=lambda: calls[name].append("updated"),
        )
        logic = types.SimpleNamespace(
            GetSliceNode=lambda: node,
            FitSliceToVolume=lambda *args: calls[name].append(args),
            FitSliceToAll=lambda: pytest.fail("Fit should use only the background CBCT"),
        )
        return types.SimpleNamespace(sliceLogic=lambda: logic)

    names = ("Red", "Yellow", "Green")
    widgets = {name: make_widget(name) for name in names}
    calls.update({name: [] for name in names})
    lm = types.SimpleNamespace(layout=3, sliceWidget=widgets.get, threeDWidget=lambda _: None)
    cbct = types.SimpleNamespace(GetRASBounds=lambda b: b.__setitem__(slice(None), (11, 31, -6, 8, 10, 20)))
    ios = types.SimpleNamespace(GetRASBounds=lambda b: b.__setitem__(slice(None), (400, 420, 30, 40, 50, 60)))
    monkeypatch.setitem(sys.modules, "slicer", types.SimpleNamespace(
        app=types.SimpleNamespace(layoutManager=lambda: lm, processEvents=lambda: None),
        vtkMRMLLayoutNode=types.SimpleNamespace(SlicerLayoutFourUpView=3),
        util=types.SimpleNamespace(setSliceViewerLayers=lambda **kw: calls.update(layers=kw)),
    ))

    result = fit_views(cbct, [ios])

    assert result["slice_views"] == list(names)
    assert calls["layers"] == {"background": cbct, "fit": False}
    assert all(calls[name] == [(cbct, 600, 450), (21.0, 1.0, 15.0), "updated"] for name in names)
    assert result["bounds"] == [400.0, 420.0, 30.0, 40.0, 50.0, 60.0]


# --------------------------- fake slicer / vtk ---------------------------


class FakeDisplay:
    def __init__(self) -> None:
        self.visibility = 1
        self.opacity = 1.0
        self.color: Any = None
        self.selected_color: Any = None

    def SetVisibility(self, v: int) -> None:  # noqa: N802
        self.visibility = v

    def SetOpacity(self, v: float) -> None:  # noqa: N802
        self.opacity = v

    def SetColor(self, r: float, g: float, b: float) -> None:  # noqa: N802
        self.color = (r, g, b)

    def SetSelectedColor(self, r: float, g: float, b: float) -> None:  # noqa: N802
        self.selected_color = (r, g, b)


class FakeSegment:
    def __init__(self, name: str) -> None:
        self.name = name
        self.color: Any = None

    def SetColor(self, r: float, g: float, b: float) -> None:  # noqa: N802
        self.color = (r, g, b)


class FakeSegmentation:
    def __init__(self) -> None:
        self.segments: Dict[str, FakeSegment] = {}

    def AddEmptySegment(self, sid: str, name: str) -> None:  # noqa: N802
        self.segments[sid] = FakeSegment(name)

    def GetSegment(self, sid: str) -> FakeSegment:  # noqa: N802
        return self.segments[sid]


class FakeNode:
    def __init__(self, cls: str, name: str) -> None:
        self.cls, self.name = cls, name
        self.display = FakeDisplay()
        self.poly: Any = None
        self.points: List[Any] = []
        self.segmentation = FakeSegmentation()
        self.ref_volume: Any = None
        self.closed_surface = False
        self.ijk_to_ras: Any = None
        self.array: Any = None

    def CreateDefaultDisplayNodes(self) -> None:  # noqa: N802
        pass

    def GetDisplayNode(self) -> FakeDisplay:  # noqa: N802
        return self.display

    def SetAndObservePolyData(self, poly: Any) -> None:  # noqa: N802
        self.poly = poly

    def AddControlPoint(self, x: float, y: float, z: float) -> None:  # noqa: N802
        self.points.append((x, y, z))

    def GetSegmentation(self) -> FakeSegmentation:  # noqa: N802
        return self.segmentation

    def SetReferenceImageGeometryParameterFromVolumeNode(self, vol: Any) -> None:  # noqa: N802
        self.ref_volume = vol

    def CreateClosedSurfaceRepresentation(self) -> None:  # noqa: N802
        self.closed_surface = True


class _Scene:
    def __init__(self) -> None:
        self.nodes: List[FakeNode] = []

    def AddNewNodeByClass(self, cls: str, name: str = "") -> FakeNode:  # noqa: N802
        node = FakeNode(cls, name)
        self.nodes.append(node)
        return node

    def RemoveNode(self, node: FakeNode) -> None:  # noqa: N802
        self.nodes.remove(node)


class _Points:
    def __init__(self) -> None:
        self.pts: List[Any] = []

    def InsertNextPoint(self, x: float, y: float, z: float) -> None:  # noqa: N802
        self.pts.append((x, y, z))


class _Cells:
    def __init__(self) -> None:
        self.tris: List[List[int]] = []

    def InsertNextCell(self, n: int) -> None:  # noqa: N802
        self.tris.append([])

    def InsertCellPoint(self, i: int) -> None:  # noqa: N802
        self.tris[-1].append(i)


class _Poly:
    def SetPoints(self, p: Any) -> None:  # noqa: N802
        self.points = p

    def SetPolys(self, c: Any) -> None:  # noqa: N802
        self.cells = c


@pytest.fixture()
def fake_slicer(monkeypatch: pytest.MonkeyPatch) -> types.ModuleType:
    slicer = types.ModuleType("slicer")
    scene = _Scene()
    slicer.mrmlScene = scene  # type: ignore[attr-defined]
    seg_calls: List[Any] = []

    def add_volume(arr: Any, ijkToRAS: Any = None, name: str = "", nodeClassName: str = "") -> FakeNode:  # noqa: N803
        node = scene.AddNewNodeByClass(nodeClassName, name)
        node.ijk_to_ras = np.array(ijkToRAS)
        node.array = arr
        return node

    def update_seg(arr: Any, seg_node: FakeNode, sid: str, ref: Any) -> None:
        seg_calls.append((sid, np.array(arr), ref))

    slicer.util = types.SimpleNamespace(  # type: ignore[attr-defined]
        addVolumeFromArray=add_volume, updateSegmentBinaryLabelmapFromArray=update_seg
    )
    slicer.seg_calls = seg_calls  # type: ignore[attr-defined]
    vtk = types.ModuleType("vtk")
    vtk.vtkPoints, vtk.vtkCellArray, vtk.vtkPolyData = _Points, _Cells, _Poly  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "slicer", slicer)
    monkeypatch.setitem(sys.modules, "vtk", vtk)
    return slicer


# ------------------------------ fixtures ------------------------------


@pytest.fixture(scope="module")
def bundles(tmp_path_factory: pytest.TempPathFactory) -> Dict[str, DemoCaseBundle]:
    root = tmp_path_factory.mktemp("demo_bundles")
    return {k: build_demo_bundle(k, out_dir=root / k) for k in ("r46", "r16")}


def _approve_all(session: ShellSession, upto: int = 9) -> None:
    for i in range(1, upto + 1):
        session.gate.approve_step(i, actor="bs_demo")


# -------------------------------- tests --------------------------------


def test_bundle_contents(bundles: Dict[str, DemoCaseBundle]) -> None:
    b46, b16 = bundles["r46"], bundles["r16"]
    assert (b46.site_fdi, b46.pathway) == (46, "mandible")
    assert (b16.site_fdi, b16.pathway) == (16, "maxilla")
    assert {"bone", "mandibular_canal", "adjacent_roots"} <= set(b46.masks)
    assert {"bone", "maxillary_sinus"} <= set(b16.masks)
    for b in (b46, b16):
        assert b.data_kind == "SYNTHETIC_PHANTOM"
        assert b.disclaimer_vi == DEMO_DISCLAIMER_VI
        assert b.volume_data.ndim == 3 and b.volume_affine_lps.shape == (4, 4)
        for m in b.masks.values():
            assert m.data.shape == b.volume_data.shape and m.voxel_count > 0
        assert b.pdf_path.is_file() and b.pdf_path.suffix == ".pdf"
        assert b.registration["gate_passed"] is True
        assert b.registration["tre_mm"] is not None and b.registration["icp_fitness"] is not None
        assert len(b.options) >= 2 and any(o.is_pipeline_selected for o in b.options)
        assert b.cost["total_vnd"] > 0
        assert b.crown_mesh.faces.shape[1] == 3 and b.ios_mesh.vertices_lps.shape[1] == 3
    assert b46.measurement_rows[0]["key"] == "clearance_canal_mm"
    assert b16.measurement_rows[0]["key"] == "residual_bone_height_mm"
    sinus_flag = next(r for r in b16.measurement_rows if r["key"] == "clearance_sinus_mm")
    assert sinus_flag["flag"] is True  # phantom R16: kế hoạch nâng xoang chạm đáy xoang (cờ hiển thị trung thực)


@pytest.mark.parametrize("key", ["r46", "r16"])
def test_scene_roundtrip_and_colors(bundles: Dict[str, DemoCaseBundle], fake_slicer: types.ModuleType, key: str) -> None:
    b = bundles[key]
    refs = load_demo_scene(b)

    # Volume: affine LPS -> RAS (ghi vào node) -> LPS phải khớp bundle.
    vol = refs.volume_node
    np.testing.assert_allclose(ijk_ras_to_ijk_lps(vol.ijk_to_ras), b.volume_affine_lps, atol=1e-9)
    # RAS = D @ LPS: cột 0,1 đổi dấu.
    np.testing.assert_allclose(vol.ijk_to_ras[0, 3], -b.volume_affine_lps[0, 3])
    np.testing.assert_allclose(vol.ijk_to_ras[2, 3], b.volume_affine_lps[2, 3])

    # Segmentation: đúng segment, màu cố định, cùng lưới tham chiếu.
    seg = refs.segmentation_node
    assert seg.ref_volume is vol and seg.closed_surface
    assert set(seg.segmentation.segments) == {SEGMENT_SPECS[k].segment_id for k in b.masks}
    for k in b.masks:
        spec = SEGMENT_SPECS[k]
        assert seg.segmentation.segments[spec.segment_id].color == pytest.approx(spec.color_rgb)
    assert len(fake_slicer.seg_calls) == len(b.masks)  # type: ignore[attr-defined]

    # Model mão/IOS: điểm RAS đổi ngược về LPS phải trùng mesh gốc.
    crown = refs.groups["crown"][0]
    back = points_ras_to_lps(np.array(crown.poly.points.pts))
    np.testing.assert_allclose(back, b.crown_mesh.vertices_lps, atol=1e-9)
    assert len(crown.poly.cells.tris) == len(b.crown_mesh.faces)
    ios = refs.groups["ios"][0]
    np.testing.assert_allclose(points_ras_to_lps(np.array(ios.poly.points.pts)), b.ios_mesh.vertices_lps, atol=1e-9)

    # Markup trục: hai điểm platform/apex (LPS) khớp sau khi đổi ngược.
    pts_lps = points_ras_to_lps(np.array(refs.axis_node.points))
    pose = b.selected_implant
    axis = np.array(pose.axis_lps) / np.linalg.norm(pose.axis_lps)
    np.testing.assert_allclose(pts_lps[0], pose.platform_lps, atol=1e-9)
    np.testing.assert_allclose(pts_lps[1], np.array(pose.platform_lps) + axis * pose.length_mm, atol=1e-9)

    # Trụ implant: đủ ứng viên, trụ đã chọn có màu riêng.
    assert set(refs.implant_nodes) == {o.option_id for o in b.options}
    assert refs.implant_nodes[b.selected_option_id].display.color != refs.implant_nodes[
        next(o.option_id for o in b.options if not o.is_pipeline_selected)
    ].display.color


def test_cylinder_geometry_analytic() -> None:
    from ImplantVNLib.logic.demo_case import ImplantPose

    pose = ImplantPose(4.0, 10.0, (1.0, 2.0, 3.0), (0.0, 0.0, -2.0), None, "none")
    v, f = build_implant_cylinder_mesh(pose)
    axis = np.array([0.0, 0.0, -1.0])
    plat = np.array(pose.platform_lps)
    t = (v[:-2] - plat) @ axis
    assert set(np.round(t, 9)) == {0.0, 10.0}
    radial = np.linalg.norm((v[:-2] - plat) - np.outer(t, axis), axis=1)
    np.testing.assert_allclose(radial, 2.0, atol=1e-9)
    np.testing.assert_allclose(v[-1], plat + axis * 10.0)
    assert f.min() == 0 and f.max() == len(v) - 1


def test_scene_visibility_follows_gate(bundles: Dict[str, DemoCaseBundle], fake_slicer: types.ModuleType) -> None:
    b = bundles["r46"]
    session = ShellSession()
    session.load_demo_bundle(b, load_demo_scene(b))
    vis = session.sync_demo_scene()
    assert vis["volume"] is True and vis["segmentation"] is False and vis["implant_candidates"] is False
    for i in range(1, 7):
        session.gate.approve_step(i, actor="bs_demo")
    vis = session.sync_demo_scene()
    assert vis["segmentation"] and vis["ios"] and vis["crown"] and vis["implant_candidates"]
    seg_disp = session.demo_scene.segmentation_node.display
    assert seg_disp.visibility == 1


def test_gate_not_auto_approved_and_pdf_export_gate(bundles: Dict[str, DemoCaseBundle], tmp_path: Path) -> None:
    b = bundles["r16"]
    session = ShellSession()
    session.load_demo_bundle(b)
    assert session.gate.pathway == "maxilla" and session.case_id == b.case_id
    assert all(st.state != "approved" for st in session.gate.all_step_statuses())
    assert session.gate.can_open_step(2) is False
    with pytest.raises(WorkflowGateError):
        session.export_demo_report(tmp_path, "bs_demo")
    _approve_all(session, 8)
    with pytest.raises(WorkflowGateError):
        session.export_demo_report(tmp_path, "bs_demo")
    session.gate.approve_step(9, actor="bs_demo")
    with pytest.raises(WorkflowGateError):
        session.export_demo_report(tmp_path, "ai")
    out = session.export_demo_report(tmp_path, "bs_demo")
    assert out.is_file() and out.read_bytes() == b.pdf_path.read_bytes()


def test_step8_panel_binds_only_after_unlock(bundles: Dict[str, DemoCaseBundle]) -> None:
    b = bundles["r46"]
    session = ShellSession()
    session.load_demo_bundle(b)
    panel = DecisionPanelPlaceholder()
    assert session.bind_demo_decision_panel(panel, "SYNTHETIC-REVIEWER-1") is False  # Bước 8 còn khóa
    _approve_all(session, 7)
    assert session.bind_demo_decision_panel(panel, "ai") is False
    assert session.bind_demo_decision_panel(panel, "SYNTHETIC-REVIEWER-1") is True
    assert panel.presenter is not None and panel.presenter.is_blocked is False
    assert len(panel.presenter.pareto_rows) >= 1
    assert panel.presenter.committed_review is None  # chưa ai duyệt thay bác sĩ


def test_step_texts_always_show_disclaimer_and_key_numbers(bundles: Dict[str, DemoCaseBundle]) -> None:
    for b in bundles.values():
        for idx in range(1, 10):
            assert step_lines(b, idx)[0] == DEMO_DISCLAIMER_VI
    text4 = "\n".join(step_lines(bundles["r46"], 4))
    assert "TRE" in text4 and "fitness" in text4
    text5 = "\n".join(step_lines(bundles["r16"], 5))
    assert "RBH" in text5 and "CỜ" in text5
    assert "ống thần kinh" in "\n".join(step_lines(bundles["r46"], 5))
    assert "tốt nhất" in "\n".join(step_lines(bundles["r46"], 7))  # chỉ trong câu phủ định
    assert str(bundles["r46"].pdf_path) in "\n".join(step_lines(bundles["r46"], 9))


def test_main_shell_has_always_on_warning_and_demo_button() -> None:
    src = (_EXT_DIR / "ImplantVNLib" / "ui" / "main_shell.py").read_text(encoding="utf-8")
    assert "DEMO_DISCLAIMER_VI" in src and "Nạp ca đã chọn" in src
    assert "approve_step" in src and "self.session.gate.approve" not in src.replace("approve_step", "")


# ------------------- bundle an toàn (npz + json + sha256) -------------------


def test_bundle_roundtrip_no_pickle_and_tamper_detected(
    bundles: Dict[str, DemoCaseBundle], tmp_path: Path
) -> None:
    from ImplantVNLib.logic.demo_bundle_io import load_bundle, save_bundle
    from ImplantVNLib.logic.demo_case import DemoCaseError

    for key, b in bundles.items():
        d = save_bundle(b, tmp_path / key)
        assert not list(d.glob("*.pkl")) and (d / "manifest.json").is_file()
        with np.load(d / "arrays.npz", allow_pickle=False) as npz:
            assert "volume_data" in npz.files
        r = load_bundle(d)
        np.testing.assert_array_equal(r.volume_data, b.volume_data)
        np.testing.assert_allclose(r.volume_affine_lps, b.volume_affine_lps)
        assert set(r.masks) == set(b.masks)
        for k in b.masks:
            np.testing.assert_array_equal(r.masks[k].data, b.masks[k].data)
        np.testing.assert_allclose(r.crown_mesh.vertices_lps, b.crown_mesh.vertices_lps)
        np.testing.assert_array_equal(r.ios_mesh.faces, b.ios_mesh.faces)
        np.testing.assert_allclose(
            r.registration["transform_ios_to_cbct"], b.registration["transform_ios_to_cbct"]
        )
        assert [o.option_id for o in r.options] == [o.option_id for o in b.options]
        assert r.selected_implant == b.selected_implant and r.cost["total_vnd"] == b.cost["total_vnd"]
        assert [c.id for c in r.decision_candidates] == [c.id for c in b.decision_candidates]
        assert r.decision_config == b.decision_config
        assert r.pdf_path.read_bytes() == b.pdf_path.read_bytes()

    # Bundle nạp lại vẫn dựng được cảnh và nối Bước 8.
    r = load_bundle(tmp_path / "r46")
    session = ShellSession()
    session.load_demo_bundle(r)
    _approve_all(session, 7)
    panel = DecisionPanelPlaceholder()
    assert session.bind_demo_decision_panel(panel, "SYNTHETIC-REVIEWER-1") is True
    assert panel.presenter is not None and panel.presenter.is_blocked is False

    # Sửa 1 byte -> sai hash -> raise; thiếu file -> raise.
    bad = tmp_path / "r46" / "meta.json"
    bad.write_text(bad.read_text(encoding="utf-8").replace("R46", "R47", 1), encoding="utf-8")
    with pytest.raises(DemoCaseError, match="sha256"):
        load_bundle(tmp_path / "r46")
    (tmp_path / "r16" / "arrays.npz").unlink()
    with pytest.raises(DemoCaseError):
        load_bundle(tmp_path / "r16")


def test_get_demo_bundle_order_and_vietnamese_error(
    bundles: Dict[str, DemoCaseBundle], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import ImplantVNLib.logic.demo_case as dc
    from ImplantVNLib.logic.demo_bundle_io import save_bundle

    monkeypatch.setenv(dc.BUNDLE_DIR_ENV, str(tmp_path))
    monkeypatch.setattr(dc, "_matplotlib_available", lambda: False)
    # Không bundle, không matplotlib -> lỗi tiếng Việt chỉ script dựng bundle.
    assert dc.demo_bundle_source("r46") == "none"
    with pytest.raises(dc.DemoCaseError, match="build_demo_bundles.py"):
        dc.get_demo_bundle("r46")
    # Có matplotlib, không bundle -> pipeline.
    monkeypatch.setattr(dc, "_matplotlib_available", lambda: True)
    assert dc.demo_bundle_source("r46") == "pipeline"
    # Có bundle -> nạp bundle (không chạy pipeline).
    save_bundle(bundles["r16"], tmp_path / "r16")
    monkeypatch.setattr(dc, "build_demo_bundle", lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("pipeline")))
    assert dc.demo_bundle_source("r16") == "bundle"
    assert dc.get_demo_bundle("r16").case_key == "r16"
    # Bundle sai hash -> raise, không âm thầm chạy lại pipeline.
    (tmp_path / "r16" / "case.json").write_text("{}", encoding="utf-8")
    with pytest.raises(dc.DemoCaseError, match="sha256"):
        dc.get_demo_bundle("r16")


def test_demo_combo_syncs_with_loaded_case() -> None:
    from ImplantVNLib.ui.main_shell import ImplantVNShellView

    class FakeCombo:
        def __init__(self) -> None:
            self.items = ["r46", "r16"]
            self.currentIndex = 0

        def findData(self, v: str) -> int:  # noqa: N802
            return self.items.index(v) if v in self.items else -1

        def setCurrentIndex(self, i: int) -> None:  # noqa: N802
            self.currentIndex = i

        def blockSignals(self, _b: bool) -> None:  # noqa: N802
            pass

        @property
        def currentData(self) -> str:  # noqa: N802
            return self.items[self.currentIndex]

    view = ImplantVNShellView(ShellSession())  # không Qt -> không dựng UI
    view._demo_case_combo = FakeCombo()
    view.select_demo_case("r16")
    assert view._demo_case_combo.currentData == "r16"
    view.select_demo_case("r46")
    assert view._demo_case_combo.currentData == "r46"


def test_decision_panel_rebind_leaves_single_panel_with_new_case(
    bundles: Dict[str, DemoCaseBundle], monkeypatch: pytest.MonkeyPatch
) -> None:
    """R46 -> bind -> nap R16 -> bind: chi con 1 bang, config la R16; bind lai cung ca khong nhan doi."""
    import ImplantVNLib.decision_panel as dp

    class FakeWidget:
        def __init__(self) -> None:
            self.alive = True

        def hide(self) -> None:
            pass

        def setParent(self, _p: Any) -> None:  # noqa: N802
            pass

        def deleteLater(self) -> None:  # noqa: N802
            self.alive = False

    class FakeLayout:
        def __init__(self) -> None:
            self.items: List[FakeWidget] = []

        def addWidget(self, w: FakeWidget) -> None:  # noqa: N802
            self.items.append(w)

    class FakeContainer(FakeWidget):
        def __init__(self) -> None:
            super().__init__()
            self._layout = FakeLayout()

        def layout(self) -> FakeLayout:
            return self._layout

    class FakePanelWidget:
        def __init__(self, presenter: Any, parent: Any = None) -> None:
            self.presenter = presenter
            self.widget = FakeWidget()
            self._qtimer = None

        dispose = dp.DecisionPanelWidget.dispose

    panel = DecisionPanelPlaceholder()
    panel.widget = FakeContainer()
    monkeypatch.setattr(dp, "_HAS_QT", True)
    monkeypatch.setattr(dp, "DecisionPanelWidget", FakePanelWidget)
    live = lambda: [w for w in panel.widget.layout().items if w.alive]  # noqa: E731

    session = ShellSession()
    session.load_demo_bundle(bundles["r46"])
    _approve_all(session, 7)
    assert session.bind_demo_decision_panel(panel, "SYNTHETIC-REVIEWER-1") is True
    assert len(live()) == 1 and "R46" in panel.presenter.context.decision_config.version
    # Bind lai (actor khac) cung ca: van 1 bang.
    assert session.bind_demo_decision_panel(panel, "SYNTHETIC-REVIEWER-1") is False
    session._demo_panel_actor = None
    assert session.bind_demo_decision_panel(panel, "SYNTHETIC-REVIEWER-1") is True
    assert len(live()) == 1
    # Nap ca R16 (view goi panel.clear() sau khi nap) roi bind.
    session.load_demo_bundle(bundles["r16"])
    panel.clear()
    assert len(live()) == 0 and panel.presenter is None
    _approve_all(session, 7)
    assert session.bind_demo_decision_panel(panel, "SYNTHETIC-REVIEWER-1") is True
    assert len(live()) == 1
    assert "R16" in panel.presenter.context.decision_config.version
    assert panel.context.case_id == bundles["r16"].case_id


def test_step7_shows_catalog_ref_and_vns_provenance(bundles: Dict[str, DemoCaseBundle]) -> None:
    """A11-12: Bước 7 hiển thị ref catalog được chọn + provenance VNS (số lượt đo, giây), nhãn ESTIMATED."""
    for key, ref in (("r46", "SYNTH-3.0x10.0"), ("r16", "SYNTH-3.5x8.5")):
        pv = bundles[key].planning_provenance
        assert pv["refine"]["method"] == "bsr_vns" and pv["catalog_select"]["selected_ref"] == ref
        text = "\n".join(step_lines(bundles[key], 7))
        assert ref in text and "lượt đo" in text and "ESTIMATED" in text and "bsr_vns" in text


def test_xnav_research_export_goes_through_review_gate(bundles: Dict[str, DemoCaseBundle], tmp_path: Path) -> None:
    b = bundles["r46"]
    session = ShellSession()
    session.load_demo_bundle(b)
    with pytest.raises(WorkflowGateError):
        session.export_xnav_research(tmp_path, "bs_demo")
    _approve_all(session, 8)
    with pytest.raises(WorkflowGateError):
        session.export_xnav_research(tmp_path, "bs_demo")
    session.gate.approve_step(9, actor="bs_demo")
    with pytest.raises(WorkflowGateError):
        session.export_xnav_research(tmp_path, "ai")
    assert not any(tmp_path.iterdir())
    out = session.export_xnav_research(tmp_path, "bs_demo")
    assert out and all(p.is_file() for p in out.values())
    assert all("RESEARCH_ONLY" in p.name for p in out.values())
