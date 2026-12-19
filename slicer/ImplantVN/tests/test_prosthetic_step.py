"""A11-06: logic + panel Slicer cho phục hình (K21 -> K23 -> mão trên Ti-base) chạy OFFLINE (không Qt/Slicer).

Phantom tổng hợp, không dữ liệu bệnh nhân. Panel được kiểm bằng widget giả (không Qt) -> nhãn ESTIMATED/RESEARCH ONLY,
fail-closed (thiếu khe/trục/D kênh), và panel KHÔNG duyệt bước (ReviewGraph không đổi).
"""
from __future__ import annotations

import ast
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

_EXT_DIR = Path(__file__).resolve().parents[1]
_REPO_ROOT = _EXT_DIR.parents[1]
for _p in (_EXT_DIR, _REPO_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from ImplantVNLib.logic import prosthetic_step as ps  # noqa: E402
from ImplantVNLib.logic.shell_logic import ShellSession  # noqa: E402
from ImplantVNLib.ui import prosthetic_panel as panel_mod  # noqa: E402
from ivn.frames import ras_to_lps_points  # noqa: E402
from tests.crown_tibase_meshes import uv_sphere, z_cylinder  # noqa: E402
from tests.margin_line_meshes import revolve  # noqa: E402

CEMENT = 0.2


def _prep():
    heights = np.linspace(0.0, 4.0, 65)
    profile = [(0.8 - 0.15 * abs(z - 2.0), z) for z in heights]
    v, f = revolve(np.array([(0.0, 0.0), *profile, (0.0, 4.0)]), 72)
    first = 1 + 32 * 72
    return v, f, v[first:first + 72][::9]


def _presenter():
    p = ps.ProstheticStepPresenter()
    v, f, pts = _prep()
    p.set_prep_mesh(v, f)
    p.set_control_points(pts)
    p.set_axis([0, 0, 1], [0, 0, 2.0])
    return p


def test_chain_k21_k23_labels_and_draft():
    p = _presenter()
    m = p.trace_margin(cement_spacer_mm=CEMENT)
    assert m.closed and len(m.vertex_ids) >= 8
    b = p.build_crown_bottom(cement_spacer_mm=CEMENT)
    assert b.faces.shape[0] > 0
    lines = "\n".join(p.status_lines_vi())
    for tag in ("ESTIMATED", "RESEARCH ONLY", "bsr_observed", "bác sĩ"):
        assert tag in lines
    assert p.state.review_status == "draft"


def test_tibase_step_with_channel_and_min_thickness():
    p = _presenter()
    cv, cf = uv_sphere(5.0, [0, 0, 2.0], 24, 48)
    tv, tf = z_cylinder(2.0, 0.0, 4.0)
    p.set_axis([0, 0, 1], [0, 0, 0.0])
    res = p.build_crown_tibase(cv, cf, tv, tf, cement_spacer_mm=0.05, screw_channel_enabled=True, screw_channel_diameter_mm=2.5,
                               min_thickness_mm=0.5, chimney_reach="tibase_top")
    assert res.closed and res.n_components == 1 and res.removed_by_channel_mm3 > 0.0
    assert (res.status, res.label, res.requires_doctor_confirmation) == ("ESTIMATED", "RESEARCH ONLY", True)
    assert any("Mão trên Ti-base" in x for x in p.status_lines_vi())
    assert any("L2 còn mở" in x for x in p.status_lines_vi())


def test_fail_closed_missing_required_inputs():
    p = ps.ProstheticStepPresenter()
    with pytest.raises(ps.ProstheticStepError, match="Khe xi măng"):
        p.trace_margin(cement_spacer_mm=None)
    with pytest.raises(ps.ProstheticStepError, match="Khe xi măng"):
        p.trace_margin(cement_spacer_mm=0.0)
    with pytest.raises(ps.ProstheticStepError, match="prep"):
        p.trace_margin(cement_spacer_mm=CEMENT)
    p = _presenter()
    with pytest.raises(ps.ProstheticStepError, match="margin"):
        p.build_crown_bottom(cement_spacer_mm=CEMENT)  # chưa vẽ margin
    cv, cf = uv_sphere(5.0, [0, 0, 2.0], 24, 48)
    tv, tf = z_cylinder(2.0, 0.0, 4.0)
    with pytest.raises(ps.ProstheticStepError, match="Đường kính kênh vít"):
        p.build_crown_tibase(cv, cf, tv, tf, cement_spacer_mm=0.05, screw_channel_enabled=True, screw_channel_diameter_mm=0.0)
    with pytest.raises(ps.ProstheticStepError, match="backend"):
        p.build_crown_tibase(cv, cf, tv, tf, cement_spacer_mm=0.05, screw_channel_enabled=False, backend="x")
    q = ps.ProstheticStepPresenter()
    with pytest.raises(ps.ProstheticStepError, match="trục"):
        q.build_crown_tibase(cv, cf, tv, tf, cement_spacer_mm=0.05, screw_channel_enabled=False)
    with pytest.raises(ps.ProstheticStepError):
        p.set_prep_mesh(np.zeros((3, 3)), [[0, 1, 2]])
    with pytest.raises(ps.ProstheticStepError):
        p.set_axis([0, 0, 0], [0, 0, 0])


def test_ras_lps_conversion_only_via_frames():
    p = _presenter()
    p.set_control_points([[1.0, 2.0, 3.0]], frame="SLICER_RAS")
    assert np.allclose(p.state.control_points_lps, ras_to_lps_points([[1.0, 2.0, 3.0]]))
    assert np.allclose(p.state.control_points_lps, [[-1.0, -2.0, 3.0]])


def test_axis_and_default_screw_channel_analytic():
    a, o = ps.axis_from_points([0, 0, 1], [0, 0, 4])
    assert np.allclose(a, [0, 0, 1]) and np.allclose(o, [0, 0, 1])
    with pytest.raises(ps.ProstheticStepError):
        ps.axis_from_points([1, 1, 1], [1, 1, 1])
    tv, _ = z_cylinder(2.0, 0.0, 4.0)
    cv, _ = uv_sphere(5.0, [0, 0, 2.0], 12, 24)
    spec = ps.default_screw_channel(tv, cv, [0, 0, 1], [0, 0, 0], diameter_mm=2.5, extension_mm=1.0)
    top = float(cv[:, 2].max()) + 1.0
    assert spec.length_mm == pytest.approx(top - 4.0) and spec.center_lps[2] == pytest.approx(0.5 * (4.0 + top))
    assert spec.diameter_mm == 2.5 and spec.sides == 100
    with pytest.raises(ps.ProstheticStepError):
        ps.default_screw_channel(tv, cv, [0, 0, 1], [0, 0, 0], diameter_mm=None, extension_mm=1.0)


@pytest.mark.parametrize("direction", [-1.0, 1.0])
def test_draft_tibase_inputs_follow_platform_and_ios_height(direction):
    from ImplantVNLib.logic.implant_edit import EditPose

    pose = EditPose((10.0, 20.0, 30.0), (0.0, 0.0, direction), 4.0, 10.0)
    origin = np.asarray(pose.platform_lps)
    axis = np.asarray(pose.axis_lps)
    ios = origin + np.array([[0, 0, -6 * direction], [1, 2, -4 * direction], [20, 20, -15 * direction]])
    (crown, cf), (base, bf) = ps.draft_tibase_inputs(ios, pose, site_fdi=46 if direction < 0 else 16)
    for points, expected_height in ((crown, 6.0), (base, 3.0)):
        projected = (points - origin) @ (-axis)
        assert projected.min() == pytest.approx(0.0)
        assert projected.max() == pytest.approx(expected_height)
    np.testing.assert_allclose(np.max(np.linalg.norm((base - origin)[:, :2], axis=1)), 2.0)
    presenter = ps.ProstheticStepPresenter()
    presenter.set_axis(-axis, origin)
    result = presenter.build_crown_tibase(
        crown, cf, base, bf, cement_spacer_mm=0.05, screw_channel_enabled=True,
        screw_channel_diameter_mm=2.0, chimney_reach="tibase_top",
    )
    assert result.closed and result.n_components == 1 and result.removed_by_channel_mm3 > 0


def test_extract_points_from_markups_fake_node():
    class Node:
        pts = [(1.0, 2.0, 3.0), (4.0, 5.0, 6.0)]

        def GetNumberOfControlPoints(self):
            return len(self.pts)

        def GetNthControlPointPositionWorld(self, i, pos):
            pos[:] = list(self.pts[i])

    got = ps.extract_points_from_markups(Node(), min_points=2)
    assert np.allclose(got, ras_to_lps_points(Node.pts))
    with pytest.raises(ps.ProstheticStepError):
        ps.extract_points_from_markups(Node(), min_points=3)
    with pytest.raises(ps.ProstheticStepError):
        ps.extract_points_from_markups(None)


def test_model_node_with_parent_transform_is_rejected():
    node = SimpleNamespace(GetParentTransformNode=lambda: object(), GetPolyData=lambda: None)
    with pytest.raises(ps.ProstheticStepError, match="transform"):
        ps.extract_mesh_from_model_node(node)


# ------------------------------ panel (không Qt) ------------------------------
class _Combo:
    def __init__(self, node=None, data=None):
        self._node, self.currentData = node, data

    def currentNode(self):  # noqa: N802
        return self._node


class _Lbl:
    def __init__(self):
        self.text = ""
        self.style = ""

    def setText(self, t):  # noqa: N802
        self.text = t

    def setStyleSheet(self, s):  # noqa: N802
        self.style = s


class _Txt:
    text = ""

    def setPlainText(self, t):  # noqa: N802
        self.text = t


def _panel(monkeypatch, *, cement, channel_d, with_axis=True):
    session = ShellSession()
    pan = panel_mod.ProstheticPanel(session, lambda: "SYNTHETIC-REVIEWER-1", lambda: None)
    assert pan.widget is None  # không Qt -> không dựng UI nhưng logic khởi tạo được
    v, f, pts = _prep()
    cv, cf = uv_sphere(5.0, [0, 0, 2.0], 24, 48)
    tv, tf = z_cylinder(2.0, 0.0, 4.0)
    meshes = {"prep": (v, f), "crown": (cv, cf), "tb": (tv, tf)}
    names = {"Mesh trụ mài (model)": "prep", "Mão ngoài (model kín)": "crown", "Ti-base (model kín)": "tb"}
    pan.combos = {k: _Combo(n) for k, n in names.items()}
    pan.combos["Điểm margin (markups, theo thứ tự quanh vòng)"] = _Combo("margin")
    pan.combos["Trục (đường 2 điểm: gốc → hướng +)"] = _Combo("axis" if with_axis else None)
    monkeypatch.setattr(panel_mod, "extract_mesh_from_model_node", lambda n: meshes[n])

    def pts_of(node, min_points=1):
        if node is None:
            raise ps.ProstheticStepError("Chưa chọn node markups")
        return pts if node == "margin" else np.array([[0, 0, 2.0], [0, 0, 6.0]])

    monkeypatch.setattr(panel_mod, "extract_points_from_markups", pts_of)
    published = []
    def publish(v, f, *, name, **_):
        published.append(name)
        return SimpleNamespace(SetAttribute=lambda *_: None, GetScene=lambda: None)

    monkeypatch.setattr(panel_mod, "publish_mesh", publish)
    pan.cement_spin = SimpleNamespace(value=cement)
    pan.min_thk_spin = SimpleNamespace(value=0.5)
    pan.channel_check = SimpleNamespace(isChecked=lambda: True)
    pan.channel_d_spin = SimpleNamespace(value=channel_d)
    pan.reach_combo = _Combo(data="tibase_top")
    pan.backend_combo = _Combo(data="sdf")
    pan.status_label, pan.report_text = _Lbl(), _Txt()
    return pan, session, published


def test_panel_buttons_run_chain_and_do_not_approve(monkeypatch):
    pan, session, published = _panel(monkeypatch, cement=CEMENT, channel_d=2.5)
    before = {i: session.gate.step_status(i).state if hasattr(session.gate, "step_status") else None for i in range(1, 10)} \
        if hasattr(session.gate, "step_status") else None
    pan._run(pan._on_margin)
    assert "Đã vẽ đường viền" in pan.status_label.text, pan.status_label.text
    pan._run(pan._on_bottom)
    assert "Đã tạo đáy mão" in pan.status_label.text, pan.status_label.text
    pan.cement_spin.value = 0.05
    pan._run(pan._on_tibase)
    assert "Đã tạo mão trên Ti-base" in pan.status_label.text, pan.status_label.text
    assert published == ["ImplantVN_Margin_DRAFT", "ImplantVN_CrownBottom_DRAFT", "ImplantVN_CrownOnTiBase_DRAFT"]
    for tag in ("ESTIMATED", "RESEARCH ONLY", "ngưỡng tham khảo kỹ thuật", "bác sĩ"):
        assert tag in pan.report_text.text
    assert pan.presenter.state.review_status == "draft"
    if before is not None:
        after = {i: session.gate.step_status(i).state for i in range(1, 10)}
        assert after == before  # không duyệt bước nào


def test_panel_fail_closed_messages(monkeypatch):
    pan, _, published = _panel(monkeypatch, cement=0.0, channel_d=2.5)
    pan._run(pan._on_margin)
    assert "Lỗi (fail closed)" in pan.status_label.text and "Khe xi măng" in pan.status_label.text
    assert published == []
    pan2, _, published2 = _panel(monkeypatch, cement=0.05, channel_d=0.0)
    pan2._run(pan2._on_tibase)
    assert "Đường kính kênh vít" in pan2.status_label.text and published2 == []
    pan3, _, _ = _panel(monkeypatch, cement=0.05, channel_d=2.5, with_axis=False)
    pan3._run(pan3._on_tibase)
    assert "Lỗi (fail closed)" in pan3.status_label.text


def test_main_shell_registers_panel_with_few_lines_and_py39_syntax():
    src = (_EXT_DIR / "ImplantVNLib" / "ui" / "main_shell.py").read_text(encoding="utf-8")
    assert src.count("ProstheticPanel") == 2  # import cục bộ + khởi tạo: đăng ký nhỏ, cục bộ
    assert "step.index == 6" in src
    for rel in ("logic/prosthetic_step.py", "ui/prosthetic_panel.py", "ui/main_shell.py"):
        text = (_EXT_DIR / "ImplantVNLib" / rel).read_text(encoding="utf-8")
        ast.parse(text, feature_version=(3, 9))


def test_model_node_real_vtk_roundtrip():
    vtk = pytest.importorskip("vtkmodules.vtkCommonDataModel")
    from vtkmodules.util import numpy_support as ns  # noqa: F401
    from vtkmodules.vtkCommonCore import vtkPoints

    v, f = uv_sphere(2.0, [1.0, 2.0, 3.0], 8, 16)
    pts = vtkPoints()
    for p in v:
        pts.InsertNextPoint(*[float(x) for x in p])
    cells = vtk.vtkCellArray()
    for a, b, c in f:
        cells.InsertNextCell(3)
        for i in (a, b, c):
            cells.InsertCellPoint(int(i))
    poly = vtk.vtkPolyData()
    poly.SetPoints(pts)
    poly.SetPolys(cells)
    node = SimpleNamespace(GetParentTransformNode=lambda: None, GetPolyData=lambda: poly, GetName=lambda: "n")
    got_v, got_f = ps.extract_mesh_from_model_node(node)
    assert np.allclose(got_v, ras_to_lps_points(v)) and np.array_equal(got_f, f)
