"""A11-07: logic đóng lưới IOS (ngoài Slicer, dữ liệu giả giải tích) + panel không-Qt + nối vào bundle."""
from __future__ import annotations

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

from ImplantVNLib.logic import ios_close_step as st  # noqa: E402
from ImplantVNLib.logic.demo_case import MeshData  # noqa: E402
from ImplantVNLib.ui.ios_close_panel import BUTTON_TEXT, IOSClosePanel  # noqa: E402
from tests.test_ios_close import hemisphere  # noqa: E402
from ivn.mesh_offset import validate_closed_mesh  # noqa: E402


def _bundle(*meshes):
    return SimpleNamespace(meshes=list(meshes), meta={}, cad_meshes={})


def test_close_bundle_open_mesh_estimated_and_cad_valid():
    V, F = hemisphere()
    b = _bundle(MeshData("ios", V, F))
    info = st.close_bundle_meshes(b)
    assert info["ios"]["status"] == "ESTIMATED" and info["ios"]["requires_doctor_confirmation"] is True
    assert info["ios"]["preset_source"]
    m = st.cad_mesh_for(b, "ios")
    validate_closed_mesh(m.vertices_lps, m.faces)
    assert len(b.meshes[0].faces) == len(F)  # lưới gốc không bị đổi
    assert any("ESTIMATED" in ln for ln in st.report_lines(info))


def test_closed_mesh_not_needed_and_failure_is_unknown_not_blocking():
    V, F = hemisphere()
    cv, cf = st.close_mesh_data(MeshData("x", V, F))["mesh"].vertices_lps, st.close_mesh_data(MeshData("x", V, F))["mesh"].faces
    b = _bundle(MeshData("closed", cv, cf), MeshData("bad", np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0.0]]), np.array([[0, 1, 2]])))
    info = st.close_bundle_meshes(b)
    assert info["closed"]["status"] == "NOT_NEEDED"
    assert info["bad"]["status"] == "UNKNOWN" or info["bad"]["status"] == "ESTIMATED"
    assert st.cad_mesh_for(b, "closed") is b.meshes[0]


def test_unknown_when_exceeding_limit():
    V, F = hemisphere()
    b = _bundle(MeshData("ios", V, F))
    import dataclasses
    from ivn import ios_close as ic
    p = dataclasses.replace(ic.load_preset(ic.default_preset_path()), max_filled_area_fraction=1e-6)
    info = st.close_bundle_meshes(b, p)
    assert info["ios"]["status"] == "UNKNOWN" and st.cad_mesh_for(b, "ios", p) is None


def test_panel_without_qt_runs_logic():
    V, F = hemisphere()
    clinician_ok = dict(layers=SimpleNamespace(mode="clinician"), gate=SimpleNamespace(is_intake_blocked=False))
    panel = IOSClosePanel(SimpleNamespace(demo_bundle=_bundle(MeshData("ios", V, F)), **clinician_ok))
    assert "ESTIMATED" in BUTTON_TEXT
    txt = panel.on_close_clicked()
    assert "ESTIMATED" in txt and "ios" in txt
    assert "Chưa có ca" in IOSClosePanel(SimpleNamespace(demo_bundle=None, **clinician_ok)).on_close_clicked()
