"""V2-45 counter-examples: segmentation cache metadata (M3-03) and four Slicer panel guards.

Synthetic unit probes only. The real Qt/MRML behaviour is exercised by scripts/slicer_*_check.py.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import MagicMock, Mock

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "slicer" / "ImplantVN"))

from ImplantVNLib.logic import multi_implant_step as multi  # noqa: E402
from ImplantVNLib.logic import real_segmentation as rseg  # noqa: E402
from ImplantVNLib.logic.real_sample import RealSampleError, _sha256  # noqa: E402
from ImplantVNLib.ui import implant_edit, multi_implant_panel, sinus_panel, tooth_seg_panel  # noqa: E402
from ImplantVNLib.ui.implant_edit import ImplantEditPanel  # noqa: E402
from ImplantVNLib.ui.multi_implant_panel import MultiImplantPanel  # noqa: E402
from ImplantVNLib.ui.tooth_seg_panel import ToothSegPanel  # noqa: E402


# --- 1. BSP-M3-03: segmentation metadata without a usable model_version ----------------------------------

def _seg_dir(tmp_path, seg_meta):
    d = tmp_path / "real_lower"
    d.mkdir()
    (d / "meta.json").write_text(json.dumps({"case_id": "C", "case_key": "real_lower"}), encoding="utf-8")
    (d / "arrays.npz").write_bytes(b"arrays")
    (d / "seg.npz").write_bytes(b"mask")
    (d / "seg_meta.json").write_text(json.dumps(seg_meta), encoding="utf-8")
    names = ("meta.json", "arrays.npz", "seg.npz", "seg_meta.json")
    (d / "manifest.json").write_text(json.dumps({"sha256": {n: _sha256(d / n) for n in names}}), encoding="utf-8")
    return d


@pytest.mark.parametrize("value", [None, 7, "", "  \t", ["v"], True, {"a": 1}])
def test_load_segmentation_rejects_unusable_model_version(tmp_path, value):
    d = _seg_dir(tmp_path, {"review_status": "draft_ai", "model_version": value})
    with pytest.raises(RealSampleError, match="model_version"):
        rseg.load_segmentation(d)


def test_load_segmentation_rejects_missing_model_version_without_keyerror(tmp_path):
    d = _seg_dir(tmp_path, {"review_status": "draft_ai"})
    with pytest.raises(RealSampleError, match="model_version"):
        rseg.load_segmentation(d)


def test_legacy_cache_never_keyerrors_on_missing_model_version(tmp_path):
    with pytest.raises(RealSampleError, match="model_version"):
        rseg._legacy_cache(tmp_path, {"review_status": "draft_ai"})


def test_valid_model_version_passes_the_new_gate(tmp_path):
    d = _seg_dir(tmp_path, {"review_status": "draft_ai", "model_version": "DentalSegmentator@x"})
    # Later gates (volume identity / legacy cache) still fail closed, but not on model_version.
    with pytest.raises(Exception) as err:
        rseg.load_segmentation(d)
    assert "thiếu hoặc sai model_version" not in str(err.value)


# --- 2. AUDIT-V224 P2-2: add button needs implant AND sleeve in the catalog ------------------------------

def _multi_panel(catalog, count=0):
    panel = object.__new__(MultiImplantPanel)
    panel.step = NS(future=None, result=None)
    panel.editors = {i: object() for i in range(count)}
    panel.catalog = catalog
    panel.add_button, panel.remove_button = Mock(), Mock()
    panel.evaluate_button, panel.preview_button, panel.cancel_button = Mock(), Mock(), Mock()
    panel.confirm = NS(checked=False)
    return panel


def _enabled(panel):
    panel._sync()
    return panel.add_button.setEnabled.call_args.args[0]


_ITEM = {"ref": "I", "diameter_mm": 4.0, "length_mm": 10.0}
_SLEEVE = {"component": "sleeve", "ref": "S", "outer_diameter_mm": 6.0}


@pytest.mark.parametrize("catalog", [
    None, {}, {"items": [], "components": [_SLEEVE]}, {"items": [_ITEM], "components": []},
    {"items": [_ITEM]}, {"components": [_SLEEVE]},
    {"items": [_ITEM], "components": [{"component": "abutment", "ref": "A"}]},
    {"items": None, "components": None},
])
def test_add_button_disabled_without_implant_and_sleeve(catalog):
    assert _enabled(_multi_panel(catalog)) is False


def test_add_button_enabled_only_with_complete_catalog_and_below_limit():
    full = {"items": [_ITEM], "components": [_SLEEVE]}
    assert multi.MAX_MULTI_SITES == 8
    assert _enabled(_multi_panel(full, count=multi.MAX_MULTI_SITES - 1)) is True
    assert _enabled(_multi_panel(full, count=multi.MAX_MULTI_SITES)) is False
    assert _enabled(_multi_panel(multi.simulation_catalog())) is True


def test_multi_guard_stays_fail_closed_when_inactive():
    panel = object.__new__(MultiImplantPanel)
    panel.active = lambda: False
    action = Mock()
    panel._guard(action)
    action.assert_not_called()


# --- 3. AUDIT-V230 P2-1: seed node that left the scene ---------------------------------------------------

class _Seeds:
    def __init__(self, scene):
        self._scene = scene
        self.counted = False

    def GetScene(self):
        return self._scene

    def GetNumberOfDefinedControlPoints(self):
        self.counted = True
        return 3


def _tooth_panel(node):
    panel = object.__new__(ToothSegPanel)
    panel.seeds = NS(currentNode=lambda: node)
    panel._owned_seeds = node
    panel.future = None
    panel.fdi = NS(currentIndex=1)
    panel.seed_info, panel.place_button = Mock(), Mock()
    panel.undo_button, panel.run_button = Mock(), Mock()
    return panel


def test_tooth_sync_ignores_node_removed_from_scene():
    node = _Seeds(None)
    panel = _tooth_panel(node)
    panel._sync()
    assert node.counted is False
    panel.seed_info.setText.assert_called_once_with("Chưa có mốc đích")
    panel.run_button.setEnabled.assert_called_once_with(False)
    panel.undo_button.setEnabled.assert_called_once_with(False)
    panel.place_button.setEnabled.assert_called_once_with(True)


def test_tooth_sync_still_counts_live_node():
    node = _Seeds(object())
    panel = _tooth_panel(node)
    panel._sync()
    assert node.counted is True
    panel.run_button.setEnabled.assert_called_once_with(True)


def test_tooth_sync_none_node():
    panel = _tooth_panel(None)
    panel._sync()
    panel.run_button.setEnabled.assert_called_once_with(False)


# --- 4. AUDIT-V234 P2-1/2: sinus fallback group box and get_bone without a bundle ----------------------

class _Group:
    def __init__(self, title=""):
        self.title = title

    def setEnabled(self, _value):
        pass


class _SlotGroup:
    __slots__ = ("title",)

    def __init__(self, title=""):
        self.title = title

    def setEnabled(self, _value):
        pass


def _build_sinus_panel(monkeypatch, group_cls):
    qt = MagicMock()
    qt.QGroupBox = group_cls
    slicer = MagicMock()
    monkeypatch.setitem(sys.modules, "qt", qt)
    monkeypatch.setitem(sys.modules, "slicer", slicer)
    monkeypatch.setitem(sys.modules, "ctk", None)  # forces the ImportError fallback
    return sinus_panel.SinusPanel(lambda: None)


def test_sinus_fallback_groupbox_starts_collapsed(monkeypatch):
    panel = _build_sinus_panel(monkeypatch, _Group)
    assert panel._draft.collapsed is True and panel._draft_collapsed() is True
    panel._reset_fields()
    assert panel._draft.collapsed is True


def test_sinus_fallback_without_collapsed_attribute_is_safe(monkeypatch):
    panel = _build_sinus_panel(monkeypatch, _SlotGroup)
    assert not hasattr(panel._draft, "collapsed")
    assert panel._draft_collapsed() is True
    panel._reset_fields()
    direction = Mock()
    direction.GetScene.return_value = object()
    panel._points = {"direction": direction}
    panel._toggle_draft()
    direction.SetDisplayVisibility.assert_called_once_with(False)


def _get_bone(monkeypatch, session):
    captured = {}
    monkeypatch.setattr(sinus_panel, "attach_sinus_panel",
                        lambda layout, vol, imp, **kw: captured.update(kw) or Mock())
    sinus_panel.register_sinus_step(session, Mock())
    return captured["get_bone"]


def test_get_bone_without_bundle_returns_none(monkeypatch):
    session = NS(demo_bundle=None, is_real_case=lambda: pytest.fail("must not inspect a missing bundle"),
                 current_step=3)
    assert _get_bone(monkeypatch, session)() is None


@pytest.mark.parametrize("real", [True, False])
def test_get_bone_without_masks_returns_none(monkeypatch, real):
    bundle = NS(pathway="maxilla", masks=None, volume_affine_lps=np.eye(4))
    session = NS(demo_bundle=bundle, is_real_case=lambda: real, current_step=3)
    assert _get_bone(monkeypatch, session)() is None


def test_get_bone_unknown_mask_is_none_and_graft_fails_closed(monkeypatch):
    bundle = NS(pathway="maxilla", masks={}, volume_affine_lps=np.eye(4))
    session = NS(demo_bundle=bundle, is_real_case=lambda: True, current_step=3)
    assert _get_bone(monkeypatch, session)() is None
    from ImplantVNLib.logic import sinus_step
    impl = NS(diameter_mm=4.0, length_mm=10.0, platform_lps=(0, 0, 0), axis_lps=(0, 0, 1))
    with pytest.raises(ValueError, match="mặt nạ xương"):
        sinus_step.plan_ridge_graft(NS(data=np.zeros((2, 2, 2))), None, impl, (1, 0, 0),
                                    height_mm=5, thickness_mm=1, angle_deg=90)


# --- 5. AUDIT-V228 P2-1: _drop_multi on a widget without `collapsed` ------------------------------------

def _owner(box):
    owner = object.__new__(ImplantEditPanel)
    owner.multi_box = box
    owner.multi_layout = Mock()
    owner.multi_panel = Mock()
    return owner


def test_drop_multi_tolerates_box_without_collapsed():
    box = NS()
    owner = _owner(box)
    panel = owner.multi_panel
    owner._drop_multi()
    assert not hasattr(box, "collapsed")
    assert owner.multi_panel is None
    owner.multi_layout.removeWidget.assert_called_once_with(panel.widget)
    panel.dispose.assert_called_once_with()


def test_drop_multi_still_collapses_real_drawer():
    box = NS(collapsed=False)
    owner = _owner(box)
    owner._drop_multi()
    assert box.collapsed is True


def test_drop_multi_without_box_or_panel():
    owner = object.__new__(ImplantEditPanel)
    owner._drop_multi()
    assert owner.multi_panel is None
    assert implant_edit and multi_implant_panel and tooth_seg_panel  # modules imported for the probes
