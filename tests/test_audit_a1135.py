"""AUDIT-35: independent hostile probes for A11-35 (``53e5267``).

Strict xfails are open findings, see docs/audit/AUDIT_A11_35.md. All data is
synthetic. Plate interfaces sit half a voxel outside the first/last bone centre.
"""
from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

from ivn.catalog import CatalogError, load_catalog, load_fsp_catalog
from ivn.geom.dicom_io import Volume
from ivn.geom.grid import LabelMap
from ivn.sinus_lift import SinusLiftError, SinusLiftPlanSpec, simulate_sinus_lift

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "slicer" / "ImplantVN"))

from ImplantVNLib.logic import sinus_step  # noqa: E402

SPACING = 0.5
AXIS = (0.0, 0.0, 1.0)
SEED = (0.0, 0.0, 8.0)
PLATFORM = (0.0, 0.0, 1.5)
X = np.arange(-24, 25) * SPACING  # -12 .. 12
Z = np.arange(-20, 53) * SPACING  # -10 .. 26
AIR, SOFT, BONE = -850, 100, 950


def _phantom(*, bone_gv=BONE, socket=False, opposing=False, tunnel=None):
    z, y, x = np.meshgrid(Z, X, X, indexing="ij")
    bone = ((z >= 0) & (z <= 5)) | ((z >= 12.5) & (z <= 14))
    air = (z >= 5.5) & (z <= 12) & (abs(x) <= 3) & (abs(y) <= 3)
    if socket:  # 1.5 mm deep central recess in the crest, radius 1 mm
        bone &= ~((z <= 1.25) & (np.hypot(x, y) <= 1.0))
    if opposing:  # plate coronal to the site, e.g. an opposing tooth in the FOV
        bone |= (z >= -5) & (z <= -4)
    if tunnel:  # thin air channel from the chamber to one side of the field of view
        name, sign = tunnel
        coord = {"x": x, "y": y, "z": z}[name]
        reach = coord >= (2.0 if name != "z" else 8.0) if sign > 0 else coord <= (-2.0 if name != "z" else 8.0)
        channel = reach
        for other, value in (("x", x), ("y", y), ("z", z)):
            if other != name:
                centre = 8.0 if other == "z" else 2.5
                channel = channel & (value == centre)
        air |= channel
    data = np.where(air, AIR, np.where(bone, bone_gv, SOFT)).astype(np.int16)
    affine = np.diag([SPACING, SPACING, SPACING, 1.0])
    affine[:3, 3] = (X[0], X[0], Z[0])
    return Volume(data, affine, (SPACING,) * 3, "SYNTHETIC")


def _preset(size=(24.0, 24.0, 32.0)):
    return replace(sinus_step.load_sinus_preset(), roi_size_mm=size)


IMPLANT = SimpleNamespace(platform_lps=PLATFORM, axis_lps=AXIS, length_mm=7.0, diameter_mm=2.0)
PLAIN = SinusLiftPlanSpec(PLATFORM, AXIS, 1.0, 1.5, "lateral")


def _survey(offset, *, air=AIR, cancellous=400, spec=PLAIN):
    # Cortex cut-off -850 + 1.35 * 1250 = 837.5: the 950 plates count as cortex.
    preset = sinus_step.load_sinus_preset()
    return sinus_step.with_ridge_probe(
        spec, preset.ridge_config, coronal_offset_mm=offset, air_gv=air, cancellous_gv=cancellous)


def _run(volume, spec, size=(24.0, 24.0, 32.0)):
    return sinus_step.run_sinus_step(
        volume, seed_lps=SEED, preset=_preset(size), implant=IMPLANT, lift_spec=spec)


def _text(result):
    return "\n".join(result.display_lines())


# --- M2: the six faces of the acquisition grid ------------------------------

FACES = [(axis, side) for axis in (0, 1, 2) for side in (0, -1)]


def _anisotropic_masks():
    spacing = (0.4, 0.5, 0.6)
    x = np.arange(61) * spacing[0] - 12.0
    y = np.arange(49) * spacing[1] - 12.0
    z = np.arange(41) * spacing[2] - 6.0
    zz, yy, xx = np.meshgrid(z, y, x, indexing="ij")
    bone = ((zz >= 0) & (zz <= 4.8)) | ((zz >= 12.5) & (zz <= 14))
    air = (zz >= 5.3) & (zz <= 12) & (abs(xx) <= 3) & (abs(yy) <= 3)
    affine = np.diag([*spacing, 1.0])
    affine[:3, 3] = (x[0], y[0], z[0])
    volume = Volume(np.where(bone, 950, 100).astype(np.int16), affine, spacing, "SYNTHETIC")
    return volume, bone, air, affine


@pytest.mark.parametrize("axis,side", FACES, ids=[f"{'kji'[a]}_{'max' if s else 'min'}" for a, s in FACES])
def test_one_air_voxel_on_any_face_refuses_and_one_voxel_inside_does_not(axis, side):
    volume, bone, air, affine = _anisotropic_masks()
    spec = SinusLiftPlanSpec((0, 0, 1.8), AXIS, 1.0, 1.5, "lateral")
    index = [3, 3, 3]
    index[axis] = 1 if side == 0 else air.shape[axis] - 2
    inside = air.copy()
    inside[tuple(index)] = True
    simulate_sinus_lift(LabelMap(bone, affine), LabelMap(inside, affine), volume, spec, error_budget_mm=0.2)
    index[axis] = side
    air[tuple(index)] = True
    with pytest.raises(SinusLiftError, match="chạm biên ảnh CBCT"):
        simulate_sinus_lift(LabelMap(bone, affine), LabelMap(air, affine), volume, spec, error_budget_mm=0.2)


FULL_FOV = (24.0, 24.0, 36.0)  # seed z=8, volume z=-10..26


@pytest.mark.parametrize("tunnel", [(n, s) for n in "xyz" for s in (-1, 1)], ids=lambda t: f"{t[0]}{t[1]:+d}")
def test_connected_air_on_each_face_reaches_the_ui_in_vietnamese(tunnel):
    result = _run(_phantom(tunnel=tunnel), PLAIN, FULL_FOV)
    assert result.lift is None, tunnel
    assert "chạm biên ảnh CBCT" in _text(result)
    assert "scan boundary" not in _text(result)


def test_sinus_cut_by_the_scan_is_refused_when_the_roi_stops_one_voxel_short():
    # The same air reaches the x=+12 face of the image; the ROI ends at x=+11.5.
    result = _run(_phantom(tunnel=("x", 1)), PLAIN, (23.0, 24.0, 36.0))
    assert result.lift is None
    assert "Vùng khí liên thông chạm biên" in result.lift_error
    assert result.rbh_status == "UNKNOWN"


def test_broad_cut_beyond_roi_is_not_a_separate_air_chamber():
    volume = _phantom()
    z, y, x = np.ogrid[:len(Z), :len(X), :len(X)]
    volume.data[(Z[z] >= 6) & (Z[z] <= 11) & (abs(X[y]) <= 2) & (X[x] >= 3)] = AIR
    result = _run(volume, _survey(3.0), (16.0, 16.0, 32.0))
    assert not result.segmentation.air_mask[:, :, -1].any()
    assert result.lift is None and result.rbh_status == "UNKNOWN"
    assert "Vùng khí liên thông chạm biên" in result.lift_error


# --- Survey origin and ROI boundary -----------------------------------------

# ROI z = 8 ± 16 gives [-8, 24]; pad = probe radius 2 + half voxel 0.25.
@pytest.mark.parametrize("offset,accepted", [(7.25, True), (7.26, False)])
def test_survey_origin_at_the_coronal_roi_face(offset, accepted):
    # offset 7.25 -> origin z = -5.75 = -8 + 2.25. The 6 mm search ends at z=0.25,
    # too shallow for a 1 mm bone run, so use a crest 2 mm more coronal.
    volume = _phantom()
    volume.data[(Z >= -2) & (Z < 0)] = BONE
    result = _run(volume, _survey(offset))
    assert (result.lift is not None) is accepted, result.lift_error
    if not accepted:
        assert "chưa phủ toàn bộ vùng khảo sát" in result.lift_error
        assert result.rbh_lower_bound_mm is None


@pytest.mark.parametrize("width,accepted", [(4.5, True), (4.4, False)])
def test_survey_disk_at_the_lateral_roi_face(width, accepted):
    result = _run(_phantom(), _survey(3.0), (width, 24.0, 32.0))
    assert (result.lift is not None) is accepted, result.lift_error
    if not accepted:
        assert result.rbh_status == "UNKNOWN"


@pytest.mark.parametrize("offset", [0.5, 1.5, 1.75])
def test_origin_in_or_on_bone_is_refused_without_a_volume(offset):
    result = _run(_phantom(), _survey(offset))
    assert result.lift is None and "Không khảo sát được mào xương" in result.lift_error
    assert result.rbh_status == "UNKNOWN" and result.rbh_lower_bound_after_budget_mm is None


def test_socket_is_flagged_and_an_intact_crest_is_not():
    for socket in (True, False):
        result = _run(_phantom(socket=socket), _survey(3.0))
        assert result.lift is not None, result.lift_error
        assert ("Cần kiểm tra ổ nhổ răng" in result.lift.note) is socket, result.lift.note


def test_bone_coronal_to_the_site_cannot_stand_in_for_the_crest():
    # Same socket. A longer pull-back makes the probe stop on the plate at z=-5..-4.
    result = _run(_phantom(socket=True, opposing=True), _survey(7.0))
    assert result.lift is None or "Cần kiểm tra ổ nhổ răng" in result.lift.note


# --- GV references ----------------------------------------------------------

def test_cap_flag_follows_the_typed_cancellous_value_on_the_same_image():
    volume = _phantom(bone_gv=700)
    low = _run(volume, _survey(3.0, cancellous=200))  # cut-off -850+1.35*1050 = 567.5
    high = _run(volume, _survey(3.0, cancellous=500))  # cut-off 972.5
    assert "Nghi thiếu vỏ mào" not in low.lift.note
    assert "Nghi thiếu vỏ mào" in high.lift.note


def test_cap_test_that_cannot_fail_is_not_reported_as_passed():
    # Cut-off 567.5 is under the preset bone threshold 600: every bone voxel is "cortex".
    result = _run(_phantom(bone_gv=700), _survey(3.0, cancellous=200))
    text = _text(result)
    assert result.lift is None or "vỏ mào" in text


def test_socket_warning_survives_a_later_lift_failure():
    tall = SinusLiftPlanSpec(PLATFORM, AXIS, 50.0, 1.5, "lateral")
    result = _run(_phantom(socket=True), _survey(3.0, spec=tall))
    assert result.lift is None
    assert "ổ nhổ răng" in _text(result) and "Chưa khảo sát" not in _text(result)


# --- Panel: stale GV references across cases --------------------------------

class _Signal:
    def __init__(self):
        self.slots = []

    def connect(self, slot):
        self.slots.append(slot)

    def emit(self, *args):
        for slot in self.slots:
            slot(*args)


class _Widget:
    def __init__(self, text="", *_args):
        self._text = text if isinstance(text, str) else ""
        self.checked, self.enabled, self.currentIndex = False, True, 0
        self.textChanged, self.toggled, self.clicked = _Signal(), _Signal(), _Signal()
        self.currentIndexChanged = _Signal()

    text = property(lambda self: self._text)

    def setText(self, value):
        if value != self._text:
            self._text = value
            self.textChanged.emit(value)

    def clear(self):
        self.setText("")

    def setEnabled(self, value):
        self.enabled = value

    def setCheckable(self, _value):
        pass

    def setChecked(self, value):
        self.checked = value

    def __getattr__(self, _name):  # layout and cosmetic calls
        return lambda *a, **k: None


class _Scene:
    StartCloseEvent = 1

    def AddObserver(self, _event, callback):
        self.on_close = callback
        return 1

    def RemoveObserver(self, _tag):
        pass


@pytest.fixture
def panel(monkeypatch):
    qt = ModuleType("qt")
    for name in ("QGroupBox", "QFormLayout", "QLabel", "QPushButton", "QWidget", "QHBoxLayout",
                 "QLineEdit", "QComboBox"):
        setattr(qt, name, _Widget)
    qt.Qt = SimpleNamespace(PlainText=0)
    slicer = ModuleType("slicer")
    slicer.mrmlScene = _Scene()
    monkeypatch.setitem(sys.modules, "qt", qt)
    monkeypatch.setitem(sys.modules, "slicer", slicer)
    from ImplantVNLib.ui.sinus_panel import SinusPanel

    state = {"volume": SimpleNamespace(GetScene=lambda: True), "implant": IMPLANT}
    made = SinusPanel(lambda: state["volume"], lambda: state["implant"])
    for field, value in ((made._coronal_offset, "3"), (made._air_gv, "-850"), (made._cancellous_gv, "950")):
        field.setText(value)
    return made, state, slicer.mrmlScene


def _gv(made):
    return made._coronal_offset.text, made._air_gv.text, made._cancellous_gv.text


def test_new_case_clears_references_and_offset(panel):
    made, state, _ = panel
    state["volume"] = SimpleNamespace(GetScene=lambda: True)
    made.refresh()
    assert _gv(made) == ("", "", "")


def test_new_case_without_a_shell_refresh_cannot_run_with_old_references(panel):
    made, state, _ = panel
    state["volume"] = SimpleNamespace(GetScene=lambda: True)
    made.run()
    assert _gv(made) == ("", "", "")


@pytest.mark.parametrize("gap", ["removed", "none", "scene_close"])
def test_references_do_not_survive_a_gap_between_cases(panel, gap):
    made, state, scene = panel
    if gap == "removed":
        state["volume"].GetScene = lambda: None
    else:
        state["volume"] = None
    if gap == "scene_close":
        scene.on_close()
    made.refresh()
    state["volume"] = SimpleNamespace(GetScene=lambda: True)
    made.refresh()
    assert _gv(made) == ("", "", "")


def test_pose_change_clears_offset_and_keeps_same_scan_references(panel):
    made, state, _ = panel
    state["implant"] = SimpleNamespace(platform_lps=(0, 0, 2), axis_lps=AXIS, length_mm=7, diameter_mm=2)
    made.refresh()
    assert _gv(made) == ("", "-850", "950")


@pytest.mark.parametrize("values", [("3", "", ""), ("", "-850", ""), ("", "", "950"), ("3", "-850", ""),
                                    ("nan", "-850", "950"), ("0", "-850", "950"), ("-3", "-850", "950"),
                                    ("3", "950", "-850"), ("3", "-inf", "950"), ("3", "abc", "950")])
def test_partial_or_nonsense_references_refuse_the_draft(panel, values):
    made, _, _ = panel
    for field, value in zip((made._coronal_offset, made._air_gv, made._cancellous_gv), values):
        field.setText(value)
    made._lift.setChecked(True)
    made._approach.currentIndex = 2
    made._lift_height.setText("1")
    made._lift_radius.setText("1.5")
    with pytest.raises(ValueError):
        made._draft_lift(IMPLANT)


# --- M3: integers that do not fit ------------------------------------------

@pytest.mark.parametrize("digits", [309, 400, 5000])
@pytest.mark.parametrize("sign", ["", "-"])
def test_huge_integers_are_catalog_errors_in_both_loaders(tmp_path, digits, sign):
    number = sign + "9" * digits
    item = dict(manufacturer="m", model="m", ref="r", diameter_mm="@", length_mm=10, kind="k", platform="p")
    plain = tmp_path / "plain.json"
    plain.write_text(json.dumps({"units": "mm", "items": [item]}).replace('"@"', number), encoding="utf-8")
    with pytest.raises(CatalogError):
        load_catalog(plain)
    row = dict(D_top=4, D_base=3, L=10, Offset="@", Ring_OD=5, Ring_ID=4, Ring_H=3)
    fsp = tmp_path / "fsp.json"
    fsp.write_text(json.dumps({"Brand": "b", "System": "s", "Sizes": {"4/10": row}}).replace('"@"', number),
                   encoding="utf-8")
    with pytest.raises(CatalogError):
        load_fsp_catalog(fsp, component="implant", units="mm", offset_reference="o", source_license="l")
