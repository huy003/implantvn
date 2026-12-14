"""AUDIT-V210: independent cross-vendor counterexample probes for team/V2-10 (f98bdeb).

100% synthetic data in CBCT_LPS (mm); probes R11-CROWN-SIZE-GUARD and R15-AUTOPLAN-UI-BRANCH
boundaries, ULP precision, arbitrary SO(3) rotation, fail-closed presets/reflections,
gain invariance across 0.47/1.0/2.6, mid-VNS drag/cancel UI isolation, and L8/ReviewGraph guards.
"""
from __future__ import annotations

from concurrent.futures import CancelledError
from dataclasses import replace
import json
import math
from pathlib import Path
import sys
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from ivn import crown_eval, plan_default as planning, vns_refine as vns
from ivn.crown import (
    CrownError,
    VirtualCrownSpec,
    generate_virtual_crown,
    signed_distance_mesh_to_mesh,
)
from ivn.crown_eval import CrownEvalError, check_generated_crown, load_crown_size_preset
from ivn.frames import FrameError
from ivn.mesh_qc import check_mesh
from ivn.plan_refine import (
    RefineError,
    SlackTerm,
    improves_seed,
    refine_candidates,
    select_seed_candidates,
    slack_of_metrics,
)
from ivn.review import Artifact, ReviewError, ReviewGraph
from tests.test_plan_refine import env  # noqa: F401

_EXT = str(Path(__file__).resolve().parents[1] / "slicer" / "ImplantVN")
if _EXT not in sys.path:
    sys.path.insert(0, _EXT)

from ImplantVNLib.logic import implant_edit as edit, prosthetic_step, reg_step  # noqa: E402
from ImplantVNLib.logic.demo_steps import step_lines  # noqa: E402
from ImplantVNLib.logic.shell_logic import ShellSession  # noqa: E402
from ImplantVNLib.ui import implant_edit as ui_edit  # noqa: E402


_BASE_SPEC = VirtualCrownSpec(
    site_fdi=46,
    center_lps=(0.0, 0.0, 0.0),
    axis_lps=(0.0, 0.0, -1.0),
    buccolingual_mm=9.0,
    mesiodistal_mm=10.0,
    height_mm=8.0,
)


# ---------------------------------------------------------------------------
# 1. R11-CROWN-SIZE-GUARD
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("axis_idx,field,lo,hi", [
    (0, "buccolingual_mm", 2.7, 25.2),  # X - 0.2 in [2.5, 25.0]
    (1, "mesiodistal_mm", 1.0, 20.0),
    (2, "height_mm", 3.0, 25.0),
])
def test_audit_r11_three_axes_exact_bounds_and_1ulp_no_shrink(axis_idx, field, lo, hi):
    for bound, out_val in ((lo, math.nextafter(lo, -math.inf)), (hi, math.nextafter(hi, math.inf))):
        in_val = math.nextafter(bound, math.inf if bound == lo else -math.inf)
        for valid in (bound, in_val):
            spec = replace(_BASE_SPEC, **{field: valid})
            verts, faces = generate_virtual_crown(spec)
            assert check_mesh(verts, faces)["ok"]
            # Must never shrink or resize the generated crown to fit.
            assert np.ptp(verts[:, axis_idx]) == valid
        with pytest.raises(CrownEvalError, match=field):
            generate_virtual_crown(replace(_BASE_SPEC, **{field: out_val}))


def test_audit_r11_center_shift_3d_pythagorean_and_1ulp():
    # ||(9, 0, 12)|| == 15.0 exactly
    verts, _ = generate_virtual_crown(_BASE_SPEC, reference_center_lps=(-9.0, 0.0, -12.0))
    assert np.ptp(verts, axis=0).tolist() == [9.0, 10.0, 8.0]

    # ||(9, 1, 12)|| == sqrt(226) > 15.0 -> blocked
    with pytest.raises(CrownEvalError, match="shift"):
        generate_virtual_crown(_BASE_SPEC, reference_center_lps=(-9.0, -1.0, -12.0))

    # 1 ULP inside vs outside 15.0 mm
    audit_in = check_generated_crown((9.0, 10.0, 8.0), (0.0, 0.0, math.nextafter(15.0, 0.0)), (0.0, 0.0, 0.0))
    assert audit_in.label == "ESTIMATED" and audit_in.requires_doctor_confirmation is True
    with pytest.raises(CrownEvalError, match="shift"):
        generate_virtual_crown(_BASE_SPEC, reference_center_lps=(0.0, 0.0, math.nextafter(15.0, math.inf)))

    # Direct generation far from volume origin uses caller center as reference (shift == 0)
    far_spec = replace(_BASE_SPEC, center_lps=(185.0, -210.0, 95.0))
    far_v, far_f = generate_virtual_crown(far_spec)
    assert check_mesh(far_v, far_f)["ok"]
    assert np.ptp(far_v, axis=0).tolist() == [9.0, 10.0, 8.0]


@pytest.mark.parametrize("seed", [3, 11, 29, 47])
def test_audit_r11_arbitrary_rotation_preserves_local_extents_and_blocks_oob(seed):
    rot = Rotation.random(random_state=seed).as_matrix()
    center = np.array([64.0, -32.0, 18.0])
    # Max bounds: rotated world AABB will exceed [25, 20, 25], yet local extents are valid
    max_spec = VirtualCrownSpec(
        site_fdi=16,
        center_lps=tuple(center),
        axis_lps=tuple(rot[:, 2]),
        buccolingual_dir_lps=tuple(rot[:, 0]),
        buccolingual_mm=25.2,
        mesiodistal_mm=20.0,
        height_mm=25.0,
    )
    verts, faces = generate_virtual_crown(max_spec, reference_center_lps=tuple(center - np.array([9.0, 0.0, 12.0])))
    assert check_mesh(verts, faces)["ok"]
    local = (verts - center) @ rot
    np.testing.assert_allclose(np.ptp(local, axis=0), [25.2, 20.0, 25.0], atol=1e-12, rtol=0.0)

    # 1 ULP over any local bound under rotation must raise without resizing
    for field, over in (
        ("buccolingual_mm", math.nextafter(25.2, math.inf)),
        ("mesiodistal_mm", math.nextafter(20.0, math.inf)),
        ("height_mm", math.nextafter(25.0, math.inf)),
    ):
        with pytest.raises(CrownEvalError, match=field):
            generate_virtual_crown(replace(max_spec, **{field: over}))


@pytest.mark.parametrize("bad_scalar", [True, False, np.bool_(True), np.nan, np.inf, -np.inf, "9.0", None, 2 + 1j])
def test_audit_r11_rejects_bool_nan_inf_non_numeric_inputs(bad_scalar):
    with pytest.raises(CrownError):
        generate_virtual_crown(replace(_BASE_SPEC, buccolingual_mm=bad_scalar))
    with pytest.raises(CrownError):
        check_generated_crown((bad_scalar, 10.0, 8.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    with pytest.raises(CrownError):
        check_generated_crown((9.0, 10.0, 8.0), (bad_scalar, 0.0, 0.0), (0.0, 0.0, 0.0))
    with pytest.raises(CrownError):
        check_generated_crown((9.0, 10.0, 8.0), (0.0, 0.0, 0.0), (0.0, 0.0, bad_scalar))


@pytest.mark.parametrize("override", [
    {"preset_source": "clinical_approved"},
    {"preset_id": "other_preset"},
    {"requires_doctor_confirmation": False},
    {"status_label": "approved"},
    {"source": ""},
    {"x_correction_mm": 0.2},
    {"x_correction_mm": True},
    {"max_shift_mm": -0.1},
    {"max_shift_mm": True},
    {"min_xyz_mm": [0.0, 1.0, 3.0]},
    {"min_xyz_mm": [True, 1.0, 3.0]},
    {"max_xyz_mm": [2.0, 20.0, 25.0]},
])
def test_audit_r11_rejects_tampered_or_missing_preset(override, tmp_path, monkeypatch):
    base = json.loads(crown_eval._SIZE_PRESET.read_text(encoding="utf-8"))
    bad_path = tmp_path / "bad_preset.json"
    bad_path.write_text(json.dumps({**base, **override}), encoding="utf-8")
    with pytest.raises(CrownError):
        load_crown_size_preset(bad_path)
    monkeypatch.setattr(crown_eval, "_SIZE_PRESET", bad_path)
    with pytest.raises(CrownError):
        generate_virtual_crown(_BASE_SPEC)
    bad_path.unlink()
    with pytest.raises(CrownError):
        generate_virtual_crown(_BASE_SPEC)


def test_audit_r11_rejects_collinear_and_reflected_axes():
    with pytest.raises(CrownError):
        generate_virtual_crown(replace(_BASE_SPEC, buccolingual_dir_lps=(0.0, 0.0, -1.0)))
    with pytest.raises(CrownError):
        generate_virtual_crown(replace(_BASE_SPEC, axis_lps=(0.0, 0.0, 0.0)))
    with pytest.raises(CrownError):
        generate_virtual_crown(replace(_BASE_SPEC, axis_lps=(0.0, 0.0, -1.5)))
    with pytest.raises(CrownError):
        generate_virtual_crown(replace(_BASE_SPEC, frame="SLICER_RAS"))

    # Monkeypatching a reflected frame into pose construction must be caught by assert_rigid
    presets = planning.load_planning_presets()
    cfg = planning.build_refine_config(presets, "mandible")
    bsr = planning.build_bsr_vns_config(presets)
    with pytest.raises(FrameError):
        vns.preview_pose_vns((0.0, 0.0, 0.0), np.diag([-1.0, 1.0, 1.0]), lambda *_: {}, cfg, bsr)


def test_audit_r11_prosthetic_step_draft_tibase_bounds_no_shrink(monkeypatch):
    from ivn import guide_pipeline

    pose = edit.EditPose((0.0, 0.0, 0.0), (0.0, 0.0, -1.0), 4.0, 10.0)
    # Valid exact boundaries: 3.0 mm and 25.0 mm along -axis (+z)
    for h in (3.0, 25.0):
        monkeypatch.setattr(guide_pipeline, "axis_point_at_surface", lambda *args, _h=h: np.array([0.0, 0.0, _h]))
        crown, base = prosthetic_step.draft_tibase_inputs([], pose, site_fdi=46)
        assert np.ptp(crown[0][:, 2]) == pytest.approx(h, abs=1e-12)
        assert check_mesh(*crown)["ok"] and check_mesh(*base)["ok"]

    # 1 ULP outside [3.0, 25.0] must fail closed without shrinking
    for bad_h in (math.nextafter(3.0, -math.inf), math.nextafter(25.0, math.inf)):
        monkeypatch.setattr(guide_pipeline, "axis_point_at_surface", lambda *args, _h=bad_h: np.array([0.0, 0.0, _h]))
        with pytest.raises(prosthetic_step.ProstheticStepError):
            prosthetic_step.draft_tibase_inputs([], pose, site_fdi=46)


# ---------------------------------------------------------------------------
# 2. R15-AUTOPLAN-UI-BRANCH
# ---------------------------------------------------------------------------


def _bsr_hist_and_shell_cost(samples: np.ndarray) -> tuple[int, float]:
    """Independent reference of EXE!141439020 + EXE!141487840 at r = R + 0.5 mm."""
    bins, counts = np.unique(np.trunc(samples / 100.0).astype(int) * 100, return_counts=True)
    cum = counts.cumsum()
    best_thr, best_cnt = 0, -1
    for i in range(1, len(bins) - 1):
        if cum[i] < len(samples) // 4:
            continue
        j = int(np.searchsorted(bins, bins[i] + 400))
        if j < len(bins):
            cnt = int(cum[j] - cum[i])
            if cnt > best_cnt:
                best_thr, best_cnt = int(bins[i]), cnt
    # s = 0.5 mm -> 30 * (1.5 - 0.5 * 0.5) = 37.5 if d < T_b else 0
    return best_thr, (37.5 if samples[20] < best_thr else 0.0)


def test_audit_r15_k15_gain_invariance_with_05mm_shell_voxel(env, monkeypatch):
    pi = env["inp"]
    grid = replace(pi.config.search_grid, buccolingual_offsets_mm=(0.0,))
    pi = replace(pi, config=replace(pi.config, search_grid=grid))
    presets = planning.load_planning_presets()
    cfg = planning.build_refine_config(presets, "mandible")
    bsr = planning.build_bsr_vns_config(presets)
    seed = select_seed_candidates(planning.plan_with_diagnostics(pi).candidates, cfg, 1)
    ref = vns.refine_candidates_vns(pi, seed, cfg, bsr)
    assert ref.refined

    monkeypatch.setattr(vns, "compare_inclinations", lambda *a, **kw: pytest.fail("R11 must not run in UI path"))
    monkeypatch.setattr(vns, "suggest_ridge_center", lambda *a, **kw: pytest.fail("R11 must not run in UI path"))

    base_grey = np.repeat([-500, 200, 400, 700, 900, 1000, 1300, 1600, 2000], [20, 10, 10, 25, 14, 6, 6, 5, 4])
    for gain, expected_bsr in ((0.47, (0, 0.0)), (1.0, (400, 37.5)), (2.6, (1000, 37.5))):
        vol_arr = np.resize(base_grey * gain, pi.volume.data.shape)
        assert _bsr_hist_and_shell_cost(vol_arr.ravel()[:100]) == expected_bsr
        res = planning.plan_default(replace(pi, volume=replace(pi.volume, data=vol_arr)), planned_size=(3.0, 10.0))
        assert res.refined == ref.refined
        assert res.candidates == tuple(seed) + ref.refined
        assert res.provenance["refine"]["density_penalty_applied"] is False
        assert res.provenance["r11_comparison"] == {"ui_method": "bsr_vns", "applied": False, "status": "skipped"}


def test_audit_r15_composite_score_and_density_penalty_cannot_bypass_k15(env, monkeypatch):
    pi = env["inp"]
    presets = planning.load_planning_presets()
    cfg = planning.build_refine_config(presets, "mandible")
    seed = select_seed_candidates(env["cands"], cfg, 1)

    with pytest.raises(RefineError):
        SlackTerm("voxel_penalty", 0.0)

    # Even if an optimizer swaps in a violating candidate with huge composite score, refine_candidates rejects it
    bad_cand = replace(
        seed[0],
        id="evil",
        metrics={**seed[0].metrics, "collision_canal": True, "density_penalty": -1e9},
    )
    res = refine_candidates(
        pi,
        seed,
        cfg,
        optimizer=lambda *a, **kw: {
            "payload": bad_cand, "value": 1e9, "q": (0.0,) * 5, "evaluations": 1, "termination": "evil",
        },
    )
    assert res.refined == ()
    assert res.reports[0].status == "optimizer_rejected"
    assert not improves_seed(bad_cand.metrics, seed[0].metrics, cfg)

    # plan_default also re-checks improves_seed independently
    from ivn.plan_refine import RefineResult, SeedReport

    monkeypatch.setattr(
        planning,
        "refine_candidates_vns",
        lambda *a, **kw: RefineResult(
            (bad_cand,),
            (SeedReport(seed[0].id, "improved", 0.0, 1e9, None, None, 1, "evil", bad_cand.id),),
            {"objective": "maximin_slack", "density_penalty_applied": False},
        ),
    )
    out = planning.plan_default(pi, planned_size=(3.0, 10.0))
    assert out.refined == ()
    assert out.provenance["refine"]["guard_rejected"] == 1
    assert out.provenance["refine"]["reports"][0]["retained"] is False


class _Signal:
    def __init__(self) -> None:
        self._cbs = []

    def connect(self, cb) -> None:
        self._cbs.append(cb)

    def emit(self, *args) -> None:
        for cb in list(self._cbs):
            cb(*args)


class _Widget:
    def __init__(self, text: str = "") -> None:
        self.text = text
        self.enabled = True
        self.visible = False
        self.clicked = _Signal()
        self.timeout = _Signal()
        self.toggled = _Signal()
        self.valueChanged = _Signal()
        self.currentIndexChanged = _Signal()
        self.value = 0.0
        self.checked = True
        self.currentData = ""
        self.plainText = ""
        self._items = []

    def setText(self, text: str) -> None:
        self.text = text

    def setPlainText(self, text: str) -> None:
        self.plainText = text

    def setEnabled(self, flag: bool) -> None:
        self.enabled = bool(flag)

    def setVisible(self, flag: bool) -> None:
        self.visible = bool(flag)

    def hide(self) -> None:
        self.visible = False

    def setWordWrap(self, _w: bool) -> None:
        pass

    def setTextFormat(self, _f) -> None:
        pass

    def setStyleSheet(self, _s: str) -> None:
        pass

    def setInterval(self, _ms: int) -> None:
        pass

    def start(self, *_a) -> None:
        pass

    def stop(self) -> None:
        pass

    def setSingleShot(self, _s: bool) -> None:
        pass

    def setRange(self, *_a) -> None:
        pass

    def setDecimals(self, *_a) -> None:
        pass

    def setSingleStep(self, *_a) -> None:
        pass

    def setSuffix(self, *_a) -> None:
        pass

    def setMaximumWidth(self, *_a) -> None:
        pass

    def setKeyboardTracking(self, *_a) -> None:
        pass

    def setMinimumHeight(self, *_a) -> None:
        pass

    def setMaximumHeight(self, *_a) -> None:
        pass

    def setReadOnly(self, *_a) -> None:
        pass

    def setChecked(self, c: bool) -> None:
        self.checked = bool(c)

    def setValue(self, v: float) -> None:
        self.value = float(v)

    def setSizeAdjustPolicy(self, *_a) -> None:
        pass

    def setMinimumContentsLength(self, *_a) -> None:
        pass

    def clear(self) -> None:
        self._items.clear()

    def addItem(self, label: str, data=None) -> None:
        self._items.append((label, data))

    def setCurrentIndex(self, idx: int) -> None:
        if 0 <= idx < len(self._items):
            self.currentData = self._items[idx][1]


class _FakeQt:
    class Qt:
        PlainText = 0

    class QComboBox(_Widget):
        AdjustToMinimumContentsLengthWithIcon = 0

        def findData(self, val) -> int:
            for idx, (_lbl, data) in enumerate(self._items):
                if data == val:
                    return idx
            return -1

    QGroupBox = _Widget
    QLabel = _Widget
    QPushButton = _Widget
    QCheckBox = _Widget
    QDoubleSpinBox = _Widget
    QPlainTextEdit = _Widget
    QTimer = _Widget

    class _Layout:
        def __init__(self, *_a) -> None:
            pass

        def addWidget(self, *_a) -> None:
            pass

        def addLayout(self, *_a) -> None:
            pass

        def setColumnStretch(self, *_a) -> None:
            pass

    QVBoxLayout = _Layout
    QHBoxLayout = _Layout
    QGridLayout = _Layout


def test_audit_r15_ui_panel_drag_cancel_mid_vns_clears_stale_and_preserves_l8(env, monkeypatch):
    pi = env["inp"]
    bundle = SimpleNamespace(
        case_key="real_lower",
        is_real=True,
        case_id="SYNTHETIC-UI-MIDVNS",
        site_fdi=None,
        pathway="mandible",
        volume_data=pi.volume.data,
        volume_affine_lps=pi.volume.affine,
        masks={"mandible": env["bone"].data, "mandibular_canal": env["canal"].data},
    )
    monkeypatch.setattr(reg_step, "teeth_target_from_bundle", lambda *_: (np.zeros((1, 3)), None, {}))
    monkeypatch.setattr(ui_edit, "qt", _FakeQt)
    monkeypatch.setattr(ui_edit, "_HAS_QT", True)

    session = ShellSession(workflow_mode="demo")
    session.load_demo_bundle(bundle)
    session.select_step(7)
    panel = ui_edit.ImplantEditPanel(session, lambda: "", lambda: None)
    panel.refresh()
    editor = panel.editor
    assert editor is not None and editor.preview_only
    pose0 = edit.EditPose(pi.prosthetic.ideal_platform_lps, pi.prosthetic.ideal_axis_lps, 3.0, 10.0)
    editor.restore_pose(pose0)
    panel.refresh()
    assert panel.autoplan_btn.visible and panel.autoplan_btn.enabled

    graph = session.gate.graph
    snap0 = ({k: (a.state, a.version) for k, a in graph.a.items()}, len(graph.log))

    entered = Event()
    release = Event()

    def slow_prepare(sess, ed, *, cancelled=None):
        def _job():
            entered.set()
            release.wait(timeout=5.0)
            if cancelled is not None and cancelled.is_set():
                raise CancelledError()
            return {
                "status": "ESTIMATED",
                "safety": "UNKNOWN",
                "suggestion": {
                    "platform_lps": (pose0.platform_lps[0] + 0.5, pose0.platform_lps[1], pose0.platform_lps[2]),
                    "axis_lps": pose0.axis_lps,
                },
            }

        return _job

    monkeypatch.setattr(ui_edit, "prepare_autoplan", slow_prepare)

    # 1. Start VNS preview, wait until worker is mid-flight, then drag pose (set_platform triggers _on_editor_change)
    panel._on_autoplan()
    assert entered.wait(timeout=2.0)
    assert not panel.autoplan_btn.enabled
    assert "UNKNOWN" in panel.autoplan_label.text
    moved = pose0.replaced(platform_lps=(pose0.platform_lps[0] + 1.0, pose0.platform_lps[1], pose0.platform_lps[2]))
    editor.set_platform(moved.platform_lps)
    assert panel._autoplan_cancel.is_set()
    assert panel.autoplan_label.text == ""
    assert panel._autoplan_key is None

    # Release worker and trigger timer callback before debounce flushes -> stale result must stay cleared
    release.set()
    while not panel._autoplan_future.done():
        pass
    panel._finish_autoplan()
    assert panel.autoplan_label.text == ""
    editor.flush()
    panel.refresh()
    assert panel.autoplan_btn.enabled
    assert panel.autoplan_label.text == ""
    assert editor.current_pose == moved
    assert session.real_seed is None
    assert ({k: (a.state, a.version) for k, a in graph.a.items()}, len(graph.log)) == snap0

    # 2. Even if worker finished BEFORE observing cancel flag and returned a suggestion,
    # and debounce flushed BEFORE _finish_autoplan(), dragging mid-flight still discards it.
    entered.clear()
    release.clear()

    def ignore_cancel_prepare(sess, ed, *, cancelled=None):
        def _job():
            entered.set()
            release.wait(timeout=5.0)
            return {
                "status": "ESTIMATED",
                "safety": "UNKNOWN",
                "suggestion": {"platform_lps": pose0.platform_lps, "axis_lps": pose0.axis_lps},
            }

        return _job

    monkeypatch.setattr(ui_edit, "prepare_autoplan", ignore_cancel_prepare)
    panel._on_autoplan()
    assert entered.wait(timeout=2.0)
    editor.set_platform(pose0.platform_lps)
    editor.flush()
    release.set()
    while not panel._autoplan_future.done():
        pass
    panel._finish_autoplan()
    assert panel.autoplan_label.text == ""
    assert panel.autoplan_btn.enabled
    assert editor.current_pose == pose0

    # 3. Normal completion shows ESTIMATED + UNKNOWN in autoplan_label only; never alters pose, L8 or ReviewGraph
    entered.clear()
    release.set()
    panel._on_autoplan()
    while not panel._autoplan_future.done():
        pass
    panel._finish_autoplan()
    assert "ESTIMATED" in panel.autoplan_label.text and "UNKNOWN" in panel.autoplan_label.text
    assert editor.current_pose == pose0
    assert editor.last_report.verdict == edit.UNKNOWN
    assert session.real_seed is None
    assert ({k: (a.state, a.version) for k, a in graph.a.items()}, len(graph.log)) == snap0

    # Switching away from step 7 hides & clears the preview
    session.select_step(6)
    panel.refresh()
    assert not panel.autoplan_btn.visible and not panel.autoplan_label.visible
    assert panel.autoplan_label.text == ""


def test_audit_r15_v202_and_g1_g3_invariants_intact():
    # Confirm V2-02 signed distance tangency and G1-G3/ReviewGraph contract are unaltered
    from tests.test_crown_eval import box

    a_v, a_f = box((-2.0, -2.0, -1.0), (2.0, 2.0, 0.0))
    b_v, b_f = box((-1.0, -1.0, 0.0), (1.0, 1.0, 2.0))
    contact = signed_distance_mesh_to_mesh(a_v, a_f, b_v, b_f, contact_tolerance_mm=0.05)
    assert contact.min_signed_distance_mm == pytest.approx(0.0, abs=1e-9)
    assert not contact.penetrating and contact.max_penetration_mm == 0.0

    g = ReviewGraph()
    g.add(Artifact("plan", "implant_plan"))
    assert not g.can_render("plan")
    with pytest.raises(ReviewError):
        g.transition("plan", "approved", by="ai")
