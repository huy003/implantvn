"""S3-PERF-2b (Opus Cluster E P2-1): Wire ``DraftTiBasePrism`` provenance on Step 6.

Verifies:
1. ``draft_tibase_inputs()`` mints weakref-backed ``DraftTiBasePrism`` provenance ONLY for its
   own 100-gon ``cylinder_mesh`` buffers, keeping a plain ``((cv, cf), (tv, tf))`` 2-tuple contract.
2. ``compute_crown_tibase()`` and ``ProstheticStepPresenter.build_crown_tibase()`` thread that
   token into ``build_crown_on_tibase(..., _analytic_tibase=...)`` so production Step 6
   (both ``_compute_tibase_job`` async worker and ``_on_tibase`` sync path) activates
   ``"analytic_prism"`` in ``verification["sdf_backend"]``.
3. Exact SDF parity (``max|Δφ| <= 1e-6 mm`` inside band) vs exact mesh SDF on aligned and
   tilted manual-axis frames, plus end-to-end result parity (volume, wall, screw channel).
4. Untrusted, clinician-imported, mixed-mode, fresh identical ``cylinder_mesh``, copied, sliced,
   in-place 1-ULP mutated, face-swapped, subclassed, cross-frame (``SLICER_RAS``), or explicitly
   forged-token inputs NEVER take ``analytic_prism`` and fall back cleanly to exact mesh SDF.
5. Weakref eviction (zero memory leak), thread safety, and Python 3.9 AST hygiene.
"""
from __future__ import annotations

import ast
from concurrent.futures import ThreadPoolExecutor
import gc
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
_EXT_DIR = _REPO_ROOT / "slicer" / "ImplantVN"
for _p in (str(_EXT_DIR), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ImplantVNLib.logic import prosthetic_step as ps  # noqa: E402
from ImplantVNLib.logic.implant_edit import EditPose  # noqa: E402
from ImplantVNLib.ui import prosthetic_panel as panel_mod  # noqa: E402
from ivn.crown_tibase import (  # noqa: E402
    DraftTiBasePrism,
    _chimney_field,
    _rotation,
    _verify_draft_tibase_prism,
    build_crown_on_tibase,
    cylinder_mesh,
)
from ivn.mesh_offset import vtk_available  # noqa: E402
from tests.crown_tibase_meshes import uv_sphere  # noqa: E402


def _draft_pose_and_ios(
    *,
    platform=(10.0, 20.0, 30.0),
    axis=(0.0, 0.0, -1.0),
    diameter=4.0,
    height=6.0,
):
    ax = np.asarray(axis, dtype=np.float64)
    ax = ax / np.linalg.norm(ax)
    origin = np.asarray(platform, dtype=np.float64)
    helper = np.array([1.0, 0.0, 0.0]) if abs(ax[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = np.cross(helper, ax)
    u /= np.linalg.norm(u)
    v = np.cross(ax, u)
    ios = np.vstack([
        origin - ax * height,
        origin - ax * (height - 2.0) + u * 1.0 + v * 2.0,
        origin - ax * (height + 9.0) + u * 20.0 + v * 20.0,
    ])
    pose = EditPose(tuple(origin.tolist()), tuple(ax.tolist()), float(diameter), 10.0)
    return pose, ios, origin, ax


def _make_stub_panel(monkeypatch, *, crown_node=None, tibase_node=None, axis_node=None, demo_mode=True):
    scene = Mock()
    pose, ios_v, origin, ax = _draft_pose_and_ios(height=5.0)
    ios_node = SimpleNamespace(
        GetID=lambda: "ios-1",
        GetScene=lambda: scene,
        GetParentTransformNode=lambda: object(),
        GetPolyData=lambda: None,
        GetMTime=lambda: 1,
        TransformModifiedEvent=1,
        MeshModifiedEvent=2,
        AddObserver=lambda *_a: 1,
        RemoveObserver=lambda *_a: None,
    )
    monkeypatch.setattr(panel_mod, "registered_ios_key", lambda _m: 1)
    session = SimpleNamespace(
        demo_bundle=SimpleNamespace(pathway="mandible"),
        demo_mode=demo_mode,
        current_step=6,
        current_real_pose=lambda: pose,
        real_fdi_confirmed=46,
        is_real_case=lambda: True,
        gate=None,
    )
    pan = panel_mod.ProstheticPanel(
        session,
        lambda: "SYNTHETIC-REVIEWER",
        lambda: None,
        lambda: ios_node,
    )
    ios_f = np.array([[0, 1, 2]], dtype=np.int64)
    cv_custom, cf_custom = uv_sphere(4.5, tuple((origin - ax * 2.5).tolist()), 16, 16)
    # Identical 100-gon cylinder NOT minted by draft_tibase_inputs (must never get token!).
    tv_custom, tf_custom = cylinder_mesh(
        float(pose.diameter_mm / 2.0),
        2.5,
        tuple((origin - ax * 1.25).tolist()),
        tuple((-ax).tolist()),
        sides=100,
    )
    meshes = {
        "ios-1": (ios_v, ios_f),
        "crown-custom": (cv_custom, cf_custom),
        "tibase-custom": (tv_custom, tf_custom),
    }
    pan.combos = {
        "Mesh trụ mài (model)": SimpleNamespace(currentNode=lambda: None),
        "Điểm margin (markups, theo thứ tự quanh vòng)": SimpleNamespace(currentNode=lambda: None),
        "Trục (đường 2 điểm: gốc → hướng +)": SimpleNamespace(currentNode=lambda: axis_node),
        "Mão ngoài (model kín)": SimpleNamespace(currentNode=lambda: crown_node),
        "Ti-base (model kín)": SimpleNamespace(currentNode=lambda: tibase_node),
    }
    pan.cement_spin = SimpleNamespace(value=0.05)
    pan.min_thk_spin = SimpleNamespace(value=0.5)
    pan.channel_check = SimpleNamespace(isChecked=lambda: True)
    pan.channel_d_spin = SimpleNamespace(value=2.0)
    pan.emergence_check = SimpleNamespace(isChecked=lambda: False)
    pan.reach_combo = SimpleNamespace(currentData="tibase_top")
    pan.backend_combo = SimpleNamespace(currentData="sdf")
    pan.status_label = SimpleNamespace(setText=lambda _t: None, setStyleSheet=lambda _s: None, text="")
    pan.custom_abutment_qc_label = SimpleNamespace(setText=lambda _t: None, clear=lambda: None, text="")
    pan.report_text = SimpleNamespace(setPlainText=lambda _t: None, text="")

    from ImplantVNLib.logic import guide_export_step

    monkeypatch.setattr(guide_export_step, "mesh_from_model_node", lambda n: meshes[n.GetID()])
    monkeypatch.setattr(panel_mod, "extract_mesh_from_model_node", lambda n: meshes[n.GetID()])
    monkeypatch.setattr(
        panel_mod,
        "extract_points_from_markups",
        lambda _n, min_points=1: np.vstack([origin, origin - ax * 4.0]),
    )
    monkeypatch.setattr(
        panel_mod,
        "publish_mesh",
        lambda *_a, **_k: SimpleNamespace(
            SetAttribute=lambda *_args: None,
            SetSaveWithScene=lambda _f: None,
            GetScene=lambda: None,
        ),
    )
    return pan, pose, ios_v, (cv_custom, cf_custom), (tv_custom, tf_custom)


def _node(node_id: str):
    return SimpleNamespace(
        GetID=lambda: node_id,
        GetScene=lambda: object(),
        GetParentTransformNode=lambda: None,
        GetPolyData=lambda: None,
        GetMTime=lambda: 1,
    )


def _chimney_parity_check(tv, tf, abut_axis, origin, *, spacing=0.2, band=1.0):
    tok = ps._lookup_draft_tibase_prism(tv, tf)
    assert type(tok) is DraftTiBasePrism
    ax = np.asarray(abut_axis, dtype=np.float64)
    ax /= np.linalg.norm(ax)
    o = np.asarray(origin, dtype=np.float64)
    R = _rotation(ax)
    prism = _verify_draft_tibase_prism(tok, np.asarray(tv, dtype=np.float64), np.asarray(tf, dtype=np.int64), o, R)
    assert prism is not None
    tv_l = (np.asarray(tv, dtype=np.float64) - o) @ R
    h = float(tv_l[:, 2].max())
    z0 = h - 0.05
    ztop = h + 1.0
    grid_origin = tv_l.min(axis=0) - np.array([1.13, 1.17, 1.19])
    shape = (28, 28, 30)
    used_fast = []
    phi_fast = _chimney_field(
        tv_l, np.asarray(tf, dtype=np.int64), z0, ztop, grid_origin, spacing, shape, band,
        600_000_000, None, used_fast, verified_prism=prism,
    )
    used_ref = []
    phi_ref = _chimney_field(
        tv_l, np.asarray(tf, dtype=np.int64), z0, ztop, grid_origin, spacing, shape, band,
        600_000_000, "numpy", used_ref,
    )
    assert "analytic_prism" in used_fast
    assert set(used_ref) == {"numpy"}
    in_band = np.abs(phi_fast) < band - 1e-4
    assert in_band.any()
    max_abs_err = float(
        np.max(np.abs(np.abs(phi_fast[in_band].astype(np.float64)) - np.abs(phi_ref[in_band].astype(np.float64))))
    )
    assert max_abs_err <= 1e-6, f"max|Δ|φ||={max_abs_err}"
    far = in_band & (np.abs(phi_fast) >= 0.25 * spacing)
    assert far.any()
    assert np.array_equal(phi_fast[far] < 0.0, phi_ref[far] < 0.0)
    max_signed_err = float(np.max(np.abs(phi_fast[far].astype(np.float64) - phi_ref[far].astype(np.float64))))
    assert max_signed_err <= 1e-6, f"max|Δφ|={max_signed_err}"


def test_draft_tibase_wiring_contract_and_chimney_parity_se3():
    """Draft Ti-base preserves tuple contract, activates analytic_prism, and matches mesh SDF <= 1e-6 mm."""
    for axis, platform in (
        ((0.0, 0.0, -1.0), (10.0, 20.0, 30.0)),
        ((0.28, -0.36, 0.8899438), (-14.5, 22.0, -8.25)),
    ):
        pose, ios, origin, ax = _draft_pose_and_ios(platform=platform, axis=axis, diameter=4.0, height=6.0)
        out = ps.draft_tibase_inputs(ios, pose, site_fdi=46)
        assert type(out) is tuple and len(out) == 2
        crown, base = out
        assert type(crown) is tuple and len(crown) == 2
        assert type(base) is tuple and len(base) == 2
        cv, cf = crown
        tv, tf = base
        assert isinstance(tv, np.ndarray) and isinstance(tf, np.ndarray)
        assert tv.shape == (202, 3) and tf.shape == (400, 3)
        assert type(cv) is np.ndarray and type(cf) is np.ndarray
        assert ps._lookup_draft_tibase_prism(cv, cf) is None

        # Exact chimney SDF parity (aligned with abutment axis = -pose.axis_lps)
        _chimney_parity_check(tv, tf, -ax, origin)

    # Also test tilted manual axis (15 deg off draft prism axis -> prism's own frame)
    pose, ios, origin, ax = _draft_pose_and_ios(platform=(0.0, 0.0, 0.0), axis=(0.0, 0.0, -1.0), height=6.0)
    _, (tv_t, tf_t) = ps.draft_tibase_inputs(ios, pose, site_fdi=46)
    ang = np.radians(15.0)
    tilted_axis = np.array([np.sin(ang), 0.0, np.cos(ang)], dtype=np.float64)
    _chimney_parity_check(tv_t, tf_t, tilted_axis, origin)


def test_compute_and_presenter_end_to_end_analytic_prism_vs_mesh_sdf():
    """Production Step 6 compute_crown_tibase & presenter.build_crown_tibase use analytic_prism with exact parity."""
    pose, ios, origin, ax = _draft_pose_and_ios(platform=(10.0, 20.0, 30.0), axis=(0.0, 0.0, -1.0), height=6.0)
    (cv, cf), (tv, tf) = ps.draft_tibase_inputs(ios, pose, site_fdi=46)

    # Pure compute_crown_tibase (async worker entry point)
    r_fast, _ = ps.compute_crown_tibase(
        cv, cf, tv, tf,
        axis_lps=-ax, axis_origin_lps=origin,
        cement_spacer_mm=0.05, screw_channel_enabled=True, screw_channel_diameter_mm=2.0,
        chimney_reach="tibase_top",
    )
    expected_crown_backend = "numpy" if cf.shape[0] <= 1024 else ("vtk_band" if vtk_available() else "numpy")
    expected_backends = ",".join(sorted({"analytic_prism", expected_crown_backend}))
    assert "analytic_prism" in r_fast.verification["sdf_backend"].split(",")
    assert r_fast.verification["sdf_backend"] == expected_backends

    # Plain un-tokenized copies fall back to exact mesh SDF
    tv_plain = np.array(tv, dtype=np.float64, copy=True)
    tf_plain = np.array(tf, dtype=np.int64, copy=True)
    assert type(tv_plain) is np.ndarray and type(tf_plain) is np.ndarray
    r_ref, _ = ps.compute_crown_tibase(
        cv, cf, tv_plain, tf_plain,
        axis_lps=-ax, axis_origin_lps=origin,
        cement_spacer_mm=0.05, screw_channel_enabled=True, screw_channel_diameter_mm=2.0,
        chimney_reach="tibase_top",
    )
    assert "analytic_prism" not in r_ref.verification["sdf_backend"]
    assert r_fast.closed == r_ref.closed is True
    assert r_fast.n_components == r_ref.n_components == 1
    assert r_fast.euler == r_ref.euler
    assert r_fast.volume_mm3 == pytest.approx(r_ref.volume_mm3, rel=1e-4)
    assert r_fast.verification["min_wall_mm"] == pytest.approx(r_ref.verification["min_wall_mm"], abs=1e-4)
    assert r_fast.verification["screw_channel_through"] == r_ref.verification["screw_channel_through"] is True
    assert r_fast.verification["screw_channel_min_clearance_radius_mm"] == pytest.approx(
        r_ref.verification["screw_channel_min_clearance_radius_mm"], abs=1e-4
    )

    # Presenter.build_crown_tibase (sync path) also threads the token cleanly
    pres = ps.ProstheticStepPresenter()
    pres.set_axis(-ax, origin)
    r_pres = pres.build_crown_tibase(
        cv, cf, tv, tf,
        cement_spacer_mm=0.05, screw_channel_enabled=True, screw_channel_diameter_mm=2.0,
        chimney_reach="tibase_top",
    )
    assert r_pres.verification["sdf_backend"] == expected_backends
    np.testing.assert_array_equal(r_pres.vertices_lps, r_fast.vertices_lps)
    np.testing.assert_array_equal(r_pres.faces, r_fast.faces)


def test_panel_production_paths_auto_mixed_and_custom_tibase(monkeypatch):
    """Verify prosthetic_panel._compute_tibase_job and _on_tibase pass token ONLY for genuine draft Ti-base."""
    seen = []
    orig_build = ps.build_crown_on_tibase

    def _spy_build(*args, **kwargs):
        seen.append(kwargs.get("_analytic_tibase"))
        return SimpleNamespace(
            vertices_lps=np.zeros((4, 3), dtype=np.float64),
            faces=np.array([[0, 1, 2]], dtype=np.int64),
            volume_mm3=10.0,
            backend="sdf",
            iso_method="spy",
            warnings=(),
            timings_s={"total": 0.01},
            unresolved_l2=(),
            verification={"sdf_backend": "analytic_prism,numpy" if kwargs.get("_analytic_tibase") else "numpy"},
        )

    monkeypatch.setattr(ps, "build_crown_on_tibase", _spy_build)

    # 1. Async _compute_tibase_job in auto mode (cv=None, tv=None) -> MUST receive DraftTiBasePrism
    pan_auto, *_ = _make_stub_panel(monkeypatch, crown_node=None, tibase_node=None)
    job_auto = pan_auto._prep_tibase(for_async=True)
    worker_job_auto = {k: v for k, v in job_auto.items() if k not in ("presenter", "live_rg", "job_key", "gen")}
    out_auto = panel_mod._compute_tibase_job(worker_job_auto)
    assert type(seen[-1]) is DraftTiBasePrism
    assert "analytic_prism" in out_auto["res"].verification["sdf_backend"]

    # 2. Async _compute_tibase_job in mixed mode (cv=None, tv=custom_stl) -> draft_base discarded, MUST be None!
    pan_mixed, *_ = _make_stub_panel(monkeypatch, crown_node=None, tibase_node=_node("tibase-custom"))
    job_mixed = pan_mixed._prep_tibase(for_async=True)
    worker_job_mixed = {k: v for k, v in job_mixed.items() if k not in ("presenter", "live_rg", "job_key", "gen")}
    out_mixed = panel_mod._compute_tibase_job(worker_job_mixed)
    assert seen[-1] is None
    assert "analytic_prism" not in out_mixed["res"].verification["sdf_backend"]

    # 3. Async _compute_tibase_job with both clinician meshes -> MUST be None!
    pan_cust, *_ = _make_stub_panel(
        monkeypatch, crown_node=_node("crown-custom"), tibase_node=_node("tibase-custom"), axis_node=_node("axis-1")
    )
    job_cust = pan_cust._prep_tibase(for_async=True)
    worker_job_cust = {k: v for k, v in job_cust.items() if k not in ("presenter", "live_rg", "job_key", "gen")}
    out_cust = panel_mod._compute_tibase_job(worker_job_cust)
    assert seen[-1] is None
    assert "analytic_prism" not in out_cust["res"].verification["sdf_backend"]

    # 4. Sync _on_tibase in auto mode -> MUST receive DraftTiBasePrism
    pan_auto._on_tibase()
    assert type(seen[-1]) is DraftTiBasePrism
    assert "analytic_prism" in pan_auto.presenter.state.crown_tibase.verification["sdf_backend"]

    # Restore and verify one real un-mocked call through panel _compute_tibase_job (auto mode)
    monkeypatch.setattr(ps, "build_crown_on_tibase", orig_build)
    out_real = panel_mod._compute_tibase_job(worker_job_auto)
    assert out_real["res"].closed and out_real["res"].n_components == 1
    assert "analytic_prism" in out_real["res"].verification["sdf_backend"].split(",")
    assert out_real["res"].verification["screw_channel_through"] is True


def test_adversarial_untrusted_copied_mutated_and_forged_tibases_rejected(monkeypatch):
    """Any non-draft, copied, sliced, mutated, flat, wrong-frame, or forged-token Ti-base falls back to mesh SDF."""
    pose, ios, origin, ax = _draft_pose_and_ios(platform=(0.0, 0.0, 0.0), axis=(0.0, 0.0, -1.0), height=6.0)
    (cv, cf), (tv, tf) = ps.draft_tibase_inputs(ios, pose, site_fdi=46)
    tok = ps._lookup_draft_tibase_prism(tv, tf)
    assert type(tok) is DraftTiBasePrism

    # Fresh cylinder_mesh with IDENTICAL parameters (never geometric detection!)
    tv_fresh, tf_fresh = cylinder_mesh(tok.radius, tok.length, tok.center, tok.direction, sides=tok.sides)
    assert np.array_equal(tv_fresh, tv) and np.array_equal(tf_fresh, tf)
    assert ps._lookup_draft_tibase_prism(tv_fresh, tf_fresh) is None

    # Copies, slices, base views, swapped faces, subclasses
    assert ps._lookup_draft_tibase_prism(tv.copy(), tf) is None
    assert ps._lookup_draft_tibase_prism(np.array(tv, copy=True), tf) is None
    assert ps._lookup_draft_tibase_prism(tv.view(np.ndarray), tf) is None
    assert ps._lookup_draft_tibase_prism(tv[:], tf) is None
    assert ps._lookup_draft_tibase_prism(tv, tf.copy()) is None
    assert ps._lookup_draft_tibase_prism(tv, tf[:]) is None
    assert ps._lookup_draft_tibase_prism(tv, tf.view(np.ndarray)) is None

    class _SubV(ps._DraftTiBaseVertices):
        pass

    class _SubF(ps._DraftTiBaseFaces):
        pass

    assert ps._lookup_draft_tibase_prism(tv.view(_SubV), tf) is None
    assert ps._lookup_draft_tibase_prism(tv, tf.view(_SubF)) is None

    # Spy build_crown_on_tibase for fast verification of compute_crown_tibase forwarding rules
    forwarded = []
    orig_build = ps.build_crown_on_tibase

    def _spy_build(*args, **kwargs):
        forwarded.append(kwargs.get("_analytic_tibase"))
        return SimpleNamespace(
            vertices_lps=np.zeros((4, 3)), faces=np.array([[0, 1, 2]]), volume_mm3=1.0,
            backend="sdf", iso_method="spy", warnings=(), timings_s={"total": 0.0}, verification={},
        )

    monkeypatch.setattr(ps, "build_crown_on_tibase", _spy_build)
    kw = dict(axis_lps=-ax, axis_origin_lps=origin, cement_spacer_mm=0.05, screw_channel_enabled=False)

    # Fresh identical cylinder, plain copy, copied faces, SLICER_RAS frame -> NEVER forward token
    ps.compute_crown_tibase(cv, cf, tv_fresh, tf_fresh, **kw)
    ps.compute_crown_tibase(cv, cf, tv.copy(), tf, **kw)
    ps.compute_crown_tibase(cv, cf, tv, tf.copy(), **kw)
    ps.compute_crown_tibase(cv, cf, tv, tf, frame="SLICER_RAS", **kw)
    assert forwarded == [None, None, None, None]

    # Explicit forged token on genuine draft arrays MUST NOT be replaced by registry token
    class _ForgedPrism(DraftTiBasePrism):
        pass

    forged = _ForgedPrism(tok.radius, tok.length, tok.center, tok.direction, tok.sides)
    ps.compute_crown_tibase(cv, cf, tv, tf, _analytic_tibase=forged, **kw)
    assert forwarded[-1] is forged

    # Real build_crown_on_tibase rejects forged subclass, 1-ULP in-place mutation, face swap, and anti-rotation flat
    monkeypatch.setattr(ps, "build_crown_on_tibase", orig_build)
    r_forged = ps.compute_crown_tibase(cv, cf, tv, tf, _analytic_tibase=forged, **kw)[0]
    assert "analytic_prism" not in r_forged.verification["sdf_backend"]

    # In-place 1-ULP vertex edit on genuine draft array -> rejected by bit-identical check inside crown_tibase
    tv_mut_v, tf_mut_v = ps.draft_tibase_inputs(ios, pose, site_fdi=46)[1]
    tv_mut_v[0, 0] = np.nextafter(tv_mut_v[0, 0], np.inf)
    r_1ulp = ps.compute_crown_tibase(cv, cf, tv_mut_v, tf_mut_v, **kw)[0]
    assert "analytic_prism" not in r_1ulp.verification["sdf_backend"]

    # In-place face swap on genuine draft array -> rejected
    tv_mut_f, tf_mut_f = ps.draft_tibase_inputs(ios, pose, site_fdi=46)[1]
    tf_mut_f[0], tf_mut_f[1] = tf_mut_f[1].copy(), tf_mut_f[0].copy()
    r_swap = ps.compute_crown_tibase(cv, cf, tv_mut_f, tf_mut_f, **kw)[0]
    assert "analytic_prism" not in r_swap.verification["sdf_backend"]

    # Anti-rotation flat Ti-base STL -> never gets token, flat stays intact
    tv_flat = tv_fresh.copy()
    x_cut = tok.radius - 0.35
    mask = tv_flat[:, 0] > x_cut
    assert np.any(mask)
    tv_flat[mask, 0] = x_cut
    r_flat = ps.compute_crown_tibase(cv, cf, tv_flat, tf_fresh, **kw)[0]
    assert "analytic_prism" not in r_flat.verification["sdf_backend"]


def test_weakref_registry_eviction_and_thread_safety():
    """Discarded draft Ti-base arrays are evicted on GC; concurrent workers never cross-contaminate tokens."""
    gc.collect()
    base_size = len(ps._DRAFT_TIBASE_REGISTRY)

    def _mint_and_verify(idx: int):
        pose, ios, _, _ = _draft_pose_and_ios(
            platform=(float(idx), -float(idx), 5.0),
            diameter=3.5 + 0.1 * (idx % 5),
            height=5.0 + 0.2 * (idx % 4),
        )
        _, (tv, tf) = ps.draft_tibase_inputs(ios, pose, site_fdi=46)
        tok = ps._lookup_draft_tibase_prism(tv, tf)
        assert type(tok) is DraftTiBasePrism
        assert tok.radius == pytest.approx(pose.diameter_mm / 2.0)
        assert ps._lookup_draft_tibase_prism(tv.copy(), tf) is None
        return True

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(_mint_and_verify, range(24)))
    assert all(results)
    gc.collect()
    assert len(ps._DRAFT_TIBASE_REGISTRY) == base_size


def test_py39_ast_and_zero_bare_except():
    """Both touched files parse cleanly under Python 3.9 AST with zero bare except: pass."""
    for rel in (
        "slicer/ImplantVN/ImplantVNLib/logic/prosthetic_step.py",
        "tests/test_s3_perf_2b_tibase_prism_wiring.py",
    ):
        path = _REPO_ROOT / rel
        src = path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=rel, feature_version=(3, 9))
        for node in ast.walk(tree):
            if isinstance(node, ast.ExceptHandler):
                assert node.type is not None, f"bare except in {rel}:{node.lineno}"
                if len(node.body) == 1 and isinstance(node.body[0], ast.Pass):
                    raise AssertionError(f"except: pass in {rel}:{node.lineno}")
