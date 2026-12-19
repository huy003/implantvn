"""V2-37 local checks, PythonSlicer backend or headless Slicer 5.8.1 Qt/MRML."""
from __future__ import annotations

import copy
import os
from pathlib import Path
import sys
import traceback

import numpy as np


def _check_model(key, result):
    from ivn.mesh_ops import mesh_topology_report
    from ivn.mesh_selfint import self_intersections

    assert result.status == "ESTIMATED" and result.requires_doctor_confirmation
    t = mesh_topology_report(result.vertices_lps, result.faces)
    assert t.is_closed_manifold and t.n_components == 1 and t.euler_characteristic == 2
    assert t.surface_area > 0 and t.signed_volume > 0
    assert self_intersections(result.vertices_lps, result.faces, check_patch=True)[0] == result.self_intersections == 0
    assert 0 < result.min_wall_mm <= result.wall_mm + result.spacing_mm
    print(f"[V2-37] {key} F={t.n_faces} Euler={t.euler_characteristic} components={t.n_components} "
          f"hits={result.self_intersections} area={t.surface_area:.2f} volume={t.signed_volume:.2f} "
          f"sampled_min={result.min_wall_mm:.3f} removed={result.removed_scan_faces}", flush=True)


def _check_collision(result):
    qc = result.qc_reports["collision"]
    assert qc["status"] == "ESTIMATED" and qc["modes"]
    assert qc["max_margin_displacement_mm"] == 0.
    for contact in (result.occlusal_contact, result.mesial_contact, result.distal_contact):
        assert contact is not None and not contact.penetrating


def _backend():
    from types import SimpleNamespace
    from ImplantVNLib.logic.prosthetic_step import draft_print_model, solve_draft_crown
    from ImplantVNLib.logic.reg_step import auto_mesh_index

    for key in ("real_lower", "real_upper"):
        import json

        path = Path(os.environ["IMPLANTVN_DEMO_BUNDLE_DIR"]) / key
        meta = json.loads((path / "meta.json").read_text(encoding="utf-8"))
        bundle = SimpleNamespace(pathway=meta["pathway"],
                                 meshes=[SimpleNamespace(name=n) for n in meta["mesh_names"]])
        index = auto_mesh_index(bundle)
        assert index >= 0
        with np.load(path / "arrays.npz", allow_pickle=False) as arrays:
            v, f = arrays[f"mesh{index}_vertices"], arrays[f"mesh{index}_faces"]
        _check_model(key, draft_print_model(v, f, 1.5))
        # Geometry probes only. The Qt branch supplies the registered pose.
        pose = SimpleNamespace(platform_lps=v[0], axis_lps=(0., 0., -1.))
        for shape in ("square", "oval", "triangle"):
            result = solve_draft_crown(
                pose, v, site_fdi=46 if bundle.pathway == "mandible" else 16, shape=shape,
                md_mm=10., bl_mm=9., height_mm=8., min_wall_mm=0.5, opposing_gap_mm=-0.02)
            _check_collision(result)
        print(f"[V2-37] PythonSlicer {key} PASS", flush=True)


def _case(shell, key, _folder, _manager):
    import slicer
    from ImplantVNLib.logic.guide_export_step import mesh_from_model_node
    from slicer_l5_widgets_check import _click, _register, _step
    from slicer_e2e_real_chain import _drag_pose, _wait_until

    panel = shell.prosthetic_panel
    assert not panel._draft_nodes and panel._print_future is None
    model = _register(shell, key)
    _step(shell, 7)
    _drag_pose(shell, model)
    _step(shell, 6)
    if key == "real_lower":
        assert panel.draft_box.collapsed
    panel.draft_box.collapsed = False
    graph = shell.session.gate.graph
    snapshot = copy.deepcopy((graph.a, graph.log))
    panel.wall_spin.value = 0.
    _click(panel.print_btn)
    assert panel._print_future is None and panel.last_print is None
    panel.wall_spin.value = 1.5
    _click(panel.print_btn)
    assert panel._print_future is not None, ascii(str(panel.status_label.text))
    panel.bl_spin.value = 9.
    for index in range(3):
        panel.shape_combo.currentIndex = index
        _click(panel.collision_btn)
        if hasattr(panel, "wait_collision"):
            panel.wait_collision()
        assert panel.last_collision is not None, ascii(str(panel.status_label.text))
        _check_collision(panel.last_collision)
        assert not panel._draft_nodes["CrownContact"].GetSaveWithScene()
    panel.gap_spin.value = .02
    panel.proximal_spin.value = -.04
    _click(panel.collision_btn)
    if hasattr(panel, "wait_collision"):
        panel.wait_collision()
    assert panel.last_collision is not None, ascii(str(panel.status_label.text))
    _check_collision(panel.last_collision)
    assert 2 in panel.last_collision.qc_reports["collision"]["modes"]
    panel.gap_spin.value = -.02
    panel.proximal_spin.value = .25
    _click(panel.collision_btn)
    if hasattr(panel, "wait_collision"):
        panel.wait_collision()
    assert 0 in panel.last_collision.qc_reports["collision"]["modes"]
    _wait_until(lambda: panel._print_future is None, "print QC")
    assert panel.last_print is not None, ascii(str(panel.status_label.text))
    _check_model(key, panel.last_print)
    published = mesh_from_model_node(panel._draft_nodes["PrintModel"])
    np.testing.assert_array_equal(published[0], panel.last_print.vertices_lps)
    np.testing.assert_array_equal(published[1], panel.last_print.faces)
    assert "Euler 2" in str(panel.print_label.text)
    nodes = list(panel._draft_nodes.values())
    assert len(nodes) == 2 and all(not n.GetSaveWithScene() for n in nodes)
    assert (graph.a, graph.log) == snapshot
    if key == "real_lower":
        _step(shell, 7)
        assert not panel._draft_nodes and all(n.GetScene() is None for n in nodes)
        _step(shell, 6)
        _click(panel.collision_btn)
        if hasattr(panel, "wait_collision"):
            panel.wait_collision()
        assert panel.last_collision is not None
    else:
        slicer.mrmlScene.Clear(0)
        slicer.app.processEvents()
        assert not panel._draft_nodes and all(n.GetScene() is None for n in nodes)
    print(f"[V2-37] Slicer {key} 3 templates, collisions, MRML, ReviewGraph PASS", flush=True)


if __name__ == "__main__":
    import slicer

    gui = hasattr(slicer, "mrmlScene")
    try:
        repo = (Path(slicer.modules.implantvn.path).resolve().parents[2] if gui else Path(__file__).resolve().parents[1])
        sys.path[:0] = [str(repo / "scripts"), str(repo / "slicer" / "ImplantVN"), str(repo)]
        import ivn

        print(f"[V2-37] {ivn.__file__}", flush=True)
        assert Path(ivn.__file__).resolve().parent.parent == repo
        if gui:
            from slicer_e2e_real_chain import run_cases

            run_cases(_case, "V2-37")
        else:
            _backend()
    except Exception:
        if not gui:
            raise
        traceback.print_exc()
        slicer.util.exit(1)
    else:
        if gui:
            slicer.util.exit(0)
