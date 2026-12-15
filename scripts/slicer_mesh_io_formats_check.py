"""V2-46 (BSP-M8-01): Verification of STL/PLY/OBJ Mesh IO & QC in PythonSlicer and Slicer 5.8.1.

Runs on BOTH ``real_lower`` and ``real_upper`` from ``IMPLANTVN_DEMO_BUNDLE_DIR``:
- PythonSlicer mode: exercises ``MeshIOPanel`` / ``MeshIOStep`` directly on real IOS meshes
  + watertight closed mesh + fail-closed adversarial checks + ``ReviewGraph`` immutability.
- Slicer 5.8.1 Qt/MRML mode (``--no-splash --no-main-window --additional-module-paths slicer/ImplantVN``):
  exercises the real Qt ``MeshIOPanel`` widget, MRML ``vtkMRMLModelNode`` (float64 RAS <-> LPS),
  rigid parent transform roundtrip, QC table population, fail-closed blocking, and ``ReviewGraph``
  immutability on both ``real_lower`` and ``real_upper``.
"""
from __future__ import annotations

import copy
import os
import sys
import tempfile
import traceback
from pathlib import Path

import numpy as np


def _watertight_probe_mesh(center_lps: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Closed 40x30x20 mm box centered at *center_lps* (Euler=2, area=5200 mm2, vol=24000 mm3)."""
    c = np.asarray(center_lps, dtype=np.float64)
    dx, dy, dz = 20.0, 15.0, 10.0
    v = np.array(
        [
            [-dx, -dy, -dz],
            [dx, -dy, -dz],
            [dx, dy, -dz],
            [-dx, dy, -dz],
            [-dx, -dy, dz],
            [dx, -dy, dz],
            [dx, dy, dz],
            [-dx, dy, dz],
        ],
        dtype=np.float64,
    ) + c
    f = np.array(
        [
            [0, 3, 2], [0, 2, 1],
            [4, 5, 6], [4, 6, 7],
            [0, 1, 5], [0, 5, 4],
            [2, 3, 7], [2, 7, 6],
            [0, 4, 7], [0, 7, 3],
            [1, 2, 6], [1, 6, 5],
        ],
        dtype=np.int64,
    )
    return v, f


def _check_fail_closed_panel(panel, work_dir: Path, sample_v: np.ndarray, sample_f: np.ndarray) -> None:
    from ImplantVNLib.ui.mesh_io_panel import MeshIOPanel

    assert isinstance(panel, MeshIOPanel)
    prev_strict = panel.strict_mode
    panel.strict_mode = True

    bad_ext = work_dir / "unsupported.off"
    bad_ext.write_text("OFF\n0 0 0\n", encoding="utf-8")
    assert panel.on_import_clicked(bad_ext) is None and panel.last_error is not None
    assert panel.on_export_clicked(work_dir / "bad.vtk", vertices_lps=sample_v, faces=sample_f) is None
    assert panel.last_error is not None

    empty_ply = work_dir / "empty.ply"
    empty_ply.write_bytes(b"")
    assert panel.on_import_clicked(empty_ply) is None and panel.last_error is not None

    # Single degenerate face blocked in strict mode
    deg_v = np.array([[0.0, 0.0, 0.0], [20.0, 0.0, 0.0], [0.0, 20.0, 0.0], [10.0, 0.0, 0.0]], dtype=np.float64)
    deg_f = np.array([[0, 1, 2], [0, 1, 3]], dtype=np.int64)
    assert panel.on_export_clicked(work_dir / "deg.ply", vertices_lps=deg_v, faces=deg_f) is None
    assert panel.last_error is not None and not (work_dir / "deg.ply").exists()

    # All-degenerate mesh blocked even when strict_mode=False
    panel.strict_mode = False
    all_deg_f = np.array([[0, 1, 3]], dtype=np.int64)
    assert panel.on_export_clicked(work_dir / "all_deg.obj", vertices_lps=deg_v, faces=all_deg_f) is None
    assert panel.last_error is not None and not (work_dir / "all_deg.obj").exists()

    # Non-finite coordinates blocked
    nan_v = deg_v.copy()
    nan_v[0, 0] = np.nan
    assert panel.on_export_clicked(work_dir / "nan.stl", vertices_lps=nan_v, faces=np.array([[0, 1, 2]])) is None
    assert panel.last_error is not None

    panel.strict_mode = prev_strict


def _run_pythonslicer_backend() -> None:
    from ImplantVNLib.logic.mesh_io_step import RESEARCH_LABEL, SUPPORTED_FORMATS
    from ImplantVNLib.logic.real_sample import load_real_bundle, real_bundle_dir
    from ImplantVNLib.logic.reg_step import auto_mesh_index
    from ImplantVNLib.logic.shell_logic import ShellSession
    from ImplantVNLib.ui.mesh_io_panel import MeshIOPanel
    from ivn.mesh_qc import check_mesh

    with tempfile.TemporaryDirectory(prefix="ivn-v246-py-") as tmp:
        work = Path(tmp)
        for key in ("real_lower", "real_upper"):
            bundle = load_real_bundle(real_bundle_dir(key))
            idx = auto_mesh_index(bundle)
            mesh = bundle.meshes[idx]
            v_raw = np.asarray(mesh.vertices_lps, dtype=np.float64)
            f_raw = np.asarray(mesh.faces, dtype=np.int64)
            raw_base = check_mesh(v_raw, f_raw)

            session = ShellSession(case_id=bundle.case_id, pathway=bundle.pathway, workflow_mode="audit")
            session.demo_bundle = bundle
            graph = session.gate.graph
            before_graph = copy.deepcopy(vars(graph))

            panel = MeshIOPanel(session=session)
            assert panel.strict_mode is True

            # Strict mode MUST fail closed if the real raw IOS scan contains degenerate faces (real_lower has 4).
            if raw_base["degenerate_faces"] > 0:
                blocked = panel.on_export_clicked(
                    work / f"{key}_raw_strict.ply",
                    vertices_lps=v_raw,
                    faces=f_raw,
                    source_name=mesh.name,
                )
                assert blocked is None and panel.last_error is not None
                panel.strict_mode = False

            # Full 3-format roundtrip on the real IOS mesh (with self-intersections verified on initial inspect & STL).
            panel.check_self_intersections = True
            inspected = panel.on_inspect_clicked() if idx == 0 else panel.step.inspect_mesh(
                v_raw, f_raw, source_name=mesh.name, strict=panel.strict_mode, check_self_intersections=True
            )
            assert inspected is not None
            si_raw = inspected.qc["self_intersections"]
            assert isinstance(si_raw, int)

            per_fmt = {}
            for ext in SUPPORTED_FORMATS:
                out_path = work / f"{key}_ios{ext}"
                panel.check_self_intersections = (ext == ".stl")
                exp = panel.on_export_clicked(out_path, vertices_lps=v_raw, faces=f_raw, source_name=mesh.name)
                assert exp is not None and exp.equivalence.passed, f"{key} {ext}: {panel.last_error}"
                assert exp.research_label == RESEARCH_LABEL and exp.requires_doctor_confirmation is True
                panel.check_self_intersections = False
                imp = panel.on_import_clicked(out_path)
                assert imp is not None and imp.qc["n_faces"] == len(f_raw)
                assert imp.qc["euler_characteristic"] == inspected.qc["euler_characteristic"]
                if ext in (".ply", ".obj"):
                    np.testing.assert_array_equal(imp.vertices_lps, v_raw)
                    np.testing.assert_array_equal(imp.faces, f_raw)
                per_fmt[ext] = (exp, imp)

            # Verify watertight closed volume & strict-mode roundtrip anchored at the real IOS centroid.
            panel.strict_mode = True
            panel.check_self_intersections = True
            wv, wf = _watertight_probe_mesh(v_raw.mean(axis=0))
            for ext in SUPPORTED_FORMATS:
                wpath = work / f"{key}_closed{ext}"
                wexp = panel.on_export_clicked(wpath, vertices_lps=wv, faces=wf, source_name=f"{key}_closed")
                assert wexp is not None and wexp.equivalence.passed
                assert wexp.reloaded.qc["euler_characteristic"] == 2
                assert wexp.reloaded.qc["signed_volume_mm3"] == np.approx(24000.0, rel=1e-5) if hasattr(np, "approx") else abs(wexp.reloaded.qc["signed_volume_mm3"] - 24000.0) < 0.25
                assert wexp.reloaded.qc["self_intersections"] == 0

            _check_fail_closed_panel(panel, work, wv, wf)
            assert session.gate.graph is graph and vars(graph) == before_graph
            panel.dispose()

            q_stl = per_fmt[".stl"][0].reloaded.qc
            q_ply = per_fmt[".ply"][0].reloaded.qc
            q_obj = per_fmt[".obj"][0].reloaded.qc
            print(
                f"[V2-46] PythonSlicer {key} ({mesh.name}) PASS | "
                f"raw_deg={raw_base['degenerate_faces']} si={si_raw} "
                f"STL(V={q_stl['n_vertices']},F={q_stl['n_faces']},chi={q_stl['euler_characteristic']},area={q_stl['surface_area_mm2']:.3f},si={q_stl['self_intersections']}) "
                f"PLY(V={q_ply['n_vertices']},F={q_ply['n_faces']},chi={q_ply['euler_characteristic']},exact=True) "
                f"OBJ(V={q_obj['n_vertices']},F={q_obj['n_faces']},chi={q_obj['euler_characteristic']},exact=True) "
                f"closed(chi=2,vol=24000.000,si=0) ReviewGraph=UNCHANGED",
                flush=True,
            )

        # AUDIT-V246R PythonSlicer 3.9 regression probes: relative parent symlink + SI pair swap (0,1)->(2,3).
        from ImplantVNLib.logic.mesh_io_step import MeshIOStep, MeshIOStepError
        from ivn.mesh_io import MeshIOError, write_mesh

        step_probe = MeshIOStep()
        real_dir = work / "rel_target"
        real_dir.mkdir()
        rel_link = work / "rel_link"
        rel_link.symlink_to(real_dir)
        prev_cwd = os.getcwd()
        try:
            os.chdir(work)
            wv0, wf0 = _watertight_probe_mesh(np.zeros(3, dtype=np.float64))
            for ext in SUPPORTED_FORMATS:
                try:
                    write_mesh(f"rel_link/w{ext}", wv0, wf0)
                    raise AssertionError(f"relative parent symlink allowed in write_mesh for {ext}")
                except MeshIOError:
                    pass
                try:
                    step_probe.export_mesh(wv0, wf0, f"rel_link/s{ext}")
                    raise AssertionError(f"relative parent symlink allowed in MeshIOStep for {ext}")
                except MeshIOStepError:
                    pass
            assert list(real_dir.iterdir()) == []
        finally:
            os.chdir(prev_cwd)

        u = 1e-6
        a = np.array([[0.0, 0.0, 100.0], [20.0, 0.0, 120.0], [0.0, 20.0, 100.0]], dtype=np.float64)
        b = np.array(
            [
                [4.0 + 6.0 * u, 3.0, 104.0 + 4.2 * u],
                [10.0 + 6.0 * u, 3.0, 110.0 + 10.0 * u],
                [4.0 + 6.0 * u, 8.0, 104.0 + 10.0 * u],
            ],
            dtype=np.float64,
        )
        a2 = a + np.array([0.0, 30.0, 0.0], dtype=np.float64)
        b2 = np.array(
            [
                [4.0 + 1.5 * u, 33.0, 104.0 + 2.8 * u],
                [10.0 + 1.5 * u, 33.0, 110.0 + 9.0 * u],
                [4.0 + 1.5 * u, 38.0, 104.0 + 9.0 * u],
            ],
            dtype=np.float64,
        )
        swap_v = np.vstack([a, b, a2, b2])
        swap_f = np.array([[0, 1, 2], [3, 4, 5], [6, 7, 8], [9, 10, 11]], dtype=np.int64)
        swap_out = work / "swap_py39.stl"
        try:
            step_probe.export_mesh(swap_v, swap_f, swap_out, strict=True, check_self_intersections=True)
            raise AssertionError("SI pair swap (0,1)->(2,3) was NOT blocked in PythonSlicer!")
        except MeshIOStepError:
            assert not swap_out.exists()

        # AUDIT-V246R2 PythonSlicer 3.9 probes: Errno 63 long filename, headless select_bundle_mesh, PurePosixPath backslash.
        from pathlib import PurePosixPath, PureWindowsPath

        long_in = work / ("a" * 256 + ".obj")
        long_out = work / ("b" * 256 + ".stl")
        p39 = MeshIOPanel()
        assert p39.on_import_clicked(long_in) is None and p39.last_error is not None and p39.qc_rows() == []
        assert p39.on_export_clicked(long_out, vertices_lps=wv0, faces=wf0) is None and p39.last_error is not None
        if os.name != "nt":
            for ext in SUPPORTED_FORMATS:
                try:
                    write_mesh(PurePosixPath(str(PureWindowsPath(work / f"py39{ext}"))), wv0, wf0)
                    raise AssertionError(f"PurePosixPath backslash allowed for {ext}")
                except MeshIOError:
                    pass
        print(
            "[V2-46] PythonSlicer AUDIT-V246R/R2 probes PASS | "
            "rel_parent_symlink=BLOCKED si_pair_swap=BLOCKED long_errno63=BLOCKED pure_posix_bs=BLOCKED",
            flush=True,
        )


def _slicer_case(shell, key: str, folder: Path, _manager) -> None:
    import slicer
    from scipy.spatial.transform import Rotation

    from ImplantVNLib.logic.guide_export_step import mesh_from_model_node
    from ImplantVNLib.logic.mesh_io_step import (
        RESEARCH_LABEL,
        SUPPORTED_FORMATS,
        mesh_from_mrml_model_node,
        mesh_to_mrml_model_node,
    )
    from ImplantVNLib.logic.mrml_bridge import _parent_world_matrix_ras, set_linear_transform_from_lps
    from ImplantVNLib.logic.reg_step import auto_mesh_index
    from ivn import frames
    from ivn.mesh_qc import check_mesh

    session = shell.session
    bundle = session.demo_bundle
    assert bundle is not None and bundle.case_key == key
    graph = session.gate.graph
    before_graph = copy.deepcopy(vars(graph))

    idx = auto_mesh_index(bundle)
    mesh_data = bundle.meshes[idx]
    model_node = session.demo_scene.mesh_nodes[idx]
    assert model_node is not None and model_node.IsA("vtkMRMLModelNode")

    # Verify float64 MRML -> CBCT_LPS read matches guide_export_step and parent rigid transform exactly
    v_mrml, f_mrml = mesh_from_mrml_model_node(model_node)
    v_ref, f_ref = mesh_from_model_node(model_node)
    np.testing.assert_array_equal(v_mrml, v_ref)
    np.testing.assert_array_equal(f_mrml, f_ref)
    np.testing.assert_array_equal(f_mrml, np.asarray(mesh_data.faces, dtype=np.int64))
    parent_ras = _parent_world_matrix_ras(model_node)
    if parent_ras is None:
        np.testing.assert_array_equal(v_mrml, np.asarray(mesh_data.vertices_lps, dtype=np.float64))
    else:
        expected_lps = frames.ras_to_lps_points(
            frames.apply(parent_ras, frames.lps_to_ras_points(np.asarray(mesh_data.vertices_lps, dtype=np.float64)))
        )
        np.testing.assert_allclose(v_mrml, expected_lps, atol=1e-11, rtol=0.0)
    raw_base = check_mesh(v_mrml, f_mrml)

    # P1-1: Open MeshIOPanel directly via ImplantVNShellView Step 4 optional collapsed drawer!
    shell.chairside.advanced.setChecked(True)
    shell._step_buttons[4].click()
    slicer.app.processEvents()
    assert session.current_step == 4
    box = shell.mesh_io_box
    assert box is not None and box.enabled and box.collapsed and shell.mesh_io_panel is None
    box.collapsed = False
    slicer.app.processEvents()
    panel = shell.mesh_io_panel
    assert panel is not None and panel.active()
    assert panel.widget is not None and panel.qc_table is not None and panel.model_selector is not None
    panel.model_selector.setCurrentNode(model_node)
    assert panel.strict_mode is True

    # Fail-closed check on real_lower raw scan (4 degenerate faces) in default strict mode
    if raw_base["degenerate_faces"] > 0:
        panel.export_path_edit.setText(str(folder / f"{key}_strict_blocked.ply"))
        assert panel.on_export_clicked() is None and panel.last_error is not None
        assert not (folder / f"{key}_strict_blocked.ply").exists()
        panel.strict_mode = False

    # Inspect MRML model node and verify QC table populates Euler / boundary / components / self-int / area / volume
    panel.check_self_intersections = True
    inspected = panel.on_inspect_clicked()
    assert inspected is not None, panel.last_error
    si_raw = inspected.qc["self_intersections"]
    assert panel.qc_table.rowCount >= 14
    table_map = {
        panel.qc_table.item(r, 0).text(): panel.qc_table.item(r, 1).text()
        for r in range(panel.qc_table.rowCount)
    }
    assert str(inspected.qc["euler_characteristic"]) == table_map["Đặc trưng Euler (χ)"]
    assert str(inspected.qc["n_components"]) == table_map["Số thành phần (components)"]
    assert str(si_raw) == table_map["Tự giao (self-intersections)"]
    assert RESEARCH_LABEL in table_map["Nhãn"]

    # Roundtrip all 3 formats via Qt panel controls (Export MRML -> Re-import to float64 MRML -> Verify)
    per_fmt = {}
    for ext in SUPPORTED_FORMATS:
        out_path = folder / f"{key}_mrml{ext}"
        panel.model_selector.setCurrentNode(model_node)
        panel.export_path_edit.setText(str(out_path))
        panel.check_self_intersections = (ext == ".stl")
        exp = panel.on_export_clicked()
        assert exp is not None and exp.equivalence.passed, f"{key} {ext}: {panel.last_error}"

        panel.import_path_edit.setText(str(out_path))
        panel.check_self_intersections = False
        imp = panel.on_import_clicked()
        assert imp is not None, f"{key} import {ext}: {panel.last_error}"
        imported_node = panel.model_selector.currentNode()
        assert imported_node is not None and imported_node is not model_node
        assert not imported_node.GetSaveWithScene()
        assert imported_node.GetAttribute("ImplantVN.ResearchLabel") == RESEARCH_LABEL
        assert imported_node.GetAttribute("ImplantVN.RequiresDoctorConfirmation") == "True"

        # Read back imported MRML node: PLY & OBJ must be bit-identical float64 to original MRML node!
        iv, ifc = mesh_from_mrml_model_node(imported_node)
        assert len(ifc) == len(f_mrml)
        if ext in (".ply", ".obj"):
            np.testing.assert_array_equal(iv, v_mrml)
            np.testing.assert_array_equal(ifc, f_mrml)
        per_fmt[ext] = (exp, imp)

    # Verify rigid parent MRML transform RAS -> LPS + watertight volume preservation in strict mode
    panel.strict_mode = True
    panel.check_self_intersections = True
    wv, wf = _watertight_probe_mesh(v_mrml.mean(axis=0))
    closed_node = mesh_to_mrml_model_node(wv, wf, name=f"{key}_Closed_Probe", save_with_scene=False)
    tf_node = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLLinearTransformNode", f"{key}_RigidTF")
    tf_node.SetSaveWithScene(False)
    tf_lps = np.eye(4, dtype=np.float64)
    tf_lps[:3, :3] = Rotation.from_rotvec([0.15, -0.25, 0.35]).as_matrix()
    tf_lps[:3, 3] = [4.5, -3.25, 2.75]
    frames.assert_rigid(tf_lps)
    set_linear_transform_from_lps(tf_node, tf_lps)
    closed_node.SetAndObserveTransformNodeID(tf_node.GetID())
    expected_world_v = frames.apply(tf_lps, wv)

    for ext in SUPPORTED_FORMATS:
        wpath = folder / f"{key}_closed_tf{ext}"
        panel.model_selector.setCurrentNode(closed_node)
        panel.export_path_edit.setText(str(wpath))
        wexp = panel.on_export_clicked()
        assert wexp is not None and wexp.equivalence.passed, f"{key} closed {ext}: {panel.last_error}"
        assert wexp.reloaded.qc["euler_characteristic"] == 2
        assert wexp.reloaded.qc["self_intersections"] == 0
        assert abs(wexp.reloaded.qc["signed_volume_mm3"] - 24000.0) < 0.25
        if ext in (".ply", ".obj"):
            np.testing.assert_allclose(wexp.reloaded.vertices_lps, expected_world_v, atol=1e-11, rtol=0.0)

    _check_fail_closed_panel(panel, folder, wv, wf)

    # AUDIT-V246R P1-2 Qt regression: failed import MUST clear export path, disable export, and never fall back to bundle!
    if key == "real_upper":
        from ivn.mesh_io import write_mesh as _write_mesh

        ref_obj = folder / "ref_a.obj"
        ref_ply = folder / "ref_a.ply"
        _write_mesh(ref_obj, wv, wf)
        panel.bundle_mesh_combo.setCurrentIndex(idx)
        panel.import_path_edit.setText(str(ref_obj))
        assert panel.on_import_clicked() is not None
        panel.export_path_edit.setText(str(ref_ply))
        exp_ref = panel.on_export_clicked()
        assert exp_ref is not None and exp_ref.triangles_written == 12
        ref_ply_bytes = ref_ply.read_bytes()
        panel.import_path_edit.setText(str(folder / "missing_b.obj"))
        assert panel.on_import_clicked() is None
        assert panel.last_import is None and panel.last_export is None
        assert panel.export_path_edit.text == ""
        assert not panel.export_button.enabled
        assert panel.on_export_clicked(ref_ply) is None
        assert ref_ply.read_bytes() == ref_ply_bytes

    # Non-rigid (reflection det=-1) parent MRML transform MUST fail closed via ivn.frames.assert_rigid
    bad_tf = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLLinearTransformNode", f"{key}_ReflectTF")
    bad_tf.SetSaveWithScene(False)
    import vtk

    m_bad = vtk.vtkMatrix4x4()
    m_bad.Identity()
    m_bad.SetElement(0, 0, -1.0)
    bad_tf.SetMatrixTransformToParent(m_bad)
    closed_node.SetAndObserveTransformNodeID(bad_tf.GetID())
    panel.model_selector.setCurrentNode(closed_node)
    panel.export_path_edit.setText(str(folder / f"{key}_reflect_blocked.ply"))
    assert panel.on_export_clicked() is None and panel.last_error is not None
    assert not (folder / f"{key}_reflect_blocked.ply").exists()
    closed_node.SetAndObserveTransformNodeID(None)
    slicer.mrmlScene.RemoveNode(bad_tf)

    # Clean up temporary probe nodes; test shell lifecycle on case switch (real_lower) & scene Clear(0) (real_upper)!
    slicer.mrmlScene.RemoveNode(closed_node)
    slicer.mrmlScene.RemoveNode(tf_node)
    assert session.gate.graph is graph and vars(graph) == before_graph
    if key == "real_lower":
        # Keep panel open while leaving to real_upper so _before_case_change drops it cleanly (P1-1 & P1-2)!
        assert shell.mesh_io_panel is panel and not shell.mesh_io_box.collapsed
    else:
        slicer.mrmlScene.Clear(0)
        slicer.app.processEvents()
        assert shell.mesh_io_panel is None and shell.mesh_io_box.collapsed
        assert not panel._imported_nodes and panel.last_import is None
        assert session.demo_bundle is None and vars(graph) == before_graph

    q_stl = per_fmt[".stl"][0].reloaded.qc
    q_ply = per_fmt[".ply"][0].reloaded.qc
    q_obj = per_fmt[".obj"][0].reloaded.qc
    print(
        f"[V2-46] Slicer5.8 {key} ({mesh_data.name}) PASS | "
        f"raw_deg={raw_base['degenerate_faces']} si={si_raw} "
        f"STL(V={q_stl['n_vertices']},F={q_stl['n_faces']},chi={q_stl['euler_characteristic']},area={q_stl['surface_area_mm2']:.3f},si={q_stl['self_intersections']}) "
        f"PLY(V={q_ply['n_vertices']},F={q_ply['n_faces']},chi={q_ply['euler_characteristic']},float64_exact=True) "
        f"OBJ(V={q_obj['n_vertices']},F={q_obj['n_faces']},chi={q_obj['euler_characteristic']},float64_exact=True) "
        f"closed_tf(chi=2,vol=24000.000,si=0) ReviewGraph=UNCHANGED",
        flush=True,
    )


def main() -> None:
    try:
        import slicer  # type: ignore
    except ImportError:
        slicer = None  # type: ignore

    gui = slicer is not None and hasattr(slicer, "mrmlScene")
    repo = (
        Path(slicer.modules.implantvn.path).resolve().parents[2]
        if gui
        else Path(__file__).resolve().parents[1]
    )
    sys.path[:0] = [str(repo / "scripts"), str(repo / "slicer" / "ImplantVN"), str(repo)]
    import ivn

    assert Path(ivn.__file__).resolve().parent.parent == repo, f"Wrong ivn path: {ivn.__file__}"
    assert os.environ.get("IMPLANTVN_DEMO_BUNDLE_DIR"), "IMPLANTVN_DEMO_BUNDLE_DIR must be set"
    print(f"[V2-46] mode={'Slicer5.8' if gui else 'PythonSlicer'} ivn={ivn.__file__}", flush=True)

    if gui:
        from slicer_e2e_real_chain import run_cases

        run_cases(_slicer_case, "V2-46")
    else:
        _run_pythonslicer_backend()


if __name__ == "__main__":
    try:
        import slicer  # type: ignore
    except ImportError:
        slicer = None  # type: ignore
    gui_mode = slicer is not None and hasattr(slicer, "mrmlScene")
    try:
        main()
    except Exception:
        if not gui_mode:
            raise
        traceback.print_exc()
        slicer.util.exit(1)
    else:
        if gui_mode:
            slicer.util.exit(0)
