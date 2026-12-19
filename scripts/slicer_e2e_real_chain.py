"""Slicer 5.8.1 Qt/MRML smoke for both BlueSky demo bundles.

Run only on a machine authorized for the configured sample data:
    Slicer --no-splash --no-main-window --additional-module-paths slicer/ImplantVN \
        --python-script scripts/slicer_e2e_real_chain.py

Set IMPLANTVN_DEMO_BUNDLE_DIR to the prepared bundles with segmentation.
Reports, draft STLs and screenshots go to a new system temp directory.
"""
from __future__ import annotations

import shutil
import struct
import tempfile
import time
import traceback
from pathlib import Path


def _wait_until(predicate, description, *, timeout=1200):
    import slicer

    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() >= deadline:
            raise TimeoutError(description)
        # PythonQt giu GIL khi goi QEventLoop.exec_() tu script Slicer 5.8.
        # Nha GIL giua cac luot xu ly event de worker CAD co thoi gian chay.
        time.sleep(0.04)
        slicer.app.processEvents()


def _check_artifacts(stl_path, pdf_path):
    with stl_path.open("rb") as stream:
        header = stream.read(80)
        triangles, = struct.unpack("<I", stream.read(4))
    assert b"DRAFT PREVIEW 0.38 mm - DO NOT PRINT" in header
    assert triangles > 0 and stl_path.stat().st_size == 84 + 50 * triangles
    pdf = pdf_path.read_bytes()
    assert pdf.startswith(b"%PDF-") and pdf.rstrip().endswith(b"%%EOF")
    return triangles


def _snap_arch_site_to_bone(
    site,
    bone_mask,
    affine_lps,
    crest_h: float,
    *,
    min_centerline_occupancy: float = 0.45,
    radius_mm: float = 7.0,
    z_min_mm: float = -12.0,
    z_max_mm: float = 4.0,
    min_bone_voxels: int = 20,
):
    """Horizontally shift an extra-bony arch site onto the local jaw-bone centroid (leave intra-bony sites untouched)."""
    import dataclasses
    import math
    import numpy as np

    mask = np.asarray(bone_mask)
    if mask.ndim != 3 or mask.size == 0:
        return site
    aff = np.asarray(affine_lps, dtype=np.float64)
    if aff.shape != (4, 4) or not np.all(np.isfinite(aff)):
        return site
    lin = aff[:3, :3]
    trans = aff[:3, 3]
    try:
        inv_lin = np.linalg.inv(lin)
    except np.linalg.LinAlgError:
        return site
    center = np.asarray(site.center_lps, dtype=np.float64)
    up = np.asarray(site.up_lps, dtype=np.float64)
    up_norm = float(np.linalg.norm(up))
    if not (np.all(np.isfinite(center)) and math.isfinite(up_norm) and up_norm > 1e-9):
        return site
    up = up / up_norm
    nk, nj, ni = mask.shape

    t_samples = np.linspace(0.0, 10.0, 21)
    line_lps = center + (float(crest_h) - t_samples)[:, None] * up
    ijk_line = np.rint((line_lps - trans) @ inv_lin.T).astype(np.int64)
    in_bounds = (
        (ijk_line[:, 0] >= 0) & (ijk_line[:, 0] < ni)
        & (ijk_line[:, 1] >= 0) & (ijk_line[:, 1] < nj)
        & (ijk_line[:, 2] >= 0) & (ijk_line[:, 2] < nk)
    )
    hits = np.zeros(len(t_samples), dtype=bool)
    if np.any(in_bounds):
        hits[in_bounds] = mask[
            ijk_line[in_bounds, 2], ijk_line[in_bounds, 1], ijk_line[in_bounds, 0]
        ].astype(bool)
    if float(np.mean(hits)) >= float(min_centerline_occupancy):
        return site

    # Build a tight IJK bounding box around the local cylinder (rad <= radius_mm, z_min_mm <= z_proj <= z_max_mm).
    ref = np.array([1.0, 0.0, 0.0]) if abs(float(up[0])) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1 = np.cross(up, ref)
    e1 /= float(np.linalg.norm(e1))
    e2 = np.cross(up, e1)
    corners_lps = np.array([
        center + sx * radius_mm * e1 + sy * radius_mm * e2 + sz * up
        for sx in (-1.0, 1.0)
        for sy in (-1.0, 1.0)
        for sz in (z_min_mm, z_max_mm)
    ], dtype=np.float64)
    corners_ijk = (corners_lps - trans) @ inv_lin.T
    i0 = max(0, int(math.floor(float(corners_ijk[:, 0].min()))) - 1)
    i1 = min(ni - 1, int(math.ceil(float(corners_ijk[:, 0].max()))) + 1)
    j0 = max(0, int(math.floor(float(corners_ijk[:, 1].min()))) - 1)
    j1 = min(nj - 1, int(math.ceil(float(corners_ijk[:, 1].max()))) + 1)
    k0 = max(0, int(math.floor(float(corners_ijk[:, 2].min()))) - 1)
    k1 = min(nk - 1, int(math.ceil(float(corners_ijk[:, 2].max()))) + 1)
    if i0 > i1 or j0 > j1 or k0 > k1:
        return site
    sub = mask[k0:k1 + 1, j0:j1 + 1, i0:i1 + 1].astype(bool)
    kji = np.argwhere(sub)
    if len(kji) < int(min_bone_voxels):
        return site
    ijk_vox = np.column_stack([kji[:, 2] + i0, kji[:, 1] + j0, kji[:, 0] + k0]).astype(np.float64)
    vox_lps = ijk_vox @ lin.T + trans
    rel = vox_lps - center
    z_proj = rel @ up
    rad = np.linalg.norm(rel - np.outer(z_proj, up), axis=1)
    sel = (rad <= float(radius_mm)) & (z_proj >= float(z_min_mm)) & (z_proj <= float(z_max_mm))
    if int(np.sum(sel)) < int(min_bone_voxels):
        return site
    centroid = vox_lps[sel].mean(axis=0)
    delta = centroid - center
    shift_horiz = delta - float(delta @ up) * up
    return dataclasses.replace(site, center_lps=center + shift_horiz)


def _drag_pose(shell, registered_model):
    import numpy as np

    from ImplantVNLib.logic.guide_export_step import mesh_from_model_node
    from ImplantVNLib.logic.implant_edit import EditPose, transform_between
    from ImplantVNLib.logic.mrml_bridge import set_linear_transform_from_lps
    from ImplantVNLib.logic.reg_step import load_registration_preset, teeth_target_from_bundle
    from ivn.guide_pipeline import (bone_crest_height, default_arch_site_params, find_arch_site,
                                    occlusal_axis, occlusal_level_h, research_sleeve_input)

    bundle = shell.session.demo_bundle
    jaw = "lower" if bundle.pathway == "mandible" else "upper"
    teeth, _, _ = teeth_target_from_bundle(bundle, load_registration_preset())
    params = default_arch_site_params()
    site = find_arch_site(teeth, params, occlusal_axis(teeth, jaw))
    ios, _ = mesh_from_model_node(registered_model)
    bone = bundle.masks["mandible" if jaw == "lower" else "maxilla_skull"]
    crest0 = bone_crest_height(bone, bundle.volume_affine_lps, site, params.bone_window_mm)
    site_snapped = _snap_arch_site_to_bone(site, bone, bundle.volume_affine_lps, crest0)
    if site_snapped is not site:
        site = site_snapped
        crest = bone_crest_height(bone, bundle.volume_affine_lps, site, params.bone_window_mm)
    else:
        crest = crest0
    sleeve = research_sleeve_input(site, crest, occlusal_level_h(ios, site, params), params)
    target = EditPose.from_pose(sleeve.plan)
    editor = shell.implant_edit_panel.editor
    assert editor is not None and editor.preview_only and editor.scene is not None
    assert not editor.current_pose.same_as(target)
    # Thay doi transform MRML nhu tay keo 3D, de observer Buoc 7 nhan pose.
    scene = editor.scene
    set_linear_transform_from_lps(scene.transform_node, transform_between(scene.base_pose, target))
    assert np.allclose(editor.current_pose.platform_lps, target.platform_lps)
    assert editor.current_pose.same_as(target)
    return editor.current_pose


def check_tibase(pro, pose):
    import numpy as np
    import slicer

    assert all(combo.currentNode() is None for combo in pro.combos.values())
    pro.cement_spin.setValue(0.05)
    pro.channel_d_spin.setValue(2.0)  # tham so thu nghiem cua runner
    assert pro.tibase_btn.enabled
    pro.tibase_btn.click()
    if hasattr(pro, "wait_tibase"):
        pro.wait_tibase()
    res = pro.presenter.state.crown_tibase
    assert res is not None and res.closed and pro._tibase_node.GetScene() is slicer.mrmlScene, str(pro.status_label.text)
    np.testing.assert_allclose(pro.presenter.state.axis_origin_lps, pose.platform_lps)
    np.testing.assert_allclose(pro.presenter.state.axis_lps, -np.asarray(pose.axis_lps))


def check_preview(guide, key, pose, case_dir, layout_manager):
    import numpy as np
    import slicer

    from ImplantVNLib.ui.guide_export_panel import PREVIEW_LABEL

    previous_export = guide.step.last_result
    assert guide.preview_button.enabled
    guide.preview_button.click()
    assert guide._preview_future is not None
    _wait_until(lambda: guide._preview_future is None, f"{key}: ch\u1edd d\u1ef1ng m\u00e1ng nh\u00e1p")
    preview = guide.last_preview
    assert preview is not None, str(guide.status.text)
    assert guide.preview_node.GetDisplayNode().GetVisibility()
    assert guide.preview_node.GetAttribute("ImplantVN.Provenance") == PREVIEW_LABEL
    assert preview.metadata["guide_parameters"]["spacing_mm"] == 0.38
    np.testing.assert_allclose(preview.metadata["sleeves"][0]["platform_lps"], pose.platform_lps)
    # The export panel can retain the previous case's result. Preview must never replace it.
    assert guide.step.last_result is previous_export and preview is not previous_export
    stl_path = case_dir / "guide_preview_draft.stl"
    shutil.copyfile(preview.stl_path, stl_path)
    shutil.copyfile(preview.metadata_path, case_dir / "guide_preview_metadata.json")
    view = layout_manager.threeDWidget(0).threeDView()
    slicer.app.processEvents()
    view.forceRender()
    assert view.grab().save(str(case_dir / "guide_preview_3d.png"))
    return stl_path


def _run_case(shell, key, case_dir, layout_manager):
    session = shell.session
    assert session.demo_mode and session.demo_bundle.case_key == key
    shell._step_buttons[4].click()
    assert session.current_step == 4
    reg = shell.reg_panel
    if getattr(reg, "auto_busy", False) and hasattr(reg, "wait_auto"):
        reg.wait_auto()
    if reg.last_proposal is None:
        reg._auto_btn.click()
        if getattr(reg, "auto_busy", False) and hasattr(reg, "wait_auto"):
            reg.wait_auto()
    assert reg.last_proposal is not None and reg.last_proposal.status == "ESTIMATED", str(reg._status.text)
    model = reg._model
    assert model is not None and model.GetParentTransformNode() is not None

    shell._step_buttons[7].click()
    pose = _drag_pose(shell, model)
    shell._step_buttons[6].click()
    assert session.current_step == 6 and session.current_real_pose().same_as(pose)
    check_tibase(shell.prosthetic_panel, pose)
    shell._step_buttons[7].click()
    assert shell.implant_edit_panel.editor.current_pose.same_as(pose)
    assert shell.guide_export_panel.step.last_result is None
    stl_path = check_preview(shell.guide_export_panel, key, pose, case_dir, layout_manager)

    shell._step_buttons[9].click()
    assert session.current_step == 9 and session.current_real_pose().same_as(pose)
    assert shell.pdf_export_button.text == "Xu\u1ea5t PDF Nh\u00e1p (Tr\u1ea3i nghi\u1ec7m)"
    shell.pdf_output_dir = case_dir
    shell.pdf_export_button.click()
    pdf_path = case_dir / f"report_{key}_DRAFT.pdf"
    assert pdf_path.is_file(), str(shell._status_label.text)
    triangles = _check_artifacts(stl_path, pdf_path)
    assert not session.gate.can_export_report()
    assert all(session.gate.step_status(n).state != "approved" for n in range(1, 10))
    print(f"[A11-22] {key}: PASS (STL {triangles} faces, PDF {pdf_path.stat().st_size} bytes)", flush=True)


def run_cases(run_case, tag):
    import qt
    import slicer

    out = Path(tempfile.mkdtemp(prefix=f"implantvn-{tag.lower()}-"))
    print(f"[{tag}] Slicer {slicer.app.applicationVersion}, output: {out}", flush=True)
    layout_manager = slicer.app.layoutManager()
    if layout_manager is None:
        # --no-main-window khong tao san viewport. Tao widget MRML that de mo hinh render duoc.
        viewport = qt.QWidget()
        viewport.resize(960, 720)
        layout_manager = slicer.qSlicerLayoutManager(viewport)
        layout_manager.setMRMLScene(slicer.mrmlScene)
        viewport.show()
        slicer.app.setLayoutManager(layout_manager)
    layout_manager.setLayout(slicer.vtkMRMLLayoutNode.SlicerLayoutFourUpView)

    widget = slicer.util.getModuleWidget("ImplantVN")
    widget.enter()
    shell = widget.shell_view
    _wait_until(lambda: shell.session.demo_bundle is not None, "Module ch\u01b0a t\u1ef1 n\u1ea1p real_lower", timeout=180)
    assert shell.session.demo_bundle.case_key == "real_lower"
    for key in ("real_lower", "real_upper"):
        if key != shell.session.demo_bundle.case_key:
            shell._quick_buttons[key].click()
        case_dir = out / key
        case_dir.mkdir()
        assert shell.session.demo_bundle.case_key == key
        print(f"[{tag}] {key} source={shell.session.demo_bundle.meta.get('source_kind')}", flush=True)
        run_case(shell, key, case_dir, layout_manager)


def main():
    run_cases(_run_case, "A11-22")


if __name__ == "__main__":
    import slicer

    try:
        main()
    except Exception:
        traceback.print_exc()
        slicer.util.exit(1)
    else:
        slicer.util.exit(0)
