import numpy as np
import pytest

from ivn.bone_audit import (
    BoneAuditError,
    SocketAuditConfig,
    audit_extraction_socket,
    audit_sinus_fov,
    inward_boundary_error,
    inward_errors_by_structure,
)
from ivn.geom.grid import LabelMap


def lm(data, affine=None):
    return LabelMap(data, np.eye(4) if affine is None else affine)


def test_sinus_faces_and_height_refusal():
    mask = np.zeros((13, 14, 15), bool)
    mask[3:7, 5:8, 5:9] = True
    interior = audit_sinus_fov(lm(mask))
    assert interior.touched_faces == ()
    interior.require_untruncated()
    mask[:7, 5:8, 5:9] = True
    mask[3:7, 5:8, 8:] = True
    clipped = audit_sinus_fov(lm(mask))
    assert clipped.touched_faces == ("k_min", "i_max")
    with pytest.raises(BoneAuditError, match="boundary"):
        clipped.require_untruncated()
    with pytest.raises(BoneAuditError):
        audit_sinus_fov(lm(np.zeros_like(mask)))


def socket_config():
    return SocketAuditConfig(probe_radius_mm=3, search_depth_mm=9, sample_step_mm=1,
                             min_bone_run_mm=2, cortical_cap_depth_mm=1,
                             min_capped_fraction=0.9, min_center_recess_mm=2, peripheral_inner_radius_mm=2)


def test_box_crest_and_open_socket_cortical_defect():
    bone = np.zeros((17, 15, 15), bool)
    cortex = np.zeros_like(bone)
    bone[5:13, 2:13, 2:13] = True
    cortex[5, 2:13, 2:13] = True
    kwargs = dict(site_lps=(7, 7, 3), apical_axis_lps=(0, 0, 1), config=socket_config())
    closed = audit_extraction_socket(lm(bone), lm(cortex), **kwargs)
    assert closed.center_bone_depth_mm == 2
    assert closed.peripheral_bone_depth_mm == 2
    assert closed.cortical_coverage_ratio == 1
    assert not closed.open_socket_suspected

    bone[5:8, 6:9, 6:9] = False
    cortex[5, 6:9, 6:9] = False
    # Deeper cortical bone is outside the entry-cap band of the outer columns.
    cortex[10, 2:13, 2:13] = True
    opened = audit_extraction_socket(lm(bone), lm(cortex), **kwargs)
    assert opened.sampled_columns == 29
    assert opened.cortical_coverage_ratio == 20 / 29
    assert opened.center_bone_depth_mm == 5
    assert opened.peripheral_bone_depth_mm == 2
    assert opened.center_recess_mm == 3
    assert opened.missing_cortical_cap and opened.open_socket_suspected


def test_uncapped_bone_without_cavity_and_fov_refusal():
    bone = np.zeros((17, 15, 15), bool)
    bone[5:13, 2:13, 2:13] = True
    cortex = np.zeros_like(bone)
    kwargs = dict(apical_axis_lps=(0, 0, 1), config=socket_config())
    audit = audit_extraction_socket(lm(bone), lm(cortex), site_lps=(7, 7, 3), **kwargs)
    assert audit.cortical_coverage_ratio == 0
    assert audit.center_recess_mm == 0
    assert audit.missing_cortical_cap
    with pytest.raises(BoneAuditError, match="FOV"):
        audit_extraction_socket(lm(bone), lm(cortex), site_lps=(1, 7, 3), **kwargs)
    with pytest.raises(BoneAuditError, match="coronal"):
        audit_extraction_socket(lm(bone), lm(cortex), site_lps=(7, 7, 5), **kwargs)


def test_directed_p95_for_anisotropic_slab_with_rotation():
    ref = np.zeros((14, 10, 10), bool)
    pred = np.zeros_like(ref)
    ref[3:8, 2:8, 2:8] = True
    pred[4:8, 2:8, 2:8] = True
    # Rotate physical axes about LPS z. Voxel k remains 2.5 mm apart.
    affine = np.array([[0, -1.25, 0, 9], [0.5, 0, 0, 12], [0, 0, 2.5, 3], [0, 0, 0, 1]])
    reference, prediction = lm(ref, affine), lm(pred, affine)
    audits = inward_errors_by_structure({"canal": reference, "tooth": prediction},
                                       {"canal": prediction, "tooth": reference})
    assert audits["canal"].inward_p95_mm == 2.5
    assert audits["canal"].inward_max_mm == 2.5
    assert audits["canal"].reference_boundary_voxels == 132
    assert audits["canal"].uncovered_boundary_voxels == 36
    assert audits["tooth"].inward_p95_mm == 0
    shifted = affine.copy()
    shifted[0, 3] += 0.5
    with pytest.raises(BoneAuditError, match="affine"):
        inward_boundary_error(reference, lm(pred, shifted))
    with pytest.raises(BoneAuditError, match="nonempty"):
        inward_boundary_error(reference, lm(np.zeros_like(ref), affine))


def test_p95_keeps_covered_voxels_and_rejects_truncated_prediction():
    ref = np.zeros((12, 12, 12), bool)
    ref[2:9, 2:9, 2:9] = True
    pred = ref.copy()
    pred[2, 2, 2] = False
    result = inward_boundary_error(lm(ref), lm(pred))
    assert result.inward_p95_mm == 0
    assert result.inward_max_mm == 1
    pred[:2, 3, 3] = True
    with pytest.raises(BoneAuditError, match="within"):
        inward_boundary_error(lm(ref), lm(pred))
