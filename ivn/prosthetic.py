"""Research workflow for prep margin, crown intaglio, optional Ti-base crown (WP-B) and static contacts."""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, List, Optional, Tuple

import numpy as np

from ivn import crown as _crown
from ivn.crown import CrownAnalysisResult, CrownError
from ivn.crown_bottom import CrownBottomParams, CrownBottomResult, crown_bottom_from_margin
from ivn.crown_tibase import (
    DEFAULT_TIBASE_PRESET,
    CrownTiBaseError,
    CrownTiBaseResult,
    ScrewChannelSpec,
    _reject_nested_bool_tb,
    _strict_real_tb,
    _strict_vec3_tb,
    build_crown_on_tibase,
    load_crown_tibase_params,
)
from ivn.margin_line import MarginLineResult, MarginParams, trace_margin_line
from ivn.mesh_qc import MeshError, check_mesh

DEFAULT_PRESET = Path(__file__).resolve().parents[1] / "config" / "presets" / "prosthetic_bsr_observed.json"
PRESET_SOURCE = "bsr_observed"


class ProstheticError(RuntimeError):
    """The requested prosthetic workflow could not be computed."""


@dataclass(frozen=True)
class CrownContactInputs:
    """Aligned outer crown and opposing surface mesh files in CBCT_LPS millimetres."""

    crown_mesh_path: Path
    opposing_mesh_path: Path
    contact_tolerance_mm: float
    min_size_mm: float
    max_size_mm: float


@dataclass(frozen=True)
class CrownTiBaseInputs:
    """WP-B (tùy chọn): mão ngoài + Ti-base kín trong CBCT_LPS (mm), trục abutment, kênh vít (bắt buộc khi preset bật kênh).

    Khe xi măng của bước này là ``ProstheticInputs.cement_spacer_mm`` (BSR: cùng nguồn ``+0x3f0``/cement_spacer).
    """

    crown_vertices_lps: np.ndarray
    crown_faces: np.ndarray
    tibase_vertices_lps: np.ndarray
    tibase_faces: np.ndarray
    axis_lps: np.ndarray
    axis_origin_lps: np.ndarray
    screw_channel: Optional[ScrewChannelSpec] = None
    backend: Optional[str] = None
    chimney_reach: Optional[str] = None
    min_thickness_mm: Optional[float] = None
    screw_channel_enabled: Optional[bool] = None


@dataclass(frozen=True)
class ProstheticInputs:
    """Closed prep mesh, ordered margin control points and prep axis in CBCT_LPS (mm)."""

    prep_vertices_lps: np.ndarray
    prep_faces: np.ndarray
    control_points_lps: Optional[np.ndarray]
    axis_lps: np.ndarray
    axis_origin_lps: np.ndarray
    cement_spacer_mm: Optional[float]
    contacts: Optional[CrownContactInputs] = None
    tibase: Optional[CrownTiBaseInputs] = None


@dataclass(frozen=True)
class ProstheticResult:
    margin: MarginLineResult
    crown_bottom: CrownBottomResult
    contacts: Optional[CrownAnalysisResult]
    crown_tibase: Optional[CrownTiBaseResult] = None
    input_contacts: Optional[CrownAnalysisResult] = None
    contacts_stage: Optional[str] = None
    contacts_mesh_digest: Optional[str] = None
    input_contacts_mesh_digest: Optional[str] = None
    final_crown_mesh_digest: Optional[str] = None
    contacts_certified_for_final_crown: Optional[bool] = None
    warnings: Tuple[str, ...] = ()
    status: str = field(init=False, default="ESTIMATED")
    label: str = field(init=False, default="RESEARCH ONLY")
    preset_source: str = field(init=False, default=PRESET_SOURCE)
    requires_doctor_confirmation: bool = field(init=False, default=True)
    frame: str = field(init=False, default="CBCT_LPS")


def _mesh_digest(vertices: np.ndarray, faces: np.ndarray) -> str:
    """Deterministic SHA-256 geometry digest binding clearance measurements to exact mesh arrays."""
    v = np.ascontiguousarray(vertices, dtype=np.float64).copy()
    v[v == 0.0] = 0.0
    f = np.ascontiguousarray(faces, dtype=np.int64)
    h = hashlib.sha256()
    h.update(f"V:{v.shape[0]}x{v.shape[1]};F:{f.shape[0]}x{f.shape[1]};".encode("ascii"))
    h.update(v.tobytes())
    h.update(f.tobytes())
    return h.hexdigest()


def _validate_closed_arbitrary_genus_mesh(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    role: str,
    min_size_mm: Optional[float] = None,
    max_size_mm: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Validate closed outward 2-manifold solid of arbitrary genus (supporting through screw channels)."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components

    from ivn.mesh_ops import MeshOpsError, mesh_topology_report
    from ivn.mesh_selfint import self_intersections

    try:
        _reject_nested_bool_tb(vertices, f"{role}.vertices")
        _reject_nested_bool_tb(faces, f"{role}.faces")
        qc = check_mesh(vertices, faces)
        v = np.ascontiguousarray(vertices, dtype=np.float64)
        f = np.ascontiguousarray(faces, dtype=np.int64)
    except (CrownTiBaseError, MeshError, TypeError, ValueError, OverflowError) as exc:
        raise CrownError(f"{role} mesh failed QC validation: {exc}") from exc
    if v.ndim != 2 or v.shape[1] != 3 or not np.all(np.isfinite(v)):
        raise CrownError(f"{role} mesh has non-finite or malformed vertices")
    if f.ndim != 2 or f.shape[1] != 3 or len(f) < 4:
        raise CrownError(f"{role} mesh has < 4 faces; cannot form a closed 3D solid")
    if int(qc.get("non_manifold_edges", 0)) > 0:
        raise CrownError(f"{role} mesh has {qc['non_manifold_edges']} non-manifold edge(s)")

    directed, undirected = _crown._extract_edge_keys(f)
    n_verts = len(v)
    n_faces = len(f)
    if n_verts < (1 << 32):
        u_keys = (undirected[:, 0].astype(np.uint64) << np.uint64(32)) | undirected[:, 1].astype(np.uint64)
        _, u_counts = np.unique(u_keys, return_counts=True)
        d_keys = (directed[:, 0].astype(np.uint64) << np.uint64(32)) | directed[:, 1].astype(np.uint64)
        d_uniq = np.unique(d_keys)
    else:
        _, u_counts = np.unique(undirected, axis=0, return_counts=True)
        d_uniq = np.unique(directed, axis=0)

    if int(np.sum(u_counts == 1)) > 0 or int(np.sum(u_counts > 2)) > 0:
        raise CrownError(f"{role} mesh is not a closed 2-manifold")
    if len(d_uniq) != 3 * n_faces:
        raise CrownError(f"{role} mesh has inconsistent face winding")

    try:
        topo = mesh_topology_report(v, f)
    except (MeshOpsError, TypeError, ValueError) as exc:
        raise CrownError(f"{role} mesh failed topology validation: {exc}") from exc
    if topo.n_nonmanifold_vertices > 0:
        raise CrownError(f"{role} mesh has {topo.n_nonmanifold_vertices} non-manifold/pinched vertex(es)")

    face_ids = np.tile(np.arange(n_faces, dtype=np.int64), 3)
    order = np.argsort(u_keys, kind="mergesort") if n_verts < (1 << 32) else np.lexsort((undirected[:, 1], undirected[:, 0]))
    paired_faces = face_ids[order].reshape(-1, 2)
    rows = np.concatenate((paired_faces[:, 0], paired_faces[:, 1]))
    cols = np.concatenate((paired_faces[:, 1], paired_faces[:, 0]))
    adj = csr_matrix((np.ones(len(rows), dtype=np.int8), (rows, cols)), shape=(n_faces, n_faces))
    n_comp, comp_labels = connected_components(adj, directed=False)
    for comp_idx in range(n_comp):
        comp_faces = f[comp_labels == comp_idx]
        vol = _crown._signed_volume_faces(v, comp_faces)
        if not math.isfinite(vol) or vol <= _crown._MIN_COMPONENT_VOLUME:
            raise CrownError(f"{role} mesh component {comp_idx} has non-positive signed volume ({vol:.6g})")

    used_v = v[np.unique(f)]
    origin = used_v.mean(axis=0)
    v_centered = v - origin
    max_r = float(np.linalg.norm(used_v - origin, axis=1).max())
    si_eps = 1e-9 * max(2.0 * max_r, 1.0)
    try:
        n_self_int, _ = self_intersections(v_centered, f, eps=si_eps, check_patch=True)
    except (ValueError, TypeError, MeshError) as exc:  # V2-130 P3-1: never leak raw errors from direct callers
        raise CrownError(f"{role} mesh self-intersection check failed: {exc}") from exc
    if int(n_self_int) > 0:
        raise CrownError(f"{role} mesh has {n_self_int} self-intersection(s); cannot certify final clearance")
    if (min_size_mm is None) != (max_size_mm is None):
        raise CrownError(f"{role} mesh requires both min_size_mm and max_size_mm when checking size invariants")
    if min_size_mm is not None and max_size_mm is not None:
        try:
            min_s = _strict_real_tb(min_size_mm, "min_size_mm", positive=True, max_abs=1e6)
            max_s = _strict_real_tb(max_size_mm, "max_size_mm", positive=True, max_abs=1e6)
            if not (min_s < max_s):
                raise CrownError(f"min_size_mm ({min_s}) must be strictly less than max_size_mm ({max_s})")
            _crown._check_mesh_units_invariant(v, f, role=role, min_size_mm=min_s, max_size_mm=max_s)
        except CrownError:
            raise
        except (CrownTiBaseError, ValueError, TypeError, OverflowError, MeshError) as exc:
            raise CrownError(f"{role} mesh failed unit/size invariant: {exc}") from exc

    return v, f, qc


def _load_params(preset_path: Path, cement_spacer_mm: float) -> tuple[MarginParams, CrownBottomParams]:
    try:
        preset = json.loads(Path(preset_path).read_text(encoding="utf-8"))
        if preset["preset_source"] != PRESET_SOURCE or preset["requires_doctor_confirmation"] is not True:
            raise ValueError("preset_source='bsr_observed' and requires_doctor_confirmation=true are required")
        observed = preset["bsr_observations"]
        ivn = preset["ivn_parameters"]
        margin = MarginParams(**observed["margin"]["parameters"], **ivn["margin"]["parameters"])
        bottom = CrownBottomParams(
            cement_spacer_mm=cement_spacer_mm,
            **observed["crown_bottom"]["parameters"],
            **ivn["crown_bottom"]["parameters"],
        )
        margin.validate()
        bottom.validate()
    except (OSError, KeyError, TypeError, ValueError, OverflowError, MeshError) as exc:
        raise ProstheticError(f"Prosthetic parameters could not be loaded from {preset_path}: {exc}") from exc
    return margin, bottom


def run_prosthetic_pipeline(
    inputs: ProstheticInputs, *, preset_path: Path = DEFAULT_PRESET, tibase_preset_path: Path = DEFAULT_TIBASE_PRESET
) -> ProstheticResult:
    """Trace K21, then pass its mesh and loop to K23. Raise on any requested stage failure.

    Contacts are measured on the supplied outer crown against the opposing tooth.
    Without a contact request, the result carries contacts=None.
    """
    if not isinstance(inputs, ProstheticInputs):
        raise ProstheticError("ProstheticInputs are required")
    if inputs.control_points_lps is None:
        raise ProstheticError("Margin tracing requires control_points_lps")
    if inputs.cement_spacer_mm is None:
        raise ProstheticError("Crown bottom requires an explicit cement_spacer_mm")
    if isinstance(inputs.cement_spacer_mm, (bool, np.bool_)):
        raise ProstheticError("cement_spacer_mm must be a real number, not bool")
    # V2-130 P2-1: strict pre-coercion guards (bool / np.bool_ / 10**400 / NaN / wrong shape) on prep inputs.
    try:
        _strict_real_tb(inputs.cement_spacer_mm, "cement_spacer_mm", max_abs=1e6)
        _strict_vec3_tb(inputs.axis_lps, "axis_lps", max_abs=None)
        _strict_vec3_tb(inputs.axis_origin_lps, "axis_origin_lps", max_abs=1e100)
        _reject_nested_bool_tb(inputs.prep_vertices_lps, "prep_vertices_lps")
        _reject_nested_bool_tb(inputs.prep_faces, "prep_faces")
        _reject_nested_bool_tb(inputs.control_points_lps, "control_points_lps")
    except CrownTiBaseError as exc:
        raise ProstheticError(f"Invalid prosthetic input: {exc}") from exc
    contact_inputs = inputs.contacts
    if contact_inputs is not None and not isinstance(contact_inputs, CrownContactInputs):
        raise ProstheticError("Contact analysis requires CrownContactInputs")
    margin_params, bottom_params = _load_params(preset_path, inputs.cement_spacer_mm)

    try:
        margin = trace_margin_line(
            inputs.prep_vertices_lps,
            inputs.prep_faces,
            inputs.control_points_lps,
            margin_params,
            axis=inputs.axis_lps,
            axis_origin=inputs.axis_origin_lps,
        )
    except (MeshError, TypeError, ValueError, OverflowError) as exc:
        raise ProstheticError(f"Margin tracing (K21) failed: {exc}") from exc

    try:
        bottom = crown_bottom_from_margin(margin, bottom_params)
    except (MeshError, TypeError, ValueError, OverflowError) as exc:
        raise ProstheticError(f"Crown bottom (K23) failed: {exc}") from exc

    contacts: Optional[CrownAnalysisResult] = None
    input_contacts: Optional[CrownAnalysisResult] = None
    contacts_stage: Optional[str] = None
    contacts_mesh_digest: Optional[str] = None
    input_contacts_mesh_digest: Optional[str] = None
    final_crown_mesh_digest: Optional[str] = None
    contacts_certified_for_final_crown: Optional[bool] = None
    opp_context: Optional[Tuple[np.ndarray, np.ndarray, dict[str, Any], str, float]] = None
    pipeline_warnings: List[str] = []

    if contact_inputs is not None:
        try:
            _strict_real_tb(contact_inputs.contact_tolerance_mm, "contact_tolerance_mm", non_negative=True, max_abs=1e6)
            _strict_real_tb(contact_inputs.min_size_mm, "min_size_mm", positive=True, max_abs=1e6)
            _strict_real_tb(contact_inputs.max_size_mm, "max_size_mm", positive=True, max_abs=1e6)
            tol = _crown._validate_finite_float(
                "contact_tolerance_mm", contact_inputs.contact_tolerance_mm, min_value=0.0, strict_min=False
            )
            min_sz = _crown._validate_finite_float(
                "min_size_mm", contact_inputs.min_size_mm, min_value=0.0, strict_min=True
            )
            max_sz = _crown._validate_finite_float(
                "max_size_mm", contact_inputs.max_size_mm, min_value=0.0, strict_min=True
            )
            if not (min_sz < max_sz):
                raise CrownError(f"min_size_mm ({min_sz}) must be strictly less than max_size_mm ({max_sz})")

            crown_v, crown_f, crown_qc = _crown._load_and_validate_mesh_role(
                contact_inputs.crown_mesh_path, role="crown", min_size_mm=min_sz, max_size_mm=max_sz
            )
            opp_v, opp_f, opp_qc = _crown._load_and_validate_mesh_role(
                contact_inputs.opposing_mesh_path, role="opposing", min_size_mm=min_sz, max_size_mm=max_sz
            )
            crown_v = np.array(crown_v, dtype=np.float64, copy=True)
            crown_f = np.array(crown_f, dtype=np.int64, copy=True)
            crown_v.setflags(write=False)
            crown_f.setflags(write=False)
            input_contacts_mesh_digest = _mesh_digest(crown_v, crown_f)
            opp_digest = _mesh_digest(opp_v, opp_f)
            input_occ = _crown._compute_contact_validated(crown_v, crown_f, opp_v, opp_f, tol)
            input_contacts = CrownAnalysisResult(
                crown_vertices=crown_v,
                crown_faces=crown_f,
                spec=None,
                occlusal_contact=input_occ,
                mesial_contact=None,
                distal_contact=None,
                qc_reports={
                    "crown": crown_qc,
                    "opposing": opp_qc,
                    "stage": "input_crown",
                    "crown_mesh_digest": input_contacts_mesh_digest,
                    "opposing_mesh_digest": opp_digest,
                },
                frame="CBCT_LPS",
            )
            contacts = input_contacts
            contacts_stage = "input_crown"
            contacts_mesh_digest = input_contacts_mesh_digest
            contacts_certified_for_final_crown = True
            opp_context = (opp_v, opp_f, opp_qc, opp_digest, tol)
        except (CrownError, CrownTiBaseError) as exc:
            raise ProstheticError(f"Crown contact analysis failed: {exc}") from exc

    crown_tibase = None
    tb = inputs.tibase
    if tb is not None:
        if not isinstance(tb, CrownTiBaseInputs):
            raise ProstheticError("Ti-base stage requires CrownTiBaseInputs")
        try:
            tb_params = load_crown_tibase_params(
                tibase_preset_path, gap_mm=inputs.cement_spacer_mm, backend=tb.backend, chimney_reach=tb.chimney_reach,
                min_thickness_mm=tb.min_thickness_mm, screw_channel_enabled=tb.screw_channel_enabled,
            )
            crown_tibase = build_crown_on_tibase(
                tb.crown_vertices_lps, tb.crown_faces, tb.tibase_vertices_lps, tb.tibase_faces,
                axis_lps=tb.axis_lps, axis_origin_lps=tb.axis_origin_lps, params=tb_params, screw_channel=tb.screw_channel,
            )
        except CrownTiBaseError as exc:
            raise ProstheticError(f"Crown on Ti-base (WP-B) failed: {exc}") from exc
        final_crown_mesh_digest = _mesh_digest(crown_tibase.vertices_lps, crown_tibase.faces)
        pipeline_warnings.extend(crown_tibase.warnings)

        # Recheck final carved Ti-base outer surface against opposing context (supporting through-holes).
        # Never pair a stale positive pre-Ti-base input clearance with a colliding or uncertified final crown!
        if opp_context is not None and input_contacts is not None:
            opp_v, opp_f, opp_qc, opp_digest, tol = opp_context
            try:
                final_v, final_f, final_qc = _validate_closed_arbitrary_genus_mesh(
                    crown_tibase.vertices_lps, crown_tibase.faces, role="final_crown_tibase",
                    min_size_mm=min_sz, max_size_mm=max_sz,
                )
                # V2-130 P3-1: contacts own an independent read-only copy (no shared writable buffer with
                # crown_tibase.vertices_lps), so in-place edits can never silently desync the bound digest.
                final_v = np.array(final_v, dtype=np.float64, copy=True)
                final_f = np.array(final_f, dtype=np.int64, copy=True)
                final_v.setflags(write=False)
                final_f.setflags(write=False)
                if _mesh_digest(final_v, final_f) != final_crown_mesh_digest:
                    raise CrownError("final crown digest mismatch after validation copy")
                final_occ = _crown._compute_contact_validated(final_v, final_f, opp_v, opp_f, tol)
                input_occ = input_contacts.occlusal_contact
                contacts = CrownAnalysisResult(
                    crown_vertices=final_v,
                    crown_faces=final_f,
                    spec=None,
                    occlusal_contact=final_occ,
                    mesial_contact=None,
                    distal_contact=None,
                    qc_reports={
                        "crown": final_qc,
                        "opposing": opp_qc,
                        "stage": "final_crown_tibase",
                        "crown_mesh_digest": final_crown_mesh_digest,
                        "input_crown_mesh_digest": input_contacts_mesh_digest,
                        "opposing_mesh_digest": opp_digest,
                        "input_occlusal_min_signed_distance_mm": (
                            None if input_occ is None else float(input_occ.min_signed_distance_mm)
                        ),
                        "input_occlusal_penetrating": (
                            None if input_occ is None else bool(input_occ.penetrating)
                        ),
                    },
                    frame="CBCT_LPS",
                )
                contacts_stage = "final_crown_tibase"
                contacts_mesh_digest = final_crown_mesh_digest
                contacts_certified_for_final_crown = True
                if final_occ.penetrating:
                    in_gap = float(input_occ.min_signed_distance_mm) if input_occ is not None else float("nan")
                    pipeline_warnings.append(
                        f"final_crown_collision_detected: mão sau Ti-base xuyên răng đối "
                        f"{final_occ.max_penetration_mm:.4f} mm (khe đầu vào trước Ti-base={in_gap:+.4f} mm); "
                        f"cần bác sĩ duyệt"
                    )
            except (CrownError, MeshError, ValueError, TypeError) as exc:
                contacts = None
                contacts_stage = "unknown"
                contacts_mesh_digest = None
                contacts_certified_for_final_crown = False
                pipeline_warnings.append(
                    f"final_crown_contacts_uncertified: không chứng nhận được khoảng hở trên mão sau Ti-base "
                    f"({exc}); đặt contacts=None (fail closed)"
                )

    return ProstheticResult(
        margin=margin,
        crown_bottom=bottom,
        contacts=contacts,
        crown_tibase=crown_tibase,
        input_contacts=input_contacts,
        contacts_stage=contacts_stage,
        contacts_mesh_digest=contacts_mesh_digest,
        input_contacts_mesh_digest=input_contacts_mesh_digest,
        final_crown_mesh_digest=final_crown_mesh_digest,
        contacts_certified_for_final_crown=contacts_certified_for_final_crown,
        warnings=tuple(pipeline_warnings),
    )
