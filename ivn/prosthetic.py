"""Research workflow for prep margin, crown intaglio, optional Ti-base crown (WP-B) and static contacts."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

from ivn.crown import CrownAnalysisResult, CrownError, analyze_crown_contacts
from ivn.crown_bottom import CrownBottomParams, CrownBottomResult, crown_bottom_from_margin
from ivn.crown_tibase import (
    DEFAULT_TIBASE_PRESET,
    CrownTiBaseError,
    CrownTiBaseResult,
    ScrewChannelSpec,
    build_crown_on_tibase,
    load_crown_tibase_params,
)
from ivn.margin_line import MarginLineResult, MarginParams, trace_margin_line
from ivn.mesh_qc import MeshError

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
    status: str = field(init=False, default="ESTIMATED")
    label: str = field(init=False, default="RESEARCH ONLY")
    preset_source: str = field(init=False, default=PRESET_SOURCE)
    requires_doctor_confirmation: bool = field(init=False, default=True)
    frame: str = field(init=False, default="CBCT_LPS")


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
    except (OSError, KeyError, TypeError, ValueError, MeshError) as exc:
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
    except MeshError as exc:
        raise ProstheticError(f"Margin tracing (K21) failed: {exc}") from exc

    try:
        bottom = crown_bottom_from_margin(margin, bottom_params)
    except MeshError as exc:
        raise ProstheticError(f"Crown bottom (K23) failed: {exc}") from exc

    contacts = None
    if contact_inputs is not None:
        try:
            contacts = analyze_crown_contacts(
                contact_inputs.crown_mesh_path,
                contact_inputs.opposing_mesh_path,
                contact_tolerance_mm=contact_inputs.contact_tolerance_mm,
                min_size_mm=contact_inputs.min_size_mm,
                max_size_mm=contact_inputs.max_size_mm,
            )
        except CrownError as exc:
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

    return ProstheticResult(margin=margin, crown_bottom=bottom, contacts=contacts, crown_tibase=crown_tibase)
