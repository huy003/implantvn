"""Synthetic prep and crown-chain probes through the Slicer bundle entry point."""
from __future__ import annotations

import json
import math
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from ivn.crown_bottom import closest_on_mesh
from ivn.mesh_io import write_stl_binary
from ivn.prosthetic import (
    DEFAULT_PRESET,
    CrownContactInputs,
    ProstheticError,
    ProstheticInputs,
    run_prosthetic_pipeline,
)
from tests.margin_line_meshes import revolve
from tests.test_crown_extra import _box_mesh

RADIUS_MM = 0.8
SLOPE = 0.15
N_SIDES = 72
MARGIN_Z_MM = 2.0
CEMENT_SPACER_MM = 0.2


@pytest.fixture
def prep() -> ProstheticInputs:
    # Two cones with a common convex equatorial ridge. The ends are capped.
    heights = np.linspace(0.0, 4.0, 65)
    profile = [(RADIUS_MM - SLOPE * abs(z - MARGIN_Z_MM), z) for z in heights]
    vertices, faces = revolve(np.array([(0.0, 0.0), *profile, (0.0, 4.0)]), N_SIDES)
    first_margin_vertex = 1 + 32 * N_SIDES
    ridge = vertices[first_margin_vertex:first_margin_vertex + N_SIDES]
    return ProstheticInputs(
        prep_vertices_lps=vertices,
        prep_faces=faces,
        control_points_lps=ridge[::9],
        axis_lps=np.array([0.0, 0.0, 1.0]),
        axis_origin_lps=np.array([0.0, 0.0, MARGIN_Z_MM]),
        cement_spacer_mm=CEMENT_SPACER_MM,
    )


@pytest.fixture
def demo_case(monkeypatch):
    extension = Path(__file__).resolve().parents[2] / "slicer" / "ImplantVN"
    monkeypatch.syspath_prepend(str(extension))
    from ImplantVNLib.logic import demo_case

    return demo_case


def test_demo_prosthetic_chain_measures_margin_intaglio_and_contact(prep, demo_case, tmp_path):
    pytest.importorskip("matplotlib")
    crown = tmp_path / "crown.stl"
    opposing = tmp_path / "opposing.stl"
    write_stl_binary(crown, *_box_mesh((-1, 1), (-1, 1), (0, 5)))
    write_stl_binary(opposing, *_box_mesh((-1, 1), (-1, 1), (7, 9)))
    contacts = CrownContactInputs(crown, opposing, contact_tolerance_mm=0.1, min_size_mm=1, max_size_mm=10)

    bundle = demo_case.build_demo_bundle("r46", tmp_path / "bundle", prosthetic_inputs=replace(prep, contacts=contacts))
    result = bundle.prosthetic_result
    assert result is not None
    assert result.status == "ESTIMATED"
    assert result.label == "RESEARCH ONLY"
    assert result.preset_source == "bsr_observed"
    assert result.requires_doctor_confirmation is True
    assert result.frame == "CBCT_LPS"

    # The polygonal finish line's exact perimeter and axial position.
    expected_perimeter = 2 * N_SIDES * RADIUS_MM * math.sin(math.pi / N_SIDES)
    assert result.margin.length_mm == pytest.approx(expected_perimeter, abs=1e-9)
    np.testing.assert_allclose(result.margin.points[:, 2], MARGIN_Z_MM, atol=1e-12)
    assert len(result.margin.V) > len(prep.prep_vertices_lps)
    assert result.crown_bottom.w_vertex.shape == (len(result.margin.V),)

    # On a facet midline, measure at w=0.5, 1.125 and 1.75 mm from the ridge.
    # With g=1, L=0.5 and c=-0.28, the closed-form target gaps are 0, 0.18*A and A.
    theta = math.pi / N_SIDES
    radial = np.array([math.cos(theta), math.sin(theta), 0.0])
    facet_slope = SLOPE * math.cos(theta)
    normal = radial + np.array([0.0, 0.0, facet_slope])
    normal /= np.linalg.norm(normal)
    dz = np.array([0.5, 1.125, 1.75]) / math.hypot(1.0, facet_slope)
    points = ((RADIUS_MM * math.cos(theta) - facet_slope * dz)[:, None] * radial)
    points[:, 2] = MARGIN_Z_MM + dz
    expected_gaps = np.array([0.0, 0.18 * CEMENT_SPACER_MM, CEMENT_SPACER_MM])
    iso_probes = points + expected_gaps[:, None] * normal
    surface = result.crown_bottom
    _, triangles, bary = closest_on_mesh(surface.vertices, surface.faces, iso_probes)
    measured = np.einsum("ni,nij->nj", bary, surface.vertices[surface.faces[triangles]])
    measured_gaps = (measured - points) @ normal
    np.testing.assert_allclose(measured_gaps, expected_gaps, atol=0.012, rtol=0)

    assert result.contacts is not None
    assert result.contacts.occlusal_contact.min_signed_distance_mm == pytest.approx(2.0)
    assert result.contacts.occlusal_contact.penetrating is False


@pytest.mark.parametrize("control_points", [None, np.empty((0, 3))])
def test_pipeline_requires_control_points(prep, control_points):
    with pytest.raises(ProstheticError, match="control_points"):
        run_prosthetic_pipeline(replace(prep, control_points_lps=control_points))


def test_pipeline_rejects_open_prep(prep):
    with pytest.raises(ProstheticError, match="mesh hở"):
        run_prosthetic_pipeline(replace(prep, prep_faces=prep.prep_faces[1:]))


def test_pipeline_requires_case_spacer_and_preset_bias(prep, tmp_path):
    with pytest.raises(ProstheticError, match="cement_spacer_mm"):
        run_prosthetic_pipeline(replace(prep, cement_spacer_mm=None))
    preset = json.loads(DEFAULT_PRESET.read_text(encoding="utf-8"))
    del preset["bsr_observations"]["crown_bottom"]["parameters"]["bias_c"]
    incomplete = tmp_path / "incomplete.json"
    incomplete.write_text(json.dumps(preset), encoding="utf-8")
    with pytest.raises(ProstheticError, match="bias_c"):
        run_prosthetic_pipeline(prep, preset_path=incomplete)


def test_demo_bundle_fails_closed_for_partial_prosthetic_trace(prep, demo_case, tmp_path):
    result = {"fdi_detected": 46, "selected_cand": SimpleNamespace(id="phantom")}
    trace = {"prosthetic_inputs": replace(prep, control_points_lps=None)}
    with pytest.raises(demo_case.DemoCaseError, match="control_points_lps"):
        demo_case.build_bundle_from_pipeline("r46", result, trace, None, out_dir=tmp_path)
    assert list(tmp_path.iterdir()) == []
