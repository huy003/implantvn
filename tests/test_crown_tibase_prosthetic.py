"""WP-B nối vào ``run_prosthetic_pipeline`` (tầng tùy chọn): hành vi cũ không đổi khi thiếu Ti-base; fail-closed; nhãn."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from ivn.crown_tibase import ScrewChannelSpec
from ivn.prosthetic import CrownTiBaseInputs, ProstheticError, run_prosthetic_pipeline
from tests.crown_tibase_meshes import uv_sphere, z_cylinder
from tests.e2e.test_e2e_prosthetic import prep  # noqa: F401  (fixture)


def _tb_inputs(**kw):
    cv, cf = uv_sphere(5.0, [0, 0, 2.0], 24, 48)
    tv, tf = z_cylinder(2.0, 0.0, 4.0)
    base = dict(crown_vertices_lps=cv, crown_faces=cf, tibase_vertices_lps=tv, tibase_faces=tf, axis_lps=np.array([0.0, 0.0, 1.0]),
                axis_origin_lps=np.zeros(3), screw_channel=ScrewChannelSpec(2.5, 12.0, (0, 0, 6.0), (0, 0, 1.0)),
                chimney_reach="tibase_top")
    base.update(kw)
    return CrownTiBaseInputs(**base)


def test_stage_absent_keeps_old_behaviour(prep):  # noqa: F811
    res = run_prosthetic_pipeline(prep)
    assert res.crown_tibase is None and res.status == "ESTIMATED"


def test_stage_runs_and_is_labelled(prep):  # noqa: F811
    res = run_prosthetic_pipeline(replace(prep, tibase=_tb_inputs()))
    tb = res.crown_tibase
    assert tb is not None and tb.closed and tb.n_components == 1
    assert (tb.status, tb.label, tb.preset_source, tb.requires_doctor_confirmation) == ("ESTIMATED", "RESEARCH ONLY", "bsr_observed", True)
    assert res.requires_doctor_confirmation and res.label == "RESEARCH ONLY"
    assert tb.chimney["tibase_top_z"] == pytest.approx(4.0)


def test_stage_fail_closed(prep):  # noqa: F811
    with pytest.raises(ProstheticError, match="Ti-base"):
        run_prosthetic_pipeline(replace(prep, tibase=_tb_inputs(screw_channel=None)))  # kênh bật theo preset nhưng thiếu spec
    with pytest.raises(ProstheticError, match="Ti-base"):
        run_prosthetic_pipeline(replace(prep, tibase=_tb_inputs(backend="bogus")))
    with pytest.raises(ProstheticError):
        run_prosthetic_pipeline(replace(prep, tibase="not inputs"))
