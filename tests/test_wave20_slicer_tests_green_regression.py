"""#188 WAVE20-SLICER-TESTS-GREEN regression probes (100% SYNTHETIC data, SYNTHETIC-REVIEWER-1).

Covers the four root causes behind the 42 ``slicer/ImplantVN/tests`` failures without weakening any
PHI / F06 / path / ReviewGraph gate:

1. Real-case ``DecisionConfig.version`` must be a slash-free label so ``KnowledgeBase.record_proposal``
   succeeds, while real paths ("/tmp/x", "a/b") and the old slashed label are still rejected.
2. Clinic intake-lock placeholder "Hồ sơ đang khóa QC tại máy." round-trips through save/load, while
   real Vietnamese names (Đặng / Dang / Nguyễn ...) are still rejected by the PHI guard.
3. EKB still rejects F06 Misch classes "D1".."D4" as candidate ids; "DOM1" is accepted.
   Dot-joined academic clinician titles ("PGS.TS. ") are accepted only in clinician fields.
4. Exact rim-clipped insertion footprint area: 4x4 rim over a 6x6 box end face -> 32 / 16 / 0.5.
"""
from __future__ import annotations

import ast
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

_REPO = Path(__file__).resolve().parents[1]
_EXT = _REPO / "slicer" / "ImplantVN"
for _p in (str(_EXT), str(_REPO)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ivn.decision import Candidate, Constraint, DecisionConfig, ImplantPlan, Objective, decide  # noqa: E402
from ivn.knowledge import KnowledgeBase  # noqa: E402
from ivn.knowledge.store import KnowledgeError  # noqa: E402
from ivn.phi_f06_guard import PhiF06GuardError, validate_clean_identifier  # noqa: E402

REVIEWER = "SYNTHETIC-REVIEWER-1"
REAL_PLAN = _EXT / "ImplantVNLib" / "logic" / "real_plan.py"
INTAKE_PLACEHOLDER = "Hồ sơ đang khóa QC tại máy."


def _guard_ok(text: str, **kw) -> bool:
    try:
        validate_clean_identifier(text, field_name="probe", max_len=4096, **kw)
        return True
    except PhiF06GuardError:
        return False


def _guard_code(text: str, **kw) -> str:
    with pytest.raises(PhiF06GuardError) as exc:
        validate_clean_identifier(text, field_name="probe", max_len=4096, **kw)
    return str(exc.value)


def _plan() -> ImplantPlan:
    return ImplantPlan("standard", 4.0, 10.0, (0.0, 0.0, 0.0), (0.0, 0.0, -1.0), "none")


def _cfg(version: str) -> DecisionConfig:
    return DecisionConfig(
        version=version,
        approved_by=REVIEWER,
        constraints=(Constraint("C-IAN", "clearance_ian_mm", ">=", 2.0, source="synthetic-test"),),
        objectives=(Objective("cost_mvnd", "min"),),
    )


def _record(tmp_path: Path, *, version: str = "SYNTH-1", cand_id: str = "P1") -> str:
    cand = Candidate(cand_id, _plan(), {"cost_mvnd": 10.0, "clearance_ian_mm": 3.0})
    cfg = _cfg(version)
    kb = KnowledgeBase(tmp_path / "ekb.jsonl")
    return kb.record_proposal(case_ref="SYNTH-CASE-1", site_fdi=46, candidates=[cand],
                              result=decide([cand], cfg), config=cfg)


# --------------------------------------------------------------------------------------------
# 1. Real-case DecisionConfig version label vs PHI_PATH_DETECTED
# --------------------------------------------------------------------------------------------
def _real_plan_versions() -> list:
    tree = ast.parse(REAL_PLAN.read_text(encoding="utf-8"))
    out = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "DecisionConfig":
            for kw in node.keywords:
                if kw.arg == "version":
                    assert isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str)
                    out.append(kw.value.value)
    return out


def test_real_plan_decision_config_version_is_slash_free_and_recordable(tmp_path):
    versions = _real_plan_versions()
    assert versions == ["real-case-approved-values-v1"]
    for v in versions:
        assert "/" not in v and "\\" not in v
        assert _guard_ok(v)
        assert _record(tmp_path / v, version=v)


@pytest.mark.parametrize("bad", ["real-case-approved-values/1", "/tmp/x", "a/b", "C:\\Users\\x", "~/x"])
def test_ekb_still_rejects_paths_in_config_version(tmp_path, bad):
    with pytest.raises(KnowledgeError):
        _record(tmp_path, version=bad)


@pytest.mark.parametrize("bad", ["/tmp/x", "a/b", "real-case-approved-values/1"])
def test_guard_still_reports_path_for_slashed_values(bad):
    assert _guard_code(bad).endswith("PHI_PATH_DETECTED")


@pytest.mark.parametrize("bad", ["123456789", "0.7999999999999999", "1.2345678.9"])
def test_guard_still_reports_long_digit_runs(bad):
    assert _guard_code(bad).endswith("LONG_DIGIT_RUN_DETECTED")


# Real-case Step 8: rejection reasons produced by the engine itself must be storable in EKB
# (found by scripts/slicer_v250_canal_consistency_check.py on real_lower: a canal violation of
# 0.799999999998962 mm and a None objective metric both crashed record_proposal).
_WALL = "min_bone_wall_effective_mm"


def _record_with(tmp_path: Path, metrics: dict, value: object, op: str = ">=") -> tuple:
    cand = Candidate("doctor-placed", _plan(), metrics)
    cfg = DecisionConfig(
        version="real-case-approved-values-v1", approved_by=REVIEWER,
        constraints=(Constraint("C-WALL-EFF", _WALL, op, value, source="synthetic-test"),),
        objectives=(Objective(_WALL, "max"),),
    )
    result = decide([cand], cfg)
    kb = KnowledgeBase(tmp_path / "ekb.jsonl")
    rid = kb.record_proposal(case_ref="SYNTH-CASE-1", site_fdi=46, candidates=[cand], result=result, config=cfg)
    return rid, result.rejected.get("doctor-placed", [])


@pytest.mark.parametrize("v,t,shown_v,shown_t", [
    (0.799999999998962, 1.5, "0.8", "1.5"),
    (-0.30000000000103566, 1.5, "-0.3", "1.5"),
    (1.4999999999, 1.5, "1.500000e+00 (sát ngưỡng, lệch dưới độ phân giải hiển thị)", "1.500000e+00"),
    (1.4999991, 1.5, "1.499999e+00", "1.500000e+00"),
    (1.49999, 1.5, "1.49999", "1.5"),
    (0.000123456789, 0.5, "1.23457e-04", "0.5"),
    (2.0, 2.5, "2.0", "2.5"),
    (1, 2, "1", "2"),
])
def test_constraint_violation_reason_is_ekb_safe(tmp_path, v, t, shown_v, shown_t):
    rid, reasons = _record_with(tmp_path, {_WALL: v}, t)
    assert rid and reasons == [f"C-WALL-EFF: {_WALL}={shown_v} vi phạm >= {shown_t}"]
    for r in reasons:
        assert _guard_ok(r)


def test_constraint_violation_large_integers_are_ekb_safe(tmp_path):
    rid, reasons = _record_with(tmp_path, {_WALL: 125000000}, 100000000, op="<=")
    assert rid and reasons == [f"C-WALL-EFF: {_WALL}=1.25e+08 vi phạm <= 1e+08"]


@pytest.mark.parametrize("bad", [None, True])
def test_non_numeric_objective_reason_is_ekb_safe(tmp_path, bad):
    cand = Candidate("doctor-placed", _plan(), {_WALL: bad})
    cfg = DecisionConfig(version="real-case-approved-values-v1", approved_by=REVIEWER, constraints=(),
                         objectives=(Objective(_WALL, "max"),))
    result = decide([cand], cfg)
    (msg,) = result.rejected["doctor-placed"]
    assert "phải là số hữu hạn" in msg and "/" not in msg and _guard_ok(msg)
    kb = KnowledgeBase(tmp_path / "ekb.jsonl")
    assert kb.record_proposal(case_ref="SYNTH-CASE-1", site_fdi=46, candidates=[cand], result=result, config=cfg)


# --------------------------------------------------------------------------------------------
# 2. Intake-lock placeholder vs Vietnamese person-name detection
# --------------------------------------------------------------------------------------------
@pytest.mark.parametrize("text", [
    INTAKE_PLACEHOLDER, "Hồ sơ đang khóa QC", "Đang khóa QC tại máy.", "hồ sơ đang chờ duyệt",
])
def test_progressive_dang_phrases_are_clean(text):
    assert _guard_ok(text)


@pytest.mark.parametrize("name", [
    "Đặng Khoa Nam", "Dang Khoa Nam", "Đặng Văn Khoa", "đặng khoa nam", "dang khoa nam",
    "Đặng Văn Minh", "Nguyễn Văn An", "nguyễn văn an", "Dang Van Minh", "DANG KHOA NAM",
    "Đằng Văn Minh", "Đang Văn Minh", "Đang Khoa Nam", "ĐANG VĂN MINH", "đang Văn Minh",
    "Hồ sơ Đặng Khoa Nam", "Hồ sơ Dang Khoa Nam", "Hồ sơ ĐANG khoa nam", "Hồ sơ đang_khoa_nam",
    "Hồ sơ đang-khoa-nam", "Hồ sơ đang. Khoa. Nam", "Hồ sơ Đặng Khoa Nam đang khóa QC",
])
def test_real_vietnamese_names_still_rejected(name):
    assert _guard_code(name).endswith("PHI_MARKER_DETECTED")


def test_clinic_intake_locked_session_roundtrip(tmp_path, monkeypatch):
    from ivn import mesh_io
    from ivn.geom import phantom
    from ImplantVNLib.logic.clinic_case_import import import_clinic_case
    from ImplantVNLib.logic.session_state import load_session, save_session
    from ImplantVNLib.logic.shell_logic import ShellSession
    from ImplantVNLib.ui.session_adapter import ShellSessionAdapter

    monkeypatch.setenv("IVN_CLINIC_CASE_DIR", str(tmp_path / "private-source"))
    folder = tmp_path / "synthetic-secret"
    phantom.write_phantom(folder, spacing=(1.5, 2., 2.5), noise_sd=0.0)
    ios = folder / "synthetic-secret.ply"
    mesh_io.write_mesh(ios, np.array([[0., 0., 0.], [32., 0., 0.], [0., 24., 0.], [0., 0., 12.]]),
                       np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]]))
    bundle = import_clinic_case(folder, ios, "upper", 16)
    session = ShellSession()
    session.load_real_bundle(bundle)
    adapter = ShellSessionAdapter(
        session, editor_provider=lambda: session.plan_edit, window_step_provider=lambda: None,
        actor_provider=lambda: "SYNTHETIC-REVIEWER", refresh=lambda: None, status=pytest.fail,
    )
    adapter.bind_case()
    session.gate.set_intake_blocked(["unstructured-private-text", str(bundle.out_dir)])
    path = tmp_path / "portable.ivnsess.json"
    adapter.panel.save(path)
    text = path.read_text(encoding="utf-8")
    assert INTAKE_PLACEHOLDER in text
    for marker in (str(tmp_path), "unstructured-private-text", "synthetic-secret"):
        assert marker not in text
    state = load_session(path)
    assert state.gate.is_intake_blocked
    assert list(state.gate._intake_block_reasons) == [INTAKE_PLACEHOLDER, INTAKE_PLACEHOLDER]
    # Second save/load cycle is a fixed point.
    path2 = tmp_path / "again.ivnsess.json"
    save_session(path2, state)
    assert list(load_session(path2).gate._intake_block_reasons) == [INTAKE_PLACEHOLDER] * 2


# --------------------------------------------------------------------------------------------
# 3. F06 Misch classes as candidate ids + clinician titles
# --------------------------------------------------------------------------------------------
@pytest.mark.parametrize("cid", ["D1", "D2", "D3", "D4", "d1", "D-2", "D 3", "D_4"])
def test_ekb_rejects_f06_misch_candidate_ids(tmp_path, cid):
    assert _guard_code(cid).endswith("F06_DENSITY_CLAIM_DETECTED")
    with pytest.raises(KnowledgeError):
        _record(tmp_path, cand_id=cid)


@pytest.mark.parametrize("cid", ["DOM1", "P1", "doctor-placed"])
def test_ekb_accepts_non_f06_candidate_ids(tmp_path, cid):
    assert _record(tmp_path, cand_id=cid)


@pytest.mark.parametrize("name", ["PGS.TS. Lê Đức Hải", "TS.BS. Phạm Mai Tài", "TS. BS. Trần Thị Ái Hương",
                                  "BS. Nguyễn Văn Minh"])
def test_clinician_title_chains_accepted_only_in_clinician_fields(name):
    assert _guard_ok(name, allow_clinician_title=True)
    assert not _guard_ok(name)


@pytest.mark.parametrize("name", ["BS.Nguyễn Văn Minh", "PGS.TS.Lê Đức Hải", "PGS..TS. Lê Đức Hải",
                                  "X.TS. Lê Văn An", "Nguyễn Văn Minh"])
def test_malformed_title_prefixes_still_rejected(name):
    assert not _guard_ok(name, allow_clinician_title=True)


# --------------------------------------------------------------------------------------------
# 4. Exact rim-clipped insertion footprint area (analytic)
# --------------------------------------------------------------------------------------------
def _box(h):
    hx, hy, hz = h
    V = np.array([[x, y, z] for x in (-hx, hx) for y in (-hy, hy) for z in (-hz, hz)], float)
    q = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    F = []
    for a, b, c, d in q:
        F += [(a, b, c), (a, c, d)]
    F = np.array(F)
    cen = V.mean(axis=0)
    for i, (a, b, c) in enumerate(F):
        if np.cross(V[b] - V[a], V[c] - V[a]) @ (V[a] - cen) < 0:
            F[i] = (a, c, b)
    return V, F


@pytest.mark.parametrize("z,jaw", [(1, "upper"), (-1, "lower")])
@pytest.mark.parametrize("half_u,half_v", [(2.0, 2.0), (1.0, 1.5)])
def test_rim_clipped_insertion_footprint_area(monkeypatch, z, jaw, half_u, half_v):
    from ImplantVNLib.logic import guide_export_step as step

    v, f = _box((3., 3., 1.))  # end faces are 6x6 = 36 mm^2, both larger than the rim
    rim = np.array([[-half_u, -half_v, 0.], [half_u, -half_v, 0.], [half_u, half_v, 0.], [-half_u, half_v, 0.]])

    def close(_factory, up, *_args):
        return NS(vertices=v, faces=f, site=NS(up_lps=np.asarray(up)), footprint_points_lps=rim,
                  extension_mm=2., report={"crop": {"plane_normal_source": "occlusal"}})

    monkeypatch.setattr(step.gp, "close_research_scan", close)
    monkeypatch.setattr(step.gp, "axis_point_at_surface", lambda *a: np.array([10., 2., 0.]))
    monkeypatch.setattr(step, "_close_fixed_direction", lambda v_, f_, site, *a: close(None, site.up_lps))
    x, y = np.meshgrid(np.arange(-20, 21), np.arange(-15, 16))
    teeth = np.column_stack([x.ravel(), y.ravel(), np.zeros(x.size)])
    plan = ImplantPlan("standard", 4, 10, (5., 2., 0.), (0., 0., z), "none")
    rim_area = (2 * half_u) * (2 * half_v)  # 16 for the 4x4 rim, 6 for the 2x3 rim
    result = step.measure_pose_insertion((v, f), plan, teeth, jaw, step.GuideOptions(), .5, .001)
    assert result.check.region_area_mm2 == pytest.approx(2 * rim_area, abs=1e-9)
    assert result.check.undercut_area_mm2 == pytest.approx(rim_area, abs=1e-9)
    assert result.check.fraction == pytest.approx(.5, abs=1e-12)
    assert result.check.direction == (0., 0., z)
    if (half_u, half_v) == (2.0, 2.0):
        assert result.check.region_area_mm2 == 32.0 and result.check.undercut_area_mm2 == 16.0


# --------------------------------------------------------------------------------------------
# R2 (AUDIT_WAVE20_SLICER_TESTS_GREEN P0-1 / P1-1 / P2-1): contract "1.0", DICOM hex-tag collisions,
# type-error branches.
# --------------------------------------------------------------------------------------------
import math  # noqa: E402

from ivn.decision.constraints import check as _check_constraint  # noqa: E402

_IAN = "clearance_ian_mm"
_DICOM_GROUPS = ("0002", "0008", "0010", "0012", "0016", "0018", "0020", "0028", "0032", "0038",
                 "0040", "0042", "3006")


def _reason(v: object, t: object, op: str = ">=") -> "str | None":
    cand = Candidate("P1", _plan(), {_IAN: v})
    return _check_constraint(cand, Constraint("C-IAN", _IAN, op, t, source="synthetic-test"))


def _record_reason(tmp_path: Path, v: object, t: object, op: str = ">=") -> tuple:
    cand = Candidate("P1", _plan(), {_IAN: v, "cost_mvnd": 10.0})
    cfg = DecisionConfig(version="SYNTH-1", approved_by=REVIEWER,
                         constraints=(Constraint("C-IAN", _IAN, op, t, source="synthetic-test"),),
                         objectives=(Objective("cost_mvnd", "min"),))
    result = decide([cand], cfg)
    kb = KnowledgeBase(tmp_path / "ekb.jsonl")
    rid = kb.record_proposal(case_ref="SYNTH-CASE-1", site_fdi=46, candidates=[cand], result=result, config=cfg)
    return rid, result.rejected.get("P1", [])


def test_contract_parity_integral_float_keeps_dot_zero(tmp_path):
    # tests/contracts/test_de01_decision_engine.py:56 expects "1.0" for clr=1.0
    assert _reason(1.0, 2.0) == f"C-IAN: {_IAN}=1.0 vi phạm >= 2.0"
    assert _reason(1.0, 2) == f"C-IAN: {_IAN}=1.0 vi phạm >= 2"
    assert _reason(123456.0, 999999.0) == f"C-IAN: {_IAN}=123456.0 vi phạm >= 999999.0"
    assert _reason(1234567.0, 9999999.0) == f"C-IAN: {_IAN}=1.23457e+06 vi phạm >= 1e+07"
    assert _reason(1234567, 9999999) == f"C-IAN: {_IAN}=1234567 vi phạm >= 9999999"
    assert _reason(12345678, 99999999) == f"C-IAN: {_IAN}=1.23457e+07 vi phạm >= 1e+08"
    rid, reasons = _record_reason(tmp_path, 1.0, 2.0)
    assert rid and reasons == [f"C-IAN: {_IAN}=1.0 vi phạm >= 2.0"]


@pytest.mark.parametrize("x", [1.00105, 0.0010038531, 2.0008123, 1.3006123, 30060010.0, 30060010, 0.00200081,
                               0.00100123, 1.0010500, 3006.0010])
def test_dicom_hex_tag_collision_pairs_are_ekb_safe(tmp_path, x):
    lo = math.nextafter(float(x), 0.0)
    for v, t, op in ((lo, x, ">="), (x, lo, "<="), (x, 2 * float(x) + 1, ">=")):
        msg = _reason(v, t, op)
        assert msg is not None and _guard_ok(msg), msg
    rid, reasons = _record_reason(tmp_path, lo, x)
    assert rid and len(reasons) == 1 and _guard_ok(reasons[0])


def _dicom_fuzz_values() -> list:
    import random

    rnd = random.Random(20261218)
    out: list = []
    for g in _DICOM_GROUPS:
        for e in ("0010", "0020", "1234", "0000", "9999", "0301", "1032", "0018"):
            for s in (f"1.{g}{e}", f"0.{g}{e}", f"0.0{g}{e}", f"0.00{g}{e}", f"{g}.{e}", f"2.{g}{e[:3]}",
                      f"{g[1:]}.{e}", f"9.{g}{e}1", f"1{g}{e}", f"-1.{g}{e}"):
                out.append(float(s))
            out.append(int(g + e))
    while len(out) < 10000:
        out.append(rnd.uniform(-1e3, 1e3) * 10 ** rnd.randint(-6, 6))
    return out


def test_dicom_prefix_fuzz_sweep_zero_guard_collisions(tmp_path):
    values = _dicom_fuzz_values()
    assert len(values) >= 10000
    n = 0
    for i, v in enumerate(values):
        lo = math.nextafter(float(v), 0.0)
        for vv, tt, op in ((lo, v, ">="), (v, lo, "<="), (v, 1.5, "=="), (v, float(v) + 1, ">=")):
            msg = _reason(vv, tt, op)
            if msg is None:
                continue
            n += 1
            assert _guard_ok(msg), msg
        if i % 500 == 0:  # strided end-to-end EKB writes keep the sweep fast
            rid, reasons = _record_reason(tmp_path / f"r{i}", lo, v)
            assert rid and all(_guard_ok(r) for r in reasons)
    assert n > 30000


@pytest.mark.parametrize("v,t,op,expected", [
    (True, 2.0, ">=", "C-IAN: clearance_ian_mm=True sai kiểu cho phép so sánh >= 2.0"),
    (True, 0.7999999999999999, ">=", "C-IAN: clearance_ian_mm=True sai kiểu cho phép so sánh >= 0.8"),
    (True, 0.7999999999999999, "==", "C-IAN: clearance_ian_mm=True sai kiểu (cần số hữu hạn cho == 0.8)"),
    (1.0, True, "==", "C-IAN: clearance_ian_mm=1.0 sai kiểu (cần bool cho == True)"),
    (0.7999999999999999, "ok", "==", "C-IAN: clearance_ian_mm=0.8 sai kiểu (cần chuỗi cho == 'ok')"),
    ("bad/path", 2.0, ">=", "C-IAN: clearance_ian_mm=<str> sai kiểu cho phép so sánh >= 2.0"),
    ("123456789", 2.0, "==", "C-IAN: clearance_ian_mm=<str> sai kiểu (cần số hữu hạn cho == 2.0)"),
    ("bad/path", "ok", "==", "C-IAN: clearance_ian_mm=<str> vi phạm == 'ok'"),
])
def test_type_error_branch_messages_are_ekb_safe(tmp_path, v, t, op, expected):
    msg = _reason(v, t, op)
    assert msg == expected and _guard_ok(msg)
    if type(v) is str:
        # The raw metric string itself is stored verbatim in the EKB candidate record, so the PHI gate still
        # (correctly) rejects that record; the rejection reason text adds nothing the gate would flag.
        if not _guard_ok(v):
            with pytest.raises(KnowledgeError):
                _record_reason(tmp_path, v, t, op)
            return
    rid, reasons = _record_reason(tmp_path, v, t, op)
    assert rid and reasons == [expected]
