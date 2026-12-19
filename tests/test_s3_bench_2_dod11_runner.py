# -*- coding: utf-8 -*-
"""Tests for S3-BENCH-2-DOD11-RUNNER (scripts/bench_dibix_implant_dod11.py)."""
from __future__ import annotations

import ast
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from typing import Any, Dict

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "bench_dibix_implant_dod11.py"
TEST_PATH = Path(__file__).resolve()


def _load_runner_module():
    spec = importlib.util.spec_from_file_location("bench_dibix_implant_dod11", str(SCRIPT_PATH))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["bench_dibix_implant_dod11"] = mod
    spec.loader.exec_module(mod)
    return mod


runner = _load_runner_module()

_FORBIDDEN_IMPORTS = frozenset(
    {
        "PyQt5",
        "PyQt6",
        "PySide2",
        "PySide6",
        "qt",
        "slicer",
        "urllib",
        "http",
        "requests",
        "socket",
        "ssl",
        "ftplib",
        "smtplib",
        "httpx",
        "aiohttp",
    }
)


def _sample_measured_payload(
    *,
    evidence_tier: str = "SYNTHETIC_UNIT",
    bvh_backend: str = "python_kdtree",
    selfint_backend: str = "numpy",
    insertion_backend: str = "numpy",
    sdf_backend: str = "numpy",
    iso_method: str = "marching_tets",
) -> Dict[str, Any]:
    return {
        "schema_version": runner.SCHEMA_VERSION,
        "generated_at_utc": "2026-12-19T04:10:00Z",
        "evidence_tier": evidence_tier,
        "clinical_clearance": False,
        "bsr_parity_verified": False,
        "requires_doctor_confirmation": True,
        "approval_implied": False,
        "review_status": "draft",
        "frame": "CBCT_LPS",
        "units": "mm",
        "status_note": runner.STATUS_NOTE,
        "run_config": {
            "mode": "synthetic" if evidence_tier == "SYNTHETIC_UNIT" else "real_bundles",
            "cases_requested": ["synthetic_box_arch"],
            "spacing_mm": 0.38,
            "spacing_profile": "preview",
            "native_cpp_requested": "auto",
        },
        "environment": {
            "os_name": "macos",
            "platform_system": "Darwin",
            "os_release": "25.0.0",
            "arch": "arm64",
            "python_version": "3.11.0",
            "numpy_version": "2.0.0",
            "scipy_version": "1.14.0",
            "vtk_available": False,
            "vtk_version": None,
            "native_cpp_bvh_available": bvh_backend == "cpp_bvh",
            "cpu_count": 8,
            "ram_gb": 16.0,
        },
        "backend": {
            "native_cpp_requested": "auto",
            "native_cpp_bvh_available": bvh_backend == "cpp_bvh",
            "bvh_backend": bvh_backend,
            "guide_pipeline_bvh_wired": False,
            "selfint_broadphase_backend": selfint_backend,
            "insertion_backend_default": insertion_backend,
            "sdf_backend_observed": [sdf_backend],
            "iso_method_observed": [iso_method],
        },
        "cases": [
            {
                "case_key": "synthetic_box_arch",
                "jaw": "upper",
                "status": "MEASURED",
                "error_reason": None,
                "evidence_tier": evidence_tier,
                "spacing_mm": 0.38,
                "active_backends": {
                    "bvh_backend": bvh_backend,
                    "selfint_backend": selfint_backend,
                    "insertion_backend": insertion_backend,
                    "sdf_backend": sdf_backend,
                    "iso_method": iso_method,
                },
                "timings_s": {
                    "bundle_load_s": 0.01,
                    "ios_closure_s": 0.02,
                    "guide_body_build_s": 1.25,
                    "selfint_qc_s": 0.15,
                    "total_pipeline_s": 1.5,
                    "pipeline_call_s": 1.3,
                    "insertion_check_s": 0.01,
                    "sleeve_check_s": 0.02,
                    "bvh_probe_s": 0.01,
                },
                "metrology": {
                    "guide_vertices": 100,
                    "guide_faces": 200,
                    "min_wall_thickness_mm": 2.0,
                    "self_intersections_count": 0,
                    "coplanar_overlaps_count": 4,
                    "watertight_manifold_ok": True,
                    "n_components": 1,
                    "volume_mm3": 120.5,
                    "sleeve_count": 1,
                },
                "bsr_comparison": runner._empty_bsr_comparison(),
            }
        ],
        "summary": {
            "cases_total": 1,
            "cases_measured": 1,
            "cases_blocked": 0,
            "all_measured_watertight_manifold": True,
            "total_wall_s": 1.5,
        },
    }


def test_python39_ast_and_no_forbidden_imports_or_bare_except() -> None:
    for path in (SCRIPT_PATH, TEST_PATH):
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(path), feature_version=(3, 9))
        if path == SCRIPT_PATH:
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top = alias.name.split(".", 1)[0]
                        assert top not in _FORBIDDEN_IMPORTS, f"Forbidden import: {alias.name}"
                elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                    top = node.module.split(".", 1)[0]
                    assert top not in _FORBIDDEN_IMPORTS, f"Forbidden import from: {node.module}"
                elif isinstance(node, ast.ExceptHandler):
                    assert node.type is not None, "Bare except clause is forbidden"
                    if len(node.body) == 1 and isinstance(node.body[0], ast.Pass):
                        caught = node.type.elts if isinstance(node.type, ast.Tuple) else [node.type]
                        for item in caught:
                            assert not (isinstance(item, ast.Name) and item.id in ("Exception", "BaseException"))


def test_portability_and_windows_readiness_clean() -> None:
    env = {**os.environ, "PYTHONUTF8": "1"}
    port_proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "check_portability.py"), str(SCRIPT_PATH), str(TEST_PATH)],
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert port_proc.returncode == 0, port_proc.stdout + port_proc.stderr

    win_proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "check_windows_readiness.py"),
            "--strict",
            str(SCRIPT_PATH),
            str(TEST_PATH),
        ],
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert win_proc.returncode == 0, win_proc.stdout + win_proc.stderr


def test_out_dir_rejects_symlinks_reparse_and_bad_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    real_dir = tmp_path / "real_out"
    real_dir.mkdir()
    link_dir = tmp_path / "link_out"
    try:
        link_dir.symlink_to(real_dir, target_is_directory=True)
    except OSError:
        pytest.skip("symlinks not permitted in this environment")

    with pytest.raises(ValueError, match="symlink|reparse"):
        runner.validate_and_prepare_out_dir(link_dir)

    with pytest.raises(ValueError, match="symlink|reparse"):
        runner.validate_and_prepare_out_dir(link_dir / "nested")

    with pytest.raises(ValueError, match=r"parent-traversal|\.\."):
        runner.validate_and_prepare_out_dir(str(link_dir) + "/../escaped")

    for dotdot in ("..", "foo/../bar", "foo\\..\\bar", "~" + "/../bar"):
        with pytest.raises(ValueError, match=r"parent-traversal|\.\."):
            runner.validate_and_prepare_out_dir(dotdot)

    regular_file = tmp_path / "not_a_dir.txt"
    regular_file.write_text("x", encoding="utf-8")
    with pytest.raises(ValueError, match="not a directory"):
        runner.validate_and_prepare_out_dir(regular_file)
    with pytest.raises(ValueError, match="not a directory"):
        runner.validate_and_prepare_out_dir(regular_file / "nested")

    with pytest.raises(ValueError, match="non-empty|NUL"):
        runner.validate_and_prepare_out_dir("bad\x00path")

    # Symlink target JSON/MD files, dangling symlinks, and directory targets must all be refused.
    json_target = tmp_path / "secret.json"
    json_target.write_text("{}", encoding="utf-8")
    (real_dir / runner.JSON_FILENAME).symlink_to(json_target)
    with pytest.raises(ValueError, match="symlink|reparse"):
        runner.validate_and_prepare_out_dir(real_dir)
    (real_dir / runner.JSON_FILENAME).unlink()

    (real_dir / runner.MD_FILENAME).symlink_to(tmp_path / "does_not_exist.md")
    with pytest.raises(ValueError, match="symlink|reparse"):
        runner.validate_and_prepare_out_dir(real_dir)
    (real_dir / runner.MD_FILENAME).unlink()

    (real_dir / runner.JSON_FILENAME).mkdir()
    with pytest.raises(ValueError, match="not a regular file"):
        runner.validate_and_prepare_out_dir(real_dir)
    (real_dir / runner.JSON_FILENAME).rmdir()

    # atomic_write_text must independently reject .., symlink parent dirs, and symlink target files.
    with pytest.raises(ValueError, match=r"parent-traversal|\.\."):
        runner.atomic_write_text(Path(str(real_dir) + "/../out.json"), "{}\n")
    with pytest.raises(ValueError, match="symlink|reparse"):
        runner.atomic_write_text(link_dir / "out.json", "{}\n")
    sym_file = real_dir / "sym_out.json"
    sym_file.symlink_to(json_target)
    with pytest.raises(ValueError, match="symlink|reparse"):
        runner.atomic_write_text(sym_file, "{}\n")

    if sys.platform == "darwin" and Path("/tmp").is_symlink():
        with pytest.raises(ValueError, match="symlink|reparse"):
            runner.validate_and_prepare_out_dir("/tmp")

    # Simulated Windows FILE_ATTRIBUTE_REPARSE_POINT and st_reparse_tag must both be rejected.
    fake_stat = SimpleNamespace(st_mode=0o040755, st_file_attributes=runner._FILE_ATTRIBUTE_REPARSE_POINT)
    fake_tag_stat = SimpleNamespace(st_mode=0o040755, st_file_attributes=0, st_reparse_tag=0xA000000C)
    monkeypatch.setattr(runner.sys, "platform", "win32")
    assert runner._is_symlink_or_reparse(fake_stat) is True
    assert runner._is_symlink_or_reparse(fake_tag_stat) is True


def test_atomic_write_text_uses_retry_and_cleans_tmp_on_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = []
    orig_replace = runner.atomic_io.atomic_replace_with_retry

    def spy_replace(src: Path, dst: Path, **kwargs: Any) -> Path:
        calls.append((Path(src), Path(dst)))
        return orig_replace(src, dst, **kwargs)

    monkeypatch.setattr(runner.atomic_io, "atomic_replace_with_retry", spy_replace)
    dst = tmp_path / "artifact.json"
    runner.atomic_write_text(dst, '{"ok": true}\n')
    assert dst.read_text(encoding="utf-8") == '{"ok": true}\n'
    assert len(calls) == 1
    assert calls[0][1] == dst

    def boom_replace(src: Path, dst: Path, **kwargs: Any) -> Path:
        raise OSError("simulated disk error")

    monkeypatch.setattr(runner.atomic_io, "atomic_replace_with_retry", boom_replace)
    with pytest.raises(OSError, match="simulated disk error"):
        runner.atomic_write_text(tmp_path / "fail.json", "{}\n")
    leftover_tmp = [p for p in tmp_path.iterdir() if p.suffix == ".tmp"]
    assert leftover_tmp == []

    # 2-phase write preserves existing JSON if staging MD fails, leaving zero .tmp files.
    out_json = tmp_path / runner.JSON_FILENAME
    out_md = tmp_path / runner.MD_FILENAME
    out_json.write_text('{"prev": true}\n', encoding="utf-8")
    orig_write_tmp = runner._write_temp_utf8
    seen = []

    def fail_second_tmp(parent: Path, stem: str, content: str) -> Path:
        seen.append(stem)
        if len(seen) == 2:
            raise OSError("disk full on md")
        return orig_write_tmp(parent, stem, content)

    monkeypatch.setattr(runner, "_write_temp_utf8", fail_second_tmp)
    with pytest.raises(OSError, match="disk full on md"):
        runner._write_outputs_atomically(tmp_path, [(out_json, '{"new": true}\n'), (out_md, "# new\n")])
    assert out_json.read_text(encoding="utf-8") == '{"prev": true}\n'
    assert not out_md.exists()
    assert [p for p in tmp_path.iterdir() if p.suffix == ".tmp"] == []

    out_json.write_text('{"prev": true}\n', encoding="utf-8")
    out_md.write_text("# prev\n", encoding="utf-8")
    monkeypatch.setattr(runner, "_write_temp_utf8", orig_write_tmp)
    replace_count = []

    def fail_second_replace(src: Path, dst: Path, **kwargs: Any) -> Path:
        replace_count.append(dst.name)
        if len(replace_count) == 2:
            raise OSError("simulated replace error")
        return orig_replace(src, dst, **kwargs)

    monkeypatch.setattr(runner.atomic_io, "atomic_replace_with_retry", fail_second_replace)
    with pytest.raises(OSError, match="simulated replace error"):
        runner._write_outputs_atomically(tmp_path, [(out_json, '{"v2": true}\n'), (out_md, "# v2\n")])
    assert out_json.read_text(encoding="utf-8") == '{"prev": true}\n'
    assert out_md.read_text(encoding="utf-8") == "# prev\n"
    assert [p for p in tmp_path.iterdir() if p.suffix == ".tmp"] == []

    # Rollback also removes a newly created first file when replacing the second fails.
    fresh_dir = tmp_path / "fresh_pair"
    fresh_dir.mkdir()
    fresh_json = fresh_dir / runner.JSON_FILENAME
    fresh_md = fresh_dir / runner.MD_FILENAME
    replace_count.clear()
    with pytest.raises(OSError, match="simulated replace error"):
        runner._write_outputs_atomically(fresh_dir, [(fresh_json, '{"v2": true}\n'), (fresh_md, "# v2\n")])
    assert not fresh_json.exists()
    assert not fresh_md.exists()
    assert [p for p in fresh_dir.iterdir() if p.suffix == ".tmp"] == []


def test_cli_validation_and_native_cpp_resolution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    assert runner.resolve_bvh_backend("auto", True) == "cpp_bvh"
    assert runner.resolve_bvh_backend("auto", False) == "python_kdtree"
    assert runner.resolve_bvh_backend("off", True) == "python_kdtree"
    assert runner.resolve_bvh_backend("on", True) == "cpp_bvh"
    with pytest.raises(RuntimeError, match="NATIVE_CPP_BVH_UNAVAILABLE"):
        runner.resolve_bvh_backend("on", False)

    assert runner.resolve_evidence_tier("synthetic", "macos") == "SYNTHETIC_UNIT"
    assert runner.resolve_evidence_tier("real_bundles", "macos") == "REAL_BUNDLE_MACOS_PYTHON"
    assert runner.resolve_evidence_tier("real_bundles", "windows") == "REAL_BUNDLE_WINDOWS"
    assert runner.resolve_evidence_tier("real_bundles", "linux") == "REAL_BUNDLE_LINUX_PYTHON"
    assert runner.resolve_evidence_tier("real_bundles", "unknown") == "REAL_BUNDLE_UNKNOWN_PYTHON"

    # Combining --synthetic and --cases fails closed.
    rc = runner.main(["--synthetic", "--cases", "real_lower", "--out-dir", str(tmp_path / "a")])
    assert rc == 2

    # Explicit empty --cases must fail closed instead of defaulting to real_lower,real_upper.
    rc = runner.main(["--cases", "", "--out-dir", str(tmp_path / "empty_cases")])
    assert rc == 2

    # Invalid case key rejected without echoing raw input.
    capsys.readouterr()
    rc = runner.main(["--cases", "clinic_lower_0123", "--out-dir", str(tmp_path / "b")])
    assert rc == 2
    assert "clinic_lower_0123" not in capsys.readouterr().err

    # Invalid spacings rejected.
    for bad_spacing in ("0", "-0.5", "nan", "inf", "5.0"):
        rc = runner.main(["--synthetic", "--spacing-mm", bad_spacing, "--out-dir", str(tmp_path / "c")])
        assert rc == 2

    # --native-cpp on fails closed when native BVH library is unavailable without creating out-dir.
    monkeypatch.setattr(runner._bvh_native, "bvh_available", lambda: False)
    missing_out = tmp_path / "d_should_not_exist"
    rc = runner.main(["--synthetic", "--native-cpp", "on", "--out-dir", str(missing_out)])
    assert rc == 2
    assert not missing_out.exists()

    # OSError in main() must not echo raw filesystem paths to stderr.
    secret_path = "/" + "Users" + "/" + "secret_person" + "/" + "scan.json"

    def boom_oserror(**kwargs: Any) -> Any:
        raise PermissionError(13, "Permission denied", secret_path)

    capsys.readouterr()
    monkeypatch.setattr(runner, "run_benchmark", boom_oserror)
    rc = runner.main(["--synthetic", "--out-dir", str(tmp_path / "e")])
    assert rc == 2
    err_text = capsys.readouterr().err
    assert "secret_person" not in err_text
    assert secret_path not in err_text


def test_cpp_bvh_probe_calls_native_kernel_when_active(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    called = {}

    def fake_batch(v: np.ndarray, f: np.ndarray, q: np.ndarray, max_dist: float, *, n_threads: int = 0) -> np.ndarray:
        called["n_v"] = int(len(v))
        called["n_f"] = int(len(f))
        called["n_q"] = int(len(q))
        called["max_dist"] = float(max_dist)
        called["n_threads"] = int(n_threads)
        return np.zeros((len(q),), dtype=np.float64)

    monkeypatch.setattr(runner._bvh_native, "batch_unsigned_distance", fake_batch)
    v, f = runner._build_synthetic_box_mesh((2.0, 2.0, 2.0))
    elapsed = runner._run_bvh_distance_probe(v, f, "cpp_bvh")
    assert elapsed >= 0.0
    assert called["n_v"] == 8 and called["n_f"] == 12 and called["n_q"] == 8
    assert called["max_dist"] > 0.0

    # If cpp_bvh fails at runtime inside _collect_guide_metrology, it fails closed (no KDTree fallback).
    fake_stl = tmp_path / "probe.stl"
    runner.mesh_io.write_stl_binary(fake_stl, v, f, note="ESTIMATED")
    fake_result = SimpleNamespace(
        guide=SimpleNamespace(body=SimpleNamespace(checks={"sdf_backend": "numpy", "iso_method": "marching_tets"})),
        stl_path=fake_stl,
        metadata={"min_thickness_mm": 2.0, "insertion": {"backend": "numpy"}, "sleeves": [{}], "timings_s": {}},
    )

    def boom_probe(*args: Any, **kwargs: Any) -> float:
        raise runner._bvh_native.BVHUnavailableError("native crash")

    monkeypatch.setattr(runner, "_run_bvh_distance_probe", boom_probe)
    with pytest.raises(RuntimeError, match="NATIVE_CPP_BVH_PROBE_FAILED"):
        runner._collect_guide_metrology(
            result=fake_result,
            case_key="synthetic_box_arch",
            jaw="upper",
            evidence_tier="SYNTHETIC_UNIT",
            spacing_mm=0.38,
            bvh_backend="cpp_bvh",
            selfint_backend_expected="numpy",
            bundle_load_s=0.01,
            pipeline_call_s=0.02,
            total_started=0.0,
        )

    # For python_kdtree, a failed optional probe records None instead of crashing or fabricating 0.
    rec = runner._collect_guide_metrology(
        result=fake_result,
        case_key="synthetic_box_arch",
        jaw="upper",
        evidence_tier="SYNTHETIC_UNIT",
        spacing_mm=0.38,
        bvh_backend="python_kdtree",
        selfint_backend_expected="numpy",
        bundle_load_s=0.01,
        pipeline_call_s=0.02,
        total_started=0.0,
    )
    assert rec["status"] == "MEASURED"
    assert rec["timings_s"]["bvh_probe_s"] is None

    # Missing sleeves metadata must report None (UNKNOWN), never fabricated 0.
    fake_result_no_sleeves = SimpleNamespace(
        guide=SimpleNamespace(body=SimpleNamespace(checks={"sdf_backend": "numpy", "iso_method": "marching_tets"})),
        stl_path=fake_stl,
        metadata={"min_thickness_mm": 2.0, "insertion": {"backend": "numpy"}, "timings_s": {}},
    )
    rec_no_sleeves = runner._collect_guide_metrology(
        result=fake_result_no_sleeves,
        case_key="synthetic_box_arch",
        jaw="upper",
        evidence_tier="SYNTHETIC_UNIT",
        spacing_mm=0.38,
        bvh_backend="python_kdtree",
        selfint_backend_expected="numpy",
        bundle_load_s=0.01,
        pipeline_call_s=0.02,
        total_started=0.0,
    )
    assert rec_no_sleeves["metrology"]["sleeve_count"] is None


def test_zero_phi_guard_and_pending_bsr_markdown(monkeypatch: pytest.MonkeyPatch) -> None:
    payload = _sample_measured_payload()
    runner._assert_honest_scorecard(payload)
    md = runner.render_markdown(payload)
    runner._assert_zero_phi_outputs(payload, md)
    assert runner.BSR_PENDING in md
    assert "Clinical clearance: `false`" in md
    assert "Blue Sky Plan parity verified: `false`" in md
    assert "`guide_pipeline` uses C++ BVH | `false`" in md
    assert "All measured watertight manifold: `true`" in md

    none_payload = _sample_measured_payload()
    none_payload["summary"]["all_measured_watertight_manifold"] = None
    assert "All measured watertight manifold: `UNKNOWN`" in runner.render_markdown(none_payload)

    # Every allowed error code & evidence tier must pass markdown zero-PHI validation.
    for tier in (
        "SYNTHETIC_UNIT",
        "REAL_BUNDLE_WINDOWS",
        "REAL_BUNDLE_MACOS_PYTHON",
        "REAL_BUNDLE_LINUX_PYTHON",
        "REAL_BUNDLE_UNKNOWN_PYTHON",
    ):
        for err_code in sorted(runner._ALLOWED_ERROR_CODES):
            bp = _sample_measured_payload(evidence_tier=tier)
            bp["cases"][0] = runner._make_blocked_case_record(
                case_key="real_lower",
                jaw="lower",
                evidence_tier=tier,
                spacing_mm=0.38,
                bvh_backend="python_kdtree",
                selfint_backend="numpy",
                error_code=err_code,
                bundle_load_s=0.01,
                total_pipeline_s=0.02,
            )
            runner._assert_zero_phi_outputs(bp, runner.render_markdown(bp))

    # Every BSR comparison slot must be strictly PENDING_LIVE_BSR_RUN (no guessed numbers).
    for key in runner.BSR_COMPARISON_FIELDS:
        assert payload["cases"][0]["bsr_comparison"][key] == runner.BSR_PENDING

    # Governance / BSR honesty guard rejects tampered flags or guessed numbers.
    tampered_clin = _sample_measured_payload()
    tampered_clin["clinical_clearance"] = True
    with pytest.raises(ValueError, match="draft/non-clinical"):
        runner._assert_honest_scorecard(tampered_clin)
    tampered_bvh = _sample_measured_payload()
    tampered_bvh["backend"]["guide_pipeline_bvh_wired"] = True
    with pytest.raises(ValueError, match="guide_pipeline_bvh_wired"):
        runner._assert_honest_scorecard(tampered_bvh)
    tampered_bsr = _sample_measured_payload()
    tampered_bsr["cases"][0]["bsr_comparison"]["total_pipeline_s"] = 12.3
    with pytest.raises(ValueError, match="PENDING_LIVE_BSR_RUN"):
        runner._assert_honest_scorecard(tampered_bsr)
    tampered_bsr_extra = _sample_measured_payload()
    tampered_bsr_extra["cases"][0]["bsr_comparison"]["hausdorff_mm"] = 0.12
    with pytest.raises(ValueError, match="PENDING_LIVE_BSR_RUN"):
        runner._assert_honest_scorecard(tampered_bsr_extra)
    tampered_note = _sample_measured_payload()
    tampered_note["status_note"] = "CLINICAL READY"
    with pytest.raises(ValueError, match="draft/non-clinical"):
        runner._assert_honest_scorecard(tampered_note)

    # Home path leak rejected (including Windows backslash form).
    bad_home = _sample_measured_payload()
    bad_home["status_note"] = str(Path.home())
    with pytest.raises(runner.phi_f06_guard.PhiF06GuardError):
        runner._assert_zero_phi_outputs(bad_home, md)

    fake_win_home = "C:" + "\\Users\\AliceSmith"
    monkeypatch.setattr(runner, "_safe_home_path_str", lambda: fake_win_home)
    win_leak_payload = _sample_measured_payload()
    win_leak_payload["status_note"] = fake_win_home.lower()
    with pytest.raises(runner.phi_f06_guard.PhiF06GuardError):
        runner._assert_zero_phi_outputs(win_leak_payload, md)
    monkeypatch.undo()

    # PHI/DICOM marker rejected in JSON and Markdown.
    bad_phi = _sample_measured_payload()
    bad_phi["status_note"] = "PatientName John Doe"
    with pytest.raises(runner.phi_f06_guard.PhiF06GuardError):
        runner._assert_zero_phi_outputs(bad_phi, md)
    with pytest.raises(runner.phi_f06_guard.PhiF06GuardError):
        runner._assert_zero_phi_outputs(payload, md + "\ncontact@clinic.org\n")
    with pytest.raises(runner.phi_f06_guard.PhiF06GuardError):
        runner._assert_zero_phi_outputs(payload, md + "\nPatientName Alice\n")
    for leaked_f06 in ("850 HU", "Misch D2", "Lekholm-Zarb D1", "Hounsfield 600"):
        with pytest.raises(runner.phi_f06_guard.PhiF06GuardError, match="F06_DENSITY_CLAIM_DETECTED"):
            runner._assert_zero_phi_outputs(payload, md + f"\n{leaked_f06}\n")

    # Case-insensitive username, COMPUTERNAME, and FQDN short hostname leaks rejected.
    monkeypatch.setenv("USER", "UniqueAuditUser")
    monkeypatch.setenv("COMPUTERNAME", "CLINICWS99")
    monkeypatch.setattr(runner.platform, "node", lambda: "DentalHost42.clinic.local")
    for leaked in ("uniqueaudituser", "clinicws99", "dentalhost42"):
        with pytest.raises(runner.phi_f06_guard.PhiF06GuardError):
            runner._assert_zero_phi_outputs(payload, md + f"\n{leaked}\n")

    # Explicit filesystem paths in markdown rejected (POSIX, drive, ~/, UNC).
    for leaked_path in (
        "/" + "Users" + "/" + "someone" + "/" + "scan.dcm",
        "/" + "var" + "/" + "tmp" + "/" + "scan.stl",
        "D:" + "/scans/lower.dcm",
        "~" + "/scans/lower.dcm",
        "\\\\fileserver\\share\\lower.dcm",
    ):
        with pytest.raises(runner.phi_f06_guard.PhiF06GuardError):
            runner._assert_zero_phi_outputs(payload, md + f"\n{leaked_path}\n")


def test_real_case_missing_bundle_fails_closed_honestly(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    slicer_dir = REPO_ROOT / "slicer" / "ImplantVN"
    if str(slicer_dir) not in sys.path:
        sys.path.insert(0, str(slicer_dir))
    from ImplantVNLib.logic import real_sample

    monkeypatch.setattr(real_sample, "real_bundle_dir", lambda key: tmp_path / "missing" / key)
    monkeypatch.setattr(real_sample, "external_samples_dir", lambda: None)

    out_dir = tmp_path / "out_missing"
    rc, payload, json_path, md_path = runner.run_benchmark(
        synthetic=False,
        cases=["real_lower", "real_upper"],
        spacing_mm=0.38,
        native_cpp="off",
        out_dir=out_dir,
    )
    assert rc == 1
    assert json_path.is_file() and md_path.is_file()
    runner.phi_f06_guard.validate_clean_nested_payload(payload, allow_iso_utc=True)
    assert payload["clinical_clearance"] is False
    assert payload["bsr_parity_verified"] is False
    assert payload["summary"]["cases_measured"] == 0
    assert payload["summary"]["cases_blocked"] == 2
    for rec in payload["cases"]:
        assert rec["status"] == "BLOCKED_FAIL_CLOSED"
        assert rec["error_reason"] == "REAL_BUNDLE_UNAVAILABLE"
        assert rec["bsr_comparison"]["status"] == runner.BSR_PENDING

    # Non-existent external_samples_dir must also yield REAL_BUNDLE_UNAVAILABLE.
    monkeypatch.setattr(real_sample, "external_samples_dir", lambda: tmp_path / "nope")
    rc2, payload2, _, _ = runner.run_benchmark(
        synthetic=False,
        cases=["real_lower"],
        spacing_mm=0.38,
        native_cpp="off",
        out_dir=tmp_path / "out_missing_ext",
    )
    assert rc2 == 1
    assert payload2["cases"][0]["error_reason"] == "REAL_BUNDLE_UNAVAILABLE"


def test_real_case_mocked_pipeline_merges_research_prepare_timing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    slicer_dir = REPO_ROOT / "slicer" / "ImplantVN"
    if str(slicer_dir) not in sys.path:
        sys.path.insert(0, str(slicer_dir))
    from ImplantVNLib.logic import real_sample, reg_step

    v, f = runner._build_synthetic_box_mesh((2.0, 2.0, 2.0))
    fake_stl = tmp_path / "fake.stl"
    runner.mesh_io.write_stl_binary(fake_stl, v, f, note="ESTIMATED")
    fake_bundle = SimpleNamespace(
        pathway="mandible",
        meshes=[SimpleNamespace(vertices_lps=v, faces=f)],
        masks={"mandible": np.ones((4, 4, 4), dtype=bool)},
        volume_affine_lps=np.eye(4, dtype=np.float64),
    )
    monkeypatch.setattr(real_sample, "real_bundle_dir", lambda key: tmp_path)
    (tmp_path / "manifest.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(real_sample, "get_real_bundle", lambda key: fake_bundle)
    monkeypatch.setattr(reg_step, "auto_mesh_index", lambda bundle: 0)
    monkeypatch.setattr(reg_step, "load_registration_preset", lambda: {})
    monkeypatch.setattr(
        reg_step,
        "propose_auto_registration",
        lambda b, idx, p: SimpleNamespace(transform_ios_to_cbct=np.eye(4), best_candidate=np.eye(4)),
    )
    monkeypatch.setattr(
        reg_step,
        "teeth_target_from_bundle",
        lambda b, p: (np.zeros((10, 3), dtype=np.float64), None, None),
    )
    monkeypatch.setattr(runner.gp, "occlusal_axis", lambda t, jaw: np.array([0.0, 0.0, 1.0]))
    monkeypatch.setattr(
        runner.gp,
        "find_arch_site",
        lambda t, prm, up: SimpleNamespace(center_lps=np.zeros(3), up_lps=up),
    )
    monkeypatch.setattr(runner.gp, "bone_crest_height", lambda m, a, s, w: 0.0)

    def fake_run_guide_from_pose(*args: Any, **kwargs: Any) -> Any:
        fake_body = SimpleNamespace(checks={"sdf_backend": "vtk", "iso_method": "flying_edges"})
        fake_guide = SimpleNamespace(body=fake_body)
        fake_meta = {
            "min_thickness_mm": 1.85,
            "insertion": {"backend": "vtk"},
            "sleeves": [{"id": 1}],
            "timings_s": {
                "research_prepare": 1.2,
                "ios_close": 0.3,
                "build": 2.5,
                "insertion": 0.1,
                "sleeve_model": 0.2,
            },
        }
        return SimpleNamespace(guide=fake_guide, stl_path=fake_stl, metadata=fake_meta)

    monkeypatch.setattr(runner.gp, "run_guide_from_pose", fake_run_guide_from_pose)
    monkeypatch.setattr(runner, "_os_label", lambda: "windows")
    monkeypatch.setattr(runner.mesh_selfint, "vtk_available", lambda: True)

    out_dir = tmp_path / "out_mock_real"
    rc, payload, _, _ = runner.run_benchmark(
        synthetic=False,
        cases=["real_lower"],
        spacing_mm=0.23,
        native_cpp="off",
        out_dir=out_dir,
    )
    assert rc == 0
    assert payload["evidence_tier"] == "REAL_BUNDLE_WINDOWS"
    assert payload["run_config"]["spacing_profile"] == "export"
    assert payload["backend"]["sdf_backend_observed"] == ["vtk"]
    assert payload["backend"]["iso_method_observed"] == ["flying_edges"]
    rec = payload["cases"][0]
    assert rec["status"] == "MEASURED"
    assert rec["timings_s"]["ios_closure_s"] == pytest.approx(1.5, abs=1e-6)
    assert rec["timings_s"]["guide_body_build_s"] == pytest.approx(2.5, abs=1e-6)
    assert rec["active_backends"]["insertion_backend"] == "vtk"
    assert rec["active_backends"]["selfint_backend"] == "numpy"
    assert rec["metrology"]["watertight_manifold_ok"] is True
    assert rec["metrology"]["sleeve_count"] == 1
    assert rec["metrology"]["volume_mm3"] == pytest.approx(64.0, abs=1e-3)

    # Non-rigid registration matrix must fail closed via frames.assert_rigid.
    monkeypatch.setattr(
        reg_step,
        "propose_auto_registration",
        lambda b, idx, p: SimpleNamespace(
            status="ESTIMATED", transform_ios_to_cbct=2.0 * np.eye(4), best_candidate=np.eye(4)
        ),
    )
    rc_nr, payload_nr, _, _ = runner.run_benchmark(
        synthetic=False,
        cases=["real_lower"],
        spacing_mm=0.23,
        native_cpp="off",
        out_dir=tmp_path / "out_non_rigid",
    )
    assert rc_nr == 1
    assert payload_nr["cases"][0]["status"] == "BLOCKED_FAIL_CLOSED"
    assert payload_nr["cases"][0]["error_reason"] == "REAL_BUNDLE_LOAD_ERROR"

    # Bool registration matrix must fail closed via frames.assert_rigid before float64 coercion.
    bool_eye = np.eye(4, dtype=bool)
    monkeypatch.setattr(
        reg_step,
        "propose_auto_registration",
        lambda b, idx, p: SimpleNamespace(
            status="ESTIMATED", transform_ios_to_cbct=bool_eye, best_candidate=np.eye(4)
        ),
    )
    rc_bool, payload_bool, _, _ = runner.run_benchmark(
        synthetic=False,
        cases=["real_lower"],
        spacing_mm=0.23,
        native_cpp="off",
        out_dir=tmp_path / "out_bool_pose",
    )
    assert rc_bool == 1
    assert payload_bool["cases"][0]["status"] == "BLOCKED_FAIL_CLOSED"
    assert payload_bool["cases"][0]["error_reason"] == "REAL_BUNDLE_LOAD_ERROR"

    # UNKNOWN registration with diagnostic-only best_candidate must NEVER be applied.
    monkeypatch.setattr(
        reg_step,
        "propose_auto_registration",
        lambda b, idx, p: SimpleNamespace(
            status="UNKNOWN", transform_ios_to_cbct=None, best_candidate=np.eye(4)
        ),
    )
    rc_unk, payload_unk, _, _ = runner.run_benchmark(
        synthetic=False,
        cases=["real_lower"],
        spacing_mm=0.23,
        native_cpp="off",
        out_dir=tmp_path / "out_unknown_reg",
    )
    assert rc_unk == 1
    assert payload_unk["cases"][0]["status"] == "BLOCKED_FAIL_CLOSED"
    assert payload_unk["cases"][0]["error_reason"] == "REGISTRATION_UNVERIFIED"

    # Mismatched bone mask affine must fail closed via assert_affine_matches.
    bad_bone = SimpleNamespace(data=np.ones((4, 4, 4), dtype=bool), affine=np.diag([2.0, 2.0, 2.0, 1.0]))
    bad_affine_bundle = SimpleNamespace(
        pathway="mandible",
        meshes=[SimpleNamespace(vertices_lps=v, faces=f)],
        masks={"mandible": bad_bone},
        volume_affine_lps=np.eye(4, dtype=np.float64),
    )
    monkeypatch.setattr(real_sample, "get_real_bundle", lambda key: bad_affine_bundle)
    monkeypatch.setattr(
        reg_step,
        "propose_auto_registration",
        lambda b, idx, p: SimpleNamespace(
            status="ESTIMATED", transform_ios_to_cbct=np.eye(4), best_candidate=np.eye(4)
        ),
    )
    rc_aff, payload_aff, _, _ = runner.run_benchmark(
        synthetic=False,
        cases=["real_lower"],
        spacing_mm=0.23,
        native_cpp="off",
        out_dir=tmp_path / "out_bad_affine",
    )
    assert rc_aff == 1
    assert payload_aff["cases"][0]["status"] == "BLOCKED_FAIL_CLOSED"
    assert payload_aff["cases"][0]["error_reason"] == "REAL_BUNDLE_LOAD_ERROR"


def test_cli_synthetic_end_to_end_zero_phi(tmp_path: Path) -> None:
    out_dir = tmp_path / "synthetic_cli_out"
    env = {**os.environ, "PYTHONUTF8": "1"}
    proc = subprocess.run(
        [
            sys.executable,
            str(SCRIPT_PATH),
            "--synthetic",
            "--spacing-mm",
            "0.45",
            "--native-cpp",
            "off",
            "--out-dir",
            str(out_dir),
        ],
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "[DOD11]" in proc.stdout

    json_path = out_dir / runner.JSON_FILENAME
    md_path = out_dir / runner.MD_FILENAME
    assert json_path.is_file() and md_path.is_file()

    payload = json.loads(json_path.read_text(encoding="utf-8"))
    markdown = md_path.read_text(encoding="utf-8")
    runner._assert_zero_phi_outputs(payload, markdown)

    assert payload["evidence_tier"] == "SYNTHETIC_UNIT"
    assert payload["clinical_clearance"] is False
    assert payload["bsr_parity_verified"] is False
    assert payload["requires_doctor_confirmation"] is True
    assert payload["approval_implied"] is False
    assert payload["backend"]["bvh_backend"] == "python_kdtree"
    assert payload["backend"]["guide_pipeline_bvh_wired"] is False
    assert payload["summary"]["cases_measured"] == 1
    assert payload["summary"]["cases_blocked"] == 0

    case = payload["cases"][0]
    assert case["status"] == "MEASURED"
    for key in (
        "bundle_load_s",
        "ios_closure_s",
        "guide_body_build_s",
        "selfint_qc_s",
        "total_pipeline_s",
    ):
        val = case["timings_s"][key]
        assert isinstance(val, (int, float)) and val >= 0.0

    met = case["metrology"]
    assert met["guide_vertices"] > 0
    assert met["guide_faces"] > 0
    assert met["min_wall_thickness_mm"] > 0.0
    assert met["self_intersections_count"] == 0
    assert isinstance(met["coplanar_overlaps_count"], int) and met["coplanar_overlaps_count"] >= 0
    assert met["watertight_manifold_ok"] is True
    assert met["volume_mm3"] > 0.0
    assert met["sleeve_count"] == 1

    assert runner.BSR_PENDING in markdown


def test_optional_real_bundles_smoke(tmp_path: Path) -> None:
    slicer_dir = REPO_ROOT / "slicer" / "ImplantVN"
    if str(slicer_dir) not in sys.path:
        sys.path.insert(0, str(slicer_dir))
    from ImplantVNLib.logic import real_sample

    if not real_sample.real_samples_available():
        pytest.skip("real demo bundles not available in this environment")

    out_dir = tmp_path / "real_cli_out"
    rc, payload, json_path, md_path = runner.run_benchmark(
        synthetic=False,
        cases=["real_lower", "real_upper"],
        spacing_mm=0.38,
        native_cpp="auto",
        out_dir=out_dir,
    )
    assert json_path.is_file() and md_path.is_file()
    runner.phi_f06_guard.validate_clean_nested_payload(payload, allow_iso_utc=True)
    assert payload["evidence_tier"] in ("REAL_BUNDLE_MACOS_PYTHON", "REAL_BUNDLE_WINDOWS", "REAL_BUNDLE_LINUX_PYTHON")
    assert payload["clinical_clearance"] is False
    assert payload["bsr_parity_verified"] is False
    assert rc in (0, 1)
