# -*- coding: utf-8 -*-
"""Tests for S3-BENCH-2-DOD11-RUNNER (scripts/bench_dibix_implant_dod11.py)."""
from __future__ import annotations

import ast
import importlib.util
import json
import math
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
                "geometry_comparison": runner._empty_geometry_comparison(),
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

    # Rollback failure on an existing pair must raise PairRollbackError (never silently swallow),
    # keep backups intact, avoid leaking absolute paths, and cause main() to return 2.
    rb_dir = tmp_path / "rollback_fail_existing"
    rb_dir.mkdir()
    rb_json = rb_dir / runner.JSON_FILENAME
    rb_md = rb_dir / runner.MD_FILENAME
    rb_json.write_text('{"prev": true}\n', encoding="utf-8")
    rb_md.write_text("# prev\n", encoding="utf-8")
    rb_calls = []

    def fail_second_and_rollback(src: Path, dst: Path, **kwargs: Any) -> Path:
        rb_calls.append(dst.name)
        if len(rb_calls) == 2:
            raise OSError(28, "simulated disk full on second replace")
        if len(rb_calls) == 3:
            raise PermissionError(13, "simulated rollback denied")
        return orig_replace(src, dst, **kwargs)

    monkeypatch.setattr(runner.atomic_io, "atomic_replace_with_retry", fail_second_and_rollback)
    with pytest.raises(runner.PairRollbackError, match="OUTPUT_PAIR_ROLLBACK_FAILED") as exc_info:
        runner._write_outputs_atomically(rb_dir, [(rb_json, '{"v2": true}\n'), (rb_md, "# v2\n")])
    rb_err = exc_info.value
    assert rb_err.failed_targets == (runner.JSON_FILENAME,)
    assert rb_err.backups_preserved is True
    assert "backups_preserved=true" in str(rb_err)
    assert str(tmp_path) not in str(rb_err)
    preserved_baks = [p for p in rb_dir.iterdir() if "-bak-" in p.name and p.suffix == ".tmp"]
    assert len(preserved_baks) == 1
    assert preserved_baks[0].read_bytes() == b'{"prev": true}\n'

    # Rollback failure when the target is swapped for a symlink mid-commit also raises PairRollbackError.
    sym_rb_dir = tmp_path / "rollback_fail_symlink"
    sym_rb_dir.mkdir()
    sym_rb_json = sym_rb_dir / runner.JSON_FILENAME
    sym_rb_md = sym_rb_dir / runner.MD_FILENAME
    sym_rb_json.write_text('{"prev": true}\n', encoding="utf-8")
    sym_rb_md.write_text("# prev\n", encoding="utf-8")
    victim = tmp_path / "victim.json"
    victim.write_text('{"victim": true}\n', encoding="utf-8")
    sym_calls = []

    def swap_symlink_on_second(src: Path, dst: Path, **kwargs: Any) -> Path:
        sym_calls.append(dst.name)
        if len(sym_calls) == 2:
            dst_prev = sym_rb_json
            dst_prev.unlink()
            dst_prev.symlink_to(victim)
            raise OSError("simulated replace error after symlink swap")
        return orig_replace(src, dst, **kwargs)

    can_symlink = True
    try:
        probe_link = sym_rb_dir / "probe_link"
        probe_link.symlink_to(victim)
        probe_link.unlink()
    except OSError:
        can_symlink = False
    if can_symlink:
        monkeypatch.setattr(runner.atomic_io, "atomic_replace_with_retry", swap_symlink_on_second)
        with pytest.raises(runner.PairRollbackError, match="OUTPUT_PAIR_ROLLBACK_FAILED") as sym_exc:
            runner._write_outputs_atomically(sym_rb_dir, [(sym_rb_json, '{"v2": true}\n'), (sym_rb_md, "# v2\n")])
        assert sym_exc.value.failed_targets == (runner.JSON_FILENAME,)
        assert sym_exc.value.backups_preserved is True
        assert victim.read_text(encoding="utf-8") == '{"victim": true}\n'

    # Rollback failure when unlinking a newly created first file fails raises PairRollbackError.
    fresh_rb_dir = tmp_path / "rollback_fail_unlink"
    fresh_rb_dir.mkdir()
    fresh_rb_json = fresh_rb_dir / runner.JSON_FILENAME
    fresh_rb_md = fresh_rb_dir / runner.MD_FILENAME
    unlink_orig = Path.unlink
    fresh_calls = []

    def fail_second_only(src: Path, dst: Path, **kwargs: Any) -> Path:
        fresh_calls.append(dst.name)
        if len(fresh_calls) == 2:
            raise OSError("simulated replace error fresh")
        return orig_replace(src, dst, **kwargs)

    def fail_unlink_json(self: Path, *args: Any, **kwargs: Any) -> None:
        if self == fresh_rb_json:
            raise PermissionError(13, "unlink denied")
        return unlink_orig(self, *args, **kwargs)

    monkeypatch.setattr(runner.atomic_io, "atomic_replace_with_retry", fail_second_only)
    monkeypatch.setattr(Path, "unlink", fail_unlink_json)
    with pytest.raises(runner.PairRollbackError, match="OUTPUT_PAIR_ROLLBACK_FAILED") as u_exc:
        runner._write_outputs_atomically(fresh_rb_dir, [(fresh_rb_json, '{"v2": true}\n'), (fresh_rb_md, "# v2\n")])
    assert u_exc.value.failed_targets == (runner.JSON_FILENAME,)
    assert u_exc.value.backups_preserved is False
    monkeypatch.setattr(Path, "unlink", unlink_orig)

    # Multi-file rollback continues restoring earlier files even when a later rollback fails.
    multi_dir = tmp_path / "rollback_multi"
    multi_dir.mkdir()
    m1 = multi_dir / "one.json"
    m2 = multi_dir / "two.json"
    m3 = multi_dir / "three.md"
    m1.write_text('{"m1": "old"}\n', encoding="utf-8")
    m2.write_text('{"m2": "old"}\n', encoding="utf-8")
    m3.write_text("# m3 old\n", encoding="utf-8")
    multi_calls = []

    def fail_third_and_m2_rollback(src: Path, dst: Path, **kwargs: Any) -> Path:
        multi_calls.append(dst.name)
        if dst == m3:
            raise OSError("third replace failed")
        if dst == m2 and len(multi_calls) >= 4:
            raise OSError(13, "m2 rollback failed")
        return orig_replace(src, dst, **kwargs)

    monkeypatch.setattr(runner.atomic_io, "atomic_replace_with_retry", fail_third_and_m2_rollback)
    with pytest.raises(runner.PairRollbackError, match="OUTPUT_PAIR_ROLLBACK_FAILED") as m_exc:
        runner._write_outputs_atomically(
            multi_dir,
            [(m1, '{"m1": "new"}\n'), (m2, '{"m2": "new"}\n'), (m3, "# m3 new\n")],
        )
    assert m_exc.value.failed_targets == ("two.json",)
    assert m_exc.value.backups_preserved is True
    assert m1.read_text(encoding="utf-8") == '{"m1": "old"}\n'
    assert m3.read_text(encoding="utf-8") == "# m3 old\n"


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

    # PairRollbackError from run_benchmark makes main() fail closed (rc=2) without path leaks.
    secret_rb = (
        "OUTPUT_PAIR_ROLLBACK_FAILED: primary=OSError; "
        "failed=dibix_dod11_baseline.json (PermissionError, errno=13); backups_preserved=true"
    )

    def boom_rollback(**kwargs: Any) -> Any:
        raise runner.PairRollbackError(
            secret_rb,
            failed_targets=(runner.JSON_FILENAME,),
            backups_preserved=True,
        )

    capsys.readouterr()
    monkeypatch.setattr(runner, "run_benchmark", boom_rollback)
    rc = runner.main(["--synthetic", "--out-dir", str(tmp_path / "f_rb")])
    assert rc == 2
    rb_err_text = capsys.readouterr().err
    assert "OUTPUT_PAIR_ROLLBACK_FAILED" in rb_err_text
    assert str(tmp_path) not in rb_err_text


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
    assert runner.BSR_UNMEASURED in md
    assert runner.BSR_EXTERNAL_REQUIRED in md
    assert "PENDING_LIVE_BSR_RUN" not in md
    assert "Surface Hausdorff distance (sym.)" in md
    assert "Pose translation difference" in md
    assert "Pose rotation difference" in md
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
            runner._assert_honest_scorecard(bp)
            runner._assert_zero_phi_outputs(bp, runner.render_markdown(bp))

    # Every BSR comparison slot must default strictly to UNMEASURED with EXTERNAL_BSR_REQUIRED.
    bsr0 = payload["cases"][0]["bsr_comparison"]
    assert bsr0["status"] == runner.BSR_UNMEASURED
    assert bsr0["status_reason"] == runner.BSR_EXTERNAL_REQUIRED
    assert bsr0["external_bsr_required"] is True
    for key in runner.BSR_COMPARISON_FIELDS:
        assert bsr0[key] == runner.BSR_UNMEASURED

    # Governance / BSR honesty guard rejects tampered flags, guessed numbers, and forged geometry diffs.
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
    with pytest.raises(ValueError, match="UNMEASURED"):
        runner._assert_honest_scorecard(tampered_bsr)
    tampered_bsr_extra = _sample_measured_payload()
    tampered_bsr_extra["cases"][0]["bsr_comparison"]["extra_metric"] = 0.12
    with pytest.raises(ValueError, match="UNMEASURED"):
        runner._assert_honest_scorecard(tampered_bsr_extra)
    tampered_bsr_ext_flag = _sample_measured_payload()
    tampered_bsr_ext_flag["cases"][0]["bsr_comparison"]["external_bsr_required"] = False
    with pytest.raises(ValueError, match="UNMEASURED"):
        runner._assert_honest_scorecard(tampered_bsr_ext_flag)
    tampered_hd_unmeas = _sample_measured_payload()
    tampered_hd_unmeas["cases"][0]["geometry_comparison"]["hausdorff"]["symmetric_mm"] = 0.12
    with pytest.raises(ValueError, match="UNMEASURED"):
        runner._assert_honest_scorecard(tampered_hd_unmeas)
    tampered_hd_bad_sym = _sample_measured_payload()
    tampered_hd_bad_sym["cases"][0]["geometry_comparison"]["hausdorff"] = {
        "status": "MEASURED",
        "reason": None,
        "source": runner.BSR_REF_SOURCE,
        "method": runner.HAUSDORFF_METHOD,
        "forward_mm": 1.0,
        "backward_mm": 2.0,
        "symmetric_mm": 1.5,
        "rms_mm": 1.0,
        "upper_bound_mm": 2.0,
        "verified_continuous": True,
    }
    tampered_hd_bad_sym["cases"][0]["bsr_comparison"]["hausdorff_mm"] = runner.BSR_MEASURED_EXTERNAL_REF
    with pytest.raises(ValueError, match="external_ref_file"):
        runner._assert_honest_scorecard(tampered_hd_bad_sym)
    tampered_pd_bad_norm = _sample_measured_payload()
    tampered_pd_bad_norm["cases"][0]["geometry_comparison"]["pose_diff"] = {
        "status": "MEASURED",
        "reason": None,
        "source": runner.BSR_REF_SOURCE,
        "frame": "CBCT_LPS",
        "translation_mm": 99.0,
        "rotation_deg": 0.0,
        "translation_vec_lps_mm": [3.0, 4.0, 0.0],
    }
    tampered_pd_bad_norm["cases"][0]["bsr_comparison"]["pose_translation_diff_mm"] = runner.BSR_MEASURED_EXTERNAL_REF
    tampered_pd_bad_norm["cases"][0]["bsr_comparison"]["pose_rotation_diff_deg"] = runner.BSR_MEASURED_EXTERNAL_REF
    with pytest.raises(ValueError, match="external_ref_file"):
        runner._assert_honest_scorecard(tampered_pd_bad_norm)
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
        assert rec["bsr_comparison"]["status"] == runner.BSR_UNMEASURED
        assert rec["bsr_comparison"]["status_reason"] == runner.BSR_EXTERNAL_REQUIRED
        assert rec["geometry_comparison"]["hausdorff"]["reason"] == runner.BSR_EXTERNAL_REQUIRED
        assert rec["geometry_comparison"]["pose_diff"]["reason"] == runner.BSR_EXTERNAL_REQUIRED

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

    # Real-case mocked pipeline with optional external BSR reference mesh and pose computes exact deltas
    # while keeping all 13 BSR timing/metrology fields strictly UNMEASURED and zero paths leaked.
    ref_shift = np.array([1.5, 0.0, 0.0], dtype=np.float64)
    ref_mesh_path = tmp_path / "external_bsr_guide_ref.stl"
    runner.mesh_io.write_stl_binary(ref_mesh_path, v + ref_shift, f, note="ESTIMATED")

    angle_rad = math.radians(30.0)
    ref_pose = np.eye(4, dtype=np.float64)
    ref_pose[:3, :3] = np.array(
        [
            [math.cos(angle_rad), -math.sin(angle_rad), 0.0],
            [math.sin(angle_rad), math.cos(angle_rad), 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    ref_pose[:3, 3] = np.array([3.0, -4.0, 0.0], dtype=np.float64)
    ref_pose_path = tmp_path / "external_bsr_pose_ref.json"
    ref_pose_path.write_text(json.dumps({"transform_4x4": ref_pose.tolist()}), encoding="utf-8")

    monkeypatch.setattr(real_sample, "get_real_bundle", lambda key: fake_bundle)
    rc_ref, payload_ref, json_ref, md_ref = runner.run_benchmark(
        synthetic=False,
        cases=["real_lower"],
        spacing_mm=0.23,
        native_cpp="off",
        out_dir=tmp_path / "out_with_refs",
        bsr_ref_mesh=ref_mesh_path,
        bsr_ref_pose=ref_pose_path,
    )
    assert rc_ref == 0
    md_ref_text = md_ref.read_text(encoding="utf-8")
    runner._assert_honest_scorecard(payload_ref)
    runner._assert_zero_phi_outputs(payload_ref, md_ref_text)
    assert "external_bsr_guide_ref" not in json_ref.read_text(encoding="utf-8")
    assert "external_bsr_pose_ref" not in md_ref_text
    assert payload_ref["bsr_parity_verified"] is False
    rec_ref = payload_ref["cases"][0]
    assert rec_ref["bsr_comparison"]["status"] == runner.BSR_STATUS_GEOMETRY_ONLY
    assert rec_ref["bsr_comparison"]["status_reason"] == runner.BSR_TIMING_REQUIRED
    for scalar_key in runner.BSR_SCALAR_FIELDS:
        assert rec_ref["bsr_comparison"][scalar_key] == runner.BSR_UNMEASURED
    assert rec_ref["geometry_comparison"]["status"] == runner.BSR_STATUS_MEASURED
    assert rec_ref["geometry_comparison"]["hausdorff"]["symmetric_mm"] == pytest.approx(1.5, abs=1e-4)
    assert rec_ref["geometry_comparison"]["pose_diff"]["translation_mm"] == pytest.approx(5.0, abs=1e-9)
    assert rec_ref["geometry_comparison"]["pose_diff"]["rotation_deg"] == pytest.approx(30.0, abs=1e-9)
    assert "`1.5000`" in md_ref_text
    assert "`5.0000`" in md_ref_text
    assert "`30.0000`" in md_ref_text

    # When the real case is blocked despite supplied refs, reason must be DIBIX_CASE_BLOCKED.
    monkeypatch.setattr(real_sample, "get_real_bundle", lambda key: bad_affine_bundle)
    rc_blk_ref, payload_blk_ref, _, _ = runner.run_benchmark(
        synthetic=False,
        cases=["real_lower"],
        spacing_mm=0.23,
        native_cpp="off",
        out_dir=tmp_path / "out_blocked_with_refs",
        bsr_ref_mesh=ref_mesh_path,
        bsr_ref_pose=ref_pose_path,
    )
    assert rc_blk_ref == 1
    blk_geom = payload_blk_ref["cases"][0]["geometry_comparison"]
    assert blk_geom["hausdorff"]["status"] == runner.BSR_UNMEASURED
    assert blk_geom["hausdorff"]["reason"] == runner.DIBIX_CASE_BLOCKED
    assert blk_geom["pose_diff"]["status"] == runner.BSR_UNMEASURED
    assert blk_geom["pose_diff"]["reason"] == runner.DIBIX_CASE_BLOCKED


def test_hausdorff_and_pose_diff_analytic_and_fail_closed(tmp_path: Path) -> None:
    def _rot_axis_angle(axis: np.ndarray, deg: float) -> np.ndarray:
        u = axis / np.linalg.norm(axis)
        th = math.radians(deg)
        kx, ky, kz = float(u[0]), float(u[1]), float(u[2])
        k = np.array([[0.0, -kz, ky], [kz, 0.0, -kx], [-ky, kx, 0.0]], dtype=np.float64)
        return np.eye(3) + math.sin(th) * k + (1.0 - math.cos(th)) * (k @ k)

    # Identical box -> exact 0 Hausdorff & certified continuous upper bound.
    v, f = runner._build_synthetic_box_mesh((1.0, 1.0, 1.0))
    hd0 = runner.compute_surface_hausdorff(v, f, v, f)
    assert hd0["status"] == runner.BSR_STATUS_MEASURED
    assert hd0["forward_mm"] == pytest.approx(0.0, abs=1e-12)
    assert hd0["backward_mm"] == pytest.approx(0.0, abs=1e-12)
    assert hd0["symmetric_mm"] == pytest.approx(0.0, abs=1e-12)
    assert hd0["rms_mm"] == pytest.approx(0.0, abs=1e-12)
    assert hd0["verified_continuous"] is True

    # Shifted box by (3, 0, 0) -> exact analytic Hausdorff = 3.0 mm (SE(3)-invariant at 1000 mm).
    shift = np.array([3.0, 0.0, 0.0], dtype=np.float64)
    hd_shift = runner.compute_surface_hausdorff(v, f, v + shift, f)
    assert hd_shift["forward_mm"] == pytest.approx(3.0, abs=1e-4)
    assert hd_shift["backward_mm"] == pytest.approx(3.0, abs=1e-4)
    assert hd_shift["symmetric_mm"] == pytest.approx(3.0, abs=1e-4)
    assert hd_shift["upper_bound_mm"] >= hd_shift["symmetric_mm"] - 1e-12

    r_big = _rot_axis_angle(np.array([1.0, 2.0, -1.0]), 63.0)
    t_big = np.array([1000.0, -750.0, 500.0], dtype=np.float64)
    v_a_big = v @ r_big.T + t_big
    v_b_big = (v + shift) @ r_big.T + t_big
    hd_se3 = runner.compute_surface_hausdorff(v_a_big, f, v_b_big, f)
    assert hd_se3["symmetric_mm"] == pytest.approx(hd_shift["symmetric_mm"], abs=1e-9)

    # Nested asymmetric boxes: inner [-1, 1]^3 vs outer [-2, 2]^3 -> forward=1.0, backward=sqrt(3).
    v_out, f_out = runner._build_synthetic_box_mesh((2.0, 2.0, 2.0))
    hd_nested = runner.compute_surface_hausdorff(v, f, v_out, f_out)
    assert hd_nested["forward_mm"] == pytest.approx(1.0, abs=1e-3)
    assert hd_nested["backward_mm"] == pytest.approx(math.sqrt(3.0), abs=1e-3)
    assert hd_nested["symmetric_mm"] == pytest.approx(math.sqrt(3.0), abs=1e-3)

    # Bad mesh inputs fail closed.
    v_nan = v.copy()
    v_nan[0, 0] = float("nan")
    with pytest.raises(ValueError, match="BSR_REF_HAUSDORFF_FAILED"):
        runner.compute_surface_hausdorff(v_nan, f, v, f)

    # Exact SE(3) pose diff: identity, pure translation, 90 deg, 180 deg, tiny 1e-7 deg, left-invariance.
    eye = np.eye(4, dtype=np.float64)
    pd0 = runner.compute_pose_diff(eye, eye)
    assert pd0["translation_mm"] == 0.0
    assert pd0["rotation_deg"] == 0.0

    t_pure = np.eye(4, dtype=np.float64)
    t_pure[:3, 3] = [3.0, 4.0, 0.0]
    pd_t = runner.compute_pose_diff(t_pure, eye)
    assert pd_t["translation_mm"] == pytest.approx(5.0, abs=1e-12)
    assert pd_t["rotation_deg"] == pytest.approx(0.0, abs=1e-12)
    assert pd_t["translation_vec_lps_mm"] == pytest.approx([3.0, 4.0, 0.0], abs=1e-12)

    for angle_deg in (1e-7, 45.0, 90.0, 179.999, 180.0):
        t_rot = np.eye(4, dtype=np.float64)
        t_rot[:3, :3] = _rot_axis_angle(np.array([1.0, -2.0, 3.0]), angle_deg)
        pd_r = runner.compute_pose_diff(t_rot, eye)
        assert pd_r["rotation_deg"] == pytest.approx(angle_deg, abs=1e-9)

    s_big = np.eye(4, dtype=np.float64)
    s_big[:3, :3] = r_big
    s_big[:3, 3] = t_big
    t_a = np.eye(4, dtype=np.float64)
    t_a[:3, :3] = _rot_axis_angle(np.array([0.2, 0.5, -0.7]), 23.5)
    t_a[:3, 3] = [1.0, -2.0, 3.0]
    pd_base = runner.compute_pose_diff(t_a, eye)
    pd_se3 = runner.compute_pose_diff(s_big @ t_a, s_big @ eye)
    assert pd_se3["translation_mm"] == pytest.approx(pd_base["translation_mm"], abs=1e-10)
    assert pd_se3["rotation_deg"] == pytest.approx(pd_base["rotation_deg"], abs=1e-10)

    # Reject non-rigid, reflection, and bool pose matrices.
    bad_scale = 2.0 * np.eye(4, dtype=np.float64)
    bad_scale[3, 3] = 1.0
    bad_reflect = np.diag([-1.0, 1.0, 1.0, 1.0])
    for bad in (bad_scale, bad_reflect, np.eye(4, dtype=bool)):
        with pytest.raises(ValueError, match="BSR_REF_POSE_INVALID"):
            runner.compute_pose_diff(bad, eye)

    # CLI hook guardrails: multi-case rejected, synthetic+pose rejected, bad/missing/symlink/bool pose rejected.
    ref_stl = tmp_path / "ref.stl"
    runner.mesh_io.write_stl_binary(ref_stl, v, f, note="ESTIMATED")
    ref_pose_ok = tmp_path / "pose_ok.json"
    ref_pose_ok.write_text(json.dumps(eye.tolist()), encoding="utf-8")
    ref_pose_bool = tmp_path / "pose_bool.json"
    ref_pose_bool.write_text(json.dumps(np.eye(4, dtype=bool).tolist()), encoding="utf-8")
    ref_pose_extra = tmp_path / "pose_extra.json"
    ref_pose_extra.write_text(json.dumps({"transform_4x4": eye.tolist(), "extra": 1}), encoding="utf-8")

    with pytest.raises(ValueError, match="exactly one case"):
        runner.run_benchmark(
            synthetic=False,
            cases=["real_lower", "real_upper"],
            spacing_mm=0.38,
            native_cpp="off",
            out_dir=tmp_path / "out_multi_ref",
            bsr_ref_mesh=ref_stl,
        )
    with pytest.raises(ValueError, match="bsr_ref_pose requires a real case"):
        runner.run_benchmark(
            synthetic=True,
            cases=[],
            spacing_mm=0.38,
            native_cpp="off",
            out_dir=tmp_path / "out_syn_pose",
            bsr_ref_pose=ref_pose_ok,
        )
    with pytest.raises(ValueError, match="BSR_REF_POSE_INVALID"):
        runner._load_bsr_ref_pose(ref_pose_bool)
    with pytest.raises(ValueError, match="BSR_REF_POSE_INVALID"):
        runner._load_bsr_ref_pose(ref_pose_extra)
    with pytest.raises(ValueError, match="does not exist"):
        runner._load_bsr_ref_mesh(tmp_path / "missing_ref.stl")
    with pytest.raises(ValueError, match=r"parent-traversal|\.\."):
        runner._load_bsr_ref_mesh(str(tmp_path) + "/../ref.stl")
    try:
        sym_ref = tmp_path / "sym_ref.stl"
        sym_ref.symlink_to(ref_stl)
    except OSError:
        sym_ref = None
    if sym_ref is not None:
        with pytest.raises(ValueError, match="symlink|reparse"):
            runner._load_bsr_ref_mesh(sym_ref)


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

    assert runner.BSR_UNMEASURED in markdown
    assert runner.BSR_EXTERNAL_REQUIRED in markdown
    assert "PENDING_LIVE_BSR_RUN" not in markdown
    assert case["bsr_comparison"]["status"] == runner.BSR_UNMEASURED
    assert case["bsr_comparison"]["status_reason"] == runner.BSR_EXTERNAL_REQUIRED
    assert case["geometry_comparison"]["hausdorff"]["status"] == runner.BSR_UNMEASURED
    assert case["geometry_comparison"]["pose_diff"]["status"] == runner.BSR_UNMEASURED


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
