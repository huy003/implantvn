"""Offline tests for #222 DOCTOR-QA-E2E-AND-CARBON-VISION (T7 crisp suite)."""
from __future__ import annotations

import ast
import copy
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import zlib

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = ROOT / "scripts" / "doctor_qa_e2e.py"
RUBRIC_PATH = ROOT / "docs" / "qa" / "DOCTOR_QA_RUBRIC.md"
GITIGNORE_PATH = ROOT / ".gitignore"

if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))
if str(ROOT / "slicer" / "ImplantVN") not in sys.path:
    sys.path.insert(0, str(ROOT / "slicer" / "ImplantVN"))

import doctor_qa_e2e as dqa  # noqa: E402


def _make_minimal_png(width: int, height: int) -> bytes:
    """Create a valid minimal RGB PNG using pure stdlib struct + zlib."""
    def _chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    raw = b"".join(b"\x00" + b"\x10\x20\x30" * width for _ in range(height))
    return (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", zlib.compress(raw))
        + _chunk(b"IEND", b"")
    )


def _passing_live_telemetry(run_dir: Path, shot_rel: str) -> dict:
    return {
        "schema": dqa.SCHEMA_ID,
        "run_id": run_dir.name,
        "timestamp_utc": "2026-12-19T00:00:00Z",
        "git_sha": "876ea66b",
        "status": "complete",
        "dry_run": False,
        "fast_mode": False,
        "verification_tier": "slicer_gui_real_samples_full",
        "platform": sys.platform,
        "slicer_version": "5.8.1",
        "cases_tested": ["real_lower", "real_upper"],
        "window_geometry": {"logical_size_px": [1440, 900], "panel_fraction": 0.26, "views_area_fraction": 0.68},
        "screenshots": [
            {
                "index": 1,
                "file": shot_rel,
                "persona": "persona_a",
                "case_key": "real_lower",
                "layout_key": "FourUp",
                "width_px": 1440,
                "height_px": 900,
                "bytes": 128,
                "vtk_viewport_nonblack": True,
                "emergency": False,
            }
        ],
        "action_timings_ms": [],
        "ui_freeze_alerts": [],
        "freeze_threshold_ms": 3000.0,
        "error_counters": {
            "qt_warning_count": 0,
            "qt_critical_count": 0,
            "vtk_error_count": 0,
            "python_traceback_count": 0,
            "unexpected_modal_count": 0,
            "sanitized_error_samples": [],
        },
        "qc_panels_exercised": {"drill_sequence": {"exercised": True, "cases": ["real_lower"], "statuses": ["ESTIMATED"]}},
        "personas": {
            "persona_a_careful": {"passed": True, "assertions": {"real_lower_loaded_and_registered": True}},
            "persona_b_hurried": {
                "passed": True,
                "stl_files_written": 0,
                "pdf_files_written": 0,
                "xnav_files_written": 0,
                "assertions": {"zero_artifacts_written": True},
            },
            "persona_c_indecisive": {
                "passed": True,
                "assertions": {"zero_stale_pass_badges": True},
            },
        },
        "visible_vietnamese_strings": {"topbar_and_hud": ["DIBIX Studio"], "chairside_and_steps": [], "qc_and_blocking_banners": []},
        "phi_f06_audit": {
            "passed": True,
            "strings_scanned": 5,
            "phi_violations_count": 0,
            "f06_violations_count": 0,
            "violation_categories": [],
        },
        "overall_passed": True,
    }


def test_dry_run_schema_honesty_and_failure_propagation(tmp_path: Path) -> None:
    out_dir = tmp_path / "dqa_dry_run"
    rc = dqa.main(["--dry-run", "--out", str(out_dir)])
    assert rc == 0

    telemetry_path = out_dir / "telemetry.json"
    prompt_path = out_dir / "vision_review_prompt.md"
    assert telemetry_path.is_file()
    assert prompt_path.is_file()

    raw_json = telemetry_path.read_text(encoding="utf-8")
    data = json.loads(raw_json)
    # Strict re-serialization must reject NaN/Inf
    json.dumps(data, allow_nan=False)

    # DQA-06 & T2: dry-run honesty — never claim GUI pass or simulate personas
    assert data["schema"] == dqa.SCHEMA_ID
    assert data["dry_run"] is True
    assert data["status"] == "complete"
    assert data["verification_tier"] == "dry_run_headless"
    assert data["overall_passed"] is None
    assert data["screenshots"] == []
    assert data["qc_panels_exercised"] == []
    assert data["phi_f06_audit"]["passed"] is True
    for pname in ("persona_a_careful", "persona_b_hurried", "persona_c_indecisive"):
        assert data["personas"][pname]["passed"] == "not_run"

    # Prompt contains exact Opus verbatim lines, verdicts, and zero host paths / $HOME
    prompt_text = prompt_path.read_text(encoding="utf-8")
    assert dqa.VERBATIM_TIER_LINE in prompt_text
    assert dqa.VERBATIM_REVIEWGRAPH_LINE in prompt_text
    assert "NOT_SCORABLE_DRY_RUN" in prompt_text
    assert "DEGRADED_CAPTURE" in prompt_text
    assert dqa.RUBRIC_REL_PATH in prompt_text
    home_str = str(Path.home())
    assert home_str not in raw_json
    assert home_str not in prompt_text
    assert str(tmp_path) not in raw_json
    assert str(tmp_path) not in prompt_text

    # Merged failure propagation checks (T7 + DQA-07 + DQA-08)
    live_dir = tmp_path / "live_sim"
    (live_dir / "screenshots").mkdir(parents=True)
    shot_rel = "screenshots/02_test.png"
    (live_dir / shot_rel).write_bytes(_make_minimal_png(64, 40))

    base = _passing_live_telemetry(live_dir, shot_rel)
    assert dqa.evaluate_overall_passed(base) is True

    # 1. Persona B leaked PDF forces overall_passed=False
    pb_leak = copy.deepcopy(base)
    pb_leak["personas"]["persona_b_hurried"]["pdf_files_written"] = 1
    assert dqa.evaluate_overall_passed(pb_leak) is False

    # 2. Persona C stale PASS badge forces overall_passed=False
    pc_stale = copy.deepcopy(base)
    pc_stale["personas"]["persona_c_indecisive"]["assertions"]["zero_stale_pass_badges"] = False
    assert dqa.evaluate_overall_passed(pc_stale) is False

    # 3. Swallowed child stdout traceback forces python_traceback_count >= 1 & overall_passed=False
    auditor = dqa.PhiF06UiAuditor()
    tb_case = dqa.reconcile_host_telemetry(
        copy.deepcopy(base),
        child_stdout="Traceback (most recent call last):\n  RuntimeError: simulated slot crash\n",
        child_returncode=0,
        timed_out=False,
        out_dir=live_dir,
        max_width=1440,
        auditor=auditor,
    )
    assert tb_case["error_counters"]["python_traceback_count"] >= 1
    assert tb_case["overall_passed"] is False

    # 4. Black viewport downgrades verification_tier -> slicer_gui_degraded_capture & overall_passed=False
    black_case = copy.deepcopy(base)
    black_case["screenshots"][0]["vtk_viewport_nonblack"] = False
    reconciled_black = dqa.reconcile_host_telemetry(
        black_case,
        child_stdout="",
        child_returncode=0,
        timed_out=False,
        out_dir=live_dir,
        max_width=1440,
        auditor=auditor,
    )
    assert reconciled_black["verification_tier"] == "slicer_gui_degraded_capture"
    assert reconciled_black["overall_passed"] is False

    # 5. Timeout marks status="timed_out" & degraded tier
    timed_out_case = dqa.reconcile_host_telemetry(
        copy.deepcopy(base),
        child_stdout="",
        child_returncode=None,
        timed_out=True,
        out_dir=live_dir,
        max_width=1440,
        auditor=auditor,
    )
    assert timed_out_case["status"] == "timed_out"
    assert timed_out_case["verification_tier"] == "slicer_gui_degraded_capture"
    assert timed_out_case["overall_passed"] is False


def test_phi_f06_auditor_benign_no_false_positives_and_no_qt_import() -> None:
    # DQA-09: prove auditor and script dependencies import cleanly in host Python AND PythonSlicer
    # without ever pulling qt, slicer, or ImplantVNLib.ui.* into sys.modules.
    # Run the clean-import check in a fresh isolated interpreter so earlier UI test modules
    # collected in the same pytest session cannot cause order-dependent false failures.
    probe_code = (
        "import sys\n"
        "for p in sys.argv[1:]:\n"
        "    if p not in sys.path:\n"
        "        sys.path.insert(0, p)\n"
        "assert 'qt' not in sys.modules\n"
        "assert 'slicer' not in sys.modules\n"
        "assert not any(name.startswith('ImplantVNLib.ui') for name in sys.modules)\n"
        "import doctor_qa_e2e as dqa\n"
        "from ivn.bone_quality import GRAY_VALUE_LABEL\n"
        "assert GRAY_VALUE_LABEL\n"
        "auditor = dqa.PhiF06UiAuditor()\n"
        "assert auditor.available is True\n"
        "assert 'qt' not in sys.modules\n"
        "assert 'slicer' not in sys.modules\n"
        "assert not any(name.startswith('ImplantVNLib.ui') for name in sys.modules)\n"
    )
    env = {**os.environ, "PYTHONUTF8": "1"}
    probe_res = subprocess.run(
        [
            sys.executable,
            "-c",
            probe_code,
            str(ROOT / "slicer" / "ImplantVN"),
            str(ROOT / "scripts"),
            str(ROOT),
        ],
        cwd=str(ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        env=env,
        timeout=30,
        check=False,
    )
    assert probe_res.returncode == 0, probe_res.stdout + probe_res.stderr

    from ivn.bone_quality import GRAY_VALUE_LABEL

    auditor = dqa.PhiF06UiAuditor()
    assert auditor.available is True

    legit_strings = [
        ("StudioTopBar.brand_label", "DIBIX Studio"),
        ("StudioFooter.hud_label", "HUD: Trải nghiệm (Demo) · Bước 9/9 · PDF: Nháp sẵn sàng"),
        ("SinusPanel.air_label", "Ngưỡng khí (giá trị xám ≤)"),
        ("ImplantEditPanel.f06_note", "CBCT không đo được lực siết và ISQ"),
        ("ResliceMeasurePanel.gv_label", GRAY_VALUE_LABEL),
        ("MainShell.mode_combo", "Chế độ Tư vấn Bệnh nhân"),
        ("MainShell.status_label", "BLOCKED: Chưa duyệt đủ Bước 1–9 (CS-2): khóa xuất PDF."),
        ("ChairsidePanel.header", "1. Hồ sơ ca & QC ảnh"),
    ]
    scanned = auditor.scan_bucket(legit_strings)
    summary = auditor.summary()
    assert summary["passed"] is True
    assert summary["phi_violations_count"] == 0
    assert summary["f06_violations_count"] == 0
    assert summary["violation_categories"] == []
    assert len(scanned) == len(legit_strings)

    # DQA-09: unavailable guard must fail closed with closed category "auditor_unavailable"
    broken = dqa.PhiF06UiAuditor(guard_loader=lambda: None)
    assert broken.available is False
    out = broken.scan_string("DIBIX Studio", widget_name="label")
    assert out == "<REDACTED:auditor_unavailable>"
    broken_summary = broken.summary()
    assert broken_summary["passed"] is False
    assert "auditor_unavailable" in broken_summary["violation_categories"]


def test_phi_f06_auditor_adversarial_zero_echo() -> None:
    auditor = dqa.PhiF06UiAuditor()
    posix_leak = "/".join(("", "Users", "alice_secret", "patient_cbct.dcm"))
    win_leak = chr(92).join(("C:", "Users", "alice_secret", "patient_cbct.dcm"))
    adversarial = [
        ("w_posix", f"Failed loading {posix_leak}"),
        ("w_win", f"Saved to {win_leak}"),
        ("w_dicom", "Tag (0010,0010) PatientName=Smith^John"),
        ("w_vn_name", "Bệnh nhân: Nguyễn Văn An"),
        ("w_cccd", "CCCD: 079090012345"),
        ("w_phone", "SĐT: 0912345678"),
        ("w_email", "Email: secret_patient@clinic.vn"),
        ("w_cyrillic_phi", "\u0420atientName: John Doe"),
        ("w_f06_hu", "Measured bone density 450 HU"),
        ("w_f06_misch", "Estimated Misch D2 cortex"),
        ("w_f06_lekholm", "Lekholm-Zarb type II"),
        ("w_cyrillic_hu", "450 \u041dU cortical"),
    ]
    redacted = auditor.scan_bucket(adversarial)
    summary = auditor.summary()
    assert summary["passed"] is False
    assert summary["phi_violations_count"] >= 7
    assert summary["f06_violations_count"] >= 4
    assert set(summary["violation_categories"]).issubset(
        {"host_path", "dicom_tag", "phi_text", "f06_quantitative_hu"}
    )

    serialized = json.dumps({"strings": redacted, "audit": summary}, ensure_ascii=False, allow_nan=False)
    forbidden_echoes = (
        "alice_secret",
        "Smith^John",
        "Nguyễn Văn An",
        "079090012345",
        "0912345678",
        "secret_patient@clinic.vn",
        "450 HU",
        "Misch D2",
        "Lekholm-Zarb",
        "450 \u041dU",
        "(0010,0010)",
    )
    for secret in forbidden_echoes:
        assert secret not in serialized, f"Leaked forbidden token in serialized output: {secret!r}"


def test_ui_freeze_detector_threshold_3000ms() -> None:
    detector = dqa.FreezeDetector(threshold_ms=3000.0)

    stall = detector.record(
        action_id="persona_a.real_lower.unannounced_block",
        persona="persona_a",
        case_key="real_lower",
        wall_elapsed_ms=3250.0,
        main_thread_sync_block_ms=3250.0,
        progress_indicator_visible=False,
    )
    assert stall.ui_freeze_alert is True

    async_ok = detector.record(
        action_id="persona_a.real_lower.guide_preview_async",
        persona="persona_a",
        case_key="real_lower",
        wall_elapsed_ms=4500.0,
        main_thread_sync_block_ms=45.0,
        progress_indicator_visible=True,
    )
    assert async_ok.ui_freeze_alert is False

    silent_async = detector.record(
        action_id="persona_a.real_lower.silent_worker_hang",
        persona="persona_a",
        case_key="real_lower",
        wall_elapsed_ms=4500.0,
        main_thread_sync_block_ms=45.0,
        progress_indicator_visible=False,
    )
    assert silent_async.ui_freeze_alert is True
    assert len(detector.alerts) == 2
    assert {a["reason"] for a in detector.alerts} == {"sync_block_unannounced", "async_wait_unannounced"}


def test_screenshot_cap_14_plus_1_and_stdlib_png_ihdr(tmp_path: Path) -> None:
    # Retina downscale math (2880x1800 -> 1440x900; max_width clamped to <= 1600)
    assert dqa.compute_downscale_size(2880, 1800, 1440) == (1440, 900)
    assert dqa.compute_downscale_size(3200, 2000, 9999) == (1600, 1000)
    assert dqa.compute_downscale_size(1280, 800, 1440) == (1280, 800)

    # Pure-stdlib PNG IHDR parse + bad header rejection
    png_path = tmp_path / "sample.png"
    png_path.write_bytes(_make_minimal_png(144, 90))
    assert dqa.parse_png_ihdr(png_path) == (144, 90)
    with pytest.raises(ValueError):
        dqa.parse_png_ihdr(b"NOT_A_PNG_HEADER_AT_ALL_0000")

    # T5: 14 regular slots + 1 reserved emergency slot = 15 hard cap
    reg = dqa.ScreenshotRegistry(max_width=1440)
    for i in range(14):
        entry = reg.register(
            rel_file=f"screenshots/{i + 1:02d}_shot.png",
            persona="persona_a",
            case_key="real_lower",
            layout_key="FourUp",
            width_px=1440,
            height_px=900,
            size_bytes=1024,
            vtk_viewport_nonblack=True,
        )
        assert entry is not None and entry["index"] == i + 1

    # 15th regular screenshot must be rejected, while reserved emergency slot 15 succeeds once
    assert reg.register(
        rel_file="screenshots/15_extra_regular.png",
        persona="persona_c",
        case_key="real_lower",
        layout_key="FourUp",
        width_px=1440,
        height_px=900,
        size_bytes=1024,
        vtk_viewport_nonblack=True,
    ) is None
    emerg = reg.register(
        rel_file="screenshots/15_unexpected_modal_or_error.png",
        persona="persona_c",
        case_key="real_lower",
        layout_key="FourUp",
        width_px=1440,
        height_px=900,
        size_bytes=1024,
        vtk_viewport_nonblack=True,
        emergency=True,
    )
    assert emerg is not None and emerg["index"] == 15
    assert len(reg.entries) == 15
    assert reg.can_add(emergency=True) is False


def test_slicer_command_isolation_allowlist_and_safe_parser(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    # Default cases allowlist = launcher.CASES ("real_lower", "real_upper"); default total timeout = 2400s
    default_args = dqa.parse_cli_args([])
    assert default_args.cases_tuple == ("real_lower", "real_upper")
    assert default_args.total_timeout == 2400
    assert default_args.max_width == 1440

    # Phantom keys rejected without --phantom, allowed with --phantom
    with pytest.raises(SystemExit) as exc_no_phantom:
        dqa.parse_cli_args(["--cases", "r46,r16"])
    assert exc_no_phantom.value.code == 2

    phantom_args = dqa.parse_cli_args(["--cases", "r46,r16", "--phantom"])
    assert phantom_args.cases_tuple == ("r46", "r16")
    assert dqa.compute_verification_tier(dry_run=False, fast_mode=False, phantom=True, degraded=False).endswith("_phantom")

    # --promote-doc removed (DQA-11); path traversal rejected without echoing input path
    secret_path = "../secret_patient_xyz"
    for bad_argv in (["--promote-doc"], ["--cases", secret_path]):
        with pytest.raises(SystemExit) as exc:
            dqa.parse_cli_args(bad_argv)
        assert exc.value.code == 2
        captured = capsys.readouterr()
        assert secret_path not in captured.err
        assert secret_path not in captured.out

    # Isolated Slicer command & environment check
    fake_exe = tmp_path / "Slicer"
    cmd = dqa.build_slicer_command(
        fake_exe,
        out_dir=tmp_path / "out",
        cases=("real_lower", "real_upper"),
        step_timeout=180,
        max_width=1440,
        fast=True,
        phantom=False,
    )
    assert "--no-splash" in cmd
    assert "--no-main-window" in cmd
    assert "--disable-settings" in cmd
    assert "--in-slicer" in cmd
    assert "--fast" in cmd
    assert "killall" not in " ".join(cmd)
    assert "pkill" not in " ".join(cmd)

    env = dqa.build_slicer_env(work_tmp_dir=tmp_path / "work", phantom=True, git_sha="f5403e46")
    assert env["IMPLANTVN_NO_AUTOLOAD"] == "1"
    assert env["PYTHONUTF8"] == "1"
    assert env["IVN_SHOW_PHANTOM"] == "1"
    assert env[dqa.GIT_SHA_ENV] == "f5403e46"
    assert Path(env["IVN_CLINIC_CASE_DIR"]).is_dir()
    assert Path(env["IVN_SEG_HOME"]).is_dir()


def test_git_sha_propagation_and_injection_rejection(tmp_path: Path) -> None:
    live_dir = tmp_path / "sha_sim"
    (live_dir / "screenshots").mkdir(parents=True)
    shot_rel = "screenshots/02_sha.png"
    (live_dir / shot_rel).write_bytes(_make_minimal_png(64, 40))
    auditor = dqa.PhiF06UiAuditor()

    # Valid git_sha is forwarded via IVN_DOCTOR_QA_GIT_SHA; invalid/injection values are dropped.
    good_env = dqa.build_slicer_env(work_tmp_dir=tmp_path / "work_good", git_sha="f5403e46")
    assert good_env[dqa.GIT_SHA_ENV] == "f5403e46"
    for bad_sha in ("nogit", "", "abc", "a" * 41, "deadbeef; rm -rf /", "deadbeef\nwhoami", "$(id)"):
        bad_env = dqa.build_slicer_env(
            work_tmp_dir=tmp_path / "work_bad",
            base_env={**os.environ, dqa.GIT_SHA_ENV: "poison;echo"},
            git_sha=bad_sha,
        )
        assert dqa.GIT_SHA_ENV not in bad_env

    # Runner fallback uses env only when local git lookup fails (simulated via non-repo dir).
    non_repo = tmp_path / "not_a_git_repo"
    non_repo.mkdir()
    assert dqa._resolve_runner_git_sha(non_repo, {dqa.GIT_SHA_ENV: "ce440294"}) == "ce440294"
    assert dqa._resolve_runner_git_sha(non_repo, {dqa.GIT_SHA_ENV: "bad;whoami"}) == "nogit"

    # reconcile_host_telemetry replaces missing/empty/"nogit" with valid host_git_sha.
    for placeholder in (None, "", "nogit"):
        payload = _passing_live_telemetry(live_dir, shot_rel)
        payload["git_sha"] = placeholder
        reconciled = dqa.reconcile_host_telemetry(
            payload,
            child_stdout="",
            child_returncode=0,
            timed_out=False,
            out_dir=live_dir,
            max_width=1440,
            auditor=auditor,
            host_git_sha="f5403e46",
        )
        assert reconciled["git_sha"] == "f5403e46"
        assert reconciled["overall_passed"] is True

    # Invalid/injection host_git_sha is ignored; existing valid telemetry git_sha is preserved.
    nogit_payload = _passing_live_telemetry(live_dir, shot_rel)
    nogit_payload["git_sha"] = "nogit"
    for bad_sha in ("nogit", "", "abc", "deadbeef; id", "deadbeef\nid", "0" * 41):
        reconciled_bad = dqa.reconcile_host_telemetry(
            copy.deepcopy(nogit_payload),
            child_stdout="",
            child_returncode=0,
            timed_out=False,
            out_dir=live_dir,
            max_width=1440,
            auditor=auditor,
            host_git_sha=bad_sha,
        )
        assert reconciled_bad["git_sha"] == "nogit"

    existing_payload = _passing_live_telemetry(live_dir, shot_rel)
    existing_payload["git_sha"] = "876ea66b"
    reconciled_keep = dqa.reconcile_host_telemetry(
        existing_payload,
        child_stdout="",
        child_returncode=0,
        timed_out=False,
        out_dir=live_dir,
        max_width=1440,
        auditor=auditor,
        host_git_sha="f5403e46",
    )
    assert reconciled_keep["git_sha"] == "876ea66b"


def test_static_gates_ast39_rubric_and_gitignore() -> None:
    # 1. Python 3.9 AST compatibility & zero bare `except Exception: pass` on touched files
    reg_panel_path = ROOT / "slicer" / "ImplantVN" / "ImplantVNLib" / "ui" / "reg_panel.py"
    implant_edit_path = ROOT / "slicer" / "ImplantVN" / "ImplantVNLib" / "ui" / "implant_edit.py"
    for py_file in (SCRIPT_PATH, Path(__file__).resolve(), reg_panel_path, implant_edit_path):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file), feature_version=(3, 9))
        for node in ast.walk(tree):
            if isinstance(node, ast.ExceptHandler):
                is_broad = node.type is None or (
                    isinstance(node.type, ast.Name) and node.type.id in ("Exception", "BaseException")
                )
                is_bare_pass = len(node.body) == 1 and isinstance(node.body[0], ast.Pass)
                assert not (is_broad and is_bare_pass), f"Bare except pass in {py_file.name}:{node.lineno}"

    # 2. Static cross-platform portability & strict Windows-readiness gates (DQA-11)
    env = {**os.environ, "PYTHONUTF8": "1"}
    port_res = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "check_portability.py"), str(SCRIPT_PATH)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        env=env,
        check=False,
    )
    assert port_res.returncode == 0, port_res.stdout + port_res.stderr

    win_res = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "check_windows_readiness.py"), "--strict", str(SCRIPT_PATH)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        env=env,
        check=False,
    )
    assert win_res.returncode == 0, win_res.stdout + win_res.stderr

    # 3. .gitignore covers outputs/doctor_qa/
    gitignore_lines = [line.strip() for line in GITIGNORE_PATH.read_text(encoding="utf-8").splitlines()]
    assert "outputs/doctor_qa/" in gitignore_lines

    # 4. Rubric contains Opus verbatim lines, all 5 rubrics, and required verdict tokens
    rubric = RUBRIC_PATH.read_text(encoding="utf-8")
    assert dqa.VERBATIM_TIER_LINE in rubric
    assert dqa.VERBATIM_REVIEWGRAPH_LINE in rubric
    assert "DEGRADED_CAPTURE" in rubric
    assert "NOT_SCORABLE_DRY_RUN" in rubric
    for rubric_heading in (
        "1. Qt Layout & Visual Polish",
        "2. 3D & MPR Clinical Clarity",
        "3. Chairside Vietnamese UX Clarity",
        "4. Responsiveness & Blocking States",
        "5. Clinical Safety Trustworthiness",
    ):
        assert rubric_heading in rubric
