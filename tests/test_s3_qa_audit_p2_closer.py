"""Stage 3 S3-QA-TESTS: Adversarial regression tests closing Opus audit findings:
- Step 2 R-PKG2-10: collect_logs.py explicit exclusion of raw Slicer_*.log / SlicerQT*.log,
  seg_tmp/, *.npz, *.nii*, *.dcm, *.stl and deep host-path / PHI scrubbing on launcher/crash logs.
- AUDIT_S2_6 F4: DOCTOR_QA_RUBRIC.md S2-1 Demo preview_only=True Undo/Redo contract.
- Static Python 3.9 AST & zero bare-except / broad-except-pass hygiene across WP files.
"""

from __future__ import annotations

import ast
import json
import os
from pathlib import Path
import subprocess
import sys
import zipfile

import pytest

from scripts import collect_logs

_REPO_ROOT = Path(__file__).resolve().parents[1]
_COLLECT_LOGS_PATH = _REPO_ROOT / "scripts" / "collect_logs.py"
_TEST_V2_201_PATH = _REPO_ROOT / "tests" / "test_v2_201_wire_primary_stability_loading_qc.py"
_RUBRIC_PATH = _REPO_ROOT / "docs" / "qa" / "DOCTOR_QA_RUBRIC.md"
_THIS_TEST_PATH = Path(__file__).resolve()


def _init_temp_git_repo(repo_dir: Path) -> str:
    subprocess.run(["git", "init"], cwd=str(repo_dir), check=True, capture_output=True)
    subprocess.run(
        ["git", "config", "user.email", "qa@implantvn.local"],
        cwd=str(repo_dir),
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["git", "config", "user.name", "ImplantVN QA"],
        cwd=str(repo_dir),
        check=True,
        capture_output=True,
    )
    (repo_dir / "README.md").write_text("S3 QA temp repo\n", encoding="utf-8")
    subprocess.run(["git", "add", "README.md"], cwd=str(repo_dir), check=True, capture_output=True)
    subprocess.run(
        ["git", "commit", "-m", "init"],
        cwd=str(repo_dir),
        check=True,
        capture_output=True,
    )
    return subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"],
        cwd=str(repo_dir),
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    ).stdout.strip()


def test_r_pkg2_10_is_forbidden_path_and_raw_slicer_log_classifier() -> None:
    must_reject_slicer_logs = (
        "Slicer_5.8.1_12345.log",
        "Slicer_32682_20261219_093500_123.log",
        "slicer_5.8.1_99999.LOG",
        "Slicer_5.8.1_12345.log.1",
        "Slicer_5.8.1_12345.log.txt",
        "SlicerQT.log",
        "SlicerQT_5.8.1_12345.log",
        "SlicerQT-5.8.1.log",
        "SlicerQT_12345.txt",
        "SlicerApp-real_12345.log",
        "Slicer-5.8.1.log",
        "Slicer.log",
        "Slicer.txt",
        "Slicer 5.8.1.log",
        "Slicer\u00a05.8.1.log",
        "Slicer.5.8.1.log",
        "Slicer5.8.1.log",
        "Slicer.QT.log",
        "Slicer_5.8.1_12345.log.",
        "Slicer_5.8.1_12345.log ",
        "Slicer_5.8.1_12345.log (1).json",
        "Slicer_5.8.1_12345.log (1)",
        "Slicer_5.8.1_12345.json",
        "SlicerQT.json",
        "SlicerQT_5.8.1.yaml",
        "SlicerApp.json",
        "copy_of_Slicer_5.8.1.log",
        "20261219_Slicer_5.8.1.log",
        "backup_SlicerQT_5.8.1.log",
        "my_slicerqt.log",
        "Slicer_5.8.1_12345.log::$DATA",
        # Unicode homoglyph (Cyrillic S / Qa, script small l) and Cf/invisible bypass attempts:
        "\u0405licer_5.8.1_12345.log",
        "S\u200blicer_5.8.1_12345.log",
        "SlicerQT\u200b_5.8.1.log",
        "S\u2113icer_5.8.1.log",
        "Slicer\u051bT.log",
        "S\u061clicer_5.8.1.log",
        "S\u180elicer_5.8.1.log",
        "S\u034flicer_5.8.1.log",
    )
    for bad_name in must_reject_slicer_logs:
        assert collect_logs.is_raw_slicer_log_name(bad_name) is True, bad_name
        forbidden, reason = collect_logs.is_forbidden_path(Path(bad_name))
        assert forbidden is True, bad_name
        assert reason == "forbidden raw Slicer log", (bad_name, reason)

    # Cross-platform Windows backslash paths must still be rejected on POSIX:
    backslash_targets = (
        (r"logs\Slicer_5.8.1_12345.log", "forbidden raw Slicer log"),
        (r"logs\nested\SLICERQT_123.LOG", "forbidden raw Slicer log"),
        (r"cases\IVN-001\notes.txt", "inside cases/ directory"),
        (r"seg_tmp\debug.log", "inside seg_tmp/ directory"),
        (r"sub\ivn_seg_abc\info.json", "inside seg_tmp/ directory"),
        (r"nested\scan.dcm:$DATA", "forbidden extension .dcm"),
    )
    for raw_win_path, expected_reason in backslash_targets:
        forbidden, reason = collect_logs.is_forbidden_path(Path(raw_win_path))
        assert forbidden is True, raw_win_path
        assert reason == expected_reason, (raw_win_path, reason, expected_reason)

    # Scripts/tools (.py) and normal DIBIX diagnostic logs must NOT be flagged as raw Slicer logs:
    allowed_dibix_logs = (
        "launch_20261219_093500.log",
        "crash_20261219_093501.log",
        "clinic_runtime.log",
        "pytest.log",
        "traceback.txt",
        "workstation_report.json",
        "slicer_smoke.py",
    )
    for ok_name in allowed_dibix_logs:
        assert collect_logs.is_raw_slicer_log_name(ok_name) is False, ok_name
        forbidden, _reason = collect_logs.is_forbidden_path(Path(ok_name))
        assert forbidden is False, ok_name

    # _safe_skipped_display redacts raw Slicer log basenames so embedded suffixes never echo:
    assert collect_logs._safe_skipped_display("/tmp/Slicer_5.8.1_NGUYEN_VAN_A.log") == "<REDACTED_SLICER_LOG>"
    assert collect_logs._safe_skipped_display(r"C:\Temp\SLICERQT_PATIENT_SECRET.LOG") == "<REDACTED_SLICER_LOG>"

    # Explicit clinical/array/temp exclusions required by R-PKG2-10 & R-PKG2-6:
    explicit_targets = (
        (Path("seg_tmp"), "inside seg_tmp/ directory"),
        (Path("seg_tmp/debug.log"), "inside seg_tmp/ directory"),
        (Path("logs/seg_tmp/plans.json"), "inside seg_tmp/ directory"),
        (Path("seg_tmp_retry/notes.txt"), "inside seg_tmp/ directory"),
        (Path("ivn_seg_parent_abcd/progress.json"), "inside seg_tmp/ directory"),
        (Path("seg.npz"), "forbidden extension .npz"),
        (Path("seg.npz.log"), "forbidden extension .npz"),
        (Path("seg.\uff4epz"), "forbidden extension .npz"),
        (Path("mask.npy"), "forbidden extension .npy"),
        (Path("volume_0000.nii.gz"), "forbidden extension .nii.gz"),
        (Path("VOLUME_0001.NII.GZ"), "forbidden extension .nii.gz"),
        (Path("volume.nii"), "forbidden extension .nii"),
        (Path("volume.nii.bz2"), "forbidden extension .nii"),
        (Path("volume.niigz"), "forbidden extension .nii*"),
        (Path("volume.nii_0000.log"), "forbidden extension .nii*"),
        (Path("patient.dcm"), "forbidden extension .dcm"),
        (Path("patient.d\u200bcm"), "forbidden extension .dcm"),
        (Path("patient.dcm.txt"), "forbidden extension .dcm"),
        (Path("guide.stl"), "forbidden extension .stl"),
        (Path("guide.stl.log"), "forbidden extension .stl"),
        (Path("scene.mrml"), "forbidden extension .mrml"),
        (Path("bundle.mrb"), "forbidden extension .mrb"),
    )
    for target_path, expected_reason in explicit_targets:
        forbidden, reason = collect_logs.is_forbidden_path(target_path)
        assert forbidden is True, target_path
        assert reason == expected_reason, (target_path, reason, expected_reason)


def test_collect_logs_excludes_slicer_logs_seg_tmp_npz_niigz_dcm_stl_everywhere(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    repo = tmp_path / "repo"
    (repo / "logs").mkdir(parents=True)
    short_sha = _init_temp_git_repo(repo)

    # Plant forbidden artifacts with unique secret PHI canaries in BOTH repo/logs/ and external drop dir.
    canaries = {
        "Slicer_5.8.1_12345.log": "CANARY_SLICER_581_PHI Loading C:\\Patients\\NGUYEN_VAN_A\\IM0001.dcm\n",
        "SlicerQT_5.8.1_12345.log": "CANARY_SLICERQT_PHI Loaded /Cases/TRAN_THI_B/upper.stl\n",
        "SlicerApp-real_999.log": "CANARY_SLICERAPP_PHI Open /Cases/LE_VAN_C/scene.mrml\n",
        "seg.npz": "CANARY_NPZ_PHI_PAYLOAD_994",
        "volume_0000.nii.gz": "CANARY_NIIGZ_PHI_PAYLOAD_995",
        "volume.nii_bak.log": "CANARY_NIISTAR_PHI_PAYLOAD_995B",
        "patient.dcm": "CANARY_DCM_PHI_PAYLOAD_996",
        "guide.stl": "CANARY_STL_PHI_PAYLOAD_997",
    }

    extra_drop = tmp_path / "dibix_drop"
    extra_drop.mkdir()

    for root_dir in (repo / "logs", extra_drop):
        for rel_name, secret_body in canaries.items():
            (root_dir / rel_name).write_text(secret_body, encoding="utf-8")
        seg_tmp_dir = root_dir / "seg_tmp"
        seg_tmp_dir.mkdir()
        (seg_tmp_dir / "nnunet_debug.log").write_text(
            "CANARY_SEGTMP_LOG_993 /Patients/PHAM_THI_D/cbct.nii.gz\n",
            encoding="utf-8",
        )
        (seg_tmp_dir / "plans.json").write_text(
            '{"patient": "CANARY_SEGTMP_JSON_993", "tmp": "seg_tmp"}\n',
            encoding="utf-8",
        )
        (seg_tmp_dir / "seg.npz").write_bytes(b"CANARY_SEGTMP_NPZ_993")

    # Also test an empty seg_tmp directory to verify directory-level pruning records the skip.
    empty_parent = tmp_path / "empty_seg_parent"
    (empty_parent / "seg_tmp").mkdir(parents=True)

    # Safe launcher & crash logs that SHOULD be collected, with host paths & PHI scrubbed!
    host_home = str(Path.home())
    (repo / "logs" / "launch_20261219_093500.log").write_text(
        f"[INFO] Booting DIBIX Studio from {host_home}/DIBIXStudio/slicer-runtime/Slicer.exe\n"
        r"[INFO] DIBIX_DATA_ROOT=C:\DIBIXData\u_a1b2c3d4e5f6\cases\NGUYEN_VAN_A" + "\n"
        r"[WARN] Extended path \\?\C:\DIBIXData\u_a1b2c3d4e5f6\tmp\NGUYEN_VAN_A\vol.nii.gz" + "\n"
        "[INFO] Launcher exit code: 0\n",
        encoding="utf-8",
    )
    (extra_drop / "crash_20261219_093501.log").write_text(
        'Traceback (most recent call last):\n'
        '  File "/opt2/dibix_clinic/NGUYEN_VAN_A/runner.py", line 88, in execute\n'
        "  File 'C:\\Users\\Bác sĩ Nguyễn\\AppData\\Local\\DIBIXStudio\\ui.py', line 19, in click\n"
        "ClinicImportError: Failed to parse 'NGUYEN_VAN_A/upper_jaw.stl' for patient_folder=NGUYEN_VAN_A_1985\n"
        "ENV: USERNAME=BacSiNguyen COMPUTERNAME=CLINIC-PC-NGUYEN TEMP=$TMPDIR/ivn_seg_parent_1/seg_tmp/NGUYEN_VAN_A.nii.gz\n",
        encoding="utf-8",
    )

    # Also attempt to smuggle Slicer_5.8.1_12345.log via --pytest-log, SlicerQT via --traceback,
    # and seg_tmp/plans.json via --workstation-report!
    out_dir = tmp_path / "out_bundle"
    rc = collect_logs.main(
        [
            "--repo-root",
            str(repo),
            "--out",
            str(out_dir),
            "--pytest-log",
            str(extra_drop / "Slicer_5.8.1_12345.log"),
            "--traceback",
            str(extra_drop / "SlicerQT_5.8.1_12345.log"),
            "--workstation-report",
            str(extra_drop / "seg_tmp" / "plans.json"),
            "--extra",
            str(extra_drop),
            str(empty_parent),
            str(extra_drop / "Slicer_5.8.1_12345.log"),
            str(extra_drop / "seg_tmp"),
            str(extra_drop / "seg.npz"),
            str(extra_drop / "volume_0000.nii.gz"),
            str(extra_drop / "patient.dcm"),
            str(extra_drop / "guide.stl"),
        ]
    )
    assert rc == 0
    cli_out = capsys.readouterr().out
    assert str(repo) not in cli_out
    assert str(extra_drop) not in cli_out
    assert host_home not in cli_out

    zips = list(out_dir.glob(f"*-{short_sha}.zip"))
    assert len(zips) == 1
    with zipfile.ZipFile(zips[0], "r") as zf:
        names = set(zf.namelist())
        # Legitimate launcher and crash logs are collected:
        assert "extra/logs/launch_20261219_093500.log" in names
        assert "extra/crash_20261219_093501.log" in names

        # Forbidden files & smuggled CLI targets MUST NOT be in the archive:
        assert "pytest_output.txt" not in names
        assert "traceback.txt" not in names
        assert "workstation_report.json" not in names
        for member in names:
            low = member.lower()
            assert "slicer_" not in low, member
            assert "slicerqt" not in low, member
            assert "slicerapp" not in low, member
            assert "seg_tmp" not in low, member
            assert not low.endswith((".npz", ".npy", ".nii", ".nii.gz", ".dcm", ".stl", ".mrml", ".mrb")), member

        # Zero canary strings, zero host paths, and zero PHI across EVERY byte of EVERY zip entry!
        banned_substrings = (
            "CANARY_SLICER_581_PHI",
            "CANARY_SLICERQT_PHI",
            "CANARY_SLICERAPP_PHI",
            "CANARY_SEGTMP_LOG_993",
            "CANARY_SEGTMP_JSON_993",
            "CANARY_SEGTMP_NPZ_993",
            "CANARY_NPZ_PHI_PAYLOAD_994",
            "CANARY_NIIGZ_PHI_PAYLOAD_995",
            "CANARY_NIISTAR_PHI_PAYLOAD_995B",
            "CANARY_DCM_PHI_PAYLOAD_996",
            "CANARY_STL_PHI_PAYLOAD_997",
            "NGUYEN_VAN_A",
            "TRAN_THI_B",
            "LE_VAN_C",
            "PHAM_THI_D",
            "Bác sĩ Nguyễn",
            "BacSiNguyen",
            "CLINIC-PC-NGUYEN",
            "DIBIXData",
            "u_a1b2c3d4e5f6",
            "opt2",
            "dibix_clinic",
            "upper_jaw.stl",
            host_home,
        )
        for member in sorted(names):
            text = zf.read(member).decode("utf-8")
            for secret in banned_substrings:
                assert secret not in text, f"Leaked {secret!r} inside zip member {member}:\n{text}"

        # Confirm diagnostic signal survived scrubbing in launcher & crash logs:
        launch_scrubbed = zf.read("extra/logs/launch_20261219_093500.log").decode("utf-8")
        assert "Launcher exit code: 0" in launch_scrubbed
        assert "<USER_HOME>" in launch_scrubbed
        assert "<REDACTED_PATH>" in launch_scrubbed

        crash_scrubbed = zf.read("extra/crash_20261219_093501.log").decode("utf-8")
        assert "Traceback (most recent call last):" in crash_scrubbed
        assert "line 88, in execute" in crash_scrubbed
        assert "ClinicImportError:" in crash_scrubbed

        manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
        assert ".npz" in manifest["excluded_extensions"]
        assert ".nii.gz" in manifest["excluded_extensions"]
        assert ".dcm" in manifest["excluded_extensions"]
        assert ".stl" in manifest["excluded_extensions"]
        assert "seg_tmp" in manifest["excluded_directories"]
        assert "Slicer_*.log" in manifest["excluded_log_patterns"]
        assert "SlicerQT*.log" in manifest["excluded_log_patterns"]

    # Also prove git status --short filters out tracked/staged Slicer_*.log, seg_tmp/, and *.npz:
    def _fake_git_cmd(cmd, cwd, timeout=30):
        if cmd[:2] == ["git", "rev-parse"]:
            if "--short" in cmd:
                return subprocess.CompletedProcess(cmd, 0, "def5678\n", "")
            if "--abbrev-ref" in cmd:
                return subprocess.CompletedProcess(cmd, 0, "team/S3-QA-TESTS\n", "")
            return subprocess.CompletedProcess(cmd, 0, "def5678901234567890\n", "")
        if cmd[:2] == ["git", "status"]:
            staged = "\n".join(
                [
                    "A  logs/Slicer_5.8.1_12345.log",
                    "A  logs/SlicerQT_5.8.1.log",
                    "A  seg_tmp/NGUYEN_VAN_A.txt",
                    "A  outputs/NGUYEN_VAN_A_seg.npz",
                    "A  outputs/NGUYEN_VAN_A_vol.nii.gz",
                    "M  README.md",
                ]
            )
            return subprocess.CompletedProcess(cmd, 0, staged + "\n", "")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(collect_logs, "_run_command", _fake_git_cmd)
    _short, git_txt = collect_logs.collect_git_info(repo)
    assert "README.md" in git_txt
    for forbidden_tok in ("Slicer_5.8.1", "SlicerQT", "seg_tmp", "NGUYEN_VAN_A", ".npz", ".nii.gz"):
        assert forbidden_tok not in git_txt, (forbidden_tok, git_txt)


def test_collect_logs_nested_dirs_symlinks_junctions_and_cases_pruning(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = tmp_path / "repo"
    (repo / "logs" / "nested" / "deep").mkdir(parents=True)
    _init_temp_git_repo(repo)

    extra_dir = tmp_path / "drop"
    (extra_dir / "level1" / "level2").mkdir(parents=True)

    # Nested case-insensitive raw Slicer logs inside both repo/logs/ and extra_dir:
    (repo / "logs" / "nested" / "deep" / "sLiCeR_5.8.1_777.LoG").write_text(
        "CANARY_NESTED_REPO_SLICER_LOG\n", encoding="utf-8"
    )
    (repo / "logs" / "nested" / "slicerqt_888.LOG").write_text(
        "CANARY_NESTED_REPO_SLICERQT\n", encoding="utf-8"
    )
    (repo / "logs" / "nested" / "deep" / "safe_nested.log").write_text(
        "nested safe ok\n", encoding="utf-8"
    )
    (extra_dir / "level1" / "level2" / "SLICER_5.8.1_999.LOG").write_text(
        "CANARY_NESTED_EXTRA_SLICER\n", encoding="utf-8"
    )
    (extra_dir / "level1" / "level2" / "SlicerQt-999.txt").write_text(
        "CANARY_NESTED_EXTRA_SLICERQT\n", encoding="utf-8"
    )
    (extra_dir / "level1" / "level2" / "safe_extra_nested.log").write_text(
        "extra nested safe ok\n", encoding="utf-8"
    )

    # cases/ directory pruning in _walk_safe_dir_files (even when nested inside logs/):
    cases_nested = repo / "logs" / "cases" / "NGUYEN_VAN_A"
    cases_nested.mkdir(parents=True)
    (cases_nested / "notes.txt").write_text("CANARY_CASES_PRUNED\n", encoding="utf-8")
    skipped_walk: list[tuple[str, str]] = []
    walked = collect_logs._walk_safe_dir_files(repo / "logs", skipped_walk)
    assert all("cases" not in p.parts for p in walked)
    assert any(reason == "inside cases/ directory" for _p, reason in skipped_walk)

    # Symlink file pointing to raw Slicer log, symlink dir, and broken symlink:
    outside_secret_dir = tmp_path / "outside_secret"
    outside_secret_dir.mkdir()
    secret_slicer_log = outside_secret_dir / "Slicer_5.8.1_SECRET.log"
    secret_slicer_log.write_text("CANARY_SYMLINK_SLICER_LOG\n", encoding="utf-8")
    outside_safe_name = outside_secret_dir / "innocent.log"
    outside_safe_name.write_text("CANARY_SYMLINK_OUTSIDE_DIR\n", encoding="utf-8")

    symlinks_ok = True
    sym_file = repo / "logs" / "innocent_alias.log"
    sym_dir = extra_dir / "linked_dir"
    sym_broken = extra_dir / "broken_link.log"
    sym_repo = tmp_path / "symlink_repo"
    try:
        os.symlink(secret_slicer_log, sym_file)
        os.symlink(outside_secret_dir, sym_dir)
        os.symlink(tmp_path / "does_not_exist.log", sym_broken)
        os.symlink(repo, sym_repo)
    except (OSError, NotImplementedError):
        symlinks_ok = False

    if symlinks_ok:
        # Direct is_forbidden_path on symlink whose TARGET is Slicer_*.log must reject:
        fb, fb_reason = collect_logs.is_forbidden_path(sym_file)
        assert fb is True and fb_reason == "forbidden raw Slicer log", (fb, fb_reason)

        res = collect_logs.build_bundle(
            repo_root=repo,
            out_dir=tmp_path / "out_sym",
            extra=[
                extra_dir,
                sym_file,
                sym_dir,
                sym_dir / "innocent.log",
                sym_broken,
            ],
        )
        with zipfile.ZipFile(res["zip_path"], "r") as zf:
            names = set(zf.namelist())
            assert "extra/logs/nested/deep/safe_nested.log" in names
            assert "extra/level1/level2/safe_extra_nested.log" in names
            for member in sorted(names):
                body = zf.read(member).decode("utf-8")
                low = member.lower()
                assert "slicer" not in low, member
                assert "innocent_alias" not in low, member
                assert "linked_dir" not in low, member
                assert "cases" not in low, member
                for canary in (
                    "CANARY_NESTED_REPO_SLICER_LOG",
                    "CANARY_NESTED_REPO_SLICERQT",
                    "CANARY_NESTED_EXTRA_SLICER",
                    "CANARY_NESTED_EXTRA_SLICERQT",
                    "CANARY_CASES_PRUNED",
                    "CANARY_SYMLINK_SLICER_LOG",
                    "CANARY_SYMLINK_OUTSIDE_DIR",
                ):
                    assert canary not in body, (canary, member)

        # build_bundle called with symlinked repo_root must not traverse logs/ or repo workstation_report.json:
        (repo / "scripts").mkdir(parents=True, exist_ok=True)
        (repo / "scripts" / "workstation_report.json").write_text(
            '{"canary": "CANARY_SYMLINK_REPO_WS"}\n', encoding="utf-8"
        )
        res_sym_repo = collect_logs.build_bundle(
            repo_root=sym_repo,
            out_dir=tmp_path / "out_sym_repo",
        )
        with zipfile.ZipFile(res_sym_repo["zip_path"], "r") as zf:
            names = set(zf.namelist())
            assert "workstation_report.json" not in names
            assert not any(n.startswith("extra/logs/") for n in names)
            for member in names:
                assert "CANARY_SYMLINK_REPO_WS" not in zf.read(member).decode("utf-8")
        assert any(r == "symlink_rejected" for _p, r in res_sym_repo["skipped"])

    # Simulated Windows NTFS junctions (both Python 3.12+ _IS_JUNCTION and 3.9-3.11 lstat reparse attrs):
    junc_dir = extra_dir / "ntfs_junction"
    junc_dir.mkdir()
    (junc_dir / "leaked_via_junction.log").write_text("CANARY_JUNCTION_LEAK\n", encoding="utf-8")

    monkeypatch.setattr(collect_logs, "_IS_JUNCTION", lambda p: Path(p).name == "ntfs_junction")
    res_junc1 = collect_logs.build_bundle(
        repo_root=repo,
        out_dir=tmp_path / "out_junc1",
        extra=[extra_dir, junc_dir, junc_dir / "leaked_via_junction.log"],
    )
    with zipfile.ZipFile(res_junc1["zip_path"], "r") as zf:
        for member in zf.namelist():
            assert "leaked_via_junction" not in member
            assert "CANARY_JUNCTION_LEAK" not in zf.read(member).decode("utf-8")
    assert any(r == "symlink_rejected" for _p, r in res_junc1["skipped"])

    monkeypatch.setattr(collect_logs, "_IS_JUNCTION", None)
    real_lstat = Path.lstat

    def _fake_lstat(self: Path, *args, **kwargs):
        st = real_lstat(self, *args, **kwargs)
        if self.name == "ntfs_junction":
            return type(
                "_FakeReparseStat",
                (),
                {"st_file_attributes": 0x0400, "st_reparse_tag": 0xA0000003},
            )()
        return st

    monkeypatch.setattr(Path, "lstat", _fake_lstat)
    res_junc2 = collect_logs.build_bundle(
        repo_root=repo,
        out_dir=tmp_path / "out_junc2",
        extra=[extra_dir, junc_dir, junc_dir / "leaked_via_junction.log"],
    )
    with zipfile.ZipFile(res_junc2["zip_path"], "r") as zf:
        for member in zf.namelist():
            assert "leaked_via_junction" not in member
            assert "CANARY_JUNCTION_LEAK" not in zf.read(member).decode("utf-8")
    assert any(r == "symlink_rejected" for _p, r in res_junc2["skipped"])


def test_collect_logs_adversarial_launcher_and_crash_host_path_phi_scrubbing() -> None:
    host_home = str(Path.home())
    adversarial_cases = [
        (
            r"[DEBUG][Qt] 19.12.2026 09:35:00 [] (unknown:0) - Loading DICOM from /data2/clinic_cases/Nguyen_Van_A/IM0001.dcm",
            ("data2", "clinic_cases", "Nguyen_Van_A", "IM0001.dcm"),
        ),
        (
            '  File "/opt2/dibix/Nguyen_Van_A/loader.py", line 42, in run',
            ("opt2", "dibix", "Nguyen_Van_A", "loader.py"),
        ),
        (
            "ValueError: Cannot read /workspace/patients_vn/Tran_Thi_B/volume_0000.nii.gz",
            ("workspace", "patients_vn", "Tran_Thi_B", "volume_0000.nii.gz"),
        ),
        (
            r"Crash in \\?\C:\DIBIXData\u_a1b2c3d4e5f6\tmp\Nguyen_Van_A\seg_tmp\vol.nii.gz",
            ("DIBIXData", "u_a1b2c3d4e5f6", "Nguyen_Van_A", "vol.nii.gz"),
        ),
        (
            r'Crash in "\\?\C:\Users\Bác sĩ Huy\AppData\Local\DIBIXStudio\logs\launch_1.log"',
            ("Bác sĩ Huy", "DIBIXStudio", "launch_1.log"),
        ),
        (
            r"Crash in \\?\UNC\ClinicNAS\Share\Nguyen_Van_A\patient.dcm",
            ("ClinicNAS", "Nguyen_Van_A", "patient.dcm"),
        ),
        (
            r"Volume crash \\?\Volume{01234567-89ab-cdef-0123-456789abcdef}\Cases\Tran_Thi_B\guide.stl",
            ("01234567-89ab", "Tran_Thi_B", "guide.stl"),
        ),
        (
            r"DIBIX_ENV=%DIBIX_DATA_ROOT%\cases\Nguyen_Van_A\raw\patient.dcm",
            ("DIBIX_DATA_ROOT", "Nguyen_Van_A", "patient.dcm"),
        ),
        (
            "TEMP=$TMPDIR/ivn_seg_parent_xyz/seg_tmp/Nguyen_Van_A.nii.gz",
            ("ivn_seg_parent_xyz", "Nguyen_Van_A"),
        ),
        (
            'sys.argv = ["/usr/local/bin/PythonSlicer", "/nas_volume/Nguyen_Van_A/case.mrml"]',
            ("/usr/local", "PythonSlicer", "nas_volume", "Nguyen_Van_A", "case.mrml"),
        ),
        (
            "FileNotFoundError: [Errno 2] No such file: 'Nguyen_Van_A/guide.stl'",
            ("Nguyen_Van_A", "guide.stl"),
        ),
        (
            "Corrupt files: Tran_Thi_B_seg.npz, Pham_Van_C_0000.nii.gz, Le_Thi_D.dcm",
            ("Tran_Thi_B", "Pham_Van_C", "Le_Thi_D", ".npz", ".nii.gz", ".dcm"),
        ),
        (
            f"Host path {host_home}/Patients/Nguyen_Van_A/notes.txt | patient_folder: Nguyen_Van_A | USERNAME=DrNguyen",
            (host_home, "Nguyen_Van_A", "DrNguyen"),
        ),
        (
            "USER=DrHuy HOSTNAME=CLINIC-PC-01 BN: Nguyen Van A",
            ("DrHuy", "CLINIC-PC-01", "Nguyen Van A"),
        ),
        (
            r"Error in relative\dir\cases\Nguyen_Van_A\notes.txt",
            ("Nguyen_Van_A", "notes.txt"),
        ),
        (
            ("a/b/c/d/" * 20) + "cases/Nguyen_Van_A/notes.txt",
            ("Nguyen_Van_A", "notes.txt"),
        ),
    ]
    for raw_line, forbidden_tokens in adversarial_cases:
        scrubbed = collect_logs.sanitize_text(raw_line)
        for tok in forbidden_tokens:
            assert tok not in scrubbed, f"Token {tok!r} escaped sanitize_text on {raw_line!r} -> {scrubbed!r}"

    # Verify JSON structure scrubbing also catches embedded clinical filenames and host paths:
    json_payload = {
        "launcher_exe": r"\\?\C:\Program Files\DIBIXStudio\slicer-runtime\Slicer.exe",
        "posix_mount": "/custom_nas/clinic_2026/Nguyen_Van_A/session.json",
        "failed_mesh": "Nguyen_Van_A_guide.stl",
        "patient_folder": "Nguyen_Van_A_1985",
        "USERNAME": "DrNguyen",
        "exit_code": 1,
    }
    sanitized_json = collect_logs.sanitize_json_value(json_payload)
    dumped = json.dumps(sanitized_json, ensure_ascii=False)
    for tok in ("DIBIXStudio", "custom_nas", "Nguyen_Van_A", "guide.stl", "DrNguyen"):
        assert tok not in dumped, (tok, dumped)
    assert sanitized_json["exit_code"] == 1


def test_doctor_qa_rubric_documents_demo_preview_only_undo_without_redo() -> None:
    rubric_text = _RUBRIC_PATH.read_text(encoding="utf-8")
    for required_token in (
        "S2-1",
        "preview_only=True",
        "PlacementEditor._history",
        "CADCommandStack",
        "undo_hits >= 1",
        "not redo_ran",
        "ReviewGraph",
    ):
        assert required_token in rubric_text, f"Missing {required_token!r} in DOCTOR_QA_RUBRIC.md"
    assert str(Path.home()) not in rubric_text
    assert "/Users/" not in rubric_text
    assert "C:\\Users\\" not in rubric_text


def test_static_py39_ast_zero_bare_except_and_portability_gates() -> None:
    target_py_files = (
        _COLLECT_LOGS_PATH,
        _TEST_V2_201_PATH,
        _THIS_TEST_PATH,
    )
    for py_file in target_py_files:
        src = py_file.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(py_file), feature_version=(3, 9))
        for node in ast.walk(tree):
            if isinstance(node, ast.ExceptHandler):
                assert node.type is not None, f"Bare `except:` forbidden in {py_file.name}:{node.lineno}"
                is_broad = isinstance(node.type, ast.Name) and node.type.id in ("Exception", "BaseException")
                is_pass = len(node.body) == 1 and isinstance(node.body[0], ast.Pass)
                assert not (is_broad and is_pass), (
                    f"Broad `except {node.type.id}: pass` forbidden in {py_file.name}:{node.lineno}"
                )

    env = {**os.environ, "PYTHONUTF8": "1"}
    port_res = subprocess.run(
        [sys.executable, str(_REPO_ROOT / "scripts" / "check_portability.py"), str(_COLLECT_LOGS_PATH)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        env=env,
        check=False,
    )
    assert port_res.returncode == 0, port_res.stdout + port_res.stderr

    win_res = subprocess.run(
        [
            sys.executable,
            str(_REPO_ROOT / "scripts" / "check_windows_readiness.py"),
            "--strict",
            str(_COLLECT_LOGS_PATH),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        env=env,
        check=False,
    )
    assert win_res.returncode == 0, win_res.stdout + win_res.stderr
