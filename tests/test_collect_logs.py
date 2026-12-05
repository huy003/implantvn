"""Tests for scripts/collect_logs.py and scripts/make_snapshot.py."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import zipfile
from pathlib import Path

from scripts.collect_logs import build_bundle
from scripts.collect_logs import main as collect_logs_main
from scripts.make_snapshot import main as make_snapshot_main


def _init_git_repo(repo_dir: Path) -> str:
    subprocess.run(["git", "init"], cwd=str(repo_dir), check=True, capture_output=True)
    subprocess.run(
        ["git", "config", "user.email", "test@implantvn.local"],
        cwd=str(repo_dir),
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["git", "config", "user.name", "ImplantVN Test"],
        cwd=str(repo_dir),
        check=True,
        capture_output=True,
    )
    (repo_dir / "README.md").write_text("ImplantVN temp repo\n", encoding="utf-8")
    subprocess.run(["git", "add", "README.md"], cwd=str(repo_dir), check=True, capture_output=True)
    subprocess.run(
        ["git", "commit", "-m", "Initial test commit"],
        cwd=str(repo_dir),
        check=True,
        capture_output=True,
    )
    short_hash = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"],
        cwd=str(repo_dir),
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    ).stdout.strip()
    return short_hash


def _create_forbidden_files(root: Path) -> list[Path]:
    forbidden_rel_paths = [
        "scan.dcm",
        "SCAN_UPPER.DCM",
        "series.dicom",
        "upper.stl",
        "LOWER.PLY",
        "crown.obj",
        "volume.nii",
        "mask.nii.gz",
        "MASK_UPPER.NII.GZ",
        "seg.nrrd",
        "seg.nhdr",
        "dose.mha",
        "dose.mhd",
        "slice.png",
        "pano.jpg",
        "pano.jpeg",
        "thumb.bmp",
        "micro.tif",
        "micro.tiff",
        "cases/IVN-001/raw/patient.dcm",
        "cases/IVN-001/notes.txt",
        "nested/cases/IVN-002/manifest.json",
    ]
    created: list[Path] = []
    for rel in forbidden_rel_paths:
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"FAKE_CLINICAL_DATA")
        created.append(p)
    return created


def test_collect_logs_excludes_phi_and_cases_in_git_repo(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    short_hash = _init_git_repo(repo)

    # Place forbidden files inside repo, inside logs/, and inside a separate drop dir.
    _create_forbidden_files(repo)
    logs_dir = repo / "logs"
    logs_dir.mkdir()
    (logs_dir / "leak.dcm").write_bytes(b"PHI")
    (logs_dir / "safe_runtime.log").write_text("ok log line\n", encoding="utf-8")

    extra_dir = tmp_path / "extra_drop"
    extra_dir.mkdir()
    _create_forbidden_files(extra_dir)
    (extra_dir / "safe_note.txt").write_text("safe diagnostic note\n", encoding="utf-8")

    # Add workstation_report.json containing a fake user home path to verify sanitization.
    user_home = str(Path.home())
    report_path = repo / "scripts" / "workstation_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(
            {
                "os": "Windows-10",
                "python": sys.version.split()[0],
                "slicer_path": f"{user_home}/AppData/Local/Slicer.exe",
                "win_path": "C:\\Users\\dr_nguyen\\Desktop\\Slicer.exe",
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    pytest_log = tmp_path / "pytest.log"
    pytest_log.write_text("85 passed in 3.20s\n", encoding="utf-8")
    tb_file = tmp_path / "traceback.txt"
    tb_file.write_text("Traceback (most recent call last):\n  ValueError: synthetic\n", encoding="utf-8")

    out_dir = tmp_path / "bundle_out"
    rc = collect_logs_main(
        [
            "--repo-root",
            str(repo),
            "--out",
            str(out_dir),
            "--pytest-log",
            str(pytest_log),
            "--traceback",
            str(tb_file),
            "--extra",
            str(repo),
            str(extra_dir),
            str(repo / "scan.dcm"),
            str(repo / "cases" / "IVN-001" / "raw" / "patient.dcm"),
        ]
    )
    assert rc == 0

    zips = list(out_dir.glob(f"*-{short_hash}.zip"))
    assert len(zips) == 1

    with zipfile.ZipFile(zips[0], "r") as zf:
        names = set(zf.namelist())
        assert "git_commit.txt" in names
        assert "pip_freeze.txt" in names
        assert "workstation_report.json" in names
        assert "pytest_output.txt" in names
        assert "traceback.txt" in names
        assert "manifest.json" in names

        # Verify NO forbidden extensions or cases/ paths ever enter the zip.
        forbidden_exts = (
            ".dcm",
            ".dicom",
            ".stl",
            ".ply",
            ".obj",
            ".nii",
            ".nii.gz",
            ".nrrd",
            ".nhdr",
            ".mha",
            ".mhd",
            ".png",
            ".jpg",
            ".jpeg",
            ".bmp",
            ".tif",
            ".tiff",
        )
        for member in names:
            low = member.lower()
            assert "cases/" not in low, f"cases/ leaked into zip: {member}"
            assert not any(low.endswith(ext) for ext in forbidden_exts), (
                f"Forbidden file leaked into zip: {member}"
            )

        git_txt = zf.read("git_commit.txt").decode("utf-8")
        assert short_hash in git_txt

        pip_txt = zf.read("pip_freeze.txt").decode("utf-8")
        assert "python:" in pip_txt

        ws_txt = zf.read("workstation_report.json").decode("utf-8")
        assert "dr_nguyen" not in ws_txt
        assert user_home not in ws_txt
        assert "<USER_HOME>" in ws_txt

        pytest_txt = zf.read("pytest_output.txt").decode("utf-8")
        assert "85 passed" in pytest_txt

        tb_txt = zf.read("traceback.txt").decode("utf-8")
        assert "ValueError: synthetic" in tb_txt

        manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
        assert manifest["commit"] == short_hash
        assert manifest["excluded_count"] > 0
        assert set(manifest["included_files"]) == names


def test_collect_logs_outside_git_and_run_pytest(tmp_path: Path) -> None:
    non_git = tmp_path / "plain_dir"
    non_git.mkdir()
    _create_forbidden_files(non_git)
    (non_git / "test_mini.py").write_text(
        "def test_ok():\n    assert 1 + 1 == 2\n", encoding="utf-8"
    )

    out_dir = tmp_path / "out"
    rc = collect_logs_main(
        [
            "--repo-root",
            str(non_git),
            "--out",
            str(out_dir),
            "--run-pytest",
            "--extra",
            str(non_git / "cases" / "IVN-001" / "notes.txt"),
        ]
    )
    assert rc == 0

    zips = list(out_dir.glob("*-unknown.zip"))
    assert len(zips) == 1
    with zipfile.ZipFile(zips[0], "r") as zf:
        names = set(zf.namelist())
        assert "git_commit.txt" in names
        assert "unknown" in zf.read("git_commit.txt").decode("utf-8")
        assert "pytest_output.txt" in names
        assert "1 passed" in zf.read("pytest_output.txt").decode("utf-8")
        assert "cases/IVN-001/notes.txt" not in names
        manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
        assert manifest["excluded_count"] >= 1


def test_collect_logs_dry_run_creates_no_zip(tmp_path: Path, capsys) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    _init_git_repo(repo)
    _create_forbidden_files(repo)

    out_dir = tmp_path / "dry_out"
    rc = collect_logs_main(
        [
            "--repo-root",
            str(repo),
            "--out",
            str(out_dir),
            "--extra",
            str(repo / "upper.stl"),
            str(repo / "cases" / "IVN-001" / "raw" / "patient.dcm"),
            "--dry-run",
        ]
    )
    assert rc == 0
    assert not out_dir.exists()

    captured = capsys.readouterr().out
    assert "[DRY RUN]" in captured
    assert "git_commit.txt" in captured
    assert "pip_freeze.txt" in captured
    assert "manifest.json" in captured
    assert "upper.stl" in captured
    assert "patient.dcm" in captured


def test_make_snapshot_excludes_untracked_and_cases(tmp_path: Path, capsys) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    short_hash = _init_git_repo(repo)

    # Create untracked files that must NEVER be in the git archive snapshot.
    for rel in (
        ".venv/lib/site.py",
        "cases/IVN-001/scan.dcm",
        "inbox/win.zip",
        "logs/run.log",
        "untracked_secret.txt",
    ):
        p = repo / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("must not be archived\n", encoding="utf-8")

    out_dir = tmp_path / "dist"
    rc = make_snapshot_main(["--repo-root", str(repo), "--out", str(out_dir)])
    assert rc == 0

    expected_zip = out_dir / f"implantvn-{short_hash}.zip"
    assert expected_zip.is_file()

    captured = capsys.readouterr().out
    expected_sha256 = hashlib.sha256(expected_zip.read_bytes()).hexdigest()
    assert short_hash in captured
    assert expected_sha256 in captured

    with zipfile.ZipFile(expected_zip, "r") as zf:
        names = set(zf.namelist())
        assert f"implantvn-{short_hash}/README.md" in names
        for member in names:
            assert "cases/" not in member
            assert ".venv/" not in member
            assert "inbox/" not in member
            assert "logs/" not in member
            assert "untracked_secret.txt" not in member


def test_collect_logs_strict_allowlist_and_dicom_magic_rejection(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    _init_git_repo(repo)

    extra_dir = tmp_path / "drop"
    extra_dir.mkdir()

    dicom_payload = b"\x00" * 128 + b"DICM\x02\x00\x00\x00UL\x04\x00\x01\x00\x00\x00"
    im_no_ext = extra_dir / "IM0001"
    im_no_ext.write_bytes(dicom_payload)

    uid_dicom = extra_dir / "1.2.840.10008.1.2"
    uid_dicom.write_bytes(dicom_payload)

    raw_no_ext = extra_dir / "RAWDATA"
    raw_no_ext.write_bytes(b"NO_EXTENSION_PLAIN_BYTES")

    dump_bin = extra_dir / "dump.bin"
    dump_bin.write_bytes(b"\x89BINARY_BLOB\x00\x01\x02")

    disguised_txt = extra_dir / "disguised.txt"
    disguised_txt.write_bytes(dicom_payload)

    safe_txt = extra_dir / "NOTES.TXT"
    safe_txt.write_text(f"safe log from {Path.home()}/secret\n", encoding="utf-8")

    # Also test --pytest-log, --traceback, and --workstation-report with DICOM magic bytes.
    fake_pytest_log = tmp_path / "pytest_dicom.log"
    fake_pytest_log.write_bytes(dicom_payload)
    fake_tb = tmp_path / "tb_dicom.txt"
    fake_tb.write_bytes(dicom_payload)
    fake_ws = tmp_path / "ws_dicom.json"
    fake_ws.write_bytes(dicom_payload)

    out_dir = tmp_path / "out"
    result = build_bundle(
        repo_root=repo,
        out_dir=out_dir,
        workstation_report=fake_ws,
        pytest_log=fake_pytest_log,
        traceback_path=fake_tb,
        extra=[extra_dir],
    )

    skipped_map = {Path(p).name: reason for p, reason in result["skipped"]}
    assert skipped_map["IM0001"] == "dicom_magic"
    assert skipped_map["1.2.840.10008.1.2"] == "dicom_magic"
    assert skipped_map["RAWDATA"] == "not_allowlisted"
    assert skipped_map["dump.bin"] == "not_allowlisted"
    assert skipped_map["disguised.txt"] == "dicom_magic"
    assert skipped_map["pytest_dicom.log"] == "dicom_magic"
    assert skipped_map["tb_dicom.txt"] == "dicom_magic"
    assert skipped_map["ws_dicom.json"] == "dicom_magic"

    zip_path = result["zip_path"]
    assert zip_path.is_file()
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = set(zf.namelist())
        for banned in (
            "IM0001",
            "1.2.840.10008.1.2",
            "RAWDATA",
            "dump.bin",
            "disguised.txt",
            "workstation_report.json",
            "pytest_output.txt",
            "traceback.txt",
        ):
            assert all(banned not in member for member in names), (
                f"Rejected file leaked into zip: {banned}"
            )
        assert "extra/NOTES.TXT" in names
        notes_txt = zf.read("extra/NOTES.TXT").decode("utf-8")
        assert "<USER_HOME>" in notes_txt
        assert str(Path.home()) not in notes_txt


def test_collect_logs_dry_run_reports_allowlist_and_dicom_magic_skips(
    tmp_path: Path, capsys
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    _init_git_repo(repo)

    extra_dir = tmp_path / "dry_extra"
    extra_dir.mkdir()
    dicom_payload = b"\x00" * 128 + b"DICM\x02\x00\x00\x00"
    (extra_dir / "IM0001").write_bytes(dicom_payload)
    (extra_dir / "dump.bin").write_bytes(b"\x00\x01\x02\x03")
    (extra_dir / "disguised.txt").write_bytes(dicom_payload)
    (extra_dir / "ok.json").write_text('{"ok": true}\n', encoding="utf-8")

    out_dir = tmp_path / "dry_out"
    rc = collect_logs_main(
        [
            "--repo-root",
            str(repo),
            "--out",
            str(out_dir),
            "--extra",
            str(extra_dir),
            "--dry-run",
        ]
    )
    assert rc == 0
    assert not out_dir.exists()

    captured = capsys.readouterr().out
    assert "[DRY RUN]" in captured
    assert "extra/ok.json" in captured

    skipped_section = captured.split("Skipped forbidden files", 1)[1]
    assert "IM0001 (dicom_magic)" in skipped_section
    assert "dump.bin (not_allowlisted)" in skipped_section
    assert "disguised.txt (dicom_magic)" in skipped_section
