"""Packaging and local benchmark unit tests. No private bundles, login or desktop required."""
from __future__ import annotations

import ast
import csv
import hashlib
import json
import os
from pathlib import Path, PureWindowsPath
import re
import stat
import struct
import subprocess
import sys
from unittest.mock import Mock, call
import zipfile
import zlib

import pytest

from scripts import bsr_windows_capture as capture
from scripts import package_windows_handoff as pack

ROOT = Path(__file__).resolve().parents[1]


def _git(root, *args):
    return subprocess.run(["git", *args], cwd=root, check=True, capture_output=True,
                          env={**os.environ, "PYTHONUTF8": "1"}).stdout.decode("utf-8").strip()


def _commit(root):
    _git(root, "add", "-f", ".")
    _git(root, "-c", "user.name=Test", "-c", "user.email=test@example.invalid",
         "-c", "commit.gpgsign=false", "commit", "-m", "fixture")


@pytest.fixture
def repo(tmp_path):
    root = tmp_path / "source"
    root.mkdir()
    _git(root, "init")
    for name in pack.REQUIRED:
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"echo fixture\r\n" if name.endswith((".bat", ".ps1")) else b"# sample")
    _commit(root)
    return root


def _build(root, out):
    return pack.main(["--repo-root", str(root), "--out", str(out), "--json"])


def _verify(root, out):
    return pack.main(["--repo-root", str(root), "--verify-zip", str(out), "--json"])


def test_real_tracked_repository_smoke(tmp_path, capsys, monkeypatch):
    out = tmp_path / "handoff.zip"
    assert _build(ROOT, out) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["git_head_sha"] == _git(ROOT, "rev-parse", "HEAD")
    assert _verify(ROOT, out) == 0
    assert json.loads(capsys.readouterr().out) == result
    recipient = PureWindowsPath("C:" + os.sep, "Users", "Clinic")
    fixture_seen = False
    with zipfile.ZipFile(out) as archive:
        names = set(archive.namelist())
        assert {pack.PREFIX + rel for rel in pack.REQUIRED | pack.GUIDES} <= names
        assert pack.PREFIX + "scripts/bsr_windows_capture.py" in names
        assert all(info.date_time == (2026, 1, 1, 0, 0, 0) for info in archive.infolist())
        assert max(map(len, names)) <= 180
        assert not any("/real_lower/" in name or "/real_upper/" in name for name in names)
        manifest = json.loads(archive.read(pack.MANIFEST))
        assert manifest["schema"] == "dibix.windows_handoff_manifest/1"
        assert len(manifest["files"]) == len(names) - 1 == result["file_count"]
        for entry in manifest["files"]:
            raw = archive.read(entry["path"])
            assert len(raw) == entry["size_bytes"] and hashlib.sha256(raw).hexdigest() == entry["sha256"]
            assert str(Path.home()).encode().lower() not in raw.lower()
            if not fixture_seen and entry["path"].startswith(pack.PREFIX + "tests/"):
                fixture_seen = str(recipient).encode().lower() in raw.lower().replace(b"\\\\", b"\\")
            if entry["path"].endswith((".ps1", ".bat")):
                assert raw.isascii() and b"\r\n" in raw and b"\n" not in raw.replace(b"\r\n", b"")
    assert fixture_seen
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: recipient))
    assert _verify(ROOT, out) == 0
    assert json.loads(capsys.readouterr().out) == result


def test_setup_contract_and_python39():
    raw = (ROOT / "scripts/setup_windows.ps1").read_bytes()
    assert b"\n" not in raw.replace(b"\r\n", b"")
    script = raw.decode("ascii")
    for switch in ("SkipTests", "FullTests", "SkipNativeDlls", "InstallGPU", "Launch"):
        assert "[switch]$" + switch in script
    assert script.index("--build --out-dir $RepoRoot") < script.index("if ($SkipTests)")
    assert "--verify-dir $RepoRoot --require-manifest" in script
    assert "VTK/Python" in script and "Write-Warning" in script
    assert "ImplantVNLib.logic.launcher import find_slicer" in script and "NA-MIC" not in script
    assert "Slicer=detected" in script and "Slicer=not_found" in script
    assert 'dibix_windows_package_check.py") --json' in script and "UNDER_SPEC" in script
    assert r'& (Join-Path $RepoRoot "scripts\setup_windows_nnunet_gpu.ps1")' in [line.strip() for line in script.splitlines()]
    assert r'& (Join-Path $RepoRoot "scripts\Launch_DIBIX_Studio.bat") --mode demo' in script
    assert all(s not in script.lower() for s in ("invoke-webrequest", "curl ", "wget ", "executionpolicy bypass"))
    for path in (Path(__file__), Path(pack.__file__), Path(capture.__file__)):
        ast.parse(path.read_text(encoding="utf-8"), feature_version=(3, 9))


def test_setup_redirected_native_calls_restore_error_preference():
    script = (ROOT / "scripts/setup_windows.ps1").read_text(encoding="ascii")
    lines = [line.strip() for line in script.splitlines() if line.strip() and not line.strip().startswith("#")]
    guarded = []
    for index, line in enumerate(lines):
        if not line.startswith("& "):
            continue
        if not (re.search(r">(?![=])|\|\s*Out-Null", line) or "dibix_windows_package_check.py" in line
                or "windows_smoke_bundle.py" in line):
            continue
        guarded.append(line)
        assert lines[index - 3:index] == [
            "$prevEap = $ErrorActionPreference", "try {", '$ErrorActionPreference = "Continue"',
        ], line
        assert re.fullmatch(r"\$\w+Exit = \$LASTEXITCODE", lines[index + 1]), line
        restore = index + 2
        if lines[restore] == "} catch {":
            assert lines[restore + 1] == "return $false"
            restore += 2
        assert lines[restore:restore + 3] == [
            "} finally {", "$ErrorActionPreference = $prevEap", "}",
        ], line
    for marker in ("@PrefixArgs", "--build", "--verify-dir", "find_slicer", "dibix_windows_package_check.py",
                   "windows_smoke_bundle.py", "build_demo_bundles.py"):
        assert any(marker in command for command in guarded)


def test_runbook_unblocks_only_after_verification():
    text = (ROOT / "docs/RUNBOOK_WINDOWS_FRIEND_TEST_VI.md").read_text(encoding="utf-8")
    assert (text.index("Get-FileHash") < text.index("--verify-zip")
            < text.index("Get-ChildItem -Recurse | Unblock-File")
            < text.index("Set-ExecutionPolicy -Scope Process RemoteSigned")
            < text.index("setup_windows.ps1"))


def test_recipient_home_does_not_invalidate_verified_package(repo, tmp_path, monkeypatch):
    home = PureWindowsPath("C:" + os.sep, "Users", "Clinic")
    fixture = repo / "tests" / "sample.py"
    fixture.parent.mkdir()
    fixture.write_bytes(("# " + str(home / "fixture.txt").lower()).encode("ascii"))
    _commit(repo)
    out = tmp_path / "handoff.zip"
    assert _build(repo, out) == 0
    with zipfile.ZipFile(out) as archive:
        assert archive.read(pack.PREFIX + "tests/sample.py") == fixture.read_bytes()
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    assert _verify(repo, out) == 0
    assert pack.verify_zip(out, repo)["ok"]
    with pytest.raises(pack.HandoffError, match="HOST_PATH"):
        pack.build_zip(repo, tmp_path / "would_leak.zip")


def test_clean_allowlist_and_reproducibility(repo, tmp_path, capsys):
    allowed = {"requirements-dev.txt", "native/m/build_x.py", "native/m/README.txt", "native/m/a.hpp",
               "native/m/CMakeLists.txt", "packaging/windows/logo.ico", "config/a.json", "tests/test_ok.py"}
    excluded = {"native/m/x" + s for s in (".dll", ".so", ".dylib", ".o", ".obj", ".a", ".lib", ".pdb", ".exp")}
    excluded.update({"config/a.local.json", "AGENTS.md", "PROJECT_CONTEXT.md", "docs/no.md", "native/m/no.py",
                     "packaging/windows/x.py", "tests/real_upper/manifest.json", "scripts/scan.dcm",
                     "ivn/test.stl", "slicer/Other/x.py", "outputs/demo_bundles/real_lower/mesh.stl"})
    excluded.update("config/catalogs/" + sub + "/x.json" for sub in ("pdfs", "staging", "local"))
    for name in allowed | excluded:
        p = repo / name
        p.parent.mkdir(exist_ok=True, parents=True)
        p.write_bytes(b"# MZ and %PDF- and DICM here are sample tokens")
    _commit(repo)
    (repo / "AGENTS.md").write_bytes(b"ignored")
    out = tmp_path / "handoff.zip"
    assert _build(repo, out) == 0
    data = out.read_bytes()
    assert _build(repo, out) == 0 and data == out.read_bytes()
    with zipfile.ZipFile(out) as archive:
        assert set(archive.namelist()) == {pack.MANIFEST} | {pack.PREFIX + p for p in allowed | pack.REQUIRED}
    dirty = repo / "tests/untracked.py"
    dirty.write_bytes(b"# new")
    assert _build(repo, out) == 2 and out.read_bytes() == data
    _git(repo, "add", "tests/untracked.py")
    assert _build(repo, out) == 2
    assert str(tmp_path) not in capsys.readouterr().out


@pytest.mark.parametrize("name", [
    "/abs.py", "../out.py", "Z:/drive.py", "scripts/dir/../x.py", "scripts/./x.py", "scripts//x.py",
    "scripts/NUL", "scripts/aux.py", "scripts/PRN.py", "scripts/CON.log.py", "scripts/com9/a.py",
    "scripts/CONIN$/a.py", "scripts/conout$/a.py", "scripts/conin$.py", "scripts/ConOut$.test.py",
    "scripts/LPT1.py", "scripts/bad /x.py", "scripts/bad./x.py", "scripts/\\x.py", "scripts/x\x01.py",
    *["scripts/a" + c + ".py" for c in '<>:"|?*'],
])
def test_windows_names(name):
    with pytest.raises(pack.HandoffError):
        pack._check_name(pack.PREFIX + name)


def test_prefix_counts_toward_limit():
    prefix = pack.PREFIX + "scripts/"
    stem = "a" * (180 - len(prefix) - 3)
    pack._check_name(prefix + stem + ".py")
    with pytest.raises(pack.HandoffError):
        pack._check_name(prefix + stem + "b.py")


def test_magic_uses_fixed_offsets_only():
    for payload in (b"MZ", b"%PDF-", bytes(128) + b"DICM"):
        with pytest.raises(pack.HandoffError, match="FORBIDDEN_BINARY"):
            pack._check_data("tests/fixture.py", payload, ROOT)
        pack._check_data("tests/fixture.py", b"# " + payload, ROOT)


def test_atomic_publish_failure_preserves_destination(repo, tmp_path, monkeypatch):
    out = tmp_path / "handoff.zip"
    out.write_bytes(b"previous")

    def fail(staged, dest):
        assert dest == out and staged.parent == dest.parent
        assert pack.verify_zip(staged, repo)["ok"]
        raise PermissionError("locked")

    monkeypatch.setattr(pack, "atomic_replace_with_retry", fail)
    assert _build(repo, out) == 2 and out.read_bytes() == b"previous"
    assert set(tmp_path.iterdir()) == {repo, out}


@pytest.mark.parametrize("bad", [b"%PDF-1", b"MZ", b"0" * 128 + b"DICM", b"home", b"root",
                                 b"\xef\xbb\xbfhello\r\n", b"x\n", b"x\r\ny\n", b"x\r\ny\r"])
def test_block_bytes_before_publication(repo, tmp_path, bad, capsys):
    source = repo / "scripts/setup_windows.ps1"
    if bad in (b"home", b"root"):
        bad = str(Path.home() if bad == b"home" else repo.resolve()).swapcase().encode() + b"\r\n"
    source.write_bytes(bad)
    _commit(repo)
    out = tmp_path / "old.zip"
    out.write_bytes(b"keep")
    assert _build(repo, out) == 2
    assert out.read_bytes() == b"keep"
    assert str(repo) not in capsys.readouterr().out


@pytest.mark.parametrize("change", ["digest", "size", "extra", "missing", "case", "symlink", "time",
                                     "traversal", "forbidden", "host", "magic", "script", "manifest"])
def test_standalone_zip_audit(repo, tmp_path, change):
    original = tmp_path / "good.zip"
    assert _build(repo, original) == 0
    bad = tmp_path / "bad.zip"
    target = pack.PREFIX + "scripts/setup_windows.ps1"
    with zipfile.ZipFile(original) as src, zipfile.ZipFile(bad, "w") as dest:
        for item in src.infolist():
            data = src.read(item)
            if item.filename == target:
                if change == "missing":
                    continue
                if change == "digest":
                    data = b"X" + data[1:]
                elif change == "symlink":
                    item.external_attr = (stat.S_IFLNK | 0o777) << 16
                elif change == "time":
                    item.date_time = (2024, 1, 1, 0, 0, 0)
                elif change == "host":
                    data = str(repo).swapcase().encode() + b"\r\n"
                elif change == "magic":
                    data = b"MZ\r\n"
                elif change == "script":
                    data = b"echo bad\n"
            if item.filename == pack.MANIFEST:
                if change == "manifest":
                    continue
                if change == "size":
                    obj = json.loads(data)
                    obj["files"][0]["size_bytes"] += 1
                    data = pack._manifest(obj["git_head_sha"], obj["files"])
            dest.writestr(item, data)
        additions = {"extra": "scripts/extra.py", "case": "scripts/SETUP_WINDOWS.ps1",
                     "traversal": "ivn/../x.py", "forbidden": "docs/extra.md"}
        if change in additions:
            pack._write(dest, pack.PREFIX + additions[change], b"extra\r\n")
    assert _verify(repo, bad) == 2


def _link(path, target):
    try:
        path.symlink_to(target, target_is_directory=target.is_dir())
    except OSError:
        pytest.skip("OS does not grant symlink creation")


def test_reject_linked_sources_and_destinations(repo, tmp_path):
    linked = tmp_path / "alias"
    _link(linked, tmp_path)
    assert _build(repo, linked / "new/out.zip") == 2
    _link(repo / "scripts/link.py", repo / "ivn/frames.py")
    _commit(repo)
    assert _build(repo, tmp_path / "out.zip") == 2
    assert capture.main(["init", "--out-dir", str(linked / "qa"), "--case-label", "QA-01"]) == 2
    assert capture.main(["init", "--out-dir", str(ROOT), "--case-label", "QA-01"]) == 2


def test_darwin_root_links_are_exact_and_only_allowed_as_ancestors(tmp_path, monkeypatch):
    assert not pack._darwin_root_link(tmp_path / "tmp")
    if sys.platform == "darwin":
        for name in ("tmp", "var", "etc"):
            link = Path("/") / name
            assert pack._check_chain(link / "probe") == Path("/private") / name / "probe"
            with pytest.raises(pack.HandoffError):
                pack._check_chain(link)
        monkeypatch.setattr(os, "readlink", lambda p: "private/other")
        with pytest.raises(pack.HandoffError):
            pack._check_chain(Path("/tmp") / "probe")
    else:
        assert not pack._darwin_root_link(Path("/tmp"))


@pytest.fixture
def session(tmp_path):
    out = tmp_path / "local"
    assert capture.main(["init", "--out-dir", str(out), "--case-label", "BENCH-R46-01"]) == 0
    assert json.loads((out / "bsr_plan.json").read_bytes()) == {
        "coordinate_frame": "CBCT_LPS", "units": "mm", "sites": [],
    }
    assert list(json.loads((out / "bsr_timings.json").read_bytes())["steps"]) == list(capture.STEPS)
    return out


def _step(out, *args):
    return capture.main(["step", "--out-dir", str(out), *args])


def _png():
    chunk = capture._chunk
    return (capture.PNG + chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0))
            + b"".join(chunk(tag, b"private") for tag in (
                b"tEXt", b"iTXt", b"zTXt", b"eXIf", b"tIME", b"iCCP", b"vpAg", b"pHYs"))
            + chunk(b"IDAT", zlib.compress(b"\x00\x11\x22\x33")) + chunk(b"IEND", b""))


def test_png_preserves_only_pixels_palette_and_color_chunks():
    header = capture.PNG + capture._chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 3, 0, 0, 0))
    colors = (capture._chunk(b"gAMA", struct.pack(">I", 45455))
              + capture._chunk(b"cHRM", struct.pack(">8I", 31270, 32900, 64000, 33000, 30000, 60000, 15000, 6000))
              + capture._chunk(b"sRGB", b"\0")
              + capture._chunk(b"PLTE", b"\x11\x22\x33") + capture._chunk(b"tRNS", b"\x80"))
    pixels = capture._chunk(b"IDAT", zlib.compress(b"\0\0")) + capture._chunk(b"IEND", b"")
    png = header + colors + capture._chunk(b"abCD", b"private") + pixels
    assert capture._clean_png(png) == header + colors + pixels
    assert b"private" not in capture._clean_png(_png())


@pytest.mark.parametrize("error", [None, OSError(), AttributeError()])
def test_screen_requests_dpi_awareness_before_metrics(monkeypatch, error):
    win = Mock()
    user = win.user32
    user.SetProcessDPIAware.side_effect = error
    user.GetSystemMetrics.return_value = 0
    monkeypatch.setattr(capture.ctypes, "windll", win, raising=False)
    monkeypatch.setattr(sys, "platform", "win32")
    with pytest.raises(capture.CaptureError, match="INVALID_SCREEN_SIZE"):
        capture._screen_png()
    assert user.mock_calls[:3] == [call.SetProcessDPIAware(), call.GetSystemMetrics(0), call.GetSystemMetrics(1)]


def _pair(out):
    # Closed tetrahedron in separate files, matching FDI poses, no clinical input.
    vertices = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)]
    faces = [(0, 2, 1), (0, 1, 3), (0, 3, 2), (1, 2, 3)]
    stl = bytes(80) + struct.pack("<I", len(faces))
    for face in faces:
        points = [x for i in face for x in vertices[i]]
        stl += struct.pack("<12fH", 0, 0, 0, *points, 0)
    plan = {"coordinate_frame": "CBCT_LPS", "units": "mm", "sites": {
        "46": {"platform_lps": [0, 0, 0], "apex_lps": [0, 0, -10], "diameter_mm": 4.1}
    }}
    args = ["finalize", "--out-dir", str(out)]
    for name in ("dibix", "bsr"):
        mesh = out / (name + ".stl")
        pose = out / (name + "_plan.json")
        mesh.write_bytes(stl)
        pose.write_text(json.dumps(plan), encoding="utf-8")
        args.extend(["--" + name + "-stl", str(mesh), "--" + name + "-plan", str(pose)])
    return args


def test_manual_pair_csv_png_and_benchmark(session, capsys, monkeypatch):
    png = session / "private_file.png"
    png.write_bytes(_png())
    assert _step(session, "--step", "01", "--elapsed-s", "5", "--screenshot", str(png), "--notes", "manual") == 0
    with monkeypatch.context() as ctx:
        ns = iter([1000000000, 3500000000])
        ctx.setattr(capture.time, "time_ns", lambda: next(ns))
        assert _step(session, "--step", "02", "--start") == 0
        assert _step(session, "--step", "02", "--stop") == 0
    saved = (session / "bsr/screenshots/01.png").read_bytes()
    assert b"private" not in saved and saved.startswith(capture.PNG)
    assert capture._clean_png(saved) == saved
    csv_path = session / "dibix.csv"
    csv_path.write_text("step,dibix_seconds\n01,12\n02,1\n", encoding="utf-8")
    args = _pair(session) + ["--dibix-timings", str(csv_path)]
    assert capture.main(args) == 0
    manifest = (session / "pair_manifest.json").read_text(encoding="utf-8")
    printed = capsys.readouterr()
    assert "benchmark_vs_bsr.py" in printed.out and "--timings" in printed.out
    assert str(session) not in manifest + printed.out + printed.err
    assert ".png" not in manifest and "private_file" not in manifest
    obj = json.loads(manifest)
    assert obj["schema"] == "dibix.bsr_day1_pair_manifest/1"
    assert obj["screenshots"]["01"] == {"sha256": hashlib.sha256(saved).hexdigest(), "size_bytes": len(saved)}
    with (session / "timings.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.reader(stream))
    assert rows == [["step", "dibix_seconds", "bsr_seconds", "notes"],
                    ["01", "12.0", "5.0", "manual"], ["02", "1.0", "2.5", ""]]
    assert capture.main(args + ["--run-benchmark"]) == 0
    report = json.loads((session / "benchmark_report.json").read_bytes())
    assert report["case_label"] == "BENCH-R46-01"
    assert (session / "benchmark_report.md").is_file()


def test_json_timing_and_exact_subprocess(session, monkeypatch):
    assert _step(session, "--step", "09", "--elapsed-s", "12") == 0
    path = session / "input.json"
    path.write_bytes(b'{"steps":[{"step":"09","dibix_seconds":13}]}')
    seen = []

    def run(cmd, **kwargs):
        seen.append(cmd)
        assert cmd[:2] == [sys.executable, str(ROOT / "scripts/benchmark_vs_bsr.py")]
        assert cmd[cmd.index("--timings") + 1] == str(session / "timings.csv")
        assert kwargs["shell"] is False and kwargs["env"]["PYTHONUTF8"] == "1"
        assert cmd[-2:] == ["--pairing-attestation", "operator_attested"]
        return subprocess.CompletedProcess(cmd, 7)

    monkeypatch.setattr(capture.subprocess, "run", run)
    args = _pair(session) + ["--dibix-timings", str(path), "--pairing-attestation",
                             "operator_attested", "--run-benchmark"]
    assert capture.main(args) == 7
    assert len(seen) == 1
    for bad in (b'{"09":1,"09":2}', b'{"01":5}', b'{"09":NaN}', b'{"09":0}'):
        path.write_bytes(bad)
        assert capture.main(args) == 2
    assert len(seen) == 1


def test_without_dibix_times_never_invent_zero(session, capsys):
    assert _step(session, "--step", "08", "--elapsed-s", "12") == 0
    assert capture.main(_pair(session)) == 0
    assert "--timings" not in capsys.readouterr().out
    assert "08,,12.0," in (session / "timings.csv").read_text(encoding="utf-8")


def test_invalid_step_tokens_timer_and_png(session, capsys):
    secret = "forbidden@example.invalid"
    assert capture.main(["init", "--out-dir", str(session / "bad"), "--case-label", secret]) == 2
    before = (session / "bsr_timings.json").read_bytes()
    for bad in ("0", "-2", "nan", "inf"):
        assert _step(session, "--step", "01", "--elapsed-s", bad) == 2
    assert _step(session, "--step", "01", "--stop") == 2
    assert _step(session, "--step", "01", "--start", "--notes", secret) == 2
    with pytest.raises(SystemExit):
        _step(session, "--step", secret, "--start")
    for data in (b"wrong", _png()[:-1], _png() + b"trailing", _png().replace(b"private", b"invalid")):
        png = session / "bad.png"
        png.write_bytes(data)
        assert _step(session, "--step", "01", "--start", "--screenshot", str(png)) == 2
    assert before == (session / "bsr_timings.json").read_bytes()
    captured = capsys.readouterr()
    assert secret not in captured.out + captured.err
    assert _step(session, "--step", "01", "--start") == 0
    assert _step(session, "--step", "01", "--start") == 2
    assert capture.main(_pair(session)) == 2


def test_output_link_after_init_and_platform_error(session, tmp_path, capsys, monkeypatch):
    with monkeypatch.context() as ctx:
        ctx.setattr(sys, "platform", "darwin")
        assert _step(session, "--step", "01", "--elapsed-s", "2", "--capture-screen") == 2
        assert "SCREEN_CAPTURE_WIN32_ONLY" in capsys.readouterr().err
    target = tmp_path / "keep.png"
    target.write_bytes(b"preserve")
    _link(session / "bsr/screenshots/01.png", target)
    png = session / "safe.png"
    png.write_bytes(_png())
    assert _step(session, "--step", "01", "--start", "--screenshot", str(png)) == 2
    assert target.read_bytes() == b"preserve"
