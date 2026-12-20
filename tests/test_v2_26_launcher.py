"""Offline tests for launcher boundaries. The Qt/MRML checks run separately in Slicer."""
from __future__ import annotations

import hashlib
import importlib
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import clinic_preflight as clinic
from scripts import launch_implantvn_chairside as chairside

launcher = clinic.launcher


def _file(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.touch()
    path.chmod(0o755)
    return path


def test_mac_locations_overrides_and_fallback(tmp_path):
    home = tmp_path / "Phòng khám"
    suffix = Path("Applications") / "Slicer.app" / "Contents" / "MacOS" / "Slicer"
    options = dict(platform="darwin", home=home, applications=tmp_path / "Applications")
    assert launcher.find_slicer({}, **options) is None
    user = _file(home / suffix)
    assert launcher.find_slicer({}, **options) == user
    system = _file(tmp_path / suffix)
    assert launcher.find_slicer({}, **options) == system
    overrides = {"IMPLANTVN_SLICER_EXE": str(tmp_path), "SLICER_EXE": str(user)}
    assert launcher.find_slicer(overrides, **options) == user
    custom = _file(tmp_path / "Other App" / "Slicer")
    overrides["IMPLANTVN_SLICER_EXE"] = str(custom)
    assert launcher.find_slicer(overrides, **options) == custom


def test_windows_numeric_versions_and_program_files(tmp_path):
    local, shared = tmp_path / "Local", tmp_path / "Program Files"
    env = {"LOCALAPPDATA": str(local), "ProgramFiles": str(shared)}
    _file(shared / "Slicer 4.11" / "Slicer.exe")
    _file(shared / "Slicer 5.preview" / "Slicer.exe")
    assert launcher.find_slicer(env, platform="win32") is None
    installed = _file(shared / "Slicer 5.9.9" / "Slicer.exe")
    assert launcher.find_slicer(env, platform="win32") == installed
    latest = _file(local / "slicer.org" / "Slicer 5.10.1" / "Slicer.exe")
    assert launcher.find_slicer(env, platform="win32") == latest
    env["SLICER_EXE"] = str(installed)
    assert launcher.find_slicer(env, platform="win32") == installed


@pytest.mark.parametrize("platform", ["darwin", "win32"])
def test_isolated_environment_and_bundle_priority(tmp_path, platform):
    original = {"PYTHONUTF8": "0", "PYTHONHOME": "other", "PYTHONPATH": "old", "LANG": "C"}
    folder = tmp_path / "outputs" / "demo_bundles"
    _file(folder / "real_lower" / "manifest.json")
    child = launcher.build_environment(tmp_path, original, platform=platform)
    assert child["PYTHONUTF8"] == "1" and child["IMPLANTVN_NO_AUTOLOAD"] == "1"
    assert "PYTHONPATH" not in child and "PYTHONHOME" not in child
    assert original["PYTHONUTF8"] == "0" and launcher.BUNDLE_ENV not in original
    assert child[launcher.BUNDLE_ENV] == str(folder)
    if platform == "darwin":
        assert child["LANG"] == child["LC_ALL"] == "en_US.UTF-8"
    else:
        assert child["LANG"] == "C" and "LC_ALL" not in child
    other = tmp_path / "gói mẫu"
    _file(other / "real_upper" / "manifest.json")
    assert launcher.build_environment(tmp_path, child, bundle_dir=other)[launcher.BUNDLE_ENV] == str(other)
    assert launcher.BUNDLE_ENV not in launcher.build_environment(tmp_path, {launcher.BUNDLE_ENV: str(tmp_path)})


def test_command_round_trip_and_rejected_arguments(tmp_path, capsys):
    folder = tmp_path / "gói mẫu"
    exe = tmp_path / "Slicer App"
    cmd = launcher.build_command(exe, tmp_path, case="real_upper", mode="audit", bundle_dir=folder,
                                 headless_smoke=True)
    assert cmd[:10] == [str(exe), "--no-splash", "--no-main-window",
                        "--ignore-slicerrc", "--disable-settings",
                        "--additional-module-paths",
                        str(tmp_path / "slicer" / "ImplantVN"), "--python-script",
                        str(tmp_path / "scripts" / "launch_implantvn_chairside.py"), "--"]
    assert "--ignore-slicerrc" in cmd and "--disable-settings" in cmd
    for options in (cmd[9:], cmd[10:]):
        args = launcher.parse_args(options)
        assert (args.case, args.mode, args.bundle_dir, args.headless_smoke) == ("real_upper", "audit", folder, True)
    assert launcher.parse_args([]).mode == "demo"
    assert launcher.build_command(exe, tmp_path) == cmd[:9]
    with pytest.raises(SystemExit):
        launcher.parse_args(["--case", "PRIVATE_CASE"])
    with pytest.raises(ValueError):
        launcher.build_command(exe, case="PRIVATE_CASE")
    assert "PRIVATE_CASE" not in capsys.readouterr().err


def test_host_cli_never_forwards_slicer_output(monkeypatch, tmp_path, capsys):
    folder = tmp_path / "PRIVATE_PATH"
    _file(folder / "real_lower" / "manifest.json")
    monkeypatch.setattr(launcher, "find_slicer", lambda: folder / "Slicer")

    def launch(cmd, **options):
        assert options["stdout"] == options["stderr"] == subprocess.DEVNULL
        assert options["env"][launcher.BUNDLE_ENV] == str(folder)
        assert options["env"]["PYTHONUTF8"] == "1"
        assert cmd[-1] == "--headless-smoke"
        raise OSError("PRIVATE_PATH")

    monkeypatch.setattr(subprocess, "run", launch)
    assert launcher.main(["--bundle-dir", str(folder), "--case", "real_lower", "--headless-smoke"]) == 1
    output = capsys.readouterr()
    assert "PRIVATE_PATH" not in output.out + output.err


def test_nvidia_driver_query_returns_only_availability(monkeypatch):
    monkeypatch.setattr(clinic.shutil, "which", lambda name: name)
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: SimpleNamespace(stdout=b"0\r\n1\r\n", returncode=0))
    assert clinic._nvidia_visible() is True
    monkeypatch.setattr(clinic.shutil, "which", lambda name: None)
    assert clinic._nvidia_visible() is None


def test_preflight_filters_all_output(monkeypatch, tmp_path, capsys):
    secret = "PRIVATE_NAME_432"
    base = tmp_path / secret
    _file(base / "real_upper" / "manifest.json")
    monkeypatch.setenv(launcher.BUNDLE_ENV, str(base))
    monkeypatch.setattr(clinic, "_nvidia_visible", lambda: True)
    monkeypatch.setattr(launcher, "find_slicer", lambda: base / "Slicer")
    probe = {"runtime_ok": True, "utf8_ok": True, "device": "cuda", "slicer_version": "5.10.1",
             "dental_segmentator": True, "local_predictor": True, "warnings": [secret],
             "repo_root": str(base), "bundles": dict.fromkeys(launcher.CASES, "ready")}
    monkeypatch.setattr(clinic, "_query_slicer", lambda exe, env: probe)
    assert clinic.main(["--json"]) == 0
    output = capsys.readouterr()
    assert secret not in output.out + output.err
    report = json.loads(output.out)
    assert report["offline_ready"] and report["device"] == "cuda" and report["disk_free_gib"] > 0
    probe.update(device=secret, slicer_version=secret, bundles={"real_lower": secret})
    assert clinic.main([]) == 1
    output = capsys.readouterr()
    assert secret not in output.out + output.err
    assert "BLOCKED" in output.out and "INCOMPLETE" in output.out


def test_failed_probe_does_not_echo_process_output(monkeypatch, capsys):
    import io

    class _TimeoutProc:
        def __init__(self, cmd, **kwargs):
            assert kwargs["env"]["PYTHONUTF8"] == "1"
            assert kwargs["stdout"] == subprocess.PIPE and kwargs["stderr"] == subprocess.PIPE
            self.pid = 0
            self.stdout = io.BytesIO(b"")
            self.stderr = io.BytesIO(b"PRIVATE_PATH")
            self.returncode = None

        def poll(self):
            return self.returncode

        def wait(self, timeout=None):
            if self.returncode is None:
                raise subprocess.TimeoutExpired(["PRIVATE_PATH"], 1, stderr="PRIVATE_PATH")
            return self.returncode

        def terminate(self):
            self.returncode = -15

        def kill(self):
            self.returncode = -9

    monkeypatch.setattr(launcher, "find_slicer", lambda: Path("PRIVATE_PATH"))
    monkeypatch.setattr(clinic, "_nvidia_visible", lambda: None)
    monkeypatch.setattr(subprocess, "Popen", _TimeoutProc)
    assert clinic.main(["--json"]) == 1
    output = capsys.readouterr()
    parsed = json.loads(output.out)
    assert not parsed["offline_ready"]
    assert parsed["slicer_timed_out"] is True
    assert parsed["probe_status"] == "timeout"
    assert "PRIVATE_PATH" not in output.out + output.err


def test_offline_bundle_requires_manifest_and_cached_masks(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(clinic.EXTENSION))
    sample = importlib.import_module("ImplantVNLib.logic.real_sample")
    assert clinic._bundle_state(tmp_path) == "missing"
    names = ("arrays.npz", "meta.json", "seg.npz", "seg_meta.json")
    manifest = {"format": sample.BUNDLE_FORMAT, "sha256": {n: hashlib.sha256(b"test").hexdigest() for n in names}}
    (tmp_path / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
    for name in names[:2]:
        (tmp_path / name).write_bytes(b"test")
    assert clinic._bundle_state(tmp_path) == "no_masks"
    for name in names[2:]:
        (tmp_path / name).write_bytes(b"test")
    assert clinic._bundle_state(tmp_path) == "ready"
    (tmp_path / names[0]).write_bytes(b"changed")
    assert clinic._bundle_state(tmp_path) == "invalid"


@pytest.mark.parametrize("requested,loaded", [("real_lower", "real_lower"), ("real_upper", "real_lower")])
def test_smoke_checks_selected_case_and_closes_scene(requested, loaded):
    events = []
    session = SimpleNamespace(workflow_mode="demo", demo_bundle=None, demo_scene=None)

    def open_case(key, *, async_load=None):
        assert async_load is False  # The smoke check inspects the scene immediately.
        events.append(key)
        session.demo_bundle = SimpleNamespace(case_key=loaded)
        session.demo_scene = SimpleNamespace(mesh_nodes=[1], volume_node=SimpleNamespace(GetImageData=lambda: 1))

    def clear(flag):
        events.append(("clear", flag))
        session.demo_bundle = session.demo_scene = None

    window = chairside.ChairsideWindow.__new__(chairside.ChairsideWindow)
    window.window = SimpleNamespace(show=lambda: None, hide=lambda: None)
    window.manager = SimpleNamespace(threeDWidget=lambda i: i, sliceWidget=lambda name: name)
    window.slicer = SimpleNamespace(app=SimpleNamespace(processEvents=lambda: None),
                                    mrmlScene=SimpleNamespace(Clear=clear), util=SimpleNamespace(exit=events.append))
    window.widget = SimpleNamespace(layout=SimpleNamespace(addWidget=lambda w: None),
                                    exit=lambda: None, cleanup=lambda: events.append("cleanup"))
    advanced = SimpleNamespace(setChecked=lambda checked: None, checked=False)
    window.shell = SimpleNamespace(chairside=SimpleNamespace(pages=range(4), advanced=advanced),
                                   set_workflow_mode=lambda mode: None, session=session, open_case=open_case,
                                   root_widget=SimpleNamespace(visible=True))
    args = launcher.parse_args(["--headless-smoke", "--case", requested])
    if requested == loaded:
        window.start(args)
        window.shutdown()
    else:
        with pytest.raises(RuntimeError):
            window.start(args)
        window.shutdown(1)
    assert events == [requested, ("clear", 0), "cleanup", int(requested != loaded)]


def test_clinic_mode_launcher_and_chairside_mapping(tmp_path, capsys):
    assert launcher.MODES == ("demo", "audit", "clinic")
    assert launcher.parse_args([]).mode == "demo"

    parsed = launcher.parse_args(["--", "--mode", "clinic", "--headless-smoke"])
    assert (parsed.mode, parsed.case, parsed.bundle_dir, parsed.headless_smoke) == ("clinic", None, None, True)

    exe = tmp_path / "Slicer"
    cmd = launcher.build_command(exe, tmp_path, mode="clinic", headless_smoke=True)
    assert cmd[:10] == [
        str(exe), "--no-splash", "--no-main-window",
        "--ignore-slicerrc", "--disable-settings",
        "--additional-module-paths", str(tmp_path / "slicer" / "ImplantVN"),
        "--python-script", str(tmp_path / "scripts" / "launch_implantvn_chairside.py"),
        "--",
    ]
    assert cmd[9:] == ["--", "--mode", "clinic", "--headless-smoke"]
    assert launcher.parse_args(cmd[9:]) == parsed

    for bad_argv in (
        ["--mode", "clinic", "--case", "real_lower"],
        ["--", "--mode", "clinic", "--case", "real_lower"],
        ["--case", "real_upper", "--mode", "clinic"],
        ["--mode=clinic", "--case=real_lower"],
    ):
        with pytest.raises(SystemExit) as exc_info:
            launcher.parse_args(bad_argv)
        assert exc_info.value.code == 2
        err = capsys.readouterr().err
        assert err == "Invalid options. Use --help.\n"
        assert "real_lower" not in err and "real_upper" not in err

    with pytest.raises(ValueError, match="Clinic mode"):
        launcher.build_command(exe, tmp_path, mode="clinic", case="real_lower")
    with pytest.raises(ValueError, match="Clinic mode"):
        launcher.build_command(exe, tmp_path, mode="clinic", case="real_upper")

    events = []
    mode_calls = []
    session = SimpleNamespace(workflow_mode="demo", demo_bundle=None, demo_scene=None)

    def set_workflow_mode(mode):
        mode_calls.append(mode)
        session.workflow_mode = mode

    def open_case(key):
        events.append(("open_case", key))

    def clear(flag):
        events.append(("clear", flag))
        session.demo_bundle = session.demo_scene = None

    window = chairside.ChairsideWindow.__new__(chairside.ChairsideWindow)
    window.window = SimpleNamespace(show=lambda: events.append("show"), hide=lambda: events.append("hide"))
    window.manager = SimpleNamespace(threeDWidget=lambda i: i, sliceWidget=lambda name: name)
    window.slicer = SimpleNamespace(
        app=SimpleNamespace(processEvents=lambda: None),
        mrmlScene=SimpleNamespace(Clear=clear),
        util=SimpleNamespace(exit=lambda code: events.append(("exit", code))),
    )
    window.widget = SimpleNamespace(
        layout=SimpleNamespace(addWidget=lambda w: None),
        exit=lambda: None,
        cleanup=lambda: events.append("cleanup"),
    )
    window.chrome = SimpleNamespace(
        sync=lambda: events.append(("sync", session.workflow_mode)),
        dispose=lambda: events.append("dispose"),
    )
    advanced = SimpleNamespace(setChecked=lambda checked: None, checked=False)
    window.shell = SimpleNamespace(
        chairside=SimpleNamespace(pages=range(4), advanced=advanced),
        set_workflow_mode=set_workflow_mode,
        session=session,
        open_case=open_case,
        root_widget=SimpleNamespace(visible=True),
    )

    with pytest.raises(ValueError, match="Clinic mode"):
        window.start(SimpleNamespace(mode="clinic", case="real_lower", headless_smoke=True))
    assert mode_calls == []
    assert events == []

    window.start(parsed)
    assert mode_calls == ["audit"]
    assert session.workflow_mode == "audit"
    assert session.demo_bundle is None and session.demo_scene is None
    assert not any(isinstance(e, tuple) and e[0] == "open_case" for e in events)
    assert events == [("sync", "audit"), "show", ("sync", "audit")]

    window.shutdown()
    assert events[-5:] == ["dispose", ("clear", 0), "cleanup", "hide", ("exit", 0)]
