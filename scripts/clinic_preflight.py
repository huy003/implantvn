"""Read-only Chairside checks. Only fixed status fields leave the Slicer process."""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(globals().get("__file__", sys.argv[0])).resolve().parents[1]
EXTENSION = ROOT / "slicer" / "ImplantVN"
sys.path.insert(0, str(EXTENSION / "ImplantVNLib" / "logic"))
import launcher  # noqa: E402
sys.path.pop(0)

_MARKER = "IVN_PREFLIGHT "
_BOOL_FIELDS = ("runtime_ok", "utf8_ok", "dental_segmentator", "local_predictor")
_BUNDLE_STATES = ("missing", "invalid", "no_masks", "ready")


def _bundle_state(folder):
    """Hash only the fixed demo files. Never parse case metadata or scan the clinic folder."""
    from ImplantVNLib.logic.real_sample import BUNDLE_FORMAT, _sha256
    from ImplantVNLib.logic.real_segmentation import SEG_FILES

    manifest = folder / "manifest.json"
    if not manifest.is_file():
        return "missing"
    try:
        info = json.loads(manifest.read_text(encoding="utf-8"))
        if info["format"] != BUNDLE_FORMAT:
            return "invalid"
        for name in ("arrays.npz", "meta.json", *SEG_FILES):
            if name in SEG_FILES and not (folder / name).is_file():
                return "no_masks"
            if not (folder / name).is_file() or _sha256(folder / name) != info["sha256"][name]:
                return "invalid"
    except (OSError, TypeError, ValueError, KeyError):
        return "invalid"
    return "ready"


def _runtime_probe():
    sys.path[:0] = [str(ROOT), str(EXTENSION)]
    import ivn
    import slicer
    from ImplantVNLib.logic.env_check import run_env_check
    from ImplantVNLib.logic.real_segmentation import SEG_DATASET, SegmentationUnavailable, _segmentator_paths

    check = run_env_check(ROOT)
    module = getattr(slicer.modules, "implantvn", None)
    right_build = (module is not None and Path(module.path).resolve().parent == EXTENSION
                   and Path(ivn.__file__).resolve().parents[1] == ROOT)
    try:
        home = Path(os.environ.get("IVN_SEG_HOME") or Path.home() / "ImplantVN_seg")
        model = _segmentator_paths(home)["results"] / SEG_DATASET
        predictor = any(model.rglob("checkpoint_final.pth"))
    except (SegmentationUnavailable, OSError):
        predictor = False
    folder = launcher.bundle_root(ROOT, os.environ)
    return {
        "runtime_ok": check.ok and check.slicer_present and right_build,
        "slicer_version": check.slicer_version,
        "utf8_ok": check.utf8_ok and sys.getfilesystemencoding().lower() == "utf-8"
                   and os.environ.get("PYTHONUTF8") == "1",
        "dental_segmentator": check.dental_segmentator_available,
        "local_predictor": predictor,
        "device": check.device,
        "bundles": {key: _bundle_state(folder / key) if folder else "missing" for key in launcher.CASES},
    }


def _safe_fields(data):
    """Discard logs, report paths, exception details, GPU names and unknown fields."""
    version = str(data.get("slicer_version"))
    fields = {name: data.get(name) is True for name in _BOOL_FIELDS}
    fields["slicer_version"] = version if re.fullmatch(r"\d{1,2}\.\d{1,2}\.\d{1,3}", version) else None
    fields["device"] = data.get("device") if data.get("device") in ("cpu", "cuda", "mps") else "unknown"
    states = data.get("bundles")
    states = states if isinstance(states, dict) else {}
    fields["bundles"] = {key: states.get(key) if states.get(key) in _BUNDLE_STATES else "unknown"
                         for key in launcher.CASES}
    return fields


def _query_slicer(exe, env):
    command = [str(exe), "--no-splash", "--no-main-window", "--additional-module-paths", str(EXTENSION),
               "--python-script", str(ROOT / "scripts" / "clinic_preflight.py"), "--", "--probe"]
    child = subprocess.run(command, env={**env, "PYTHONUTF8": "1"}, capture_output=True,
                           text=True, encoding="utf-8", errors="replace", timeout=120, check=True)
    for line in child.stdout.splitlines():
        if line.startswith(_MARKER):
            data = json.loads(line[len(_MARKER):])
            if isinstance(data, dict):
                return data
    return {}


def _nvidia_visible():
    """Probe the driver independently of PyTorch. Do not collect device names or identifiers."""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    try:
        result = subprocess.run([exe, "--query-gpu=index", "--format=csv,noheader"],
                                env={**os.environ, "PYTHONUTF8": "1"}, capture_output=True, timeout=10)
        return result.returncode == 0 and any(line.strip().isdigit() for line in result.stdout.splitlines())
    except (OSError, subprocess.SubprocessError):
        return None


def preflight(bundle_dir=None):
    system = {"darwin": "macOS", "win32": "Windows"}.get(sys.platform, "Other")
    exe, folder, free, data = None, None, None, {}
    try:
        exe = launcher.find_slicer()
        env = launcher.build_environment(ROOT, bundle_dir=bundle_dir)
        folder = env.get(launcher.BUNDLE_ENV)
        free = round(shutil.disk_usage(folder or ROOT).free / 2**30, 1)
        if exe:
            data = _query_slicer(exe, env)
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError):
        pass
    report = _safe_fields(data)
    version = report["slicer_version"]
    supported = bool(version and tuple(map(int, version.split("."))) >= (5, 8))
    ok = supported and report["runtime_ok"] and report["utf8_ok"] and bool(free)
    if not folder:
        report["bundles"] = dict.fromkeys(launcher.CASES, "missing")
    report.update(platform=system, slicer_found=bool(exe), disk_free_gib=free,
                  bundle_dir_found=bool(folder), ok=ok, nvidia_visible=_nvidia_visible(),
                  offline_ready=ok and all(state == "ready" for state in report["bundles"].values()))
    return report


def main(argv=None):
    parser = launcher.SafeParser(prog="clinic_preflight.py")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--bundle-dir", type=Path)
    args = parser.parse_args(argv)
    report = preflight(args.bundle_dir)
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print("ImplantVN Chairside", report["platform"], "OK" if report["ok"] else "BLOCKED")
        print("Slicer", report["slicer_version"] or "unavailable", "| UTF-8", report["utf8_ok"],
              "| Free GiB", report["disk_free_gib"])
        print("DentalSegmentator", report["dental_segmentator"], "| Local predictor", report["local_predictor"])
        print("GPU/CPU (Slicer)", report["device"], "| NVIDIA driver sees GPU",
              report["nvidia_visible"] if report["nvidia_visible"] is not None else "unknown")
        print("Offline demos", "OK" if report["offline_ready"] else "INCOMPLETE")
        for key, state in report["bundles"].items():
            print(" ", key, state)
        if not report["ok"]:
            print("Check IMPLANTVN_SLICER_EXE (Slicer 5.8+), UTF-8 and disk space.")
        if not report["offline_ready"]:
            print("Check IMPLANTVN_DEMO_BUNDLE_DIR and cached masks.")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    if "--probe" in sys.argv[1:] and hasattr(sys.modules.get("slicer"), "mrmlScene"):
        import slicer

        try:
            print(_MARKER + json.dumps(_safe_fields(_runtime_probe()), ensure_ascii=False), flush=True)
        except Exception:
            slicer.util.exit(1)
        else:
            slicer.util.exit(0)
    else:
        raise SystemExit(main())
