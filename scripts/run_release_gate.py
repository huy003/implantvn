"""Run static checks (--quick, default) and/or the two-bundle Slicer 5.8.1 checks (--slicer).

Set IMPLANTVN_DEMO_BUNDLE_DIR and, if needed, IMPLANTVN_SLICER_EXE.
Only fixed step names, statuses and exit codes are printed, as JSON.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXTENSION = ROOT / "slicer" / "ImplantVN"
sys.path.insert(0, str(EXTENSION / "ImplantVNLib" / "logic"))
import launcher
sys.path.pop(0)

QUICK = (
    ("check_portability.py",),
    ("check_windows_readiness.py", "--strict"),
    ("check_wp_gate.py", "--exhaustion-status"),
)
STEP_TIMEOUT_SECONDS = 1800
_OPEN_EXHAUSTION_RE = re.compile(r"\bopen=([1-9]\d*)\b")

# Slicer can exit successfully after a script import error. Require evidence
# from the Qt/MRML path as well as the exit code, including both demo cases.
SLICER = {
    "slicer_session_roundtrip_check.py": ("[V2-31] Slicer 5.8.1", "{case} PASS undo/redo", "clinic synthetic PASS"),
    "slicer_canal_edit_check.py": ("[V2-35] {case} PASS",),
    "slicer_reg_fit_bite_check.py": ("{case} PASS FIT", "PASS case switch and scene close"),
    "slicer_prosthetic_print_check.py": ("Slicer {case} 3 templates, collisions, MRML, ReviewGraph PASS",),
    "slicer_sinus_graft_check.py": ("[V2-34] {case}", "ReviewGraph and Clear(0) PASS"),
    "slicer_pano_cpr_check.py": ("{case} PASS external curve",),
    "slicer_tooth_seg_check.py": ("{case} PASS Qt/MRML",),
    "slicer_reg_drag_check.py": ("{case} PASS drag", "scene close PASS"),
    "slicer_multi_implant_check.py": ("{case} Qt/MRML PASS",),
    "slicer_insertion_and_drill_check.py": ("{case} PASS 2 previews",),
    "slicer_window_check.py": ("{case} VTK PASS",),
    "slicer_e2e_real_chain.py": ("{case}: PASS",),
    "slicer_l5_widgets_check.py": ("{case} M6-03 export: PASS",),
    "slicer_chairside_check.py": ("{case} four PASS", "{case} nine-demo PASS", "scene close PASS"),
}


def _run(name, command, env, markers=()):
    step = {"step": name}
    try:
        # Process-tree runner: a hung Slicer.exe launcher (grandchild holding the pipe) can never
        # outlive the timeout, and the whole tree is killed (taskkill /T /F or killpg).
        child = launcher.run_tree(
            command, cwd=ROOT,
            env={**env, "PYTHONUTF8": "1", "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"},
            encoding="utf-8", errors="replace", timeout=STEP_TIMEOUT_SECONDS,
        )
    except subprocess.TimeoutExpired:
        return {**step, "status": "timeout"}
    except (OSError, ValueError):
        return {**step, "status": "launch_error"}
    if child.returncode:
        return {**step, "status": "failed", "exit_code": child.returncode}
    if name == "check_wp_gate.py" and _OPEN_EXHAUSTION_RE.search(child.stdout or ""):
        return {**step, "status": "open_exhaustion_items"}
    if any(marker.format(case=key) not in child.stdout for key in launcher.CASES for marker in markers):
        return {**step, "status": "missing_evidence"}
    return {**step, "status": "passed"}


def _steps(quick, slicer):
    if quick:
        for name, *args in QUICK:
            command = [sys.executable, str(ROOT / "scripts" / name), *args]
            yield _run(name, command, {**os.environ, "PYTHONPATH": str(ROOT)})
    if slicer:
        exe = launcher.find_slicer()
        if exe is None:
            yield {"step": "slicer", "status": "missing_executable"}
            return
        env = launcher.build_environment(ROOT)
        folder = env.get(launcher.BUNDLE_ENV)
        if not folder or not all((Path(folder) / key / "manifest.json").is_file() for key in launcher.CASES):
            yield {"step": "slicer", "status": "missing_bundles"}
            return
        # run_cases relies on module autoload. Individual probes can opt out.
        env.pop("IMPLANTVN_NO_AUTOLOAD", None)
        env.pop("PYTHONOPTIMIZE", None)
        for name, markers in SLICER.items():
            command = [str(exe), "--no-splash", "--no-main-window", "--additional-module-paths",
                       str(EXTENSION), "--python-script", str(ROOT / "scripts" / name), "--exit-after-startup"]
            yield _run(name, command, env, markers)


_UTF8_REEXEC_ENV = "_IVN_UTF8_REEXEC"


def _ensure_utf8_mode():
    """Re-exec under ``-X utf8`` with ``PYTHONUTF8=1`` when launched directly without UTF-8 mode."""
    if bool(getattr(sys.flags, "utf8_mode", 0)) or os.environ.get(_UTF8_REEXEC_ENV) == "1":
        return None
    if not sys.executable or not sys.argv:
        return None
    proc = subprocess.run(
        [sys.executable, "-X", "utf8", *sys.argv],
        env={**os.environ, "_IVN_UTF8_REEXEC": "1", "PYTHONUTF8": "1"},
        check=False,
    )
    return int(proc.returncode)


def main(argv=None):
    parser = launcher.SafeParser(prog="run_release_gate", description=__doc__, allow_abbrev=False)
    parser.add_argument("--quick", action="store_true", help="Run the three static checks")
    parser.add_argument("--slicer", action="store_true", help="Run the core Slicer checks sequentially")
    parser.add_argument("--json", action="store_true", help="Emit standard JSON output (default format)")
    args = parser.parse_args(argv)
    results = []
    for step in _steps(args.quick or not args.slicer, args.slicer):
        results.append(step)
        if step["status"] != "passed":
            break
    ok = bool(results) and results[-1]["status"] == "passed"
    print(json.dumps({"ok": ok, "steps": results}, ensure_ascii=False, allow_nan=False))
    return 0 if ok else 1


if __name__ == "__main__":
    reexec_code = _ensure_utf8_mode()
    if reexec_code is not None:
        raise SystemExit(reexec_code)
    raise SystemExit(main())
