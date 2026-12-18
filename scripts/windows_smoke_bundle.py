"""1-click workstation verification bundle for DIBIX Studio (Windows RTX 4070 & macOS).

Pure standard-library entry point. Emits only fixed, allowlisted status fields
and integer counts — never echoes local filesystem paths, patient identifiers
(PHI), raw subprocess logs, or exception tracebacks.
"""
from __future__ import annotations

import importlib.util
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

ROOT = Path(globals().get("__file__", sys.argv[0])).resolve().parents[1]
EXTENSION = ROOT / "slicer" / "ImplantVN"


def _load_stdlib_module(module_name: str, file_path: Path) -> Any:
    """Load a pure-stdlib helper directly by file path without importing ``ImplantVNLib.logic``."""
    existing = sys.modules.get(module_name)
    if existing is not None:
        return existing
    if not file_path.is_file():
        raise ImportError(f"Missing stdlib helper {module_name}")
    spec = importlib.util.spec_from_file_location(module_name, str(file_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot create module spec for {module_name}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    try:
        spec.loader.exec_module(mod)
    except Exception:
        sys.modules.pop(module_name, None)
        raise
    return mod


try:
    _branding = _load_stdlib_module(
        "_ivn_smoke_branding", EXTENSION / "ImplantVNLib" / "branding.py"
    )
    launcher = _load_stdlib_module(
        "_ivn_smoke_launcher", EXTENSION / "ImplantVNLib" / "logic" / "launcher.py"
    )
    get_brand = _branding.get_brand
except Exception:
    if __name__ == "__main__":
        print("Smoke bundle startup failed. Run from the repository scripts folder.", file=sys.stderr)
        raise SystemExit(1)
    raise

SMOKE_PYTEST_FILES: tuple[str, ...] = (
    "tests/test_v2_26_launcher.py",
    "tests/test_v2_51_windows_segmentation_exe.py",
    "tests/test_v2_55_studio_shell_and_windows_hardening.py",
)

_THREAD_ENV: Dict[str, str] = {
    "OPENBLAS_NUM_THREADS": "1",
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "VTK_SMP_MAX_THREADS": "1",
    "ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS": "1",
}

_PREFLIGHT_BOOL_KEYS: tuple[str, ...] = (
    "ok",
    "offline_ready",
    "runtime_ok",
    "utf8_ok",
    "slicer_found",
    "bundle_dir_found",
    "dental_segmentator",
    "local_predictor",
)
_BUNDLE_STATES = frozenset({"missing", "invalid", "no_masks", "ready", "unknown"})
_DEVICES = frozenset({"cpu", "cuda", "mps", "unknown"})
_PROBE_STATUSES = frozenset({"ok", "timeout", "error", "not_found", "unknown"})
_PLATFORMS = frozenset({"Windows", "macOS", "Other"})
_SAFE_SLICER_NAMES = frozenset({"Slicer.exe", "Slicer"})
PREFLIGHT_SUBPROCESS_TIMEOUT_SECONDS = 330
SLICER_SMOKE_TIMEOUT_SECONDS = 180


def _platform_label(plat: Optional[str] = None) -> str:
    return {"win32": "Windows", "darwin": "macOS"}.get(plat or sys.platform, "Other")


def _safe_python_version() -> str:
    return f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"


def _safe_fs_encoding() -> str:
    enc = (sys.getfilesystemencoding() or "").lower().replace("_", "-")
    return "utf-8" if enc in ("utf-8", "utf8") else "non-utf8"


def _safe_slicer_name(exe: Optional[Path]) -> Optional[str]:
    if exe is None:
        return None
    name = exe.name
    if name in _SAFE_SLICER_NAMES:
        return name
    if name.lower().endswith(".exe"):
        return "custom.exe"
    return "custom"


def check_environment(*, platform: Optional[str] = None) -> Dict[str, Any]:
    """Check Python version, UTF-8 configuration, and Slicer binary availability."""
    py_ok = sys.version_info >= (3, 9)
    fs_enc = _safe_fs_encoding()
    fs_utf8_ok = fs_enc == "utf-8"
    utf8_mode = bool(getattr(sys.flags, "utf8_mode", 0))
    utf8_ok = fs_utf8_ok and utf8_mode
    try:
        exe = launcher.find_slicer(platform=platform)
    except OSError:
        exe = None
    slicer_found = exe is not None
    ok = py_ok and utf8_ok and slicer_found
    return {
        "status": "PASS" if ok else "FAIL",
        "python_version": _safe_python_version(),
        "python_ok": py_ok,
        "fs_encoding": fs_enc,
        "utf8_mode": utf8_mode,
        "utf8_ok": utf8_ok,
        "slicer_found": slicer_found,
        "slicer_exe_name": _safe_slicer_name(exe),
    }


def _sanitize_preflight_payload(raw: Any) -> Dict[str, Any]:
    data = raw if isinstance(raw, dict) else {}
    out: Dict[str, Any] = {key: data.get(key) is True for key in _PREFLIGHT_BOOL_KEYS}
    version = str(data.get("slicer_version") or "")
    out["slicer_version"] = version if re.fullmatch(r"\d{1,2}\.\d{1,2}\.\d{1,3}", version) else None
    device = data.get("device")
    out["device"] = device if device in _DEVICES else "unknown"
    seg_device = data.get("seg_device")
    out["seg_device"] = seg_device if seg_device in _DEVICES else "unknown"
    probe_status = data.get("probe_status")
    out["probe_status"] = probe_status if probe_status in _PROBE_STATUSES else "unknown"
    out["slicer_timed_out"] = data.get("slicer_timed_out") is True
    nv = data.get("nvidia_visible")
    out["nvidia_visible"] = nv if isinstance(nv, bool) else None
    plat = data.get("platform")
    out["platform"] = plat if plat in _PLATFORMS else "Other"
    free = data.get("disk_free_gib")
    out["disk_free_gib"] = (
        round(float(free), 1)
        if isinstance(free, (int, float)) and not isinstance(free, bool) and math.isfinite(float(free))
        else None
    )
    raw_bundles = data.get("bundles") if isinstance(data.get("bundles"), dict) else {}
    out["bundles"] = {
        key: raw_bundles.get(key) if raw_bundles.get(key) in _BUNDLE_STATES else "unknown"
        for key in launcher.CASES
    }
    return out


def check_clinic_preflight(
    root: Path = ROOT,
    *,
    bundle_dir: Optional[Path] = None,
    skip: bool = False,
) -> Dict[str, Any]:
    """Run ``scripts/clinic_preflight.py --json`` and allowlist its safe fields."""
    if skip:
        return {"status": "SKIP"}
    cmd = [sys.executable, str(root / "scripts" / "clinic_preflight.py"), "--json"]
    if bundle_dir is not None:
        cmd.extend(["--bundle-dir", str(bundle_dir)])
    try:
        # Process-tree runner: a hung preflight/Slicer grandchild can never outlive the timeout.
        proc = launcher.run_tree(
            cmd,
            cwd=str(root),
            env={**os.environ, "PYTHONUTF8": "1"},
            encoding="utf-8",
            errors="replace",
            timeout=PREFLIGHT_SUBPROCESS_TIMEOUT_SECONDS,
            merge_stderr=False,  # stdout must stay pure JSON
        )
        parsed = json.loads(proc.stdout) if proc.stdout.strip() else {}
    except (OSError, ValueError, subprocess.SubprocessError):
        return {"status": "FAIL", **_sanitize_preflight_payload({})}
    safe = _sanitize_preflight_payload(parsed)
    passed = proc.returncode == 0 and safe["ok"]
    return {"status": "PASS" if passed else "FAIL", **safe}


def check_static_gates(root: Path = ROOT) -> Dict[str, Any]:
    """Run ``check_portability.py --json`` and ``check_windows_readiness.py --json``."""
    port_ok = False
    port_count: Optional[int] = None
    win_ok = False
    win_files: Optional[int] = None
    win_findings: Optional[int] = None

    try:
        p1 = subprocess.run(
            [
                sys.executable,
                str(root / "scripts" / "check_portability.py"),
                "--json",
                str(root / "ivn"),
                str(root / "slicer"),
                str(root / "scripts"),
            ],
            cwd=str(root),
            env={**os.environ, "PYTHONUTF8": "1"},
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=60,
            check=False,
        )
        d1 = json.loads(p1.stdout) if p1.stdout.strip() else {}
        if isinstance(d1, dict) and isinstance(d1.get("count"), int):
            port_count = d1["count"]
            port_ok = p1.returncode == 0 and port_count == 0
    except (OSError, ValueError, subprocess.SubprocessError):
        port_ok = False

    try:
        p2 = subprocess.run(
            [
                sys.executable,
                str(root / "scripts" / "check_windows_readiness.py"),
                "--strict",
                "--json",
                str(root / "ivn"),
                str(root / "slicer"),
                str(root / "scripts"),
            ],
            cwd=str(root),
            env={**os.environ, "PYTHONUTF8": "1"},
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=60,
            check=False,
        )
        d2 = json.loads(p2.stdout) if p2.stdout.strip() else {}
        if isinstance(d2, dict) and isinstance(d2.get("files"), int) and isinstance(d2.get("findings"), list):
            win_files = d2["files"]
            win_findings = len(d2["findings"])
            win_ok = p2.returncode == 0 and win_findings == 0
    except (OSError, ValueError, subprocess.SubprocessError):
        win_ok = False

    return {
        "status": "PASS" if (port_ok and win_ok) else "FAIL",
        "portability_ok": port_ok,
        "portability_violations": port_count,
        "windows_readiness_ok": win_ok,
        "windows_readiness_files": win_files,
        "windows_readiness_findings": win_findings,
    }


def _parse_pytest_counts(text: str) -> Dict[str, int]:
    counts: Dict[str, int] = {"passed": 0, "failed": 0, "skipped": 0, "errors": 0}
    for key, pattern in (
        ("passed", r"\b(\d+)\s+passed\b"),
        ("failed", r"\b(\d+)\s+failed\b"),
        ("skipped", r"\b(\d+)\s+skipped\b"),
        ("errors", r"\b(\d+)\s+errors?\b"),
    ):
        match = re.search(pattern, text)
        if match:
            counts[key] = int(match.group(1))
    return counts


def check_windows_pytest_smoke(
    root: Path = ROOT,
    *,
    skip: bool = False,
    test_files: Sequence[str] = SMOKE_PYTEST_FILES,
) -> Dict[str, Any]:
    """Run targeted Windows smoke pytest files if pytest is installed."""
    if skip:
        return {"status": "SKIP", "pytest_available": None, "targets": 0}
    if importlib.util.find_spec("pytest") is None:
        return {"status": "SKIP", "pytest_available": False, "targets": 0}

    existing = [rel for rel in test_files if (root / rel).is_file()]
    missing_count = len(test_files) - len(existing)
    if not existing or missing_count > 0:
        return {
            "status": "FAIL",
            "pytest_available": True,
            "targets": len(existing),
            "missing_targets": missing_count,
            "passed": 0,
            "failed": 0,
            "skipped": 0,
            "errors": 0,
        }

    cmd = [sys.executable, "-m", "pytest", "-q", *existing]
    child_env = {**os.environ, **_THREAD_ENV, "PYTHONPATH": str(root)}
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(root),
            env={**child_env, "PYTHONUTF8": "1"},
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=180,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return {"status": "FAIL", "pytest_available": True, "targets": len(existing)}

    counts = _parse_pytest_counts(proc.stdout + "\n" + proc.stderr)
    passed = (
        proc.returncode == 0
        and counts["failed"] == 0
        and counts["errors"] == 0
        and counts["passed"] > 0
        and counts["skipped"] == 0
    )
    return {
        "status": "PASS" if passed else "FAIL",
        "pytest_available": True,
        "targets": len(existing),
        "missing_targets": 0,
        **counts,
    }


def check_slicer_studio_smoke(
    root: Path = ROOT,
    *,
    enabled: bool = False,
    case: Optional[str] = None,
    bundle_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Optionally launch DIBIX Studio in Slicer ``--headless-smoke`` and verify clean close."""
    if not enabled:
        return {"status": "SKIP", "case": None, "startup_ok": False, "scene_closed_ok": False}

    try:
        exe = launcher.find_slicer()
        if exe is None:
            return {"status": "FAIL", "case": case, "startup_ok": False, "scene_closed_ok": False}
        env = launcher.build_environment(root, bundle_dir=bundle_dir)
        selected_case = case
        if selected_case is None and launcher.BUNDLE_ENV in env:
            folder = Path(env[launcher.BUNDLE_ENV])
            if (folder / "real_lower" / "manifest.json").is_file():
                selected_case = "real_lower"
        cmd = launcher.build_command(
            exe,
            root,
            case=selected_case,
            mode="demo",
            bundle_dir=env.get(launcher.BUNDLE_ENV),
            headless_smoke=True,
        )
        proc = launcher.run_tree(
            cmd,
            cwd=str(root),
            env={**env, **_THREAD_ENV, "PYTHONUTF8": "1"},
            encoding="utf-8",
            errors="replace",
            timeout=SLICER_SMOKE_TIMEOUT_SECONDS,
            merge_stderr=False,  # markers were always matched on stdout only
        )
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError):
        return {"status": "FAIL", "case": case, "startup_ok": False, "scene_closed_ok": False}

    out = proc.stdout or ""
    startup_ok = "Chairside startup OK" in out
    closed_ok = "Chairside scene closed OK" in out
    ok = proc.returncode == 0 and startup_ok and closed_ok
    return {
        "status": "PASS" if ok else "FAIL",
        "case": selected_case if selected_case in launcher.CASES else "empty",
        "startup_ok": startup_ok,
        "scene_closed_ok": closed_ok,
    }


def run_smoke_bundle(
    root: Path = ROOT,
    *,
    bundle_dir: Optional[Path] = None,
    with_slicer_smoke: bool = False,
    case: Optional[str] = None,
    skip_preflight: bool = False,
    skip_pytest: bool = False,
) -> Dict[str, Any]:
    """Execute all workstation checks and assemble a fixed, PHI-safe report."""
    brand = get_brand()
    checks: Dict[str, Dict[str, Any]] = {
        "environment": check_environment(),
        "clinic_preflight": check_clinic_preflight(root, bundle_dir=bundle_dir, skip=skip_preflight),
        "static_gates": check_static_gates(root),
        "windows_pytest_smoke": check_windows_pytest_smoke(root, skip=skip_pytest),
        "slicer_studio_smoke": check_slicer_studio_smoke(
            root, enabled=with_slicer_smoke, case=case, bundle_dir=bundle_dir
        ),
    }
    overall_ok = all(item.get("status") != "FAIL" for item in checks.values())
    return {
        "brand": brand.studio_name,
        "publisher": brand.publisher,
        "platform": _platform_label(),
        "overall_ok": overall_ok,
        "checks": checks,
    }


def format_summary_table(report: Dict[str, Any]) -> str:
    """Format a clean human-readable PASS/FAIL/SKIP table with zero PHI/paths."""
    checks = report.get("checks", {})
    lines: List[str] = [
        f"{report.get('brand', 'DIBIX Studio')} ({report.get('publisher', 'DITHABI')}) — "
        f"Workstation Smoke Bundle [{report.get('platform', 'Other')}]",
        "-" * 72,
    ]

    env = checks.get("environment", {})
    lines.append(
        f"  [{env.get('status', 'FAIL'):4s}] environment          "
        f"Python {env.get('python_version')} | UTF-8={env.get('utf8_ok')} | "
        f"Slicer={env.get('slicer_exe_name') or 'missing'}"
    )

    pre = checks.get("clinic_preflight", {})
    if pre.get("status") == "SKIP":
        pre_detail = "skipped"
    else:
        nv = pre.get("nvidia_visible")
        nv_txt = "unknown" if nv is None else str(nv)
        pre_detail = (
            f"Slicer={pre.get('slicer_version') or 'unavailable'} | runtime={pre.get('runtime_ok')} | "
            f"device={pre.get('device')} | NVIDIA={nv_txt} | predictor={pre.get('local_predictor')} | "
            f"offline={pre.get('offline_ready')}"
        )
    lines.append(f"  [{pre.get('status', 'FAIL'):4s}] clinic_preflight     {pre_detail}")

    st = checks.get("static_gates", {})
    lines.append(
        f"  [{st.get('status', 'FAIL'):4s}] static_gates         "
        f"portability_violations={st.get('portability_violations')} | "
        f"windows_findings={st.get('windows_readiness_findings')} "
        f"(files={st.get('windows_readiness_files')})"
    )

    pt = checks.get("windows_pytest_smoke", {})
    if pt.get("status") == "SKIP":
        pt_detail = "skipped (pytest unavailable or --skip-pytest)"
    else:
        pt_detail = (
            f"targets={pt.get('targets')} | passed={pt.get('passed')} | "
            f"failed={pt.get('failed')} | skipped={pt.get('skipped')}"
        )
    lines.append(f"  [{pt.get('status', 'FAIL'):4s}] windows_pytest_smoke {pt_detail}")

    sl = checks.get("slicer_studio_smoke", {})
    if sl.get("status") == "SKIP":
        sl_detail = "skipped (pass --with-slicer-smoke to launch Slicer headless)"
    else:
        sl_detail = (
            f"case={sl.get('case')} | startup_ok={sl.get('startup_ok')} | "
            f"scene_closed_ok={sl.get('scene_closed_ok')}"
        )
    lines.append(f"  [{sl.get('status', 'FAIL'):4s}] slicer_studio_smoke  {sl_detail}")

    lines.append("-" * 72)
    lines.append("OVERALL: " + ("PASS" if report.get("overall_ok") else "FAIL"))
    return "\n".join(lines)


def parse_args(argv: Optional[Sequence[str]] = None):
    parser = launcher.SafeParser(prog="windows_smoke_bundle.py", allow_abbrev=False)
    parser.add_argument("--json", action="store_true", help="Emit fixed PHI-safe JSON report.")
    parser.add_argument("--bundle-dir", type=Path, help="Optional local demo bundle folder.")
    parser.add_argument("--with-slicer-smoke", action="store_true", help="Run Slicer headless studio smoke.")
    parser.add_argument("--case", choices=launcher.CASES, help="Case key for --with-slicer-smoke.")
    parser.add_argument("--skip-preflight", action="store_true", help="Skip clinic_preflight.py probe.")
    parser.add_argument("--skip-pytest", action="store_true", help="Skip targeted Windows pytest smoke.")
    return parser.parse_args(argv)


_UTF8_REEXEC_ENV = "_IVN_UTF8_REEXEC"


def _ensure_utf8_mode() -> Optional[int]:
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


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    report = run_smoke_bundle(
        ROOT,
        bundle_dir=args.bundle_dir,
        with_slicer_smoke=args.with_slicer_smoke,
        case=args.case,
        skip_preflight=args.skip_preflight,
        skip_pytest=args.skip_pytest,
    )
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    else:
        print(format_summary_table(report))
    return 0 if report["overall_ok"] else 1


if __name__ == "__main__":
    try:
        reexec_code = _ensure_utf8_mode()
        if reexec_code is not None:
            raise SystemExit(reexec_code)
        raise SystemExit(main())
    except SystemExit:
        raise
    except Exception:
        print("Smoke bundle execution failed. Check environment and clinic_preflight.py.", file=sys.stderr)
        raise SystemExit(1)
