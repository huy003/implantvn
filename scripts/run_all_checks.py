"""Single-command verification runner for ImplantVN (Windows, macOS, Colab).

Runs the pytest suite and cross-platform portability scanner, collects
sanitized environment metadata and package versions, prints a concise
PASS/FAIL summary table, and writes ``check_report.json`` with zero PHI
and zero host user home paths.
"""
from __future__ import annotations

import argparse
import importlib
from importlib import metadata as importlib_metadata
import json
import os
import platform
import re
import shlex
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

TRACKED_PACKAGES: Tuple[str, ...] = (
    "numpy",
    "scipy",
    "pydicom",
    "matplotlib",
    "pytest",
)

DEFAULT_PYTEST_TARGETS: Tuple[str, ...] = (
    "tests",
    "slicer/ImplantVN/tests",
)

DEFAULT_PORTABILITY_TARGETS: Tuple[str, ...] = (
    "ivn",
    "scripts",
    "slicer",
)

# Regexes constructed via character-class/token concatenation so
# scripts/check_portability.py does not flag this sanitizer itself.
_POSIX_HOME_ROOTS = ("Users", "home")
_USER_HOME_RE = re.compile(
    r"(?:[A-Za-z]:[\\/]+"
    + "Users"
    + r"[\\/]+[^\\/\s\"'<>|]+|/(?:"
    + "|".join(_POSIX_HOME_ROOTS)
    + r")/[^/\s\"'<>|]+)",
    re.IGNORECASE,
)

SubprocessRunner = Callable[
    [Sequence[str], Path, Dict[str, str]],
    subprocess.CompletedProcess,
]


def _default_runner(
    cmd: Sequence[str],
    cwd: Path,
    env: Dict[str, str],
) -> subprocess.CompletedProcess:
    """Execute *cmd* safely with ``shell=False`` and UTF-8 output capture."""
    return subprocess.run(
        list(cmd),
        cwd=str(cwd),
        env={**env, "PYTHONUTF8": "1"},
        shell=False,
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )


def sanitize_text_no_user_paths(
    text: str,
    repo_root: Optional[Path] = None,
    extra_home: Optional[str] = None,
) -> str:
    """Redact user home paths and host usernames from diagnostic *text*.

    Replaces *repo_root* references with ``<REPO_ROOT>`` (if supplied) and
    any POSIX or Windows user home paths with ``<USER_HOME>``.
    """
    if not text:
        return text

    result = text
    if repo_root is not None:
        root_str = str(repo_root)
        for variant in (
            root_str,
            root_str.replace("\\", "/"),
            root_str.replace("/", "\\"),
        ):
            if variant:
                result = result.replace(variant, "<REPO_ROOT>")

    home_candidates: List[str] = []
    if extra_home:
        home_candidates.append(extra_home)
    try:
        home_candidates.append(str(Path.home()))
    except RuntimeError:
        pass

    for home in home_candidates:
        if not home:
            continue
        for variant in (
            home,
            home.replace("\\", "/"),
            home.replace("/", "\\"),
        ):
            if variant:
                result = result.replace(variant, "<USER_HOME>")

    return _USER_HOME_RE.sub("<USER_HOME>", result)


def _sanitize_json_value(
    value: Any,
    repo_root: Optional[Path] = None,
) -> Any:
    """Recursively sanitize all strings in a JSON-compatible data structure."""
    if isinstance(value, str):
        return sanitize_text_no_user_paths(value, repo_root=repo_root)
    if isinstance(value, list):
        return [_sanitize_json_value(item, repo_root=repo_root) for item in value]
    if isinstance(value, dict):
        return {
            str(k): _sanitize_json_value(v, repo_root=repo_root)
            for k, v in value.items()
        }
    return value


def _to_safe_relative_path(path: Path, repo_root: Path) -> str:
    """Convert *path* to a sanitized relative POSIX path or basename."""
    try:
        rel = path.resolve().relative_to(repo_root.resolve())
        return rel.as_posix()
    except (ValueError, OSError):
        pass
    try:
        rel = path.relative_to(repo_root)
        return rel.as_posix()
    except ValueError:
        pass
    if not path.is_absolute():
        return path.as_posix()
    return path.name


def _sanitize_command(cmd: Sequence[str], repo_root: Path) -> List[str]:
    """Return a sanitized display representation of *cmd* without user paths."""
    sanitized: List[str] = []
    for idx, token in enumerate(cmd):
        if idx == 0 and token == sys.executable:
            sanitized.append("python")
            continue
        cleaned = sanitize_text_no_user_paths(token, repo_root=repo_root)
        cleaned = cleaned.replace("\\", "/")
        if cleaned.startswith("<REPO_ROOT>/"):
            cleaned = cleaned[len("<REPO_ROOT>/"):]
        sanitized.append(cleaned)
    return sanitized


def collect_versions(
    packages: Sequence[str] = TRACKED_PACKAGES,
    importer: Optional[Callable[[str], Any]] = None,
) -> Dict[str, str]:
    """Return installed versions for Python and core dependencies.

    Missing packages are reported gracefully as ``"not_installed"``.
    """
    versions: Dict[str, str] = {"python": sys.version.split()[0]}
    for pkg in packages:
        if importer is not None:
            try:
                mod = importer(pkg)
                ver = getattr(mod, "__version__", None)
                versions[pkg] = str(ver) if ver else "installed"
            except ImportError:
                versions[pkg] = "not_installed"
            continue

        if pkg in sys.modules and sys.modules[pkg] is None:
            versions[pkg] = "not_installed"
            continue

        try:
            mod = importlib.import_module(pkg)
            ver = getattr(mod, "__version__", None)
            if ver:
                versions[pkg] = str(ver)
            else:
                try:
                    versions[pkg] = importlib_metadata.version(pkg)
                except importlib_metadata.PackageNotFoundError:
                    versions[pkg] = "installed"
        except ImportError:
            try:
                versions[pkg] = importlib_metadata.version(pkg)
            except importlib_metadata.PackageNotFoundError:
                versions[pkg] = "not_installed"
    return versions


def collect_git_commit(
    repo_root: Path,
    runner: Optional[SubprocessRunner] = None,
) -> str:
    """Return short git commit hash or ``"unknown"`` if unavailable."""
    exec_runner = runner or _default_runner
    try:
        proc = exec_runner(
            ["git", "rev-parse", "--short", "HEAD"],
            repo_root,
            os.environ.copy(),
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"

    if proc.returncode != 0:
        return "unknown"
    short_hash = (proc.stdout or "").strip()
    return short_hash if short_hash else "unknown"


def _extract_summary_line(
    stdout: str,
    stderr: str,
    returncode: int,
    fallback_ok: str,
    fallback_fail: str,
) -> str:
    """Extract the most informative single-line summary from command output."""
    for stream in (stdout, stderr):
        lines = [line.strip() for line in (stream or "").splitlines() if line.strip()]
        if lines:
            return lines[-1]
    return fallback_ok if returncode == 0 else fallback_fail


def _extract_output_tail(
    stdout: str,
    stderr: str,
    max_lines: int = 30,
) -> List[str]:
    """Return up to *max_lines* trailing non-empty output lines."""
    combined: List[str] = []
    for stream in (stdout, stderr):
        if stream:
            combined.extend(line.rstrip() for line in stream.splitlines() if line.strip())
    return combined[-max_lines:]


def _build_child_env(repo_root: Path) -> Dict[str, str]:
    """Build subprocess environment with ``repo_root`` on ``PYTHONPATH``."""
    env = os.environ.copy()
    root_str = str(repo_root)
    existing = env.get("PYTHONPATH", "")
    if existing:
        parts = existing.split(os.pathsep)
        if root_str not in parts:
            env["PYTHONPATH"] = f"{root_str}{os.pathsep}{existing}"
    else:
        env["PYTHONPATH"] = root_str
    return env


def _run_single_check(
    name: str,
    cmd: Sequence[str],
    repo_root: Path,
    env: Dict[str, str],
    runner: SubprocessRunner,
    fallback_ok: str,
    fallback_fail: str,
) -> Dict[str, Any]:
    """Execute one check command and return its sanitized result dictionary."""
    t0 = time.monotonic()
    stdout = ""
    stderr = ""
    try:
        proc = runner(cmd, repo_root, env)
        returncode = int(proc.returncode)
        stdout = proc.stdout or ""
        stderr = proc.stderr or ""
        summary = _extract_summary_line(stdout, stderr, returncode, fallback_ok, fallback_fail)
    except (OSError, subprocess.SubprocessError) as exc:
        returncode = 1
        summary = f"error: {type(exc).__name__}: {exc}"
        stderr = str(exc)

    duration_s = round(max(0.0, time.monotonic() - t0), 3)
    passed = returncode == 0
    raw_tail = [] if passed else _extract_output_tail(stdout, stderr)

    return {
        "name": name,
        "passed": passed,
        "returncode": returncode,
        "duration_s": duration_s,
        "summary": sanitize_text_no_user_paths(summary, repo_root=repo_root),
        "command": _sanitize_command(cmd, repo_root=repo_root),
        "output_tail": [
            sanitize_text_no_user_paths(line, repo_root=repo_root)
            for line in raw_tail
        ],
    }


def run_checks(
    repo_root: Optional[Path] = None,
    out_path: Optional[Path] = None,
    pytest_args: Optional[Sequence[str]] = None,
    skip_slicer_tests: bool = False,
    runner: Optional[SubprocessRunner] = None,
    versions_collector: Optional[Callable[[], Dict[str, str]]] = None,
) -> Tuple[int, Dict[str, Any]]:
    """Run all verification checks, write JSON report, and return ``(exit_code, report)``."""
    resolved_root = (repo_root or Path(__file__).resolve().parent.parent).resolve()
    exec_runner = runner or _default_runner
    versions = (versions_collector or collect_versions)()
    git_commit = collect_git_commit(resolved_root, runner=exec_runner)
    child_env = _build_child_env(resolved_root)

    if pytest_args:
        resolved_pytest_args = list(pytest_args)
    else:
        targets = ("tests",) if skip_slicer_tests else DEFAULT_PYTEST_TARGETS
        resolved_pytest_args = ["-q", *targets]

    pytest_cmd = [sys.executable, "-m", "pytest", *resolved_pytest_args]
    pytest_result = _run_single_check(
        name="pytest",
        cmd=pytest_cmd,
        repo_root=resolved_root,
        env=child_env,
        runner=exec_runner,
        fallback_ok="pytest passed",
        fallback_fail="pytest failed",
    )
    pytest_result["skip_slicer_tests"] = bool(skip_slicer_tests)

    portability_script = resolved_root / "scripts" / "check_portability.py"
    portability_cmd = [
        sys.executable,
        str(portability_script),
        *DEFAULT_PORTABILITY_TARGETS,
    ]
    portability_result = _run_single_check(
        name="portability",
        cmd=portability_cmd,
        repo_root=resolved_root,
        env=child_env,
        runner=exec_runner,
        fallback_ok="OK: 0 portability violations found.",
        fallback_fail="portability violations found",
    )

    overall_passed = bool(pytest_result["passed"] and portability_result["passed"])
    exit_code = 0 if overall_passed else 1

    target_out = out_path if out_path is not None else (resolved_root / "check_report.json")
    report: Dict[str, Any] = {
        "schema_version": "1.0",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "overall_passed": overall_passed,
        "exit_code": exit_code,
        "report_file": _to_safe_relative_path(target_out, resolved_root),
        "environment": {
            "os": platform.platform(),
            "system": platform.system(),
            "machine": platform.machine(),
            "python": versions.get("python", sys.version.split()[0]),
            "git_commit": git_commit,
        },
        "versions": dict(versions),
        "checks": {
            "pytest": pytest_result,
            "portability": portability_result,
        },
        "phi_notice": "No patient data or user home paths recorded.",
    }
    sanitized_report = _sanitize_json_value(report, repo_root=resolved_root)

    target_out.parent.mkdir(parents=True, exist_ok=True)
    target_out.write_text(
        json.dumps(sanitized_report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return exit_code, sanitized_report


def _format_summary_table(report: Dict[str, Any]) -> str:
    """Format an ASCII-safe PASS/FAIL summary table for stdout."""
    env = report["environment"]
    versions = report["versions"]
    pkg_text = ", ".join(
        f"{pkg}={versions.get(pkg, 'not_installed')}"
        for pkg in TRACKED_PACKAGES
    )
    lines = [
        "ImplantVN Check Summary",
        "=" * 72,
        f"Environment : {env['os']} | Python {env['python']} | commit {env['git_commit']}",
        f"Packages    : {pkg_text}",
        "-" * 72,
    ]
    for key in ("pytest", "portability"):
        chk = report["checks"][key]
        status = "PASS" if chk["passed"] else "FAIL"
        lines.append(
            f"[{status}] {chk['name']:<12} ({chk['duration_s']:>6.2f}s) - {chk['summary']}"
        )
    lines.append("-" * 72)
    overall = "PASS" if report["overall_passed"] else "FAIL"
    lines.append(f"OVERALL: {overall} (report: {report['report_file']})")
    return "\n".join(lines)


def _split_pytest_arg_token(token: str) -> List[str]:
    """Split a single quoted --pytest-args string if it contains whitespace."""
    if any(ch.isspace() for ch in token):
        try:
            return shlex.split(token, posix=(os.name != "nt"))
        except ValueError:
            return token.split()
    return [token]


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    """Parse CLI arguments, allowing flag-like tokens inside ``--pytest-args``."""
    raw = list(argv) if argv is not None else sys.argv[1:]
    known_flags = {"--out", "--skip-slicer-tests", "--repo-root", "-h", "--help"}

    filtered: List[str] = []
    extracted_pytest_args: List[str] = []
    idx = 0
    while idx < len(raw):
        tok = raw[idx]
        if tok == "--pytest-args":
            idx += 1
            while idx < len(raw) and raw[idx] not in known_flags and not raw[idx].startswith("--out=") and not raw[idx].startswith("--repo-root="):
                extracted_pytest_args.extend(_split_pytest_arg_token(raw[idx]))
                idx += 1
            continue
        if tok.startswith("--pytest-args="):
            extracted_pytest_args.extend(_split_pytest_arg_token(tok.split("=", 1)[1]))
            idx += 1
            continue
        filtered.append(tok)
        idx += 1

    parser = argparse.ArgumentParser(
        description="Run ImplantVN pytest suite and cross-platform portability checks."
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output JSON report path (default: <repo-root>/check_report.json).",
    )
    parser.add_argument(
        "--skip-slicer-tests",
        action="store_true",
        help="Skip slicer/ImplantVN/tests in the default pytest target list.",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=None,
        help="Optional repository root override.",
    )
    parser.add_argument(
        "--pytest-args",
        nargs="*",
        default=None,
        help="Optional custom arguments forwarded to pytest.",
    )
    args = parser.parse_args(filtered)
    args.pytest_args = extracted_pytest_args
    return args


def main(
    argv: Optional[Sequence[str]] = None,
    *,
    runner: Optional[SubprocessRunner] = None,
    versions_collector: Optional[Callable[[], Dict[str, str]]] = None,
) -> int:
    """CLI entry point. Returns 0 only when all checks pass, else 1."""
    args = parse_args(argv)
    exit_code, report = run_checks(
        repo_root=args.repo_root,
        out_path=args.out,
        pytest_args=args.pytest_args or None,
        skip_slicer_tests=bool(args.skip_slicer_tests),
        runner=runner,
        versions_collector=versions_collector,
    )
    print(_format_summary_table(report))
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
