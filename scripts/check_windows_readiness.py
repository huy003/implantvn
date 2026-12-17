"""Report Windows portability risks in Python sources without changing the WP gate.

PYTHONUTF8 findings mean the child setting is not statically evident. Inherited
environments, helper functions and non-Python executables need manual review.
The parent's encoding= argument only controls how it reads the child's output.
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import re
import subprocess
import sys
from collections import Counter
from dataclasses import asdict
from pathlib import Path

if __package__:
    from . import check_portability as portability
else:
    import check_portability as portability


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TARGETS = ("ivn", "slicer", "scripts")
_MAC_PATH = re.compile(r"[/]Users[/]|[/]Applications[/]Slicer\.app\b")
_WINDOWS_SIGNALS = {"SIGABRT", "SIGBREAK", "SIGFPE", "SIGILL", "SIGINT", "SIGSEGV", "SIGTERM"}
_POSIX_SIGNAL_APIS = {
    "alarm", "pause", "setitimer", "getitimer", "pthread_kill", "pthread_sigmask",
    "siginterrupt", "sigpending", "sigtimedwait", "sigwait", "sigwaitinfo",
}
_PLATFORM = {"sys.platform": "win32", "os.name": "nt", "platform.system()": "Windows"}


def _on_windows(test: ast.expr) -> bool | None:
    """True/False for common platform guards, None when either branch can run."""
    if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
        value = _on_windows(test.operand)
        return None if value is None else not value
    if isinstance(test, ast.BoolOp):
        values = [_on_windows(v) for v in test.values]
        decisive = isinstance(test.op, ast.Or)
        if decisive in values:
            return decisive
        return None if None in values else not decisive
    if isinstance(test, ast.Call) and isinstance(test.func, ast.Attribute):
        if test.func.attr == "startswith" and len(test.args) == 1:
            platform = _PLATFORM.get(ast.unparse(test.func.value))
            prefix = test.args[0]
            if platform and isinstance(prefix, ast.Constant) and isinstance(prefix.value, str):
                return platform.startswith(prefix.value)
    if isinstance(test, ast.Compare) and len(test.ops) == 1:
        left, right, op = test.left, test.comparators[0], test.ops[0]
        if isinstance(left, ast.Constant) and isinstance(op, (ast.Eq, ast.NotEq)):
            left, right = right, left
        platform = _PLATFORM.get(ast.unparse(left))
        if platform and isinstance(right, ast.Constant) and isinstance(op, (ast.Eq, ast.NotEq)):
            return (platform == right.value) == isinstance(op, ast.Eq)
        if platform and isinstance(right, (ast.Tuple, ast.List, ast.Set)) and isinstance(op, (ast.In, ast.NotIn)):
            if all(isinstance(v, ast.Constant) for v in right.elts):
                return (platform in {v.value for v in right.elts}) == isinstance(op, ast.In)
    return None


def _guarded(node: ast.AST, parents: dict[int, ast.AST]) -> bool:
    while id(node) in parents:
        parent = parents[id(node)]
        if isinstance(parent, (ast.If, ast.IfExp)) and node is not parent.test:
            in_body = node in parent.body if isinstance(parent, ast.If) else node is parent.body
            windows_branch = _on_windows(parent.test)
            if windows_branch is not None and windows_branch != in_body:
                return True
        if isinstance(parent, ast.BoolOp):
            # Example: sys.platform != "win32" and os.fork()
            stop = isinstance(parent.op, ast.Or)
            if any(_on_windows(v) is stop for v in parent.values[:parent.values.index(node)]):
                return True
        node = parent
    return False


def _literal_utf8(env: ast.expr) -> bool:
    if isinstance(env, ast.Dict):
        # Later unpacking can overwrite the explicit setting.
        for key, value in reversed(list(zip(env.keys, env.values))):
            if not isinstance(key, ast.Constant):
                return False
            if key.value == "PYTHONUTF8":
                return isinstance(value, ast.Constant) and value.value == "1"
    if isinstance(env, ast.Call) and isinstance(env.func, ast.Name) and env.func.id == "dict":
        return any(k.arg == "PYTHONUTF8" and isinstance(k.value, ast.Constant) and k.value.value == "1"
                   for k in env.keywords)
    return False


def _explicit_utf8(call: ast.Call, parents: dict[int, ast.AST]) -> bool:
    env = next((k.value for k in call.keywords if k.arg == "env"), None)
    inherited = env is None or (isinstance(env, ast.Constant) and env.value is None)
    if not inherited and not isinstance(env, (ast.Name, ast.Attribute)):
        return _literal_utf8(env)
    mapping = "os.environ" if inherited else ast.unparse(env)
    # Resolve a local mapping only within this statement's own block.
    stmt = call
    while not isinstance(stmt, ast.stmt):
        stmt = parents[id(stmt)]
    for _, block in ast.iter_fields(parents[id(stmt)]):
        if not isinstance(block, list) or stmt not in block:
            continue
        for prev in reversed(block[:block.index(stmt)]):
            if isinstance(prev, ast.Expr) and isinstance(prev.value, ast.Call):
                update = prev.value
                if ast.unparse(update.func) == f"{mapping}.update":
                    for kw in update.keywords:
                        if kw.arg == "PYTHONUTF8":
                            return isinstance(kw.value, ast.Constant) and kw.value.value == "1"
                    if update.args:
                        return _literal_utf8(update.args[0])
            if not isinstance(prev, (ast.Assign, ast.AnnAssign)) or prev.value is None:
                continue
            for target in prev.targets if isinstance(prev, ast.Assign) else [prev.target]:
                if ast.unparse(target) == mapping:
                    return _literal_utf8(prev.value)
                if (isinstance(target, ast.Subscript) and ast.unparse(target.value) == mapping
                        and isinstance(target.slice, ast.Constant)
                        and target.slice.value == "PYTHONUTF8"):
                    return isinstance(prev.value, ast.Constant) and prev.value.value == "1"
    return False


def scan_file(path: Path, display_root: Path | None = None) -> list[portability.Violation]:
    display_path = path.relative_to(display_root) if display_root and path.is_relative_to(display_root) else path
    name = display_path.as_posix()
    try:
        tree = ast.parse(path.read_text(encoding="utf-8-sig"), filename=name)
    except (SyntaxError, UnicodeError, OSError) as exc:
        return [portability.Violation(name, getattr(exc, "lineno", 1) or 1, "SCAN_ERROR", str(exc))]

    findings = []
    parents = portability._build_parent_map(tree)
    docs = portability._collect_docstring_ids(tree)
    aliases = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            for item in node.names:
                aliases[item.asname or item.name] = (
                    f"{node.module}.{item.name}" if isinstance(node, ast.ImportFrom) else item.name
                )

    def qualified(node):
        if isinstance(node, ast.Name):
            return aliases.get(node.id, node.id)
        if isinstance(node, ast.Attribute):
            return f"{qualified(node.value)}.{node.attr}"
        return ""

    def check_posix(node, symbol):
        module, _, attr = symbol.rpartition(".")
        if symbol == "os.fork":
            rule = "POSIX_FORK"
        elif module == "signal" and (
            (re.fullmatch(r"SIG[A-Z0-9]+", attr) and attr not in _WINDOWS_SIGNALS)
            or attr in _POSIX_SIGNAL_APIS
        ):
            rule = "POSIX_SIGNAL"
        else:
            return
        if not _guarded(node, parents):
            findings.append(portability.Violation(name, node.lineno, rule, f"{symbol} without a Windows guard"))

    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docs:
            if _MAC_PATH.search(node.value):
                findings.append(portability.Violation(name, node.lineno, "HARDCODED_PATH", "macOS path literal"))
        elif isinstance(node, ast.Attribute):
            check_posix(node, qualified(node))
        elif isinstance(node, ast.ImportFrom):
            for item in node.names:
                check_posix(node, f"{node.module}.{item.name}")
        elif isinstance(node, ast.Call):
            module, _, func = qualified(node.func).rpartition(".")
            if (module == "subprocess" and func in portability._SUBPROCESS_CALL_NAMES
                    and not _explicit_utf8(node, parents)):
                message = f"subprocess.{func}: cannot verify PYTHONUTF8=1"
                findings.append(portability.Violation(name, node.lineno, "SUBPROCESS_UTF8", message))
    return sorted(findings, key=lambda f: (f.line, f.rule))


_UTF8_REEXEC_ENV = "_IVN_UTF8_REEXEC"


def _configure_utf8_streams() -> None:
    """Reconfigure stdout/stderr to UTF-8 so Windows cp1252 consoles never crash."""
    for stream in (sys.stdout, sys.stderr):
        reconf = getattr(stream, "reconfigure", None)
        if callable(reconf):
            try:
                reconf(encoding="utf-8", errors="replace")
            except (OSError, ValueError):
                pass


def _ensure_utf8_mode() -> int | None:
    """Re-exec under ``-X utf8`` with ``PYTHONUTF8=1`` when launched directly without UTF-8 mode."""
    if bool(getattr(sys.flags, "utf8_mode", 0)) or os.environ.get(_UTF8_REEXEC_ENV) == "1":
        return None
    if not sys.executable or not sys.argv:
        return None
    proc = subprocess.run(
        [sys.executable, "-X", "utf8", *sys.argv],
        env={**os.environ, _UTF8_REEXEC_ENV: "1", "PYTHONUTF8": "1"},
        check=False,
    )
    return int(proc.returncode)


def main(argv=None) -> int:
    _configure_utf8_streams()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("targets", nargs="*", type=Path, help="Python files or directories (default: ivn slicer scripts)")
    parser.add_argument("--json", action="store_true", help="Print a machine-readable report")
    parser.add_argument("--strict", action="store_true", help="Exit 1 when any Windows-readiness finding is reported")
    args = parser.parse_args(argv)
    targets = args.targets or [ROOT / subdir for subdir in DEFAULT_TARGETS]
    for target in targets:
        if not target.exists():
            parser.error(f"missing target: {target}")
    files = portability.iter_python_files(targets)
    if not files:
        parser.error("no Python files found")
    findings = [item for path in files for item in scan_file(path, ROOT)]
    counts = Counter(item.rule for item in findings)
    if args.json:
        report = {"files": len(files), "counts": dict(counts), "findings": [asdict(f) for f in findings]}
        print(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False))
    else:
        for finding in findings:
            print(finding.format())
        mode_label = "strict" if args.strict else "advisory"
        print(f"Windows readiness: {len(files)} files, {len(findings)} findings ({mode_label})")
    if args.strict:
        return int(bool(findings))
    return int(bool(counts["SCAN_ERROR"]))


if __name__ == "__main__":
    _reexec = _ensure_utf8_mode()
    if _reexec is not None:
        raise SystemExit(_reexec)
    raise SystemExit(main())
