"""Cross-platform portability scanner for ImplantVN (Python 3.9+).

Checks Python files under target roots (default: ``ivn/``, ``slicer/``, and ``scripts/``) for:
1. HARDCODED_PATH: OS-specific paths in non-docstring string literals.
2. MISSING_ENCODING: text ``open()``, ``Path.open()``, ``Path.read_text()``,
   or ``Path.write_text()`` calls missing ``encoding=``.
3. MAC_ONLY_IMPORT: unconditional imports of macOS/POSIX-only modules.
4. BASH_SUBPROCESS: subprocess / ``os.system`` calls invoking Unix-only shells
   or commands, or ``shell=True`` with Unix syntax.
5. PY311_DATETIME_UTC: ``datetime.UTC`` usage (requires Python 3.11+, violates
   the Python 3.10+ compatibility requirement).
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import re
import shlex
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

DEFAULT_TARGETS = ("ivn", "slicer", "scripts")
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

SKIP_DIRS = frozenset({"__pycache__", ".venv", "venv", ".git", "node_modules", ".pytest_cache"})

# Patterns constructed with character classes so this module does not trigger itself.
_HARDCODED_PATH_RE = re.compile(
    r"(?:[/]Users[/]"
    r"|~[/]"
    r"|(?<![A-Za-z])[A-Za-z]:\\"
    r"|(?<![A-Za-z])[Cc]:[/]"
    r"|[/]Applications[/]"
    r"|[/]opt[/]homebrew[/])"
)

_MAC_ONLY_MODULES = frozenset({
    "AppKit",
    "Foundation",
    "Cocoa",
    "objc",
    "pyobjc",
    "Quartz",
    "CoreFoundation",
    "Metal",
    "mlx",
    "fcntl",
    "termios",
    "pty",
    "pwd",
    "grp",
    "resource",
})

_UNIX_ONLY_COMMANDS = frozenset({
    "bash",
    "sh",
    "zsh",
    "dash",
    "ksh",
    "fish",
    "chmod",
    "chown",
    "ln",
    "grep",
    "egrep",
    "fgrep",
    "sed",
    "awk",
    "gawk",
    "pbcopy",
    "pbpaste",
    "open",
    "osascript",
    "script",
})

_UNIX_PREFIXES = ("/bin/", "/sbin/", "/usr/bin/", "/".join(("", "opt", "homebrew", "")))

_UNIX_SHELL_SYNTAX_RE = re.compile(
    r"(?:"
    r"[/](?:bin|usr[/]bin|sbin|dev[/]null)(?:[/\s]|$)"
    r"|~[/]"
    r"|\$\("
    r"|`[^`]+`"
    r"|\bexport\s+[A-Za-z_]"
    r"|\bsource\s+"
    r"|2>\s*[/]dev[/]null"
    r"|\[\["
    r")"
)

_NON_PATH_OPEN_RECEIVERS = frozenset({
    "webbrowser",
    "Image",
    "tarfile",
    "shelve",
    "dbm",
    "sqlite3",
    "mmap",
    "urllib",
    "cv2",
})

_SUBPROCESS_CALL_NAMES = frozenset({
    "run",
    "Popen",
    "call",
    "check_call",
    "check_output",
    "getoutput",
    "getstatusoutput",
})

_OS_SHELL_CALL_NAMES = frozenset({"system", "popen"})


@dataclass(frozen=True)
class Violation:
    """Single portability violation reported by the scanner."""

    file: str
    line: int
    rule: str
    message: str

    def format(self) -> str:
        """Format as ``file:line: [RULE] message``."""
        return f"{self.file}:{self.line}: [{self.rule}] {self.message}"


def _collect_docstring_ids(tree: ast.AST) -> set[int]:
    """Return AST node object ids for module, class, and function docstrings."""
    doc_ids: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.body:
                first = node.body[0]
                if (
                    isinstance(first, ast.Expr)
                    and isinstance(first.value, ast.Constant)
                    and isinstance(first.value.value, str)
                ):
                    doc_ids.add(id(first.value))
    return doc_ids


def _build_parent_map(tree: ast.AST) -> dict[int, ast.AST]:
    """Map ``id(child) -> parent`` for every node in *tree*."""
    parents: dict[int, ast.AST] = {}
    for parent in ast.walk(tree):
        for child in ast.iter_child_nodes(parent):
            parents[id(child)] = parent
    return parents


def _catches_import_error(handlers: list[ast.ExceptHandler]) -> bool:
    for h in handlers:
        if h.type is None:
            return True
        for n in ast.walk(h.type):
            if isinstance(n, ast.Name) and n.id in {
                "ImportError",
                "ModuleNotFoundError",
                "Exception",
                "BaseException",
            }:
                return True
    return False


def _is_platform_check(test: ast.expr) -> bool:
    for n in ast.walk(test):
        if isinstance(n, ast.Attribute) and n.attr in {"platform", "name", "system"}:
            if isinstance(n.value, ast.Name) and n.value.id in {"sys", "os", "platform"}:
                return True
        if isinstance(n, ast.Name) and n.id == "TYPE_CHECKING":
            return True
    return False


def _is_guarded_import(node: ast.AST, parents: dict[int, ast.AST]) -> bool:
    cur: ast.AST | None = node
    while cur is not None:
        parent = parents.get(id(cur))
        if isinstance(parent, ast.Try):
            if cur in parent.body and _catches_import_error(parent.handlers):
                return True
        if isinstance(parent, ast.If) and _is_platform_check(parent.test):
            return True
        cur = parent
    return False


def _looks_like_file_mode(value: str) -> bool:
    if not value or not set(value).issubset(set("rwax+btU")):
        return False
    return any(ch in value for ch in "rwax")


def _has_encoding_arg(call: ast.Call, pos_index: int | None) -> bool:
    if pos_index is not None and len(call.args) > pos_index:
        arg = call.args[pos_index]
        if not (isinstance(arg, ast.Constant) and arg.value is None):
            return True
    for kw in call.keywords:
        if kw.arg is None:
            return True
        if kw.arg == "encoding":
            if not (isinstance(kw.value, ast.Constant) and kw.value.value is None):
                return True
    return False


def _extract_mode_arg(call: ast.Call, pos_index: int) -> tuple[bool, str]:
    """Return ``(is_known_constant, mode_str)`` for a call's mode argument."""
    mode_expr: ast.expr | None = None
    for kw in call.keywords:
        if kw.arg == "mode":
            mode_expr = kw.value
            break
    if mode_expr is None and len(call.args) > pos_index:
        mode_expr = call.args[pos_index]
    if mode_expr is None:
        return True, "r"
    if isinstance(mode_expr, ast.Constant):
        if mode_expr.value is None:
            return True, "r"
        if isinstance(mode_expr.value, str):
            return True, mode_expr.value
    return False, ""


def _cmd_basename(token: str) -> str:
    return token.rsplit("/", 1)[-1].rsplit("\\", 1)[-1]


def _is_unix_command_token(token: str) -> bool:
    if not token:
        return False
    if token.startswith(_UNIX_PREFIXES):
        return True
    return _cmd_basename(token) in _UNIX_ONLY_COMMANDS


def _inspect_command_string(cmd: str) -> str | None:
    """Return a reason string if *cmd* invokes a Unix-only tool or syntax."""
    segments = re.split(r"(?:&&|\|\||[;\n|])", cmd)
    for seg in segments:
        seg = seg.strip()
        if not seg:
            continue
        try:
            tokens = shlex.split(seg, posix=True)
        except ValueError:
            tokens = seg.split()
        idx = 0
        while idx < len(tokens) and re.match(r"^[A-Za-z_][A-Za-z0-9_]*=.*", tokens[idx]):
            idx += 1
        if idx >= len(tokens):
            continue
        head = tokens[idx]
        if _cmd_basename(head) == "env":
            idx += 1
            while idx < len(tokens) and tokens[idx].startswith("-"):
                idx += 1
            if idx < len(tokens):
                head = tokens[idx]
        if _is_unix_command_token(head):
            return f"invokes Unix-only command {head!r}"
    if _UNIX_SHELL_SYNTAX_RE.search(cmd):
        return "uses Unix shell syntax"
    return None


def _get_kwarg(call: ast.Call, name: str) -> ast.expr | None:
    for kw in call.keywords:
        if kw.arg == name:
            return kw.value
    return None


def _is_shell_true(call: ast.Call) -> bool:
    shell_expr = _get_kwarg(call, "shell")
    return isinstance(shell_expr, ast.Constant) and shell_expr.value is True


def _extract_string_value(expr: ast.expr) -> str | None:
    if isinstance(expr, ast.Constant) and isinstance(expr.value, str):
        return expr.value
    if isinstance(expr, ast.JoinedStr):
        parts: list[str] = []
        for val in expr.values:
            if isinstance(val, ast.Constant) and isinstance(val.value, str):
                parts.append(val.value)
            else:
                parts.append("ARG")
        return "".join(parts)
    return None


def _check_subprocess_call(call: ast.Call, rel_path: str) -> Violation | None:
    args_expr = _get_kwarg(call, "args")
    if args_expr is None and call.args:
        args_expr = call.args[0]
    if args_expr is None:
        return None

    shell_true = _is_shell_true(call)

    if isinstance(args_expr, (ast.List, ast.Tuple)) and args_expr.elts:
        idx = 0
        first_str = _extract_string_value(args_expr.elts[0])
        if first_str is not None and _cmd_basename(first_str) == "env":
            idx = 1
            while idx < len(args_expr.elts):
                s = _extract_string_value(args_expr.elts[idx])
                if s is None or not s.startswith("-"):
                    break
                idx += 1
        if idx < len(args_expr.elts):
            cmd_str = _extract_string_value(args_expr.elts[idx])
            if cmd_str is not None and _is_unix_command_token(cmd_str):
                return Violation(
                    file=rel_path,
                    line=call.lineno,
                    rule="BASH_SUBPROCESS",
                    message=f"Subprocess invokes Unix-only command {cmd_str!r}",
                )
        if shell_true:
            for elt in args_expr.elts:
                s = _extract_string_value(elt)
                if s is not None and _UNIX_SHELL_SYNTAX_RE.search(s):
                    return Violation(
                        file=rel_path,
                        line=call.lineno,
                        rule="BASH_SUBPROCESS",
                        message="Subprocess uses shell=True with Unix shell syntax",
                    )
        return None

    cmd_text = _extract_string_value(args_expr)
    if cmd_text is not None:
        reason = _inspect_command_string(cmd_text)
        if reason is not None:
            prefix = "Subprocess with shell=True" if shell_true else "Subprocess"
            return Violation(
                file=rel_path,
                line=call.lineno,
                rule="BASH_SUBPROCESS",
                message=f"{prefix} {reason}",
            )
    return None


class _PortabilityVisitor(ast.NodeVisitor):
    """AST visitor collecting portability violations for a single Python file."""

    def __init__(self, rel_path: str, docstring_ids: set[int], parents: dict[int, ast.AST]) -> None:
        self.rel_path = rel_path
        self.docstring_ids = docstring_ids
        self.parents = parents
        self.violations: list[Violation] = []
        self.datetime_aliases: set[str] = set()
        self.subprocess_aliases: set[str] = set()
        self.subprocess_funcs: dict[str, str] = {}
        self.os_aliases: set[str] = set()
        self.os_shell_funcs: dict[str, str] = {}

    def _add(self, line: int, rule: str, message: str) -> None:
        self.violations.append(Violation(file=self.rel_path, line=line, rule=rule, message=message))

    def visit_Import(self, node: ast.Import) -> None:
        guarded = _is_guarded_import(node, self.parents)
        for alias in node.names:
            top = alias.name.split(".", 1)[0]
            local_name = alias.asname or top
            if alias.name == "datetime":
                self.datetime_aliases.add(local_name)
            elif alias.name == "subprocess":
                self.subprocess_aliases.add(local_name)
            elif alias.name == "os":
                self.os_aliases.add(local_name)
            if top in _MAC_ONLY_MODULES and not guarded:
                self._add(node.lineno, "MAC_ONLY_IMPORT", f"Unconditional macOS/POSIX-only import {alias.name!r}")
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if node.level == 0 and node.module:
            top = node.module.split(".", 1)[0]
            guarded = _is_guarded_import(node, self.parents)
            if top in _MAC_ONLY_MODULES and not guarded:
                self._add(
                    node.lineno,
                    "MAC_ONLY_IMPORT",
                    f"Unconditional macOS/POSIX-only import from {node.module!r}",
                )
            if node.module == "datetime":
                for alias in node.names:
                    if alias.name == "UTC":
                        self._add(
                            node.lineno,
                            "PY311_DATETIME_UTC",
                            "datetime.UTC requires Python 3.11+; use datetime.timezone.utc for Python 3.10+",
                        )
            elif node.module == "subprocess":
                for alias in node.names:
                    if alias.name in _SUBPROCESS_CALL_NAMES:
                        self.subprocess_funcs[alias.asname or alias.name] = alias.name
            elif node.module == "os":
                for alias in node.names:
                    if alias.name in _OS_SHELL_CALL_NAMES:
                        self.os_shell_funcs[alias.asname or alias.name] = alias.name
        self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if (
            node.attr == "UTC"
            and isinstance(node.value, ast.Name)
            and node.value.id in self.datetime_aliases
        ):
            self._add(
                node.lineno,
                "PY311_DATETIME_UTC",
                f"{node.value.id}.UTC requires Python 3.11+; use datetime.timezone.utc for Python 3.10+",
            )
        self.generic_visit(node)

    def visit_Constant(self, node: ast.Constant) -> None:
        if isinstance(node.value, str) and id(node) not in self.docstring_ids:
            match = _HARDCODED_PATH_RE.search(node.value)
            if match:
                self._add(
                    node.lineno,
                    "HARDCODED_PATH",
                    f"Hardcoded OS-specific path fragment {match.group(0)!r} in string literal",
                )
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        self._check_open_and_path_io(node)
        self._check_subprocess_and_os(node)
        self.generic_visit(node)

    def _check_open_and_path_io(self, node: ast.Call) -> None:
        func = node.func
        if isinstance(func, ast.Name) and func.id == "open":
            is_known, mode_str = _extract_mode_arg(node, pos_index=1)
            if is_known and "b" not in mode_str and not _has_encoding_arg(node, pos_index=3):
                self._add(
                    node.lineno,
                    "MISSING_ENCODING",
                    f"Text open() (mode={mode_str!r}) missing explicit encoding=",
                )
            return

        if not isinstance(func, ast.Attribute):
            return

        attr = func.attr
        recv = func.value

        if attr == "open":
            if isinstance(recv, ast.Name) and recv.id in {"io", "builtins"}:
                is_known, mode_str = _extract_mode_arg(node, pos_index=1)
                if is_known and "b" not in mode_str and not _has_encoding_arg(node, pos_index=3):
                    self._add(
                        node.lineno,
                        "MISSING_ENCODING",
                        f"Text {recv.id}.open() (mode={mode_str!r}) missing explicit encoding=",
                    )
                return

            if isinstance(recv, ast.Name) and recv.id in _NON_PATH_OPEN_RECEIVERS:
                return

            # Path.open(mode='r', buffering=-1, encoding=None, ...)
            if len(node.args) == 0:
                is_known, mode_str = _extract_mode_arg(node, pos_index=0)
                if is_known and "b" not in mode_str and not _has_encoding_arg(node, pos_index=2):
                    self._add(
                        node.lineno,
                        "MISSING_ENCODING",
                        f"Text Path.open() (mode={mode_str!r}) missing explicit encoding=",
                    )
            else:
                arg0 = node.args[0]
                if (
                    isinstance(arg0, ast.Constant)
                    and isinstance(arg0.value, str)
                    and _looks_like_file_mode(arg0.value)
                ):
                    if "b" not in arg0.value and not _has_encoding_arg(node, pos_index=2):
                        self._add(
                            node.lineno,
                            "MISSING_ENCODING",
                            f"Text Path.open() (mode={arg0.value!r}) missing explicit encoding=",
                        )
            return

        if attr == "read_text":
            if not _has_encoding_arg(node, pos_index=0):
                self._add(node.lineno, "MISSING_ENCODING", "Path.read_text() missing explicit encoding=")
            return

        if attr == "write_text":
            if not _has_encoding_arg(node, pos_index=1):
                self._add(node.lineno, "MISSING_ENCODING", "Path.write_text() missing explicit encoding=")

    def _check_subprocess_and_os(self, node: ast.Call) -> None:
        func = node.func
        is_subprocess = False
        is_os_shell = False

        if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
            if func.value.id in self.subprocess_aliases and func.attr in _SUBPROCESS_CALL_NAMES:
                is_subprocess = True
            elif func.value.id in self.os_aliases and func.attr in _OS_SHELL_CALL_NAMES:
                is_os_shell = True
        elif isinstance(func, ast.Name):
            if func.id in self.subprocess_funcs:
                is_subprocess = True
            elif func.id in self.os_shell_funcs:
                is_os_shell = True

        if is_subprocess:
            violation = _check_subprocess_call(node, self.rel_path)
            if violation is not None:
                self.violations.append(violation)
        elif is_os_shell and node.args:
            cmd_text = _extract_string_value(node.args[0])
            if cmd_text is not None:
                reason = _inspect_command_string(cmd_text)
                if reason is not None:
                    self._add(node.lineno, "BASH_SUBPROCESS", f"os shell call {reason}")


def scan_file(path: Path, display_root: Path | None = None) -> list[Violation]:
    """Scan a single Python file and return sorted portability violations."""
    try:
        rel_path = (
            path.resolve().relative_to(display_root.resolve()).as_posix()
            if display_root is not None
            else path.as_posix()
        )
    except ValueError:
        rel_path = path.as_posix()

    try:
        source = path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        return [Violation(file=rel_path, line=1, rule="ENCODING_ERROR", message=f"Failed UTF-8 decode: {exc}")]

    try:
        tree = ast.parse(source, filename=str(path))
    except SyntaxError as exc:
        return [
            Violation(
                file=rel_path,
                line=exc.lineno or 1,
                rule="SYNTAX_ERROR",
                message=f"Could not parse Python source: {exc.msg}",
            )
        ]

    doc_ids = _collect_docstring_ids(tree)
    parents = _build_parent_map(tree)
    visitor = _PortabilityVisitor(rel_path=rel_path, docstring_ids=doc_ids, parents=parents)
    visitor.visit(tree)
    visitor.violations.sort(key=lambda v: (v.line, v.rule, v.message))
    return visitor.violations


def iter_python_files(targets: Sequence[Path]) -> list[Path]:
    """Expand file/directory targets into a sorted list of ``*.py`` files."""
    files: list[Path] = []
    seen: set[Path] = set()
    for target in targets:
        if target.is_file():
            if target.suffix == ".py" and target not in seen:
                seen.add(target)
                files.append(target)
        elif target.is_dir():
            for candidate in sorted(target.rglob("*.py")):
                if any(part in SKIP_DIRS for part in candidate.parts):
                    continue
                if candidate not in seen:
                    seen.add(candidate)
                    files.append(candidate)
    return files


def scan_targets(targets: Sequence[Path], display_root: Path | None = None) -> list[Violation]:
    """Scan all Python files across *targets* and return sorted violations."""
    violations: list[Violation] = []
    for py_file in iter_python_files(targets):
        violations.extend(scan_file(py_file, display_root=display_root))
    violations.sort(key=lambda v: (v.file, v.line, v.rule, v.message))
    return violations


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point. Returns 0 when clean, 1 on violations, 2 on bad paths."""
    _configure_utf8_streams()
    repo_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Check ImplantVN Python files for cross-platform portability.")
    parser.add_argument(
        "targets",
        nargs="*",
        help="Files or directories to scan (default: ivn, slicer, and scripts relative to repo root).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON instead of line-oriented text.",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.targets:
        targets: list[Path] = []
        for raw in args.targets:
            p = Path(raw)
            if not p.exists():
                alt = repo_root / raw
                if alt.exists():
                    p = alt
                else:
                    print(f"error: target path does not exist: {raw}", file=sys.stderr)
                    return 2
            targets.append(p)
        resolved_root = repo_root.resolve()
        display_root = (
            resolved_root
            if all(resolved_root in t.resolve().parents or t.resolve() == resolved_root for t in targets)
            else None
        )
    else:
        targets = [repo_root / d for d in DEFAULT_TARGETS if (repo_root / d).exists()]
        display_root = repo_root

    violations = scan_targets(targets, display_root=display_root)

    if args.json:
        payload = {"count": len(violations), "violations": [asdict(v) for v in violations]}
        print(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False))
    else:
        for v in violations:
            print(v.format())
        if not violations:
            print("OK: 0 portability violations found.")

    return 1 if violations else 0


if __name__ == "__main__":
    _reexec = _ensure_utf8_mode()
    if _reexec is not None:
        raise SystemExit(_reexec)
    raise SystemExit(main())
