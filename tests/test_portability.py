"""Unit and CLI tests for scripts/check_portability.py."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from scripts import check_portability as cp

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT_PATH = REPO_ROOT / "scripts" / "check_portability.py"


def _write_py(tmp_path: Path, name: str, code: str) -> Path:
    p = tmp_path / name
    p.write_text(code, encoding="utf-8")
    return p


@pytest.mark.parametrize(
    ("name", "code", "expected_fragment"),
    [
        ("users_path.py", 'P = "/Users/foo/bar"\n', "/Users/"),
        ("tilde_path.py", 'P = "~/Desktop/data"\n', "~/"),
        ("win_raw_path.py", 'P = r"C:\\data\\case"\n', "C:\\"),
        ("win_escaped_path.py", 'P = "C:\\\\data\\\\case"\n', "C:\\"),
        ("apps_path.py", 'P = "/Applications/3D Slicer.app"\n', "/Applications/"),
        ("homebrew_path.py", 'P = "/opt/homebrew/bin/tool"\n', "/opt/homebrew/"),
        ("fstring_path.py", 'user = "alice"\nP = f"/Users/{user}/out"\n', "/Users/"),
    ],
)
def test_hardcoded_paths_flagged(tmp_path: Path, name: str, code: str, expected_fragment: str) -> None:
    target = _write_py(tmp_path, name, code)
    violations = cp.scan_file(target)
    assert len(violations) == 1
    assert violations[0].rule == "HARDCODED_PATH"
    assert expected_fragment in violations[0].message
    assert cp.main([str(target)]) == 1


def test_docstrings_with_example_paths_ignored(tmp_path: Path) -> None:
    code = (
        '"""Example: C:\\\\Users\\\\demo and /Users/demo and ~/Desktop."""\n'
        "def fn():\n"
        '    """Also ~/Documents."""\n'
        "    return 1\n"
    )
    target = _write_py(tmp_path, "doc_only.py", code)
    assert cp.scan_file(target) == []
    assert cp.main([str(target)]) == 0


@pytest.mark.parametrize(
    ("name", "code"),
    [
        ("open_default.py", 'f = open("a.txt")\n'),
        ("open_r.py", 'f = open("a.txt", "r")\n'),
        ("open_w.py", 'f = open("a.txt", "w")\n'),
        ("open_a.py", 'f = open("a.txt", "a")\n'),
        ("open_rplus.py", 'f = open("a.txt", "r+")\n'),
        ("open_rt.py", 'f = open("a.txt", "rt")\n'),
        ("open_wt.py", 'f = open("a.txt", "wt")\n'),
        ("path_open_default.py", 'from pathlib import Path\np = Path("a.txt")\nf = p.open()\n'),
        ("path_open_w.py", 'from pathlib import Path\np = Path("a.txt")\nf = p.open("w")\n'),
        ("path_read_text.py", 'from pathlib import Path\ns = Path("a.txt").read_text()\n'),
        ("path_write_text.py", 'from pathlib import Path\nPath("a.txt").write_text("hi")\n'),
    ],
)
def test_missing_encoding_flagged(tmp_path: Path, name: str, code: str) -> None:
    target = _write_py(tmp_path, name, code)
    violations = cp.scan_file(target)
    assert any(v.rule == "MISSING_ENCODING" for v in violations)
    assert cp.main([str(target)]) == 1


@pytest.mark.parametrize(
    ("name", "code"),
    [
        ("open_rb.py", 'f = open("a.bin", "rb")\n'),
        ("open_wb.py", 'f = open("a.bin", "wb")\n'),
        ("open_ab.py", 'f = open("a.bin", "ab")\n'),
        ("open_rplusb.py", 'f = open("a.bin", "r+b")\n'),
        ("open_w_utf8.py", 'f = open("a.txt", "w", encoding="utf-8")\n'),
        ("path_open_rb.py", 'from pathlib import Path\nf = Path("a.bin").open("rb")\n'),
        ("path_open_utf8.py", 'from pathlib import Path\nf = Path("a.txt").open("w", encoding="utf-8")\n'),
        ("path_read_utf8.py", 'from pathlib import Path\ns = Path("a.txt").read_text(encoding="utf-8")\n'),
        ("path_write_utf8.py", 'from pathlib import Path\nPath("a.txt").write_text("hi", encoding="utf-8")\n'),
        ("zipfile_open.py", 'import zipfile\nwith zipfile.ZipFile("a.zip") as zf:\n    zf.open("member.txt")\n'),
    ],
)
def test_valid_file_io_allowed(tmp_path: Path, name: str, code: str) -> None:
    target = _write_py(tmp_path, name, code)
    assert cp.scan_file(target) == []
    assert cp.main([str(target)]) == 0


@pytest.mark.parametrize(
    ("name", "code"),
    [
        ("imp_objc.py", "import objc\n"),
        ("imp_fcntl.py", "import fcntl\n"),
        ("from_appkit.py", "from AppKit import NSApp\n"),
        ("imp_foundation.py", "import Foundation\n"),
        ("imp_mlx.py", "import mlx\n"),
        ("func_imp_termios.py", "def f():\n    import termios\n"),
    ],
)
def test_mac_only_imports_flagged(tmp_path: Path, name: str, code: str) -> None:
    target = _write_py(tmp_path, name, code)
    violations = cp.scan_file(target)
    assert len(violations) == 1
    assert violations[0].rule == "MAC_ONLY_IMPORT"
    assert cp.main([str(target)]) == 1


def test_guarded_mac_import_allowed(tmp_path: Path) -> None:
    code = (
        "import sys\n"
        "try:\n"
        "    import fcntl\n"
        "except ImportError:\n"
        "    fcntl = None\n"
        'if sys.platform == "darwin":\n'
        "    import AppKit\n"
    )
    target = _write_py(tmp_path, "guarded.py", code)
    assert cp.scan_file(target) == []
    assert cp.main([str(target)]) == 0


@pytest.mark.parametrize(
    ("name", "code"),
    [
        ("sub_bash.py", 'import subprocess\nsubprocess.run(["bash", "-c", "ls"])\n'),
        ("sub_bin_sh.py", 'import subprocess\nsubprocess.Popen(["/bin/sh", "-c", "echo hi"])\n'),
        ("sub_grep.py", 'import subprocess\nsubprocess.check_output(["grep", "-n", "x", "y"])\n'),
        ("sub_osascript.py", 'import subprocess\nsubprocess.run(["osascript", "-e", "beep"])\n'),
        ("sub_shell_unix.py", 'import subprocess\nsubprocess.run("echo $(whoami)", shell=True)\n'),
        ("os_system_chmod.py", 'import os\nos.system("chmod +x run.sh")\n'),
    ],
)
def test_bash_subprocess_flagged(tmp_path: Path, name: str, code: str) -> None:
    target = _write_py(tmp_path, name, code)
    violations = cp.scan_file(target)
    assert len(violations) == 1
    assert violations[0].rule == "BASH_SUBPROCESS"
    assert cp.main([str(target)]) == 1


@pytest.mark.parametrize(
    ("name", "code"),
    [
        ("datetime_attr.py", "import datetime\nnow = datetime.datetime.now(datetime.UTC)\n"),
        ("datetime_alias.py", "import datetime as dt\nnow = dt.datetime.now(dt.UTC)\n"),
        ("from_datetime_utc.py", "from datetime import UTC, datetime\nnow = datetime.now(UTC)\n"),
    ],
)
def test_py311_datetime_utc_flagged(tmp_path: Path, name: str, code: str) -> None:
    target = _write_py(tmp_path, name, code)
    violations = cp.scan_file(target)
    assert len(violations) == 1
    assert violations[0].rule == "PY311_DATETIME_UTC"
    assert cp.main([str(target)]) == 1


def test_clean_cross_platform_file_cli_and_json(tmp_path: Path) -> None:
    code = (
        "from __future__ import annotations\n"
        "from datetime import datetime, timezone\n"
        "from pathlib import Path\n"
        "import subprocess\n"
        "import sys\n\n"
        "def run_tool(out_dir: Path) -> str:\n"
        '    p = out_dir / "meta.txt"\n'
        '    p.write_text(datetime.now(timezone.utc).isoformat(), encoding="utf-8")\n'
        '    with open(out_dir / "raw.bin", "wb") as fh:\n'
        '        fh.write(b"ok")\n'
        '    subprocess.run([sys.executable, "-V"], check=False)\n'
        '    return p.read_text(encoding="utf-8")\n'
    )
    target = _write_py(tmp_path, "clean_mod.py", code)

    res_text = subprocess.run(
        [sys.executable, str(SCRIPT_PATH), str(target)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_text.returncode == 0
    assert "0 portability violations" in res_text.stdout

    res_json = subprocess.run(
        [sys.executable, str(SCRIPT_PATH), "--json", str(target)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_json.returncode == 0
    data = json.loads(res_json.stdout)
    assert data == {"count": 0, "violations": []}


def test_cli_reports_file_line_rule_and_nonzero_exit(tmp_path: Path) -> None:
    target = _write_py(
        tmp_path,
        "bad.py",
        'from datetime import UTC\np = "/Users/demo/x"\nopen("x.txt", "r")\n',
    )
    res = subprocess.run(
        [sys.executable, str(SCRIPT_PATH), str(target)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 1
    assert ":1: [PY311_DATETIME_UTC]" in res.stdout
    assert ":2: [HARDCODED_PATH]" in res.stdout
    assert ":3: [MISSING_ENCODING]" in res.stdout


def test_check_portability_self_clean() -> None:
    assert cp.scan_file(SCRIPT_PATH, display_root=REPO_ROOT) == []
    assert cp.main([str(SCRIPT_PATH)]) == 0
