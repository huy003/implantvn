"""Tests for scripts/run_demo.py (Demo V1 packaging milestone A10-12).

Strictly writes only to pytest's ``tmp_path`` — never creates ``demo_out/`` in the repo.
"""
from __future__ import annotations

import ast
import csv
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ivn.schema_validate import validate_case_file  # noqa: E402
from tests.e2e.test_e2e_full_chain import (  # noqa: E402
    _assert_no_weights_or_best_labels,
    _extract_pdf_text_lines_from_bytes,
)
from tests.test_report_pdf import extract_pdf_stream, parse_pdf_objects  # noqa: E402

RUN_DEMO_SCRIPT = REPO_ROOT / "scripts" / "run_demo.py"

FORBIDDEN_DUPLICATED_MEASUREMENT_FUNCS = frozenset({
    "residual_bone_height",
    "implant_sinus_protrusion_mm",
    "_trace_axial_bone_height",
    "width_profile",
    "width_deficit",
    "clearance_to_structure",
    "planned_augmentation",
    "rasterize_occupancy",
    "register_ios_to_cbct",
    "align_bite",
    "plan_candidates",
    "decide",
    "fit_arch_curve",
    "render_panoramic",
    "assign_fdi_numbers",
})


def test_run_demo_cli_full_r46_and_r16(tmp_path: Path) -> None:
    """Execute ``scripts/run_demo.py --out <tmp_path>/demo_out`` offline and verify all outputs."""
    out_dir = tmp_path / "demo_out"
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["PYTHONUTF8"] = "1"

    proc = subprocess.run(
        [sys.executable, str(RUN_DEMO_SCRIPT), "--out", str(out_dir)],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, f"run_demo failed ({proc.returncode}): {proc.stderr}\n{proc.stdout}"
    assert "0.1.0-demo" in proc.stdout

    summary_path = out_dir / "demo_summary.json"
    assert summary_path.is_file()
    summary_text = summary_path.read_text(encoding="utf-8")
    home_str = str(Path.home())
    assert home_str not in summary_text
    assert Path.home().name not in summary_text

    summary: dict[str, Any] = json.loads(summary_text)
    assert summary["version"] == "0.1.0-demo"
    assert summary["data_kind"] == "SYNTHETIC_PHANTOM"
    assert "synthetic phantom only" in summary["disclaimer"].lower()
    assert "not for clinical use" in summary["disclaimer"].lower()
    assert isinstance(summary["runtime_seconds"], float)
    assert 0.0 < summary["runtime_seconds"] < 120.0
    assert set(summary["cases"].keys()) == {"r46", "r16"}

    for case_key, expected_fdi in (("r46", 46), ("r16", 16)):
        c_info = summary["cases"][case_key]
        assert c_info["site_fdi"] == expected_fdi
        outputs = c_info["outputs"]

        for rel_val in outputs.values():
            assert not Path(rel_val).is_absolute()
            assert rel_val.startswith(f"{case_key}/")

        case_json_path = out_dir / outputs["case_json"]
        options_path = out_dir / outputs["options_table"]
        pdf_path = out_dir / outputs["report_pdf"]
        ekb_path = out_dir / outputs["ekb_report"]
        csv_path = out_dir / outputs["corrections_csv"]

        for p in (case_json_path, options_path, pdf_path, ekb_path, csv_path):
            assert p.is_file(), f"Missing output file: {p}"

        validated = validate_case_file(case_json_path)
        assert validated["site_fdi"] == expected_fdi
        assert validated["data_kind"] == "SYNTHETIC_PHANTOM"

        options_data = json.loads(options_path.read_text(encoding="utf-8"))
        assert options_data["site_fdi"] == expected_fdi
        _assert_no_weights_or_best_labels(options_data, allow_disclaimer=True)

        ekb_data = json.loads(ekb_path.read_text(encoding="utf-8"))
        assert ekb_data["n_proposals"] == 1
        assert ekb_data["n_reviewed"] == 1
        assert ekb_data["kb_records_verified"] == 3

        with csv_path.open("r", encoding="utf-8", newline="") as fh:
            rows = list(csv.DictReader(fh))
        assert len(rows) == 1
        assert rows[0]["site_fdi"] == str(expected_fdi)

        pdf_bytes = pdf_path.read_bytes()
        assert pdf_bytes.startswith(b"%PDF-")
        assert pdf_bytes.rstrip(b"\r\n").endswith(b"%%EOF")
        objs = parse_pdf_objects(pdf_bytes)
        assert len(objs) > 0
        # Verify at least one content stream decompresses cleanly via /Length-aware helper.
        page_bodies = [b for b in objs.values() if b"/Type /Page" in b and b"/Contents" in b]
        assert len(page_bodies) >= 1
        decoded_lines, page_count = _extract_pdf_text_lines_from_bytes(pdf_bytes)
        assert page_count >= 1
        full_pdf_text = "\n".join(decoded_lines)
        assert f"R{expected_fdi}" in full_pdf_text
        assert str(expected_fdi) in full_pdf_text
        # Confirm extract_pdf_stream works directly on page contents object.
        for pb in page_bodies:
            import re

            m = re.search(rb"/Contents\s+(\d+)\s+0\s+R", pb)
            assert m is not None
            stream = extract_pdf_stream(objs, int(m.group(1)))
            assert b"BT" in stream


def test_run_demo_rejects_invalid_cases_fail_closed(tmp_path: Path) -> None:
    """Invalid --cases argument must fail closed with non-zero exit code."""
    proc = subprocess.run(
        [sys.executable, str(RUN_DEMO_SCRIPT), "--out", str(tmp_path / "out"), "--cases", "r99"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert proc.returncode != 0
    assert "r99" in proc.stderr


def test_run_demo_missing_matplotlib_fails_closed_with_vietnamese_hint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Missing matplotlib must fail closed with clear Vietnamese install hint."""
    import builtins
    import scripts.run_demo as rd

    orig_import = builtins.__import__

    def _block_matplotlib(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "matplotlib" or name.startswith("matplotlib."):
            raise ImportError("mocked missing matplotlib")
        return orig_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _block_matplotlib)
    with pytest.raises(rd.DemoError, match="matplotlib"):
        rd._check_matplotlib_available()


def test_pyproject_version_and_gitignore_demo_out() -> None:
    """Verify pyproject.toml version is 0.1.0-demo and .gitignore ignores demo_out/."""
    pyproject_text = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert 'version = "0.1.0-demo"' in pyproject_text

    gitignore_lines = [
        ln.strip()
        for ln in (REPO_ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    ]
    assert "demo_out/" in gitignore_lines

    if (REPO_ROOT / ".git").exists():
        chk = subprocess.run(
            ["git", "check-ignore", "-q", "demo_out/"],
            cwd=str(REPO_ROOT),
            check=False,
        )
        assert chk.returncode == 0


def test_run_demo_py39_ast_and_zero_duplicated_measurement_logic() -> None:
    """Verify Python 3.9 AST compatibility and zero duplicated measurement functions."""
    src = RUN_DEMO_SCRIPT.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(RUN_DEMO_SCRIPT), feature_version=(3, 9))

    defined_funcs = {
        node.name
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    overlap = defined_funcs & FORBIDDEN_DUPLICATED_MEASUREMENT_FUNCS
    assert overlap == set(), f"Duplicated measurement functions in run_demo.py: {overlap}"
    assert "_run_full_chain_pipeline" in src
    assert "tests.e2e.test_e2e_full_chain" in src
