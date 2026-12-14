"""Single-command ImplantVN Demo V1 (0.1.0-demo) runner for synthetic R46 & R16 cases.

Reuses ``_run_full_chain_pipeline`` from ``tests/e2e/test_e2e_full_chain.py`` directly
(zero duplicated geometry, sinus, registration, bite, planner, or decision logic).

100% SYNTHETIC PHANTOM ONLY — NOT FOR CLINICAL USE.
Runs completely offline with zero network calls and zero PHI.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import types
from pathlib import Path
from typing import Any, Iterator, Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

SYNTHETIC_DISCLAIMER = (
    "Internal research prototype — synthetic phantom only, not for clinical use"
)

_CASE_SPECS: dict[str, dict[str, Any]] = {
    "r46": {
        "case_id": "IVN-DEMO-R46-001",
        "arch_scenario": "missing_r46",
        "bite_mode": "clean_r46",
        "src_patient_prefix": "SYNTH_DEMO_R46",
        "seed": 46,
    },
    "r16": {
        "case_id": "IVN-DEMO-R16-001",
        "arch_scenario": "missing_r16",
        "bite_mode": "noisy_r16",
        "src_patient_prefix": "SYNTH_DEMO_R16",
        "seed": 16,
    },
}


class DemoError(RuntimeError):
    """Fail-closed error raised when Demo V1 preconditions or execution fail."""


class _ApproxValue:
    """Minimal numeric tolerance helper used only if pytest is not installed."""

    def __init__(self, expected: float, rel: float = 1e-6, abs_tol: float | None = None) -> None:
        self.expected = float(expected)
        self.rel = float(rel)
        self.abs_tol = None if abs_tol is None else float(abs_tol)

    def __eq__(self, other: object) -> bool:
        try:
            actual = float(other)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return False
        if self.abs_tol is not None:
            tol = self.abs_tol
        else:
            tol = self.rel * abs(self.expected)
        return abs(actual - self.expected) <= tol


def _install_pytest_shim_if_missing() -> None:
    """Provide a minimal ``pytest`` shim ONLY when ``pytest`` is not installed."""
    try:
        import pytest  # noqa: F401
        return
    except ImportError:
        pass

    shim = types.ModuleType("pytest")

    @contextlib.contextmanager
    def _raises(
        expected_exc: type[BaseException] | tuple[type[BaseException], ...],
        match: str | None = None,
    ) -> Iterator[None]:
        try:
            yield
        except expected_exc as exc:
            if match is not None and not re.search(match, str(exc)):
                raise AssertionError(
                    f"Exception {exc!r} did not match pattern {match!r}"
                ) from exc
            return
        raise AssertionError(f"Expected {expected_exc!r} to be raised")

    def _approx(
        expected: float,
        rel: float = 1e-6,
        abs: float | None = None,  # noqa: A002
    ) -> _ApproxValue:
        return _ApproxValue(expected, rel=rel, abs_tol=abs)

    class _MonkeyPatch:
        pass

    shim.raises = _raises  # type: ignore[attr-defined]
    shim.approx = _approx  # type: ignore[attr-defined]
    shim.MonkeyPatch = _MonkeyPatch  # type: ignore[attr-defined]
    sys.modules["pytest"] = shim


class _RestoringMonkeyPatch:
    """Lightweight MonkeyPatch replacement that cleanly restores patched attributes."""

    def __init__(self) -> None:
        self._undo_stack: list[tuple[Any, str, Any]] = []

    def setattr(self, target: Any, name: str, value: Any) -> None:
        original = getattr(target, name)
        self._undo_stack.append((target, name, original))
        setattr(target, name, value)

    def undo(self) -> None:
        while self._undo_stack:
            target, name, original = self._undo_stack.pop()
            setattr(target, name, original)


def _check_matplotlib_available() -> None:
    """Fail closed with a clear Vietnamese install hint when matplotlib is absent."""
    try:
        import matplotlib  # noqa: F401
        from matplotlib.backends.backend_pdf import PdfPages  # noqa: F401
    except ImportError as exc:
        raise DemoError(
            "Thiếu thư viện 'matplotlib' nên không thể xuất báo cáo PDF tiếng Việt. "
            "Cài đặt bằng lệnh: pip install matplotlib "
            '(hoặc trong 3D Slicer: slicer.util.pip_install("matplotlib")).'
        ) from exc


def _read_project_version() -> str:
    pyproject_path = REPO_ROOT / "pyproject.toml"
    if not pyproject_path.is_file():
        return "0.1.0-demo"
    content = pyproject_path.read_text(encoding="utf-8")
    match = re.search(r'^version\s*=\s*"([^"]+)"', content, flags=re.MULTILINE)
    return match.group(1) if match else "0.1.0-demo"


def _get_git_commit() -> str:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(REPO_ROOT),
            env={**os.environ, "PYTHONUTF8": "1"},
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        if proc.returncode == 0:
            commit = proc.stdout.strip()
            if commit:
                return commit
    except OSError:
        pass
    return "unknown"


def parse_cases_arg(raw_cases: str) -> list[str]:
    """Parse and validate ``--cases`` comma-separated case keys (``r46``, ``r16``)."""
    tokens = [tok.strip().lower() for tok in raw_cases.split(",") if tok.strip()]
    if not tokens:
        raise DemoError("Tham số --cases không được rỗng (hợp lệ: r46, r16).")
    ordered: list[str] = []
    for tok in tokens:
        if tok not in _CASE_SPECS:
            valid = ", ".join(sorted(_CASE_SPECS))
            raise DemoError(f"Mã ca không hợp lệ: {tok!r} (chỉ hỗ trợ: {valid}).")
        if tok not in ordered:
            ordered.append(tok)
    return ordered


def _export_options_table(case_data: dict[str, Any], dest_path: Path, disclaimer: str) -> None:
    """Export unweighted Pareto/options presentation directly from validated case JSON."""
    decision = case_data["decision"]
    cost = case_data["cost"]
    payload = {
        "schema_version": "1.0.0",
        "case_id": case_data["case_id"],
        "site_fdi": case_data["site_fdi"],
        "data_kind": case_data["data_kind"],
        "review_status": case_data["review_status"],
        "disclaimer": disclaimer,
        "ordering_rule": decision["ordering_rule"],
        "objectives": decision["objectives"],
        "fronts": decision["fronts"],
        "dominated_by": decision["dominated_by"],
        "rejected": decision["rejected"],
        "presented": decision["presented"],
        "selected_option_id": decision["selected_option_id"],
        "options": case_data["options"],
        "cost_options": cost["options"],
    }
    dest_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def run_case_pipeline(case_key: str, tmp_path: Path) -> tuple[dict[str, Any], dict[str, Any], Any]:
    """Chạy chuỗi F01-F14 cho một ca phantom (``r46``/``r16``) trong *tmp_path*.

    Hàm public dùng chung cho ``run_demo`` và ``slicer/ImplantVN/logic/demo_case.py``
    (không nhân bản logic). Trả về ``(result, trace, spec)``: ``result`` là dict gốc của
    ``_run_full_chain_pipeline``; ``trace`` chứa thêm volume, mask, mesh IOS, các phương án...
    """
    (key,) = parse_cases_arg(case_key)
    _check_matplotlib_available()
    _install_pytest_shim_if_missing()
    from tests.e2e.test_e2e_full_chain import _FullChainSpec, _run_full_chain_pipeline

    spec_cfg = _CASE_SPECS[key]
    spec = _FullChainSpec(
        case_id=spec_cfg["case_id"],
        arch_scenario=spec_cfg["arch_scenario"],
        bite_mode=spec_cfg["bite_mode"],
        src_patient_prefix=spec_cfg["src_patient_prefix"],
        seed=spec_cfg["seed"],
    )
    trace: dict[str, Any] = {}
    mp = _RestoringMonkeyPatch()
    try:
        result = _run_full_chain_pipeline(
            spec,
            tmp_path=Path(tmp_path),
            monkeypatch=mp,  # type: ignore[arg-type]
            trace=trace,
        )
    finally:
        mp.undo()
    return result, trace, spec


def run_demo(out_dir: Path, cases: Sequence[str] = ("r46", "r16")) -> dict[str, Any]:
    """Execute the full ImplantVN synthetic Demo V1 pipeline and write outputs to *out_dir*."""
    selected_cases = parse_cases_arg(",".join(cases))
    _check_matplotlib_available()
    _install_pytest_shim_if_missing()

    from ivn.options import NO_BEST_DISCLAIMER

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    case_summaries: dict[str, dict[str, Any]] = {}

    for case_key in selected_cases:
        case_t0 = time.perf_counter()
        case_out_dir = out_path / case_key
        case_out_dir.mkdir(parents=True, exist_ok=True)

        with tempfile.TemporaryDirectory(prefix=f"implantvn_demo_{case_key}_") as tmp_dir:
            result, _trace, spec = run_case_pipeline(case_key, Path(tmp_dir))

            fdi = int(result["fdi_detected"])
            case_dir = Path(result["case_dir"])
            src_case_json = case_dir / "exports" / f"case_r{fdi}.json"
            src_pdf = Path(result["pdf_path"])
            src_ekb_json = case_dir / "exports" / "ekb_report" / "report.json"
            src_ekb_csv = case_dir / "exports" / "ekb_report" / "corrections.csv"

            dst_case_json = case_out_dir / f"case_r{fdi}.json"
            dst_options_json = case_out_dir / "options_table.json"
            dst_pdf = case_out_dir / f"report_r{fdi}.pdf"
            dst_ekb_json = case_out_dir / "ekb_report.json"
            dst_ekb_csv = case_out_dir / "corrections.csv"

            shutil.copy2(src_case_json, dst_case_json)
            shutil.copy2(src_pdf, dst_pdf)
            shutil.copy2(src_ekb_json, dst_ekb_json)
            shutil.copy2(src_ekb_csv, dst_ekb_csv)

            case_data = json.loads(dst_case_json.read_text(encoding="utf-8"))
            _export_options_table(case_data, dst_options_json, NO_BEST_DISCLAIMER)

        case_elapsed = round(time.perf_counter() - case_t0, 3)
        case_summaries[case_key] = {
            "case_id": spec.case_id,
            "site_fdi": fdi,
            "selected_option_id": str(result["selected_cand"].id),
            "runtime_seconds": case_elapsed,
            "outputs": {
                "case_json": f"{case_key}/{dst_case_json.name}",
                "options_table": f"{case_key}/{dst_options_json.name}",
                "report_pdf": f"{case_key}/{dst_pdf.name}",
                "ekb_report": f"{case_key}/{dst_ekb_json.name}",
                "corrections_csv": f"{case_key}/{dst_ekb_csv.name}",
            },
        }

    total_elapsed = round(time.perf_counter() - t0, 3)
    summary: dict[str, Any] = {
        "version": _read_project_version(),
        "disclaimer": SYNTHETIC_DISCLAIMER,
        "data_kind": "SYNTHETIC_PHANTOM",
        "git_commit": _get_git_commit(),
        "python_version": sys.version.split()[0],
        "runtime_seconds": total_elapsed,
        "cases": case_summaries,
    }
    summary_path = out_path / "demo_summary.json"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return summary


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for Demo V1 runner."""
    parser = argparse.ArgumentParser(
        description=(
            "ImplantVN Demo V1 (0.1.0-demo): chạy trọn chuỗi F01-F14 trên phantom "
            "synthetic R46 & R16 (offline, không PHI, không dùng điều trị thật)."
        )
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("demo_out"),
        help="Thư mục đầu ra cho kết quả demo (mặc định: demo_out).",
    )
    parser.add_argument(
        "--cases",
        type=str,
        default="r46,r16",
        help="Danh sách ca synthetic cần chạy, phân tách bằng dấu phẩy (mặc định: r46,r16).",
    )
    return parser.parse_args(list(argv) if argv is not None else None)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for Demo V1."""
    args = parse_args(argv)
    try:
        cases = parse_cases_arg(args.cases)
        summary = run_demo(args.out, cases=cases)
    except DemoError as exc:
        print(f"LỖI DEMO: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"LỖI KHÔNG MONG ĐỢI: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    print(
        f"ImplantVN Demo V1 ({summary['version']}) — {summary['disclaimer']}"
    )
    print(
        f"Commit: {summary['git_commit']} | Python: {summary['python_version']} | "
        f"Tổng thời gian: {summary['runtime_seconds']:.2f} s"
    )
    for key, info in summary["cases"].items():
        print(
            f"- [{key.upper()}] {info['case_id']} | FDI={info['site_fdi']} | "
            f"Phương án chọn={info['selected_option_id']} | {info['runtime_seconds']:.2f} s"
        )
        for label, rel_path in info["outputs"].items():
            print(f"    {label}: {rel_path}")
    print("  summary: demo_summary.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
