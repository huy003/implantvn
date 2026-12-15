"""V2-25 regression tests for the 15 December snapshot and S7 preview lifecycle."""
from __future__ import annotations

import ast
import json
import re
import sys
from collections import Counter
from copy import copy
from unittest.mock import Mock

import pytest

from tests import test_audit_v217 as baseline
from tests.test_audit_v214 import _bare_s7_panel

ROOT = baseline.REPO_ROOT
AUDIT = ROOT / "docs" / "audit"
CSV = AUDIT / "IMPLANTVN_PARITY_MATRIX_2026-12-15.csv"
REPORT = AUDIT / "FEATURE_PARITY_UPDATE_2026-12-15.md"
SNAPSHOT = "33f47b3fc2487a091d4855db65dcd97ab7a2c3f3"
TREE = "7e7cde6b9ff44275f6a764a2899d404bf23a0dc3"


@pytest.fixture
def window_panel(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "slicer" / "ImplantVN"))
    from ImplantVNLib.ui import guide_window_panel as ui

    qt = Mock()
    qt.QDoubleSpinBox.side_effect = Mock
    qt.QComboBox.side_effect = lambda: Mock(currentIndex=-1)
    qt.QPushButton.side_effect = lambda text: Mock(text=text)
    monkeypatch.setitem(sys.modules, "slicer", Mock())
    monkeypatch.setattr(ui, "qt", qt)
    monkeypatch.setattr(ui, "_HAS_QT", True)
    panel = ui.GuideWindowPanel()
    panel.step.add_window((0., 0., 0.), x_axis_lps=(1., 0., 0.), up_axis_lps=(0., 0., 1.))
    panel._draft = panel._preview_key = panel.last_directory = object()
    panel.step.preview_node = Mock()
    panel.export_btn.setEnabled(True)
    return panel


def _emit(widget, signature, value):
    signal, callback = widget.connect.call_args.args
    assert signal == signature
    callback(value)


@pytest.mark.parametrize("name,signal,value", [
    ("clearance_spin", "valueChanged(double)", 1.5),
    ("wall_spin", "valueChanged(double)", 2.8),
    ("arch_margin_spin", "valueChanged(double)", 18.),
    ("implant_combo", "currentIndexChanged(int)", 3),
    ("reference_line", "currentNodeChanged(vtkMRMLNode*)", None),
])
def test_input_signal_immediately_discards_preview(window_panel, name, signal, value):
    panel = window_panel
    node = panel.step.preview_node
    revision = panel.step.revision
    panel.size_spins[0].setValue.reset_mock()
    _emit(getattr(panel, name), signal, value)
    assert panel._draft is panel._preview_key is panel.last_directory is None
    assert panel.step.preview_node is None and panel.step.revision == revision + 1
    node.GetScene().RemoveNode.assert_called_once_with(node)
    panel.export_btn.setEnabled.assert_called_with(False)
    panel._timer.stop.assert_called_once()
    panel.size_spins[0].setValue.assert_not_called()
    assert len(panel.step.windows) == 1


def test_input_change_during_job_keeps_polling_but_discards_late_result(window_panel):
    panel = window_panel
    job = panel._job = Mock()
    panel._draft = None
    panel._live = Mock(return_value=object())
    panel._key = Mock(return_value=panel._preview_key)
    _emit(panel.reference_line, "currentNodeChanged(vtkMRMLNode*)", object())
    panel._timer.stop.assert_not_called()
    assert panel._preview_key is None
    job.done.return_value = True
    panel._poll()
    job.result.assert_not_called()
    assert panel._draft is panel._job is None
    panel.export_btn.setEnabled.assert_called_with(False)
    panel.build_btn.setEnabled.assert_called_with(True)


def test_applied_window_edit_drops_export_without_double_revision(window_panel):
    panel = window_panel
    revision = panel.step.revision
    for spin, value in zip(panel.size_spins, (2., 3., 12.)):
        spin.value = value
    assert "Đã đổi" in panel.on_apply_size()
    assert panel.step.windows[0].size_mm == (2., 3., 12.)
    assert panel.step.revision == revision + 1
    assert panel._draft is panel._preview_key is None
    panel.export_btn.setEnabled.assert_called_with(False)


@pytest.mark.parametrize("method", ["_suggestion_key", "_export_key"])
def test_bundle_change_before_refresh_cannot_reuse_either_key(monkeypatch, method):
    monkeypatch.syspath_prepend(str(ROOT / "slicer" / "ImplantVN"))
    from ImplantVNLib.ui import guide_export_panel

    monkeypatch.setattr(guide_export_panel, "id", lambda _: 42, raising=False)
    panel = _bare_s7_panel()
    key = getattr(panel, method)
    original = key()
    assert original == key()
    # Same logical case and same NumPy buffers, but a newly loaded bundle.
    panel.session.demo_bundle = copy(panel.session.demo_bundle)
    reloaded = key()
    assert reloaded != original and reloaded == key()
    panel.session.demo_bundle.case_id = "another-case"
    assert key() != reloaded


@pytest.mark.parametrize("extra", [{}, {"hugging_parameters": None}, {"hugging_parameters": {}},
                                   {"hugging_parameters": {"reach_mm": .205}},
                                   {"hugging_parameters": {"reach_mm": .205, "target_gap_mm": None}}])
def test_missing_hugging_parameters_are_visible_without_fabricating_values(monkeypatch, extra):
    monkeypatch.syspath_prepend(str(ROOT / "slicer" / "ImplantVN"))
    from ImplantVNLib.ui.guide_export_panel import GuideExportPanel

    hug = dict(converged=False, iterations=3, exit_reason="limit", initial_rms_gap_mm=.3, rms_gap_mm=.2)
    metadata = {"guide_curve": {"source": "gingival", "site_fdi": 46}, "hugging": hug}
    text = " ".join(GuideExportPanel._option_lines({**metadata, **extra}))
    assert "FDI 46" in text and "Thiếu thông số" in text and "Làm khít" in text
    assert "hội tụ" not in text and " mm" not in text
    assert GuideExportPanel._option_lines({"hugging": False}) == []
    metadata["hugging_parameters"] = dict(reach_mm=.205, target_gap_mm=.2)
    valid = " ".join(GuideExportPanel._option_lines(metadata))
    assert "RMS" in valid and "chưa hội tụ" in valid and "0.205 mm" in valid
    assert "Thiếu kết quả đo" in GuideExportPanel._option_lines({**metadata, "hugging": True})[-1]


def test_rescore_preserves_history_and_requires_evidence_for_each_promotion():
    rows = baseline._load_csv(CSV)
    prev = baseline._load_csv(baseline.CSV_14_PATH)
    assert len(rows) == len(prev) == len({r["feature_id"] for r in rows}) == 35
    changes = {}
    for old, row in zip(prev, rows):
        for col in ("feature_id", "module", "feature_name", "old_level_10_12", "old_level_12_12"):
            assert row[col] == old[col]
        before, after = row["old_level_14_12"], row["new_level_15_12"]
        assert old["new_level_14_12"] == before
        assert after == row["maturity_level"]
        if before != after:
            changes[row["feature_id"]] = before, after
        assert all(value and value != "—" for value in row.values())
        flags = [row[k].split(" — ")[0] for k in ("wired_in_pipeline", "has_slicer_ui", "tested_on_real_data")]
        assert (flags[0] == "Có") == (after >= "L4")
        assert (flags[1] == "Có") == (after >= "L5")
        assert (flags == ["Có"] * 3) == (after == "L6")
    assert changes == {
        "BSP-M3-02": ("L0", "L4"), "BSP-M4-03": ("L0", "L4"),
        "BSP-M5-01": ("L4", "L5"), "BSP-M6-02": ("L4", "L6"),
        "BSP-M6-03": ("L4", "L6"), "BSP-M6-04": ("L3", "L6"),
        "BSP-M7-05": ("L3", "L6"),
    }
    by_id = {r["feature_id"]: r for r in rows}
    for fid, wps in {
        "M1-01": (15, 18, 19), "M2-01": (15, 18, 19), "M3-02": (17, 22), "M4-03": (17, 23),
        "M5-01": (16,), "M6-02": (14, 19), "M6-03": (20,), "M6-04": (14, 19),
        "M6-05": (21, 24), "M7-05": (21, 24),
    }.items():
        row = by_id["BSP-" + fid]
        assert baseline.SYMBOL_REF_RE.search(row["wired_in_pipeline"])
        for wp in wps:
            assert f"V2-{wp}_DONE.md" in row["evidence_docs"]
            assert f"AUDIT_V2{wp}.md" in row["evidence_docs"]
    drill = by_id["BSP-M6-05"]
    assert drill["maturity_level"] == "L3" and "drill_stop" in drill["wired_in_pipeline"]
    assert "slicer_window_check.py" in by_id["BSP-M6-03"]["ivn_commits_and_tests"]
    assert "BLOCKED" in by_id["BSP-M7-05"]["tested_on_real_data"]


def test_report_matches_csv_and_links_resolve():
    report = REPORT.read_text(encoding="utf-8")
    rows = baseline._load_csv(CSV)
    levels = Counter(r["maturity_level"] for r in rows)
    assert [levels[f"L{i}"] for i in range(8)] == [0, 0, 0, 1, 14, 8, 12, 0]
    for i in range(8):
        label = f"L{i}+" if i < 7 else "L7"
        line, = [line for line in report.splitlines() if line.startswith(f"| {label} |")]
        for col, field in [(-3, "old_level_14_12"), (-2, "new_level_15_12")]:
            n = sum(row[field] >= f"L{i}" for row in rows)
            expected = f"{n}/35 ({100 * n / 35:.1f}%)".replace(".", ",")
            assert line.split("|")[col].strip() == expected
    assert CSV.name in report and SNAPSHOT in report and TREE in report
    for target in baseline.MD_LINK_RE.findall(report):
        assert (AUDIT / target).resolve().is_file(), target
    for marker in ("35/35", "60/60", "real_lower", "real_upper", "Windows", "lâm sàng",
                   "nnU-Net", "hiệu chuẩn", "R31-01", "R31-02", "R31-03", "ESTIMATED"):
        assert marker in report
    for wp in range(14, 25):
        assert f"V2-{wp}" in report
    for measurement in ("2,010636", "1,500458", "2,604453", "2,602917"):
        assert measurement in report
        assert any(measurement in str(row) for row in rows)


def _defined_symbols(source, path):
    tree = ast.parse(source, filename=path)
    defs = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
    names = {node.name for node in ast.walk(tree) if isinstance(node, defs)}
    for cls in (node for node in ast.walk(tree) if isinstance(node, ast.ClassDef)):
        names.update(f"{cls.name}.{method.name}" for method in cls.body if isinstance(method, defs))
    return names


def test_main_snapshot_paths_ast_and_commit_ancestry():
    # Same path/symbol definitions as the independent 14 December audit.
    tracker = baseline._load_tracker()
    backlog = tracker["exhaust_gap_backlog"]
    group = [g for g in backlog["gaps"] if g["group"] == "A"]
    assert len(group) == len({g["id"] for g in group}) == 60
    assert all(g["independent_review"] == "pass" for g in group)
    rows = baseline._load_csv(CSV)
    csv_text = "\n".join(value for row in rows for value in row.values())
    datasets = {
        "Tracker": (
            set(baseline.INTERNAL_PATH_RE.findall(json.dumps(tracker, ensure_ascii=False))),
            {ref for g in group for ref in baseline.SYMBOL_REF_RE.findall(g["implementation"])},
            {g["audit_commit"] for g in group} | {backlog["implementation_snapshot"]["commit"]},
        ),
        "CSV": (
            set(baseline.INTERNAL_PATH_RE.findall(csv_text)),
            set(baseline.SYMBOL_REF_RE.findall(csv_text)),
            {token for r in rows for token in re.split(r"[,;\s]+", r["ivn_commits_and_tests"])
             if re.fullmatch("[0-9a-f]{7,40}", token)},
        ),
    }
    has_snapshot = baseline._git("cat-file", "-e", SNAPSHOT).returncode == 0
    if has_snapshot:
        assert baseline._git("rev-parse", SNAPSHOT + "^{tree}").stdout.strip() == TREE
        tracked = set(baseline._git("ls-tree", "-r", "--name-only", SNAPSHOT).stdout.splitlines())
        history = baseline._git("rev-list", SNAPSHOT).stdout.splitlines()
    report = REPORT.read_text(encoding="utf-8")
    symbols = {}
    for label, (paths, refs, commits) in datasets.items():
        assert all((ROOT / path).is_file() for path in paths)
        if has_snapshot:
            assert not paths - tracked
            for sha in commits:
                assert sum(full.startswith(sha) for full in history) == 1, sha
        for path, name in sorted(refs):
            assert path in paths
            if path not in symbols:
                source = (baseline._git("show", f"{SNAPSHOT}:{path}").stdout if has_snapshot
                          else (ROOT / path).read_text(encoding="utf-8"))
                symbols[path] = _defined_symbols(source, path)
            assert name in symbols[path], (path, name)
        line = f"{label} | {len(paths)} | {len(refs)} | {len(commits)}"
        print(line)
        assert f"| {line} |" in report
