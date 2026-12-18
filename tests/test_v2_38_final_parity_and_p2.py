"""Check the frozen V2-38 evidence and exercise the three P2 regressions."""
from __future__ import annotations

import json
import re
from collections import Counter
from functools import lru_cache
from types import SimpleNamespace

import pytest

from tests import test_audit_v217 as audit
from tests.test_audit_v219 import _make_package
from tests.test_v2_25_parity_and_p2_polish import CSV as PREVIOUS, _defined_symbols

ROOT = audit.REPO_ROOT
CSV = PREVIOUS.with_name("IMPLANTVN_PARITY_MATRIX_2026-12-15_FINAL.csv")
REPORT = CSV.with_name("FEATURE_PARITY_UPDATE_2026-12-15_FINAL.md")
SNAPSHOT = "f5d94ef062ea8a622f783f27cc15c6ca98782fb6"
TREE = "204c412ada47cee64a3a280f6481b6eb499a2443"
WORK = {
    26: ("9bdf484", "M1-01"),
    27: ("e6d805a", "M4-03 M4-04"),
    28: ("db13ad6", "M5-02 M5-03 M7-05"),
    29: ("3da2939", "M6-05 M9-01"),
    30: ("5fbd5eb", "M3-02"),
    31: ("a24cb1d", "M1-01 M1-02"),
    32: ("74d0aef", "M2-03"),
    33: ("7287d87", "M6-01 M6-05"),
    34: ("aac7f11", "M3-05 M5-05"),
    35: ("0615e29", "M3-04"),
    36: ("f4b164b", "M4-02 M4-05"),
    37: ("6297fc9", "M7-01 M7-05 M8-02"),
}


def _git(*args):
    result = audit._git(*args)
    assert result.returncode == 0, result.stderr
    return result.stdout


@lru_cache(maxsize=None)
def _source(path):
    return _git("show", f"{SNAPSHOT}:{path}")


def test_final_scores_preserve_the_previous_snapshots_and_link_the_work():
    old = audit._load_csv(PREVIOUS)
    rows = audit._load_csv(CSV)
    by_id = {r["feature_id"]: r for r in rows}
    assert len(old) == len(rows) == len(by_id) == 35
    changes = {}
    for before, row in zip(old, rows):
        assert all(value and value != "—" for value in row.values())
        for field in ("feature_id", "feature_name", "module", "old_level_10_12", "old_level_12_12", "old_level_14_12"):
            assert row[field] == before[field]
        assert row["old_level_15_12"] == before["new_level_15_12"]
        level = row["maturity_level"]
        assert level == row["new_level_15_12_final"]
        if level != row["old_level_15_12"]:
            changes[row["feature_id"]] = level
        assert audit.SYMBOL_REF_RE.search(row["wired_in_pipeline"])
        for field, minimum in (("wired_in_pipeline", "L4"), ("has_slicer_ui", "L5"), ("tested_on_real_data", "L6")):
            assert row[field].startswith("Có — ") == (level >= minimum)
    assert changes == {
        **{"BSP-" + fid: "L6" for fid in
           "M1-02 M2-03 M3-02 M3-04 M4-02 M4-03 M4-04 M6-01 M6-05 M7-01 M8-02".split()},
        **{"BSP-" + fid: "L5" for fid in ("M3-05", "M4-05", "M5-05")},
    }
    for number, (sha, ids) in WORK.items():
        suffix = "R" if number == 27 else ""
        review = f"docs/audit/AUDIT_V2{number}{suffix}.md"
        assert _source(review).startswith("VERDICT: PASS")
        assert sha in _source(review)
        changed = set(_git("show", "--name-only", "--format=", sha).splitlines())
        for fid in ids.split():
            row = by_id["BSP-" + fid]
            assert sha in row["ivn_commits_and_tests"]
            assert changed.intersection(row["ivn_files"].split("; "))
            assert review in row["evidence_docs"]
            assert f"V2-{number}_DONE.md" in row["evidence_docs"]
    assert "UNKNOWN" in by_id["BSP-M3-05"]["tested_on_real_data"]
    assert "BLOCKED" in by_id["BSP-M5-05"]["tested_on_real_data"]
    assert "SHOT" in by_id["BSP-M4-05"]["tested_on_real_data"]
    assert "drill_stop" in by_id["BSP-M6-05"]["remaining_gaps"]


def test_final_report_counts_evidence_and_limits():
    rows = audit._load_csv(CSV)
    report = REPORT.read_text(encoding="utf-8")
    assert Counter(r["maturity_level"] for r in rows) == {"L4": 2, "L5": 10, "L6": 23}
    for i in range(8):
        label = f"L{i}+" if i < 7 else "L7"
        line, = [line for line in report.splitlines() if line.startswith(f"| {label} |")]
        for col, field in enumerate(("old_level_12_12", "old_level_14_12", "old_level_15_12", "maturity_level"), 2):
            n = sum(row[field] >= f"L{i}" for row in rows)
            assert line.split("|")[col].strip() == f"{n}/35 ({100*n/35:.1f}%)".replace(".", ",")
    for target in audit.MD_LINK_RE.findall(report):
        assert (REPORT.parent / target).is_file(), target
    for marker in (CSV.name, SNAPSHOT, TREE, "real_lower", "real_upper", "Windows", "nnU-Net",
                   "lâm sàng", "ESTIMATED", "60/60", "R31-01", "R31-02", "R31-03"):
        assert marker in report
    for number, (_, ids) in WORK.items():
        assert f"V2-{number}" in report
        for fid in ids.split():
            assert "BSP-" + fid in report
    for value in ("0,451601", "0,397134", "0,049571", "0,093154", "0,024306%", "0,277407%", "1,358"):
        assert value in report and any(value in row["tested_on_real_data"] for row in rows)


def test_all_paths_symbols_and_commits_at_f5d94ef():
    assert _git("rev-parse", SNAPSHOT + "^{tree}").strip() == TREE
    tracked = set(_git("ls-tree", "-r", "--name-only", SNAPSHOT).splitlines())
    history = _git("rev-list", SNAPSHOT).splitlines()
    tracker = _source(audit.TRACKER_PATH.relative_to(ROOT).as_posix())
    backlog = json.loads(tracker)["exhaust_gap_backlog"]
    group = [g for g in backlog["gaps"] if g["group"] == "A"]
    assert len(group) == 60 and all(g["independent_review"] == "pass" for g in group)
    snap = backlog["implementation_snapshot"]
    assert _git("rev-parse", snap["commit"] + "^{tree}").strip() == snap["tree"]
    tracker_shas = {g["audit_commit"] for g in group}
    tracker_shas.update((snap["commit"], backlog["main_commit"], backlog["r25_snapshot"]["ivn_base"]))
    # R-25 records line ranges in addition to named symbols. Its OSS paths
    # omit the opensource/ prefix used elsewhere in the tracker.
    oss_root = audit._opensource_root()
    oss_paths = set(re.findall(r"opensource/([\w./-]+\.\w+)", tracker))
    for gap in backlog["r25_snapshot"]["gaps"]:
        for path, lines in re.findall(r"(ivn/[\w./-]+\.py):([\d,-]+)", gap["ivn"]):
            assert max(map(int, re.findall(r"\d+", lines))) <= len(_source(path).splitlines())
        oss_paths.update(ref.split(":")[0] for ref in gap["oss"])
    assert len(oss_paths) == 49
    if oss_root is not None:
        for path in oss_paths:
            assert (oss_root / path).is_file(), path
    rows = audit._load_csv(CSV)
    csv_shas = set()
    for row in rows:
        for field in ("ivn_files", "evidence_docs", "ivn_commits_and_tests"):
            for token in re.split(r"[,;]\s*", row[field]):
                if field == "ivn_commits_and_tests" and re.fullmatch("[0-9a-f]{7,40}", token):
                    csv_shas.add(token)
                else:
                    assert token in tracked, token
    report = REPORT.read_text(encoding="utf-8")
    symbols = {}
    for label, text, commits in (("Tracker", tracker, tracker_shas),
                                 ("CSV", CSV.read_text(encoding="utf-8"), csv_shas)):
        paths = set(audit.INTERNAL_PATH_RE.findall(text))
        assert not paths - tracked
        refs = set()
        for path, name in audit.SYMBOL_REF_RE.findall(text):
            if name.isdecimal():  # R-25 has file:line references, including external OSS.
                if path in paths:
                    assert 1 <= int(name) <= len(_source(path).splitlines())
                continue
            assert path in paths
            if path not in symbols:
                symbols[path] = _defined_symbols(_source(path), path)
            assert name in symbols[path], (path, name)
            refs.add((path, name))
        for sha in commits:
            assert sum(full.startswith(sha) for full in history) == 1, sha
        counts = f"| {label} | {len(paths)} | {len(refs)} | {len(commits)} |"
        print(counts)
        assert counts in report


@pytest.fixture
def slicer_path(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "slicer" / "ImplantVN"))


@pytest.mark.parametrize("result", [None, False, "absent"])
def test_package_rejects_orphan_hugging_parameters(slicer_path, tmp_path, result):
    from ImplantVNLib.logic.chairside_export import validate_package

    md, check = _make_package(tmp_path)
    if result == "absent":
        del md["hugging"]
    else:
        md["hugging"] = result
    for params in (md["hugging_parameters"], {"reach_mm": 0.205}, [], False, ""):
        md["hugging_parameters"] = params
        with pytest.raises(ValueError, match="làm khít"):
            check(hugging=False)
        with pytest.raises(ValueError, match="làm khít"):
            validate_package(tmp_path, tmp_path / "draft.pdf", 0.23)
    for params in ({}, None):
        md["hugging_parameters"] = params
        check(hugging=False)
    del md["hugging_parameters"]
    check(hugging=False)


def test_windows_override_strips_quotes_before_lookup_and_keeps_precedence():
    lines = (ROOT / "scripts" / "Launch_ImplantVN.bat").read_text(encoding="utf-8").splitlines()
    assert "setlocal EnableExtensions DisableDelayedExpansion" in lines
    for var in ("IMPLANTVN_SLICER_EXE", "SLICER_EXE"):
        strip = lines.index(f'if defined {var} set "{var}=%{var}:"=%"')
        lookup = next(i for i, line in enumerate(lines) if f'if exist "%{var}%"' in line)
        assert strip < lookup
        assert lines[lookup].endswith(f'set "EXE=%{var}%"')
        if var == "IMPLANTVN_SLICER_EXE":
            primary = lookup
        else:
            assert primary < lookup and lines[lookup].startswith("if not defined EXE ")
    assert lines[lines.index(":launch") + 1].startswith('"%EXE%" ')


class _Timer:
    def __init__(self):
        self.timeout = SimpleNamespace(connect=lambda cb: setattr(self, "queued", cb))

    def setSingleShot(self, single):
        assert single

    def start(self, delay):
        self.delay = delay

    def stop(self):
        self.delay = None  # Leave already queued callbacks deliverable.


def test_lazy_editor_direct_undo_before_first_widget_signal(slicer_path, monkeypatch):
    from ImplantVNLib.logic import implant_edit
    from ImplantVNLib.logic.shell_logic import ShellSession
    from ImplantVNLib.ui.session_adapter import ShellSessionAdapter, _SessionDebounce

    initial = implant_edit.EditPose((1., 2., 3.), (0., 0., 1.), 4., 10.)
    # V2-161 R2 (9e4780bb): demo ("Trải nghiệm") mode may never mutate ReviewGraph through implant edits, so the
    # debounce/version contract is exercised in audit mode with Step 7 treated as unlocked (gate stays intact).
    session = ShellSession(workflow_mode="audit")
    session.load_demo_bundle(SimpleNamespace(selected_implant=initial, pathway="mandible", site_fdi=46,
                                            case_id="synthetic", data_kind="SYNTHETIC_PHANTOM"))
    monkeypatch.setattr(session, "step_available", lambda _idx: True)
    monkeypatch.setattr(implant_edit, "evaluate_pose", lambda *_: SimpleNamespace(verdict="UNKNOWN"))
    adapter = ShellSessionAdapter(session, editor_provider=lambda: session.plan_edit,
                                  window_step_provider=lambda: None, actor_provider=lambda: "tester",
                                  refresh=lambda: None, status=pytest.fail)
    adapter.bind_case()
    assert session.plan_edit is None

    def build():
        return implant_edit.PlacementEditor(None, session.gate, initial, actor_provider=lambda: "tester",
                                            step_available=session.step_available, timer_factory=_Timer,
                                            on_commit=adapter.on_implant_commit)

    editor = session.plan_edit = build()
    assert editor is session.plan_edit
    guard = editor._debounce
    assert isinstance(guard, _SessionDebounce)
    session.plan_edit = editor
    assert editor._debounce is guard
    editor.set_platform((2., 2., 3.))
    stale = guard.active._timer.queued
    assert editor.undo() and editor.current_pose == initial
    version = session.gate.graph.a["implant_candidates"].version
    editor.set_platform((3., 2., 3.))
    latest = guard.active._timer.queued
    stale()
    assert editor.pending and not adapter.panel._stack.can_undo
    assert session.gate.graph.a["implant_candidates"].version == version
    latest()
    latest()
    assert not editor.pending and adapter.panel._stack.can_undo
    assert session.gate.graph.a["implant_candidates"].version == version + 1
    session.drop_plan_edit()
    assert session.plan_edit is None
    session.plan_edit = build()
    assert isinstance(session.plan_edit._debounce, _SessionDebounce)
    assert session.plan_edit._debounce is not guard


def test_plan_edit_without_adapter_or_timer_keeps_original_debouncer(slicer_path):
    from ImplantVNLib.logic.implant_edit import Debouncer
    from ImplantVNLib.logic.shell_logic import ShellSession
    from ImplantVNLib.ui.session_adapter import ShellSessionAdapter, _SessionDebounce

    session = ShellSession()
    original = Debouncer(lambda: None, timer_factory=_Timer)
    session.plan_edit = SimpleNamespace(_debounce=original)
    assert session.plan_edit._debounce is original
    ShellSessionAdapter(session, editor_provider=lambda: session.plan_edit, window_step_provider=lambda: None,
                        actor_provider=lambda: "tester", refresh=lambda: None, status=pytest.fail)
    assert isinstance(session.plan_edit._debounce, _SessionDebounce)
    synchronous = Debouncer(lambda: None)
    session.plan_edit = SimpleNamespace(_debounce=synchronous)
    assert session.plan_edit._debounce is synchronous
