"""Independent cross-audit verification for V2-17 tracker and parity matrix (no fake data)."""
from __future__ import annotations

import ast
import csv
import json
import re
import subprocess
from collections import Counter
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
TRACKER_PATH = REPO_ROOT / "docs" / "research" / "BSR_OSS_EXHAUSTION_TRACKER.json"
CSV_14_PATH = REPO_ROOT / "docs" / "audit" / "IMPLANTVN_PARITY_MATRIX_2026-12-14.csv"
CSV_12_PATH = REPO_ROOT / "docs" / "audit" / "IMPLANTVN_PARITY_MATRIX_2026-12-12.csv"
REPORT_14_PATH = REPO_ROOT / "docs" / "audit" / "FEATURE_PARITY_UPDATE_2026-12-14.md"
BACKLOG_PATH = REPO_ROOT / "docs" / "PARITY_BACKLOG.md"

BASELINE_COMMIT = "031033d4bd46d351472e4e4dfbad646cb551f97d"
BASELINE_TREE = "c83a75361a0e72b8e3b81a833fd476a21cd361ef"

INTERNAL_PATH_RE = re.compile(
    r"(?<![A-Za-z0-9_./-])((?:ivn|slicer|tests|scripts|docs|outputs|config)/[A-Za-z0-9_./-]+\.[A-Za-z0-9]+)"
)
SYMBOL_REF_RE = re.compile(r"([A-Za-z0-9_./-]+\.py):([A-Za-z0-9_.]+)")
MD_LINK_RE = re.compile(r"\[[^\]]+\]\(([^)#]+)(?:#[^)]+)?\)")


def _git(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-C", str(REPO_ROOT), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )


def _has_baseline_commit() -> bool:
    proc = _git("cat-file", "-t", BASELINE_COMMIT)
    return proc.returncode == 0 and proc.stdout.strip() == "commit"


def _ast_has_symbol(file_path: Path, symbol: str) -> bool:
    tree = ast.parse(file_path.read_text(encoding="utf-8"), filename=str(file_path))
    parts = symbol.split(".")
    if len(parts) == 1:
        target = parts[0]
        return any(
            isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.name == target
            for node in ast.walk(tree)
        )
    if len(parts) == 2:
        cls_name, method_name = parts
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef) and node.name == cls_name:
                if any(
                    isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)) and sub.name == method_name
                    for sub in node.body
                ):
                    return True
        return False
    return False


def _load_tracker() -> dict:
    return json.loads(TRACKER_PATH.read_text(encoding="utf-8"))


def _load_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _opensource_root() -> Path | None:
    for candidate in (REPO_ROOT.parent / "opensource", REPO_ROOT.parents[1] / "opensource"):
        if candidate.is_dir():
            return candidate
    return None


def test_v217_branch_scope_has_only_five_doc_and_tracker_files() -> None:
    if not _has_baseline_commit():
        pytest.skip("Baseline commit 031033d not present in this checkout")
    ref_check = _git("rev-parse", "--verify", "team/V2-17")
    if ref_check.returncode != 0:
        pytest.skip("team/V2-17 ref not present in this checkout")

    diff = _git("diff", "--name-only", f"{BASELINE_COMMIT}..team/V2-17")
    assert diff.returncode == 0, diff.stderr
    changed = sorted(ln.strip() for ln in diff.stdout.splitlines() if ln.strip())
    expected = [
        "docs/PARITY_BACKLOG.md",
        "docs/audit/FEATURE_PARITY_UPDATE_2026-12-14.md",
        "docs/audit/IMPLANTVN_PARITY_MATRIX_2026-12-14.csv",
        "docs/research/BSR_OSS_EXHAUSTION_TRACKER.json",
        "outputs/agent_mailbox/to_claude/V2-17_DONE.md",
    ]
    assert changed == expected
    assert not any(p.startswith(("ivn/", "slicer/", "config/", "scripts/")) for p in changed)


def test_tracker_group_a_60_items_complete_and_group_b_and_open_statuses_preserved() -> None:
    tracker = _load_tracker()
    backlog = tracker["exhaust_gap_backlog"]
    gaps = backlog["gaps"]
    assert len(gaps) == 101

    snap = backlog["implementation_snapshot"]
    assert snap == {
        "commit": BASELINE_COMMIT,
        "tree": BASELINE_TREE,
        "group": "A",
        "work_packages": 13,
        "independent_review_pass": 60,
    }

    a_gaps = [g for g in gaps if g.get("group") == "A"]
    b_gaps = [g for g in gaps if g.get("group") == "B"]
    assert len(a_gaps) == 60
    assert len(b_gaps) == 41

    wp_set = set()
    for g in a_gaps:
        gid = g["id"]
        assert g.get("implementation"), f"{gid} missing implementation"
        assert g.get("evidence_doc"), f"{gid} missing evidence_doc"
        assert g.get("tests"), f"{gid} missing tests"
        assert g.get("independent_review") == "pass", f"{gid} independent_review != pass"
        review_doc = g.get("independent_review_doc")
        assert review_doc, f"{gid} missing independent_review_doc"
        review_path = REPO_ROOT / review_doc
        assert review_path.is_file(), f"Missing review doc {review_doc}"
        review_text = review_path.read_text(encoding="utf-8")
        assert "VERDICT: PASS" in review_text, f"{review_doc} missing VERDICT: PASS"
        assert g.get("audit_commit"), f"{gid} missing audit_commit"
        assert g.get("audit_tests"), f"{gid} missing audit_tests"
        wp_set.add(g["wp"])

    assert wp_set == {f"V2-{i:02d}" for i in range(1, 14)}

    by_id = {g["id"]: g for g in gaps}
    assert by_id["R31-01"].get("source_status") == "OPEN"
    assert by_id["R31-02"].get("source_status") == "OPEN"
    assert by_id["R31-03"].get("source_status") == "OPEN"
    assert Counter(g.get("source_status") for g in gaps) == Counter({None: 93, "REVIEW": 5, "OPEN": 3})
    assert Counter(g.get("priority") for g in gaps) == Counter({None: 41, "P1": 23, "P0": 19, "P2": 18})
    assert Counter(it.get("status") for it in tracker["items"]) == Counter(
        {"DECODED_L3": 14, "PORTED_OR_REJECTED": 3}
    )

    by_src = Counter((g["source_wp"], g["group"]) for g in gaps)
    assert len(backlog["sources"]) == 20
    for src in backlog["sources"]:
        wp = src["wp"]
        assert by_src[(wp, "A")] == src["A"], f"Source {wp} A mismatch"
        assert by_src[(wp, "B")] == src["B"], f"Source {wp} B mismatch"
        assert (REPO_ROOT / src["path"]).is_file(), f"Missing source path {src['path']}"

    if _has_baseline_commit():
        old_raw = _git("show", f"{BASELINE_COMMIT}:docs/research/BSR_OSS_EXHAUSTION_TRACKER.json")
        assert old_raw.returncode == 0
        old_tracker = json.loads(old_raw.stdout)
        old_by_id = {g["id"]: g for g in old_tracker["exhaust_gap_backlog"]["gaps"]}
        assert list(old_by_id) == list(by_id)

        for gid, ng in by_id.items():
            og = old_by_id[gid]
            if ng.get("group") == "B":
                assert ng == og, f"Group B item {gid} was modified"
            for field in ("id", "source_wp", "source_status", "bsr", "group", "wp", "priority", "ivn", "oss", "action"):
                assert ng.get(field) == og.get(field), f"Immutable field {field} changed on {gid}"

        for oi, ni in zip(old_tracker["items"], tracker["items"]):
            for field in ("id", "source", "status"):
                assert oi[field] == ni[field], f"Tracker item {oi['id']} {field} changed"


def test_tracker_all_paths_ast_symbols_and_commits_exist() -> None:
    tracker = _load_tracker()
    gaps = tracker["exhaust_gap_backlog"]["gaps"]

    all_paths: set[str] = set()

    def collect_paths(obj: object) -> None:
        if isinstance(obj, dict):
            for val in obj.values():
                collect_paths(val)
        elif isinstance(obj, list):
            for val in obj:
                collect_paths(val)
        elif isinstance(obj, str):
            all_paths.update(INTERNAL_PATH_RE.findall(obj))

    collect_paths(tracker)
    assert len(all_paths) == 145
    has_baseline = _has_baseline_commit()
    for rel in sorted(all_paths):
        assert (REPO_ROOT / rel).exists(), f"Missing repo path in tracker: {rel}"
        if has_baseline:
            res = _git("cat-file", "-e", f"{BASELINE_COMMIT}:{rel}")
            assert res.returncode == 0, f"Tracker path {rel} missing at {BASELINE_COMMIT}"

    sym_pairs: set[tuple[str, str]] = set()
    commits: set[str] = {tracker["exhaust_gap_backlog"]["implementation_snapshot"]["commit"]}
    for g in gaps:
        if g.get("group") != "A":
            continue
        impl = g.get("implementation", "")
        for m in SYMBOL_REF_RE.finditer(impl):
            sym_pairs.add((m.group(1), m.group(2)))
        if g.get("audit_commit"):
            commits.add(g["audit_commit"])

    assert len(sym_pairs) == 131
    for rel, sym in sorted(sym_pairs):
        fp = REPO_ROOT / rel
        assert fp.is_file(), f"Missing file {rel} for symbol {sym}"
        assert _ast_has_symbol(fp, sym), f"AST symbol {sym} not found in {rel}"

    if has_baseline:
        for commit_hash in sorted(commits):
            cat = _git("cat-file", "-t", commit_hash)
            assert cat.returncode == 0 and cat.stdout.strip() == "commit", f"Invalid commit {commit_hash}"
            anc = _git("merge-base", "--is-ancestor", commit_hash, BASELINE_COMMIT)
            assert anc.returncode == 0, f"Commit {commit_hash} is not in {BASELINE_COMMIT} history"

    oss_root = _opensource_root()
    if oss_root is not None:
        oss_paths: set[str] = set()
        for g in gaps:
            for op in g.get("oss", []) or []:
                if op.startswith("opensource/"):
                    oss_paths.add(op.removeprefix("opensource/"))
        for it in tracker["items"]:
            for tgt in it.get("targets", []) or []:
                if tgt.startswith("opensource/"):
                    oss_paths.add(tgt.removeprefix("opensource/"))
        for rel_oss in sorted(oss_paths):
            assert (oss_root / rel_oss).exists(), f"Missing OSS target opensource/{rel_oss}"


def test_parity_matrix_counts_levels_and_report_consistency() -> None:
    rows14 = _load_csv(CSV_14_PATH)
    rows12 = _load_csv(CSV_12_PATH)
    assert len(rows14) == 35
    assert len(rows12) == 35

    map12 = {r["feature_id"]: r for r in rows12}
    map14 = {r["feature_id"]: r for r in rows14}
    assert set(map14) == set(map12)

    changed: list[tuple[str, str, str]] = []
    for fid, r14 in map14.items():
        r12 = map12[fid]
        assert r14["old_level_10_12"] == r12["old_level_10_12"]
        assert r14["old_level_12_12"] == r12["new_level_12_12"]
        assert r14["maturity_level"] == r14["new_level_14_12"]
        if r14["new_level_14_12"] != r14["old_level_12_12"]:
            changed.append((fid, r14["old_level_12_12"], r14["new_level_14_12"]))

    assert sorted(changed) == [
        ("BSP-M2-02", "L4", "L6"),
        ("BSP-M2-04", "L4", "L6"),
        ("BSP-M4-01", "L4", "L6"),
        ("BSP-M5-03", "L4", "L5"),
        ("BSP-M7-02", "L4", "L5"),
        ("BSP-M7-03", "L4", "L5"),
        ("BSP-M7-04", "L5", "L6"),
    ]
    assert map14["BSP-M6-03"]["new_level_14_12"] == "L4"

    exact_counts = Counter(r["new_level_14_12"] for r in rows14)
    assert [exact_counts.get(f"L{k}", 0) for k in range(8)] == [2, 0, 0, 3, 15, 7, 8, 0]

    cum_counts = [
        sum(1 for r in rows14 if int(r["new_level_14_12"][1:]) >= k)
        for k in range(8)
    ]
    assert cum_counts == [35, 33, 33, 33, 30, 15, 8, 0]

    real_counts = Counter(r["tested_on_real_data"].split(" — ")[0].strip() for r in rows14)
    assert real_counts == Counter({"Có": 10, "Một phần": 19, "Không": 6})

    for md_path in (REPORT_14_PATH, BACKLOG_PATH):
        text = md_path.read_text(encoding="utf-8")
        for k, expected_cnt in enumerate(cum_counts):
            label = f"L{k}+" if k < 7 else "L7"
            pattern = re.compile(rf"^\|\s*{re.escape(label)}\s*\|.*\|\s*{expected_cnt}/35\s*\(", re.MULTILINE)
            assert pattern.search(text), f"{md_path.name} missing {label} -> {expected_cnt}/35"
        for target in MD_LINK_RE.findall(text):
            if target.startswith(("http://", "https://")):
                continue
            assert (md_path.parent / target).resolve().exists(), f"Broken link {target} in {md_path.name}"


def test_parity_matrix_all_paths_ast_symbols_and_commits_exist() -> None:
    rows14 = _load_csv(CSV_14_PATH)
    all_paths: set[str] = set()
    sym_pairs: set[tuple[str, str]] = set()
    commits: set[str] = set()

    for r in rows14:
        for val in r.values():
            all_paths.update(INTERNAL_PATH_RE.findall(val))
        for col in ("ivn_files", "ivn_commits_and_tests", "wired_in_pipeline", "evidence_docs"):
            for m in SYMBOL_REF_RE.finditer(r[col]):
                sym_pairs.add((m.group(1), m.group(2)))
        for tok in re.split(r"[,;\s]+", r["ivn_commits_and_tests"]):
            if re.fullmatch(r"[0-9a-f]{7,40}", tok):
                commits.add(tok)

    assert len(all_paths) == 228
    assert len(sym_pairs) == 66
    assert len(commits) == 71

    has_baseline = _has_baseline_commit()
    for rel in sorted(all_paths):
        assert (REPO_ROOT / rel).exists(), f"Missing repo path in CSV: {rel}"
        if has_baseline:
            res = _git("cat-file", "-e", f"{BASELINE_COMMIT}:{rel}")
            assert res.returncode == 0, f"CSV path {rel} missing at {BASELINE_COMMIT}"

    for rel, sym in sorted(sym_pairs):
        fp = REPO_ROOT / rel
        assert fp.is_file(), f"Missing CSV file {rel} for AST symbol {sym}"
        assert _ast_has_symbol(fp, sym), f"CSV AST symbol {sym} not found in {rel}"

    if has_baseline:
        for commit_hash in sorted(commits):
            cat = _git("cat-file", "-t", commit_hash)
            assert cat.returncode == 0 and cat.stdout.strip() == "commit", f"Invalid CSV commit {commit_hash}"
            anc = _git("merge-base", "--is-ancestor", commit_hash, BASELINE_COMMIT)
            assert anc.returncode == 0, f"CSV commit {commit_hash} is not in {BASELINE_COMMIT} history"


def test_parity_matrix_anti_inflation_and_spot_check_upgraded_and_held_items() -> None:
    rows14 = _load_csv(CSV_14_PATH)
    by_id = {r["feature_id"]: r for r in rows14}

    for fid, r in by_id.items():
        wired = r["wired_in_pipeline"].split(" — ")[0].strip()
        ui = r["has_slicer_ui"].split(" — ")[0].strip()
        real = r["tested_on_real_data"].split(" — ")[0].strip()
        lvl = r["new_level_14_12"]

        if lvl == "L0":
            assert (wired, ui, real) == ("Không", "Không", "Không"), fid
        elif lvl == "L3":
            assert wired == "Một phần", fid
        elif lvl == "L4":
            assert wired == "Có" and ui == "Một phần", fid
        elif lvl == "L5":
            assert wired == "Có" and ui == "Có" and real != "Có", fid
        elif lvl == "L6":
            assert (wired, ui, real) == ("Có", "Có", "Có"), fid
        else:
            pytest.fail(f"Unexpected level {lvl} on {fid}")

    l5_script = (REPO_ROOT / "scripts" / "slicer_l5_widgets_check.py").read_text(encoding="utf-8")
    assert "M4-01" in l5_script and "reg._auto_btn" in l5_script
    assert "M2-02" in l5_script and "panel.follow" in l5_script
    assert "M2-04" in l5_script and "5.000 mm" in l5_script and "11 depths" in l5_script
    assert "M7-02/M7-03 IOS" in l5_script and "SYNTHETIC prep" in l5_script
    assert "M7-04" in l5_script and "tibase_top" in l5_script and "removed_by_channel_mm3" in l5_script
    assert "M6-03 export" in l5_script and "n_sleeves" in l5_script
    assert "guide_window_panel" not in l5_script and "0.23 mm body+sleeve" in l5_script

    a1124_done = (REPO_ROOT / "outputs" / "agent_mailbox" / "to_claude" / "A11-24_DONE.md").read_text(encoding="utf-8")
    assert "11,095/14,582" in a1124_done
    assert "5,024953" in a1124_done

    audit_v206r = (REPO_ROOT / "docs" / "audit" / "AUDIT_V206R.md").read_text(encoding="utf-8")
    assert "0.375316" in audit_v206r and "0.386969" in audit_v206r
    assert "0.48125" in audit_v206r and "0.499565" in audit_v206r

    audit_v210 = (REPO_ROOT / "docs" / "audit" / "AUDIT_V210.md").read_text(encoding="utf-8")
    assert "NO_MEASURABLE_SEED" in audit_v210
    assert "1.75s" in audit_v210 and "0.62s" in audit_v210
    assert by_id["BSP-M5-03"]["new_level_14_12"] == "L5"

    assert by_id["BSP-M7-02"]["new_level_14_12"] == "L5"
    assert by_id["BSP-M7-03"]["new_level_14_12"] == "L5"
    assert by_id["BSP-M6-03"]["new_level_14_12"] == "L4"
