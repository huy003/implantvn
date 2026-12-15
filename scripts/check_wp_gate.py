"""Mechanical WP gate checking anti-shortcut, anti-overfit, and BSR/OSS exhaustion rules.

Enforces five rules directly from git diff, ``outputs/agent_mailbox/to_claude/<ID>_DONE.md``,
and ``docs/research/BSR_OSS_EXHAUSTION_TRACKER.json``:
1. Targeted scope: only geometry/CAD/clinical/Slicer modules trigger BSR+OSS checks;
   pure infrastructure modules (``cost.py``, ``review.py``, ``report_guard.py``, etc.) are exempt.
2. Geometry/CAD/algorithm changes must cite real files/addresses read in both
   BlueSkyResearch (``BSR_READ:``) and cloned OSS repos (``OSS_READ:``), plus a
   concrete choice rationale (``BSR_VS_OSS:``), AND ``GENERALIZATION:`` proof
   (analytic edge cases / multi-seed / adversarial probes beyond the 2 sample cases).
3. UI/Slicer/CAD/registration/guide changes must report real ``PythonSlicer`` or
   module benchmark results on BOTH ``real_lower`` and ``real_upper`` (``REAL_CASES:``).
4. Leaving ``[CXM]`` requires ``CXM_EXHAUSTED:`` documenting all 3 BSR layers + OSS source.
5. Research WPs (``R-*``) when the repo tracker exists must claim ``TRACKER_IDS:`` and update
   those items out of ``OPEN`` with ``evidence_doc`` and ``decision``.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

TRACKER_REL = "docs/research/BSR_OSS_EXHAUSTION_TRACKER.json"
VALID_TRACKER_DONE_STATUSES = {"DECODED_L3", "PORTED_OR_REJECTED"}

ALGO_PREFIXES = (
    "ivn/geom/",
    "ivn/guide",
    "ivn/ios_",
    "ivn/reg",
    "ivn/crown",
    "ivn/prosthetic",
    "ivn/bone_",
    "ivn/canal",
    "ivn/sinus",
    "ivn/pano",
    "ivn/planner",
    "ivn/multi_implant",
    "ivn/seg_",
    "ivn/fdi_assign",
    "ivn/margin_line",
    "ivn/mesh_",
    "ivn/insertion",
    "ivn/sdf_vtk",
    "ivn/vns_refine",
    "ivn/safety_link",
    "ivn/bite",
    "slicer/ImplantVN/ImplantVNLib/logic/",
)
UI_REAL_CASE_PREFIXES = (
    "slicer/",
    "scripts/slicer_",
    "ivn/guide",
    "ivn/ios_",
    "ivn/reg",
    "ivn/crown",
    "ivn/prosthetic",
    "ivn/bone_",
    "ivn/canal",
    "ivn/sinus",
    "ivn/pano",
    "ivn/planner",
)
RESEARCH_PREFIXES = (
    "docs/research/",
    "docs/knowledge/",
)
EXEMPT_PURE_TEST_PREFIXES = (
    "tests/",
    "outputs/",
    "docs/audit/",
)

_EMPTY_VALUES = {"", "n/a", "na", "none", "khong", "không", "-", "tbd", "unknown"}
_CXM_RE = re.compile(r"\[CXM\]|chưa xác minh|chua xac minh", re.IGNORECASE)
_VAGUE_CXM_RE = re.compile(r"không đọc thêm được|khong doc them duoc|để sau|de sau", re.IGNORECASE)
_FAKE_ONLY_RE = re.compile(r"bán cầu giải tích|ban cau giai tich|synthetic[- ]?only", re.IGNORECASE)
_REAL_RUN_RE = re.compile(r"slicer|pythonslicer|bench|pass|stl|pdf", re.IGNORECASE)


def _git_changed_files(repo: Path, base: str) -> List[str]:
    files: set[str] = set()
    for cmd in (
        ["git", "-C", str(repo), "diff", "--name-only", f"{base}...HEAD"],
        ["git", "-C", str(repo), "diff", "--name-only"],
        ["git", "-C", str(repo), "status", "--porcelain"],
    ):
        proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", check=False,
                              env={**os.environ, "PYTHONUTF8": "1"})
        if proc.returncode != 0:
            continue
        for raw in proc.stdout.splitlines():
            line = raw.strip()
            if not line:
                continue
            if cmd[-1] == "--porcelain":
                line = line[3:].strip() if len(raw) > 3 else ""
                if " -> " in line:
                    line = line.split(" -> ", 1)[1].strip()
            if line:
                files.add(line.replace("\\", "/"))
    return sorted(files)


def _extract_field(text: str, key: str) -> str:
    pattern = re.compile(rf"^\s*[-*]?\s*{re.escape(key)}\s*:\s*(.*)$", re.IGNORECASE | re.MULTILINE)
    m = pattern.search(text)
    return m.group(1).strip() if m else ""


def _has_prefix(paths: Iterable[str], prefixes: Sequence[str]) -> bool:
    return any(p.startswith(pref) for p in paths for pref in prefixes)


def _is_nonempty_evidence(val: str) -> bool:
    low = val.strip().lower()
    if low in _EMPTY_VALUES:
        return False
    return len(low) >= 8


def load_tracker(repo: Path) -> Optional[Dict[str, dict]]:
    p = repo / TRACKER_REL
    if not p.is_file():
        return None
    data = json.loads(p.read_text(encoding="utf-8"))
    return {item["id"]: item for item in data.get("items", []) if isinstance(item, dict) and "id" in item}


def validate_wp_gate(
    repo: Path,
    wp: str,
    *,
    base: str = "main",
    changed_files: Optional[Sequence[str]] = None,
) -> Tuple[bool, List[str]]:
    errors: List[str] = []
    done_path = repo / "outputs" / "agent_mailbox" / "to_claude" / f"{wp}_DONE.md"
    if not done_path.is_file():
        return False, [f"Missing DONE file: {done_path}"]

    done_text = done_path.read_text(encoding="utf-8")
    lines = [ln for ln in done_text.splitlines() if ln.strip()]
    if len(lines) > 25:
        errors.append(f"{wp}_DONE.md has {len(lines)} non-empty lines (> 25 line limit).")

    files = list(changed_files) if changed_files is not None else _git_changed_files(repo, base)
    if not files:
        files = [done_path.relative_to(repo).as_posix()]

    touches_algo = _has_prefix(files, ALGO_PREFIXES)
    touches_ui_real = _has_prefix(files, UI_REAL_CASE_PREFIXES)
    touches_research = _has_prefix(files, RESEARCH_PREFIXES) or wp.upper().startswith("R-")
    pure_audit_or_test = all(f.startswith(EXEMPT_PURE_TEST_PREFIXES) for f in files)

    if touches_algo or touches_ui_real or touches_research:
        bsr = _extract_field(done_text, "BSR_READ")
        oss = _extract_field(done_text, "OSS_READ")
        decision = _extract_field(done_text, "BSR_VS_OSS")
        if not _is_nonempty_evidence(bsr):
            errors.append("Missing or empty BSR_READ: cite exact BlueSkyResearch paths/addresses inspected.")
        if not _is_nonempty_evidence(oss) or ("index.md" in oss.lower() and oss.lower().count(".py") + oss.lower().count(".rs") + oss.lower().count(".ts") == 0):
            errors.append("Missing or shallow OSS_READ: cite actual source files (.rs/.py/.ts) read in opensource/.")
        if (touches_algo or touches_research) and not _is_nonempty_evidence(decision):
            errors.append("Missing BSR_VS_OSS: state which source won (BSR floor vs OSS/VTK optimization) and why.")

    if touches_algo and not pure_audit_or_test:
        gen = _extract_field(done_text, "GENERALIZATION")
        if not _is_nonempty_evidence(gen):
            errors.append(
                "Missing GENERALIZATION: cite analytic edge cases / multi-seed / adversarial tests "
                "beyond real_lower/real_upper to guard against overfitting."
            )

    if touches_ui_real and not pure_audit_or_test:
        real_cases = _extract_field(done_text, "REAL_CASES")
        low = real_cases.lower()
        if "real_lower" not in low or "real_upper" not in low:
            errors.append("REAL_CASES must report verified results on BOTH real_lower and real_upper.")
        if _FAKE_ONLY_RE.search(real_cases):
            errors.append("REAL_CASES cannot substitute analytic hemispheres or synthetic-only mocks.")
        if not _REAL_RUN_RE.search(real_cases):
            errors.append("REAL_CASES must record real Slicer/PythonSlicer or module bench outcome.")

    cxm_sources: List[str] = []
    if _CXM_RE.search(done_text):
        cxm_sources.append(done_path.name)
    for rel in files:
        if rel.startswith(RESEARCH_PREFIXES) and rel.endswith(".md"):
            p = repo / rel
            if p.is_file() and _CXM_RE.search(p.read_text(encoding="utf-8", errors="ignore")):
                cxm_sources.append(rel)

    if cxm_sources:
        cxm_proof = _extract_field(done_text, "CXM_EXHAUSTED")
        if not _is_nonempty_evidence(cxm_proof) or _VAGUE_CXM_RE.search(cxm_proof):
            errors.append(
                "CXM markers remain (" + ", ".join(cxm_sources) + ") without CXM_EXHAUSTED: "
                "must prove 3-layer BSR check (functions.sqlite, x/tools/output, archive binary) + OSS source."
            )

    tracker = load_tracker(repo)
    if tracker is not None and wp.upper().startswith("R-"):
        raw_ids = _extract_field(done_text, "TRACKER_IDS")
        ids = [x.strip() for x in re.split(r"[\s,;]+", raw_ids) if x.strip()]
        if not ids:
            errors.append(f"Research WP {wp} must list TRACKER_IDS from {TRACKER_REL}.")
        for tid in ids:
            item = tracker.get(tid)
            if item is None:
                errors.append(f"Unknown TRACKER_ID '{tid}' in {TRACKER_REL}.")
                continue
            if item.get("status") not in VALID_TRACKER_DONE_STATUSES:
                errors.append(f"TRACKER_ID '{tid}' still has status '{item.get('status')}' in {TRACKER_REL}; update to DECODED_L3 or PORTED_OR_REJECTED.")
            if not item.get("evidence_doc") or not item.get("decision"):
                errors.append(f"TRACKER_ID '{tid}' missing evidence_doc or decision in {TRACKER_REL}.")

    return len(errors) == 0, errors


def print_exhaustion_status(repo: Path, *, require_exhausted: bool = False) -> int:
    tracker = load_tracker(repo)
    if tracker is None:
        print(f"MISSING: {repo / TRACKER_REL}", file=sys.stderr)
        return 1
    by_status: Dict[str, List[str]] = {}
    for tid, item in tracker.items():
        by_status.setdefault(str(item.get("status") or "OPEN"), []).append(tid)
    open_ids = by_status.get("OPEN", []) + by_status.get("IN_PROGRESS", [])
    print(f"BSR+OSS Exhaustion Tracker ({TRACKER_REL}): total={len(tracker)}, open={len(open_ids)}")
    for st in ("OPEN", "IN_PROGRESS", "DECODED_L3", "PORTED_OR_REJECTED"):
        if by_status.get(st):
            print(f"  {st} ({len(by_status[st])}): {', '.join(by_status[st])}")
    if require_exhausted and open_ids:
        return 1
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Enforce ImplantVN anti-shortcut, anti-overfit & exhaustion gate.")
    ap.add_argument("--wp", help="Work package ID, e.g. R-08 or A11-26")
    ap.add_argument("--repo", default=".", help="Path to git repo/worktree")
    ap.add_argument("--base", default="main", help="Base git ref for diff")
    ap.add_argument("--exhaustion-status", action="store_true", help="Report remaining OPEN items in BSR_OSS_EXHAUSTION_TRACKER.json")
    ap.add_argument("--require-exhausted", action="store_true", help="Exit 1 if any BSR/OSS tracker item remains OPEN")
    args = ap.parse_args(argv)

    repo = Path(args.repo).resolve()
    if args.exhaustion_status or args.require_exhausted:
        rc = print_exhaustion_status(repo, require_exhausted=args.require_exhausted)
        if not args.wp or rc != 0:
            return rc

    if not args.wp:
        ap.error("--wp is required unless --exhaustion-status/--require-exhausted is set.")

    ok, errs = validate_wp_gate(repo, args.wp, base=args.base)
    if ok:
        print(f"OK: WP {args.wp} passed anti-shortcut & anti-overfit gate.")
        return 0
    print(f"FAIL: WP {args.wp} blocked by WP gate:", file=sys.stderr)
    for err in errs:
        print(f"  - {err}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
