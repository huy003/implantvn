"""3D Slicer smoke-test script for ImplantVN (A9-11).

Run inside 3D Slicer Python Interactor:
    from pathlib import Path
    smoke_path = Path("<repo_root>") / "scripts" / "slicer_smoke.py"
    exec(smoke_path.read_text(encoding="utf-8"), {"__name__": "__main__"})

Or from CLI / PythonSlicer:
    PythonSlicer scripts/slicer_smoke.py --repo <repo_root>

Also cleanly importable as a Python module for offline mock testing.
100% SYNTHETIC phantom checks \u2014 ZERO patient data, ZERO hardcoded OS paths.
"""
from __future__ import annotations

import argparse
import importlib
import os
import platform
import sys
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union


@dataclass(frozen=True)
class StepResult:
    """Structured result for a single smoke-test step."""

    name: str
    status: str  # "PASS" | "FAIL" | "SKIP"
    message: str
    details: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SmokeSummary:
    """Aggregated outcome of the full smoke-test run."""

    exit_code: int
    repo_root: Optional[str]
    steps: Tuple[StepResult, ...]
    passed_count: int
    failed_count: int
    skipped_count: int
    total_count: int

    def to_dict(self) -> Dict[str, Any]:
        return {
            "exit_code": self.exit_code,
            "repo_root": self.repo_root,
            "passed_count": self.passed_count,
            "failed_count": self.failed_count,
            "skipped_count": self.skipped_count,
            "total_count": self.total_count,
            "steps": [s.to_dict() for s in self.steps],
        }


def _is_valid_repo_root(candidate: Path) -> bool:
    return (
        (candidate / "ivn" / "__init__.py").is_file()
        and (candidate / "slicer" / "ImplantVN" / "ImplantVN.py").is_file()
    )


def resolve_repo_root(repo_root: Optional[Union[str, Path]] = None) -> Path:
    """Locate the ImplantVN repository root using ``pathlib.Path`` only."""
    if repo_root is not None:
        explicit = Path(repo_root).expanduser().resolve()
        if _is_valid_repo_root(explicit):
            return explicit
        raise FileNotFoundError(
            f"Explicit --repo path is not a valid ImplantVN root: {explicit}"
        )

    env_root = os.environ.get("IMPLANTVN_ROOT", "").strip()
    if env_root:
        candidate = Path(env_root).expanduser().resolve()
        if _is_valid_repo_root(candidate):
            return candidate
        raise FileNotFoundError(
            f"IMPLANTVN_ROOT does not point to a valid ImplantVN root: {candidate}"
        )

    search_roots: List[Path] = []
    if "__file__" in globals():
        here = Path(globals()["__file__"]).resolve()
        search_roots.append(here)
        search_roots.extend(here.parents)

    cwd = Path.cwd().resolve()
    search_roots.append(cwd)
    search_roots.extend(cwd.parents)

    slicer_mod = sys.modules.get("slicer")
    if slicer_mod is not None:
        mods = getattr(slicer_mod, "modules", None)
        ivn_mod = getattr(mods, "implantvn", None) if mods is not None else None
        mod_path = getattr(ivn_mod, "path", None) if ivn_mod is not None else None
        if mod_path:
            p = Path(str(mod_path)).expanduser().resolve()
            search_roots.append(p)
            search_roots.extend(p.parents)

    for entry in sys.path:
        if not entry:
            continue
        try:
            p = Path(entry).resolve()
        except OSError:
            continue
        search_roots.append(p)
        search_roots.extend(list(p.parents)[:3])

    seen: set[Path] = set()
    for candidate in search_roots:
        if candidate in seen:
            continue
        seen.add(candidate)
        if _is_valid_repo_root(candidate):
            return candidate

    raise FileNotFoundError(
        "Could not locate ImplantVN repository root (missing ivn/__init__.py "
        "and slicer/ImplantVN/ImplantVN.py). Pass --repo <path> or set IMPLANTVN_ROOT."
    )


def _get_slicer_module() -> Any:
    if "slicer" in sys.modules:
        return sys.modules["slicer"]
    try:
        return importlib.import_module("slicer")
    except ImportError:
        return None


def _step_banner(result: StepResult) -> str:
    text = f"[{result.status}] {result.name}: {result.message}"
    enc = getattr(sys.stdout, "encoding", None) or "ascii"
    try:
        text.encode(enc)
    except (UnicodeEncodeError, LookupError):
        text = text.encode("ascii", "backslashreplace").decode("ascii")
    return text


def step_env_info() -> StepResult:
    """Step 1: Inspect Slicer runtime, Python, numpy, scipy, pydicom, and optional matplotlib."""
    slicer_mod = _get_slicer_module()
    app = getattr(slicer_mod, "app", None) if slicer_mod is not None else None
    raw_ver = getattr(app, "applicationVersion", None) if app is not None else None
    slicer_version = str(raw_ver) if raw_ver else "offline-mock"

    py_version = platform.python_version()
    versions: Dict[str, Optional[str]] = {
        "slicer": slicer_version,
        "python": py_version,
        "os": platform.platform(),
    }

    missing_required: List[str] = []
    for pkg in ("numpy", "scipy", "pydicom"):
        try:
            mod = importlib.import_module(pkg)
            versions[pkg] = str(getattr(mod, "__version__", "unknown"))
        except ImportError:
            versions[pkg] = None
            missing_required.append(pkg)

    try:
        mpl = importlib.import_module("matplotlib")
        versions["matplotlib"] = str(getattr(mpl, "__version__", "unknown"))
        mpl_note = f"matplotlib={versions['matplotlib']}"
    except ImportError:
        versions["matplotlib"] = None
        mpl_note = (
            "matplotlib=missing (optional for PDF export; "
            'install in Slicer via slicer.util.pip_install("matplotlib"))'
        )

    if sys.version_info < (3, 9):
        return StepResult(
            name="env_info",
            status="FAIL",
            message=f"Python >= 3.9 required, found {py_version}",
            details=versions,
        )

    probe = "B\u00e1c s\u0129 ki\u1ec3m tra R46/R16 \u2014 mm\u00b3"
    utf8_ok = probe.encode("utf-8").decode("utf-8") == probe
    versions["utf8_ok"] = utf8_ok
    if not utf8_ok:
        return StepResult(
            name="env_info",
            status="FAIL",
            message="UTF-8 round-trip failed",
            details=versions,
        )

    if missing_required:
        return StepResult(
            name="env_info",
            status="FAIL",
            message=f"Missing required packages: {', '.join(missing_required)}",
            details=versions,
        )

    msg = (
        f"Slicer={slicer_version} | Python={py_version} | "
        f"numpy={versions['numpy']} | scipy={versions['scipy']} | "
        f"pydicom={versions['pydicom']} | {mpl_note}"
    )
    return StepResult(name="env_info", status="PASS", message=msg, details=versions)


def step_sys_path_setup(
    repo_root: Optional[Union[str, Path]] = None,
) -> Tuple[StepResult, Optional[Path]]:
    """Step 2: Resolve repo root & Slicer extension dir via pathlib and add to sys.path."""
    try:
        root = resolve_repo_root(repo_root)
    except Exception as exc:  # noqa: BLE001
        return (
            StepResult(
                name="sys_path_setup",
                status="FAIL",
                message=str(exc),
                details={"repo_root": str(repo_root) if repo_root is not None else None},
            ),
            None,
        )

    ext_dir = root / "slicer" / "ImplantVN"
    added: List[str] = []
    for target in (ext_dir, root):
        target_str = str(target)
        if target_str not in sys.path:
            sys.path.insert(0, target_str)
            added.append(target_str)

    return (
        StepResult(
            name="sys_path_setup",
            status="PASS",
            message=f"repo_root={root.name} | ext_dir={ext_dir.name} | added={len(added)}",
            details={
                "repo_root": str(root),
                "ext_dir": str(ext_dir),
                "added_paths": added,
            },
        ),
        root,
    )


def step_import_module() -> StepResult:
    """Step 3: Import ivn, ImplantVN, logic.pano_step, decision_panel and verify hooks."""
    required_modules = (
        "ivn",
        "ivn.frames",
        "ivn.geom.phantom_arch",
        "ivn.pano",
        "ivn.decision.engine",
        "ivn.decision.model",
        "ivn.knowledge.store",
        "ImplantVN",
        "ImplantVNLib.logic.pano_step",
        "ImplantVNLib.decision_panel",
    )
    imported: Dict[str, Any] = {}
    try:
        for mod_name in required_modules:
            imported[mod_name] = importlib.import_module(mod_name)
    except Exception as exc:  # noqa: BLE001
        return StepResult(
            name="import_module",
            status="FAIL",
            message=f"Module import failed: {exc}",
            details={"error": str(exc)},
        )

    implant_vn = imported["ImplantVN"]
    pano_step_mod = imported["ImplantVNLib.logic.pano_step"]
    decision_mod = imported["ImplantVNLib.decision_panel"]

    reg_steps = getattr(implant_vn, "REGISTERED_STEPS", None)
    if not isinstance(reg_steps, dict) or 2 not in reg_steps:
        return StepResult(
            name="import_module",
            status="FAIL",
            message="ImplantVN.REGISTERED_STEPS missing Step 2 (F02)",
            details={"registered_steps": str(reg_steps)},
        )
    step2_meta = reg_steps[2]
    if (
        step2_meta.get("f_code") != "F02"
        or step2_meta.get("presenter_cls") is not getattr(pano_step_mod, "PanoStepPresenter", None)
    ):
        return StepResult(
            name="import_module",
            status="FAIL",
            message="Step 2 registration in ImplantVN.REGISTERED_STEPS is inconsistent",
            details={"step2_meta": str(step2_meta)},
        )

    missing_hooks: List[str] = []
    for attr in ("ImplantVN", "ImplantVNLogic", "ImplantVNWidget"):
        if not hasattr(implant_vn, attr):
            missing_hooks.append(f"ImplantVN.{attr}")
    for attr in (
        "DecisionPanelPresenter",
        "DecisionSlotContext",
        "DecisionPanelWidget",
        "verify_clinician_identity",
    ):
        if not hasattr(decision_mod, attr):
            missing_hooks.append(f"decision_panel.{attr}")

    if missing_hooks:
        return StepResult(
            name="import_module",
            status="FAIL",
            message=f"Missing expected Slicer/Decision hooks: {', '.join(missing_hooks)}",
            details={"missing_hooks": missing_hooks},
        )

    return StepResult(
        name="import_module",
        status="PASS",
        message="Imported ivn, ImplantVN (F02 registered), logic.pano_step, decision_panel",
        details={
            "registered_steps": sorted(int(k) for k in reg_steps.keys()),
            "f02_code": step2_meta.get("f_code"),
        },
    )


def step_pano_step_phantom() -> StepResult:
    """Step 4: Run PanoStepPresenter on synthetic missing_r46 phantom & verify RAS/LPS."""
    try:
        import numpy as np

        from ivn.frames import lps_to_ras_points, ras_to_lps_points
        from ivn.geom.phantom_arch import build_arch_phantom
        from ivn.pano import PanoConfig
        from ImplantVNLib.logic.pano_step import PanoStepPresenter

        # Synthetic THAM_SO_MO config for smoke verification ONLY (NOT clinical defaults).
        synth_pano_config = PanoConfig(
            min_control_points=5,
            curve_samples=512,
            pixel_spacing_s_mm=0.40,
            pixel_spacing_z_mm=0.40,
            slab_thickness_mm=16.0,
            slab_step_mm=0.50,
            z_min_mm=-24.0,
            z_max_mm=24.0,
            projection_mode="mip",
            min_tooth_voxels=25,
            min_confidence_threshold=0.60,
            missing_gap_ratio_threshold=1.55,
            midline_tolerance_mm=2.0,
            max_arch_offset_mm=8.0,
        )

        phantom = build_arch_phantom(scenario="missing_r46", seed=0)
        ctrl_lps = np.asarray(phantom["control_points_lps"], dtype=np.float64)
        ctrl_ras = lps_to_ras_points(ctrl_lps)
        ctrl_lps_roundtrip = ras_to_lps_points(ctrl_ras)
        if not np.allclose(ctrl_lps_roundtrip, ctrl_lps, atol=1e-9):
            raise AssertionError("SLICER_RAS <-> CBCT_LPS round-trip mismatch")

        presenter = PanoStepPresenter()
        state = presenter.run(
            ctrl_ras,
            phantom["volume"],
            phantom["teeth_mask"],
            config=synth_pano_config,
            input_frame="SLICER_RAS",
            arch_jaw=phantom["arch_jaw"],
            pano_source="cbct_reconstruction",
        )

        if state.fdi_result is None:
            raise AssertionError("PanoStepState.fdi_result is None")
        if state.fdi_result.target_site_fdi != 46:
            raise AssertionError(
                f"Expected target_site_fdi == 46, got {state.fdi_result.target_site_fdi!r}"
            )
        if state.suggested_target_fdi != 46:
            raise AssertionError(
                f"Expected suggested_target_fdi == 46, got {state.suggested_target_fdi!r}"
            )
        if state.review_status != "draft_ai":
            raise AssertionError(
                f"Expected review_status == 'draft_ai', got {state.review_status!r}"
            )
        if state.frame != "CBCT_LPS":
            raise AssertionError(f"Expected frame == 'CBCT_LPS', got {state.frame!r}")
        if state.confirmed_target_fdi is not None or state.step_confirmed:
            raise AssertionError("Pano step must remain unconfirmed until clinician action")
        if state.pano_image is None or state.pano_image.ndim != 2:
            raise AssertionError("Expected 2D CPR panoramic image")

        return StepResult(
            name="pano_step_phantom",
            status="PASS",
            message=(
                f"target_site_fdi={state.fdi_result.target_site_fdi} | "
                f"review_status={state.review_status} | "
                f"pano_shape={tuple(int(x) for x in state.pano_image.shape)} | "
                "RAS<->LPS round-trip OK"
            ),
            details={
                "target_site_fdi": int(state.fdi_result.target_site_fdi),
                "review_status": state.review_status,
                "frame": state.frame,
                "pano_shape": [int(x) for x in state.pano_image.shape],
                "detected_count": len(state.fdi_table_rows),
            },
        )
    except Exception as exc:  # noqa: BLE001
        return StepResult(
            name="pano_step_phantom",
            status="FAIL",
            message=f"Pano phantom check failed: {exc}",
            details={"error": str(exc)},
        )


def step_decision_panel_phantom(repo_root: Path) -> StepResult:
    """Step 5: Run DecisionPanelPresenter on synthetic data & tmp KB (self-cleaning)."""
    try:
        from ImplantVNLib.decision_panel import (
            NO_WEIGHTS_DISCLAIMER_VI,
            DecisionPanelError,
            DecisionPanelPresenter,
            DecisionSlotContext,
        )
        from ivn.decision.engine import decide
        from ivn.decision.model import (
            Candidate,
            Constraint,
            DecisionConfig,
            ImplantPlan,
            Objective,
        )
        from ivn.knowledge.corrections import PlanTolerance
        from ivn.knowledge.store import KnowledgeBase

        reviewers_path = repo_root / "config" / "reviewers.json"
        if not reviewers_path.is_file():
            raise FileNotFoundError(f"Missing reviewers config: {reviewers_path}")

        # Synthetic THAM_SO_MO config for smoke verification ONLY (NOT clinical defaults).
        synth_cfg = DecisionConfig(
            version="synth-smoke-cfg-1",
            approved_by="SYNTHETIC-REVIEWER-1",
            constraints=(
                Constraint("SYNTH-C-IAN", "clearance_canal_mm", ">=", 2.0, "SYNTHETIC-SMOKE"),
                Constraint("SYNTH-C-WALL", "min_bone_wall_mm", ">=", 1.0, "SYNTHETIC-SMOKE"),
            ),
            objectives=(
                Objective("clearance_canal_mm", "max"),
                Objective("prosthetic_angle_deg", "min"),
                Objective("estimated_cost_vnd", "min"),
            ),
        )
        synth_tol = PlanTolerance(
            position_mm=0.5,
            angle_deg=3.0,
            diameter_mm=0.0,
            length_mm=0.0,
            approved_by="SYNTHETIC-REVIEWER-1",
        )
        candidates = [
            Candidate(
                "SYNTH-P1",
                ImplantPlan(
                    implant_kind="standard",
                    diameter_mm=4.0,
                    length_mm=10.0,
                    platform_lps=(10.0, 20.0, 0.0),
                    axis_lps=(0.0, 0.0, -1.0),
                    graft_type="none",
                    graft_volume_mm3=None,
                    catalog_ref="SYN-4010",
                ),
                {
                    "clearance_canal_mm": 3.5,
                    "prosthetic_angle_deg": 5.0,
                    "estimated_cost_vnd": 20000000,
                    "min_bone_wall_mm": 1.6,
                },
            ),
            Candidate(
                "SYNTH-P2",
                ImplantPlan(
                    implant_kind="standard",
                    diameter_mm=4.2,
                    length_mm=10.0,
                    platform_lps=(10.5, 20.0, 0.0),
                    axis_lps=(0.0, 0.0, -1.0),
                    graft_type="none",
                    graft_volume_mm3=None,
                    catalog_ref="SYN-4210",
                ),
                {
                    "clearance_canal_mm": 2.6,
                    "prosthetic_angle_deg": 2.0,
                    "estimated_cost_vnd": 18000000,
                    "min_bone_wall_mm": 1.3,
                },
            ),
            Candidate(
                "SYNTH-R1",
                ImplantPlan(
                    implant_kind="standard",
                    diameter_mm=4.5,
                    length_mm=13.0,
                    platform_lps=(10.0, 20.0, 0.0),
                    axis_lps=(0.0, 0.0, -1.0),
                    graft_type="none",
                    graft_volume_mm3=None,
                    catalog_ref="SYN-4513",
                ),
                {
                    "clearance_canal_mm": 1.0,
                    "prosthetic_angle_deg": 1.0,
                    "estimated_cost_vnd": 17000000,
                    "min_bone_wall_mm": 1.5,
                },
            ),
        ]

        decision_result = decide(candidates, synth_cfg)
        result_dict = decision_result.to_dict()

        with tempfile.TemporaryDirectory(prefix="ivn_slicer_smoke_") as tmp_dir_str:
            kb_path = Path(tmp_dir_str) / "ekb_smoke.jsonl"
            kb = KnowledgeBase(kb_path)
            rid = kb.record_proposal(
                case_ref="IVN-SMOKE-001",
                site_fdi=46,
                candidates=candidates,
                result=decision_result,
                config=synth_cfg,
            )

            # 5a. AI reviewer must be rejected fail-closed
            ai_ctx = DecisionSlotContext(
                case_id="IVN-SMOKE-001",
                site_fdi=46,
                clinician_id="claude-3",
                decision_result_dict=result_dict,
                candidates=candidates,
                decision_config=synth_cfg,
                plan_tolerance=synth_tol,
                knowledge_base=kb,
                proposal_record_id=rid,
                reviewers_config_path=reviewers_path,
                upstream_approved=True,
            )
            ai_presenter = DecisionPanelPresenter(ai_ctx)
            if ai_presenter.clinician_authorized:
                raise AssertionError("AI reviewer 'claude-3' was unexpectedly authorized")
            ai_presenter.select_base_candidate("SYNTH-P1")
            if ai_presenter.can_approve()[0]:
                raise AssertionError("can_approve() must be False for AI reviewer 'claude-3'")
            ai_rejected = False
            try:
                ai_presenter.approve("claude-3")
            except DecisionPanelError:
                ai_rejected = True
            if not ai_rejected:
                raise AssertionError("AI reviewer 'claude-3' was not rejected on approve()")

            # 5b. Valid synthetic clinician renders zero-weights table and commits cleanly
            clin_ctx = DecisionSlotContext(
                case_id="IVN-SMOKE-001",
                site_fdi=46,
                clinician_id="SYNTHETIC-REVIEWER-1",
                decision_result_dict=result_dict,
                candidates=candidates,
                decision_config=synth_cfg,
                plan_tolerance=synth_tol,
                knowledge_base=kb,
                proposal_record_id=rid,
                reviewers_config_path=reviewers_path,
                upstream_approved=True,
            )
            presenter = DecisionPanelPresenter(clin_ctx)
            if presenter.is_blocked or not presenter.clinician_authorized:
                raise AssertionError(
                    f"Clinician presenter blocked/unauthorized: {presenter.block_reasons}"
                )
            if len(presenter.pareto_rows) != 2 or len(presenter.rejected_rows) != 1:
                raise AssertionError(
                    f"Unexpected row counts: pareto={len(presenter.pareto_rows)}, "
                    f"rejected={len(presenter.rejected_rows)}"
                )
            if presenter.ordering_disclaimer != NO_WEIGHTS_DISCLAIMER_VI:
                raise AssertionError("Missing no-weights disclaimer")
            if "weight" in presenter.ordering_rule.lower():
                raise AssertionError(
                    f"Hidden weight detected in ordering_rule: {presenter.ordering_rule!r}"
                )

            forbidden_labels = ("best", "t\u1ed1t nh\u1ea5t", "t\u1ed1i \u01b0u", "top-1", "khuy\u00ean d\u00f9ng")
            for row in presenter.pareto_rows + presenter.dominated_rows + presenter.rejected_rows:
                low_label = row.front_label.lower()
                if any(tok in low_label for tok in forbidden_labels):
                    raise AssertionError(
                        f"Forbidden ranking label in front_label: {row.front_label!r}"
                    )
            for col in presenter.objective_columns:
                low_hdr = col.header_text.lower()
                if any(tok in low_hdr for tok in forbidden_labels):
                    raise AssertionError(
                        f"Forbidden ranking label in column header: {col.header_text!r}"
                    )

            presenter.select_base_candidate("SYNTH-P1")
            commit_out = presenter.approve("SYNTHETIC-REVIEWER-1")
            if commit_out.get("verdict") != "accepted":
                raise AssertionError(f"Expected verdict='accepted', got {commit_out!r}")
            if commit_out.get("reviewer") != "SYNTHETIC-REVIEWER-1":
                raise AssertionError(f"Unexpected reviewer: {commit_out!r}")
            if not commit_out.get("step9_unlocked"):
                raise AssertionError("Expected step9_unlocked=True after clinician approve")

            kb.verify()
            records = kb.records()
            if len(records) != 1 or records[0].get("review") is None:
                raise AssertionError("KB record missing committed review")

        return StepResult(
            name="decision_panel_phantom",
            status="PASS",
            message=(
                f"pareto={len(presenter.pareto_rows)} rejected={len(presenter.rejected_rows)} | "
                "zero_weights=ok | zero_best_label=ok | ai_rejected=claude-3 | "
                "committed=SYNTHETIC-REVIEWER-1 | kb.verify()=ok"
            ),
            details={
                "pareto_count": len(presenter.pareto_rows),
                "rejected_count": len(presenter.rejected_rows),
                "ai_rejected": True,
                "verdict": commit_out.get("verdict"),
                "reviewer": commit_out.get("reviewer"),
                "kb_verified": True,
            },
        )
    except Exception as exc:  # noqa: BLE001
        return StepResult(
            name="decision_panel_phantom",
            status="FAIL",
            message=f"Decision panel phantom check failed: {exc}",
            details={"error": str(exc)},
        )


def step_slicer_registration_check(repo_root: Optional[Path]) -> StepResult:
    """Step 6: Verify ImplantVN discovery in Slicer module manager when Slicer/Qt is active."""
    slicer_mod = _get_slicer_module()
    if "qt" in sys.modules:
        qt_mod = sys.modules["qt"]
    else:
        try:
            qt_mod = importlib.import_module("qt")
        except ImportError:
            qt_mod = None

    app = getattr(slicer_mod, "app", None) if slicer_mod is not None else None
    mods_ns = getattr(slicer_mod, "modules", None) if slicer_mod is not None else None
    mod_mgr_fn = getattr(app, "moduleManager", None) if app is not None else None

    if slicer_mod is None or qt_mod is None or (mods_ns is None and not callable(mod_mgr_fn)):
        return StepResult(
            name="slicer_registration_check",
            status="SKIP",
            message="No live Slicer moduleManager/qt detected (offline mode)",
            details={"slicer_present": slicer_mod is not None, "qt_present": qt_mod is not None},
        )

    discovered_via_ns = getattr(mods_ns, "implantvn", None) is not None if mods_ns is not None else False
    mod_names: List[str] = []
    if callable(mod_mgr_fn):
        try:
            mgr = mod_mgr_fn()
            names_fn = getattr(mgr, "modulesNames", None)
            if callable(names_fn):
                mod_names = [str(x) for x in names_fn()]
        except Exception:  # noqa: BLE001
            mod_names = []

    discovered_via_mgr = "ImplantVN" in mod_names
    if discovered_via_ns or discovered_via_mgr:
        return StepResult(
            name="slicer_registration_check",
            status="PASS",
            message="ImplantVN is registered and discoverable in Slicer module manager",
            details={
                "discovered_via_modules_ns": discovered_via_ns,
                "discovered_via_module_manager": discovered_via_mgr,
            },
        )

    ext_hint = (
        str(repo_root / "slicer" / "ImplantVN")
        if repo_root is not None
        else "<repo_root>/slicer/ImplantVN"
    )
    remediation = (
        "ImplantVN not found in Slicer module manager. "
        "Open 3D Slicer -> Edit -> Application Settings -> Modules -> "
        f"Additional module paths -> Add '{ext_hint}' -> Restart 3D Slicer."
    )
    return StepResult(
        name="slicer_registration_check",
        status="FAIL",
        message=remediation,
        details={
            "discovered_via_modules_ns": False,
            "discovered_via_module_manager": False,
            "expected_module_path": ext_hint,
        },
    )


def step_demo_scene(case_key: str) -> StepResult:
    """D\u1ef1ng c\u1ea3nh demo phantom (R46/R16) trong MRML th\u1eadt v\u00e0 ki\u1ec3m node, m\u00e0u, t\u1ecda \u0111\u1ed9 LPS<->RAS."""
    name = f"demo_scene_{case_key}"
    slicer_mod = _get_slicer_module()
    if slicer_mod is None or getattr(slicer_mod, "mrmlScene", None) is None:
        return StepResult(
            name=name,
            status="SKIP",
            message="No live Slicer MRML scene detected (offline mode)",
            details={},
        )
    try:
        from ImplantVNLib.logic.demo_case import demo_bundle_source

        source = demo_bundle_source(case_key)
    except Exception as exc:  # noqa: BLE001
        return StepResult(
            name=name, status="FAIL", message=f"{type(exc).__name__}: {exc}", details={}
        )
    if source == "none":
        return StepResult(
            name=name,
            status="SKIP",
            message="no demo bundle and no matplotlib: run scripts/build_demo_bundles.py outside Slicer",
            details={},
        )
    nodes: List[Any] = []
    refs = None
    try:
        import numpy as np
        from ImplantVNLib.logic.demo_case import SEGMENT_SPECS, get_demo_bundle
        from ImplantVNLib.logic.demo_scene import load_demo_scene
        from ImplantVNLib.logic.mrml_bridge import (
            segmentation_node_to_binary_mask_lps,
            volume_node_to_array_and_affine_lps,
        )

        bundle = get_demo_bundle(case_key)
        refs = load_demo_scene(bundle)
        nodes = refs.all_nodes()

        arr, affine = volume_node_to_array_and_affine_lps(refs.volume_node)
        if arr.shape != bundle.volume_data.shape:
            raise AssertionError(f"volume shape {arr.shape} != {bundle.volume_data.shape}")
        if not np.allclose(affine, bundle.volume_affine_lps, atol=1e-6):
            raise AssertionError("affine IJK->LPS kh\u00f4ng kh\u1edbp sau round-trip RAS")

        seg = refs.segmentation_node
        seg_counts: Dict[str, int] = {}
        for key, mask in bundle.masks.items():
            spec = SEGMENT_SPECS[key]
            got, _ = segmentation_node_to_binary_mask_lps(seg, spec.segment_id, refs.volume_node)
            seg_counts[key] = int(got.sum())
            if seg_counts[key] == 0:
                raise AssertionError(f"segment {spec.segment_id} r\u1ed7ng")
            rgb = seg.GetSegmentation().GetSegment(spec.segment_id).GetColor()
            if not np.allclose(rgb, spec.color_rgb, atol=1e-3):
                raise AssertionError(f"m\u00e0u segment {spec.segment_id} sai: {tuple(rgb)}")

        if refs.axis_node.GetNumberOfControlPoints() != 2:
            raise AssertionError("markup tr\u1ee5c implant ph\u1ea3i c\u00f3 2 \u0111i\u1ec3m")
        n_models = len(refs.groups["implant_candidates"]) + 2  # + mao + IOS
        if len(refs.groups["implant_candidates"]) != len(bundle.options):
            raise AssertionError("s\u1ed1 tr\u1ee5 implant \u1ee9ng vi\u00ean kh\u00f4ng kh\u1edbp s\u1ed1 ph\u01b0\u01a1ng \u00e1n")
        return StepResult(
            name=name,
            status="PASS",
            message=f"{bundle.case_id} | {bundle.disclaimer_vi} | segments={len(seg_counts)} models={n_models}",
            details={
                "case_id": bundle.case_id,
                "site_fdi": bundle.site_fdi,
                "segment_voxels": seg_counts,
                "n_implant_models": len(refs.groups["implant_candidates"]),
                "disclaimer": bundle.disclaimer_vi,
                "source": source,
            },
        )
    except Exception as exc:  # noqa: BLE001
        return StepResult(
            name=name,
            status="FAIL",
            message=f"{type(exc).__name__}: {exc}",
            details={},
        )
    finally:
        for node in nodes:
            try:
                slicer_mod.mrmlScene.RemoveNode(node)
            except Exception:  # noqa: BLE001
                pass


def run_smoke(
    repo_root: Optional[Union[str, Path]] = None,
    *,
    verbose: bool = True,
) -> SmokeSummary:
    """Execute all ImplantVN Slicer smoke-test steps and return structured summary."""
    results: List[StepResult] = []

    def _record(res: StepResult) -> None:
        results.append(res)
        if verbose:
            print(_step_banner(res))

    env_res = step_env_info()
    _record(env_res)

    path_res, resolved_root = step_sys_path_setup(repo_root)
    _record(path_res)

    if path_res.status == "PASS" and resolved_root is not None:
        imp_res = step_import_module()
        _record(imp_res)
    else:
        imp_res = StepResult(
            name="import_module",
            status="SKIP",
            message="Skipped because sys_path_setup failed",
            details={},
        )
        _record(imp_res)

    if imp_res.status == "PASS" and resolved_root is not None:
        _record(step_pano_step_phantom())
        _record(step_decision_panel_phantom(resolved_root))
    else:
        _record(
            StepResult(
                name="pano_step_phantom",
                status="SKIP",
                message="Skipped because import_module did not pass",
                details={},
            )
        )
        _record(
            StepResult(
                name="decision_panel_phantom",
                status="SKIP",
                message="Skipped because import_module did not pass",
                details={},
            )
        )

    _record(step_slicer_registration_check(resolved_root))

    for demo_key in ("r46", "r16"):
        if imp_res.status == "PASS":
            _record(step_demo_scene(demo_key))
        else:
            _record(
                StepResult(
                    name=f"demo_scene_{demo_key}",
                    status="SKIP",
                    message="Skipped because import_module did not pass",
                    details={},
                )
            )

    passed = sum(1 for r in results if r.status == "PASS")
    failed = sum(1 for r in results if r.status == "FAIL")
    skipped = sum(1 for r in results if r.status == "SKIP")
    total = len(results)
    exit_code = 0 if failed == 0 else 1

    summary = SmokeSummary(
        exit_code=exit_code,
        repo_root=str(resolved_root) if resolved_root is not None else None,
        steps=tuple(results),
        passed_count=passed,
        failed_count=failed,
        skipped_count=skipped,
        total_count=total,
    )

    if verbose:
        if exit_code == 0:
            skip_note = f" (SKIP: {skipped})" if skipped else ""
            print(f"PASS: {passed}/{total}{skip_note}")
        else:
            failed_names = ", ".join(r.name for r in results if r.status == "FAIL")
            print(f"FAIL: {failed}/{total} failed ({failed_names}); PASS: {passed}/{total}")

    return summary


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    """Parse optional CLI arguments."""
    parser = argparse.ArgumentParser(
        description="ImplantVN 3D Slicer smoke test (synthetic phantom only, zero PHI)."
    )
    parser.add_argument(
        "--repo",
        type=Path,
        default=None,
        help="Path to the ImplantVN repository root.",
    )
    return parser.parse_args(list(argv) if argv is not None else None)


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI / interactive entry point returning exit code 0 on pass, 1 on failure."""
    args = parse_args(argv)
    summary = run_smoke(repo_root=args.repo, verbose=True)
    return summary.exit_code


def _exit_slicer_if_scripted(exit_code: int) -> None:
    """When launched via ``Slicer --python-script`` (batch), quit with *exit_code*.

    Never quits an interactive session (Python Interactor ``exec``): only when the
    command line carried ``--python-script`` or IMPLANTVN_SMOKE_EXIT=1.
    """
    slicer_mod = _get_slicer_module()
    util = getattr(slicer_mod, "util", None) if slicer_mod is not None else None
    exit_fn = getattr(util, "exit", None)
    if not callable(exit_fn):
        return
    scripted = os.environ.get("IMPLANTVN_SMOKE_EXIT", "") == "1"
    try:
        opts = slicer_mod.app.commandOptions()
        scripted = scripted or bool(str(getattr(opts, "pythonScript", "") or ""))
    except Exception:  # noqa: BLE001
        pass
    if scripted:
        exit_fn(int(exit_code))


if __name__ == "__main__":
    _is_script_cli = (
        "__file__" in globals()
        and bool(sys.argv)
        and Path(sys.argv[0]).name == Path(globals()["__file__"]).name
        and not hasattr(sys, "ps1")
    )
    if _is_script_cli:
        raise SystemExit(main())
    try:
        _rc = main([])
    except BaseException:  # noqa: BLE001
        import traceback

        traceback.print_exc()
        _rc = 1
    _exit_slicer_if_scripted(_rc)
