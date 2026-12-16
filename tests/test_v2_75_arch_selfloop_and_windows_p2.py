"""WP V2-75 — Self-intersecting curved ArchCurve guard & AUDIT-V263 P2-1..3 regressions.

Covers:
1. AUDIT-V267R advisory note: block smooth self-looping (<= 40 deg/step), T-junction,
   and collinear-overlap curved ``ArchCurve`` objects in ``ivn.pano._validate_arch_curve``
   using exact 2D orientation + ``SO(2)``/``SE(3)``-invariant segment intersection, while
   preserving valid horseshoe arches, ``V2-56 PN-2``, and ``V2-67`` invariants.
2. AUDIT-V263 P2-3: ``.gitattributes`` enforces ``*.bat text eol=crlf`` and ``*.ps1 text eol=crlf``.
3. AUDIT-V263 P2-2: ``scripts/Launch_ImplantVN.bat`` & ``scripts/Launch_DIBIX_Studio.bat``
   remove bare ``%*``, enforce a strict option whitelist & metacharacter filter, and
   delegate single-source without duplicating Slicer discovery logic.
4. AUDIT-V263 P2-1: ``ivn.seg_runner.sanitize_diagnostic_text`` preserves allowlisted
   trailing diagnostic tokens (``, OOM``, ``, CUDA out of memory``, ``, RuntimeError``,
   ``, PermissionError``, ``, MemoryError``, ``, exit code ...``) with 0 PHI/path leakage
   and linear-time ReDoS safety.
"""
from __future__ import annotations

from dataclasses import replace
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
EXTENSION = ROOT / "slicer" / "ImplantVN"
if str(EXTENSION) not in sys.path:
    sys.path.insert(0, str(EXTENSION))

from ivn import frames, pano, seg_runner  # noqa: E402
from ivn.canal import canal_continuity_from_mask  # noqa: E402
from ivn.geom.dicom_io import Volume  # noqa: E402
from ivn.geom.grid import GeometryError, LabelMap  # noqa: E402
from ImplantVNLib.logic import launcher  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers for synthetic ArchCurve & SE(3) transforms
# ---------------------------------------------------------------------------

def _arch_from_xy(xy: np.ndarray, z: float = 0.0, arch_jaw: str = "lower") -> pano.ArchCurve:
    """Build an ``ArchCurve`` from 2D axial points with exact unit tangents and outward normals."""
    xy = np.asarray(xy, dtype=np.float64)
    k = len(xy)
    pts = np.column_stack((xy[:, 0], xy[:, 1], np.full(k, float(z), dtype=np.float64)))
    seg = np.diff(xy, axis=0)
    seg_lens = np.linalg.norm(seg, axis=1)
    s_arr = np.concatenate(([0.0], np.cumsum(seg_lens)))
    seg_dirs = seg / seg_lens[:, None]
    t_xy = np.empty((k, 2), dtype=np.float64)
    t_xy[0] = seg_dirs[0]
    t_xy[-1] = seg_dirs[-1]
    if k > 2:
        avg = seg_dirs[:-1] + seg_dirs[1:]
        avg_n = np.linalg.norm(avg, axis=1)
        t_xy[1:-1] = avg / avg_n[:, None]
    tans = np.column_stack((t_xy[:, 0], t_xy[:, 1], np.zeros(k, dtype=np.float64)))
    bucs = np.column_stack((t_xy[:, 1], -t_xy[:, 0], np.zeros(k, dtype=np.float64)))
    arc_len = float(s_arr[-1])
    return pano.ArchCurve(
        control_points_lps=pts.copy(),
        sample_s_mm=s_arr,
        sample_points_lps=pts,
        sample_tangents_lps=tans,
        sample_buccal_normals_lps=bucs,
        arc_length_mm=arc_len,
        midline_s_mm=0.5 * arc_len,
        arch_jaw=arch_jaw,
    )


def _apply_se3_to_arch(arch: pano.ArchCurve, pose: np.ndarray) -> pano.ArchCurve:
    """Apply an axial-compatible ``SE(3)`` rigid transform (yaw + 3D shift) to ``ArchCurve``."""
    frames.assert_rigid(pose)
    rot = pose[:3, :3]
    pts = frames.apply(pose, arch.sample_points_lps)
    ctrl = frames.apply(pose, arch.control_points_lps)
    tans = arch.sample_tangents_lps @ rot.T
    bucs = arch.sample_buccal_normals_lps @ rot.T
    return replace(
        arch,
        control_points_lps=ctrl,
        sample_points_lps=pts,
        sample_tangents_lps=tans,
        sample_buccal_normals_lps=bucs,
    )


def _axial_se3_pose(seed: int, *, shift_scale: float = 1000.0, max_yaw_deg: float = 18.0) -> np.ndarray:
    """Rigid ``SE(3)`` pose with ``||t|| == shift_scale`` and anatomical yaw in ``[-max_yaw_deg, max_yaw_deg]``."""
    rng = np.random.default_rng(seed)
    yaw = float(rng.uniform(-max_yaw_deg, max_yaw_deg))
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = Rotation.from_euler("z", yaw, degrees=True).as_matrix()
    t = rng.normal(size=3)
    t = t / float(np.linalg.norm(t)) * shift_scale
    mat[:3, 3] = t
    frames.assert_rigid(mat)
    return mat


def _smooth_self_loop_xy() -> np.ndarray:
    """Smooth R->L anterior-bowed arch with a <= 30 deg/step self-crossing alpha-loop."""
    # Parametric alpha-loop: starts at Right (-22, 10), sweeps anteriorly (-Y), executes a
    # smooth circular loop that crosses itself at (0, -14), and exits to Left (+22, 10).
    t = np.linspace(-2.35, 2.35, 49, dtype=np.float64)
    x = 12.0 * t - 18.0 * np.sin(t)
    y = 3.5 * t * t - 16.0 * np.cos(t) - 3.0
    return np.column_stack((x, y))


def _valid_horseshoe_xy(*, posterior_turn_in: bool = False) -> np.ndarray:
    """Clean simple U-shaped dental arch (optionally with posterior molar turn-in)."""
    theta = np.linspace(math.pi, 0.0, 41, dtype=np.float64)
    if posterior_turn_in:
        theta = np.linspace(math.pi + 0.28, -0.28, 45, dtype=np.float64)
    x = 22.0 * np.cos(theta)
    y = -20.0 * np.sin(theta) + 8.0
    return np.column_stack((x, y))


# ---------------------------------------------------------------------------
# 1. AUDIT-V267R: Block self-intersecting curved ArchCurve (SE(3)-invariant)
# ---------------------------------------------------------------------------

def test_v275_smooth_self_looping_curved_arch_blocked_across_se3_1000mm() -> None:
    """Smooth self-looping curved ArchCurve (<= 40 deg/step) is blocked across 12 SE(3) 1000mm poses."""
    xy = _smooth_self_loop_xy()
    # Verify our adversarial fixture genuinely has smooth <= 40 deg/step turns so it would
    # have slipped past the pre-V2-75 tangent/chord/chirality checks.
    seg = np.diff(xy, axis=0)
    seg_dirs = seg / np.linalg.norm(seg, axis=1, keepdims=True)
    step_cos = np.sum(seg_dirs[:-1] * seg_dirs[1:], axis=1)
    max_turn_deg = float(np.degrees(np.arccos(np.clip(step_cos.min(), -1.0, 1.0))))
    assert max_turn_deg <= 40.0, f"expected smooth <= 40 deg/step loop, got {max_turn_deg:.2f} deg"

    base_arch = _arch_from_xy(xy)
    poses = [np.eye(4, dtype=np.float64)] + [_axial_se3_pose(7500 + i, shift_scale=1000.0) for i in range(11)]
    assert len(poses) == 12

    for idx, pose in enumerate(poses):
        arch = _apply_se3_to_arch(base_arch, pose)
        with pytest.raises(pano.PanoError, match="self-intersecting"):
            pano._validate_arch_curve(arch, allow_collinear=False)
        with pytest.raises(pano.PanoError, match="self-intersecting"):
            pano._validate_arch_curve(arch, allow_collinear=True)

        # End-to-end render_panoramic & canal_continuity_from_mask must also fail closed.
        t_off = pose[:3, 3]
        aff = np.eye(4, dtype=np.float64)
        aff[:3, 3] = t_off - np.array([40.0, 40.0, 10.0])
        vol = Volume(np.zeros((8, 8, 8), dtype=np.float32), aff, (1.0, 1.0, 1.0), f"v275-loop-{idx}")
        cfg = pano.PanoConfig(3, 49, 0.5, 0.5, 6.0, 0.5, float(t_off[2] - 5.0), float(t_off[2] + 5.0), "mip", 3, 0.6, 1.6, 1.5, 6.0)
        with pytest.raises(pano.PanoError, match="self-intersecting"):
            pano.render_panoramic(vol, arch, config=cfg)

        lm = LabelMap(np.ones((8, 8, 8), dtype=bool), aff)
        with pytest.raises(GeometryError, match="self-intersecting"):
            canal_continuity_from_mask(lm, arch, site_s_mm=5.0, window_mm=2.0, max_gap_mm=1.0)


def test_v275_segments_intersect_2d_exact_orientation_and_se3_invariance() -> None:
    """Exact 2D intersection handles tiny crossings, T-junctions, collinear overlaps, and clean gaps across 20 SE(2) 1000mm poses."""
    # Proper crossing at tiny 1e-3 mm scale (area 5e-7 < _GEOM_EPS = 1e-6!)
    tiny_cross = (
        np.array([0.0, -5e-4]),
        np.array([0.0, 5e-4]),
        np.array([-5e-4, 0.0]),
        np.array([5e-4, 0.0]),
    )
    # T-junction: endpoint p3 lies strictly inside [p1, p2]
    t_junction = (
        np.array([-5.0, 0.0]),
        np.array([5.0, 0.0]),
        np.array([1.25, 0.0]),
        np.array([1.25, 4.0]),
    )
    # V-touch: shared vertex
    v_touch = (
        np.array([0.0, 0.0]),
        np.array([4.0, 1.0]),
        np.array([4.0, 1.0]),
        np.array([6.0, -3.0]),
    )
    # Collinear overlap (same & opposite orientation)
    collinear_overlap = (
        np.array([0.0, 0.0]),
        np.array([10.0, 0.0]),
        np.array([6.0, 0.0]),
        np.array([15.0, 0.0]),
    )
    collinear_reverse_overlap = (
        np.array([0.0, 0.0]),
        np.array([10.0, 0.0]),
        np.array([8.0, 0.0]),
        np.array([2.0, 0.0]),
    )
    # Strictly separated segments (1e-5 mm gap -> must NEVER false-positive)
    separated_parallel = (
        np.array([0.0, 0.0]),
        np.array([10.0, 0.0]),
        np.array([0.0, 1e-5]),
        np.array([10.0, 1e-5]),
    )
    separated_collinear = (
        np.array([0.0, 0.0]),
        np.array([5.0, 0.0]),
        np.array([5.0 + 1e-5, 0.0]),
        np.array([10.0, 0.0]),
    )

    rng = np.random.default_rng(275)
    for _ in range(20):
        ang = float(rng.uniform(0.0, 2.0 * math.pi))
        c, s = math.cos(ang), math.sin(ang)
        r2 = np.array([[c, -s], [s, c]], dtype=np.float64)
        shift = rng.normal(size=2)
        shift = shift / float(np.linalg.norm(shift)) * 1000.0

        def _xf(quad: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]) -> tuple[np.ndarray, ...]:
            return tuple((p @ r2.T) + shift for p in quad)

        for hit_quad in (tiny_cross, t_junction, v_touch, collinear_overlap, collinear_reverse_overlap):
            assert pano._segments_intersect_2d(*_xf(hit_quad)) is True

        for miss_quad in (separated_parallel, separated_collinear):
            assert pano._segments_intersect_2d(*_xf(miss_quad)) is False


def test_v275_collinear_touch_and_t_junction_curved_arches_blocked_under_se3() -> None:
    """Smooth (<= 40 deg/step) curved arches with exact vertex kiss or collinear overlap fail closed under SE(3)."""
    # 1. Exact vertex/tangent-kiss loop: approach (0, -10) along -45 deg, traverse a smooth 360-deg
    #    circle (24 deg/step) returning to exact point (0, -10) with matching tangent, then exit L.
    s2 = math.sqrt(0.5)
    entry = np.array([[-20.0, 10.0], [-15.0, 5.0], [-10.0, 0.0], [-5.0, -5.0], [0.0, -10.0]], dtype=np.float64)
    radius = 5.0
    center = np.array([0.0 - radius * s2, -10.0 - radius * s2], dtype=np.float64)
    # Start angle on circle at (0, -10) relative to center is +45 deg; go CW by 360 deg in 15 steps (24 deg/step).
    angles = np.linspace(math.pi / 4.0, math.pi / 4.0 - 2.0 * math.pi, 16, dtype=np.float64)[1:]
    loop_pts = np.column_stack((center[0] + radius * np.cos(angles), center[1] + radius * np.sin(angles)))
    loop_pts[-1] = np.array([0.0, -10.0], dtype=np.float64)  # exact vertex kiss on entry[-1]
    exit_arc = np.array(
        [[4.0, -12.0], [9.0, -12.0], [14.0, -9.0], [17.0, -4.0], [19.0, 3.0], [20.0, 10.0]],
        dtype=np.float64,
    )
    kiss_xy = np.vstack((entry, loop_pts, exit_arc))

    # 2. Exact collinear-segment overlap: loop rejoins the midpoint (-2.5, -7.5) of entry segment
    #    [-5, -5] -> [0, -10] and re-traverses [-2.5, -7.5] -> [0, -10] collinearly before exiting L.
    mid_pt = np.array([-2.5, -7.5], dtype=np.float64)
    c_col = np.array([mid_pt[0] - radius * s2, mid_pt[1] - radius * s2], dtype=np.float64)
    ang_col = np.linspace(math.pi / 4.0, math.pi / 4.0 - 2.0 * math.pi, 16, dtype=np.float64)[1:]
    loop_col = np.column_stack((c_col[0] + radius * np.cos(ang_col), c_col[1] + radius * np.sin(ang_col)))
    loop_col[-1] = mid_pt
    collinear_xy = np.vstack((entry[:-1], mid_pt[None, :], loop_col, np.array([[0.0, -10.0]], dtype=np.float64), exit_arc))

    for fixture_xy in (kiss_xy, collinear_xy):
        seg = np.diff(fixture_xy, axis=0)
        dirs = seg / np.linalg.norm(seg, axis=1, keepdims=True)
        max_turn = float(np.degrees(np.arccos(np.clip(np.sum(dirs[:-1] * dirs[1:], axis=1).min(), -1.0, 1.0))))
        assert max_turn <= 40.0, f"expected smooth <= 40 deg/step fixture, got {max_turn:.2f} deg"

        arch_bad = _arch_from_xy(fixture_xy)
        for seed in range(6):
            pose = np.eye(4, dtype=np.float64) if seed == 0 else _axial_se3_pose(7600 + seed, shift_scale=1000.0)
            with pytest.raises(pano.PanoError, match="self-intersecting"):
                pano._validate_arch_curve(_apply_se3_to_arch(arch_bad, pose))


def test_v275_valid_horseshoe_arches_pass_se3_and_pn2_v267_preserved() -> None:
    """Valid horseshoe arches (standard & posterior turn-in) pass across SE(3) 1000mm; PN-2 & V2-67 intact."""
    for turn_in in (False, True):
        base = _arch_from_xy(_valid_horseshoe_xy(posterior_turn_in=turn_in))
        for seed in range(8):
            pose = np.eye(4, dtype=np.float64) if seed == 0 else _axial_se3_pose(7700 + seed, shift_scale=1000.0)
            out = pano._validate_arch_curve(_apply_se3_to_arch(base, pose))
            assert out.arc_length_mm == pytest.approx(base.arc_length_mm)

    # V2-56 PN-2: collinear arch remains rejected when allow_collinear=False, allowed when allow_collinear=True (R->L).
    xs = np.linspace(-10.0, 10.0, 11, dtype=np.float64)
    straight = _arch_from_xy(np.column_stack((xs, np.zeros_like(xs))))
    with pytest.raises(pano.PanoError, match="collinear axial sample points"):
        pano._validate_arch_curve(straight, allow_collinear=False)
    assert pano._validate_arch_curve(straight, allow_collinear=True) is straight

    # V2-67 P1-2: k == 2 still rejected by PN-2.
    k2 = _arch_from_xy(np.array([[-10.0, 0.0], [10.0, 0.0]], dtype=np.float64))
    with pytest.raises(pano.PanoError, match="collinear axial sample points"):
        pano._validate_arch_curve(k2, allow_collinear=False)

    # V2-67 P2-1: steep AP straight arch (> 45 deg) still rejected even with allow_collinear=True.
    rad = math.radians(60.0)
    steep_xy = np.column_stack((xs * math.cos(rad), xs * math.sin(rad)))
    steep = _arch_from_xy(steep_xy)
    with pytest.raises(pano.PanoError, match="Patient Right"):
        pano._validate_arch_curve(steep, allow_collinear=True)


# ---------------------------------------------------------------------------
# 2. AUDIT-V263 P2-3: .gitattributes CRLF enforcement for .bat & .ps1
# ---------------------------------------------------------------------------

def test_v275_gitattributes_enforces_crlf_for_bat_and_ps1() -> None:
    """Repo .gitattributes enforces CRLF for *.bat and *.ps1 and edited .bat files use pure CRLF."""
    ga_path = ROOT / ".gitattributes"
    assert ga_path.is_file(), ".gitattributes must exist at repo root"
    lines = [ln.strip() for ln in ga_path.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.strip().startswith("#")]
    assert "*.bat text eol=crlf" in lines
    assert "*.ps1 text eol=crlf" in lines

    for rel in ("scripts/Launch_ImplantVN.bat", "scripts/Launch_DIBIX_Studio.bat"):
        raw = (ROOT / rel).read_bytes()
        assert not raw.startswith(b"\xef\xbb\xbf"), f"{rel} must not contain UTF-8 BOM"
        raw.decode("ascii")
        assert raw.count(b"\r\n") >= 20, f"{rel} must use CRLF line endings"
        assert raw.replace(b"\r\n", b"").count(b"\n") == 0, f"{rel} must not contain bare LF"

    git_exe = shutil.which("git")
    if git_exe and (ROOT / ".git").exists():
        env = {**os.environ, "PYTHONUTF8": "1"}
        targets = [
            "scripts/Launch_ImplantVN.bat",
            "scripts/Launch_DIBIX_Studio.bat",
            "scripts/run_tests_windows.bat",
            "scripts/setup_windows.ps1",
            "scripts/setup_windows_nnunet_gpu.ps1",
        ]
        proc = subprocess.run(
            [git_exe, "-C", str(ROOT), "check-attr", "text", "eol", "--", *targets],
            capture_output=True,
            text=True,
            encoding="utf-8",
            env=env,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr
        for rel in targets:
            assert f"{rel}: text: set" in proc.stdout
            assert f"{rel}: eol: crlf" in proc.stdout


# ---------------------------------------------------------------------------
# 3. AUDIT-V263 P2-2: Hardened .bat whitelist, metachar filter & single-source delegation
# ---------------------------------------------------------------------------

def _simulate_bat_filter(argv: list[str]) -> tuple[int, list[str]]:
    """Mirror the exact whitelist & cmd.exe metacharacter filter in Launch_DIBIX_Studio/Launch_ImplantVN.bat."""
    blocked_chars = set("&|^<>%();'\"!")
    if len(argv) > 8:
        return 2, []
    for tok in argv:
        if not tok or any(ch in blocked_chars for ch in tok):
            return 2, []

    out_case: str | None = None
    out_mode: str | None = None
    out_smoke = False
    out_bundle: str | None = None
    idx = 0
    while idx < len(argv):
        tok = argv[idx]
        if tok == "--":
            idx += 1
        elif tok in ("--help", "-h"):
            return 0, ["--help"]
        elif tok == "--headless-smoke":
            out_smoke = True
            idx += 1
        elif tok == "--case=real_lower":
            out_case = "real_lower"
            idx += 1
        elif tok == "--case=real_upper":
            out_case = "real_upper"
            idx += 1
        elif tok == "--case":
            if idx + 1 >= len(argv) or argv[idx + 1] not in ("real_lower", "real_upper"):
                return 2, []
            out_case = argv[idx + 1]
            idx += 2
        elif tok == "--mode=demo":
            out_mode = "demo"
            idx += 1
        elif tok == "--mode=audit":
            out_mode = "audit"
            idx += 1
        elif tok == "--mode":
            if idx + 1 >= len(argv) or argv[idx + 1] not in ("demo", "audit"):
                return 2, []
            out_mode = argv[idx + 1]
            idx += 2
        elif tok == "--bundle-dir":
            if idx + 1 >= len(argv) or not argv[idx + 1] or argv[idx + 1].startswith("-"):
                return 2, []
            out_bundle = argv[idx + 1]
            idx += 2
        else:
            return 2, []

    forwarded: list[str] = []
    if out_case is not None:
        forwarded.extend(["--case", out_case])
    if out_mode is not None:
        forwarded.extend(["--mode", out_mode])
    if out_smoke:
        forwarded.append("--headless-smoke")
    if out_bundle is not None:
        forwarded.extend(["--bundle-dir", out_bundle])
    return 0, forwarded


def test_v275_bat_launchers_block_metachars_remove_raw_args_and_delegate_single_source() -> None:
    """Both .bat launchers remove bare %*, enforce cmd.exe metachar & whitelist guards, and delegate single-source."""
    canonical = (ROOT / "scripts" / "Launch_ImplantVN.bat").read_text(encoding="ascii")
    wrapper = (ROOT / "scripts" / "Launch_DIBIX_Studio.bat").read_text(encoding="ascii")

    # 1. Zero bare %* anywhere in either .bat launcher.
    for name, text in (("Launch_ImplantVN.bat", canonical), ("Launch_DIBIX_Studio.bat", wrapper)):
        assert "%*" not in text, f"{name} must never pass raw %*"
        assert "setlocal EnableExtensions DisableDelayedExpansion" in text
        # Verify explicit stripping of every cmd.exe shell metacharacter (& | ^ < > % ( ) ; ' " !).
        for needle in (
            'set "CLEAN=!CLEAN:&=!"',
            'set "CLEAN=!CLEAN:|=!"',
            'set "CLEAN=!CLEAN:^=!"',
            'set "CLEAN=!CLEAN:<=!"',
            'set "CLEAN=!CLEAN:>=!"',
            'set "CLEAN=!CLEAN:%%=!"',
            'set "CLEAN=!CLEAN:(=!"',
            'set "CLEAN=!CLEAN:)=!"',
            'set "CLEAN=!CLEAN:;=!"',
            "set \"CLEAN=!CLEAN:'=!\"",
            'set Q_TEST=!Q_TEST:"=!',
            'set "NO_BANG=%SAFE_CHECK:!=%"',
        ):
            assert needle in text, f"{name} missing metacharacter guard: {needle}"
        # PHI-safe invalid_args block must never echo raw user arguments.
        assert "echo %1" not in text and "echo %~1" not in text and "echo %SAFE_CHECK%" not in text

    # 2. Launch_DIBIX_Studio.bat delegates cleanly to Launch_ImplantVN.bat without duplicating Slicer discovery.
    assert 'set "CANONICAL_BAT=%~dp0Launch_ImplantVN.bat"' in wrapper
    assert 'call "%CANONICAL_BAT%"' in wrapper
    for duplicated_symbol in (":candidate", "LOCALAPPDATA", "ProgramFiles", "BEST_MINOR", '"%EXE%"'):
        assert duplicated_symbol not in wrapper, f"Launch_DIBIX_Studio.bat must not duplicate {duplicated_symbol}"

    # 3. Launch_ImplantVN.bat whitelist matches launcher.parse_args flags and uses SAFE_ARGS (never %*).
    for token in (
        'if "%~1"=="--case"',
        'if "%~2"=="real_lower"',
        'if "%~2"=="real_upper"',
        'if "%~1"=="--mode"',
        'if "%~2"=="demo"',
        'if "%~2"=="audit"',
        'if "%~1"=="--headless-smoke"',
        'if "%~1"=="--bundle-dir"',
        'if "%~1"=="--help"',
        'if "%~1"=="-h"',
        '-- %SAFE_ARGS% >nul 2>nul',
        '-- %SAFE_ARGS% --bundle-dir "%ARG_BUNDLE_DIR%" >nul 2>nul',
    ):
        assert token in canonical, f"Launch_ImplantVN.bat missing expected whitelist clause: {token}"
    # Confirm no call passes %~2 directly (avoids cmd.exe second %VAR% expansion on call).
    assert re.search(r"call\s+:validate_safe_\w+\s+\"%~", canonical) is None
    assert re.search(r"call\s+:validate_safe_\w+\s+\"%~", wrapper) is None

    # 4. Behavioral equivalence check: valid flags round-trip through launcher.parse_args, metachars rejected with rc=2.
    valid_invocations = [
        [],
        ["--case", "real_lower"],
        ["--case", "real_upper", "--mode", "audit", "--headless-smoke"],
        ["--", "--case=real_lower", "--mode=demo", "--bundle-dir", r"C:\Clinic Demo\Ca Nguyen, Van A"],
    ]
    for argv in valid_invocations:
        rc, forwarded = _simulate_bat_filter(argv)
        assert rc == 0, argv
        parsed = launcher.parse_args(forwarded)
        assert parsed.mode in launcher.MODES
        if parsed.case is not None:
            assert parsed.case in launcher.CASES

    bad_invocations = [
        ["--case", "real_lower&calc"],
        ["--mode", "demo|whoami"],
        ["--bundle-dir", r"C:\demo^calc"],
        ["--bundle-dir", r"C:\demo>out.txt"],
        ["--bundle-dir", r"C:\demo<in.txt"],
        ["--bundle-dir", r"C:\demo\%OS%"],
        ["--bundle-dir", r"C:\demo\!TEMP!"],
        ["--bundle-dir", r"C:\demo(1)"],
        ["--bundle-dir", r"C:\demo;calc"],
        ["--bundle-dir", "--headless-smoke"],
        ["--unknown-flag"],
        ["--case", "PRIVATE_PATIENT"],
        ["--case"],
        ["--bundle-dir"],
    ]
    for bad_argv in bad_invocations:
        rc, forwarded = _simulate_bat_filter(bad_argv)
        assert rc == 2 and forwarded == [], (bad_argv, rc, forwarded)


# ---------------------------------------------------------------------------
# 4. AUDIT-V263 P2-1: sanitize_diagnostic_text preserves allowlisted error tokens with 0 PHI leak
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (
            r"Loi: C:\Ca Tran (2026)\x.nii, OOM",
            "Loi: <redacted_path>, OOM",
        ),
        (
            "Failed to read /Users/bs/Ca Nguyen, Van A (2026)/ct.nii.gz, CUDA out of memory",
            "Failed to read <redacted_path>, CUDA out of memory",
        ),
        (
            r"Failed: C:\Users\BS\Ca Nguyễn, Văn Á (2026)\scan.nii.gz, RuntimeError",
            "Failed: <redacted_path>, RuntimeError",
        ),
        (
            r"Failed: C:\Users\BS\Ca Nguyen, Van A (2026)\scan.nii.gz, PermissionError",
            "Failed: <redacted_path>, PermissionError",
        ),
        (
            r"Failed: ...\Ca Nguyen, Van A (2026)\scan.nii.gz, MemoryError",
            "Failed: <redacted_path>, MemoryError",
        ),
        (
            "Failed: /Users/bs/Ca Nguyen, Van A (2026)/ct.nii.gz, exit code 137",
            "Failed: <redacted_path>, exit code 137",
        ),
        (
            r"Err: C:\Users\BS\Ca Nguyen, Van A (2026)\ct.nii.gz, CUDA out of memory, exit code -9",
            "Err: <redacted_path>, CUDA out of memory, exit code -9",
        ),
        (
            "Err: /Users/bs/Ca Nguyen, Van A (2026)/ct.nii.gz, RuntimeError: CUDA out of memory",
            "Err: <redacted_path>, RuntimeError: CUDA out of memory",
        ),
        (
            r"Err: /Users/bs/Ca Nguyen, Van A (2026)/ct.nii.gz, RuntimeError: C:\Secret\Tran Van B.nii, OOM",
            "Err: <redacted_path>, RuntimeError: <redacted_path>, OOM",
        ),
        (
            r"Failed: 'C:\Users\BS\Ca Nguyen, Van A (2026)\scan.nii.gz', CUDA out of memory",
            "Failed: <redacted_path>, CUDA out of memory",
        ),
    ],
)
def test_v275_sanitize_diagnostic_text_preserves_allowlist_with_zero_phi(raw: str, expected: str) -> None:
    """Allowlisted diagnostic suffixes after unquoted paths are preserved with 0 username/path/PHI leakage."""
    sanitized = seg_runner.sanitize_diagnostic_text(raw)
    assert sanitized == expected
    for forbidden in ("Nguyen", "Nguyễn", "Văn Á", "Van A", "Tran", "Van B", "2026", "ct.nii", "scan.nii", "x.nii", "Secret", "/Users/", "BS"):
        assert forbidden not in sanitized, (raw, sanitized)


@pytest.mark.parametrize(
    "smuggled",
    [
        "/Users/bs/Ca Nguyen, OOM/Van A (2026)/ct.nii.gz",
        r"C:\Users\BS\Ca Nguyen, RuntimeError (2026)\patient_Tran_B.nii.gz",
        r"C:\Users\BS\Ca Nguyen\scan.nii.gz, OOM, patient Tran Van B",
        "/Users/bs/Ca Nguyen, OOM Van A",
        r"Loi: C:\Users\BS\Ca Nguyen, CUDA out of memory_Nguyen\x.nii",
    ],
)
def test_v275_sanitize_diagnostic_text_blocks_phi_smuggling_and_redos(smuggled: str) -> None:
    """Adversarial PHI placed around or after allowlist keywords never leaks; ReDoS input finishes linearly."""
    sanitized = seg_runner.sanitize_diagnostic_text(smuggled)
    assert "<redacted_path>" in sanitized
    for forbidden in ("Nguyen", "Van A", "Tran", "Van B", "2026", "patient", "ct.nii", "scan.nii", "x.nii", "BS"):
        assert forbidden not in sanitized, (smuggled, sanitized)

    # ReDoS stress test (100k chars of repeated allowlist tokens + trailing non-match)
    evil_1 = "/Users/bs/Ca Nguyen" + (", OOM" * 20000) + "X"
    evil_2 = "/Users/bs/Ca Nguyen" + (", " * 50000)
    t0 = time.perf_counter()
    out_1 = seg_runner.sanitize_diagnostic_text(evil_1)
    out_2 = seg_runner.sanitize_diagnostic_text(evil_2)
    elapsed = time.perf_counter() - t0
    assert out_1 == "<redacted_path>"
    assert out_2 == "<redacted_path>"
    assert elapsed < 0.5, f"sanitize_diagnostic_text took {elapsed:.3f}s on 100k input"
