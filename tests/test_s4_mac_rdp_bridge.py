"""Offline Mac bridge adversarial tests. No desktop privileges or live input required."""
from __future__ import annotations

import ctypes
import ctypes.util
import os
import subprocess
import sys
import time
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from scripts import bsr_windows_capture as capture
from scripts.win_doctor_agent import BridgeError, TOKEN_ENV
from scripts.win_doctor_agent import doctor_agent_mcp as mcp
from scripts.win_doctor_agent import mac_rdp_bridge as mac
from scripts.win_doctor_agent import som_annotator as som
from scripts.win_doctor_agent import supervisor_report as supervisor
from scripts.win_doctor_agent import win_desktop_bridge as shared

BUNDLE = "com.microsoft.rdc.macos"
DIBIX = {"app_role": "dibix"}
BSR = {"app_role": "bsr"}
DESIGN = ("Design", (40, 45, 100, 65))
TITLE = ("DIBIX Studio", (10, 32, 160, 42))
BLUE = ("Blue Sky Plan", TITLE[1])


@pytest.mark.parametrize("ax,screen", [(True, False), (False, True), (True, True), (False, False)])
def test_tcc_mcp_and_supervisor(monkeypatch, capsys, tmp_path, ax, screen):
    monkeypatch.setattr(mcp, "sys", SimpleNamespace(platform="darwin", stderr=sys.stderr))
    api = Mock()
    api.AXIsProcessTrusted.return_value = ax
    api.CGPreflightScreenCaptureAccess.return_value = screen
    monkeypatch.setattr(ctypes.util, "find_library", lambda name: name)
    monkeypatch.setattr(ctypes, "CDLL", lambda name: api)
    if ax or screen:
        assert mcp.main([]) == supervisor.main(["--out-dir", str(tmp_path)]) == 2
        assert capsys.readouterr().err == "POLICY_DENIED\nPOLICY_DENIED\n"
    else:
        mcp.check_isolation()
    assert api.AXIsProcessTrusted.called and api.CGPreflightScreenCaptureAccess.called


class Native:
    def __init__(self):
        self.cg = Mock()
        self.cf = Mock()
        self.cg.CGEventSourceFlagsState.return_value = 0
        self.bounds = (0, 0, 200, 150)
        self.content = (0, 30, 200, 150)
        self.cursor_pt = (50, 51)
        self.screen_list = [(0, 0, 1024, 768)]
        self.front = Mock(return_value=(42, BUNDLE))
        self.session = Mock(return_value=(False, True))
        self.full = False
        self.canvas = object()
        self.hit = Mock(return_value=self.canvas)
        self.same_canvas = Mock(return_value=True)
        self.key = Mock()
        self.events = []

    def cursor(self):
        return self.cursor_pt

    def screens(self):
        return self.screen_list

    def window(self):
        if self.full or self.front()[1] != BUNDLE:
            raise BridgeError(mac._OCCLUDED)
        return self.front()[0], self.bounds

    def rect(self, element):
        return self.content

    def mouse(self, point, kind, button=0, clicks=1, ticks=0):
        self.cursor_pt = point
        self.events.append((kind, point, button, clicks, ticks))


class Helper:
    def __init__(self):
        self.modes = []
        self.scale = 1
        self.rows = [TITLE, DESIGN]
        self.layout = Mock()
        self.gray = 0
        self.ahash = 0
        self.next_hash = None
        self.window_id = 17

    def capture(self, pid, bounds, content, mode):
        assert pid == 42
        self.modes.append(mode)
        gray = self.gray
        if mode == "hash" and self.next_hash is not None:
            gray, self.next_hash = self.next_hash, None
        pixels = b""
        if mode in ("dibix", "bsr"):
            w, h = (content[2]-content[0])*self.scale, (content[3]-content[1])*self.scale
            pixels = bytes(w*h*4)
        return mac.Frame(self.window_id, self.scale, self.rows.copy() if mode != "hash" else [],
                         bytes([gray])*2560, bytes([self.ahash])*32, pixels)


@pytest.fixture
def agent(tmp_path, monkeypatch):
    sleeper = Mock()
    monkeypatch.setattr(mac, "time", SimpleNamespace(monotonic=time.monotonic, sleep=sleeper))
    desktop = mac.MacRdpDesktop(Helper(), Native())
    bridge = mac.Bridge(desktop, tmp_path.resolve() / "out")
    try:
        yield bridge
    finally:
        bridge.shutdown.set()
        bridge.watchdog.join(1)
        bridge.worker.shutdown()


def _shot(agent, role=DIBIX):
    return agent.call("screenshot_som", role)


def _click(agent, sid, **opts):
    return agent.call("click_element", dict(snapshot_id=sid, element_id=2, **opts))


@pytest.mark.parametrize("scale", [1, 2])
@pytest.mark.parametrize("origin", [(0, 0), (-1000, -400)])
def test_coordinates_and_kill_points(scale, origin):
    device = mac.MacRdpDesktop(Helper(), Native())
    device.scale = scale
    x, y = origin
    rect = device.to_px((x, y+30, x+1000, y+800))
    size = som.compute_downscale_size(rect[2]-rect[0], rect[3]-rect[1], 1440)
    for p in ((x, y+30), (x+234.75, y+123.25), (x+999.99, y+799.9)):
        px = device.to_px(p)
        assert device.to_px(device.to_pt(px)) == px
        pos = som.to_phys(som.to_som(px, rect, size), rect, size)
        assert max(abs(a-b) for a, b in zip(px, pos)) <= 1
    assert device.in_kill_corner((8*scale-1, 8*scale-1))
    assert not device.in_kill_corner((-1, 0))
    assert not device.in_kill_corner((8*scale, 0))


def test_metadata_ax_crop_observe_only(agent):
    device = agent.desktop
    device.native.hit.return_value = None
    state = agent.call("get_state", DIBIX)
    assert state["observe_only"] and not state["uia_available"]
    assert state["window"] == dict(hwnd=17, app_role="dibix", exe_name="Windows App", rect_px=(0, 28, 200, 150),
                                   is_dialog_32770=False, is_foreground=True, is_elevated=False)
    device.native.hit.assert_called_once_with((100, 75), 42)
    assert "png_base64" in _shot(agent)
    with pytest.raises(BridgeError, match="UIA_REQUIRED_FOR_INPUT"):
        agent.call("press_hotkey", {"combo": "Tab"})
    assert not device.native.events


@pytest.mark.parametrize("label,role", [
    ("BlueSkyPlan4", "bsr"), ("HUD • Bước 2/9", "dibix"), ("DiThaBi", "dibix"),
    ("DIBIX Studio BSR", "bsr"), ("Blue Sky Plan · DIBIX Studio", "bsr"),
    ("HUD Bước 0/9", None), ("DIBIX", None), ("Launcher", None),
])
def test_role_anchors_and_veto(agent, label, role):
    agent.desktop.helper.rows[0] = label, TITLE[1]
    if role:
        assert agent.call("list_windows", {})[0]["app_role"] == role
    else:
        with pytest.raises(BridgeError, match=mac._OCCLUDED):
            _shot(agent)
        assert agent.paused.is_set() and "dibix" not in agent.desktop.helper.modes


@pytest.mark.parametrize("requested", [DIBIX, BSR])
def test_unknown_returns_no_pixels_either_role(agent, requested):
    agent.desktop.helper.rows = [DESIGN]
    with pytest.raises(BridgeError, match=mac._OCCLUDED):
        _shot(agent, requested)
    assert agent.paused.is_set() and not agent.snapshots


def test_role_switch_inside_screenshot_yields(agent, monkeypatch):
    helper = agent.desktop.helper
    original = helper.capture

    def change(*args):
        if args[-1] == "dibix":
            helper.rows.append(BLUE)
        return original(*args)

    monkeypatch.setattr(helper, "capture", change)
    with pytest.raises(BridgeError, match=mac._OCCLUDED):
        _shot(agent)
    assert agent.paused.is_set() and not agent.snapshots


@pytest.mark.parametrize("role", [DIBIX, BSR])
def test_full_ocr_auth_scan_beyond_element_limit(agent, role):
    helper = agent.desktop.helper
    helper.rows = [TITLE if role == DIBIX else BLUE, *([DESIGN]*95), ("exports remaining", (10, 60, 99, 70))]
    with pytest.raises(BridgeError, match="AUTH_SURFACE_BLOCKED"):
        agent.call("get_state", dict(role, max_elements=1))
    assert agent.paused.is_set() and helper.modes == ["hash", "ocr"]


def test_bsr_zero_pixels_including_input_and_local_evidence(agent):
    helper = agent.desktop.helper
    helper.rows[0] = BLUE
    out = agent.bench.out
    capture._init(out, "TEST-BSR")
    state = _shot(agent, BSR)
    assert "png_base64" not in state and state["elements"]
    _click(agent, state["snapshot_id"])
    assert set(helper.modes) == {"ocr", "hash"}
    for event in ("start", "stop"):
        agent.call("record_benchmark_step", dict(app="bsr", step="02", event=event))
    assert helper.modes.count("bsr") == 1
    png = (out / "bsr" / "screenshots" / "02.png").read_bytes()
    assert capture._clean_png(png) == png
    agent.policy = "operator_som_allowed"
    assert "png_base64" in _shot(agent, BSR)


def test_stability_threshold_and_post_delay(agent):
    helper = agent.desktop.helper
    helper.next_hash = 9
    with pytest.raises(BridgeError, match="STALE_SNAPSHOT"):
        _shot(agent)
    helper.next_hash = 8
    sid = _shot(agent)["snapshot_id"]
    assert _click(agent, sid)["ok"]
    assert mac.time.sleep.call_args_list[0].args == (.3,)
    assert (.4,) in [c.args for c in mac.time.sleep.call_args_list]
    assert [e[0] for e in agent.desktop.native.events] == [5, 1, 2]


def test_last_moment_fast_hash_stops_mouse_down(agent, monkeypatch):
    device = agent.desktop
    sid = _shot(agent)["snapshot_id"]
    original = device.mouse

    def race(*args, **kw):
        device.helper.next_hash = 1
        return original(*args, **kw)

    monkeypatch.setattr(device, "mouse", race)
    with pytest.raises(BridgeError, match="STALE_SNAPSHOT"):
        _click(agent, sid)
    assert [e[0] for e in device.native.events] == [5]
    assert device.helper.modes[-1] == "hash"


@pytest.mark.parametrize("name,dx,ok", [("Désign", 10, True), ("Design", 11, False), ("Other", 0, False)])
def test_live_element_center_and_fold(agent, name, dx, ok):
    sid = _shot(agent)["snapshot_id"]
    agent.desktop.helper.rows[1] = name, (40+dx, 45, 100+dx, 65)
    if ok:
        assert _click(agent, sid)["ok"]
    else:
        with pytest.raises(BridgeError, match="STALE_SNAPSHOT"):
            _click(agent, sid)
        assert not agent.desktop.native.events


@pytest.mark.parametrize("problem", ["canvas", "pid", "fullscreen", "bounds", "screen", "front", "rect"])
def test_window_change_occlusion_and_yield(agent, problem):
    sid = _shot(agent)["snapshot_id"]
    native = agent.desktop.native
    if problem == "canvas":
        native.same_canvas.return_value = False
    if problem == "pid":
        native.front.return_value = (99, BUNDLE)
    if problem == "front":
        native.front.return_value = (42, "other")
    if problem == "fullscreen":
        native.full = True
    if problem == "bounds":
        native.bounds = (0, 0, 201, 150)
    if problem == "screen":
        native.screen_list = [(0, 0, 150, 150), (150, 0, 300, 150)]
    if problem == "rect":
        native.content = (0, 40, 200, 150)
    with pytest.raises(BridgeError, match=mac._OCCLUDED):
        _click(agent, sid)
    assert agent.paused.is_set() and not native.events


def test_ax_cfequal_and_pid():
    native = mac.Native.__new__(mac.Native)
    native.cf = Mock()
    native.hit = Mock(return_value=23)
    native.cf.CFEqual.return_value = False
    assert not native.same_canvas((50, 10), 1, 7)
    native.cf.CFEqual.assert_called_once_with(23, 7)
    native.cf.CFRelease.assert_called_once_with(23)


@pytest.mark.parametrize("button,kind,release", [("left", 6, 2), ("right", 7, 4)])
def test_drag_checks_each_intermediate_hit_and_releases(agent, button, kind, release):
    sid = _shot(agent)["snapshot_id"]
    native = agent.desktop.native
    native.same_canvas.side_effect = lambda p, pid, canvas: p[0] != 70.5
    with pytest.raises(BridgeError, match=mac._OCCLUDED):
        agent.call("drag_xy", dict(snapshot_id=sid, x1=40, y1=25, x2=130, y2=25,
                                   duration_ms=150, button=button))
    assert [e[0] for e in native.events][-3:] == [kind, kind, release]
    assert agent.paused.is_set() and all(e[1][0] < 70.5 for e in native.events)


def test_double_and_scroll(agent):
    sid = _shot(agent)["snapshot_id"]
    _click(agent, sid, button="double")
    assert [e[3] for e in agent.desktop.native.events[1:]] == [1, 1, 2, 2]
    agent.call("scroll", dict(snapshot_id=sid, x=60, y=20, ticks=-2))
    assert agent.desktop.native.events[-1][0::4] == (22, -2)


@pytest.mark.skipif(sys.platform != "darwin", reason="requires CoreGraphics")
@pytest.mark.parametrize("ticks", [3, -5, 7])
def test_scroll_fixed_wheel1_abi_create_only(ticks):
    cg = ctypes.CDLL(ctypes.util.find_library("CoreGraphics"))
    cf = ctypes.CDLL(ctypes.util.find_library("CoreFoundation"))
    mac.Native._bind_functions(Mock(), cg, cf, Mock())
    read_field = shared._prototype(cg.CGEventGetIntegerValueField, ctypes.c_int64, ctypes.c_void_p, ctypes.c_uint32)
    event = cg.CGEventCreateScrollWheelEvent(None, 1, 1, ticks)
    assert event
    try:
        assert read_field(event, 11) == ticks  # kCGScrollWheelEventDeltaAxis1
    finally:
        cf.CFRelease(event)


@pytest.mark.parametrize("combo,modifier,mask", [("Ctrl+Z", 59, 0x40000), ("Shift+Tab", 56, 0x20000)])
@pytest.mark.parametrize("failure", ["KILLED", "MODAL_OR_OCCLUDED_WINDOW", "UIA_TIMEOUT"])
def test_abort_after_modifier_down_always_releases(monkeypatch, combo, modifier, mask, failure):
    native = mac.Native.__new__(mac.Native)
    native.cg, native.cf, native.source = Mock(), Mock(), 12
    native.cg.CGEventCreateKeyboardEvent.side_effect = lambda source, code, down: (code, down)
    desktop = mac.MacRdpDesktop(Helper(), native)
    desktop.pid = 42
    desktop._ready = Mock(side_effect=[None, BridgeError(failure)])
    deadline = Mock(side_effect=[None, BridgeError("UIA_TIMEOUT")])
    monkeypatch.setattr(shared, "_check_deadline", deadline)
    with pytest.raises(BridgeError, match=failure):
        desktop.key(combo=combo)
    assert desktop._ready.call_count == 2 and deadline.call_count == 1
    assert [c.args for c in native.cg.CGEventPostToPid.call_args_list] == [
        (42, (modifier, True)), (42, (modifier, False))]
    assert [c.args[1] for c in native.cg.CGEventSetFlags.call_args_list] == [mask, 0]


def test_private_keyboard_pid_flags_and_mouse_tap():
    native = mac.Native.__new__(mac.Native)
    native.cg = Mock()
    native.cf = Mock()
    native.source = 12
    native.key(42, 6, True, 0x40000)
    native.cg.CGEventCreateKeyboardEvent.assert_called_once_with(12, 6, True)
    ev = native.cg.CGEventCreateKeyboardEvent.return_value
    native.cg.CGEventPostToPid.assert_called_once_with(42, ev)
    native.cg.CGEventSetFlags.assert_called_once_with(ev, 0x40000)
    assert not native.cg.CGEventPost.called
    native.mouse((1, 3), 1, clicks=2)
    mouse = native.cg.CGEventCreateMouseEvent.return_value
    native.cg.CGEventPost.assert_called_once_with(0, mouse)
    native.cg.CGEventSetIntegerValueField.assert_called_once_with(mouse, 1, 2)


def test_ctrl_z_does_not_guess_command(agent):
    with pytest.raises(BridgeError, match="INPUT_FAILED"):
        agent.call("press_hotkey", dict(combo="Ctrl+Z"))
    events = [call.args for call in agent.desktop.native.key.call_args_list]
    assert [e[1] for e in events] == [59, 6, 6, 59]
    assert all(e[0] == 42 and e[3] in (0, 0x40000) for e in events)
    agent.call("press_hotkey", dict(combo="Shift+Tab"))
    assert all(call.args[1] not in (0x36, 0x37) and call.args[3] in (0, 0x20000, 0x40000)
               for call in agent.desktop.native.key.call_args_list)


@pytest.mark.parametrize("combo", ["Enter", "Space"])
def test_unconditional_enter_space(agent, combo):
    agent.desktop.uia = None
    with pytest.raises(BridgeError, match="CLINICAL_APPROVAL_FORBIDDEN"):
        agent.call("press_hotkey", {"combo": combo})
    assert not agent.desktop.native.key.called


@pytest.mark.parametrize("text", [" 1", "+1", "abc", "1.2345", "12345", ".7", "-", "1.", "12\n", "１２", "1e3"])
def test_numeric_reject_before_clear(agent, text):
    with pytest.raises(BridgeError, match="INVALID_ARGUMENTS"):
        agent.call("type_text", dict(text=text, clear_first=True))
    assert not agent.desktop.native.key.called


@pytest.mark.parametrize("text", ["-1234.567", "0", "42,1"])
def test_numeric_ansi_only(agent, text):
    agent.call("type_text", dict(text=text))
    events = [c.args for c in agent.desktop.native.key.call_args_list]
    assert events == [(42, mac._ANSI[ch], down, 0) for ch in text for down in (True, False)]


@pytest.mark.parametrize("locked,console,bundle", [(True, True, BUNDLE), (False, False, BUNDLE),
                                                   (False, True, "com.apple.loginwindow"),
                                                   (False, True, "com.apple.ScreenSaver.Engine")])
def test_locked_session(agent, locked, console, bundle):
    agent.desktop.native.session.return_value = locked, console
    agent.desktop.native.front.return_value = 42, bundle
    with pytest.raises(BridgeError, match="DESKTOP_LOCKED"):
        agent.call("list_windows", {})
    assert agent.paused.is_set() and not agent.desktop.helper.modes


@pytest.mark.parametrize("how", ["combo", "file", "corner"])
def test_watchdog_latches_between_calls(agent, how):
    d = agent.desktop
    assert agent.watchdog.daemon
    d.native.cg.CGEventSourceFlagsState.return_value = 0xC0000
    assert not d.kill_combo()
    if how == "combo":
        d.native.cg.CGEventSourceFlagsState.return_value = 0xE0000
    if how == "file":
        (agent.out / "STOP").touch()
    if how == "corner":
        d.native.cursor_pt = (7.9, 7.9)
    agent.watchdog.join(1)
    assert agent.killed and not agent.watchdog.is_alive()
    (agent.out / "STOP").unlink(missing_ok=True)
    d.native.cg.CGEventSourceFlagsState.return_value = 0
    d.native.cursor_pt = (9, 9)
    d.native.cg.CGEventSourceFlagsState.assert_called_with(1)
    with pytest.raises(BridgeError, match="KILLED"):
        agent.call("list_windows", {})


@pytest.mark.parametrize("extra", [(-300, 0, 0, 500), (0, -400, 800, 0)])
def test_preflight_blocks_unreachable_corner(agent, extra):
    agent.desktop.native.screen_list.append(extra)
    with pytest.raises(BridgeError, match="POLICY_DENIED"):
        mac.preflight(agent.desktop, agent.out, interactive=False)


def test_preflight_kill_and_p95(agent, monkeypatch, capsys):
    kill = Mock()
    monkeypatch.setattr(mac, "_kill_test", kill)
    mac.preflight(agent.desktop, agent.out)
    kill.assert_called_once_with(agent.desktop, agent.out)
    agent.desktop.helper.layout.assert_called_once()
    assert agent.desktop.helper.modes.count("ocr") == 10 and "p95_ms" in capsys.readouterr().out
    agent.desktop.helper.layout.side_effect = BridgeError("INPUT_FAILED")
    with pytest.raises(BridgeError, match="INPUT_FAILED"):
        mac.preflight(agent.desktop, agent.out)


def test_swift_constraints(tmp_path, monkeypatch):
    fake = Mock(return_value=SimpleNamespace(returncode=0, stdout=b""))
    monkeypatch.setattr(subprocess, "run", fake)
    monkeypatch.setenv(TOKEN_ENV, "test")
    helper = mac.SwiftHelper(tmp_path)
    helper.layout()
    calls = fake.call_args_list
    assert [call.kwargs["timeout"] for call in calls] == [8, 180, 8]
    assert calls[0].args[0] == ["xcode-select", "-p"]
    assert calls[1].args[0][:6] == ["swiftc", "-O", "-swift-version", "5", "-module-cache-path",
                                     str(tmp_path / "modcache")]
    assert all(list(c.kwargs["env"])[-1] == "PYTHONUTF8" and TOKEN_ENV not in c.kwargs["env"] for c in calls)
    assert "await SCScreenshotManager" in mac._SWIFT and "DispatchSemaphore" not in mac._SWIFT
    assert "NSRunningApplication(processIdentifier:" in mac._SWIFT
    assert "TISCopyCurrentKeyboardInputSource" in mac._SWIFT
    assert mac.RDP_BUNDLE_IDS == frozenset({BUNDLE})
    fake.side_effect = subprocess.TimeoutExpired("mock", 8)
    with pytest.raises(BridgeError, match="UIA_TIMEOUT"):
        helper.layout()


@pytest.mark.skipif(os.name == "nt", reason="Mac file mode")
def test_private_token_outside_output_and_stop(tmp_path, monkeypatch, capsys):
    out = tmp_path.resolve()
    monkeypatch.delenv("LOCALAPPDATA", raising=False)
    monkeypatch.delenv(TOKEN_ENV, raising=False)
    private = mac._private(out / "out")
    token = shared._token(True, private)
    assert private.stat().st_mode & 0o777 == 0o700 and mcp.read_token(private / "bridge.token") == token
    (out / "STOP").touch()
    assert mac.main(["--out-dir", str(out), "--preflight"]) == 2
    assert capsys.readouterr().err == "KILLED\n"


def test_zones_neighbours_height_and_nearest():
    f = (100, 50, 130, 60)
    assert mac._zones(f, [f]) == ((60, 40, 170, 70), (96, 46, 134, 64))
    boxes = [f, (60, 50, 90, 60), (146, 51, 157, 60), (110, 30, 120, 44), (101, 66, 111, 80)]
    assert mac._zones(f, boxes)[0] == (90, 47, 146, 63)
    rows = [("du yet", f), ("safe", (20, 50, 50, 60))]
    with pytest.raises(BridgeError, match="CLINICAL_APPROVAL_FORBIDDEN"):
        mac._guard_point(rows, (62, 55), "dibix", None)
    with pytest.raises(BridgeError, match="CLINICAL_APPROVAL_FORBIDDEN"):
        mac._guard_point(rows, (199, 55), "dibix", None)
    mac._guard_point(rows, (54, 55), "dibix", None)


@pytest.mark.parametrize("drop", [None, 0, 1, 2])
def test_deduce_missing_review_button(drop):
    rows = [("Bắt đầu rà soát", (25, 50, 115, 60)), ("Đánh dấu đã sửa", (166, 50, 266, 60)),
            ("Từ chối", (185, 78, 245, 88))]
    if drop is not None:
        del rows[drop]
    with pytest.raises(BridgeError, match="CLINICAL_APPROVAL_FORBIDDEN"):
        mac._guard_point(rows, (70, 83), "dibix", None)
    mac._guard_point(rows, (70, 83), "bsr", None)
    mac._guard_point(rows, (216, 55), "dibix", None)


def test_mac_deadline(agent, monkeypatch):
    monkeypatch.setattr(shared, "TOOL_TIMEOUT", 0)
    with pytest.raises(BridgeError, match="UIA_TIMEOUT"):
        agent.call("list_windows", {})
    assert not agent.desktop.native.events
