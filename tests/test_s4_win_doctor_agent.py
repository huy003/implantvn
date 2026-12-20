"""Offline QA for the Windows adapter, loopback transport and real benchmark CLI."""
from __future__ import annotations

import ast
import base64
from contextlib import contextmanager
import csv
from email.message import Message
import http.client
from http.server import HTTPServer
import io
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import threading
from types import SimpleNamespace
import unicodedata
from unittest.mock import Mock
import zlib

import numpy as np
import pytest

from scripts import bsr_windows_capture as capture
from scripts import win_doctor_agent as protocol
from scripts.win_doctor_agent import BridgeError
from scripts.win_doctor_agent import doctor_agent_mcp as mcp
from scripts.win_doctor_agent import som_annotator as som
from scripts.win_doctor_agent import supervisor_report as supervisor
from scripts.win_doctor_agent import win_desktop_bridge as bridge
from tests.test_s3_pkg_4_windows_handoff_packager import _pair

ROOT = Path(__file__).resolve().parents[1]
TOKEN = "test-only-" * 4
ROLE = {"app_role": "dibix"}


def test_scope_python39_and_protocol():
    forbidden = ("anthropic", "google", "openai", "requests", "urllib.request", "pywinauto", "PIL")
    sources = list(Path(protocol.__file__).parent.glob("*.py"))
    assert len(sources) == 6
    for path in sources + [Path(__file__)]:
        tree = ast.parse(path.read_text(encoding="utf-8"), feature_version=(3, 9))
        if path == Path(__file__):
            continue
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                for item in node.names:
                    name = item.name if isinstance(node, ast.Import) else f"{node.module}.{item.name}"
                    assert not any(name == f or name.startswith(f + ".") for f in forbidden)
                    assert "scrub_host_paths" not in name
            if isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "add_argument":
                assert "--token" not in [getattr(x, "value", None) for x in node.args]
    assert (ROOT / "requirements-win-agent.txt").read_text(encoding="utf-8") == "comtypes==1.4.8\n"
    assert protocol.APPS == {"dibix": ["SlicerApp-real.exe"], "bsr": ["BlueSkyPlan.exe", "BlueSkyPlan4.exe"]}
    path = ROOT / "slicer/ImplantVN/ImplantVNLib/logic/workflow_gate.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    steps = next(n.value for n in tree.body if isinstance(n, ast.AnnAssign) and n.target.id == "STEPS")
    assert len(steps.elts) == len(protocol.PROTOCOL["steps"]) == 9
    for spec, step in zip(steps.elts, protocol.PROTOCOL["steps"]):
        values = {kw.arg: ast.literal_eval(kw.value) for kw in spec.keywords}
        assert step["step"] == f"{values['index']:02d}"
        assert step["title_vi"] == values["title_vi"]
        assert step["f_codes"] == list(values["f_codes"])


@pytest.mark.parametrize("scale", [1, 1.25, 1.5])
@pytest.mark.parametrize("origin", [(0, 0), (-1920, 0)])
def test_physical_dpi_round_trip(scale, origin):
    w, h = int(1280 * scale), int(720 * scale)
    rect = (*origin, origin[0] + w, origin[1] + h)
    size = som.compute_downscale_size(w, h)
    for x, y in ((0, 0), (35, 61), (w // 2, h // 2), (w - 1, h - 1)):
        point = x + origin[0], y + origin[1]
        actual = som.to_phys(som.to_som(point, rect, size), rect, size)
        assert max(abs(a - b) for a, b in zip(actual, point)) <= 1
    assert som.to_phys((-9999, 9999), rect, size, "phys") == (origin[0], rect[3] - 1)


def test_png_channels_box_filter_grid_marks_and_size_cap():
    tiny = np.array([[[1, 2, 3], [3, 4, 5]], [[5, 6, 7], [7, 8, 9]]], dtype=np.uint8)
    assert som._box(tiny, (1, 1)).tolist() == [[[4, 5, 6]]]
    png = som.clean_png(tiny)
    assert zlib.decompress(png[41:-16]) == bytes([0, 3, 2, 1, 5, 4, 3, 0, 7, 6, 5, 9, 8, 7])
    frame = np.random.default_rng(5).integers(256, size=(1100, 1440, 3), dtype=np.uint8)
    marks = [{"element_id": 12, "bbox": (10, 10, 100, 60)}]
    data, size = som.annotate(frame, (0, 0, 1440, 1100), marks)
    assert size == (1080, 825)
    assert struct.unpack(">II", data[16:24]) == size
    assert capture._clean_png(data) == data and len(data) < 3_500_000
    assert len(base64.b64encode(data)) < 5_000_000
    rows = zlib.decompress(data[41:-16])
    assert not any(rows[::1 + size[0] * 3])
    assert bytes(som._CYAN) in rows and bytes(som._GOLD) in rows
    assert len(som.ahash(frame)) == 32 and som.ahash(frame) != som.ahash(frame[::-1])


@pytest.mark.parametrize("fallback", [0, 1, 2])
def test_dpi_first_and_fallback(fallback):
    dll = Mock()
    dll.user32.SetProcessDpiAwarenessContext.return_value = fallback == 0
    dll.shcore.SetProcessDpiAwareness.return_value = int(fallback == 2)
    bridge._dpi(dll)
    assert dll.mock_calls[0].args[0].value == bridge.ct.c_void_p(-4).value
    assert [c[0] for c in dll.mock_calls] == [
        "user32.SetProcessDpiAwarenessContext", "shcore.SetProcessDpiAwareness", "user32.SetProcessDPIAware"
    ][:fallback + 1]


def _node(name, parent=None):
    return SimpleNamespace(CurrentName=name, CurrentControlType=50004, CurrentProcessId=12,
                           CurrentIsPassword=False, parent=parent,
                           CurrentBoundingRectangle=SimpleNamespace(left=20, top=20, right=80, bottom=40))


class Desktop:
    allow_window = staticmethod(bridge.WinDesktop.allow_window)
    in_kill_corner = staticmethod(bridge._corner)

    def __init__(self):
        self.window = dict(hwnd=9, app_role="dibix", exe_name="SlicerApp-real.exe", is_dialog_32770=False,
                           is_foreground=True, rect_px=(0, 0, 160, 100), is_elevated=False, title="private caption")
        self.position = (30, 40)
        self.locked = self.chord = self.covered = False
        self.events = []
        self.captures = 0
        self.rows = [("Design", (20, 20, 80, 40))]
        self.focused = _node("Panel")
        self.target = _node("Design")
        self.uia = bridge.Automation.__new__(bridge.Automation)
        self.uia.elements = lambda hwnd, limit: self.rows[:limit]
        self.uia.api = SimpleNamespace(tagPOINT=lambda x, y: (x, y))
        self.uia.uia = SimpleNamespace(
            ElementFromHandle=lambda hwnd: _node("Main"), GetFocusedElement=lambda: self.focused,
            ElementFromPoint=lambda p: self.target, CompareElements=lambda a, b: a is b,
            RawViewWalker=SimpleNamespace(GetParentElement=lambda el: el.parent),
        )

    def bsr(self):
        self.window.update(app_role="bsr", exe_name="BlueSkyPlan.exe")

    def windows(self):
        return [self.window, dict(self.window, hwnd=8, exe_name="other.exe")]

    def visible(self, win, points):
        assert len(points) >= 5
        return not self.covered

    def unlocked(self):
        return not self.locked

    def kill_combo(self):
        return self.chord

    def cursor(self):
        return self.position

    def pixels(self, rect):
        self.captures += 1
        return np.zeros((100, 160, 3), dtype=np.uint8)

    def focus(self, hwnd):
        self.events.append(("focus", hwnd))

    def move(self, pt):
        self.position = pt
        self.events.append(("move", pt))

    def mouse(self, *flags, ticks=0, click_count=1):
        self.events.append(("mouse", flags, ticks))

    def key(self, **kw):
        self.events.append(kw)


@pytest.fixture
def agent(tmp_path):
    return bridge.Bridge(Desktop(), tmp_path.resolve() / "out")


def _shot(agent):
    return agent.call("screenshot_som", ROLE)["snapshot_id"]


def _click(agent, sid, **kw):
    return agent.call("click_xy", dict(snapshot_id=sid, x=50, y=30, **kw))


@pytest.mark.parametrize("text", ["Design", "Blue Sky", "assign", "Keyboard"])
def test_ordinary_controls_allowed(agent, text):
    agent.desktop.target.CurrentName = text
    agent.desktop.focused.CurrentName = text
    assert not protocol.approval(text)
    assert _click(agent, _shot(agent)) == {"ok": True}
    assert agent.desktop.events[-1] == ("mouse", (2, 4), 0)


@pytest.mark.parametrize("text", ["Duyệt", "Phê duyệt", "Approve", "Ký xác nhận", "Sign",
                                  "Đã DUYỆT", "Ký", "Approved", "sign off", "xác nhận"])
def test_approval_blocked_on_point_and_focused_shortcuts(agent, text):
    text = unicodedata.normalize("NFD", text)
    assert protocol.approval(text)
    agent.desktop.target.parent = _node("Group", _node("Pane", _node(text)))
    sid = _shot(agent)
    for name, args in [
        ("click_element", dict(element_id=1)), ("click_xy", dict(x=50, y=30)),
        ("drag_xy", dict(x1=50, y1=30, x2=70, y2=35)), ("scroll", dict(x=50, y=30, ticks=1)),
    ]:
        with pytest.raises(BridgeError, match="CLINICAL_APPROVAL_FORBIDDEN"):
            agent.call(name, dict(args, snapshot_id=sid))
    agent.desktop.focused.CurrentName = text
    for key in ("Enter", "Space"):
        with pytest.raises(BridgeError, match="CLINICAL_APPROVAL_FORBIDDEN"):
            agent.call("press_hotkey", {"combo": key})
    assert not agent.desktop.events


def test_approval_snapshot_cannot_click_an_unnamed_child(agent):
    agent.desktop.rows = [("Phê duyệt", (20, 20, 80, 40))]
    agent.desktop.target.CurrentName = ""
    with pytest.raises(BridgeError, match="CLINICAL_APPROVAL_FORBIDDEN"):
        agent.call("click_element", {"snapshot_id": _shot(agent), "element_id": 1})
    assert not agent.desktop.events


def test_metadata_redaction_only_allowed_windows(agent):
    windows = agent.call("list_windows", {})
    assert len(windows) == 1
    assert set(windows[0]) == {"hwnd", "app_role", "exe_name", "is_dialog_32770", "rect_px",
                               "is_foreground", "is_elevated"}
    agent.desktop.rows = [(s, (1, 1, 30, 30)) for s in ("PatientName", "(0010,0010)", "Step 1234", "x" * 84)]
    state = agent.call("get_state", ROLE)
    assert "private caption" not in json.dumps(state)
    assert [e["name"] for e in state["elements"]] == ["[REDACTED]", "[REDACTED]", "Step [NUM]", "x" * 64]
    with pytest.raises(BridgeError, match="WINDOW_NOT_FOUND"):
        agent.call("focus_window", dict(ROLE, hwnd=8))


def test_small_tree_limit_still_checks_auth_surface(agent):
    agent.desktop.rows.append(("Password", (1, 1, 20, 20)))
    with pytest.raises(BridgeError, match="AUTH_SURFACE_BLOCKED"):
        agent.call("get_state", dict(ROLE, max_elements=1))
    assert agent.paused.is_set() and not agent.desktop.captures


def test_uia_cache_limit_and_timeout(agent, monkeypatch):
    uia = agent.desktop.uia
    uia.api.TreeScope_Descendants = 4
    uia.api.UIA_WindowControlTypeId, uia.api.UIA_TitleBarControlTypeId = 2, 3
    uia.cache = object()
    row = SimpleNamespace(CachedIsOffscreen=False, CachedName="Design", CachedIsPassword=False,
                          CachedBoundingRectangle=_node("").CurrentBoundingRectangle, CachedControlType=1)
    result = SimpleNamespace(Length=100, GetElement=Mock(return_value=row))
    find = Mock(return_value=result)
    uia.uia.ElementFromHandle = lambda hwnd: SimpleNamespace(FindAllBuildCache=find)
    uia.uia.CreateTrueCondition = lambda: True
    assert len(bridge.Automation.elements(uia, 9, 100)) == 80
    assert result.GetElement.call_count == 80
    find.assert_called_once_with(4, True, uia.cache)
    clock = iter((1, 3.0))
    monkeypatch.setattr(bridge, "time", SimpleNamespace(monotonic=lambda: next(clock)))
    with pytest.raises(BridgeError, match="UIA_TIMEOUT"):
        bridge.Automation.elements(uia, 9, 1)


@pytest.mark.parametrize("problem,code", [
    ("locked", "DESKTOP_LOCKED"), ("covered", "MODAL_OR_OCCLUDED_WINDOW"),
    ("is_dialog_32770", "MODAL_OR_OCCLUDED_WINDOW"), ("background", "MODAL_OR_OCCLUDED_WINDOW"),
    ("is_elevated", "TARGET_ELEVATED"), ("password", "AUTH_SURFACE_BLOCKED"),
    ("CAPTCHA", "AUTH_SURFACE_BLOCKED"), ("License", "AUTH_SURFACE_BLOCKED"),
    ("2FA", "AUTH_SURFACE_BLOCKED"), ("Đăng nhập", "AUTH_SURFACE_BLOCKED"),
])
def test_capture_gate_yields_without_pixels_or_tree(agent, problem, code):
    desktop = agent.desktop
    if problem in ("covered", "locked"):
        setattr(desktop, problem, True)
    elif problem == "background":
        desktop.window.update(is_foreground=False)
    elif problem in desktop.window:
        desktop.window[problem] = True
    elif problem == "password":
        desktop.focused.CurrentIsPassword = True
    else:
        desktop.rows.append((problem, (10, 10, 70, 70)))
    with pytest.raises(BridgeError, match=code):
        _shot(agent)
    assert not desktop.captures and not agent.snapshots
    assert agent.paused.is_set() == (code != "TARGET_ELEVATED")


def test_missing_uia_denies_every_input(agent):
    agent.desktop.uia = None
    assert agent.call("get_state", ROLE)["observe_only"]
    args = {"snapshot_id": _shot(agent)}
    for name, values in (
        ("focus_window", ROLE), ("click_xy", dict(args, x=50, y=30)),
        ("click_element", dict(args, element_id=1)), ("drag_xy", dict(args, x1=35, y1=30, x2=40, y2=20)),
        ("scroll", dict(args, x=20, y=30, ticks=1)), ("type_text", {"text": "abc"}),
        ("press_hotkey", {"combo": "Enter"}),
    ):
        with pytest.raises(BridgeError, match="UIA_REQUIRED_FOR_INPUT"):
            agent.call(name, values)
    assert not agent.desktop.events


@pytest.mark.parametrize("what", ["corner", "file", "combo"])
def test_kill_is_latched(agent, what):
    sid = _shot(agent)
    stop = agent.bench.out / "STOP"
    if what == "corner":
        agent.desktop.position = (7, 7)
    elif what == "file":
        stop.touch()
    else:
        agent.desktop.chord = True
    for _ in range(2):
        with pytest.raises(BridgeError, match="KILLED"):
            _click(agent, sid)
        stop.unlink(missing_ok=True)
        agent.desktop.chord = False
        agent.desktop.position = (8, 7)
        agent.resume()
    assert not agent.desktop.events


def test_kill_boundaries_and_real_virtual_keys():
    assert all(bridge._corner((x, y)) for x in range(8) for y in range(8))
    assert not any(bridge._corner(p) for p in [(-1, 0), (0, -1), (8, 7), (7, 8)])
    desktop = bridge.WinDesktop.__new__(bridge.WinDesktop)
    pressed = {0x11, 0x12, 0x7B}  # Ctrl, Alt, F12
    desktop.user = SimpleNamespace(GetAsyncKeyState=lambda key: 0x8000 if key in pressed else 1)
    assert desktop.kill_combo()
    for key in tuple(pressed):
        pressed.remove(key)
        assert not desktop.kill_combo()
        pressed.add(key)


def test_snapshot_ttl_capacity_movement_and_bbox(agent):
    ids = [_shot(agent) for _ in range(9)]
    assert list(agent.snapshots) == ids[1:]
    agent.snapshots[ids[1]].created -= 30
    for sid in ids[:2]:
        with pytest.raises(BridgeError, match="STALE_SNAPSHOT"):
            _click(agent, sid)
    args = dict(snapshot_id=ids[-1], element_id=1)
    agent.desktop.target.CurrentBoundingRectangle.left += 7
    with pytest.raises(BridgeError, match="STALE_SNAPSHOT"):
        agent.call("click_element", args)
    agent.desktop.target.CurrentBoundingRectangle.left -= 1
    agent.call("click_element", args)
    agent.desktop.window["rect_px"] = (10, 10, 170, 110)
    with pytest.raises(BridgeError, match="STALE_SNAPSHOT"):
        _click(agent, ids[-1])


def test_input_restrictions_and_clear(agent):
    sid = _shot(agent)
    with pytest.raises(BridgeError, match="INPUT_FAILED"):
        agent.call("click_xy", dict(snapshot_id=sid, x=1, y=7))
    for name, args in [
        ("press_hotkey", {"combo": "Alt+F4"}), ("press_hotkey", {"combo": "F1"}),
        ("press_hotkey", {"combo": "Ctrl+S"}), ("type_text", {"text": "abc\n"}),
        ("type_text", {"text": "PatientName"}), ("type_text", {"text": "a" * 121}),
        ("scroll", dict(snapshot_id=sid, x=10, y=10, ticks=21)),
        ("get_state", dict(ROLE, max_elements=81)), ("get_state", dict(ROLE, max_elements=True)),
        ("drag_xy", dict(snapshot_id=sid, x1=12, y1=25, x2=32, y2=45, duration_ms=149)),
    ]:
        with pytest.raises(BridgeError, match="INVALID_ARGUMENTS"):
            agent.call(name, args)
    assert not agent.desktop.events
    agent.call("type_text", {"text": "đ", "clear_first": True})
    assert agent.desktop.events == [{"combo": "Ctrl+A"}, {"combo": "Backspace"}, {"char": "đ"}]
    agent.desktop.focused.CurrentIsPassword = True
    with pytest.raises(BridgeError, match="AUTH_SURFACE_BLOCKED"):
        agent.call("type_text", {"text": "x"})
    assert agent.paused.is_set()


def test_drag_endpoint_mid_drag_kill_and_mouse_up(agent, monkeypatch):
    desktop = agent.desktop
    args = dict(snapshot_id=_shot(agent), x1=30, y1=20, x2=80, y2=70, duration_ms=150)
    desktop.uia.uia.ElementFromPoint = lambda p: _node("Duyệt" if p == (80, 70) else "Design")
    with pytest.raises(BridgeError, match="CLINICAL_APPROVAL_FORBIDDEN"):
        agent.call("drag_xy", args)
    assert not desktop.events
    args["x2"] = 75
    monkeypatch.setattr(bridge.time, "sleep", lambda dt: setattr(desktop, "chord", len(desktop.events) > 2))
    with pytest.raises(BridgeError, match="KILLED"):
        agent.call("drag_xy", args)
    assert desktop.events[-1] == ("mouse", (4,), 0)
    assert len(desktop.events) == 4


@pytest.mark.parametrize("picks", [True, False])
def test_three_strikes_or_two_picks_then_operator_resume(agent, picks):
    for _ in range(2):
        if picks:
            _click(agent, _shot(agent))
        else:
            agent.call("press_hotkey", {"combo": "Tab"})
    with pytest.raises(BridgeError, match="STUCK_OR_PRECISION_PICK"):
        if picks:
            _click(agent, _shot(agent))
        else:
            agent.call("press_hotkey", {"combo": "Tab"})
    assert len(agent.desktop.events) == (4 if picks else 3)
    with pytest.raises(BridgeError, match="YIELDED"):
        agent.call("press_hotkey", {"combo": "Tab"})
    agent.resume()
    assert agent.call("press_hotkey", {"combo": "Tab"})["ok"]


def test_visual_change_resets_hash_strikes_but_not_pick_limit(agent, monkeypatch):
    def changed(rect):
        frame = np.zeros((100, 160, 3), dtype=np.uint8)
        frame[:20, :10 + 10 * len(agent.desktop.events)] = 255
        return frame

    monkeypatch.setattr(agent.desktop, "pixels", changed)
    for _ in range(2):
        _click(agent, _shot(agent))
    assert agent.strikes == 0
    with pytest.raises(BridgeError, match="STUCK_OR_PRECISION_PICK"):
        agent.call("drag_xy", dict(snapshot_id=_shot(agent), x1=50, y1=30, x2=80, y2=75))
    assert agent.paused.is_set() and len(agent.desktop.events) == 4


@contextmanager
def _server(agent):
    with bridge.server(agent, 0, TOKEN) as httpd:
        assert type(httpd) is HTTPServer
        assert httpd.server_address[0] == "127.0.0.1"
        thread = threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
        thread.start()
        try:
            yield httpd.server_port
        finally:
            httpd.shutdown()
            thread.join(timeout=3)


HEADERS = {"Host": "127.0.0.1:28765", "Authorization": "Bearer " + TOKEN, "X-IVN-Bridge": "v1"}


def _request(port, method="GET", headers=HEADERS, body=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        path = "/v1/call" if method == "POST" else "/v1/health"
        conn.request(method, path, body, headers)
        response = conn.getresponse()
        return response.status, json.loads(response.read())
    finally:
        conn.close()


def test_http_loopback_host_auth_cors_and_sizes(agent):
    headers = Message()
    for key, value in HEADERS.items():
        headers[key] = value
    with pytest.raises(BridgeError, match="FORBIDDEN"):
        bridge.authorize("192.0.2.3", headers, TOKEN)
    headers["Host"] = "localhost"
    with pytest.raises(BridgeError, match="FORBIDDEN"):
        bridge.authorize("127.0.0.1", headers, TOKEN)
    with _server(agent) as port:
        assert _request(port)[0] == 200
        assert _request(port, headers=dict(HEADERS, Host="localhost:18765"))[0] == 200
        assert _request(port, "OPTIONS")[0] == 405
        for key, value, status in [
            ("Host", "localhost.example", 403), ("Referer", "", 403), ("Origin", "null", 403),
            ("Sec-Fetch-Site", "same-origin", 403), ("sEC-fETch-Mode", "cors", 403),
            ("Authorization", "Bearer nope", 401), ("X-IVN-Bridge", "v2", 401),
        ]:
            assert _request(port, headers={**HEADERS, key: value})[0] == status
        assert _request(port, "POST", HEADERS, b"{}")[0] == 400
        hdr = {**HEADERS, "Content-Type": "application/json"}
        body = b'{"name":"list_windows","arguments":{}}'
        assert _request(port, "POST", hdr, body.ljust(65536))[0] == 200
        for key in ("Authorization", "X-IVN-Bridge"):
            assert _request(port, headers={k: v for k, v in HEADERS.items() if k != key})[0] == 401
            assert _request(port, "POST", {k: v for k, v in hdr.items() if k != key}, body)[0] == 401
        for key in ("Origin", "Referer", "Sec-Fetch-Dest", "SEC-FETCH-USER"):
            assert _request(port, "POST", {**hdr, key: ""}, body)[0] == 403
        assert _request(port, "POST", {**hdr, "Transfer-Encoding": "chunked"}, body)[0] == 400
        assert _request(port, "POST", hdr, b"x" * 65537)[0] == 400
        assert _request(port, "POST", hdr, b"[]")[0] == 400
        result = _request(port, "POST", hdr, json.dumps({"name": "yield_to_user", "arguments": {
            "reason_code": "MANUAL", "hint_vi": "Chọn tệp"}}))
        assert result == (423, {"error": "YIELDED"})
        assert _request(port)[0] == 423
        agent.resume()
        assert _request(port)[0] == 200


def test_client_rejects_redirect_and_limits_read(monkeypatch):
    assert mcp.MAX_RESPONSE == 8 * 1024 * 1024
    connection = Mock()
    monkeypatch.setattr(http.client, "HTTPConnection", connection)
    response = connection.return_value.getresponse.return_value
    response.status = 302
    client = mcp.Client(28765, TOKEN)
    with pytest.raises(BridgeError, match="BRIDGE_UNAVAILABLE"):
        client.call("list_windows", {})
    assert connection.call_count == 1
    assert connection.call_args.args[:2] == ("127.0.0.1", 28765)
    assert connection.call_args.kwargs["timeout"] == 25
    response.status = 200
    response.read.return_value = b"x" * (mcp.MAX_RESPONSE + 1)
    with pytest.raises(BridgeError, match="RESPONSE_TOO_LARGE"):
        client.call("list_windows", {})
    response.read.assert_called_once_with(mcp.MAX_RESPONSE + 1)


def test_no_token_argument_abbreviation_or_secret_echo(monkeypatch, capsys):
    monkeypatch.setattr(bridge, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setattr(bridge.ct, "windll", Mock(), raising=False)
    for main, flags in [(mcp.main, []), (bridge.main, ["--out-dir", "out"])]:
        with pytest.raises(SystemExit) as exc:
            main(flags + ["--token", TOKEN])
        assert exc.value.code == 2
        captured = capsys.readouterr()
        assert not captured.out and captured.err == "INVALID_ARGUMENTS\n"


def test_windows_startup_default_policy_and_loopback_port(agent, monkeypatch):
    dll = Mock()
    console = SimpleNamespace(isatty=lambda: True)
    monkeypatch.setattr(bridge, "sys", SimpleNamespace(platform="win32", stdin=console, stdout=console))
    monkeypatch.setattr(bridge.ct, "windll", dll, raising=False)
    monkeypatch.setattr(bridge, "WinDesktop", lambda api: agent.desktop)
    monkeypatch.setattr(bridge, "threading", SimpleNamespace(Event=threading.Event, Thread=Mock()))
    monkeypatch.setenv(protocol.TOKEN_ENV, TOKEN)
    start = Mock(return_value=SimpleNamespace(serve_forever=Mock()))

    @contextmanager
    def server(instance, port, token):
        yield start(instance.policy, port, token)

    monkeypatch.setattr(bridge, "server", server)
    assert bridge.main(["--out-dir", str(agent.bench.out)]) == 0
    start.assert_called_once_with("uia_only", 18765, TOKEN)
    assert bridge.threading.Thread.call_args.kwargs["daemon"] is True
    assert bridge.threading.Thread.call_args.kwargs["target"] is bridge._console


def test_token_environment_and_generated_once(monkeypatch, capsys):
    monkeypatch.setenv(protocol.TOKEN_ENV, TOKEN)
    assert bridge._token(False) == mcp.read_token(None) == TOKEN
    assert capsys.readouterr().out == ""
    monkeypatch.delenv(protocol.TOKEN_ENV)
    token = bridge._token(False)
    assert len(token) >= 32 and capsys.readouterr().out.splitlines() == [token]
    with pytest.raises(BridgeError, match="INVALID_TOKEN"):
        mcp.Client(28765, "z" * 31)


@pytest.mark.skipif(sys.platform == "win32", reason="Mac client token file permissions")
def test_token_file_mode_and_symlink(tmp_path):
    path = tmp_path / "secret"
    path.write_text(TOKEN + "\n", encoding="utf-8")
    path.chmod(0o644)
    with pytest.raises(BridgeError, match="INVALID_TOKEN"):
        mcp.read_token(path)
    path.chmod(0o600)
    assert mcp.read_token(path) == TOKEN
    link = tmp_path / "link"
    link.symlink_to(path)
    with pytest.raises(BridgeError, match="INVALID_TOKEN"):
        mcp.read_token(link)


def test_bsr_policy_two_gates_and_zero_default_pixels(agent, monkeypatch):
    agent.desktop.bsr()
    args = {"app_role": "bsr"}
    assert agent.policy == "uia_only"
    with _server(agent) as port:
        client = mcp.Client(port, TOKEN)
        result = mcp._call(client, {"name": "screenshot_som", "arguments": args})
        assert not result["isError"] and len(result["content"]) == 1
        assert "png_base64" not in result["content"][0]["text"] and agent.desktop.captures == 0
        monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
        monkeypatch.setattr(sys.stdout, "isatty", lambda: True)
        mode = "operator_som_allowed"
        for ref, answer in [(None, "YES-PHANTOM"), (" ", "YES-PHANTOM"), ("DECISIONS.md", "yes")]:
            monkeypatch.setattr("builtins.input", lambda msg: answer)
            with pytest.raises(BridgeError, match="POLICY_DENIED"):
                bridge._policy(mode, ref)
        monkeypatch.setattr("builtins.input", lambda msg: "YES-PHANTOM")
        agent.policy = bridge._policy(mode, "DECISIONS.md#phantom")
        image = mcp._call(client, {"name": "screenshot_som", "arguments": args})["content"][1]
        assert image["type"] == "image" and image["mimeType"] == "image/png"
        assert base64.b64decode(image["data"]).startswith(capture.PNG)
        monkeypatch.setattr(sys.stdin, "isatty", lambda: False)
        with pytest.raises(BridgeError, match="POLICY_DENIED"):
            bridge._policy(mode, "DECISIONS.md")


@pytest.mark.parametrize("bad", ["PatientName", "sensitive notes", "user@example.com", "abc/def", None])
def test_notes_on_both_apps_even_for_friction(agent, bad):
    for app in ("dibix", "bsr"):
        for event, detail in (("start", None), ("stop", None), ("friction", "P1"), ("inventory", "missing")):
            args = dict(app=app, step="01", event=event, notes_token=bad, detail=detail)
            with pytest.raises(BridgeError, match="INVALID_ARGUMENTS"):
                agent.call("record_benchmark_step", args)
    assert [p.name for p in agent.bench.out.iterdir()] == ["session_trace.jsonl"]


def test_both_clocks_round_long_fractions_and_keep_initial_note(agent, monkeypatch):
    agent.desktop.bsr()
    out = agent.bench.out
    assert capture.main(["init", "--out-dir", str(out), "--case-label", "BENCH-01"]) == 0
    clock = Mock(return_value=1.0)
    monkeypatch.setattr(bridge, "time", SimpleNamespace(monotonic=clock))
    for event, now in (("start", 1.0), ("stop", 124.456789123)):
        clock.return_value = now
        for app in ("bsr", "dibix"):
            args = dict(app=app, step="01", event=event, notes_token="qa_ok" if event == "start" else "")
            agent.call("record_benchmark_step", args)
    row = capture._load(out)["steps"]["01"]
    assert row == {"elapsed_s": 123.457, "started_ns": None, "notes": "qa_ok"}
    assert (out / "dibix.csv").read_text(encoding="utf-8") == "step,dibix_seconds\n01,123.457\n"


def test_benchmark_closed_logs_revalidate_existing_entries(agent):
    for event, code, filename in [("friction", "P2", "doctor_friction_log.json"),
                                  ("inventory", "missing", "ui_inventory.json")]:
        args = dict(app="bsr", step="01", event=event, notes_token="qa_ok", detail=code)
        name = "record_benchmark_step"
        agent.call(name, args)
        agent._yield("MANUAL")
        agent.resume()
        agent.call(name, args)
        path = agent.bench.out / filename
        rows = json.loads(path.read_bytes())
        assert rows == [dict(app="bsr", step="01", detail=code, assistance=mode)
                        for mode in ("agent_driven", "human_assisted")]
        for invalid in (None, "anything", "missing" if event == "friction" else "P2"):
            with pytest.raises(BridgeError, match="INVALID_ARGUMENTS"):
                agent.call(name, dict(args, detail=invalid))
        rows[0]["detail"] = "freeform"
        path.write_text(json.dumps(rows), encoding="utf-8")
        with pytest.raises(BridgeError, match="INVALID_ARGUMENTS"):
            agent.call(name, args)
        agent.bench.assisted = False
    with pytest.raises(capture.CaptureError, match="OUTPUT_INSIDE_REPOSITORY"):
        bridge.Benchmark(ROOT)


def test_bsr_capture_error_still_removes_tmp(agent, monkeypatch):
    agent.desktop.bsr()
    out = agent.bench.out
    assert capture.main(["init", "--case-label", "BENCH-01", "--out-dir", str(out)]) == 0
    with pytest.raises(BridgeError, match="TIMER_NOT_STARTED"):
        agent.call("record_benchmark_step", dict(app="bsr", step="01", event="stop"))
    args = dict(app="bsr", step="01", event="start")
    agent.call("record_benchmark_step", args)
    with pytest.raises(BridgeError, match="STEP_ALREADY_RECORDED"):
        agent.call("record_benchmark_step", args)

    def failed_capture(argv):
        assert argv[0] == "step" and "--capture-screen" not in argv
        tmp = Path(argv[argv.index("--screenshot") + 1])
        assert tmp == out / ".tmp_step.png" and tmp.read_bytes().startswith(capture.PNG)
        print("STEP_ALREADY_RECORDED", file=sys.stderr)
        return 2

    monkeypatch.setattr(capture, "main", failed_capture)
    with pytest.raises(BridgeError, match="STEP_ALREADY_RECORDED"):
        agent.call("record_benchmark_step", dict(args, event="stop"))
    assert not (out / ".tmp_step.png").exists()


def test_rpc_local_and_framing():
    raw = b'{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-03-26"}}\n'
    raw += b'invalid\n{"jsonrpc":"2.0","method":"notifications/initialized"}\n'
    raw += b'{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"get_protocol"}}\n'
    source, sink = io.BytesIO(raw), io.BytesIO()
    mcp.serve(None, source, sink)
    replies = [json.loads(line) for line in sink.getvalue().splitlines()]
    assert len(replies) == 3
    assert replies[0]["result"]["protocolVersion"] == "2025-03-26"
    assert replies[1]["error"]["code"] == -32700
    assert json.loads(replies[2]["result"]["content"][0]["text"]) == protocol.PROTOCOL


def test_stdio_to_real_loopback_nine_steps_and_finalize(agent):
    agent.desktop.bsr()
    out = agent.bench.out
    assert capture.main(["init", "--out-dir", str(out), "--case-label", "BENCH-R46-01"]) == 0
    requests = [{"jsonrpc": "2.0", "method": "notifications/initialized"}]

    def rpc(method, **params):
        requests.append(dict(jsonrpc="2.0", id=len(requests), method=method, params=params))

    rpc("initialize", protocolVersion="invalid")
    rpc("ping")
    rpc("tools/list")
    rpc("unknown")
    for step in capture.STEPS:
        for app in ("bsr", "dibix"):
            for event in ("start", "stop"):
                rpc("tools/call", name="record_benchmark_step",
                    arguments=dict(step=step, app=app, event=event, notes_token="qa_ok"))
    rpc("tools/call", name="record_benchmark_step", arguments=dict(step="09", app="bsr", event="start"))
    wire = b"".join(json.dumps(row).encode("utf-8") + b"\n" for row in requests)
    with _server(agent) as port:
        result = subprocess.run(
            [sys.executable, "-m", "scripts.win_doctor_agent.doctor_agent_mcp", "--port", str(port)],
            cwd=ROOT, input=wire, capture_output=True, check=False, timeout=45,
            env={**os.environ, "PYTHONUTF8": "1", protocol.TOKEN_ENV: TOKEN, "HTTP_PROXY": "http://invalid.invalid"},
        )
        try:
            mcp.check_isolation()
        except BridgeError as exc:
            # A TCC-granted test host must refuse the executable. Exercise the
            # wire codec against this test's in-memory Desktop fixture only.
            assert exc.code == "POLICY_DENIED" and result.returncode == 2
            assert not result.stdout and result.stderr == b"POLICY_DENIED\n"
            sink = io.BytesIO()
            mcp.serve(mcp.Client(port, TOKEN), io.BytesIO(wire), sink)
            output = sink.getvalue()
        else:
            assert result.returncode == 0 and not result.stderr
            output = result.stdout
    assert TOKEN.encode() not in output
    replies = [json.loads(row) for row in output.splitlines()]
    assert [r["id"] for r in replies] == list(range(1, len(requests)))
    assert replies[0]["result"]["protocolVersion"] == "2025-06-18"
    assert replies[1]["result"] == {}
    assert len(replies[2]["result"]["tools"]) == 13
    assert replies[3]["error"]["code"] == -32601
    assert all(not row["result"]["isError"] for row in replies[4:-1])
    assert replies[-1]["result"] == {"isError": True, "content": [{"type": "text", "text": "STEP_ALREADY_RECORDED"}]}
    assert not (out / ".tmp_step.png").exists()
    path = out / "dibix.csv"
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.reader(stream))
    assert rows[0] == ["step", "dibix_seconds"]
    assert [row[0] for row in rows[1:]] == list(capture.STEPS)
    assert all(float(row[1]) > 0 for row in rows[1:])
    action, *artifacts = _pair(out)
    assert action == "finalize"
    assert capture.main(["finalize", "--run-benchmark", *artifacts, "--dibix-timings", str(path)]) == 0
    manifest = json.loads((out / "pair_manifest.json").read_bytes())
    assert list(manifest["screenshots"]) == list(capture.STEPS)
    assert (out / "bsr/screenshots/01.png").read_bytes() == som.clean_png(agent.desktop.pixels(None))
    with (out / "timings.csv").open(encoding="utf-8", newline="") as stream:
        timings = list(csv.DictReader(stream))
    assert [r["step"] for r in timings] == list(capture.STEPS)
    assert all(r["notes"] == "qa_ok" and float(r["bsr_seconds"]) > 0 for r in timings)
    assert (out / "benchmark_report.md").is_file()
    assert json.loads((out / "benchmark_report.json").read_bytes())["case_label"] == "BENCH-R46-01"
    supervisor.build(out)
    dossier = (out / supervisor.DOSSIER).read_text(encoding="utf-8")
    assert "max_apex_deviation_mm" in dossier and "p95_mm" in dossier
    assert all(f"| {step} | {app} |" in dossier for step in capture.STEPS for app in protocol.APPS)
    assert all(word not in dossier for word in ("BENCH-R46-01", "qa_ok", str(out), str(Path.home())))
    report = json.loads((out / "benchmark_report.json").read_bytes())
    report["notes"] = "private_note"
    (out / "benchmark_report.json").write_bytes(capture._json(report))
    supervisor.build(out)
    assert (out / supervisor.DOSSIER).read_text(encoding="utf-8") == dossier
    report["guide_mesh_comparison"]["dibix_mesh"]["extra"] = 1
    (out / "benchmark_report.json").write_bytes(capture._json(report))
    with pytest.raises(ValueError):
        supervisor.build(out)


@pytest.mark.parametrize("label", [
    "D\u200bU\u200cYỆT", "Ðã kí", "Kí", "Chữ_kí", "KiDuyet", "Ðã ký", "approval", "approves", "approving",
    "signed", "signature", "signOff", "Sign", "confirming", "finalising", "finalized", "chốt kế hoạch",
    "purchase", "buyCredits", "export_credit", "Charge", "Billing", "checkout", "xác nhận", "xac\u00adnhan",
    "du yet", "phe du yet", "con fir m", "✓ • 08. So sánh & Chốt kế hoạch",
    "Xuất báo cáo PDF (qua cổng duyệt) ngay", "8. So sánh & Chốt kế hoạch duyệt", "✓Ký", "Xác nhận bước 05",
])
def test_lexicon_positive(label):
    assert protocol.approval(label)


@pytest.mark.parametrize("label", [
    "✓ 8. So sánh phương án & Chốt kế hoạch", "• Bước 08: So sánh & Chốt kế hoạch",
    "So sánh & Chốt kế hoạch", "Xuất báo cáo PDF (qua cổng duyệt)", "✓ Xuất báo cáo PDF (qua cổng duyệt)",
    "đăng ký", "Kỳ hạn", "kỹ thuật", "Ký hiệu", "nhật ký", "định kỳ", "bất kỳ",
    "đăng kí", "kì hạn", "kĩ thuật", "kí hiệu", "nhật kí", "định kì", "bất kì",
    "assigned", "Design", "discharge", "Keyboard", "Kiosk", "Blue Sky",
])
def test_lexicon_negative(label):
    assert not protocol.approval(label)


@pytest.mark.parametrize("label", ["credit card", "CVV", "deduct 1 export", "deduct export", "exports remaining",
                                   "creditCard", "Expor\u200bts_remaining", "PassWord", "2FA"])
def test_auth_modal_billing(label):
    with pytest.raises(BridgeError, match="AUTH_SURFACE_BLOCKED"):
        bridge._auth(label)


@pytest.mark.parametrize("kind", [50004, 50016, 50003, 50000, 50020])
def test_enter_only_on_numeric_editable_types(agent, kind):
    agent.desktop.focused.CurrentControlType = kind
    if kind in {50004, 50016, 50003}:
        assert agent.call("press_hotkey", {"combo": "Enter"})["ok"]
    else:
        with pytest.raises(BridgeError, match="CLINICAL_APPROVAL_FORBIDDEN"):
            agent.call("press_hotkey", {"combo": "Enter"})
        assert not agent.desktop.events


def test_com_filter_fallback_and_failures(monkeypatch):
    class ComFailure(Exception):
        pass
    mod = Mock()
    mod.COMError = ComFailure
    monkeypatch.setitem(sys.modules, "comtypes", mod)
    monkeypatch.setitem(sys.modules, "comtypes.client", mod.client)
    automation = bridge.Automation()
    cond = automation.uia.CreatePropertyCondition
    assert (automation.api.UIA_IsPasswordPropertyId, True) in [call.args for call in cond.call_args_list]
    assert (automation.api.UIA_ControlTypePropertyId, automation.api.UIA_TextControlTypeId) in [
        call.args for call in cond.call_args_list]
    assert automation.interactive_cond is automation.uia.CreateOrCondition.return_value
    automation.uia.ElementFromHandle.side_effect = ComFailure()
    with pytest.raises(BridgeError, match="UIA_TIMEOUT"):
        automation.elements(2, 80)
    with pytest.raises(BridgeError, match="MODAL_OR_OCCLUDED_WINDOW"):
        automation.inspect(2)
    mod.client.GetModule.side_effect = ComFailure()
    with pytest.raises(BridgeError, match="UIA_TIMEOUT"):
        bridge.Automation()
    monkeypatch.setattr(bridge.ct, "WINFUNCTYPE", bridge.ct.CFUNCTYPE, raising=False)
    assert bridge.WinDesktop(Mock()).uia is None


def test_focus_rechecks_150ms(monkeypatch):
    desktop = bridge.WinDesktop.__new__(bridge.WinDesktop)
    desktop.user = Mock()
    desktop.user.SetForegroundWindow.return_value = False
    desktop.user.GetForegroundWindow.side_effect = [1, 1, 4]
    sleep = Mock()
    monkeypatch.setattr(bridge.time, "sleep", sleep)
    desktop.focus(4)
    assert sleep.call_count == 2
    desktop.user.GetForegroundWindow.side_effect = None
    with pytest.raises(BridgeError, match="MODAL_OR_OCCLUDED_WINDOW"):
        desktop.focus(4)
    assert sleep.call_count == 7 and sleep.call_args.args == (0.03,)


def test_server_exclusive_pre_bind(agent, monkeypatch):
    exclusive = 123456
    monkeypatch.setattr(bridge.socket, "SO_EXCLUSIVEADDRUSE", exclusive, raising=False)
    order = []
    monkeypatch.setattr(bridge.socket.socket, "setsockopt",
                        lambda sock, level, option, value: order.append((level, option, value)))
    monkeypatch.setattr(HTTPServer, "server_bind", lambda httpd: order.append("bind"))
    monkeypatch.setattr(HTTPServer, "server_activate", lambda httpd: order.append("activate"))
    with bridge.server(agent, 0, TOKEN) as httpd:
        assert type(httpd) is HTTPServer and not httpd.allow_reuse_address
        assert order == [(bridge.socket.SOL_SOCKET, exclusive, 1), "bind", "activate"]


def test_stop_startup_and_atomic_token_rotation(agent, monkeypatch, capsys):
    out = agent.bench.out
    (out / "STOP").touch()
    monkeypatch.setattr(bridge, "sys", SimpleNamespace(platform="win32", stderr=sys.stderr))
    monkeypatch.setattr(bridge.ct, "windll", Mock(), raising=False)
    assert bridge.main(["--out-dir", str(out)]) == 2
    assert capsys.readouterr().err == "KILLED\n"
    monkeypatch.delenv(protocol.TOKEN_ENV, raising=False)
    monkeypatch.setenv("LOCALAPPDATA", str(out))
    old = bridge._token(True)
    new = bridge._token(True)
    dest = out / "DIBIX_QA" / "bridge.token"
    assert old != new and dest.read_text(encoding="utf-8") == new
    assert list(dest.parent.iterdir()) == [dest]
    assert capsys.readouterr().out == ""
    if os.name != "nt":
        assert dest.stat().st_mode & 0o777 == 0o600
        link = out / "alias"
        link.symlink_to(dest.parent, target_is_directory=True)
        with pytest.raises(ValueError):
            bridge._token(True, link)


@pytest.mark.parametrize("name,args,result", [
    ("list_windows", {}, {}), ("get_state", ROLE, []), ("screenshot_som", ROLE, "private"),
])
def test_mcp_closed_result_type(name, args, result):
    client = Mock()
    client.call.return_value = result
    response = mcp._call(client, dict(name=name, arguments=args))
    assert response == {"isError": True, "content": [{"type": "text", "text": "BRIDGE_ERROR"}]}


def test_png_validation_runs_without_asserts(monkeypatch):
    monkeypatch.setattr(capture, "_clean_png", lambda data: b"")
    with pytest.raises(ValueError, match="UNSANITIZED_PNG"):
        som.clean_png(np.zeros((12, 12, 3), np.uint8))


def test_hard_timeout_and_no_late_input(agent, monkeypatch):
    assert bridge.TOOL_TIMEOUT == 15.0
    monkeypatch.setattr(bridge, "TOOL_TIMEOUT", .08)
    release = threading.Event()
    agent.desktop.windows = lambda: (release.wait(3), [agent.desktop.window])[1]
    with pytest.raises(BridgeError, match="UIA_TIMEOUT"):
        agent.call("press_hotkey", {"combo": "Tab"})
    assert agent.paused.is_set() and not release.is_set()
    release.set()
    with pytest.raises(BridgeError, match="UIA_TIMEOUT"):
        agent.pending.result(timeout=2)
    assert not agent.desktop.events


def test_trace_closed_both_outcomes_and_unknown_tool(agent):
    sid = _shot(agent)
    _click(agent, sid)
    agent.call("type_text", {"text": "PRIVATE"})
    agent.call("record_benchmark_step", dict(app="dibix", step="01", event="start", notes_token="SECRET"))
    for tool, args in [("MALICIOUS_TOOL", {}), (["INVALID"], {}),
                       ("yield_to_user", dict(reason_code="MANUAL_REASON", hint_vi="PRIVATE_HINT"))]:
        with pytest.raises(BridgeError):
            agent.call(tool, args)
    data = (agent.bench.out / "session_trace.jsonl").read_text(encoding="utf-8")
    rows = list(map(json.loads, data.splitlines()))
    assert len(rows) == 7
    assert all(set(row) == {"seq", "ts_utc", "app", "step", "tool", "ok", "error_code", "latency_ms",
                            "element_count", "screen_changed", "assistance"} for row in rows)
    assert not any(word in data for word in ("MALICIOUS_TOOL", "PRIVATE", sid, "SECRET", "MANUAL_REASON",
                                              "Design", "bbox", "snapshot_id", "hint_vi", "reason_code"))
    assert rows[1]["screen_changed"] is False and rows[1]["ok"]
    assert rows[4]["tool"] is rows[5]["tool"] is None
    assert rows[-1]["error_code"] == "YIELDED" and rows[-1]["assistance"] == "human_assisted"
    assert supervisor._trace(agent.bench.out) == rows


def test_trace_io_failure_pauses_permanently(agent, monkeypatch):
    with monkeypatch.context() as ctx:
        ctx.setattr(bridge, "validate_clean_nested_payload", Mock(side_effect=ValueError()))
        with pytest.raises(BridgeError, match="BENCHMARK_FAILED"):
            agent.call("list_windows", {})
    agent.resume()
    assert agent.reason == "BENCHMARK_FAILED" and agent.paused.is_set()
    with pytest.raises(BridgeError, match="YIELDED"):
        agent.call("press_hotkey", {"combo": "Tab"})
    assert not agent.desktop.events


@pytest.mark.skipif(os.name == "nt", reason="symlink privilege required")
def test_trace_symlink_fail_closed(agent):
    victim = agent.bench.out / "victim"
    victim.write_bytes(b"")
    (agent.bench.out / "session_trace.jsonl").symlink_to(victim)
    with pytest.raises(BridgeError, match="BENCHMARK_FAILED"):
        agent.call("list_windows", {})
    assert agent.paused.is_set() and not victim.read_bytes()


def _report_session(agent):
    out = agent.bench.out
    agent.call("record_benchmark_step", dict(app="dibix", step="01", event="start"))
    agent.call("record_benchmark_step", dict(app="dibix", step="01", event="inventory", detail="missing"))
    agent.call("record_benchmark_step", dict(app="dibix", step="01", event="friction", detail="P1"))
    _click(agent, _shot(agent))
    (out / "dibix.csv").write_text("step,dibix_seconds\n01,3\n", encoding="utf-8")
    (out / "timings.csv").write_text("step,dibix_seconds,bsr_seconds,notes\n01,3,4,qa_ok\n", encoding="utf-8")
    return out


@pytest.mark.parametrize("file,data", [
    ("timings.csv", b"step,dibix_seconds,bsr_seconds,notes\n01,3,4,PatientName\n"),
    ("timings.csv", b"step,dibix_seconds,bsr_seconds,notes\n01,3,nan,\n"),
    ("dibix.csv", b"step,dibix_seconds,extra\n01,3,4\n"),
    ("dibix.csv", b"step,dibix_seconds\n01,3\n01,3\n"),
    ("dibix.csv", b"step,dibix_seconds\n01,5\n"),
    ("ui_inventory.json", b'[{"step":"01","app":"dibix","detail":"missing","assistance":"agent_driven","x":1}]'),
    ("doctor_friction_log.json", b'[{"step":1,"app":"dibix","detail":"P1","assistance":"agent_driven"}]'),
    ("session_trace.jsonl", b'{"app":"dibix","app":"bsr"}\n'),
    ("benchmark_report.json", b'{"notes":"PatientName"}'),
    ("benchmark_report.json", b'{"unknown":42}'),
])
def test_report_invalid_inputs_never_echo(agent, file, data, monkeypatch, capsys):
    monkeypatch.setattr(supervisor, "check_isolation", lambda: None)
    monkeypatch.delenv(protocol.TOKEN_ENV, raising=False)
    out = _report_session(agent)
    (out / file).write_bytes(data)
    assert supervisor.main(["--out-dir", str(out)]) == 2
    assert capsys.readouterr().err == "INVALID_OUTPUT\n" and not (out / supervisor.DOSSIER).exists()


@pytest.mark.parametrize("key,value", [("tool", "USER_TEXT"), ("seq", True), ("ok", 1), ("ts_utc", "PatientName"),
                                       ("error_code", "OTHER"), ("latency_ms", True), ("extra", "PHI")])
def test_report_closed_trace_and_summary(agent, key, value):
    out = _report_session(agent)
    supervisor.build(out)
    path = out / supervisor.DOSSIER
    text = path.read_text(encoding="utf-8")
    assert "| 01 | dibix | 3.0 | 1 |" in text and "| 01 | bsr | 4.0 |" in text
    assert "| 01 | dibix | 0 | 1 | 0 | 0 | 1 | 0 |" in text
    assert "qa_ok" not in text and str(out) not in text and "09 | bsr | NA" in text
    trace = out / "session_trace.jsonl"
    lines = trace.read_bytes().splitlines()
    lines[0] = json.dumps(dict(json.loads(lines[0]), **{key: value})).encode("utf-8")
    trace.write_bytes(b"\n".join(lines))
    with pytest.raises(ValueError):
        supervisor.build(out)
    assert path.read_text(encoding="utf-8") == text


def test_supervisor_denies_token(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv(protocol.TOKEN_ENV, TOKEN)
    monkeypatch.setattr(supervisor, "check_isolation", lambda: None)
    assert supervisor.main(["--out-dir", str(tmp_path)]) == 2
    assert capsys.readouterr().err == "POLICY_DENIED\n"
