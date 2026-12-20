"""Interactive Windows QA bridge. Run in a supervised RDP console, with phantom data only."""
from __future__ import annotations

import base64
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from contextlib import redirect_stderr, redirect_stdout, suppress
from contextvars import ContextVar
import ctypes as ct
from ctypes import wintypes as wt
from dataclasses import dataclass
from datetime import datetime, timezone
import hmac
from http.server import BaseHTTPRequestHandler, HTTPServer
import io
import json
import os
from pathlib import Path, PureWindowsPath
import re
import secrets
import socket
import struct
import sys
import threading
import time

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.win_doctor_agent import (
    APPS, ERRORS, LOOPBACK, PROTOCOL, STEPS, TOKEN_ENV, TOOLS, VERSION, BridgeError, Parser, approval, arguments,
    check_token, folded,
)
from ivn.phi_f06_guard import (
    has_dicom_numeric_tag, has_explicit_phi_text, validate_clean_nested_payload, validate_pseudonymous_id,
)

TOOL_TIMEOUT = 15.0
_deadline = ContextVar("tool_deadline", default=float("inf"))


def _check_deadline():
    if time.monotonic() >= _deadline.get():
        raise BridgeError("UIA_TIMEOUT")


def _dpi(dll):
    with suppress(AttributeError, OSError):
        if dll.user32.SetProcessDpiAwarenessContext(ct.c_void_p(-4)):
            return
    with suppress(AttributeError, OSError):
        if dll.shcore.SetProcessDpiAwareness(2) == 0:
            return
    if not dll.user32.SetProcessDPIAware():
        raise BridgeError("INPUT_FAILED")


def _rect(rect):
    return (rect.left, rect.top, rect.right, rect.bottom)


def _inside(point, rect):
    return rect[0] <= point[0] < rect[2] and rect[1] <= point[1] < rect[3]


def _corner(point):
    return _inside(point, (0, 0, 8, 8))


def _auth(name, password=False):
    if password or re.search(
        r"\b(?:log[ -]?in|sign[ -]?in|pass ?word|pass ?code|2 ?fa|mfa|captcha|re ?captcha|licen[sc]e|"
        r"two[ -]factor|verification code|dang nhap|mat khau|xac thuc|ban quyen|"
        r"credit\s*card|cvv|deduct\s*(?:1\s*)?export|exports\s*remaining)\b", folded(name)
    ):
        raise BridgeError("AUTH_SURFACE_BLOCKED")


def _redact(name):
    if has_explicit_phi_text(name) or has_dicom_numeric_tag(name):
        return "[REDACTED]"
    return re.sub(r"\d{4,}", "[NUM]", name)[:64]


class Automation:
    """One COM apartment, owned by the bridge's single worker."""

    com_error = ()

    def __init__(self):
        from comtypes import COMError

        self.com_error = COMError
        try:
            import comtypes.client as client

            self._configure(client)
        except COMError:
            raise BridgeError("UIA_TIMEOUT") from None

    def _configure(self, client):
        api = client.GetModule("UIAutomationCore.dll")
        self.api = api
        try:
            self.uia = client.CreateObject(api.CUIAutomation8, interface=api.IUIAutomation2)
            self.uia.ConnectionTimeout = 2000
            self.uia.TransactionTimeout = 2000
        except (AttributeError, OSError):
            self.uia = client.CreateObject(api.CUIAutomation, interface=api.IUIAutomation)
        self.cache = self.uia.CreateCacheRequest()
        condition = self.uia.CreatePropertyCondition(api.UIA_IsPasswordPropertyId, True)
        for name in ("Button", "CheckBox", "ComboBox", "Edit", "Hyperlink", "ListItem", "MenuItem",
                     "RadioButton", "ScrollBar", "Slider", "Spinner", "TabItem", "Text", "TreeItem",
                     "Custom", "DataItem", "Document", "SplitButton", "Window", "TitleBar"):
            control = getattr(api, "UIA_" + name + "ControlTypeId")
            condition = self.uia.CreateOrCondition(
                condition, self.uia.CreatePropertyCondition(api.UIA_ControlTypePropertyId, control))
        self.interactive_cond = condition
        for prop in (api.UIA_NamePropertyId, api.UIA_BoundingRectanglePropertyId,
                     api.UIA_IsPasswordPropertyId, api.UIA_IsOffscreenPropertyId, api.UIA_ControlTypePropertyId):
            self.cache.AddProperty(prop)

    def elements(self, hwnd, limit):
        try:
            return self._elements(hwnd, limit)
        except self.com_error:
            raise BridgeError("UIA_TIMEOUT") from None

    def _elements(self, hwnd, limit):
        deadline = time.monotonic() + 2.0
        root = self.uia.ElementFromHandle(hwnd)
        condition = getattr(self, "interactive_cond", None) or self.uia.CreateTrueCondition()
        entries = root.FindAllBuildCache(self.api.TreeScope_Descendants, condition, self.cache)
        rows = []
        for index in range(min(entries.Length if entries else 0, limit, 80)):
            if time.monotonic() >= deadline:
                raise BridgeError("UIA_TIMEOUT")
            item = entries.GetElement(index)
            if item.CachedIsOffscreen:
                continue
            name = item.CachedName or ""
            _auth(name, item.CachedIsPassword)
            if item.CachedControlType in (self.api.UIA_WindowControlTypeId, self.api.UIA_TitleBarControlTypeId):
                continue
            rows.append((name, _rect(item.CachedBoundingRectangle)))
        if time.monotonic() >= deadline:
            raise BridgeError("UIA_TIMEOUT")
        return rows

    def inspect(self, hwnd, point=None, *, clinical=True, enter=False, expected=None, live=False):
        try:
            return self._inspect(hwnd, point, clinical, enter, expected)
        except self.com_error:
            raise BridgeError("MODAL_OR_OCCLUDED_WINDOW") from None

    def _inspect(self, hwnd, point, clinical, enter, expected):
        root = self.uia.ElementFromHandle(hwnd)
        item = (self.uia.GetFocusedElement() if point is None
                else self.uia.ElementFromPoint(self.api.tagPOINT(*point)))
        if not item or item.CurrentProcessId != root.CurrentProcessId:
            raise BridgeError("MODAL_OR_OCCLUDED_WINDOW")
        if enter and item.CurrentControlType not in {50004, 50016, 50003}:
            raise BridgeError("CLINICAL_APPROVAL_FORBIDDEN")
        bbox = _rect(item.CurrentBoundingRectangle)
        for depth in range(4):
            name = item.CurrentName or ""
            _auth(name, item.CurrentIsPassword)
            if clinical and approval(name):
                raise BridgeError("CLINICAL_APPROVAL_FORBIDDEN")
            if depth == 3 or self.uia.CompareElements(item, root):
                break
            item = self.uia.RawViewWalker.GetParentElement(item)
            if not item:
                break
        if expected is not None and max(abs(a - b) for a, b in zip(bbox, expected["bbox"])) > 6:
            raise BridgeError("STALE_SNAPSHOT")
        return bbox


class _Mouse(ct.Structure):
    _fields_ = [("dx", wt.LONG), ("dy", wt.LONG), ("data", wt.DWORD), ("flags", wt.DWORD),
                ("time", wt.DWORD), ("extra", ct.c_size_t)]


class _Key(ct.Structure):
    _fields_ = [("vk", wt.WORD), ("scan", wt.WORD), ("flags", wt.DWORD),
                ("time", wt.DWORD), ("extra", ct.c_size_t)]


class _Payload(ct.Union):
    _fields_ = [("mouse", _Mouse), ("key", _Key)]


class _Input(ct.Structure):
    _fields_ = [("kind", wt.DWORD), ("data", _Payload)]


def _prototype(function, result, *args):
    function.restype, function.argtypes = result, args
    return function


class WinDesktop:
    """Win32 adapter. No window captions or COM objects cross this boundary."""

    def __init__(self, dll):
        self.user, self.kernel, self.gdi = u, k, g = dll.user32, dll.kernel32, dll.gdi32
        h, i, p, d = ct.c_void_p, ct.c_int, ct.c_void_p, wt.DWORD
        self.enum_proc = ct.WINFUNCTYPE(wt.BOOL, h, wt.LPARAM)
        for fn, result, params in (
            (u.OpenInputDesktop, h, [d, i, d]), (u.CloseDesktop, i, [h]),
            (u.GetForegroundWindow, h, []), (u.SetForegroundWindow, i, [h]),
            (u.IsWindowVisible, i, [h]), (u.IsIconic, i, [h]), (u.GetWindow, h, [h, d]),
            (u.WindowFromPoint, h, [wt.POINT]), (u.GetAncestor, h, [h, d]),
            (u.GetWindowThreadProcessId, d, [h, p]), (u.GetClassNameW, i, [h, wt.LPWSTR, i]),
            (u.GetWindowTextW, i, [h, wt.LPWSTR, i]), (u.EnumWindows, i, [self.enum_proc, wt.LPARAM]),
            (u.GetCursorPos, i, [p]), (u.SetCursorPos, i, [i, i]), (u.GetAsyncKeyState, ct.c_short, [i]),
            (u.SendInput, d, [d, p, i]), (u.GetDC, h, [h]), (u.ReleaseDC, i, [h, h]),
            (k.OpenProcess, h, [d, i, d]), (k.CloseHandle, i, [h]),
            (k.QueryFullProcessImageNameW, i, [h, d, wt.LPWSTR, p]),
            (dll.advapi32.OpenProcessToken, i, [h, d, p]),
            (dll.advapi32.GetTokenInformation, i, [h, i, p, d, p]),
            (dll.dwmapi.DwmGetWindowAttribute, i, [h, d, p, d]),
            (g.CreateCompatibleDC, h, [h]), (g.DeleteDC, i, [h]), (g.DeleteObject, i, [h]),
            (g.CreateCompatibleBitmap, h, [h, i, i]), (g.SelectObject, h, [h, h]),
            (g.BitBlt, i, [h, i, i, i, i, h, i, i, d]), (g.GetDIBits, i, [h, h, d, d, p, p, d]),
        ):
            _prototype(fn, result, *params)
        self.advapi, self.dwm = dll.advapi32, dll.dwmapi
        self.uia = None
        if not self.unlocked():
            raise BridgeError("DESKTOP_LOCKED")
        try:
            self.uia = Automation()
        except (ImportError, AttributeError, OSError, TypeError, BridgeError):
            print("observe_only", file=sys.stderr)

    @staticmethod
    def allow_window(win):
        return win["app_role"] in APPS and win["exe_name"].casefold() in {
            exe.casefold() for exe in APPS[win["app_role"]]}

    in_kill_corner = staticmethod(_corner)

    def unlocked(self):
        desk = self.user.OpenInputDesktop(0, False, 0x0101)
        if not desk:
            return False
        self.user.CloseDesktop(desk)
        return True

    def _process(self, hwnd):
        pid = wt.DWORD()
        self.user.GetWindowThreadProcessId(hwnd, ct.byref(pid))
        process = self.kernel.OpenProcess(0x1000, False, pid)
        if not process:
            return None
        token = wt.HANDLE()
        try:
            name, size = ct.create_unicode_buffer(32768), wt.DWORD(32768)
            if not self.kernel.QueryFullProcessImageNameW(process, 0, name, ct.byref(size)):
                return None
            exe = PureWindowsPath(name.value).name
            for role, files in APPS.items():
                if any(exe.casefold() == f.casefold() for f in files):
                    elevated = wt.DWORD()
                    known = (self.advapi.OpenProcessToken(process, 8, ct.byref(token))
                             and self.advapi.GetTokenInformation(token, 20, ct.byref(elevated),
                                                               ct.sizeof(elevated), ct.byref(size)))
                    return role, exe, not known or bool(elevated.value)
        finally:
            if token:
                self.kernel.CloseHandle(token)
            self.kernel.CloseHandle(process)
        return None

    def windows(self):
        handles = []

        @self.enum_proc
        def collect(hwnd, unused):
            if self.user.IsWindowVisible(hwnd):
                handles.append(hwnd)
            return True

        if not self.user.EnumWindows(collect, 0):
            raise BridgeError("WINDOW_NOT_FOUND")
        for hwnd in handles:
            identity = self._process(hwnd)
            if identity is None:
                continue
            role, exe, elevated = identity
            frame, kind = wt.RECT(), ct.create_unicode_buffer(256)
            if (self.dwm.DwmGetWindowAttribute(hwnd, 9, ct.byref(frame), ct.sizeof(frame))
                    or not self.user.GetClassNameW(hwnd, kind, len(kind))):
                continue
            yield dict(hwnd=hwnd, exe_name=exe, app_role=role, is_elevated=elevated,
                       is_dialog_32770=kind.value == "#32770", rect_px=_rect(frame),
                       is_foreground=hwnd == self.user.GetForegroundWindow())

    def focus(self, hwnd):
        _check_deadline()
        self.user.SetForegroundWindow(hwnd)
        for _ in range(5):
            if self.user.GetForegroundWindow() == hwnd:
                return
            time.sleep(0.03)
        if self.user.GetForegroundWindow() != hwnd:
            raise BridgeError("MODAL_OR_OCCLUDED_WINDOW")

    def visible(self, win, points=()):
        hwnd = win["hwnd"]
        if (hwnd != self.user.GetForegroundWindow() or self.user.IsIconic(hwnd)
                or self.user.GetWindow(hwnd, 4)):  # GW_OWNER: reject owned popups
            return False
        rect = wt.RECT()
        if (self.dwm.DwmGetWindowAttribute(hwnd, 9, ct.byref(rect), ct.sizeof(rect))
                or _rect(rect) != win["rect_px"]):
            raise BridgeError("STALE_SNAPSHOT")
        title = ct.create_unicode_buffer(2048)
        self.user.GetWindowTextW(hwnd, title, len(title))
        _auth(title.value)
        for pt in points:
            hit = self.user.WindowFromPoint(wt.POINT(*pt))
            if not hit or self.user.GetAncestor(hit, 2) != hwnd:  # GA_ROOT
                return False
        return True

    def pixels(self, rect):
        import numpy as np

        x, y, r, b = rect
        w, h = r - x, b - y
        g = self.gdi
        screen = self.user.GetDC(None)
        dc = bitmap = old = None
        try:
            dc = screen and g.CreateCompatibleDC(screen)
            bitmap = dc and g.CreateCompatibleBitmap(screen, w, h)
            old = bitmap and g.SelectObject(dc, bitmap)
            if not old or not g.BitBlt(dc, 0, 0, w, h, screen, x, y, 0x00CC0020):
                raise BridgeError("CAPTURE_FAILED")
            g.SelectObject(dc, old)
            old = None
            header = ct.create_string_buffer(struct.pack("<IiiHH6I", 40, w, -h, 1, 32, *([0] * 6)))
            raw = np.empty((h, w, 4), dtype=np.uint8)
            if g.GetDIBits(dc, bitmap, 0, h, raw.ctypes.data, header, 0) != h:
                raise BridgeError("CAPTURE_FAILED")
            return raw[:, :, :3]
        finally:
            if old:
                g.SelectObject(dc, old)
            if bitmap:
                g.DeleteObject(bitmap)
            if dc:
                g.DeleteDC(dc)
            if screen:
                self.user.ReleaseDC(None, screen)

    def cursor(self):
        p = wt.POINT()
        if not self.user.GetCursorPos(ct.byref(p)):
            raise BridgeError("DESKTOP_LOCKED")
        return p.x, p.y

    def kill_combo(self):
        return all(self.user.GetAsyncKeyState(key) & 0x8000 for key in (0x11, 0x12, 0x7B))

    def move(self, point):
        _check_deadline()
        if _corner(point) or not self.user.SetCursorPos(*point) or self.cursor() != point:
            raise BridgeError("INPUT_FAILED")

    def _send(self, events):
        n = len(events)
        if self.user.SendInput(n, (_Input * n)(*events), ct.sizeof(_Input)) != n:
            raise BridgeError("INPUT_FAILED")

    def mouse(self, *flags, ticks=0, click_count=1):
        if flags not in ((4,), (16,)):
            _check_deadline()
        self._send([_Input(0, _Payload(mouse=_Mouse(0, 0, ticks * 120, flag, 0, 0))) for flag in flags])

    def key(self, combo=None, char=None):
        _check_deadline()
        if char is not None:
            words = struct.iter_unpack("<H", char.encode("utf-16-le"))
            events = [_Key(0, unit, flag, 0, 0) for (unit,) in words for flag in (4, 6)]
        else:
            keys = {"Ctrl": 17, "Shift": 16, "Z": 90, "Y": 89, "A": 65, "Enter": 13, "Escape": 27,
                    "Tab": 9, "Space": 32, "Delete": 46, "Backspace": 8, "Up": 38, "Down": 40,
                    "Left": 37, "Right": 39, "PageUp": 33, "PageDown": 34}
            codes = [keys[key] for key in combo.split("+")]
            events = [_Key(code, 0, flag | int(33 <= code <= 46), 0, 0)
                      for flag, seq in ((0, codes), (2, reversed(codes))) for code in seq]
        self._send([_Input(1, _Payload(key=key)) for key in events])


class Benchmark:
    def __init__(self, out):
        from scripts import bsr_windows_capture as capture

        self.capture = capture
        self.out = capture._output(Path(out))
        self.out.mkdir(parents=True, exist_ok=True)
        self.started = {}
        self.assisted = False
        self.step = None

    def _log(self, app, step, event, detail):
        cap = self.capture
        path = cap._checked(self.out / ("doctor_friction_log.json" if event == "friction" else "ui_inventory.json"))
        rows = json.loads(cap._read(path), object_pairs_hook=cap._unique) if path.exists() else []
        if type(rows) is not list:
            raise BridgeError("BENCHMARK_FAILED")
        rows.append(dict(app=app, step=step, detail=detail,
                         assistance="human_assisted" if self.assisted else "agent_driven"))
        for row in rows:
            if (type(row) is not dict or row.keys() != {"app", "step", "detail", "assistance"}
                    or row["app"] not in APPS or row["step"] not in STEPS
                    or row["detail"] not in PROTOCOL[event] or row["assistance"] not in PROTOCOL["assistance"]):
                raise BridgeError("INVALID_ARGUMENTS")
        validate_clean_nested_payload(rows)
        cap._write(path, cap._json(rows))

    def _timing(self, app, step, event, notes, take_png):
        """Measure both apps identically, excluding PNG encoding and file writes."""
        cap = self.capture
        key = (app, step)
        if app == "dibix":
            path = cap._checked(self.out / "dibix.csv")
            values = cap._dibix_times(path, cap._read(path)) if path.exists() else {}
            recorded = step in values
        else:
            row = cap._load(self.out)["steps"][step]
            recorded = row["elapsed_s"] is not None or row["started_ns"] is not None
        if recorded or (event == "start" and key in self.started):
            raise BridgeError("STEP_ALREADY_RECORDED")
        if event == "start":
            for filename in ("doctor_friction_log.json", "ui_inventory.json"):
                log = cap._checked(self.out / filename)
                if not log.exists():
                    cap._write(log, cap._json([]))
            self.started[key] = (time.monotonic(), notes)
            return
        if key not in self.started:
            raise BridgeError("TIMER_NOT_STARTED")
        start, initial_notes = self.started[key]
        elapsed = time.monotonic() - start
        # The benchmark screens CSV strings for long digit runs, including decimals.
        seconds = cap._seconds(round(elapsed, 3 if elapsed >= 0.001 else 6))
        if app == "dibix":
            values[step] = seconds
            text = "step,dibix_seconds\n" + "".join(f"{s},{values[s]}\n" for s in STEPS if s in values)
            cap._write(path, text.encode("utf-8"))
        else:
            self._bsr(step, seconds, notes or initial_notes, take_png())
        del self.started[key]

    def _bsr(self, step, seconds, notes, png):
        cap = self.capture
        path = cap._checked(self.out / ".tmp_step.png")
        args = ["step", "--out-dir", str(self.out), "--step", step, "--elapsed-s", str(seconds),
                "--screenshot", str(path)]
        if notes:
            args.append("--notes=" + notes)
        stream = path.open("xb")
        try:
            with stream:
                stream.write(png)
            errors = io.StringIO()
            with redirect_stdout(io.StringIO()), redirect_stderr(errors):
                status = cap.main(args)
            if status:
                code = errors.getvalue().strip()
                if code not in ("STEP_ALREADY_RECORDED", "TIMER_NOT_STARTED"):
                    code = "BENCHMARK_FAILED"
                raise BridgeError(code)
        finally:
            path.unlink(missing_ok=True)

    def record(self, take_png, app, step, event, notes_token="", detail=None):
        if notes_token != "":
            try:
                validate_pseudonymous_id(notes_token, max_len=80)
            except ValueError:
                raise BridgeError("INVALID_ARGUMENTS") from None
        try:
            self.capture._output(self.out)
            if event in ("friction", "inventory"):
                self._log(app, step, event, detail)
            elif detail is not None:
                raise BridgeError("INVALID_ARGUMENTS")
            else:
                self._timing(app, step, event, notes_token, take_png)
        except (OSError, ValueError, TypeError, KeyError):
            raise BridgeError("BENCHMARK_FAILED") from None
        self.step = dict(app=app, step=step, event=event)
        return self.step


@dataclass
class Snapshot:
    created: float
    window: dict
    elements: list
    size: tuple


def _samples(rect):
    l, t, r, b = rect
    return [(l + (r - l) * x // 10, t + (b - t) * y // 10)
            for x, y in ((1, 1), (9, 1), (5, 5), (1, 9), (9, 9))]


def _metadata(win):
    return {k: win[k] for k in ("hwnd", "app_role", "exe_name", "is_dialog_32770", "rect_px",
                                 "is_foreground", "is_elevated")}


class Bridge:
    def __init__(self, desktop, out, policy="uia_only", worker=None):
        self.desktop = desktop
        self.bench = Benchmark(out)
        self.out = self.bench.out
        self.worker = worker or ThreadPoolExecutor(max_workers=1)
        self.pending = None
        self.trace_failed = False
        self.seq = 0
        self.policy = policy
        self.snapshots = {}
        self.picks = {}
        self.strikes = 0
        self.last_hash = None
        self.killed = False
        self.paused = threading.Event()
        self.reason = None

    def _yield(self, reason):
        self.reason = reason
        self.bench.assisted = True
        self.snapshots.clear()
        self.paused.set()
        print("YIELDED", reason, file=sys.stderr)

    def resume(self):
        if (self.paused.is_set() and not self.killed and not self.trace_failed
                and (self.pending is None or self.pending.done())):
            self.picks.clear()
            self.strikes = 0
            self.last_hash = self.reason = None
            self.paused.clear()

    def _check(self):
        _check_deadline()
        if self.trace_failed:
            raise BridgeError("YIELDED")
        if self.killed or (self.bench.out / "STOP").exists() or self.desktop.kill_combo():
            self.killed = True
            raise BridgeError("KILLED")
        if not self.desktop.unlocked():
            raise BridgeError("DESKTOP_LOCKED")
        if self.desktop.in_kill_corner(self.desktop.cursor()):
            self.killed = True
            raise BridgeError("KILLED")
        if self.paused.is_set():
            raise BridgeError("YIELDED")

    def _windows(self):
        windows = [_metadata(w) for w in self.desktop.windows() if self.desktop.allow_window(w)]
        frames = {w["hwnd"]: w["rect_px"] for w in windows}
        for sid, snap in list(self.snapshots.items()):
            if (time.monotonic() - snap.created >= 30
                    or frames.get(snap.window["hwnd"]) != snap.window["rect_px"]):
                del self.snapshots[sid]
        return windows

    def _target(self, role=None, hwnd=None, *, focus=False):
        candidates = [w for w in self._windows() if (not role or role == w["app_role"])
                      and (hwnd is None or hwnd == w["hwnd"])]
        win = next((w for w in candidates if w["is_foreground"]), None)
        if win is None and focus and candidates:
            win = next((w for w in candidates if not w["is_dialog_32770"]), candidates[0])
        if win is None:
            if focus:
                raise BridgeError("WINDOW_NOT_FOUND")
            raise BridgeError("MODAL_OR_OCCLUDED_WINDOW")
        if win["is_elevated"]:
            raise BridgeError("TARGET_ELEVATED")
        if win["is_dialog_32770"]:
            raise BridgeError("MODAL_OR_OCCLUDED_WINDOW")
        self.app = win["app_role"]
        if not focus:
            self._visible(win)
        return win

    def _visible(self, win, points=()):
        self._check()
        rect = win["rect_px"]
        if (rect[0] >= rect[2] or rect[1] >= rect[3]
                or any(not _inside(p, rect) for p in points)
                or not self.desktop.visible(win, [*_samples(rect), *points])):
            raise BridgeError("MODAL_OR_OCCLUDED_WINDOW")

    def _tree(self, win, limit=80):
        uia = self.desktop.uia
        if not uia:
            return []
        self._visible(win)
        uia.inspect(win["hwnd"], clinical=False)
        elements = []
        # A caller's smaller display limit must not hide a password or login surface.
        for name, bbox in uia.elements(win["hwnd"], 80):
            _auth(name)
            if len(elements) < limit and bbox[0] < bbox[2] and bbox[1] < bbox[3]:
                elements.append(dict(element_id=len(elements) + 1, name=_redact(name), bbox=bbox))
        self._visible(win)
        self.element_count = len(elements)
        return elements

    def _pixels(self, win):
        self._visible(win)
        pixels = self.desktop.pixels(win["rect_px"])
        self._visible(win)
        return pixels

    def _evidence(self):
        from scripts.win_doctor_agent.som_annotator import clean_png

        win = self._target("bsr")
        self._tree(win)
        return clean_png(self._pixels(win))

    def _observe(self, name, args):
        from scripts.win_doctor_agent import som_annotator as som

        win = self._target(args["app_role"])
        elements = self._tree(win, args.get("max_elements", 80))
        available = bool(self.desktop.uia)
        result = dict(window=win, uia_available=available, observe_only=not available,
                      elements=elements, step=self.bench.step, kill_switch="ARMED")
        if name == "get_state":
            return result
        rect = win["rect_px"]
        size = som.compute_downscale_size(rect[2] - rect[0], rect[3] - rect[1], args["max_width"])
        if win["app_role"] == "dibix" or self.policy == "operator_som_allowed":
            png, size = som.annotate(self._pixels(win), rect, elements, args["grid_3d"], args["max_width"])
            result["png_base64"] = base64.b64encode(png).decode("ascii")
        snapshot_id = secrets.token_urlsafe(18)
        if len(self.snapshots) >= 8:
            del self.snapshots[next(iter(self.snapshots))]
        self.snapshots[snapshot_id] = Snapshot(time.monotonic(), win, elements, size)
        result.update(snapshot_id=snapshot_id, size_px=size, grid="A1..H8" if args["grid_3d"] else None)
        return result

    def _resolve(self, sid):
        snap = self.snapshots.get(sid)
        if not snap or time.monotonic() - snap.created >= 30:
            self.snapshots.pop(sid, None)
            raise BridgeError("STALE_SNAPSHOT")
        win = self._target(snap.window["app_role"], snap.window["hwnd"])
        if sid not in self.snapshots or win["rect_px"] != snap.window["rect_px"]:
            self.snapshots.pop(sid, None)
            raise BridgeError("STALE_SNAPSHOT")
        return snap

    def _guard(self, win, points=(), expected=None, clinical=True, enter=False):
        self._visible(win, points)
        uia = self.desktop.uia
        if not uia:
            raise BridgeError("UIA_REQUIRED_FOR_INPUT")
        uia.inspect(win["hwnd"], clinical=clinical, enter=enter, live=True)
        for point in points:
            if self.desktop.in_kill_corner(point):
                raise BridgeError("INPUT_FAILED")
            uia.inspect(win["hwnd"], point, expected=expected)
        self._visible(win, points)
        self._check()

    def _pick(self, win, point):
        key = (win["hwnd"], point)
        self.picks[key] = self.picks.get(key, 0) + 1
        if self.picks[key] > 2:
            raise BridgeError("STUCK_OR_PRECISION_PICK")

    def _pointer(self, name, args, snap):
        from scripts.win_doctor_agent.som_annotator import to_phys

        win, rect = snap.window, snap.window["rect_px"]
        device = self.desktop
        element = None
        if name == "click_element":
            index = args["element_id"] - 1
            if index >= len(snap.elements):
                raise BridgeError("STALE_SNAPSHOT")
            element = snap.elements[index]
            if approval(element["name"]):
                raise BridgeError("CLINICAL_APPROVAL_FORBIDDEN")
            bbox = element["bbox"]
            start = ((bbox[0] + bbox[2]) // 2, (bbox[1] + bbox[3]) // 2)
        elif name == "drag_xy":
            start = to_phys((args["x1"], args["y1"]), rect, snap.size)
        else:
            start = to_phys((args["x"], args["y"]), rect, snap.size, args.get("coord_space", "som"))
        points = [start]
        if name == "drag_xy":
            end = to_phys((args["x2"], args["y2"]), rect, snap.size)
            points.append(end)
        self._guard(win, points, element)
        if name in ("click_xy", "drag_xy"):
            self._pick(win, start)
        device.move(start)
        self._guard(win, points, element)
        if device.cursor() != start:
            raise BridgeError("INPUT_FAILED")
        if name == "scroll":
            device.mouse(0x0800, ticks=args["ticks"])
            return
        down, up = (8, 16) if args["button"] == "right" else (2, 4)
        if name != "drag_xy":
            device.mouse(down, up)
            if args["button"] == "double":
                self._guard(win, points, element)
                if device.cursor() != start:
                    raise BridgeError("INPUT_FAILED")
                device.mouse(down, up, click_count=2)
            return
        duration = args["duration_ms"] / 1000
        steps = max(1, round(duration * 60))
        device.mouse(down)
        try:
            began = time.monotonic()
            for i in range(1, steps + 1):
                time.sleep(max(0, began + duration * i / steps - time.monotonic()))
                point = tuple(round(a + (b - a) * i / steps) for a, b in zip(start, end))
                self._visible(win, [point])
                if self.desktop.in_kill_corner(point):
                    raise BridgeError("INPUT_FAILED")
                self._check()
                device.move(point)
            self._guard(win, [end])
        finally:
            # Never leave the operator holding a synthetic mouse button.
            device.mouse(up)

    def _keyboard(self, name, args, win):
        if name == "press_hotkey":
            self._guard(win, clinical=args["combo"] in ("Enter", "Space"), enter=args["combo"] == "Enter")
            self.desktop.key(combo=args["combo"])
            return
        text = args["text"]
        if not text.isprintable() or has_explicit_phi_text(text) or has_dicom_numeric_tag(text):
            raise BridgeError("INVALID_ARGUMENTS")
        if args["clear_first"]:
            for combo in ("Ctrl+A", "Backspace"):
                self._guard(win)
                self.desktop.key(combo=combo)
        for char in text:
            self._guard(win)
            self.desktop.key(char=char)

    def _hash(self, win, after=False):
        from scripts.win_doctor_agent.som_annotator import ahash

        self._tree(win)
        return ahash(self._pixels(win))

    def _input(self, name, args):
        if not self.desktop.uia:
            raise BridgeError("UIA_REQUIRED_FOR_INPUT")
        if name == "focus_window":
            win = self._target(args["app_role"], args.get("hwnd"), focus=True)
            self._check()
            self.desktop.focus(win["hwnd"])
            return self._target(win["app_role"], win["hwnd"])
        snap = self._resolve(args["snapshot_id"]) if "snapshot_id" in args else None
        win = snap.window if snap else self._target()
        before = self._hash(win)
        if snap:
            self._pointer(name, args, snap)
        else:
            self._keyboard(name, args, win)
        after = self._hash(win, after=True)
        self.screen_changed = before != after
        if before != after:
            self.strikes = 0
        else:
            self.strikes = self.strikes + 1 if self.last_hash == (win["hwnd"], before) else 1
        self.last_hash = (win["hwnd"], after)
        if self.strikes >= 3:
            raise BridgeError("STUCK_OR_PRECISION_PICK")
        return {"ok": True}

    def _execute(self, name, args, deadline):
        token = _deadline.set(deadline)
        try:
            self._check()
            if name == "list_windows":
                return self._windows()
            if name in ("get_state", "screenshot_som"):
                return self._observe(name, args)
            if name == "record_benchmark_step":
                return self.bench.record(self._evidence, **args)
            if name == "yield_to_user":
                hint, reason = args["hint_vi"], args["reason_code"]
                if (not hint.isprintable() or has_explicit_phi_text(hint)
                        or not re.fullmatch("[A-Z][A-Z0-9_]*", reason)):
                    raise BridgeError("INVALID_ARGUMENTS")
                print(hint, file=sys.stderr)
                self._yield(reason)
                raise BridgeError("YIELDED")
            if name == "get_protocol":
                raise BridgeError("INVALID_ARGUMENTS")
            return self._input(name, args)
        finally:
            _deadline.reset(token)

    def _trace(self, name, started, code):
        capture = self.bench.capture
        path = capture._checked(self.out / "session_trace.jsonl")
        if not self.seq and path.exists():
            self.seq = len(capture._read(path).splitlines())
        self.seq += 1
        row = dict(seq=self.seq, ts_utc=datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
                   app=self.app if self.app in APPS else None, step=self.step if self.step in STEPS else None,
                   tool=name if type(name) is str and name in TOOLS else None,
                   ok=code is None, error_code=code if code is None or code in ERRORS else "BRIDGE_ERROR",
                   latency_ms=round(max(0, time.monotonic() - started) * 1000, 3),
                   element_count=self.element_count, screen_changed=self.screen_changed,
                   assistance="human_assisted" if self.bench.assisted else "agent_driven")
        validate_clean_nested_payload(row)
        data = (json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
        flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND | getattr(os, "O_NOFOLLOW", 0)
        with os.fdopen(os.open(path, flags, 0o600), "ab", buffering=0) as stream:
            if stream.write(data) != len(data):
                raise OSError

    def call(self, name, values):
        started = time.monotonic()
        deadline = started + TOOL_TIMEOUT
        code = None
        active = self.bench.step or {}
        self.app, self.step = active.get("app"), active.get("step")
        self.element_count = self.screen_changed = None
        try:
            if self.trace_failed or (self.pending is not None and not self.pending.done()):
                raise BridgeError("YIELDED")
            args = arguments(name, values)
            self.app = args.get("app_role", args.get("app", self.app))
            self.step = args.get("step", self.step)
            # Single worker preserves COM ownership. A stalled native call cannot
            # hold the HTTP response open or resume input after its deadline.
            self.pending = self.worker.submit(self._execute, name, args, deadline)
            try:
                result = self.pending.result(timeout=max(0, deadline - time.monotonic()))
            except FutureTimeout:
                raise BridgeError("UIA_TIMEOUT") from None
            if time.monotonic() >= deadline:
                raise BridgeError("UIA_TIMEOUT")
            return result
        except BridgeError as exc:
            code = exc.code
            if exc.code in ("DESKTOP_LOCKED", "MODAL_OR_OCCLUDED_WINDOW", "AUTH_SURFACE_BLOCKED",
                            "STUCK_OR_PRECISION_PICK", "UIA_TIMEOUT"):
                self._yield(exc.code)
            raise
        except Exception:
            code = "BRIDGE_ERROR"
            self._yield(code)
            raise BridgeError(code) from None
        finally:
            try:
                self._trace(name, started, code)
            except Exception:
                self.trace_failed = True
                self._yield("BENCHMARK_FAILED")
                raise BridgeError("BENCHMARK_FAILED") from None


def authorize(peer, headers, token, post=False):
    def single(field):
        values = headers.get_all(field, [])
        return values[0] if len(values) == 1 else ""

    if (peer != LOOPBACK or any(key.lower() in ("origin", "referer") or key.lower().startswith("sec-fetch-")
                               for key in headers)
            or not re.fullmatch(r"(?:127\.0\.0\.1|localhost)(?::[0-9]{1,5})?", single("Host").lower())):
        raise BridgeError("FORBIDDEN")
    if (single("X-IVN-Bridge") != VERSION or not hmac.compare_digest(
            single("Authorization").encode("latin-1"), ("Bearer " + check_token(token)).encode("ascii"))):
        raise BridgeError("UNAUTHORIZED")
    if "Transfer-Encoding" in headers:
        raise BridgeError("INVALID_ARGUMENTS")
    if post:
        size = single("Content-Length")
        if (single("Content-Type").lower() != "application/json"
                or not re.fullmatch("[0-9]{1,5}", size) or not 0 < int(size) <= 65536):
            raise BridgeError("INVALID_ARGUMENTS")
        return int(size)
    return 0


class Handler(BaseHTTPRequestHandler):
    timeout = 5

    def log_message(self, *args):
        pass  # URLs and HTTP headers are never logged.

    def _reply(self, status, value):
        payload = json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_OPTIONS(self):
        self._reply(405, {"error": "METHOD_NOT_ALLOWED"})

    def _handle(self, post):
        try:
            length = authorize(self.client_address[0], self.headers, self.server.token, post)
            bridge = self.server.bridge
            if post and self.path == "/v1/call":
                raw = self.rfile.read(length)
                if len(raw) != length:
                    raise BridgeError("INVALID_ARGUMENTS")
                body = json.loads(raw.decode("utf-8"))
                if type(body) is not dict or set(body) != {"name", "arguments"}:
                    raise BridgeError("INVALID_ARGUMENTS")
                result = bridge.call(body["name"], body["arguments"])
            elif not post and self.path == "/v1/health":
                bridge.call("list_windows", {})
                result = {"version": VERSION, "uia_available": bool(bridge.desktop.uia),
                          "bsr_vision_policy": bridge.policy}
            else:
                raise BridgeError("NOT_FOUND")
            self._reply(200, {"result": result})
        except BridgeError as exc:
            status = {"FORBIDDEN": 403, "UNAUTHORIZED": 401, "NOT_FOUND": 404, "KILLED": 423,
                      "YIELDED": 423, "INVALID_ARGUMENTS": 400}.get(exc.code, 409)
            self._reply(status, {"error": exc.code})
        except (ValueError, TypeError, RecursionError):
            self._reply(400, {"error": "INVALID_ARGUMENTS"})

    def do_GET(self):
        self._handle(False)

    def do_POST(self):
        self._handle(True)


def server(bridge, port, token):
    check_token(token)
    httpd = HTTPServer((LOOPBACK, port), Handler, bind_and_activate=False)
    httpd.allow_reuse_address = False
    try:
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            httpd.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        httpd.server_bind()
        httpd.server_activate()
    except Exception:
        httpd.server_close()
        raise
    httpd.bridge = bridge
    httpd.token = token
    return httpd


def _console(bridge):
    while True:
        bridge.paused.wait()
        if bridge.trace_failed or bridge.killed:
            break
        try:
            if input("Press Enter here to resume QA. ") == "":
                bridge.resume()
        except (EOFError, OSError):
            break


def _policy(policy, reference):
    if policy == "uia_only":
        return policy
    if (policy != "operator_som_allowed" or not sys.stdin.isatty() or not sys.stdout.isatty()
            or not reference or not reference.strip() or not reference.isprintable()
            or input("Owner decision " + reference + " | Type YES-PHANTOM to allow BSR pixels: ") != "YES-PHANTOM"):
        raise BridgeError("POLICY_DENIED")
    return policy


def _token(save, folder=None):
    existing = os.environ.get(TOKEN_ENV)
    token = check_token(existing) if existing is not None else secrets.token_urlsafe(32)
    if save:
        from scripts import bsr_windows_capture as capture
        from ivn.atomic_io import atomic_replace_with_retry

        folder = capture._output(folder if folder is not None else Path(os.environ["LOCALAPPDATA"]) / "DIBIX_QA")
        folder.mkdir(mode=0o700, parents=True, exist_ok=True)
        dest = capture._checked(folder / "bridge.token")
        tmp = capture._checked(folder / (secrets.token_hex(16) + ".tmp"))
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0), 0o600)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                stream.write(token)
            atomic_replace_with_retry(tmp, capture._checked(dest))
        finally:
            tmp.unlink(missing_ok=True)
    elif existing is None:
        print(token, flush=True)
    return token


def main(argv=None):
    if sys.platform == "win32":
        _dpi(ct.windll)
    else:
        print("WINDOWS_CONSOLE_REQUIRED", file=sys.stderr)
        return 2
    parser = Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--port", type=int, default=18765)
    parser.add_argument("--save-token", action="store_true")
    parser.add_argument("--bsr-vision-policy", choices=("uia_only", "operator_som_allowed"), default="uia_only")
    parser.add_argument("--owner-decision-ref")
    args = parser.parse_args(argv)
    try:
        if (args.out_dir / "STOP").exists():
            raise BridgeError("KILLED")
        if not sys.stdin.isatty() or not sys.stdout.isatty():
            raise BridgeError("WINDOWS_CONSOLE_REQUIRED")
        if not 1 <= args.port <= 65535:
            raise BridgeError("INVALID_ARGUMENTS")
        worker = ThreadPoolExecutor(max_workers=1)
        desktop = worker.submit(WinDesktop, ct.windll).result()
        policy = _policy(args.bsr_vision_policy, args.owner_decision_ref)
        bridge = Bridge(desktop, args.out_dir, policy, worker)
        with server(bridge, args.port, _token(args.save_token)) as httpd:
            threading.Thread(target=_console, args=(bridge,), daemon=True).start()
            httpd.serve_forever()
    except KeyboardInterrupt:
        return 0
    except BridgeError as exc:
        print(exc.code, file=sys.stderr)
        return 2
    except (EOFError, OSError, ValueError, KeyError):
        print("BRIDGE_ERROR", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
