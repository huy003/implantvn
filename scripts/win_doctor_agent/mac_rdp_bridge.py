"""Operator-only, local Windows App bridge. Requires macOS 14+, CLT and a visible RDP canvas."""
from __future__ import annotations

import base64
from contextlib import ExitStack
import ctypes as ct
from ctypes.util import find_library
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
import tempfile
import threading
import time

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts import bsr_windows_capture as capture
from scripts.win_doctor_agent import APPS, TOKEN_ENV, BridgeError, Parser, approval, folded
from scripts.win_doctor_agent import win_desktop_bridge as shared

RDP_BUNDLE_IDS = frozenset({"com.microsoft.rdc.macos"})
_BSR_MARKERS = r"\b(?:blue\s*sky(?:\s*plan)?[0-9]*|bsr|bsp|bsp4|blueskybio)\b"
_DIBIX = r"\b(?:hud\b.*\bbuoc [1-9]/9\b|dibix studio\b|dithabi\b)"
_NUMBER = re.compile(r"^-?[0-9]{1,4}([.,][0-9]{1,3})?$")
_OCCLUDED = "MODAL_OR_OCCLUDED_WINDOW"
_CHORD = 0x40000 | 0x80000 | 0x20000
_LOCKED = {"com.apple.loginwindow", "com.apple.ScreenSaver.Engine", "com.apple.ScreenSaverEngine"}


def _role(rows):
    labels = " ".join(folded(name.casefold()) for name, _ in rows)
    if re.search(_BSR_MARKERS, labels):
        return "bsr"
    if re.search(_DIBIX, labels):
        return "dibix"
    raise BridgeError(_OCCLUDED)


def _center(box):
    return ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)


def _distance(p, box):
    return math.hypot(max(box[0] - p[0], 0, p[0] - box[2]), max(box[1] - p[1], 0, p[1] - box[3]))


def _zones(box, boxes):
    x, y, r, b = box
    h = b - y
    left, right, up, down = x - 4*h, r + 4*h, y - h, b + h
    for l, t, u, v in boxes:
        if t < b and v > y:
            if u <= x:
                left = max(left, u)
            if l >= r:
                right = min(right, l)
        if l < r and u > x:
            if v <= y:
                up = max(up, (y + v) / 2)
            if t >= b:
                down = min(down, (b + t) / 2)
    pad = max(4, h / 4)
    return (left, up, right, down), (x - pad, y - pad, r + pad, b + pad)


def _review_cell(point, rows):
    """The lower-left button can lose its label. Missing axes stay conservatively blocked."""
    names = ("bat dau ra soat", "danh dau da sua", "tu choi")
    anchors = {folded(name): box for name, box in rows if folded(name) in names}
    if len(anchors) < 2:
        return False
    first, edit, reject = (anchors.get(label) for label in names)
    h = max(b - y for _, y, _, b in anchors.values())
    x, y = point
    if first:
        cx, _ = _center(first)
        half = max(4*h, (first[2] - first[0]) / 2 + h)
        if edit or reject:
            half = max(half, abs(_center(edit or reject)[0] - cx) / 2)
        in_column = abs(x - cx) <= half
    else:
        in_column = x < min(edit[0], reject[0])
    if reject:
        in_row = reject[1] - h <= y <= reject[3] + h
    else:
        in_row = max(first[3], edit[3]) <= y <= max(first[3], edit[3]) + 4*h
    return in_column and in_row


def _guard_point(rows, point, role, expected):
    if not rows:
        raise BridgeError(_OCCLUDED)
    boxes = [box for _, box in rows]
    nearest = min(_distance(point, box) for box in boxes)
    for name, box in rows:
        if approval(name) and (_distance(point, box) == nearest or any(
                _distance(point, zone) == 0 for zone in _zones(box, boxes))):
            raise BridgeError("CLINICAL_APPROVAL_FORBIDDEN")
    if role == "dibix" and _review_cell(point, rows):
        raise BridgeError("CLINICAL_APPROVAL_FORBIDDEN")
    if expected is not None:
        old = expected["bbox"]
        if not any(folded(name) == folded(expected["name"]) and
                   math.dist(_center(box), _center(old)) <= min(old[3]-old[1], box[3]-box[1]) / 2
                   for name, box in rows):
            raise BridgeError("STALE_SNAPSHOT")


# One request per process. Binary payload is optional and follows a single JSON line.
# A hash-only request can never emit an image. Recheck the role in the helper before
# releasing even a DIBIX frame, since the guest may have switched apps mid-request.
_SWIFT = r"""
import AppKit
import Carbon
import ScreenCaptureKit
import Vision

func fail(_ code: Int32) -> Never { exit(code) }
func layoutOK() -> Bool {
    guard let source = TISCopyCurrentKeyboardInputSource()?.takeRetainedValue(),
          let key = TISGetInputSourceProperty(source, kTISPropertyInputSourceID) else { return false }
    let name = Unmanaged<CFString>.fromOpaque(key).takeUnretainedValue() as String
    return ["com.apple.keylayout.ABC", "com.apple.keylayout.US"].contains(name)
}
func render(_ image: CGImage, _ w: Int, _ h: Int, gray: Bool) -> Data {
    let n = gray ? 1 : 4
    var bytes = Data(count: w*h*n)
    bytes.withUnsafeMutableBytes { raw in
        let flags = gray ? CGImageAlphaInfo.none.rawValue :
            CGBitmapInfo.byteOrder32Little.rawValue | CGImageAlphaInfo.premultipliedFirst.rawValue
        let space = gray ? CGColorSpaceCreateDeviceGray() : CGColorSpaceCreateDeviceRGB()
        guard let ctx = CGContext(data: raw.baseAddress, width: w, height: h, bitsPerComponent: 8,
                                  bytesPerRow: w*n, space: space, bitmapInfo: flags) else { fail(3) }
        ctx.interpolationQuality = .high
        ctx.draw(image, in: CGRect(x: 0, y: 0, width: w, height: h))
    }
    return bytes
}
func ahash(_ image: CGImage) -> Data {
    let small = render(image, 16, 16, gray: true)
    let total = small.reduce(0) { $0 + Int($1) }
    var bits = Data(count: 32)
    for i in 0..<256 where Int(small[i])*256 > total { bits[i/8] |= 128 >> (i%8) }
    return bits
}
@available(macOS 14.0, *)
func captureWindow(_ a: [String]) async throws {
    let pid = Int32(a[1])!
    let mode = a[2]
    let v = a[3...10].map { CGFloat(Double($0)!) }
    let frame = CGRect(x:v[0], y:v[1], width:v[2]-v[0], height:v[3]-v[1])
    guard let bundle = NSRunningApplication(processIdentifier: pid)?.bundleIdentifier,
          bundle == a[11], NSWorkspace.shared.frontmostApplication?.processIdentifier == pid else { fail(4) }
    let items = try await SCShareableContent.excludingDesktopWindows(true, onScreenWindowsOnly: true)
    let matches = items.windows.filter { $0.owningApplication?.processID == pid && $0.frame == frame && $0.windowLayer == 0 }
    guard matches.count == 1 else { fail(4) }
    let window = matches[0]
    let filter = SCContentFilter(desktopIndependentWindow: window)
    let s = CGFloat(filter.pointPixelScale)
    let config = SCStreamConfiguration()
    config.showsCursor = false
    config.ignoreShadowsSingleWindow = true
    config.width = Int(frame.width*s)
    config.height = Int(frame.height*s)
    let screen = try await SCScreenshotManager.captureImage(contentFilter: filter, configuration: config)
    let x = floor(v[4]*s), y = floor(v[5]*s)
    let crop = CGRect(x:x-floor(v[0]*s), y:y-floor(v[1]*s), width:floor(v[6]*s)-x, height:floor(v[7]*s)-y)
    guard screen.width == config.width, screen.height == config.height,
          let image = screen.cropping(to: crop), image.width == Int(crop.width), image.height == Int(crop.height)
          else { fail(3) }
    var rows = [[Any]]()
    var pixels = false
    if mode != "hash" {
        let req = VNRecognizeTextRequest()
        req.recognitionLevel = .accurate
        req.usesLanguageCorrection = false
        let supported = try req.supportedRecognitionLanguages()
        req.recognitionLanguages = ["vi-VN", "en-US"].filter { supported.contains($0) }
        try VNImageRequestHandler(cgImage: image, options: [:]).perform([req])
        var labels = [String]()
        for observation in req.results ?? [] {
            guard let label = observation.topCandidates(1).first?.string else { continue }
            let box = observation.boundingBox
            let l = Int(x+floor(box.minX*crop.width)), r = Int(x+ceil(box.maxX*crop.width))
            let t = Int(y+floor((1-box.maxY)*crop.height)), b = Int(y+ceil((1-box.minY)*crop.height))
            rows.append([label, [l, t, r, b]])
            labels.append(label)
        }
        let text = labels.joined(separator:" ").folding(options:[.diacriticInsensitive, .caseInsensitive],
                                                       locale: Locale(identifier:"en_US_POSIX"))
            .replacingOccurrences(of:"đ", with:"d").replacingOccurrences(of:"ð", with:"d")
            .replacingOccurrences(of:"_", with:" ")
            .replacingOccurrences(of:"\\s+", with:" ", options:.regularExpression)
        let bsr = text.range(of:a[12], options:.regularExpression) != nil
        let dibix = text.range(of:a[13], options:.regularExpression) != nil
        pixels = bsr ? mode == "bsr" : (dibix && mode == "dibix")
    }
    guard NSWorkspace.shared.frontmostApplication?.processIdentifier == pid else { fail(4) }
    let meta: [String:Any] = ["bundle":bundle, "id":window.windowID, "scale":s, "rows":rows,
                              "gray":render(image,64,40,gray:true).base64EncodedString(),
                              "ahash":ahash(image).base64EncodedString()]
    let stream = FileHandle.standardOutput
    stream.write(try JSONSerialization.data(withJSONObject:meta))
    stream.write(Data([10]))
    if pixels { stream.write(render(image,image.width,image.height,gray:false)) }
}
if CommandLine.arguments[1] == "layout" { exit(layoutOK() ? 0 : 5) }
if #available(macOS 14.0, *) {
    do { try await captureWindow(CommandLine.arguments) } catch { fail(3) }
} else { fail(3) }
"""


@dataclass
class Frame:
    window_id: int
    scale: float
    rows: list
    gray: bytes
    ahash: bytes
    pixels: bytes = b""


class SwiftHelper:
    def __init__(self, private):
        self.exe = private / "capture"
        self._run(["xcode-select", "-p"])
        src = private / "main.swift"
        src.write_text(_SWIFT, encoding="utf-8")
        self._run(["swiftc", "-O", "-swift-version", "5", "-module-cache-path", str(private / "modcache"),
                   str(src), "-o", str(self.exe)], timeout=180)

    @staticmethod
    def _run(args, timeout=8):
        env = {k: v for k, v in os.environ.items() if k not in (TOKEN_ENV, "PYTHONUTF8")}
        try:
            result = subprocess.run(args, capture_output=True, timeout=timeout, check=False,
                                    env={**env, "PYTHONUTF8": "1"})
        except subprocess.TimeoutExpired:
            raise BridgeError("UIA_TIMEOUT") from None
        if result.returncode:
            raise BridgeError({4: _OCCLUDED, 5: "INPUT_FAILED"}.get(result.returncode, "CAPTURE_FAILED"))
        return result.stdout

    def layout(self):
        self._run([str(self.exe), "layout"])

    def capture(self, pid, bounds, content, mode):
        _args = [str(self.exe), str(pid), mode, *map(str, bounds), *map(str, content),
                 next(iter(RDP_BUNDLE_IDS)), _BSR_MARKERS, _DIBIX]
        head, sep, data = self._run(_args).partition(b"\n")
        meta = json.loads(head.decode("utf-8"))
        if meta["bundle"] not in RDP_BUNDLE_IDS:
            raise BridgeError(_OCCLUDED)
        gray = base64.b64decode(meta["gray"], validate=True)
        ahash = base64.b64decode(meta["ahash"], validate=True)
        if not sep or len(gray) != 2560 or len(ahash) != 32 or (mode not in APPS and data):
            raise BridgeError("CAPTURE_FAILED")
        return Frame(meta["id"], meta["scale"], [(name, tuple(box)) for name, box in meta["rows"]],
                     gray, ahash, data)


class _XY(ct.Structure):
    _fields_ = [("x", ct.c_double), ("y", ct.c_double)]


class _Rect(ct.Structure):
    _fields_ = [("origin", _XY), ("size", _XY)]


class Native:
    """Small typed bindings. Keep the AX canvas reference alive across hit tests."""
    def __init__(self):
        if sys.platform != "darwin":
            raise BridgeError("POLICY_DENIED")
        ax, cg, cf, objc, self.appkit = (ct.CDLL(find_library(lib)) for lib in
            ("ApplicationServices", "CoreGraphics", "CoreFoundation", "objc", "AppKit"))
        self._bind_functions(ax, cg, cf, objc)
        if not ax.AXIsProcessTrusted() or not cg.CGPreflightScreenCaptureAccess():
            raise BridgeError("POLICY_DENIED")
        self.ax, self.cg, self.cf, self.objc = ax, cg, cf, objc
        self.system = ax.AXUIElementCreateSystemWide()
        self.source = cg.CGEventSourceCreate(-1)
        if not self.system or not self.source:
            raise BridgeError("INPUT_FAILED")
        self.keys = {key: cf.CFStringCreateWithCString(None, key.encode("ascii"), 0x08000100) for key in (
            "AXFocusedApplication", "AXFocusedWindow", "AXPosition", "AXSize", "AXFullScreen",
            "CGSSessionScreenIsLocked", "kCGSSessionOnConsoleKey")}

    @staticmethod
    def _bind_functions(ax, cg, cf, objc):
        p, i, u, b = ct.c_void_p, ct.c_int32, ct.c_uint32, ct.c_bool
        for lib, declarations in (
            (cf, [
                ("CFRelease", None, p), ("CFEqual", b, p, p), ("CFBooleanGetValue", b, p),
                ("CFStringCreateWithCString", p, p, ct.c_char_p, u), ("CFDictionaryGetValue", p, p, p),
            ]),
            (ax, [
                ("AXIsProcessTrusted", b), ("AXUIElementCreateSystemWide", p),
                ("AXUIElementCopyAttributeValue", i, p, p, p), ("AXValueGetValue", b, p, i, p),
                ("AXUIElementGetPid", i, p, p), ("AXUIElementCopyElementAtPosition", i, p, ct.c_float, ct.c_float, p),
            ]),
            (cg, [
                ("CGPreflightScreenCaptureAccess", b), ("CGSessionCopyCurrentDictionary", p),
                ("CGGetActiveDisplayList", i, u, p, p), ("CGDisplayBounds", _Rect, u), ("CGMainDisplayID", u),
                ("CGEventSourceCreate", p, i), ("CGEventSourceFlagsState", ct.c_uint64, i),
                ("CGEventCreate", p, p), ("CGEventGetLocation", _XY, p),
                ("CGEventCreateMouseEvent", p, p, u, _XY, u),
                # wheel1 is fixed. Only subsequent axes use the variadic ABI on arm64.
                ("CGEventCreateScrollWheelEvent", p, p, u, u, ct.c_int32), ("CGEventSetLocation", None, p, _XY),
                ("CGEventSetIntegerValueField", None, p, u, ct.c_int64),
                ("CGEventCreateKeyboardEvent", p, p, ct.c_uint16, b),
                ("CGEventSetFlags", None, p, ct.c_uint64), ("CGEventPostToPid", None, i, p),
                ("CGEventPost", None, u, p),
            ]),
            (objc, [("objc_getClass", p, ct.c_char_p), ("sel_registerName", p, ct.c_char_p),
                    ("objc_autoreleasePoolPush", p), ("objc_autoreleasePoolPop", None, p)]),
        ):
            for name, result, *params in declarations:
                shared._prototype(getattr(lib, name), result, *params)

    def front(self):
        objc = self.objc
        pool = objc.objc_autoreleasePoolPush()
        try:
            def send(obj, selector, result=ct.c_void_p):
                fn = ct.CFUNCTYPE(result, ct.c_void_p, ct.c_void_p)(("objc_msgSend", objc))
                return fn(obj, objc.sel_registerName(selector))

            workspace = send(objc.objc_getClass(b"NSWorkspace"), b"sharedWorkspace")
            app = send(workspace, b"frontmostApplication")
            bundle = send(send(app, b"bundleIdentifier"), b"UTF8String", ct.c_char_p)
            return send(app, b"processIdentifier", ct.c_int32), (bundle or b"").decode("utf-8")
        finally:
            objc.objc_autoreleasePoolPop(pool)

    def session(self):
        session = self.cg.CGSessionCopyCurrentDictionary()
        if not session:
            return True, False
        try:
            locked, console = (self.cf.CFDictionaryGetValue(session, self.keys[k]) for k in
                               ("CGSSessionScreenIsLocked", "kCGSSessionOnConsoleKey"))
            return bool(locked and self.cf.CFBooleanGetValue(locked)), bool(console and self.cf.CFBooleanGetValue(console))
        finally:
            self.cf.CFRelease(session)

    def screens(self):
        count, ids = ct.c_uint32(), (ct.c_uint32 * 64)()
        if self.cg.CGGetActiveDisplayList(len(ids), ids, ct.byref(count)) or not 0 < count.value < len(ids):
            raise BridgeError(_OCCLUDED)
        result = []
        for display in sorted(ids[:count.value], key=lambda item: item != self.cg.CGMainDisplayID()):
            rect = self.cg.CGDisplayBounds(display)
            x, y = rect.origin.x, rect.origin.y
            result.append((x, y, x + rect.size.x, y + rect.size.y))
        return result

    def _attribute(self, element, name):
        value = ct.c_void_p()
        if self.ax.AXUIElementCopyAttributeValue(element, self.keys[name], ct.byref(value)) or not value:
            raise BridgeError(_OCCLUDED)
        return value

    def _pid(self, element):
        pid = ct.c_int32()
        if self.ax.AXUIElementGetPid(element, ct.byref(pid)):
            raise BridgeError(_OCCLUDED)
        return pid.value

    def rect(self, element):
        parts = []
        for kind, key in enumerate(("AXPosition", "AXSize"), 1):
            value = self._attribute(element, key)
            try:
                xy = _XY()
                if not self.ax.AXValueGetValue(value, kind, ct.byref(xy)):
                    raise BridgeError(_OCCLUDED)
                parts.extend((xy.x, xy.y))
            finally:
                self.cf.CFRelease(value)
        x, y, w, h = parts
        return x, y, x+w, y+h

    def window(self):
        pid, bundle = self.front()
        if bundle not in RDP_BUNDLE_IDS:
            raise BridgeError(_OCCLUDED)
        app = self._attribute(self.system, "AXFocusedApplication")
        try:
            win = self._attribute(app, "AXFocusedWindow")
            try:
                full = self._attribute(win, "AXFullScreen")
                try:
                    if self._pid(win) != pid or self.cf.CFBooleanGetValue(full):
                        raise BridgeError(_OCCLUDED)
                    return pid, self.rect(win)
                finally:
                    self.cf.CFRelease(full)
            finally:
                self.cf.CFRelease(win)
        finally:
            self.cf.CFRelease(app)

    def hit(self, point, pid):
        hit = ct.c_void_p()
        if self.ax.AXUIElementCopyElementAtPosition(self.system, *point, ct.byref(hit)) or not hit:
            return None
        if self._pid(hit) != pid:
            self.cf.CFRelease(hit)
            raise BridgeError(_OCCLUDED)
        return hit

    def same_canvas(self, point, pid, canvas):
        hit = self.hit(point, pid)
        if not hit:
            return False
        try:
            return self.cf.CFEqual(hit, canvas)
        finally:
            self.cf.CFRelease(hit)

    def cursor(self):
        ev = self.cg.CGEventCreate(None)
        if not ev:
            raise BridgeError("DESKTOP_LOCKED")
        try:
            point = self.cg.CGEventGetLocation(ev)
            return point.x, point.y
        finally:
            self.cf.CFRelease(ev)

    def key(self, pid, code, down, flags):
        ev = self.cg.CGEventCreateKeyboardEvent(self.source, code, down)
        if not ev:
            raise BridgeError("INPUT_FAILED")
        try:
            self.cg.CGEventSetFlags(ev, flags)
            if down:
                shared._check_deadline()
            self.cg.CGEventPostToPid(pid, ev)
        finally:
            self.cf.CFRelease(ev)

    def mouse(self, point, kind, button=0, clicks=1, ticks=0):
        pos = _XY(*point)
        if kind == 22:
            ev = self.cg.CGEventCreateScrollWheelEvent(self.source, 1, 1, ticks)
        else:
            ev = self.cg.CGEventCreateMouseEvent(self.source, kind, pos, button)
        if not ev:
            raise BridgeError("INPUT_FAILED")
        try:
            if kind == 22:
                self.cg.CGEventSetLocation(ev, pos)
            elif kind in (1, 2, 3, 4):
                self.cg.CGEventSetIntegerValueField(ev, 1, clicks)  # kCGMouseEventClickState
            if kind not in (2, 4):
                shared._check_deadline()
            self.cg.CGEventPost(0, ev)  # kCGHIDEventTap
        finally:
            self.cf.CFRelease(ev)


def _contains(outer, inner):
    return (outer[0] <= inner[0] < inner[2] <= outer[2] and outer[1] <= inner[1] < inner[3] <= outer[3])


def _check_screens(screens, bounds):
    if sum(_contains(s, bounds) for s in screens) != 1:
        raise BridgeError(_OCCLUDED)
    _, _, width, height = screens[0]
    for x, y, r, b in screens[1:]:
        if (r == 0 and y < height and b > 0) or (b == 0 and x < width and r > 0):
            raise BridgeError("POLICY_DENIED")


class OCR:
    def __init__(self, desktop):
        self.desktop = desktop

    def elements(self, hwnd, limit):
        return self.desktop.frame.rows[:min(limit, 80)]

    def inspect(self, hwnd, point=None, *, clinical=True, enter=False, expected=None, live=False):
        if enter:
            raise BridgeError("CLINICAL_APPROVAL_FORBIDDEN")
        if live:
            self.desktop.refresh()
        if point is not None:
            _guard_point(self.desktop.frame.rows, point, self.desktop.role, expected)


_ANSI = dict(zip("0123456789-.,", (29, 18, 19, 20, 21, 23, 22, 26, 28, 25, 27, 47, 43)))
_KEYS = {"Ctrl": 59, "Shift": 56, "Z": 6, "Y": 16, "A": 0, "Tab": 48, "Escape": 53, "Delete": 117,
         "Backspace": 51, "Up": 126, "Down": 125, "Left": 123, "Right": 124, "PageUp": 116, "PageDown": 121}


class MacRdpDesktop:
    def __init__(self, helper, native=None):
        self.helper = helper
        self.native = native or Native()
        self.uia = OCR(self)
        self.pid = self.window_id = self.canvas = None
        self.scale = 1
        self.held = None
        self.check = shared._check_deadline

    def to_px(self, point):
        return tuple(math.floor(v * self.scale) for v in point)

    def to_pt(self, point):
        return tuple((v + 0.5) / self.scale for v in point)

    def in_kill_corner(self, point):
        return shared._corner(self.to_pt(point))

    def cursor(self):
        return self.to_px(self.native.cursor())

    def kill_combo(self):
        return self.native.cg.CGEventSourceFlagsState(1) & _CHORD == _CHORD

    def unlocked(self):
        locked, console = self.native.session()
        return not locked and console and self.native.front()[1] not in _LOCKED

    def _bind(self):
        pid, bounds = self.native.window()
        _check_screens(self.native.screens(), bounds)
        if self.pid is not None:
            if (pid, bounds) != (self.pid, self.bounds_pt):
                raise BridgeError(_OCCLUDED)
            return
        center = _center(bounds)
        canvas = self.native.hit(center, pid)
        content = None
        if canvas:
            try:
                content = self.native.rect(canvas)
            except BridgeError:
                pass
        if not content or not _contains(bounds, content) or content[1] <= bounds[1] or not shared._inside(center, content):
            if canvas:
                self.native.cf.CFRelease(canvas)
            canvas, self.uia = None, None
            content = bounds[0], bounds[1]+28, bounds[2], bounds[3]
            if not _contains(bounds, content):
                raise BridgeError(_OCCLUDED)
        self.pid, self.bounds_pt = pid, bounds
        self.canvas, self.content_rect_pt = canvas, content

    def _capture(self, mode):
        self.check()
        self._bind()
        frame = self.helper.capture(self.pid, self.bounds_pt, self.content_rect_pt, mode)
        self.check()
        if self.window_id is None:
            if not frame.window_id or not 0 < frame.scale <= 4:
                raise BridgeError("CAPTURE_FAILED")
            self.window_id, self.scale = frame.window_id, frame.scale
            self.rect_px = self.to_px(self.content_rect_pt)
        if (self.window_id, self.scale) != (frame.window_id, frame.scale):
            raise BridgeError(_OCCLUDED)
        return frame

    def _stable(self, mode="ocr"):
        reference = self._capture("hash")
        time.sleep(0.300)
        current = self._capture(mode)
        if max(abs(a-b) for a, b in zip(reference.gray, current.gray)) > 8:
            raise BridgeError("STALE_SNAPSHOT")
        # Always scan the complete OCR result, independent of the response limit.
        for name, _ in current.rows:
            shared._auth(name)
        shared._auth(" ".join(name for name, _ in current.rows))
        return _role(current.rows), current

    def refresh(self, mode="ocr"):
        role, frame = self._stable(mode)
        if role != self.role:
            raise BridgeError(_OCCLUDED)
        self.frame = frame

    def windows(self):
        self.role, self.frame = self._stable()
        self.win = dict(hwnd=self.window_id, app_role=self.role, exe_name="Windows App",
                        is_dialog_32770=False, rect_px=self.rect_px, is_foreground=True, is_elevated=False)
        if not self.visible(self.win):
            raise BridgeError(_OCCLUDED)
        return [self.win]

    def allow_window(self, win):
        return win == self.win and win["app_role"] in APPS

    def visible(self, win, points=()):
        self._bind()
        if not self.allow_window(win):
            return False
        if self.canvas is None:
            return not self.uia  # cropped observation only
        return (self.native.rect(self.canvas) == self.content_rect_pt and
                all(self.native.same_canvas(self.to_pt(p), self.pid, self.canvas) for p in points))

    def focus(self, hwnd):
        # Never activate an unrelated Mac window or switch guests automatically.
        if self.canvas is None or hwnd != self.window_id or not self.visible(self.win):
            raise BridgeError(_OCCLUDED)

    def pixels(self, rect):
        import numpy as np

        if rect != self.rect_px:
            raise BridgeError(_OCCLUDED)
        self.refresh(self.role)
        pixels, self.frame.pixels = self.frame.pixels, b""
        l, t, r, b = rect
        if len(pixels) != (r-l)*(b-t)*4:
            raise BridgeError("CAPTURE_FAILED")
        return np.frombuffer(pixels, np.uint8).reshape(b-t, r-l, 4)[:, :, :3]

    def _ready(self, points=()):
        self.check()
        if not self.canvas or not self.visible(self.win, points):
            raise BridgeError(_OCCLUDED)
        self.check()

    def move(self, point):
        if self.in_kill_corner(point):
            raise BridgeError("INPUT_FAILED")
        self._ready([point])
        kind = 5 if self.held is None else 6 + self.held
        self.native.mouse(self.to_pt(point), kind, self.held or 0)
        self.position = point

    def mouse(self, *flags, ticks=0, click_count=1):
        for flag in flags:
            if flag not in (4, 16):
                if self._capture("hash").gray != self.frame.gray:
                    raise BridgeError("STALE_SNAPSHOT")
                self._ready([self.position])
                if self.cursor() != self.position:
                    raise BridgeError("INPUT_FAILED")
            button = int(flag in (8, 16))
            kind = {2: 1, 4: 2, 8: 3, 16: 4, 0x0800: 22}[flag]
            self.native.mouse(self.to_pt(self.position), kind, button, click_count, ticks)
            self.held = button if flag in (2, 8) else None

    def key(self, combo=None, char=None):
        if combo in ("Enter", "Space"):
            raise BridgeError("CLINICAL_APPROVAL_FORBIDDEN")
        if char is not None:
            if char not in _ANSI:
                raise BridgeError("INVALID_ARGUMENTS")
            keys = [(_ANSI[char], 0, 0)]
        else:
            parts = combo.split("+")
            flags = {"Ctrl": 0x00040000, "Shift": 0x00020000}.get(parts[0], 0)
            keys = [(_KEYS[parts[-1]], flags, flags)]
            if flags:
                keys.insert(0, (_KEYS[parts[0]], flags, 0))
        releases = ExitStack()
        try:
            for code, down_flags, up_flags in keys:
                self._ready()
                self.native.key(self.pid, code, True, down_flags)
                releases.callback(self.native.key, self.pid, code, False, up_flags)
        finally:
            # Release every posted key in reverse order, even if another release fails.
            releases.close()


class Bridge(shared.Bridge):
    def __init__(self, desktop, out, policy="uia_only"):
        super().__init__(desktop, out, policy)
        desktop.check = self._check
        self.shutdown = threading.Event()
        self.watchdog = threading.Thread(target=self._watch, daemon=True)
        self.watchdog.start()

    def _watch(self):
        while not self.shutdown.wait(0.050):
            try:
                if ((self.out / "STOP").exists() or self.desktop.kill_combo()
                        or self.desktop.in_kill_corner(self.desktop.cursor())):
                    self.killed = True
                    return
            except Exception:
                self.killed = True
                return

    def _hash(self, win, after=False):
        if after:
            time.sleep(0.400)
            self.desktop.refresh()
        self._tree(win)
        return self.desktop.frame.ahash

    def _input(self, name, args):
        if name == "press_hotkey" and args["combo"] in ("Enter", "Space"):
            raise BridgeError("CLINICAL_APPROVAL_FORBIDDEN")
        if name == "type_text" and not _NUMBER.fullmatch(args["text"]):
            raise BridgeError("INVALID_ARGUMENTS")
        result = super()._input(name, args)
        if name == "press_hotkey" and args["combo"] == "Ctrl+Z" and self.screen_changed is False:
            raise BridgeError("INPUT_FAILED")
        return result


def _private(out):
    directory = capture._output(out.parent / (out.name + ".operator"))
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    info = directory.stat()
    if info.st_uid != os.getuid() or stat.S_IMODE(info.st_mode) != 0o700:
        raise BridgeError("POLICY_DENIED")
    return directory


def _kill_test(desktop, out):
    for label, test in (("primary corner", lambda: desktop.in_kill_corner(desktop.cursor())),
                        ("STOP", (out / "STOP").exists), ("Ctrl+Option+Shift", desktop.kill_combo)):
        for target in (True, False):
            print(("Activate " if target else "Release/remove ") + label, flush=True)
            end = time.monotonic() + 60
            while test() != target:
                if time.monotonic() >= end:
                    raise BridgeError("KILLED")
                time.sleep(0.050)


def preflight(desktop, out, interactive=True):
    desktop.helper.layout()
    if not desktop.unlocked():
        raise BridgeError("DESKTOP_LOCKED")
    if interactive:
        _kill_test(desktop, out)
        print("Bring the windowed Windows App to the front within 5 s.", flush=True)
        time.sleep(5)
    durations = []
    for _ in range(10):
        start = time.monotonic()
        desktop.windows()
        durations.append((time.monotonic() - start) * 1000)
    print("bundle", desktop.native.front()[1], "list_windows_p95_ms", round(sorted(durations)[math.ceil(.95*len(durations))-1]))
    if not desktop.uia:
        print("observe_only", file=sys.stderr)
    if not interactive:
        print("INTERACTIVE_KILL_TEST_REQUIRED", file=sys.stderr)


def main(argv=None):
    parser = Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--port", type=int, default=18766)
    parser.add_argument("--save-token", action="store_true")
    parser.add_argument("--bsr-vision-policy", choices=("uia_only", "operator_som_allowed"), default="uia_only")
    parser.add_argument("--owner-decision-ref")
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--non-interactive-self-test", action="store_true")
    args = parser.parse_args(argv)
    try:
        if (args.out_dir / "STOP").exists():
            raise BridgeError("KILLED")
        if sys.platform != "darwin":
            raise BridgeError("POLICY_DENIED")
        if not 1 <= args.port <= 65535:
            raise BridgeError("INVALID_ARGUMENTS")
        if not args.non_interactive_self_test and not (sys.stdin.isatty() and sys.stdout.isatty()):
            raise BridgeError("POLICY_DENIED")
        out = capture._output(args.out_dir)
        out.mkdir(mode=0o700, parents=True, exist_ok=True)
        private = _private(out)
        with tempfile.TemporaryDirectory(dir=private) as build:
            desktop = MacRdpDesktop(SwiftHelper(Path(build)))
            if args.preflight or args.non_interactive_self_test:
                preflight(desktop, out, interactive=not args.non_interactive_self_test)
                return 0
            desktop.helper.layout()
            policy = shared._policy(args.bsr_vision_policy, args.owner_decision_ref)
            bridge = Bridge(desktop, out, policy)
            try:
                with shared.server(bridge, args.port, shared._token(args.save_token, private)) as httpd:
                    threading.Thread(target=shared._console, args=(bridge,), daemon=True).start()
                    httpd.serve_forever()
            finally:
                bridge.shutdown.set()
    except KeyboardInterrupt:
        return 0
    except BridgeError as exc:
        print(exc.code, file=sys.stderr)
        return 2
    except (AttributeError, EOFError, OSError, ValueError, KeyError):
        print("BRIDGE_ERROR", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
