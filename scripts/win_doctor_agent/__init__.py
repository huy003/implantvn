"""Shared, stdlib-only v1 wire contract. Both endpoints validate calls."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import unicodedata

PROTOCOL = json.loads(Path(__file__).with_name("doctor_clinical_protocol.json").read_text(encoding="utf-8"))
VERSION = PROTOCOL["version"]
APPS = PROTOCOL["exe_allowlist"]
STEPS = tuple(row["step"] for row in PROTOCOL["steps"])
LOOPBACK = "127.0.0.1"
TOKEN_ENV = "IVN_WIN_BRIDGE_TOKEN"
ERRORS = frozenset("""
INVALID_ARGUMENTS FORBIDDEN UNAUTHORIZED METHOD_NOT_ALLOWED NOT_FOUND INVALID_TOKEN
BRIDGE_UNAVAILABLE BRIDGE_ERROR RESPONSE_TOO_LARGE DESKTOP_LOCKED TARGET_ELEVATED
WINDOW_NOT_FOUND MODAL_OR_OCCLUDED_WINDOW AUTH_SURFACE_BLOCKED CLINICAL_APPROVAL_FORBIDDEN
UIA_REQUIRED_FOR_INPUT UIA_TIMEOUT STALE_SNAPSHOT CAPTURE_FAILED INPUT_FAILED
KILLED YIELDED STUCK_OR_PRECISION_PICK STEP_ALREADY_RECORDED TIMER_NOT_STARTED
BENCHMARK_FAILED INVALID_OUTPUT POLICY_DENIED WINDOWS_CONSOLE_REQUIRED
""".split())


class BridgeError(Exception):
    """Only these codes can leave the process on failure."""

    def __init__(self, code):
        self.code = code if code in ERRORS else "BRIDGE_ERROR"
        super().__init__(self.code)


class Parser(argparse.ArgumentParser):
    """Do not echo invalid arguments, which could contain a token."""

    def error(self, message):
        self.exit(2, "INVALID_ARGUMENTS\n")


def check_token(token):
    if not isinstance(token, str) or not re.fullmatch(r"[!-~]{32,512}", token):
        raise BridgeError("INVALID_TOKEN")
    return token


def folded(text):
    text = "".join(c for c in text if unicodedata.category(c) != "Cf")
    text = "".join(c for c in unicodedata.normalize("NFD", text) if not unicodedata.combining(c))
    text = text.translate(str.maketrans("đĐðÐ_", "dDdD "))
    text = re.sub(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])", " ", text)
    return " ".join(text.casefold().split())


_APPROVAL = re.compile(r"\b(?:" + "|".join(re.escape(w) for w in PROTOCOL["forbidden_approval"]) + r")\b")
BENIGN_EXACT = re.compile(
    r"xuat bao cao pdf \(qua cong duyet\)|"
    r"(?:(?:buoc\s*)?0?8[.: -]+\s*)?so sanh(?: phuong an)?\s*&\s*chot ke hoach"
)
_BENIGN_KY = re.compile(r"\b(?:(?:dang|nhat|dinh|bat) k[yi]|k[yi] (?:han|thuat|hieu))\b")
_STEMS = re.compile(
    r"duyet|pheduyet|approv|signat|signoff|xacnhan|chotkehoach|confir|finali|"
    r"purchas|buycredit|exportcredit|checkout|billing"
)


def approval(text):
    label = folded(text)
    if BENIGN_EXACT.fullmatch(re.sub(r"^[✓•]\s*", "", label)):
        return False
    return bool(_STEMS.search(label.replace(" ", "")) or _APPROVAL.search(_BENIGN_KY.sub(" ", label)))


HOTKEYS = ("Ctrl+Z", "Ctrl+Y", "Enter", "Escape", "Tab", "Shift+Tab", "Space", "Delete",
           "Backspace", "Up", "Down", "Left", "Right", "PageUp", "PageDown")


def _enum(options, **kw):
    return dict(type="string", enum=list(options), **kw)


def _int(low, high, **kw):
    return dict(type="integer", minimum=low, maximum=high, **kw)


def _text(limit, **kw):
    return dict(type="string", maxLength=limit, **kw)


def _tool(description, required=(), **fields):
    return {"description": description, "inputSchema": {
        "type": "object", "properties": fields, "required": list(required), "additionalProperties": False,
    }}


_role = _enum(APPS)
_snap = _text(64, minLength=1)
_xy = _int(-100000, 100000)
_button = _enum(("left", "right", "double"), default="left")
TOOLS = {
    "get_protocol": _tool("Local nine-step DIBIX and BSR comparison, restrictions and rubric."),
    "list_windows": _tool("List allowlisted top-level windows without titles."),
    "focus_window": _tool("Focus the target application.", ["app_role"], app_role=_role, hwnd=_int(1, 2**63 - 1)),
    "get_state": _tool("Read redacted controls and session state.", ["app_role"],
                       app_role=_role, max_elements=_int(1, 80, default=80)),
    "screenshot_som": _tool("Create a 30-second snapshot. BSR defaults to metadata only.", ["app_role"],
                            app_role=_role, grid_3d=dict(type="boolean", default=True),
                            max_width=_int(320, 1440, default=1440)),
    "click_element": _tool("Click the numbered control.", ["snapshot_id", "element_id"],
                           snapshot_id=_snap, element_id=_int(1, 80), button=_button),
    "click_xy": _tool("Click a snapshot pixel or absolute desktop pixel.", ["snapshot_id", "x", "y"],
                      snapshot_id=_snap, x=_xy, y=_xy, coord_space=_enum(("som", "phys"), default="som"), button=_button),
    "drag_xy": _tool("Drag between two snapshot pixels.", ["snapshot_id", "x1", "y1", "x2", "y2"],
                     snapshot_id=_snap, x1=_xy, y1=_xy, x2=_xy, y2=_xy,
                     button=_enum(("left", "right"), default="left"), duration_ms=_int(150, 2000, default=400)),
    "scroll": _tool("Scroll at a snapshot pixel.", ["snapshot_id", "x", "y", "ticks"],
                    snapshot_id=_snap, x=_xy, y=_xy, ticks=_int(-20, 20)),
    "type_text": _tool("Type non-sensitive text into the focused control.", ["text"],
                       text=_text(120, minLength=1), clear_first=dict(type="boolean", default=False)),
    "press_hotkey": _tool("Send one allowed shortcut to the focused application.", ["combo"], combo=_enum(HOTKEYS)),
    "record_benchmark_step": _tool("Time a step or record one friction or inventory enum from the protocol.",
                                   ["app", "step", "event"], app=_role, step=_enum(STEPS),
                                   event=_enum(("start", "stop", "friction", "inventory")),
                                   notes_token=_text(80, default=""),
                                   detail={"enum": [None, *PROTOCOL["friction"], *PROTOCOL["inventory"]], "default": None}),
    "yield_to_user": _tool("Pause until the local operator presses Enter.", ["reason_code", "hint_vi"],
                           reason_code=_text(64, minLength=1), hint_vi=_text(240, minLength=1)),
}


def arguments(name, values):
    if type(name) is not str or name not in TOOLS or type(values) is not dict:
        raise BridgeError("INVALID_ARGUMENTS")
    schema = TOOLS[name]["inputSchema"]
    fields = schema["properties"]
    if values.keys() - fields.keys() or set(schema["required"]) - values.keys():
        raise BridgeError("INVALID_ARGUMENTS")
    result = {k: s["default"] for k, s in fields.items() if "default" in s}
    for key, value in values.items():
        spec = fields[key]
        kind = spec.get("type")
        if (("enum" in spec and value not in spec["enum"])
                or (kind == "string" and (type(value) is not str
                    or not spec.get("minLength", 0) <= len(value) <= spec.get("maxLength", 512)))
                or (kind == "integer" and (type(value) is not int or not spec["minimum"] <= value <= spec["maximum"]))
                or (kind == "boolean" and type(value) is not bool)):
            raise BridgeError("INVALID_ARGUMENTS")
        result[key] = value
    return result
