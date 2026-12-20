"""Local stdio MCP adapter for a supervised, loopback-only Windows QA bridge."""
from __future__ import annotations

import http.client
import json
import os
from pathlib import Path
import stat
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.win_doctor_agent import (
    BridgeError, LOOPBACK, PROTOCOL, TOKEN_ENV, TOOLS, VERSION, Parser, arguments, check_token,
)

MAX_RESPONSE = 8 * 1024 * 1024
DEFAULT_PROTOCOL = "2025-06-18"
SUPPORTED = ("2024-11-05", "2025-03-26", DEFAULT_PROTOCOL, "2025-11-25")


def _json(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def read_token(path):
    if path is None:
        return check_token(os.environ.get(TOKEN_ENV))
    try:
        if path.is_symlink() or not path.is_file():
            raise BridgeError("INVALID_TOKEN")
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
        with os.fdopen(fd, "rb") as stream:
            info = os.fstat(fd)
            if (not stat.S_ISREG(info.st_mode) or stat.S_IMODE(info.st_mode) != 0o600
                    or info.st_size > 514 or (hasattr(os, "getuid") and info.st_uid != os.getuid())):
                raise BridgeError("INVALID_TOKEN")
            return check_token(stream.read(515).decode("ascii").rstrip("\r\n"))
    except (OSError, UnicodeError):
        raise BridgeError("INVALID_TOKEN") from None


class Client:
    def __init__(self, port, token):
        if type(port) is not int or not 1 <= port <= 65535:
            raise BridgeError("INVALID_ARGUMENTS")
        self.port = port
        self.token = check_token(token)

    def call(self, name, args):
        body = _json({"name": name, "arguments": args}).encode("utf-8")
        conn = http.client.HTTPConnection(LOOPBACK, self.port, timeout=25)
        try:
            conn.request("POST", "/v1/call", body=body, headers={
                "Authorization": "Bearer " + self.token, "X-IVN-Bridge": VERSION,
                "Content-Type": "application/json",
            })
            response = conn.getresponse()
            if response.status not in (200, 400, 401, 403, 409, 423, 500):
                raise BridgeError("BRIDGE_UNAVAILABLE")
            raw = response.read(MAX_RESPONSE + 1)
            if len(raw) > MAX_RESPONSE:
                raise BridgeError("RESPONSE_TOO_LARGE")
            reply = json.loads(raw.decode("utf-8"))
            if not isinstance(reply, dict):
                raise BridgeError("BRIDGE_ERROR")
            if response.status != 200 or "error" in reply:
                raise BridgeError(reply.get("error"))
            return reply["result"]
        except (OSError, http.client.HTTPException, ValueError, KeyError, TypeError, RecursionError):
            raise BridgeError("BRIDGE_UNAVAILABLE") from None
        finally:
            conn.close()


def _call(client, params):
    try:
        if not isinstance(params, dict):
            raise BridgeError("INVALID_ARGUMENTS")
        name = params.get("name")
        args = arguments(name, params.get("arguments", {}))
        result = PROTOCOL if name == "get_protocol" else client.call(name, args)
        if type(result) is not (list if name == "list_windows" else dict):
            raise BridgeError("BRIDGE_ERROR")
        image = result.pop("png_base64", None) if name == "screenshot_som" else None
        content = [{"type": "text", "text": _json(result)}]
        if image:
            content.append({"type": "image", "mimeType": "image/png", "data": image})
        return {"content": content, "isError": False}
    except BridgeError as exc:
        return {"isError": True, "content": [{"type": "text", "text": exc.code}]}


def dispatch(client, request):
    if not isinstance(request, dict) or request.get("jsonrpc") != "2.0":
        return {"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "Invalid Request"}}
    if "id" not in request:
        return None
    response = {"jsonrpc": "2.0", "id": request["id"]}
    method = request.get("method")
    params = request.get("params", {})
    if method == "initialize":
        version = params.get("protocolVersion") if isinstance(params, dict) else None
        result = {"protocolVersion": version if version in SUPPORTED else DEFAULT_PROTOCOL,
                  "capabilities": {"tools": {}}, "serverInfo": {"name": "ivn-doctor-qa", "version": VERSION}}
    elif method == "ping":
        result = {}
    elif method == "tools/list":
        result = {"tools": [dict(name=name, **tool) for name, tool in TOOLS.items()]}
    elif method == "tools/call":
        result = _call(client, params)
    else:
        response["error"] = {"code": -32601, "message": "Method not found"}
        return response
    response["result"] = result
    return response


def serve(client, source, sink):
    for line in source:
        try:
            response = dispatch(client, json.loads(line.decode("utf-8")))
            if response is None:
                continue
            payload = _json(response).encode("utf-8")
        except (ValueError, TypeError, RecursionError):
            payload = b'{"jsonrpc":"2.0","id":null,"error":{"code":-32700,"message":"Parse error"}}'
        sink.write(payload + b"\n")
        sink.flush()


def check_isolation():
    """The agent host must have neither of the operator console's TCC grants."""
    if sys.platform == "darwin":
        import ctypes
        from ctypes.util import find_library

        try:
            trusted = ctypes.CDLL(find_library("ApplicationServices")).AXIsProcessTrusted
            capture = ctypes.CDLL(find_library("CoreGraphics")).CGPreflightScreenCaptureAccess
            trusted.restype = capture.restype = ctypes.c_bool
            if any((trusted(), capture())):
                raise BridgeError("POLICY_DENIED")
        except (OSError, AttributeError, TypeError):
            raise BridgeError("POLICY_DENIED") from None


def main(argv=None):
    parser = Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--port", type=int, default=28765)
    parser.add_argument("--token-file", type=Path)
    args = parser.parse_args(argv)
    try:
        check_isolation()
        client = Client(args.port, read_token(args.token_file))
    except BridgeError as exc:
        print(exc.code, file=sys.stderr)
        return 2
    serve(client, sys.stdin.buffer, sys.stdout.buffer)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
