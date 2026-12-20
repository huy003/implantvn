"""Record manual Blue Sky Plan steps locally. Use only de-identified test data."""
from __future__ import annotations

import argparse
from contextlib import suppress
import csv
import ctypes
import hashlib
import io
import json
import math
import os
from pathlib import Path
import stat
import struct
import subprocess
import sys
import tempfile
import time
import zlib

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ivn.atomic_io import atomic_replace_with_retry
from ivn.phi_f06_guard import validate_pseudonymous_id

STEPS = tuple(f"{i:02d}" for i in range(1, 10))
PNG = b"\x89PNG\r\n\x1a\n"
PNG_CHUNKS = frozenset({b"IHDR", b"PLTE", b"IDAT", b"IEND", b"tRNS", b"gAMA", b"sRGB", b"cHRM"})
ROLES = ("dibix_stl", "bsr_stl", "dibix_plan", "bsr_plan")
TIMINGS = "bsr_timings.json"
PAIR_SCHEMA = "dibix.bsr_day1_pair_manifest/1"


class CaptureError(ValueError):
    """Never interpolate user input into these codes."""


class Parser(argparse.ArgumentParser):
    def error(self, message):
        self.exit(2, "INVALID_ARGUMENTS\n")


def _checked(path: Path) -> Path:
    absolute = Path.cwd() / path
    for part in (*reversed(absolute.parents), absolute):
        try:
            info = part.lstat()
        except FileNotFoundError:
            continue
        if (stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & 0x400
                or getattr(info, "st_reparse_tag", 0)):
            raise CaptureError("LINK_OR_REPARSE_POINT")
    return absolute.resolve()


def _output(path: Path) -> Path:
    dest = _checked(path)
    images = _checked(dest / "bsr" / "screenshots")
    if dest.is_relative_to(ROOT) or any((p / ".git").exists() for p in (images, *images.parents)):
        raise CaptureError("OUTPUT_INSIDE_REPOSITORY")
    return dest


def _read(path: Path) -> bytes:
    source = _checked(path)
    if not source.is_file() or not 0 < source.stat().st_size <= 512 * 1024**2:
        raise CaptureError("INVALID_INPUT_FILE")
    return source.read_bytes()


def _write(path: Path, data: bytes) -> None:
    _checked(path)
    stream = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
    tmp = Path(stream.name)
    try:
        with stream:
            stream.write(data)
        _checked(path)
        atomic_replace_with_retry(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _json(value: dict) -> bytes:
    return (json.dumps(value, indent=2, allow_nan=False, ensure_ascii=False) + "\n").encode("utf-8")


def _unique(items: list) -> dict:
    value = dict(items)
    if len(value) != len(items):
        raise CaptureError("DUPLICATE_KEY")
    return value


def _digest(data: bytes) -> dict:
    return {"sha256": hashlib.sha256(data).hexdigest(), "size_bytes": len(data)}


def _seconds(value) -> float:
    if isinstance(value, bool):
        raise CaptureError("INVALID_SECONDS")
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise CaptureError("INVALID_SECONDS")
    return number


def _token(value: str) -> str:
    return validate_pseudonymous_id(value, max_len=80)


def _clean_png(data: bytes) -> bytes:
    if not data.startswith(PNG):
        raise CaptureError("INVALID_PNG")
    result = bytearray(PNG)
    pos = len(PNG)
    pixels = False
    while pos + 12 <= len(data):
        length, tag = struct.unpack_from(">I4s", data, pos)
        end = pos + 12 + length
        if (end > len(data) or not tag.isalpha()
                or zlib.crc32(data[pos + 4:end - 4]) != struct.unpack_from(">I", data, end - 4)[0]):
            raise CaptureError("INVALID_PNG_CHUNK")
        if (pos == len(PNG)) != (tag == b"IHDR") or (tag == b"IHDR" and length != 13):
            raise CaptureError("INVALID_PNG_HEADER")
        if tag == b"IDAT" and length:
            pixels = True
        if tag in PNG_CHUNKS:
            result.extend(data[pos:end])
        if tag == b"IEND":
            if pixels and not length and end == len(data):
                return bytes(result)
            break
        pos = end
    raise CaptureError("INCOMPLETE_PNG")


def _chunk(tag: bytes, payload: bytes) -> bytes:
    return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", zlib.crc32(tag + payload))


def _screen_png() -> bytes:
    if sys.platform != "win32":
        raise CaptureError("SCREEN_CAPTURE_WIN32_ONLY")
    user, gdi = ctypes.windll.user32, ctypes.windll.gdi32
    # Ask for physical pixels before measuring the desktop on scaled displays.
    with suppress(AttributeError, OSError):
        user.SetProcessDPIAware()
    handle, integer = ctypes.c_void_p, ctypes.c_int
    # Win64 handles are pointer-sized. The ctypes default c_int would truncate them.
    for func, returns, args in (
        (user.GetDC, handle, [handle]),
        (user.ReleaseDC, integer, [handle, handle]),
        (gdi.CreateCompatibleDC, handle, [handle]),
        (gdi.CreateCompatibleBitmap, handle, [handle, integer, integer]),
        (gdi.SelectObject, handle, [handle, handle]),
        (gdi.BitBlt, integer, [handle, integer, integer, integer, integer, handle, integer, integer, ctypes.c_uint]),
        (gdi.GetDIBits, integer, [handle, handle, integer, integer, handle, handle, integer]),
        (gdi.DeleteObject, integer, [handle]),
        (gdi.DeleteDC, integer, [handle]),
    ):
        func.restype, func.argtypes = returns, args
    width, height = user.GetSystemMetrics(0), user.GetSystemMetrics(1)
    if min(width, height) <= 0:
        raise CaptureError("INVALID_SCREEN_SIZE")
    screen = user.GetDC(None)
    memory = bitmap = previous = None
    try:
        memory = screen and gdi.CreateCompatibleDC(screen)
        bitmap = memory and gdi.CreateCompatibleBitmap(screen, width, height)
        previous = bitmap and gdi.SelectObject(memory, bitmap)
        if not previous or not gdi.BitBlt(memory, 0, 0, width, height, screen, 0, 0, 0x00CC0020):
            raise CaptureError("SCREEN_CAPTURE_FAILED")
        gdi.SelectObject(memory, previous)
        previous = None
        header = ctypes.create_string_buffer(struct.pack("<IiiHH6I", 40, width, -height, 1, 24, *([0] * 6)))
        stride = (width * 3 + 3) & ~3
        pixels = ctypes.create_string_buffer(stride * height)
        if gdi.GetDIBits(memory, bitmap, 0, height, pixels, header, 0) != height:
            raise CaptureError("SCREEN_READ_FAILED")
    finally:
        if previous:
            gdi.SelectObject(memory, previous)
        if bitmap:
            gdi.DeleteObject(bitmap)
        if memory:
            gdi.DeleteDC(memory)
        if screen:
            user.ReleaseDC(None, screen)
    rows = bytearray()
    for offset in range(0, height * stride, stride):
        row = bytearray(pixels[offset:offset + width * 3])
        row[0::3], row[2::3] = row[2::3], row[0::3]
        rows.append(0)
        rows.extend(row)
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return PNG + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", zlib.compress(rows)) + _chunk(b"IEND", b"")


def _init(out: Path, label: str) -> None:
    state = {"case_label": _token(label), "steps": {
        step: {"elapsed_s": None, "started_ns": None, "notes": ""} for step in STEPS
    }}
    if any(_checked(out / name).exists() for name in (TIMINGS, "bsr_plan.json", "pair_manifest.json")):
        raise CaptureError("SESSION_EXISTS")
    if any(_image_path(out, step).exists() for step in STEPS):
        raise CaptureError("SESSION_EXISTS")
    (out / "bsr" / "screenshots").mkdir(parents=True, exist_ok=True)
    _output(out)
    _write(out / "bsr_plan.json", _json({"coordinate_frame": "CBCT_LPS", "units": "mm", "sites": []}))
    _write(out / TIMINGS, _json(state))


def _load(out: Path) -> dict:
    state = json.loads(_read(out / TIMINGS).decode("utf-8"), object_pairs_hook=_unique)
    if set(state) != {"case_label", "steps"} or set(state["steps"]) != set(STEPS):
        raise CaptureError("INVALID_SESSION")
    _token(state["case_label"])
    for row in state["steps"].values():
        if set(row) != {"elapsed_s", "started_ns", "notes"}:
            raise CaptureError("INVALID_STEP")
        if row["notes"] != "":
            _token(row["notes"])
        if row["elapsed_s"] is not None:
            row["elapsed_s"] = _seconds(row["elapsed_s"])
        if row["started_ns"] is not None and (
                type(row["started_ns"]) is not int or row["started_ns"] <= 0 or row["elapsed_s"] is not None):
            raise CaptureError("INVALID_TIMER")
    return state


def _image_path(out: Path, step: str) -> Path:
    return _checked(out / "bsr" / "screenshots" / (step + ".png"))


def _step(out: Path, args) -> None:
    if args.capture_screen and sys.platform != "win32":
        raise CaptureError("SCREEN_CAPTURE_WIN32_ONLY")
    now = time.time_ns()
    state = _load(out)
    row = state["steps"][args.step]
    start = row["started_ns"]
    if args.notes is not None:
        row["notes"] = _token(args.notes)
    if args.stop:
        if start is None:
            raise CaptureError("TIMER_NOT_STARTED")
        row.update(started_ns=None, elapsed_s=_seconds((now - start) / 1e9))
    elif start is not None or row["elapsed_s"] is not None:
        raise CaptureError("STEP_ALREADY_RECORDED")
    elif args.start:
        row["started_ns"] = now
    else:
        row["elapsed_s"] = _seconds(args.elapsed_s)
    if args.screenshot or args.capture_screen:
        if args.screenshot and args.screenshot.suffix.casefold() != ".png":
            raise CaptureError("INVALID_PNG")
        data = _screen_png() if args.capture_screen else _read(args.screenshot)
        _write(_image_path(out, args.step), _clean_png(data))
    _write(out / TIMINGS, _json(state))


def _dibix_times(path: Path, data: bytes) -> dict:
    text = data.decode("utf-8-sig")
    if path.suffix.lower() == ".csv":
        reader = csv.DictReader(io.StringIO(text), strict=True)
        if not reader.fieldnames or len(set(reader.fieldnames)) != len(reader.fieldnames):
            raise CaptureError("INVALID_CSV_HEADER")
        rows = list(reader)
    elif path.suffix.lower() == ".json":
        rows = json.loads(text, object_pairs_hook=_unique)
        if isinstance(rows, dict):
            for key in ("steps", "dibix", "timings_s"):
                if key in rows:
                    rows = rows[key]
                    break
        if isinstance(rows, dict):
            rows = [{"step": step, "dibix_seconds": value} for step, value in rows.items()]
    else:
        raise CaptureError("INVALID_TIMINGS_TYPE")
    if not isinstance(rows, list) or not rows:
        raise CaptureError("INVALID_TIMINGS")
    values = {}
    for row in rows:
        if not isinstance(row, dict) or None in row:
            raise CaptureError("INVALID_TIMINGS_ROW")
        step = row.get("step")
        if step not in STEPS or step in values:
            raise CaptureError("INVALID_TIMINGS_STEP")
        keys = [key for key in ("dibix_seconds", "dibix_s", "dibix_sec", "dibix_wall_s",
                                "elapsed_s", "seconds") if key in row]
        if len(keys) != 1:
            raise CaptureError("AMBIGUOUS_TIMINGS")
        values[step] = _seconds(row[keys[0]])
    return values


def _timings_csv(state: dict, dibix: dict) -> bytes:
    buf = io.StringIO(newline="")
    writer = csv.writer(buf)
    writer.writerow(("step", "dibix_seconds", "bsr_seconds", "notes"))
    measured = set()
    for step in STEPS:
        row = state["steps"][step]
        if row["started_ns"] is not None:
            raise CaptureError("TIMER_STILL_RUNNING")
        if row["elapsed_s"] is not None:
            measured.add(step)
            writer.writerow((step, dibix.get(step, ""), row["elapsed_s"], row["notes"]))
    if dibix and set(dibix) != measured:
        raise CaptureError("TIMING_STEPS_MISMATCH")
    return buf.getvalue().encode("utf-8")


def _benchmark(out: Path, args, paths: dict, label: str) -> int:
    # The copyable PowerShell form references operator variables, never local filenames.
    command = [sys.executable, str(ROOT / "scripts" / "benchmark_vs_bsr.py")]
    display = ["&", "$py", "scripts/benchmark_vs_bsr.py"]
    for role in ROLES:
        flag = "--" + role.replace("_", "-")
        command.extend([flag, str(paths[role])])
        display.extend([flag, "$" + role])
    for flag, name in (("--timings", "timings.csv"), ("--out-json", "benchmark_report.json"),
                       ("--out-md", "benchmark_report.md")):
        if flag == "--timings" and not args.dibix_timings:
            continue
        command.extend([flag, str(out / name)])
        display.extend([flag, '(Join-Path $out "' + name + '")'])
    options = ["--case-label", label, "--pairing-attestation", args.pairing_attestation]
    if not args.run_benchmark:
        print(" ".join(display + options))
        return 0
    proc = subprocess.run(command + options, shell=False, capture_output=True, check=False,
                          env={**os.environ, "PYTHONUTF8": "1"})
    if proc.returncode:
        print("BENCHMARK_FAILED", file=sys.stderr)
    return proc.returncode


def _finalize(out: Path, args) -> int:
    state = _load(out)
    paths = {role: _checked(getattr(args, role)) for role in ROLES}
    if args.dibix_timings:
        paths["dibix_timings"] = _checked(args.dibix_timings)
    targets = {_checked(out / name) for name in (
        "pair_manifest.json", "timings.csv", "benchmark_report.json", "benchmark_report.md",
    )}
    if targets.intersection(paths.values()) or any(
        paths[a].samefile(paths[b]) for a, b in (("dibix_plan", "bsr_plan"), ("dibix_stl", "bsr_stl"))
    ):
        raise CaptureError("ALIASED_ARTIFACTS")
    files = {role: _digest(_read(paths[role])) for role in ROLES}
    dibix = {}
    if args.dibix_timings:
        data = _read(paths["dibix_timings"])
        files["dibix_timings"] = _digest(data)
        dibix = _dibix_times(paths["dibix_timings"], data)
    timings = _timings_csv(state, dibix)
    files["timings"] = _digest(timings)
    files["bsr_timings"] = _digest(_read(out / TIMINGS))
    screenshots = {}
    for step in STEPS:
        image = _image_path(out, step)
        if image.exists():
            data = _read(image)
            if _clean_png(data) != data:
                raise CaptureError("UNSANITIZED_SCREENSHOT")
            screenshots[step] = _digest(data)
    manifest = {
        "schema": PAIR_SCHEMA,
        "case_label": state["case_label"],
        "pairing_attestation": args.pairing_attestation,
        "files": files,
        "screenshots": screenshots,
    }
    _write(out / "timings.csv", timings)
    _write(out / "pair_manifest.json", _json(manifest))
    return _benchmark(out, args, paths, state["case_label"])


def main(argv=None) -> int:
    parser = Parser(description=__doc__, allow_abbrev=False)
    actions = parser.add_subparsers(dest="action", required=True)
    init = actions.add_parser("init", allow_abbrev=False)
    step = actions.add_parser("step", allow_abbrev=False)
    final = actions.add_parser("finalize", allow_abbrev=False)
    for action in (init, step, final):
        action.add_argument("--out-dir", required=True, type=Path)
    init.add_argument("--case-label", required=True)
    step.add_argument("--step", required=True, choices=STEPS)
    timing = step.add_mutually_exclusive_group(required=True)
    timing.add_argument("--elapsed-s", type=float)
    timing.add_argument("--start", action="store_true")
    timing.add_argument("--stop", action="store_true")
    image = step.add_mutually_exclusive_group()
    image.add_argument("--screenshot", type=Path)
    image.add_argument("--capture-screen", action="store_true")
    step.add_argument("--notes")
    for role in ROLES:
        final.add_argument("--" + role.replace("_", "-"), type=Path, required=True)
    final.add_argument("--dibix-timings", type=Path)
    final.add_argument("--pairing-attestation", choices=("none", "operator_attested"), default="none")
    final.add_argument("--run-benchmark", action="store_true")
    args = parser.parse_args(argv)
    try:
        out = _output(args.out_dir)
        if args.action == "init":
            _init(out, args.case_label)
        elif args.action == "step":
            _step(out, args)
        else:
            return _finalize(out, args)
    except CaptureError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    except (ValueError, OSError, TypeError, KeyError, AttributeError, OverflowError, RuntimeError,
            csv.Error, struct.error, subprocess.SubprocessError):
        print("CAPTURE_INPUT_OR_IO_ERROR", file=sys.stderr)
        return 2
    print("OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
