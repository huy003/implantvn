"""Set-of-marks overlay on a top-down GDI BGR array. All desktop coordinates are physical."""
from __future__ import annotations

import struct
import zlib

import numpy as np

from scripts import bsr_windows_capture as capture
from scripts.doctor_qa_e2e import compute_downscale_size

MAX_PNG = 3_500_000
# Five low bits per row, most significant pixel at left.
_FONT = {
    "0": (14, 17, 19, 21, 25, 17, 14), "1": (4, 12, 4, 4, 4, 4, 14),
    "2": (14, 17, 1, 2, 4, 8, 31), "3": (30, 1, 1, 14, 1, 1, 30),
    "4": (2, 6, 10, 18, 31, 2, 2), "5": (31, 16, 16, 30, 1, 1, 30),
    "6": (14, 16, 16, 30, 17, 17, 14), "7": (31, 1, 2, 4, 8, 8, 8),
    "8": (14, 17, 17, 14, 17, 17, 14), "9": (14, 17, 17, 15, 1, 1, 14),
    "A": (14, 17, 17, 31, 17, 17, 17), "B": (30, 17, 17, 30, 17, 17, 30),
    "C": (15, 16, 16, 16, 16, 16, 15), "D": (30, 17, 17, 17, 17, 17, 30),
    "E": (31, 16, 16, 30, 16, 16, 31), "F": (31, 16, 16, 30, 16, 16, 16),
    "G": (14, 17, 16, 23, 17, 17, 14), "H": (17, 17, 17, 31, 17, 17, 17),
    "[": (14, 8, 8, 8, 8, 8, 14), "]": (14, 2, 2, 2, 2, 2, 14),
}
_CYAN = (57, 234, 255)
_GOLD = (255, 217, 35)


def to_phys(point, rect, size, space="som"):
    x, y = point
    l, t, r, b = rect
    if space == "som":
        x = l + int((x + 0.5) * (r - l) / size[0])
        y = t + int((y + 0.5) * (b - t) / size[1])
    return max(l, min(r - 1, x)), max(t, min(b - 1, y))


def to_som(point, rect, size):
    l, t, r, b = rect
    return ((point[0] - l) * size[0] // (r - l), (point[1] - t) * size[1] // (b - t))


def _box(image, size):
    """Average non-overlapping pixel bins, including the short final bins."""
    w, h = size
    if image.shape[:2] == (h, w):
        return image.copy()
    ys = np.arange(h + 1) * image.shape[0] // h
    xs = np.arange(w + 1) * image.shape[1] // w
    rows = np.add.reduceat(image, ys[:-1], axis=0, dtype=np.uint32)
    sums = np.add.reduceat(rows, xs[:-1], axis=1, dtype=np.uint32)
    area = np.diff(ys)[:, None] * np.diff(xs)
    return ((sums + area[:, :, None] // 2) // area[:, :, None]).astype(np.uint8)


def ahash(bgr):
    small = _box(bgr, (16, 16)) if min(bgr.shape[:2]) >= 16 else bgr[
        np.arange(16)[:, None] * bgr.shape[0] // 16, np.arange(16) * bgr.shape[1] // 16]
    gray = small @ np.array([0.114, 0.587, 0.299])
    return np.packbits(gray > gray.mean()).tobytes()


def _label(image, x, y, text, color):
    height, width = image.shape[:2]
    x = max(0, min(x, width - len(text) * 6 - 2))
    y = max(0, min(y, height - 9))
    image[y:y + 9, x:x + len(text) * 6 + 2] = (12, 18, 32)
    for char in text:
        for dy, bits in enumerate(_FONT[char], 1):
            for dx in range(5):
                if bits & (16 >> dx) and y + dy < height and x + dx + 1 < width:
                    image[y + dy, x + dx + 1] = color
        x += 6


def _draw(image, rect, elements, grid):
    h, w = image.shape[:2]
    if grid:
        for i in range(1, 8):
            image[i * h // 8, ::3] = _CYAN
            image[::3, i * w // 8] = _CYAN
        for i, col in enumerate("ABCDEFGH"):
            for j in range(8):
                _label(image, i * w // 8 + 2, j * h // 8 + 2, col + str(j + 1), _CYAN)
    for element in elements:
        bbox = element["bbox"]
        x, y = to_som(bbox[:2], rect, (w, h))
        r, b = to_som(bbox[2:], rect, (w, h))
        x, y, r, b = max(x, 0), max(y, 0), min(w, r), min(h, b)
        if x < r and y < b:
            image[[y, b - 1], x:r] = _GOLD
            image[y:b, [x, r - 1]] = _GOLD
            _label(image, x, y, f"[{element['element_id']}]", _GOLD)


def _png(rgb):
    h, w = rgb.shape[:2]
    rows = np.zeros((h, 1 + w * 3), dtype=np.uint8)
    rows[:, 1:] = rgb.reshape(h, w * 3)
    header = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    data = (capture.PNG + capture._chunk(b"IHDR", header)
            + capture._chunk(b"IDAT", zlib.compress(rows, 3)) + capture._chunk(b"IEND", b""))
    if capture._clean_png(data) != data:
        raise ValueError("UNSANITIZED_PNG")
    return data


def clean_png(bgr):
    """Unmarked local evidence for the capture CLI."""
    return _png(bgr[:, :, ::-1])


def annotate(bgr, rect, elements, grid_3d=True, max_width=1440):
    h, w = bgr.shape[:2]
    size = compute_downscale_size(w, h, min(1440, max_width))
    while True:
        rgb = _box(bgr[:, :, ::-1], size)
        _draw(rgb, rect, elements, grid_3d)
        png = _png(rgb)
        if len(png) < MAX_PNG:
            return png, size
        size = tuple(max(1, n * 3 // 4) for n in size)
