"""Sinh mesh synthetic cho test/benchmark K21 (mặt tròn xoay, cầu). Không dữ liệu thật."""
from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np


def revolve(profile: np.ndarray, n_theta: int, noise: float = 0.0, seed: int = 0) -> Tuple[np.ndarray, np.ndarray]:
    """Mặt kín tròn xoay quanh trục z từ đường (r, z) đi từ trục dưới (r=0) lên trục trên (r=0).
    Pháp tuyến hướng ra ngoài. noise: độ lệch chuẩn dịch đỉnh (mm), seed cố định."""
    prof = np.asarray(profile, float)
    assert prof[0, 0] == 0 and prof[-1, 0] == 0
    th = 2 * np.pi * np.arange(n_theta) / n_theta
    verts = [(0.0, 0.0, prof[0, 1])]
    rings = []
    for r, z in prof[1:-1]:
        rings.append(len(verts))
        for t in th:
            verts.append((r * np.cos(t), r * np.sin(t), z))
    top = len(verts)
    verts.append((0.0, 0.0, prof[-1, 1]))
    F: List[Tuple[int, int, int]] = []
    r0 = rings[0]
    for j in range(n_theta):
        k = (j + 1) % n_theta
        F.append((0, r0 + k, r0 + j))
    for a, b in zip(rings[:-1], rings[1:]):
        for j in range(n_theta):
            k = (j + 1) % n_theta
            F.append((a + j, a + k, b + k))
            F.append((a + j, b + k, b + j))
    rl = rings[-1]
    for j in range(n_theta):
        k = (j + 1) % n_theta
        F.append((top, rl + j, rl + k))
    V = np.array(verts)
    if noise > 0:
        V = V + np.random.RandomState(seed).normal(0, noise, V.shape)
    return V, np.array(F, dtype=np.int64)


def resample(poly: np.ndarray, h: float, phase: float = 0.0) -> np.ndarray:
    """Lấy mẫu đa tuyến (r,z) đều theo độ dài cung, bước ~h, giữ hai đầu; phase in [0,1) dịch các mẫu giữa."""
    poly = np.asarray(poly, float)
    seg = np.linalg.norm(np.diff(poly, axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)])
    n = max(int(round(s[-1] / h)), 2)
    t = (np.arange(n + 1) + phase * (np.arange(n + 1) > 0) * (np.arange(n + 1) < n)) * s[-1] / n
    r = np.interp(t, s, poly[:, 0])
    z = np.interp(t, s, poly[:, 1])
    out = np.stack([r, z], axis=1)
    out[0] = poly[0]
    out[-1] = poly[-1]
    return out


def stump_with_shoulder(h: float, n_theta: int, *, r_low=5.0, r_up=4.0, z_margin=3.0, z_top=7.0,
                        noise=0.0, seed=0, aligned=False):
    """Trụ có vai: thân dưới bán kính r_low tới z_margin, vai phẳng vào r_up, thân trên tới z_top.
    Gờ lồi (margin) là vòng bán kính r_low ở z = z_margin. aligned=True: chèn đỉnh đúng tại góc."""
    corners = np.array([[0, 0], [r_low, 0], [r_low, z_margin], [r_up, z_margin], [r_up, z_top], [0, z_top]], float)
    if aligned:
        pieces = [resample(corners[i:i + 2], h)[:-1 if i < len(corners) - 2 else None] for i in range(len(corners) - 1)]
        prof = np.vstack(pieces)
    else:
        prof = resample(corners, h, phase=0.37)
    return revolve(prof, n_theta, noise, seed)


def stump_with_groove(h: float, n_theta: int, *, r=5.0, z_groove=3.0, depth=0.5, half_width=0.5, z_top=7.0,
                      noise=0.0, seed=0):
    corners = np.array([[0, 0], [r, 0], [r, z_groove - half_width], [r - depth, z_groove],
                        [r, z_groove + half_width], [r, z_top], [0, z_top]], float)
    return revolve(resample(corners, h, phase=0.37), n_theta, noise, seed)


def icosphere(radius: float = 1.0, sub: int = 0) -> Tuple[np.ndarray, np.ndarray]:
    t = (1 + 5 ** 0.5) / 2
    V = np.array([(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t), (0, -1, -t), (0, 1, -t),
                  (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)], float)
    V /= np.linalg.norm(V, axis=1)[:, None]
    F = np.array([(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2),
                  (10, 7, 6), (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5),
                  (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)])
    for _ in range(sub):
        cache = {}
        Vl = list(V)
        newF = []

        def mid(a, b):
            k = (min(a, b), max(a, b))
            if k not in cache:
                m = Vl[a] + Vl[b]
                cache[k] = len(Vl)
                Vl.append(m / np.linalg.norm(m))
            return cache[k]
        for a, b, c in F:
            ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
            newF += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        V = np.array(Vl)
        F = np.array(newF)
    return V * radius, F.astype(np.int64)


def jittered_uv_sphere(radius: float, n_lat: int, n_lon: int, jitter: float, seed: int):
    """Cầu lat-long với đỉnh lệch ngẫu nhiên trong tham số (sinh tam giác tù); đỉnh vẫn nằm trên cầu."""
    rs = np.random.RandomState(seed)
    lat = np.linspace(0, np.pi, n_lat + 1)[1:-1]
    V = [(0, 0, radius)]
    for i, la in enumerate(lat):
        for j in range(n_lon):
            la2 = la + jitter * (np.pi / n_lat) * rs.uniform(-1, 1)
            lo = 2 * np.pi * (j + jitter * rs.uniform(-1, 1)) / n_lon
            V.append((radius * np.sin(la2) * np.cos(lo), radius * np.sin(la2) * np.sin(lo), radius * np.cos(la2)))
    V.append((0, 0, -radius))
    V = np.array(V)
    F = []
    for j in range(n_lon):
        k = (j + 1) % n_lon
        F.append((0, 1 + j, 1 + k))
    for i in range(n_lat - 2):
        a = 1 + i * n_lon
        b = a + n_lon
        for j in range(n_lon):
            k = (j + 1) % n_lon
            F.append((a + j, b + j, b + k))
            F.append((a + j, b + k, a + k))
    last = 1 + (n_lat - 2) * n_lon
    bot = len(V) - 1
    for j in range(n_lon):
        k = (j + 1) % n_lon
        F.append((bot, last + k, last + j))
    return V, np.array(F, dtype=np.int64)


def revolve_open(profile, n_theta: int, noise: float = 0.0, seed: int = 0):
    """Mặt tròn xoay HỞ quanh trục z từ đường (r,z); điểm có r=0 là đỉnh cực đơn. Hướng mặt theo quy ước của `revolve`:
    pháp tuyến = (dz, -dr) xoay quanh trục (đi từ ngoài vào trong ở mặt trên cho pháp tuyến +z)."""
    prof = np.asarray(profile, float)
    th = 2 * np.pi * np.arange(n_theta) / n_theta
    verts: List[Tuple[float, float, float]] = []
    rows = []  # mỗi phần tử: ('pole', idx) hoặc ('ring', start)
    for r, z in prof:
        if r == 0.0:
            rows.append(("pole", len(verts)))
            verts.append((0.0, 0.0, z))
        else:
            rows.append(("ring", len(verts)))
            for t in th:
                verts.append((r * np.cos(t), r * np.sin(t), z))
    F: List[Tuple[int, int, int]] = []
    for (ka, a), (kb, b) in zip(rows[:-1], rows[1:]):
        for j in range(n_theta):
            k = (j + 1) % n_theta
            if ka == "ring" and kb == "ring":
                F.append((a + j, a + k, b + k))
                F.append((a + j, b + k, b + j))
            elif ka == "pole":
                F.append((a, b + k, b + j))
            else:
                F.append((b, a + j, a + k))
    V = np.array(verts)
    if noise > 0:
        V = V + np.random.RandomState(seed).normal(0, noise, V.shape)
    return V, np.array(F, dtype=np.int64)
