"""Benchmark K19 (bằng chứng cho mục KHÔNG triển khai): tiền lọc landmark "nằm trên men răng" kiểu AREG.

Nguồn ý tưởng: SlicerAutomatedDentalTools@ceebe4e AREG_IOSCBCT/AREG_IOSCBCT.py:896-937 ``_landmarks_on_enamel``
(đỉnh cửa sổ ±2 voxel quanh landmark >= mức half-maximum thì mới coi là trên răng). Nguyên mẫu dưới đây tự viết.
Phantom khớp cắn đóng: cung đối diện (soi gương theo z, khe 1.5 mm) được thêm vào volume. Làm lệch k landmark CBCT
(mô phỏng ALI đặt nhầm) rồi so: đăng ký mặc định vs đăng ký sau khi loại landmark bị đánh dấu.
Chạy: PYTHONPATH=. python scripts/bench_k19_enamel.py
"""
from __future__ import annotations

import pathlib
import sys
import tempfile

import numpy as np

from ivn.geom.dicom_io import Volume, load_series
from ivn.geom.phantom_ios import make_ios_cbct_phantom
from ivn.reg import (
    RegistrationConfig,
    _crop_volume_roi,
    _estimate_iso_and_metal_mask,
    register_ios_to_cbct,
)

CFG = RegistrationConfig(
    max_heldout_tre_mm=0.50, max_surface_rms_mm=0.50, min_icp_fitness=0.40, max_landmark_drift_mm=2.5,
    min_landmark_pairs=4, min_landmark_spread_ratio=0.10, max_scale_deviation=0.08, min_reference_teeth=4,
)
N_SEEDS = 4
GOOD_TRE_MM = 0.30
_CACHE: dict = {}
_TMP = tempfile.TemporaryDirectory()


def phantom(seed):
    if seed not in _CACHE:
        d = pathlib.Path(_TMP.name) / ("p%d" % seed)
        p = make_ios_cbct_phantom(out_dir=d, noise_sd_mm=0.05, landmark_noise_sd_mm=1.2, missing_teeth=(6,), seed=seed)
        _CACHE[seed] = (p, load_series(p["cbct_dicom_dir"]))
    return _CACHE[seed]


def closed_bite(p, vol, gap=1.5):
    zmir = float(p["cbct_surface_vertices"][:, 2].max()) + gap / 2
    nk = vol.data.shape[0]
    sz = vol.spacing[2]
    z0 = float(vol.affine[2, 3])
    nk_new = int(np.ceil((2 * zmir - z0 - z0) / sz)) + 1
    data = np.full((nk_new,) + vol.data.shape[1:], -1000.0, np.float32)
    data[:nk] = vol.data
    teeth = vol.data > 1500
    km = np.rint((2 * zmir - (z0 + np.arange(nk) * sz) - z0) / sz).astype(int)
    for k in range(nk):
        if 0 <= km[k] < nk_new:
            data[km[k]] = np.where(teeth[k], vol.data[k], data[km[k]])
    return Volume(data=data, affine=vol.affine.copy(), spacing=vol.spacing, series_uid="closed", provenance={})


def on_enamel(vol, lm, radius=2):
    roi, ra = _crop_volume_roi(vol, vol.affine, lm, margin_mm=12.0)
    est = _estimate_iso_and_metal_mask(roi, ra, vol.spacing, lm, None)
    if est is None:
        return np.ones(len(lm), bool)
    ijk = np.rint(vol.lps_to_index(lm)).astype(int)
    nk, nj, ni = vol.data.shape
    out = []
    for i, j, k in ijk:
        if not (0 <= i < ni and 0 <= j < nj and 0 <= k < nk):
            out.append(False)
            continue
        w = vol.data[max(k - radius, 0):k + radius + 1, max(j - radius, 0):j + radius + 1, max(i - radius, 0):i + radius + 1]
        out.append(float(w.max()) >= est[0])
    return np.array(out)


def run(seed, k, disp, filt):
    p, v0 = phantom(seed)
    vol = closed_bite(p, v0)
    fc = p["fit_landmarks_cbct"].copy()
    fi = p["fit_landmarks_ios"].copy()
    idx = np.random.default_rng(seed).choice(len(fc), size=k, replace=False)
    for i in idx:
        fc[i] += np.asarray(disp, float)
    keep = on_enamel(vol, fc) if filt else np.ones(len(fc), bool)
    r = register_ios_to_cbct(
        p["ios_vertices"], p["ios_faces"], vol, fit_landmarks_ios=fi[keep], fit_landmarks_cbct=fc[keep],
        eval_landmarks_ios=p["eval_landmarks_ios"], eval_landmarks_cbct=p["eval_landmarks_cbct"],
        reference_tooth_count=p["tooth_count"], config=CFG)
    return r.heldout_tre_mm, r.gate.passed, int((~keep).sum()), int(len(set(np.where(~keep)[0]) - set(idx)))


def main():
    cases = {"+z2.0": (0, 0, 2.0), "+z3.5": (0, 0, 3.5), "+z6": (0, 0, 6.0), "lat3": (3.0, 0, 0), "lat6": (6.0, 0, 0)}
    tot = {False: [0, 0, 0], True: [0, 0, 0]}  # đúng(pass&TRE<=good), qua cổng, qua cổng nhưng TRE xấu
    n = 0
    print("case | k | mặc định: TRE max, qua cổng, đúng | lọc: TRE max, qua cổng, đúng, số landmark bị loại, loại nhầm")
    for name, disp in cases.items():
        for k in (1, 2, 3):
            cells = {}
            for filt in (False, True):
                rows = [run(s, k, disp, filt) for s in range(N_SEEDS)]
                good = sum(1 for r in rows if r[1] and r[0] <= GOOD_TRE_MM)
                psd = sum(1 for r in rows if r[1])
                bad = sum(1 for r in rows if r[1] and r[0] > GOOD_TRE_MM)
                tot[filt][0] += good
                tot[filt][1] += psd
                tot[filt][2] += bad
                cells[filt] = "TRE max %.3f, qua %d/%d, đúng %d, loại %d, nhầm %d" % (
                    max(r[0] for r in rows), psd, N_SEEDS, good, sum(r[2] for r in rows), sum(r[3] for r in rows))
            n += N_SEEDS
            print("%s | %d | %s | %s" % (name, k, cells[False], cells[True]))
            sys.stdout.flush()
    for filt in (False, True):
        print("TỔNG %s (n=%d): đúng %d, qua cổng %d, qua cổng nhưng TRE>%.2f: %d" % (
            "lọc landmark" if filt else "mặc định", n, tot[filt][0], tot[filt][1], GOOD_TRE_MM, tot[filt][2]))


if __name__ == "__main__":
    main()
