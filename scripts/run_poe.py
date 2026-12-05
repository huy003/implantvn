"""Proof-of-execution: chạy pipeline hình học trên phantom SYNTHETIC, xuất case JSON + ảnh before/after.

python3 -I run_poe.py OUT_DIR
"""
import json
import platform
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pydicom
import scipy

from ivn.geom import phantom as P
from ivn.geom.pipeline import run_case

out = Path(sys.argv[1] if len(sys.argv) > 1 else "poe_out")
out.mkdir(parents=True, exist_ok=True)
results = {}
for name, kw in {"standard": {}, "flipped_x_and_slice_order": dict(row_dir=(-1, 0, 0), col_dir=(0, 1, 0))}.items():
    d = tempfile.mkdtemp()
    P.write_phantom(d, **kw)
    r = run_case(d, min_wall_mm=1.5, error_budget_mm=1.0)
    masks = r.pop("_masks")
    results[name] = r
    if name == "standard":
        vol = masks["vol"]
        j = int(round(vol.lps_to_index([[0, 0, 0]])[0, 1]))  # lát coronal qua y = 0 (mặt cắt ngoài–trong)
        img = vol.data[:, j, :]
        ext = [P.BOX_MIN[0], P.BOX_MAX[0], P.BOX_MIN[2], P.BOX_MAX[2]]
        fig, ax = plt.subplots(1, 2, figsize=(10, 5.2))
        for a, title, show_aug in ((ax[0], "Trước: xương hiện hữu", False), (ax[1], "Sau: + vùng ghép dự kiến (mô phỏng)", True)):
            a.imshow(img, cmap="gray", origin="lower", extent=ext, vmin=-200, vmax=1500, aspect="equal")
            if show_aug:
                a.imshow(np.ma.masked_where(~masks["aug"][:, j, :], masks["aug"][:, j, :]), cmap="autumn",
                         origin="lower", extent=ext, alpha=0.75, aspect="equal")
            a.add_patch(plt.Rectangle((-2, -31), 4, 10, fill=False, ec="cyan", lw=1.5))
            a.set_xlim(-8, 8); a.set_ylim(-42, -18)
            a.set_title(title, fontsize=10); a.set_xlabel("x ngoài–trong (mm, LPS)"); a.set_ylabel("z (mm)")
        c = r["measurements"][0]
        fig.suptitle(f"SYNTHETIC PHANTOM — clearance tới ống TK {c['value_mm']} mm (GT {P.GT_CLEARANCE_MM}); "
                     f"V ghép dự kiến {r['augmentation']['planned_volume_mm3']} mm³ (GT {P.GT_AUG_MM3})", fontsize=9)
        fig.tight_layout()
        fig.savefig(out / "poe_before_after_synthetic.png", dpi=130)

env = {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
       "pydicom": pydicom.__version__, "platform": platform.platform()}
(out / "poe_case_synthetic.json").write_text(json.dumps({"environment": env, "ground_truth": {
    "canal_clearance_mm": P.GT_CLEARANCE_MM, "planned_augmentation_mm3": P.GT_AUG_MM3}, "runs": results},
    ensure_ascii=False, indent=2, default=lambda o: list(o) if isinstance(o, tuple) else str(o)), encoding="utf-8")
for k, r in results.items():
    a, c = r["augmentation"], r["measurements"][0]
    print(f"{k:28s} clearance={c['value_mm']:.2f}mm (GT {P.GT_CLEARANCE_MM}) after_budget={c['value_after_budget_mm']:.2f} "
          f"| V={a['planned_volume_mm3']:.1f}±{a['discretization_uncertainty_mm3']:.1f}mm³ (GT {P.GT_AUG_MM3}, naive {a['naive_center_sampling_mm3']:.1f}) "
          f"| width@crest={r['width_before'][0]['width_mm']} deficit@crest={r['width_before'][0]['deficit_mm']}")
print(json.dumps(env))
