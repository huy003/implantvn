"""Chay DentalSegmentator (nnU-Net, AI -> draft_ai) tren ca THAT roi ghi vao bundle (outputs/, gitignored).

    python scripts/run_real_segmentation.py --case real_lower [--device cpu]
    (SEG_HOME mac dinh ~/ImplantVN_seg: co venv/bin/nnUNetv2_predict va nnUNet_results/Dataset112_*)

Dung ivn.seg_runner (backend nnunet_cli). Khong ha nguong, khong tu dat mac dinh: thieu may/weights
-> loi tieng Viet. Ket qua gan nhan nguon ``DentalSegmentator (AI, can bac si duyet)``.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
for _p in (REPO_ROOT, REPO_ROOT / "slicer" / "ImplantVN"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

DATASET = "Dataset112_DentalSegmentator_v100"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--case", required=True)
    ap.add_argument("--device", default="cpu", choices=["cpu", "mps", "cuda", "auto"])
    ap.add_argument("--seg-home", type=Path, default=Path(os.environ.get("IVN_SEG_HOME", Path.home() / "ImplantVN_seg")))
    args = ap.parse_args(list(argv) if argv is not None else None)

    from ImplantVNLib.logic.real_segmentation import SegmentationUnavailable, run_real_segmentation

    try:
        info = run_real_segmentation(args.case, seg_home=args.seg_home, device=args.device)
    except SegmentationUnavailable as exc:
        print(f"KHOA Buoc 3: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(info, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
