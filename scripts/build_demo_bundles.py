"""Dung bundle demo (npz + json + sha256 manifest) NGOAI Slicer cho module ImplantVN.

    python scripts/build_demo_bundles.py [--out outputs/demo_bundles] [--cases r46,r16]

Can Python co numpy/scipy/matplotlib (khong phai Python cua Slicer). Chi phantom tong hop.
"""
from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path
from typing import Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent
for _p in (REPO_ROOT, REPO_ROOT / "slicer" / "ImplantVN"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))


def build_bundles(out_root: Path, cases: Sequence[str]) -> list:
    from ImplantVNLib.logic.demo_bundle_io import save_bundle
    from ImplantVNLib.logic.demo_case import build_demo_bundle

    written = []
    for key in cases:
        with tempfile.TemporaryDirectory(prefix=f"ivn_bundle_{key}_") as tmp:
            bundle = build_demo_bundle(key, out_dir=Path(tmp))
            written.append(save_bundle(bundle, Path(out_root) / key))
    return written


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "outputs" / "demo_bundles")
    ap.add_argument("--cases", default="r46,r16")
    args = ap.parse_args(list(argv) if argv is not None else None)
    cases = [c.strip().lower() for c in args.cases.split(",") if c.strip()]
    try:
        for path in build_bundles(args.out, cases):
            print(f"OK: {path}")
    except Exception as exc:  # noqa: BLE001
        print(f"LOI: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
