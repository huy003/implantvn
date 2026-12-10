"""Dung bundle ca THAT (BlueSky, an danh, CHI NOI BO) vao outputs/demo_bundles/ (gitignored).

    IVN_EXTERNAL_SAMPLES_DIR=/duong/dan/blueskybio python scripts/build_real_sample_bundles.py [--cases real_lower,real_upper]

Khong bao gio commit bundle hay du lieu goc. Doc bang ivn.* (du lieu khong tin cay).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
for _p in (REPO_ROOT, REPO_ROOT / "slicer" / "ImplantVN"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cases", default="real_lower,real_upper")
    args = ap.parse_args(list(argv) if argv is not None else None)
    from ImplantVNLib.logic.real_sample import (
        ENV_VAR, build_real_sample_bundle, external_samples_dir, real_bundle_dir, save_real_bundle,
    )

    root = external_samples_dir()
    if root is None:
        print(f"LOI: chua dat {ENV_VAR} (hoac config/external_samples.local.json)", file=sys.stderr)
        return 1
    rc = 0
    for key in [c.strip().lower() for c in args.cases.split(",") if c.strip()]:
        try:
            b = build_real_sample_bundle(key, root)
            print(f"OK: {save_real_bundle(b, real_bundle_dir(key))}")
            for st, why in sorted(b.locks.items()):
                print(f"  khoa Buoc {st}: {why}")
        except Exception as exc:  # noqa: BLE001
            print(f"LOI {key}: {type(exc).__name__}: {exc}", file=sys.stderr)
            rc = 1
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
