"""Kiem tra cuc bo tren du lieu THAT (BlueSky, an danh, chi noi bo). Bo qua (exit 0) neu thieu IVN_EXTERNAL_SAMPLES_DIR.

    IVN_EXTERNAL_SAMPLES_DIR=<dir> python scripts/real_sample_check.py

Dung bundle vao thu muc tam (khong ghi outputs/), kiem tra dims/affine/luoi va cac khoa fail-closed.
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
for _p in (REPO_ROOT, REPO_ROOT / "slicer" / "ImplantVN"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))


def main() -> int:
    from ImplantVNLib.logic import real_sample as rs

    root = rs.external_samples_dir()
    if root is None or not root.is_dir():
        print(f"SKIP: chua dat {rs.ENV_VAR}")
        return 0
    with tempfile.TemporaryDirectory(prefix="ivn_real_check_") as tmp:
        for key in rs.REAL_CASE_KEYS:
            b = rs.build_real_sample_bundle(key, root)
            assert b.data_kind == rs.REAL_DATA_KIND != "SYNTHETIC_PHANTOM"
            assert b.volume_data.ndim == 3 and b.volume_data.size > 1e6, "CBCT qua nho"
            assert b.meshes, "khong doc duoc luoi nao"
            assert set(b.locks) == set(range(2, 10)), "moi buoc 2..9 phai bi khoa kem ly do (thieu du lieu)"
            assert all(v.strip() for v in b.locks.values())
            d = rs.save_real_bundle(b, Path(tmp) / key)
            b2 = rs.load_real_bundle(d)
            assert (b2.volume_data == b.volume_data).all() and b2.locks == b.locks
            print(f"OK {key}: dims={b.meta['dims_kji']} spacing={b.meta['spacing_mm'][0]:.3f} "
                  f"meshes={[(m['name'], round(m['inside_fov_fraction'], 2)) for m in b.meta['meshes']]}")
    print("PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
