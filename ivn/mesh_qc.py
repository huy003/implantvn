"""F01 — QC mesh IOS/bite. WP-01b (giao implementation agent). Hợp đồng: tests/contracts/test_wp01b_mesh_qc.py."""
from __future__ import annotations

import numpy as np


class MeshError(Exception):
    pass


def check_units(vertices: np.ndarray) -> str:
    """Trả 'mm' nếu kích thước cung răng hợp lý; raise MeshError nếu nghi mét/inch. Không tự sửa."""
    raise NotImplementedError("WP-01b")


def check_mesh(vertices: np.ndarray, faces: np.ndarray) -> dict:
    """Trả {'n_vertices','n_faces','degenerate_faces','non_manifold_edges','bbox_mm','ok'}."""
    raise NotImplementedError("WP-01b")
