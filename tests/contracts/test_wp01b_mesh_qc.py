"""Contract WP-01b. Không sửa file này khi implement."""
import numpy as np
import pytest

from ivn.mesh_qc import MeshError, check_mesh, check_units

pytestmark = pytest.mark.xfail(strict=True, reason="WP-01b chưa implement")


def _arch(scale=1.0):
    t = np.linspace(0, np.pi, 400)
    v = np.c_[25 * np.cos(t), 30 * np.sin(t), np.zeros_like(t)] * scale   # cung ~50x30 mm
    return v


def test_mm_accepted_meter_and_inch_rejected():
    assert check_units(_arch()) == "mm"
    with pytest.raises(MeshError, match="đơn vị"):
        check_units(_arch(0.001))
    with pytest.raises(MeshError, match="đơn vị"):
        check_units(_arch(1 / 25.4))


def test_degenerate_faces_reported():
    v = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [2, 0, 0]], float)
    f = np.array([[0, 1, 2], [0, 1, 3]])           # mặt 2 suy biến (thẳng hàng)
    r = check_mesh(v, f)
    assert r["degenerate_faces"] == 1 and r["ok"] is False
