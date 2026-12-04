"""Unit + phantom hình học độc lập cho WP-01b (ivn/mesh_qc.py). 100% SYNTHETIC."""
import numpy as np
import pytest

from ivn.mesh_qc import MeshError, check_mesh, check_units


def _closed_box_mesh(dx: float = 50.0, dy: float = 30.0, dz: float = 12.0, origin=(0.0, 0.0, 0.0)):
    """Hộp kín giải tích: 8 đỉnh, 12 tam giác, mọi cạnh bậc 2 (manifold kín)."""
    ox, oy, oz = origin
    v = np.array(
        [
            [ox, oy, oz],
            [ox + dx, oy, oz],
            [ox + dx, oy + dy, oz],
            [ox, oy + dy, oz],
            [ox, oy, oz + dz],
            [ox + dx, oy, oz + dz],
            [ox + dx, oy + dy, oz + dz],
            [ox, oy + dy, oz + dz],
        ],
        dtype=float,
    )
    f = np.array(
        [
            [0, 2, 1], [0, 3, 2],  # đáy z = oz
            [4, 5, 6], [4, 6, 7],  # nắp z = oz + dz
            [0, 1, 5], [0, 5, 4],  # mặt y = oy
            [2, 3, 7], [2, 7, 6],  # mặt y = oy + dy
            [0, 4, 7], [0, 7, 3],  # mặt x = ox
            [1, 2, 6], [1, 6, 5],  # mặt x = ox + dx
        ],
        dtype=np.int64,
    )
    return v, f


def test_analytic_closed_box_passes_qc_and_bbox_exact():
    v, f = _closed_box_mesh(50.0, 30.0, 12.0, origin=(-25.0, -15.0, -6.0))
    assert check_units(v) == "mm"
    r = check_mesh(v, f)
    assert r["n_vertices"] == 8
    assert r["n_faces"] == 12
    assert r["degenerate_faces"] == 0
    assert r["non_manifold_edges"] == 0
    assert r["bbox_mm"]["min"] == pytest.approx([-25.0, -15.0, -6.0])
    assert r["bbox_mm"]["max"] == pytest.approx([25.0, 15.0, 6.0])
    assert r["bbox_mm"]["size"] == pytest.approx([50.0, 30.0, 12.0])
    assert r["ok"] is True


def test_open_manifold_surface_with_boundary_passes():
    """Lưới mở giống bề mặt IOS (cạnh biên bậc 1, cạnh trong bậc 2) -> non_manifold_edges == 0."""
    xs = np.linspace(0.0, 40.0, 3)
    ys = np.linspace(0.0, 30.0, 3)
    gx, gy = np.meshgrid(xs, ys, indexing="xy")
    v = np.c_[gx.ravel(), gy.ravel(), np.zeros(9)]
    # 4 ô vuông -> 8 tam giác
    f = np.array(
        [
            [0, 1, 4], [0, 4, 3],
            [1, 2, 5], [1, 5, 4],
            [3, 4, 7], [3, 7, 6],
            [4, 5, 8], [4, 8, 7],
        ],
        dtype=int,
    )
    assert check_units(v) == "mm"
    r = check_mesh(v, f)
    assert r["n_vertices"] == 9
    assert r["n_faces"] == 8
    assert r["degenerate_faces"] == 0
    assert r["non_manifold_edges"] == 0
    assert r["bbox_mm"]["size"] == pytest.approx([40.0, 30.0, 0.0])
    assert r["ok"] is True


def test_non_manifold_t_junction_and_double_fin_detected():
    """Đáp án giải tích: 3 mặt chung 1 cạnh -> non_manifold_edges == 1; 2 cạnh như vậy -> 2."""
    v = np.array(
        [
            [0.0, 0.0, 0.0],
            [10.0, 0.0, 0.0],
            [5.0, 10.0, 0.0],
            [5.0, -10.0, 0.0],
            [5.0, 0.0, 10.0],  # vây thứ 3 chung cạnh (0, 1)
        ]
    )
    f_one = np.array([[0, 1, 2], [1, 0, 3], [0, 1, 4]])
    r1 = check_mesh(v, f_one)
    assert r1["degenerate_faces"] == 0
    assert r1["non_manifold_edges"] == 1
    assert r1["ok"] is False

    # Thêm 2 mặt nữa chung cạnh (0, 2) -> cạnh (0, 2) có 3 mặt -> tổng 2 cạnh non-manifold
    v2 = np.vstack([v, [[0.0, 10.0, 5.0], [0.0, 10.0, -5.0]]])
    f_two = np.vstack([f_one, [[0, 2, 5], [0, 2, 6]]])
    r2 = check_mesh(v2, f_two)
    assert r2["degenerate_faces"] == 0
    assert r2["non_manifold_edges"] == 2
    assert r2["ok"] is False


def test_duplicate_vertex_index_face_is_degenerate_without_false_non_manifold():
    v = np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [0.0, 10.0, 0.0]])
    f = np.array([[0, 1, 2], [0, 0, 1]])
    r = check_mesh(v, f)
    assert r["degenerate_faces"] == 1
    assert r["non_manifold_edges"] == 0
    assert r["ok"] is False


def test_units_rejects_cm_micrometer_point_and_non_finite_without_mutating():
    arch = np.array([[0.0, 0.0, 0.0], [50.0, 30.0, 10.0]])
    arch_cm = arch * 0.1  # 5 cm -> quá nhỏ so với mm
    arch_um = arch * 1000.0  # 50000 µm -> quá lớn so với mm
    before = arch_cm.copy()

    with pytest.raises(MeshError, match="đơn vị"):
        check_units(arch_cm)
    assert np.array_equal(arch_cm, before)  # không tự sửa tọa độ

    with pytest.raises(MeshError, match="đơn vị"):
        check_units(arch_um)

    with pytest.raises(MeshError, match="đơn vị"):
        check_units(np.array([[1.0, 2.0, 3.0], [1.0, 2.0, 3.0]]))

    with pytest.raises(MeshError):
        check_units(np.array([[0.0, np.nan, 0.0], [50.0, 30.0, 0.0]]))


def test_check_mesh_fail_closed_on_invalid_inputs():
    v = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    f = np.array([[0, 1, 2]])

    with pytest.raises(MeshError):
        check_mesh(np.zeros((2, 3)), f)
    with pytest.raises(MeshError):
        check_mesh(np.zeros((3, 2)), f)
    with pytest.raises(MeshError):
        check_mesh(v, np.zeros((0, 3), dtype=int))
    with pytest.raises(MeshError):
        check_mesh(v, np.array([[0.0, 1.0, 2.0]]))
    with pytest.raises(MeshError):
        check_mesh(v, np.array([[0, 1, 3]]))
    with pytest.raises(MeshError):
        check_mesh(v, np.array([[-1, 1, 2]]))
    v_inf = v.copy()
    v_inf[0, 0] = np.inf
    with pytest.raises(MeshError):
        check_mesh(v_inf, f)
