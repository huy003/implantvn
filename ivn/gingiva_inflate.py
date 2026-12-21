"""XF-11 · Biến dạng nướu có nhãn trong CBCT_LPS (mm), ESTIMATED."""

from __future__ import annotations

import json
from collections import deque
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix

from ivn.mesh_ops import _build_edge_table, _check_mesh, _pinch_vertices, _unit_face_normals
from ivn.mesh_qc import MeshError
from ivn.mesh_selfint import self_intersections


class GingivaInflateError(MeshError):
    """Không đủ đầu vào hoặc không thể kiểm chứng lưới sau biến dạng."""


@lru_cache(maxsize=1)
def load_gingiva_preset():
    path = Path(__file__).resolve().parents[1] / "config" / "presets" / "gingiva_bsr_observed.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("preset_source") != "bsr_observed" or data.get("requires_doctor_confirmation") is not True:
        raise GingivaInflateError("Preset nướu cần nguồn bsr_observed và xác nhận của bác sĩ")
    return data


def _neighborhoods(vertices, edges, active, radius):
    """BP!140c610c0: BFS theo khoảng cách tới tâm gốc.

    The CSR starts with the center and its full one-ring. A movable vertex
    belongs to a valid triangle, so BP!140c60180's fewer-than-two fallback
    (BP!140c602d0) is unnecessary for these inputs.
    """
    n = len(vertices)
    start, end = np.concatenate((edges, edges[:, ::-1])).T
    graph = csr_matrix((np.ones(len(start)), (start, end)), shape=(n, n))
    rows, cols, weights = [], [], []
    for row, center in enumerate(active):
        adjacent = graph.indices[graph.indptr[center]:graph.indptr[center + 1]]
        seen = {int(center), *adjacent}
        indices = [int(center), *adjacent]
        values = [1.0] * len(indices)
        queue = deque(adjacent)
        while queue:
            vertex = queue.popleft()
            candidates = graph.indices[graph.indptr[vertex]:graph.indptr[vertex + 1]]
            for other in candidates:
                if other in seen:
                    continue
                seen.add(other)
                distance = np.linalg.norm(vertices[other] - vertices[center])
                if distance <= radius:
                    indices.append(other)
                    values.append(radius - distance)
                    queue.append(other)
        total = sum(values)
        rows.extend([row] * len(indices))
        cols.extend(indices)
        weights.extend(value / total for value in values)
        # BP!140c5ede0 appends the center at unit weight after normalization.
        rows.append(row)
        cols.append(center)
        weights.append(1.0)
    return csr_matrix((weights, (rows, cols)), shape=(len(active), n))


def _sphere_step(current, origin, normals, amount):
    """BP!140c60c60: project to the displacement sphere.

    At d >= A, measure ||X-O|| before normalizing (BP!140c60c60:182–204).
    This corrects the radius to A instead of applying the erroneous A-1 step.
    """
    radial = current - origin
    projected = radial - normals * np.sum(radial * normals, axis=1)[:, None]
    distance = np.linalg.norm(projected, axis=1)
    inside = distance < amount
    step = np.empty_like(current)
    height = np.sqrt(amount**2 - distance[inside]**2)
    step[inside] = projected[inside] + normals[inside] * height[:, None] - radial[inside]
    length = np.linalg.norm(radial[~inside], axis=1)
    step[~inside] = radial[~inside] * ((amount - length) / length)[:, None]
    return step


def inflate_labeled_gingiva(V, F, labels, *, amount_mm, jaw, target_label=-1, n_iters=100):
    """Return a vertex copy for the original triangular faces with integer per-face labels.

    BP!140044f00/1403db050/140c5faa0/140c60690/140c61a60 define the levels,
    iteration and update. BP!140c5f2a0/140c5f500 bound z in the occlusal frame.
    Supply CBCT_LPS vertices with outward face winding.
    BP!140c60880 filters label seams. XF-11 also pins open mesh boundaries,
    rejects undefined normals and checks the deformed patch for self-intersection.
    """
    vertices, faces = _check_mesh(V, F)
    settings = load_gingiva_preset()["inflation"]
    if (isinstance(amount_mm, (bool, np.bool_))
            or not isinstance(amount_mm, (int, float, np.integer, np.floating))
            or amount_mm not in settings["amounts_mm"]):
        raise GingivaInflateError("Chọn một trong năm mức đệm nướu của preset")
    if jaw not in ("upper", "lower"):
        raise GingivaInflateError("UNKNOWN — Cần xác định hàm trên hoặc hàm dưới")
    label_array = np.asarray(labels)
    if (label_array.shape != (len(faces),) or label_array.dtype.kind not in "iu"
            or isinstance(target_label, (bool, np.bool_))
            or not isinstance(target_label, (int, np.integer))):
        raise GingivaInflateError("UNKNOWN — Thiếu nhãn nguyên răng–nướu theo mặt IOS")
    if isinstance(n_iters, (bool, np.bool_)) or not isinstance(n_iters, (int, np.integer)) or n_iters < 1:
        raise GingivaInflateError("Số vòng tăng nướu phải là số nguyên dương")
    result = vertices.copy()
    if amount_mm == 0:
        return result

    _, valid = _unit_face_normals(vertices, faces)
    if not np.all(valid):
        raise GingivaInflateError("UNKNOWN — IOS có tam giác suy biến")
    topology = _build_edge_table(faces, len(vertices))
    edges = topology.unique_edges()
    if np.any(topology.group_count > 2):
        raise GingivaInflateError("UNKNOWN — IOS có cạnh phi đa tạp")
    shared = topology.group_start[topology.group_count == 2]
    if np.any(topology.a[topology.order[shared]] == topology.a[topology.order[shared + 1]]):
        raise GingivaInflateError("UNKNOWN — Các mặt IOS chung cạnh có chiều không nhất quán")
    if np.any(_pinch_vertices(faces, topology, len(vertices))):
        raise GingivaInflateError("UNKNOWN — IOS có đỉnh phi đa tạp")
    target = label_array == target_label
    movable = np.zeros(len(vertices), dtype=bool)
    movable[faces[target]] = True
    movable[faces[~target]] = False
    movable[edges[topology.group_count == 1]] = False
    active = np.flatnonzero(movable)
    if not len(active):
        raise GingivaInflateError("UNKNOWN — Không có đỉnh nướu trong miền có thể dịch")
    affected = np.flatnonzero(np.any(movable[faces], axis=1))
    neighbor = _neighborhoods(vertices, edges, active, settings["neighbor_radius_factor"] * amount_mm)
    weight_sum = np.asarray(neighbor.sum(axis=1))
    origin = vertices[active]
    referenced_z = vertices[np.unique(faces), 2]
    z_limit = referenced_z.max() if jaw == "upper" else referenced_z.min()
    tolerance = settings["convergence_factor"] * amount_mm
    reference = origin[0]

    for iteration in range(n_iters):
        face_normals, valid = _unit_face_normals(result, faces)
        if not np.all(valid):
            raise GingivaInflateError("UNKNOWN — Tăng nướu tạo tam giác suy biến")
        vertex_normals = np.stack([
            np.bincount(faces.ravel(), weights=np.repeat(face_normals[:, axis], 3), minlength=len(vertices))
            for axis in range(3)
        ], axis=1)
        lengths = np.linalg.norm(vertex_normals, axis=1)
        np.divide(vertex_normals, lengths[:, None], out=vertex_normals, where=lengths[:, None] > 0)
        normals = neighbor @ vertex_normals
        lengths = np.linalg.norm(normals, axis=1)
        if np.any(lengths <= np.finfo(np.float64).eps):
            raise GingivaInflateError("UNKNOWN — Không xác định được pháp tuyến nướu")
        normals /= lengths[:, None]
        current = result[active]
        sphere = _sphere_step(current, origin, normals, amount_mm)
        laplace = neighbor @ (result - reference) - weight_sum * (current - reference)
        t = (iteration + 1) / n_iters
        delta = (np.exp(-(t - 0.5)**2) * sphere + np.exp(-(t / 1.25)**2) * laplace) / np.sqrt(n_iters)
        new_z = current[:, 2] + delta[:, 2]
        delta[new_z > z_limit if jaw == "upper" else new_z < z_limit] = 0.0
        result[active] = current + delta
        if np.linalg.norm(delta, axis=1).max() < tolerance:
            break

    _, valid = _unit_face_normals(result, faces[affected])
    if not np.all(valid) or self_intersections(result, faces, query=affected, check_patch=True)[0] > 0:
        raise GingivaInflateError("UNKNOWN — Lưới nướu sau biến dạng suy biến hoặc tự cắt")
    return result
