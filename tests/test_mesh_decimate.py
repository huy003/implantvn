"""V2-02 quadric collapse under permutations and simultaneous callers."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from ivn.mesh_decimate import MeshDecimateError, decimate_quadric
from ivn.mesh_ops import mesh_topology_report
from tests.margin_line_meshes import icosphere


def test_decimate_is_order_independent_and_preserves_protected_point():
    v, f = icosphere(3, 1)

    def run(seed):
        rng = np.random.default_rng(seed)
        order = rng.permutation(len(v))
        ids = np.argsort(order)
        return decimate_quadric(v[order], np.roll(ids[rng.permutation(f)], seed, axis=1),
                                keep_fraction=0.6, max_error_mm=1, protected_vertices=ids[:1])

    ref = run(0)
    assert ref.n_collapses and ref.euler == 2
    assert np.any(np.all(ref.vertices == v[0], axis=1))
    assert ref.volume_mm3 == pytest.approx(mesh_topology_report(ref.vertices, ref.faces).signed_volume)
    with ThreadPoolExecutor(2) as pool:
        for result in pool.map(run, range(1, 5)):
            np.testing.assert_array_equal(result.vertices, ref.vertices)
            np.testing.assert_array_equal(result.faces, ref.faces)
            assert result.volume_mm3 == ref.volume_mm3


def test_decimate_rejects_pinched_vertex():
    v, f = icosphere()
    right = v + v[0] - v[3]
    mapping = np.insert(np.arange(len(v), 2 * len(v) - 1), 3, 0)
    second = mapping[f]
    with pytest.raises(MeshDecimateError, match="Decimate input"):
        decimate_quadric(np.vstack((v, np.delete(right, 3, axis=0))), np.vstack((f, second)),
                         keep_fraction=0.9, max_error_mm=1)
