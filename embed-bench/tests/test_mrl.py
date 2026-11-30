import numpy as np

from embed_bench.embed.mrl import l2_normalize, slice_mrl


def test_l2_normalize_unit_norms():
    vectors = np.array([[3.0, 4.0], [0.0, 0.0]], dtype=np.float32)
    normalized = l2_normalize(vectors)
    assert np.allclose(normalized[0], [0.6, 0.8])
    assert np.all(np.isfinite(normalized))


def test_slice_mrl_renormalizes():
    rng = np.random.default_rng(0)
    vectors = rng.normal(size=(8, 16)).astype(np.float32)
    sliced = slice_mrl(vectors, 4)
    assert sliced.shape == (8, 4)
    assert np.allclose(np.linalg.norm(sliced, axis=-1), 1.0, atol=1e-5)


def test_slice_mrl_rejects_growth():
    rng = np.random.default_rng(0)
    vectors = rng.normal(size=(2, 8)).astype(np.float32)
    try:
        slice_mrl(vectors, 16)
    except ValueError:
        return
    raise AssertionError("expected ValueError when dim exceeds native")
