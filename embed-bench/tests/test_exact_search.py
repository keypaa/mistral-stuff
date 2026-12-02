import numpy as np

from embed_bench.quality.exact_search import exact_topk, save_shards


def test_exact_topk_matches_naive():
    rng = np.random.default_rng(42)
    docs = rng.normal(size=(50, 16)).astype(np.float32)
    queries = rng.normal(size=(4, 16)).astype(np.float32)
    sims = queries @ docs.T
    naive = np.argsort(-sims, axis=1)[:, :5]

    _, top_idx = exact_topk(queries, [docs], 5)
    assert np.array_equal(top_idx, naive)


def test_exact_topk_across_shards():
    rng = np.random.default_rng(42)
    docs = rng.normal(size=(50, 16)).astype(np.float32)
    queries = rng.normal(size=(4, 16)).astype(np.float32)
    sims = queries @ docs.T
    naive = np.argsort(-sims, axis=1)[:, :5]

    shards = [docs[:20], docs[20:35], docs[35:]]
    _, top_idx = exact_topk(queries, shards, 5)
    assert np.array_equal(top_idx, naive)


def test_save_shards_roundtrip(tmp_path):
    rng = np.random.default_rng(0)
    docs = rng.normal(size=(25, 8)).astype(np.float32)
    paths = save_shards(docs, tmp_path / "shards", shard_size=10)
    assert [p.name for p in paths] == [
        "shard-000000000.npy",
        "shard-000000010.npy",
        "shard-000000020.npy",
    ]
    rebuilt = np.concatenate([np.load(p) for p in paths])
    assert np.array_equal(rebuilt, docs)


def test_exact_topk_pads_missing_slots_with_minus_one():
    rng = np.random.default_rng(7)
    docs = rng.normal(size=(3, 8)).astype(np.float32)
    queries = rng.normal(size=(1, 8)).astype(np.float32)
    _, top_idx = exact_topk(queries, [docs], 10)
    assert set(top_idx[0, :3].tolist()) == {0, 1, 2}
    assert set(top_idx[0].tolist()) == {0, 1, 2, -1}
