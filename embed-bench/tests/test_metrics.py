from embed_bench.quality.metrics import (
    bootstrap_ci,
    mrr_at_k,
    ndcg_at_k,
    non_inferior,
    recall_at_k,
)

RANKED = ["a", "b", "c", "d", "e"]


def test_ndcg_binary_gains():
    score = ndcg_at_k(RANKED, frozenset({"a", "c"}), 5)
    assert score < 1.0
    assert score > 0.9


def test_perfect_ndcg():
    assert ndcg_at_k(RANKED, frozenset({"a", "b"}), 5) == 1.0


def test_recall_at_k():
    assert recall_at_k(RANKED, frozenset({"a", "e"}), 5) == 1.0
    assert recall_at_k(RANKED, frozenset({"a", "e"}), 1) == 0.5


def test_mrr_at_k():
    assert mrr_at_k(RANKED, frozenset({"a"}), 5) == 1.0
    assert mrr_at_k(RANKED, frozenset({"d"}), 5) == 0.25
    assert mrr_at_k(RANKED, frozenset({"z"}), 5) == 0.0


def test_bootstrap_ci_constant():
    low, high = bootstrap_ci([1.0] * 50, resamples=200, seed=7)
    assert low == 1.0
    assert high == 1.0


def test_non_inferior():
    assert non_inferior(-0.009, margin=0.01)
    assert not non_inferior(-0.011, margin=0.01)


def test_bootstrap_ci_rejects_empty_values():
    import pytest

    from embed_bench.quality.metrics import bootstrap_ci, paired_bootstrap_diff

    with pytest.raises(ValueError):
        bootstrap_ci([])
    with pytest.raises(ValueError):
        paired_bootstrap_diff([], [])
