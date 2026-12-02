import numpy as np


def _dcg(gains: np.ndarray) -> float:
    positions = np.arange(1, gains.shape[-1] + 1, dtype=np.float64)
    discounts = np.log2(positions + 1.0)
    return float(np.sum(gains / discounts))


def ndcg_at_k(ranked_ids: list[str], relevant: frozenset[str], k: int) -> float:
    if not relevant or k <= 0:
        return 0.0
    gains = np.zeros(k, dtype=np.float64)
    for rank, doc_id in enumerate(ranked_ids[:k]):
        if doc_id in relevant:
            gains[rank] = 1.0
    ideal = np.ones(min(k, len(relevant)), dtype=np.float64)
    dcg = _dcg(gains)
    idcg = _dcg(ideal)
    return dcg / idcg if idcg > 0.0 else 0.0


def recall_at_k(ranked_ids: list[str], relevant: frozenset[str], k: int) -> float:
    if not relevant:
        return 0.0
    hits = sum(1 for doc_id in ranked_ids[:k] if doc_id in relevant)
    return hits / len(relevant)


def mrr_at_k(ranked_ids: list[str], relevant: frozenset[str], k: int) -> float:
    for rank, doc_id in enumerate(ranked_ids[:k], start=1):
        if doc_id in relevant:
            return 1.0 / rank
    return 0.0


def _ndcg10(ranked_ids: list[str], relevant: frozenset[str]) -> float:
    return ndcg_at_k(ranked_ids, relevant, 10)


def _recall10(ranked_ids: list[str], relevant: frozenset[str]) -> float:
    return recall_at_k(ranked_ids, relevant, 10)


def _recall100(ranked_ids: list[str], relevant: frozenset[str]) -> float:
    return recall_at_k(ranked_ids, relevant, 100)


def _mrr10(ranked_ids: list[str], relevant: frozenset[str]) -> float:
    return mrr_at_k(ranked_ids, relevant, 10)


METRICS = {
    "ndcg@10": _ndcg10,
    "recall@10": _recall10,
    "recall@100": _recall100,
    "mrr@10": _mrr10,
}


def per_query_metrics(
    rankings: list[list[str]],
    qrels: list[frozenset[str]],
    names: list[str],
) -> dict[str, list[float]]:
    unknown = set(names) - set(METRICS)
    if unknown:
        raise ValueError(f"unknown metrics: {sorted(unknown)}")
    return {
        name: [METRICS[name](ranking, relevant) for ranking, relevant in zip(rankings, qrels)]
        for name in names
    }


def bootstrap_ci(
    values: list[float] | np.ndarray,
    resamples: int = 1000,
    ci: float = 0.95,
    seed: int = 20261129,
) -> tuple[float, float]:
    data = np.asarray(values, dtype=np.float64)
    if data.shape[0] == 0:
        raise ValueError("bootstrap requires at least one value")
    rng = np.random.default_rng(seed)
    indexes = rng.integers(0, data.shape[0], size=(resamples, data.shape[0]))
    means = data[indexes].mean(axis=1)
    alpha = (1.0 - ci) / 2.0
    low, high = np.quantile(means, [alpha, 1.0 - alpha])
    return float(low), float(high)


def paired_bootstrap_diff(
    values_a: list[float] | np.ndarray,
    values_b: list[float] | np.ndarray,
    resamples: int = 1000,
    ci: float = 0.95,
    seed: int = 20261129,
) -> tuple[float, float]:
    a = np.asarray(values_a, dtype=np.float64)
    b = np.asarray(values_b, dtype=np.float64)
    diff = a - b
    if diff.shape[0] == 0:
        raise ValueError("bootstrap requires at least one value")
    rng = np.random.default_rng(seed)
    indexes = rng.integers(0, diff.shape[0], size=(resamples, diff.shape[0]))
    means = diff[indexes].mean(axis=1)
    alpha = (1.0 - ci) / 2.0
    low, high = np.quantile(means, [alpha, 1.0 - alpha])
    return float(low), float(high)


def non_inferior(ci_low: float, margin: float) -> bool:
    return ci_low >= -margin
