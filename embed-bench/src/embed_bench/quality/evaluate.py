import numpy as np

from embed_bench.datasets.base import EvalSet
from embed_bench.embed.base import EmbeddingBackend
from embed_bench.quality.exact_search import exact_topk, save_shards
from embed_bench.quality.metrics import bootstrap_ci, per_query_metrics

TOP_K = 100
BATCH_SIZE = 256
SHARD_SIZE = 1_000_000


def embed_corpus(
    backend: EmbeddingBackend,
    texts: list[str],
    out_dir,
    batch_size: int = BATCH_SIZE,
    shard_size: int = SHARD_SIZE,
) -> np.ndarray:
    chunks: list[np.ndarray] = []
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        chunks.append(backend.embed_documents(batch))
    embeddings = np.concatenate(chunks, axis=0).astype(np.float32, copy=False)
    save_shards(embeddings, out_dir, shard_size)
    return embeddings


def _summarize(per_query: dict[str, list[float]], language: str, n_queries: int, bootstrap) -> dict:
    summary: dict = {"language": language, "queries": n_queries, "metrics": {}}
    for name, values in per_query.items():
        low, high = bootstrap_ci(
            values,
            resamples=bootstrap.resamples,
            ci=bootstrap.ci,
            seed=bootstrap.seed,
        )
        summary["metrics"][name] = {
            "mean": float(np.mean(values)),
            "ci_low": low,
            "ci_high": high,
            "worst": float(np.min(values)),
        }
    return summary


def evaluate_eval_set(
    backend: EmbeddingBackend,
    eval_set: EvalSet,
    run_cfg,
    shard_dir,
) -> dict:
    embed_corpus(backend, eval_set.corpus_texts, shard_dir)
    query_vectors = np.concatenate(
        [
            backend.embed_queries(eval_set.queries[start : start + BATCH_SIZE])
            for start in range(0, len(eval_set.queries), BATCH_SIZE)
        ],
        axis=0,
    ).astype(np.float32, copy=False)
    _, top_idx = exact_topk(query_vectors, sorted(shard_dir.glob("shard-*.npy")), TOP_K)
    rankings = [[eval_set.corpus_ids[i] for i in row if i >= 0] for row in top_idx]
    per_query = per_query_metrics(rankings, eval_set.qrels, run_cfg.metrics)
    return _summarize(per_query, eval_set.language, len(eval_set.queries), run_cfg.bootstrap)
