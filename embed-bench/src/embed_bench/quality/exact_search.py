from pathlib import Path

import numpy as np


def _load_matrix(source: str | Path | np.ndarray) -> np.ndarray:
    if isinstance(source, np.ndarray):
        return source
    return np.load(source, mmap_mode="r")


def save_shards(
    embeddings: np.ndarray,
    out_dir: str | Path,
    shard_size: int,
) -> list[Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    vectors = np.asarray(embeddings, dtype=np.float32)
    shards: list[Path] = []
    for start in range(0, vectors.shape[0], shard_size):
        path = out_dir / f"shard-{start:09d}.npy"
        np.save(path, vectors[start : start + shard_size])
        shards.append(path)
    return shards


def _merge_shard(
    top_scores: np.ndarray,
    top_idx: np.ndarray,
    shard_scores: np.ndarray,
    offset: int,
    k: int,
) -> tuple[np.ndarray, np.ndarray]:
    rows = np.arange(shard_scores.shape[1], dtype=np.int64) + offset
    shard_idx = np.broadcast_to(rows, shard_scores.shape)
    combined_scores = np.concatenate([top_scores, shard_scores], axis=1)
    combined_idx = np.concatenate([top_idx, shard_idx], axis=1)
    part = np.argpartition(-combined_scores, kth=k - 1, axis=1)[:, :k]
    part_scores = np.take_along_axis(combined_scores, part, axis=1)
    part_idx = np.take_along_axis(combined_idx, part, axis=1)
    order = np.argsort(-part_scores, axis=1, kind="stable")
    return (
        np.take_along_axis(part_scores, order, axis=1),
        np.take_along_axis(part_idx, order, axis=1),
    )


def exact_topk(
    queries: np.ndarray,
    shards: list[str | Path | np.ndarray],
    k: int,
) -> tuple[np.ndarray, np.ndarray]:
    if not shards:
        raise ValueError("no shards provided")
    q = np.asarray(queries, dtype=np.float32)
    top_scores = np.full((q.shape[0], k), -np.inf, dtype=np.float32)
    top_idx = np.full((q.shape[0], k), -1, dtype=np.int64)
    offset = 0
    for shard in shards:
        matrix = _load_matrix(shard)
        sims = np.asarray(matrix @ q.T, dtype=np.float32).T
        top_scores, top_idx = _merge_shard(top_scores, top_idx, sims, offset, k)
        offset += matrix.shape[0]
    return top_scores, top_idx
