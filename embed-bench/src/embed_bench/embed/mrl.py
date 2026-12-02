import numpy as np


def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return vectors / np.maximum(norms, 1e-12)


def slice_mrl(embeddings: np.ndarray, dim: int) -> np.ndarray:
    if dim > embeddings.shape[-1]:
        raise ValueError(f"cannot slice {embeddings.shape[-1]} dims down to {dim}")
    return l2_normalize(np.asarray(embeddings, dtype=np.float32)[..., :dim])
