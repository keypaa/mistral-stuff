from typing import Protocol

import numpy as np


class EmbeddingBackend(Protocol):
    @property
    def dim(self) -> int:
        ...

    def embed_queries(self, texts: list[str]) -> np.ndarray:
        ...

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        ...
