import json
import urllib.request

import numpy as np


class VllmClient:
    def __init__(
        self,
        base_url: str,
        model: str,
        dim: int | None = None,
        query_prefix: str = "",
        document_prefix: str = "",
        timeout: float = 300.0,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self._dim = dim
        self._query_prefix = query_prefix
        self._document_prefix = document_prefix
        self._timeout = timeout

    @property
    def dim(self) -> int:
        if self._dim is None:
            probe = self._post(["dim"])[0]
            self._dim = int(probe.shape[-1])
        return self._dim

    def _post(self, texts: list[str]) -> np.ndarray:
        payload = {
            "input": texts,
            "model": self.model,
            "encoding_format": "float",
        }
        if self._dim is not None:
            payload["dimensions"] = self._dim
        request = urllib.request.Request(
            f"{self.base_url}/v1/embeddings",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=self._timeout) as response:
            body = json.loads(response.read().decode("utf-8"))
        rows = sorted(body["data"], key=lambda item: item["index"])
        return np.asarray([row["embedding"] for row in rows], dtype=np.float32)

    def _embed(self, texts: list[str], prefix: str) -> np.ndarray:
        if not texts:
            return np.zeros((0, self._dim or 1), dtype=np.float32)
        inputs = [f"{prefix}{text}" if prefix else text for text in texts]
        vectors = self._post(inputs)
        norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
        return vectors / np.maximum(norms, 1e-12)

    def embed_queries(self, texts: list[str]) -> np.ndarray:
        return self._embed(texts, self._query_prefix)

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return self._embed(texts, self._document_prefix)
