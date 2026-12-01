import numpy as np

from embed_bench.config import ModelSpec

_QUERY_PROMPT_CANDIDATES = ("query", "web_search_query")
_TORCH_DTYPES = {"bfloat16": "bfloat16", "float16": "float16"}


class SentenceTransformersBackend:
    def __init__(self, spec: ModelSpec, batch_size: int = 32):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise ValueError(
                "sentence-transformers is required for the ST backend; "
                "install with: pip install 'embed-bench[hf]'"
            ) from exc
        if not spec.revision_pinned:
            raise ValueError(
                f"model {spec.id} revision is not pinned; fill the 40-char SHA first"
            )
        self.spec = spec
        self._batch_size = batch_size
        self._model = SentenceTransformer(
            spec.repo,
            revision=spec.revision,
            trust_remote_code=True,
        )
        dtype_name = _TORCH_DTYPES.get(spec.precision)
        if dtype_name is not None:
            import torch

            self._model = self._model.to(getattr(torch, dtype_name))
        prompts = getattr(self._model, "prompts", None) or {}
        self.prompts = dict(prompts)

    @property
    def dim(self) -> int:
        return self.spec.dim_native

    def _query_prompt_name(self) -> str | None:
        for candidate in _QUERY_PROMPT_CANDIDATES:
            if candidate in self.prompts:
                return candidate
        return None

    def _document_prompt_name(self) -> str | None:
        for candidate in ("document", "passage"):
            if candidate in self.prompts:
                return candidate
        return None

    def document_prefix(self) -> str:
        name = self._document_prompt_name()
        if name is None:
            return ""
        prompt = self.prompts.get(name, "")
        return prompt if isinstance(prompt, str) else ""

    def _encode(self, texts: list[str], prompt_name: str | None) -> np.ndarray:
        kwargs: dict = {"batch_size": self._batch_size}
        if prompt_name is not None:
            kwargs["prompt_name"] = prompt_name
        kwargs.update(self.spec.st_encode_kwargs)
        vectors = self._model.encode(texts, **kwargs)
        vectors = np.asarray(vectors, dtype=np.float32)
        if self.spec.normalize:
            norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
            vectors = vectors / np.maximum(norms, 1e-12)
        return vectors

    def embed_queries(self, texts: list[str]) -> np.ndarray:
        return self._encode(texts, self._query_prompt_name())

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return self._encode(texts, self._document_prompt_name())
