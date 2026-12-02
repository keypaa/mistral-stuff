from embed_bench.datasets.base import EvalSet
from embed_bench.datasets.miracl import load_miracl_eval
from embed_bench.datasets.mteb import load_mteb_eval

_PROVIDERS = {
    "miracl-dev": load_miracl_eval,
}


def load_eval_set(
    dataset_id: str,
    language: str,
    revision: str,
    corpus_repo: str | None = None,
    corpus_revision: str | None = None,
    max_queries: int | None = None,
    max_docs: int | None = None,
) -> EvalSet:
    provider = _PROVIDERS.get(dataset_id)
    if provider is None:
        raise ValueError(f"no dataset loader registered for {dataset_id!r}")
    return provider(
        language,
        revision,
        corpus_repo=corpus_repo,
        corpus_revision=corpus_revision,
        max_queries=max_queries,
        max_docs=max_docs,
    )
