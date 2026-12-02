from embed_bench.datasets.base import EvalSet


def load_mteb_eval(
    language: str,
    revision: str,
    corpus_repo: str | None = None,
    corpus_revision: str | None = None,
    max_queries: int | None = None,
    max_docs: int | None = None,
) -> EvalSet:
    raise NotImplementedError(
        "MTEB(multilingual, v2) retrieval subset must be enumerated for the "
        "pinned mteb version first (spec section 5)"
    )
