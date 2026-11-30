from embed_bench.datasets.base import EvalSet

QUERIES_REPO = "miracl/miracl"
CORPUS_REPO = "miracl/miracl-corpus"


def load_miracl_eval(
    language: str,
    revision: str,
    corpus_repo: str | None = None,
    corpus_revision: str | None = None,
    max_queries: int | None = None,
    max_docs: int | None = None,
) -> EvalSet:
    from datasets import load_dataset

    queries_ds = load_dataset(QUERIES_REPO, language, revision=revision, split="dev")
    corpus = load_dataset(
        corpus_repo or CORPUS_REPO,
        language,
        revision=corpus_revision or revision,
        split="train",
        streaming=True,
    )

    corpus_ids: list[str] = []
    corpus_texts: list[str] = []
    for row in corpus:
        corpus_ids.append(row["docid"])
        corpus_texts.append(row["text"])
        if max_docs is not None and len(corpus_ids) >= max_docs:
            break
    known = set(corpus_ids)

    queries: list[str] = []
    qrels: list[frozenset[str]] = []
    for row in queries_ds:
        relevant = frozenset(row["positive_passages_ids"])
        reachable = relevant & known
        if not reachable:
            continue
        queries.append(row["query"])
        qrels.append(reachable)
        if max_queries is not None and len(queries) >= max_queries:
            break

    return EvalSet(
        language=language,
        queries=queries,
        qrels=qrels,
        corpus_ids=corpus_ids,
        corpus_texts=corpus_texts,
    )
