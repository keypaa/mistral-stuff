import gzip
import json
import urllib.error
import urllib.request

from embed_bench.datasets.base import EvalSet

QUERIES_REPO = "miracl/miracl"
CORPUS_REPO = "miracl/miracl-corpus"
HUNT_WINDOW_ROWS = 2_000_000
_USER_AGENT = "embed-bench/0.4"


def _fetch(url: str) -> str:
    request = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
    with urllib.request.urlopen(request, timeout=300) as response:
        return response.read().decode("utf-8")


def _stream_lines(url: str):
    request = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
    with urllib.request.urlopen(request, timeout=300) as response:
        with gzip.GzipFile(fileobj=response) as bundle:
            for line in bundle:
                yield line.decode("utf-8")


def _parse_topics(text: str) -> list[tuple[str, str]]:
    return [tuple(line.split("\t", 1)) for line in text.splitlines() if line.strip()]


def _parse_qrels(text: str) -> dict[str, set[str]]:
    relevant: dict[str, set[str]] = {}
    for line in text.splitlines():
        if not line.strip():
            continue
        qid, _, docid, gain = line.split("\t")
        if int(gain) >= 1:
            relevant.setdefault(qid, set()).add(docid)
    return relevant


def _select_queries(
    topics: list[tuple[str, str]],
    qrels: dict[str, set[str]],
) -> tuple[list[tuple[str, str]], set[str]]:
    selected: list[tuple[str, str]] = []
    wanted: set[str] = set()
    for qid, query in topics:
        relevant = qrels.get(qid)
        if not relevant:
            continue
        selected.append((qid, query))
        wanted |= relevant
    return selected, wanted


def load_miracl_eval(
    language: str,
    revision: str,
    corpus_repo: str | None = None,
    corpus_revision: str | None = None,
    max_queries: int | None = None,
    max_docs: int | None = None,
) -> EvalSet:
    name = f"miracl-v1.0-{language}"
    topics = _parse_topics(
        _fetch(
            f"https://huggingface.co/datasets/{QUERIES_REPO}/resolve/{revision}"
            f"/{name}/topics/topics.{name}-dev.tsv"
        )
    )
    qrels = _parse_qrels(
        _fetch(
            f"https://huggingface.co/datasets/{QUERIES_REPO}/resolve/{revision}"
            f"/{name}/qrels/qrels.{name}-dev.tsv"
        )
    )
    selected, wanted = _select_queries(topics, qrels)

    corpus = corpus_repo or CORPUS_REPO
    corpus_name = f"miracl-corpus-v1.0-{language}"
    corpus_ids: list[str] = []
    corpus_texts: list[str] = []
    collected: set[str] = set()
    hunted_extra = 0
    stop = False
    shard = 0
    while True:
        url = (
            f"https://huggingface.co/datasets/{corpus}/resolve/{corpus_revision or revision}"
            f"/{corpus_name}/docs-{shard}.jsonl.gz"
        )
        rows_read = 0
        exhausted = False
        try:
            for line in _stream_lines(url):
                row = json.loads(line)
                docid = row["docid"]
                rows_read += 1
                if docid in wanted:
                    if docid not in collected:
                        collected.add(docid)
                        corpus_ids.append(docid)
                        corpus_texts.append(row["text"])
                elif max_docs is None or len(corpus_ids) < max_docs:
                    corpus_ids.append(docid)
                    corpus_texts.append(row["text"])
                if max_docs is not None and len(corpus_ids) >= max_docs:
                    hunted_extra += 1
                    if wanted <= collected or hunted_extra >= HUNT_WINDOW_ROWS:
                        stop = True
                        break
        except urllib.error.HTTPError as exc:
            if exc.code != 404:
                raise
            exhausted = True
        if stop or exhausted or rows_read == 0:
            break
        if max_docs is not None and len(corpus_ids) >= max_docs and wanted <= collected:
            break
        shard += 1

    known = set(corpus_ids)
    queries: list[str] = []
    selected_qrels: list[frozenset[str]] = []
    for qid, query in selected:
        reachable = qrels.get(qid, set()) & known
        if not reachable:
            continue
        queries.append(query)
        selected_qrels.append(frozenset(reachable))
        if max_queries is not None and len(queries) >= max_queries:
            break

    return EvalSet(
        language=language,
        queries=queries,
        qrels=selected_qrels,
        corpus_ids=corpus_ids,
        corpus_texts=corpus_texts,
    )
