from embed_bench.datasets.miracl import _parse_qrels, _parse_topics, _select_queries

TOPICS = "0\tWhat is DNA?\n20\tHow do vaccines work?\n"
QRELS = "0\tQ0\t12#0\t1\n0\tQ0\t44#2\t0\n1\tQ0\t99#1\t1\n20\tQ0\t12#3\t1\n"


def test_parse_topics():
    assert _parse_topics(TOPICS) == [("0", "What is DNA?"), ("20", "How do vaccines work?")]


def test_parse_qrels_drops_zero_gain():
    qrels = _parse_qrels(QRELS)
    assert qrels["0"] == {"12#0"}
    assert qrels["20"] == {"12#3"}


def test_select_queries_wants_all_relevant():
    qrels = _parse_qrels(QRELS)
    selected, wanted = _select_queries(_parse_topics(TOPICS), qrels, max_queries=1)
    assert selected == [("0", "What is DNA?")]
    assert wanted == {"12#0"}


def test_select_queries_skips_qrelless_topics():
    qrels = {"20": {"12#3"}}
    selected, wanted = _select_queries(_parse_topics(TOPICS), qrels, max_queries=None)
    assert [qid for qid, _ in selected] == ["20"]
    assert wanted == {"12#3"}
