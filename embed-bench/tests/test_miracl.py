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
    selected, wanted = _select_queries(_parse_topics(TOPICS), qrels)
    assert [qid for qid, _ in selected] == ["0", "20"]
    assert wanted == {"12#0", "12#3"}


def test_select_queries_skips_qrelless_topics():
    qrels = {"20": {"12#3"}}
    selected, wanted = _select_queries(_parse_topics(TOPICS), qrels)
    assert [qid for qid, _ in selected] == ["20"]
    assert wanted == {"12#3"}


def _patch_corpus(monkeypatch, shards):
    import json as _json

    import embed_bench.datasets.miracl as miracl

    opened = []

    def fake_stream(url):
        shard = int(url.rsplit("-", 1)[1].split(".")[0])
        opened.append(shard)
        for row in shards[shard]:
            yield _json.dumps(row)

    def fake_fetch(url):
        if "topics" in url:
            return "0\twhat is dna?\n"
        return "0\tQ0\tzz\t1\n"

    monkeypatch.setattr(miracl, "_stream_lines", fake_stream)
    monkeypatch.setattr(miracl, "_fetch", fake_fetch)
    return opened


def test_hunt_window_bounds_scan_across_shards(monkeypatch):
    shards = {
        0: [{"docid": f"a{i}", "text": "t"} for i in range(5)],
        1: [{"docid": f"b{i}", "text": "t"} for i in range(5)],
        2: [{"docid": f"c{i}", "text": "t"} for i in range(5)],
    }
    opened = _patch_corpus(monkeypatch, shards)
    import embed_bench.datasets.miracl as miracl

    monkeypatch.setattr(miracl, "HUNT_WINDOW_ROWS", 6)
    eval_set = miracl.load_miracl_eval("en", "0" * 40, max_queries=1, max_docs=2)
    assert opened == [0, 1]
    assert eval_set.queries == []


def test_hunt_stops_when_all_positives_collected(monkeypatch):
    shards = {
        0: [{"docid": "zz", "text": "t"}, {"docid": "a1", "text": "t"}],
        1: [{"docid": "b0", "text": "t"}],
    }
    opened = _patch_corpus(monkeypatch, shards)
    import embed_bench.datasets.miracl as miracl

    monkeypatch.setattr(miracl, "HUNT_WINDOW_ROWS", 100)
    eval_set = miracl.load_miracl_eval("en", "0" * 40, max_queries=1, max_docs=1)
    assert opened == [0]
    assert eval_set.queries == ["what is dna?"]
    assert eval_set.corpus_ids == ["zz"]
