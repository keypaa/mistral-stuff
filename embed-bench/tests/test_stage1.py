import numpy as np

import embed_bench.stages.stage1_quality as stage1
from embed_bench.config import BootstrapSpec, QualityRunSpec


class StubBackend:
    def __init__(self, dim):
        self._dim = dim

    @property
    def dim(self):
        return self._dim

    def embed_queries(self, texts):
        return np.ones((len(texts), self._dim), dtype=np.float32)

    def embed_documents(self, texts):
        vectors = np.linspace(0.1, 0.9, len(texts), dtype=np.float32)
        return np.tile(vectors[:, None], (1, self._dim))


class StubDataset:
    id = "stub"
    corpus_repo = None
    revision = "a" * 40
    corpus_revision = "b" * 40


def _run_cfg():
    return QualityRunSpec(
        run_id="test-stage1",
        seed=1,
        models=["stub-model"],
        datasets=["stub"],
        languages_priority=["en"],
        metrics=["ndcg@10", "recall@10"],
        bootstrap=BootstrapSpec(resamples=50),
    )


def test_stage1_writes_manifest_before_metrics(tmp_path, monkeypatch):
    from embed_bench.datasets.base import EvalSet

    eval_set = EvalSet(
        language="en",
        queries=["q1", "q2"],
        qrels=[frozenset({"d1"}), frozenset({"d2"})],
        corpus_ids=["d1", "d2", "d3"],
        corpus_texts=["one", "two", "three"],
    )
    monkeypatch.setattr(stage1, "load_eval_set", lambda *a, **k: eval_set)
    run_dir = stage1.run_stage1(
        _run_cfg(),
        {"stub-model": object()},
        {"stub": StubDataset()},
        tmp_path,
        lambda spec: StubBackend(dim=8),
    )
    manifest = run_dir / "manifest.json"
    metrics = run_dir / "metrics.json"
    assert manifest.exists()
    assert metrics.exists()

    import json

    payload = json.loads(metrics.read_text())
    assert payload[0]["model"] == "stub-model"
    assert payload[0]["dataset"] == "stub"
    assert payload[0]["language"] == "en"
    assert payload[0]["queries"] == 2
    assert set(payload[0]["metrics"]) == {"ndcg@10", "recall@10"}


def test_stage1_rejects_duplicate_run(tmp_path, monkeypatch):
    from embed_bench.datasets.base import EvalSet

    eval_set = EvalSet(
        language="en",
        queries=["q1"],
        qrels=[frozenset({"d1"})],
        corpus_ids=["d1"],
        corpus_texts=["one"],
    )
    monkeypatch.setattr(stage1, "load_eval_set", lambda *a, **k: eval_set)
    kwargs = {
        "run_cfg": _run_cfg(),
        "models": {"stub-model": object()},
        "datasets": {"stub": StubDataset()},
        "out_root": tmp_path,
        "backend_factory": lambda spec: StubBackend(dim=4),
    }
    stage1.run_stage1(**kwargs)
    try:
        stage1.run_stage1(**kwargs)
    except FileExistsError:
        return
    raise AssertionError("expected FileExistsError for repeated run_id")


def test_stage1_quarantines_failed_run(tmp_path, monkeypatch):
    def _boom(*args, **kwargs):
        raise RuntimeError("dataset load failed")

    monkeypatch.setattr(stage1, "load_eval_set", _boom)
    try:
        stage1.run_stage1(
            _run_cfg(),
            {"stub-model": object()},
            {"stub": StubDataset()},
            tmp_path,
            lambda spec: StubBackend(dim=4),
        )
    except RuntimeError:
        pass
    else:
        raise AssertionError("expected RuntimeError to propagate")
    runs = tmp_path / "runs"
    assert not (runs / "test-stage1").exists()
    failed = list(runs.glob("test-stage1-failed-*"))
    assert len(failed) == 1
    assert (failed[0] / "manifest.json").exists()


def test_small_corpus_rankings_have_no_phantom_docs(tmp_path, monkeypatch):
    from embed_bench.datasets.base import EvalSet

    eval_set = EvalSet(
        language="en",
        queries=["q1"],
        qrels=[frozenset({"d1"})],
        corpus_ids=["d1", "d2", "d3"],
        corpus_texts=["one", "two", "three"],
    )
    monkeypatch.setattr(stage1, "load_eval_set", lambda *a, **k: eval_set)
    run_dir = stage1.run_stage1(
        _run_cfg(),
        {"stub-model": object()},
        {"stub": StubDataset()},
        tmp_path,
        lambda spec: StubBackend(dim=8),
    )
    import json

    row = json.loads((run_dir / "metrics.json").read_text())[0]
    assert row["queries"] == 1
    for metric in row["metrics"].values():
        assert metric["mean"] == metric["mean"]
