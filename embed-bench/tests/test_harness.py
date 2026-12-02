from embed_bench.throughput.harness import docs_per_second, synthetic_texts


def test_docs_per_second_uniform_mix():
    rate = docs_per_second(
        shares=[0.5, 0.5],
        lengths=[100, 100],
        tokens_per_s=[100.0, 100.0],
    )
    assert rate == 1.0


def test_docs_per_second_validation():
    for kwargs in (
        {"shares": [-0.5, 0.5], "lengths": [10, 10], "tokens_per_s": [10.0, 10.0]},
        {"shares": [0.5, 0.5], "lengths": [0, 10], "tokens_per_s": [10.0, 10.0]},
        {"shares": [0.5, 0.5], "lengths": [10, 10], "tokens_per_s": [10.0, 0.0]},
        {"shares": [0.0, 0.0], "lengths": [10, 10], "tokens_per_s": [10.0, 10.0]},
    ):
        try:
            docs_per_second(**kwargs)
        except ValueError:
            continue
        raise AssertionError(f"expected ValueError for {kwargs}")


def test_synthetic_texts_deterministic():
    first = synthetic_texts(64, 3, seed=11)
    second = synthetic_texts(64, 3, seed=11)
    assert first == second
    assert all(len(text.split()) > 0 for text in first)


def test_run_grid_records_error_rows_without_aborting():
    from embed_bench.throughput.harness import run_grid

    class ExplodingClient:
        def embed_documents(self, texts):
            raise RuntimeError("longer than max model length")

    rows = run_grid(ExplodingClient(), [32, 8192], [1], warmup=0, repeats=1, seed=1)
    assert len(rows) == 2
    assert all("error" in row for row in rows)
    assert [row["input_tokens"] for row in rows] == [32, 8192]
