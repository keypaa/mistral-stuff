import random
import statistics
import time
from concurrent.futures import ThreadPoolExecutor

from embed_bench.embed.vllm_client import VllmClient

_VOCAB = (
    "the quick brown fox jumps over a lazy dog near river banks while"
    " robots benchmark embedding models under load and latency constraints"
).split()

_WORDS_PER_TOKEN = 0.75


def synthetic_texts(
    token_target: int,
    count: int,
    seed: int = 20261129,
) -> list[str]:
    rng = random.Random(seed)
    words = max(1, int(round(token_target / _WORDS_PER_TOKEN)))
    return [
        " ".join(rng.choice(_VOCAB) for _ in range(words)) for _ in range(count)
    ]


def _timed_round(
    client: VllmClient,
    input_tokens: int,
    concurrency: int,
    seed: int,
) -> float:
    texts = synthetic_texts(input_tokens, concurrency, seed=seed)
    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        list(pool.map(client.embed_documents, [[text] for text in texts]))
    return time.perf_counter() - started


def run_cell(
    client: VllmClient,
    input_tokens: int,
    concurrency: int,
    warmup: int = 3,
    repeats: int = 5,
    seed: int = 20261129,
) -> dict:
    durations = []
    for round_index in range(warmup + repeats):
        duration = _timed_round(client, input_tokens, concurrency, seed=seed + round_index)
        if round_index >= warmup:
            durations.append(duration)
    median = statistics.median(durations)
    tokens_per_s = input_tokens * concurrency / median
    sorted_durations = sorted(durations)

    def _percentile(fraction: float) -> float:
        index = min(len(sorted_durations) - 1, int(fraction * len(sorted_durations)))
        return sorted_durations[index] * 1000.0

    return {
        "input_tokens": input_tokens,
        "concurrency": concurrency,
        "tokens_per_s": tokens_per_s,
        "embeddings_per_s": concurrency / median,
        "latency_p50_ms": _percentile(0.50),
        "latency_p95_ms": _percentile(0.95),
        "durations_s": durations,
    }


def run_grid(
    client: VllmClient,
    input_tokens_list: list[int],
    concurrency_list: list[int],
    warmup: int = 3,
    repeats: int = 5,
    seed: int = 20261129,
) -> list[dict]:
    rows = []
    for input_tokens in input_tokens_list:
        for concurrency in concurrency_list:
            try:
                rows.append(
                    run_cell(client, input_tokens, concurrency, warmup, repeats, seed)
                )
            except Exception as exc:
                rows.append(
                    {
                        "input_tokens": input_tokens,
                        "concurrency": concurrency,
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )
    return rows


def docs_per_second(
    shares: list[float],
    lengths: list[int],
    tokens_per_s: list[float],
) -> float:
    total = 0.0
    for share, length, rate in zip(shares, lengths, tokens_per_s):
        if share < 0:
            raise ValueError("document share must be non-negative")
        if length <= 0:
            raise ValueError("document length must be positive")
        if rate <= 0:
            raise ValueError("throughput must be positive")
        total += share * length / rate
    if total <= 0.0:
        raise ValueError("shares must not all be zero")
    return 1.0 / total
