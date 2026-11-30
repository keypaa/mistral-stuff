import subprocess
import time

from embed_bench.config import ModelSpec


def serve_command(spec: ModelSpec, port: int = 8000) -> list[str]:
    return [
        "vllm",
        "serve",
        spec.repo,
        "--revision",
        spec.revision,
        "--port",
        str(port),
        *spec.engine.args,
    ]


def bench_command(
    spec: ModelSpec,
    input_len: int,
    num_prompts: int = 2000,
    concurrency: int = 32,
) -> list[str]:
    return [
        "vllm",
        "bench",
        "serve",
        "--model",
        spec.repo,
        "--backend",
        "openai-embeddings",
        "--endpoint",
        "/v1/embeddings",
        "--dataset-name",
        "random",
        "--random-input-len",
        str(input_len),
        "--num-prompts",
        str(num_prompts),
        "--max-concurrency",
        str(concurrency),
    ]


def launch_server(spec: ModelSpec, port: int = 8000) -> subprocess.Popen:
    process = subprocess.Popen(serve_command(spec, port=port))
    time.sleep(1.0)
    return process
