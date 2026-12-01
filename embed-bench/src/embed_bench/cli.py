import argparse
import sys

from embed_bench.config import load_model_spec, load_quality_run, load_throughput_run
from embed_bench.gates import gate1_check, run_gate0
from embed_bench.registry import load_models_dir
from embed_bench.stages.stage1_quality import run_stage1
from embed_bench.stages.stage2_throughput import run_stage2
from embed_bench.throughput.harness import synthetic_texts


def _st_backend_factory(spec):
    from embed_bench.embed.st_backend import SentenceTransformersBackend

    return SentenceTransformersBackend(spec)


def _path(value: str):
    from pathlib import Path

    return Path(value)


def _cmd_gate0(args) -> int:
    spec = load_model_spec(args.models_dir / f"{args.model}.yaml")
    report = run_gate0(spec)
    print(report)
    return 0 if report["passed"] else 1


def _cmd_gate1(args) -> int:
    spec = load_model_spec(args.models_dir / f"{args.model}.yaml")
    from embed_bench.embed.st_backend import SentenceTransformersBackend
    from embed_bench.embed.vllm_client import VllmClient

    texts = synthetic_texts(128, args.documents, seed=20261129)
    reference_backend = SentenceTransformersBackend(spec)
    reference = reference_backend.embed_documents(texts)
    document_prefix = reference_backend.document_prefix()
    candidate = VllmClient(
        args.base_url,
        model=spec.repo,
        dim=spec.dim_native,
        document_prefix=document_prefix,
    )
    vectors = candidate.embed_documents(texts)
    probe = VllmClient(
        args.base_url,
        model=spec.repo,
        dim=spec.dim_native,
        document_prefix=document_prefix,
        max_batch=1,
    )
    probe_vectors = probe.embed_documents(texts[:64])
    report = gate1_check(vectors, reference, batch_probe=probe_vectors)
    print(report)
    return 0 if report["passed"] else 1


def _cmd_quality(args) -> int:
    run_cfg = load_quality_run(args.run_config)
    if args.run_id:
        run_cfg = run_cfg.model_copy(update={"run_id": args.run_id})
    models = load_models_dir(args.models_dir)
    from embed_bench.registry import load_datasets_dir

    datasets = load_datasets_dir(args.datasets_dir)
    if not run_cfg.models or not run_cfg.datasets:
        print(
            "run config must list models and datasets explicitly",
            file=sys.stderr,
        )
        return 2
    try:
        selected_models = {mid: models[mid] for mid in run_cfg.models}
        selected_datasets = {did: datasets[did] for did in run_cfg.datasets}
    except KeyError as exc:
        print(f"unknown id in run config: {exc}", file=sys.stderr)
        return 2
    run_dir = run_stage1(
        run_cfg,
        selected_models,
        selected_datasets,
        args.out_root,
        _st_backend_factory,
        max_docs=args.max_docs,
        max_queries=args.max_queries,
    )
    print(f"quality metrics -> {run_dir / 'metrics.json'}")
    return 0


def _cmd_throughput(args) -> int:
    run_cfg = load_throughput_run(args.run_config)
    if args.run_id:
        run_cfg = run_cfg.model_copy(update={"run_id": args.run_id})
    spec = load_model_spec(args.models_dir / f"{args.model}.yaml")
    run_dir = run_stage2(run_cfg, spec, args.base_url, args.out_root)
    print(f"throughput metrics -> {run_dir / 'metrics.json'}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="embed-bench",
        description="Sift embedding benchmark harness",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    gate0 = subparsers.add_parser("gate0", help="environment and revision gate")
    gate0.add_argument("--model", required=True)
    gate0.add_argument("--models-dir", required=True, type=_path)
    gate0.set_defaults(func=_cmd_gate0)

    gate1 = subparsers.add_parser("gate1", help="serving parity gate vs ST reference")
    gate1.add_argument("--model", required=True)
    gate1.add_argument("--models-dir", required=True, type=_path)
    gate1.add_argument("--base-url", required=True)
    gate1.add_argument("--documents", type=int, default=1000)
    gate1.set_defaults(func=_cmd_gate1)

    quality = subparsers.add_parser("quality", help="stage 1 quality evaluation")
    quality.add_argument("--run-config", required=True, type=_path)
    quality.add_argument("--models-dir", required=True, type=_path)
    quality.add_argument("--datasets-dir", required=True, type=_path)
    quality.add_argument("--out-root", required=True, type=_path)
    quality.add_argument("--max-docs", type=int, default=None)
    quality.add_argument("--max-queries", type=int, default=None)
    quality.add_argument("--run-id", default=None, help="override the config run_id")
    quality.set_defaults(func=_cmd_quality)

    throughput = subparsers.add_parser("throughput", help="stage 2 throughput grid")
    throughput.add_argument("--run-config", required=True, type=_path)
    throughput.add_argument("--model", required=True)
    throughput.add_argument("--models-dir", required=True, type=_path)
    throughput.add_argument("--base-url", required=True)
    throughput.add_argument("--out-root", required=True, type=_path)
    throughput.add_argument("--run-id", default=None, help="override the config run_id")
    throughput.set_defaults(func=_cmd_throughput)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
