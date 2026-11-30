import json
from pathlib import Path

from embed_bench.datasets import load_eval_set
from embed_bench.embed.base import EmbeddingBackend
from embed_bench.manifest import new_run_dir, quarantine_failed_run, write_manifest
from embed_bench.quality.evaluate import evaluate_eval_set


def run_stage1(
    run_cfg,
    models: dict,
    datasets: dict,
    out_root,
    backend_factory,
    max_docs: int | None = None,
    max_queries: int | None = None,
):
    out_root = Path(out_root)
    run_dir = new_run_dir(out_root / "runs", run_cfg.run_id)
    write_manifest(
        run_dir,
        {
            "stage": "stage1_quality",
            "run_id": run_cfg.run_id,
            "seed": run_cfg.seed,
            "models": sorted(models),
            "datasets": sorted(run_cfg.datasets),
            "dataset_pins": {
                dataset_id: {
                    "revision": datasets[dataset_id].revision,
                    "corpus_repo": datasets[dataset_id].corpus_repo,
                    "corpus_revision": datasets[dataset_id].corpus_revision,
                }
                for dataset_id in run_cfg.datasets
            },
            "languages": {
                "priority": run_cfg.languages_priority,
                "secondary": run_cfg.languages_secondary,
            },
            "metrics": run_cfg.metrics,
            "search": run_cfg.search,
            "bootstrap": {
                "resamples": run_cfg.bootstrap.resamples,
                "ci": run_cfg.bootstrap.ci,
                "seed": run_cfg.bootstrap.seed,
            },
            "max_docs": max_docs,
            "max_queries": max_queries,
        },
    )
    try:
        rows = []
        for model_id, spec in models.items():
            backend: EmbeddingBackend = backend_factory(spec)
            for dataset_id in run_cfg.datasets:
                dataset_cfg = datasets[dataset_id]
                for language in run_cfg.languages_priority:
                    eval_set = load_eval_set(
                        dataset_cfg.id,
                        language,
                        dataset_cfg.revision,
                        corpus_repo=dataset_cfg.corpus_repo,
                        corpus_revision=dataset_cfg.corpus_revision or dataset_cfg.revision,
                        max_queries=max_queries,
                        max_docs=max_docs,
                    )
                    shard_dir = run_dir / "raw" / model_id / dataset_cfg.id / language
                    summary = evaluate_eval_set(backend, eval_set, run_cfg, shard_dir)
                    rows.append({"model": model_id, "dataset": dataset_cfg.id, **summary})
        with open(run_dir / "metrics.json", "w", encoding="utf-8") as handle:
            json.dump(rows, handle, indent=2, sort_keys=True)
    except Exception:
        quarantine_failed_run(run_dir)
        raise
    return run_dir
