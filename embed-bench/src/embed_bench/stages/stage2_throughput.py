import json
from pathlib import Path

from embed_bench.manifest import new_run_dir, quarantine_failed_run, write_manifest


def run_stage2(run_cfg, spec, base_url: str, out_root):
    out_root = Path(out_root)
    run_dir = new_run_dir(out_root / "runs", run_cfg.run_id)
    write_manifest(
        run_dir,
        {
            "stage": "stage2_throughput",
            "run_id": run_cfg.run_id,
            "model": spec.id,
            "model_repo": spec.repo,
            "revision": spec.revision,
            "precision": spec.precision,
            "input_tokens": run_cfg.input_tokens,
            "concurrency": run_cfg.concurrency,
            "warmup": run_cfg.warmup,
            "repeats": run_cfg.repeats,
            "seed": run_cfg.seed,
            "base_url": base_url,
        },
    )
    try:
        from embed_bench.embed.vllm_client import VllmClient
        from embed_bench.throughput.harness import run_grid

        client = VllmClient(base_url, model=spec.repo, dim=spec.dim_native)
        rows = run_grid(
            client,
            run_cfg.input_tokens,
            run_cfg.concurrency,
            warmup=run_cfg.warmup,
            repeats=run_cfg.repeats,
            seed=run_cfg.seed,
        )
        for row in rows:
            row["model"] = spec.id
            row["model_repo"] = spec.repo
            row["revision"] = spec.revision
        with open(run_dir / "metrics.json", "w", encoding="utf-8") as handle:
            json.dump(rows, handle, indent=2, sort_keys=True)
    except Exception:
        quarantine_failed_run(run_dir)
        raise
    return run_dir
