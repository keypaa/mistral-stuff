# embed-bench runbook

Harness implementing the Sift embedding benchmark spec (`docs/sift-embedding-benchmark.md` at repo root). Scope here: Gate 0, Gate 1, Stage 1 (quality), Stage 2 (throughput).

## Install

```bash
cd embed-bench
uv pip install --system -e .
uv pip install --system pytest          # dev
uv pip install --system "embed-bench[hf]"    # sentence-transformers / torch backend
uv pip install --system "embed-bench[serve]"  # vLLM serving node only
```

## Pinning (before any run)

1. Fill `revision: TODO_PIN_SHA` in `configs/models/*.yaml` and `configs/datasets/*.yaml` with the 40-char commit SHA from the Hugging Face repo (files view, commit hash). `embed-bench` refuses to run a model whose revision is still the sentinel.
2. Resolve prompts against the pinned revision: the ST backend reads `prompts` from the model config at load time (`from_st_config`) or uses the explicit strings in the YAML. Store the resolved strings in the run manifest.
3. Re-check pin-time U items from the spec (section 3, 5): `llama-embed-nemotron-8b` max context and pooling, MTEB per-task dataset licenses, FP8 checkpoints for non-Nemotron models.
4. Confirm the license strings in each model YAML against the card; `license_class` drives the Tier A/B report split.
5. If models need conflicting library versions (Nemotron-3-Embed needs transformers 5.2.0+ / sentence-transformers 5.4.1+), use one environment or container per model and record it in the run manifest (spec section 4).

## Gates

Per-model shortcut (pin check, gate0, background serve with the YAML engine args, health wait, gate1, teardown, GPU drain):

```bash
scripts/gate_model.sh qwen3-emb-0.6b-bf16          # port 8000
DOCUMENTS=1000 LOG=/tmp/vllm-q06b.log scripts/gate_model.sh qwen3-emb-0.6b-bf16 8001
```

Or step by step:

```bash
embed-bench gate0 --model qwen3-emb-0.6b-bf16 --models-dir configs/models
```

Gate 0 checks: revision pinned, license class recorded, CUDA available, compute capability (12, 0) expected, engine importable.

```bash
vllm serve ... &   # launch the candidate engine per the model YAML engine args
embed-bench gate1 --model qwen3-emb-0.6b-bf16 --models-dir configs/models --base-url http://localhost:8000
```

Gate 1 compares vLLM-served embeddings against the sentence-transformers reference: min cosine >= 0.998, mean cosine >= 0.9995. The thresholds were recalibrated after measuring the cross-implementation bf16 kernel noise floor on qwen3-emb-0.6b (see spec v0.5). Gate 1 also measures batch invariance (the same texts re-sent one-per-request) and reports `batch_min_cosine`/`batch_mean_cosine`; the 1e-3 tolerance is recorded but not enforced until calibrated across models.

## Stage 1: quality

```bash
embed-bench quality \
  --run-config configs/runs/stage1-quality-001.yaml \
  --models-dir configs/models \
  --out-root . \
  --max-docs 50000 --max-queries 100
```

Smoke-scale caps (`--max-docs`, `--max-queries`) shrink the corpus stream; full runs omit them. The MTEB loader is intentionally not implemented until the retrieval subset is enumerated for the pinned `mteb` version (spec section 5).

Output: `runs/<run_id>/manifest.json` (written before any work), `runs/<run_id>/metrics.json`, raw per-shard embeddings under `runs/<run_id>/raw/<model>/<dataset>/<language>/`.

## Stage 2: throughput

```bash
embed-bench throughput \
  --run-config configs/runs/stage2-throughput-001.yaml \
  --model qwen3-emb-0.6b-bf16 \
  --models-dir configs/models \
  --base-url http://localhost:8000 \
  --out-root .
```

## Unattended loop: all models

`scripts/run_all.sh` loops every pinned model through gate0 → vLLM serve → gate1 → Stage 2 throughput → teardown, with no interaction. It is resumable: models whose `results/<model>.status` ends in `ALL_OK` are skipped, and any model that fails is recorded and the loop moves on to the next one.

```bash
cd embed-bench
git pull
nohup scripts/run_all.sh > /tmp/run_all.log 2>&1 &      # all pinned models
tail -f /tmp/run_all.log                                # optional live view
cat results/*.status                                    # per-model progress
```

A subset of models can be given as arguments:

```bash
scripts/run_all.sh qwen3-emb-4b-bf16 qwen3-emb-8b-bf16
```

Env knobs: `FORCE=1` re-runs models already marked `ALL_OK`; `GPU_MEM_UTIL` (default `0.5`) is passed to vLLM alongside the YAML engine args; `MAX_WAIT` (default `3600` s) bounds the health wait so a slow first download does not hang the loop; `VLLM_PORT` (default `8000`); `THROUGHPUT_CONFIG` selects the Stage 2 run config; `DRY_RUN=1` prints the plan without executing.

Per-model artifacts land in `results/` (`<model>.status`, `<model>.gate0.log`, `<model>.serve.log`, `<model>.gate1.log`, `<model>.throughput.log`) and throughput runs under `runs/stage2-<model>-<timestamp>/`. The script exits non-zero if any model failed; the summary table at the end shows the per-phase outcome for every model.

Known limits: `harrier-27b` will not fit at `GPU_MEM_UTIL=0.5` alongside the ST reference; the Snowflake arctic custom modeling code requires `pip install xformers` in the venv or the ST reference cannot load; `llama-embed-nemotron-8b` is gated and needs `HF_TOKEN` exported before the loop starts; a model whose engine or tokenizers version conflicts with the venv fails its phase and is recorded as `FAILED` without blocking the rest.

## Known scaffold limitations

- Stage 1 keeps the embedded corpus in RAM per (model, dataset, language) and writes shards next to it; with the `--max-docs` cap this is smoke-only. Full runs need the sharded/embed-then-stream plan from spec section 7.
- Smoke caps: all dev queries with qrels are candidates and their positive documents are always included in the streamed corpus, with filler documents topping up to `--max-docs`; after the cap the loader hunts missing positives for at most `HUNT_WINDOW_ROWS` (2M) additional rows across all shards combined, so queries whose positives were not found are dropped and the surviving query count can be below `--max-queries`. The cap is approximate and smoke metrics are not comparable to full runs (positives are guaranteed present).
- The MIRACL loader reads topics/qrels TSVs and gzipped JSONL corpus shards directly from the pinned repos (stdlib only); it does not use the `datasets` library, which no longer supports the script-based `miracl/miracl` repo.
- Throughput concurrency means parallel single-text requests over a thread pool; every request carries a distinct synthetic text and each round uses a fresh seed, so no identical payload is repeated and engine-side caching cannot inflate the numbers. The engine-side `vllm bench serve` numbers (see `serve/vllm_launch.py`) are the authoritative Stage 2 rows.
- `synthetic_texts` approximates tokens as 0.75 words/token (whitespace heuristic); real tokenization of the fixed vocab runs at roughly 1.0-1.3 tokens per word, so a cell labelled `input_tokens: N` actually sends more than N tokens. The top grid cell must therefore stay well below the engine's `--max-model-len`: with the 8192 ceiling the top cell is 4096. Grid cells that fail (engine limit, timeout) are recorded as `error` rows instead of voiding the run.
- The vLLM client never sends `dimensions`: MRL truncation is done harness-side via `embed.mrl.slice_mrl` (slice first d dims, then L2-renormalize) per spec section 7, giving exact truncation semantics independent of engine support.
- Run configs ship with empty `models`/`datasets` lists; fill them (ids matching YAMLs in `configs/models`, `configs/datasets`) before a real run. Stage 1 manifests record each dataset's `revision`/`corpus_revision` under `dataset_pins`.
