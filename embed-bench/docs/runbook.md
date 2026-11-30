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

Gate 1 compares vLLM-served embeddings against the sentence-transformers reference: min cosine >= 0.999, mean cosine >= 0.9999. Batch invariance tolerance 1e-3.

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

## Known scaffold limitations

- Stage 1 keeps the embedded corpus in RAM per (model, dataset, language) and writes shards next to it; with the `--max-docs` cap this is smoke-only. Full runs need the sharded/embed-then-stream plan from spec section 7.
- Smoke caps: all dev queries with qrels are candidates and their positive documents are always included in the streamed corpus, with filler documents topping up to `--max-docs`; after the cap the loader hunts positives for at most `HUNT_WINDOW_ROWS` (2M) additional rows, so queries whose positives were not found are dropped and the surviving query count can be below `--max-queries`. The cap is approximate and smoke metrics are not comparable to full runs (positives are guaranteed present).
- The MIRACL loader reads topics/qrels TSVs and gzipped JSONL corpus shards directly from the pinned repos (stdlib only); it does not use the `datasets` library, which no longer supports the script-based `miracl/miracl` repo.
- Throughput concurrency means parallel single-text requests over a thread pool; the engine-side `vllm bench serve` numbers (see `serve/vllm_launch.py`) are the authoritative Stage 2 rows.
- `synthetic_texts` approximates tokens as 0.75 words/token (whitespace heuristic); record it in the manifest, do not quote it as tokenizer-accurate.
- The vLLM client never sends `dimensions`: MRL truncation is done harness-side via `embed.mrl.slice_mrl` (slice first d dims, then L2-renormalize) per spec section 7, giving exact truncation semantics independent of engine support.
- Run configs ship with empty `models`/`datasets` lists; fill them (ids matching YAMLs in `configs/models`, `configs/datasets`) before a real run.
