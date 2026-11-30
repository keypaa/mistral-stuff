# Sift Embedding Benchmark: reproducible model selection

*Draft v0.5, 30 Nov 2026. For Keylhan (keypaa). Its output feeds the embedding-model decision record of Sift.*

*v0.5 changes: first empirical Gate 1 run (Qwen3-Embedding-0.6B, RTX PRO 6000 Blackwell) showed a BF16 engine vs FP32 ST reference lands at mean cosine ~0.9999 by construction; reference is now loaded at the model's serving precision (section 10). A three-way decomposition (HF fp32-vs-bf16 self-noise, vLLM-vs-HF at matched dtype, vLLM-vs-HF fp32) showed the residual divergence is cross-implementation BF16 kernel noise, so Gate 1 thresholds were recalibrated to min 0.998 / mean 0.9995 from measurements taken before any Stage 1 data (section 10). vLLM `dimensions` parameter constraint documented (only with `is_matryoshka` in config.json or hf-overrides); MRL truncation stays harness-side (section 12).*

*v0.3 changes: non-inferiority decision rule (section 11), Stage 3 de-circularised (section 6), exact-search memory plan (section 7), Gate 1 and Gate 2 hardened (section 10), per-model environment pinning (section 4), H200 projection protocol (OPEN-10), Nemotron-3-Embed-1B and Harrier card corrections (section 3).*

*v0.4 changes: previously U-marked items resolved against primary sources (model and dataset cards, TEI and vLLM docs, pysbd paper): Nemotron-3-Embed-1B full card facts, Harrier language list and prompts, jina-v5 parameters, prompts and vLLM serving path, MLDR languages and license, MTEB(multilingual, v2) API, embeddinggemma and e5/gte licenses, pysbd language coverage, TEI sm_120 status, Nemotron FP8 path.*

## 1. Goal and deliverables

Choose one embedding model, plus its output dimension, serving precision, maximum input length and chunking rule, for a multilingual web index. Quality and throughput are measured separately, then joined by one decision rule (section 11). Everything runs from pinned configs so another person or agent can repeat it.

Deliverables:

1. `results/*.parquet`: one row per (model, precision, dim, dataset, language).
2. A throughput table per model on one RTX PRO 6000 Blackwell (96 GB), plus a projection to H200-class racks (protocol: OPEN-10).
3. A Pareto report: quality vs docs/s vs bytes per vector.
4. A decision record with pinned revision SHAs.
5. A frozen, hashed archive of every run.

Legend: **V** = checked against a model card or docs while writing this spec. **U** = not checked; the agent must verify at pin time. **OPEN** = needs your decision (section 12).

## 2. Constraints inherited from Sift

- Models: Sift's rule is Apache, MIT or BSD only, but it is relaxed for this benchmark. Every candidate runs, including OpenMDW-1.1 and non-commercial licenses, because Sift is not commercial yet. Code stays Apache-2.0.
- Every model is pinned by repo id, revision SHA, file hashes and license text.
- Serve precision must be the same in dev and prod, so each precision is its own candidate (BF16 and FP8 are different candidates).
- Typed, immutable config. Files under 500 lines, cyclomatic complexity of 3 or less. Pinned dependency versions, reproducible recipes, runbooks.
- Hardware: one RTX PRO 6000 Blackwell, Modal for small debugging runs. Results must extrapolate to H200 racks.
- Later stages reuse Sift's planned evaluations: ANN recall and quantization loss.
- Agents implement everything, so each choice below is explicit. Anything vague is marked U or OPEN, never guessed.

## 3. Candidate roster

Every candidate runs: the license rule is relaxed for benchmarking (section 2), and each license is recorded. Scores are leaderboard snapshots from different dates; they are used only to sanity-check the pipeline (Gate 2), never to decide.

**Tier A: permissive licenses (Apache-2.0, MIT, OpenMDW-1.1)**

| Model (HF repo) | Params | Dim | Max ctx | Arch / pooling | License | Notes |
| --- | --- | --- | --- | --- | --- | --- |
| Qwen/Qwen3-Embedding-0.6B | 0.6B | 1024, MRL | 32K | decoder, last-token | Apache-2.0 (V, per repo) | V. 100+ languages, instruction aware. MMTEB multilingual v2 mean 64.34 (Oct 2025 snapshot) |
| Qwen/Qwen3-Embedding-4B | 4B | 2560, MRL | 32K | decoder, last-token | same | V. 69.45 |
| Qwen/Qwen3-Embedding-8B | 8B | 4096, MRL | 32K | decoder, last-token | same | V. 70.58 |
| microsoft/harrier-oss-v1-270m | 270M | 640 | 32,768 | decoder, last-token, L2 | MIT (V, card) | V. Language count: card YAML lists 92 languages, card prose names 42, the Azure Labs page says 94; freeze the exact list at pin time. No MRL mentioned on the card (treat as none until proven). Prompts `web_search_query`, `sts_query`, `bitext_query` in the ST config; per-task eval prompts published in `mteb_v2_eval_prompts.json` (V). Query instruction required, none for documents (V, FAQ). MTEB v2 66.5 (self-reported; no technical paper) |
| microsoft/harrier-oss-v1-0.6b | 0.6B | 1024 | 32,768 | decoder, last-token, L2 | MIT | V. 69.0. Same language-list discrepancy as the 270m; no MRL mentioned on the card. Query instruction required, none for documents (V, family FAQ) |
| microsoft/harrier-oss-v1-27b | 27B | 5376 | 32,768 | decoder, last-token, L2 | MIT | V. 74.3 (model card, self-reported; no technical paper). Query instruction required, none for documents (V, family FAQ). BF16 weights are about 54 GB (27B x 2 bytes), so weights plus activations at the serve context and batch fit in 96 GB. Pooling has no generation KV cache; do not size memory for one |
| BAAI/bge-m3 | about 568M | 1024 | 8192 | encoder (XLM-R style) | MIT | V. Dense, sparse and multi-vector outputs. No query instruction. Not advertised as MRL |
| Snowflake/snowflake-arctic-embed-l-v2.0 | 568M | 1024 | 8192 | encoder | Apache-2.0 | V. 74 languages. Its model-card example uses trust\_remote\_code |
| Snowflake/snowflake-arctic-embed-m-v2.0 | 305M | 768 | 8192 | encoder | Apache-2.0 | V. Cheap baseline. Blog shows a 256-dim truncation costing about 2 points on its own benchmarks |
| nvidia/Nemotron-3-Embed-8B-BF16 | about 8B | 4096, truncation supported | 32,768 (provider listing) | bidirectional, Ministral-3-8B based, mean pooling | OpenMDW-1.1 (V) | V. 34 languages evaluated. Prefixes `query:` and `passage:`. Needs transformers 5.2.0+ and sentence-transformers 5.4.1+. Card claims #1 on multilingual RTEB as of 16 Jul 2026 |
| nvidia/Nemotron-3-Embed-1B-BF16 | about 1.14B (V, card) | 2048 (V, card); slice-from-start plus L2 renorm supported (V, card) | 32,768 (V, card) | Ministral-3-3B-Instruct-2512 base, pruned 3B to 2B to 1.14B and distilled from the 8B teacher (V, card); bidirectional, mean pooling (V, card) | OpenMDW-1.1 (V, card; ready for commercial use) | V. Prefixes `query:` and `passage:`. vLLM 0.20.0 to 0.25.0 validated on the card; `/v2/embed` applies the saved prompts, `/v1/embeddings` needs manual prefixes. FP8 via runtime `--quantization fp8_per_tensor` on Hopper/Ada (card: validated on H100, accuracy matched BF16). Needs transformers 5.2.0+ and sentence-transformers 5.4.1+. An NVFP4 1B checkpoint exists for the Stage 3 precision sweep |

**Tier B: research or non-commercial licenses, run because Sift is not commercial yet**

| Model | Params | Dim | Max ctx | Arch / pooling | License | Notes |
| --- | --- | --- | --- | --- | --- | --- |
| nvidia/llama-embed-nemotron-8b | 8B | 4096 (V, card) | U | Llama-3.1-8B made bidirectional; pooling U | NVIDIA License plus Llama 3.1 terms; card says non-commercial / research use (V) | V. Instruction format: `Instruct: {task}` then `Query: {query}`. Card says vLLM 0.14.0+ with trust-remote-code. MMTEB multilingual v2 mean 69.46 (Oct 2025 snapshot) |
| jinaai/jina-embeddings-v5-text-small | 677M total (V, card; 596M is the base backbone) | 1024, MRL 32 to 1024 (V, card) | 32,768 (V, card) | Qwen3-0.6B-Base backbone with task adapters; last-token pooling (V, card) | CC-BY-NC-4.0 (V) | V. MMTEB 67.7, MTEB English v2 71.7 (card). Prompts: task `retrieval`, prompt names `query` and `document` (V, card). Deps: transformers 4.57.0+, torch 2.8.0+, peft 0.15.2+, trust_remote_code on the base repo. vLLM: use the per-task merged repos (`-retrieval`) which load natively, or `--hf-overrides '{"jina_task": "retrieval"}'` (V) |
| jinaai/jina-embeddings-v5-text-nano | 239M | 768, MRL 32 to 768 (V, card) | 8192 per the card table; the same card's prose says 32K: inconsistent, use the table and re-check at pin | EuroBERT-210M base, last-token pooling (V, card) | CC-BY-NC-4.0 (V, card) | V. MMTEB 65.5 (card). Same per-task merged repos and `Query: ` / `Document: ` prefixes as v5-small (V) |

Tier B models can win only while Sift stays non-commercial. Every report also names the best Tier A model, so a later switch to commercial use needs no rerun.

**Not run: API-only models (OpenAI, Cohere, Voyage, Gemini), which cannot be reproduced locally.**

**Check before adding (licenses verified):** intfloat/multilingual-e5-large and the instruct variant: MIT (V). Alibaba-NLP/gte-multilingual-base: Apache-2.0 (V). google/embeddinggemma-300m: Gemma Terms of Use, gated repo with use restrictions; not Apache/MIT/BSD, so it runs only under the relaxed rule (V). google/embeddinggemma-2: announced as Apache-2.0 in Google's launch post (V); confirm on the card at pin time. Each joins the run once Gate 0 passes.

## 4. Environment pins and run manifest

Every run writes `runs/<run_id>/manifest.json` before doing any work. Never use `latest` for anything.

- **Model:** repo id, 40-character commit SHA, SHA-256 of every weight file, license text copy, license class (permissive or non-commercial), tokenizer SHA, resolved prompt strings (section 7).
- **Software:** container image digest, Python, torch, CUDA toolkit, transformers, sentence-transformers, vLLM, mteb, flash-attn / FlashInfer if used. Lock file committed. If models need conflicting library versions (Nemotron-3-Embed needs transformers 5.2.0+ and sentence-transformers 5.4.1+; jina-embeddings-v5 needs trust_remote_code with its own expectations), pin one environment per model, or one container per model, and record it in that model's manifest. A single global lock file is a Gate 0 risk, not a requirement.
- **Hardware:** full `nvidia-smi -q` output, driver version, compute capability (the RTX PRO 6000 reports 12.0, i.e. sm\_120), power limit, clocks, ECC state, CPU model, RAM.
- **Data:** dataset repo id plus revision SHA, file hashes, query and qrels hashes, language list, any sampling seed.
- **Run:** config hash, git commit, start and end time, seed, operator.

Rules: run folders are immutable (a new run gets a new id). Seeds are fixed. Corpus snapshots are content-hashed. Sampling uses a recorded seed and written-out id lists, not a re-sampling step.

GPU numerics caveat: BF16 results can vary with batch composition and kernel choice. Gate 3 measures that variation instead of assuming it is zero.

## 5. Datasets and eval sets

| Set | What it is | Languages | License | Role |
| --- | --- | --- | --- | --- |
| MIRACL dev (`miracl/miracl` + `miracl/miracl-corpus`) | Human-judged Wikipedia passage retrieval, monolingual | Priority languages covered: en, zh, ru, fr, es; de comes from the MMTEB variant (V). No Italian. The other MIRACL languages (ar, bn, fa, fi, hi, id, ja, ko, sw, te, th, yo) cost nothing to compute and are reported as secondary | Apache-2.0 (V, dataset cards) | Primary in-language quality set |
| MTEB(Multilingual, v2) retrieval tasks via the `mteb` package | The leaderboard suite behind published scores; 131 tasks over 1037 languages (V). API confirmed: `mteb.get_benchmark("MTEB(Multilingual, v2)")` (V) | Source for Italian and other European languages. `MIRACLRetrieval` in mteb covers 18 languages but not de/it; de and it come from other retrieval tasks such as MLDR (`MultiLongDocRetrieval`); enumerate the exact retrieval subset for the pinned mteb version at pin time | per task: U, record at pin time | Gate 2 reproduction, cross-check, Italian and European coverage |
| MLDR (`Shitao/MLDR`) | Long-document retrieval from the BGE-M3 authors; merged into MTEB as `MultiLongDocRetrieval` (V) | ar, de, en, es, fr, hi, it, ja, ko, pt, ru, th, zh (V) — covers all priority languages including de and it | MIT (V) | Max length and long-input behavior |
| Cross-lingual set | Query in language A, relevant document in language B | Directions among en, zh, ru and the European languages (OPEN-2) | n/a | Web content is mixed-language, so test it directly |
| Sift-domain set | Sample of the Sift corpus, exact-deduped, frozen, stratified by detected language (language-ID tool: fastText lid.176.bin (MIT) suggested, lingua-py (Apache-2.0) as alternative; pin at Gate 0) | real mix, expected mostly English | yours | Final check; needs corpus first |

**Language priority.** English first, then Chinese and Russian, then the European languages (French, Spanish, German, Italian, others as data allows). The decision uses the unweighted macro average over this priority set. Thai, Japanese, Korean and the other MIRACL languages are not tuned for and do not enter the decision.

Sift-domain labeling plan (suggested, not verified): freeze about 5k documents; generate queries with a pinned Apache or MIT LLM; pool the top 20 results from every model; judge relevance with a pinned LLM; hand-audit 200 pairs and report agreement. Pooling from all models limits bias toward any one model, but report it as a known limitation.

Metrics, one implementation only (pinned): nDCG@10 (primary), Recall@10, Recall@100, MRR@10. Report the macro average over the priority languages and the worst priority language; other languages are reported separately. Give a 95% bootstrap CI over queries (1,000 resamples, fixed seed) and use a paired bootstrap for differences between models.

## 6. Experiment matrix and stages

The full cross product is too large, so prune in stages.

- **Stage 0, smoke and gates:** every model, 100 documents, Gate 0 plus Gate 1 (reduced to 100 documents for smoke). The full Gate 1 (1,000 documents) and Gate 3 run before Stage 1; Gate 2 runs once for the pipeline, not per model.
- **Stage 1, quality screen:** Tier A and Tier B, BF16, full dimension, MIRACL dev plus the MTEB subset. Keep every model whose macro nDCG@10 is within the non-inferiority margin of the best (2 nDCG points, same framework as section 11), plus the best model per size class (under 1B, 1B to 10B, over 10B).
- **Stage 2, throughput:** every model in Tier A and Tier B (cheap to run), section 8.
- **Stage 3, factor sweeps on Stage 1 survivors:** output dimension (full, 1024, 512, 256, 128 for MRL-capable models, slice then L2-renormalize), precision (FP8 resolved for Nemotron via runtime `fp8_per_tensor` on Hopper/Ada and via the NVFP4-1B checkpoint; other models: check for FP8 checkpoints at pin time: U), max input length (512, 2048, 8192), chunking (below). Rationale: the decision score depends on throughput at the chosen chunk length and on bytes per vector, both of which are outputs of this stage, so selecting "top 3" before sweeping is circular. If the survivor set is too large to sweep, sweep the top 3 by provisional Stage 1 score, mark the selection provisional, and keep one promotion slot for a model that reaches the Pareto front only after the sweep.
- **Stage 4, index and quantization (deferred, OPEN-6):** the Stage 1 exact-search results are ground truth. Sweep HNSW (M, efConstruction, efSearch), IVF (nlist, nprobe), int8, and binary with rescoring. Metric: recall@10 against exact, then end-to-end nDCG.
- **Stage 5, decision record.**

Chunking sweep (Stage 3, on MLDR and the Sift-domain set; MIRACL passages are already chunked). All lengths are in tokens of that model's own tokenizer, never characters, because scripts tokenize very differently.

- Passage mode: groups of 1, 3 and 5 sentences; fixed windows of 128 and 256 tokens.
- Page mode: truncate to 512, 1024, 2048, 8192 tokens; MaxP (one vector per 256-token window with stride 128, page score = best window).
- Sentence splitter: pysbd (V): ships rules for 22 languages including zh, ru, fr, es, it, de (paper plus language codes). Audit on samples per language at Gate 0. Thai, Japanese and Korean are not tested.

## 7. Quality protocol

1. Search is exact brute-force cosine in FP32 (TF32 off), so no index noise reaches the quality numbers.
2. Embeddings are L2-normalized before scoring. For MRL truncation: slice the first d dimensions, then renormalize.
3. Prompts: resolve them from the sentence-transformers config in the pinned repo (prompt names such as query), and store the resolved strings in the manifest. Do not hand-write prompts. Known behavior (V): Nemotron-3-Embed uses `query:` and `passage:` prefixes; Harrier uses the `web_search_query` prompt for queries and none for documents; BGE-M3 needs no query instruction; Qwen3-Embedding is instruction aware, so queries get a task instruction and documents get none (exact string: take from its config). llama-embed-nemotron-8b uses an Instruct and Query format (V). jina-embeddings-v5 selects a task adapter (use retrieval) with prompt names `query` and `document` (V, card); under vLLM the merged `-retrieval` repo uses `Query: ` and `Document: ` prefixes (V, recipes). Store the resolved strings in the manifest either way.
4. Max input length is set per run and recorded. Truncation side and padding side come from the model config, logged.
5. The reference implementation for correctness is sentence-transformers on the same revision; the serving engine is checked against it (Gate 1).
6. Report per language, never only the average. A model that wins on average but fails one language is flagged by the worst-language column.

**Exact-search memory plan.** MIRACL corpora are large (English about 33M passages, Russian about 44M), so FP32 brute force does not fit in memory: 1024 dims is about 4 KB per vector, about 140 GB for English alone. Score in blocked, memory-mapped shards with FP32 accumulation, on GPU or CPU as size allows; never substitute an ANN index for ground truth. Shard sizes and the blocking scheme are part of the run config and land in the manifest.

## 8. Throughput protocol

**Engine.** vLLM in pooling mode is primary. A published Runpod benchmark found vLLM clearly ahead of TEI for Qwen3-style decoders and a tie for bge-m3 (median ratio 1.08 over 48 cells). TEI is optional for encoders: sm\_120 (RTX PRO 6000) is supported via source build with CUDA\_COMPUTE\_CAP=120 (V, TEI docs), but prebuilt images lag (Runpod observed no sm\_120 image) and TEI's supported families (BERT, XLM-R, Mistral, GTE, Qwen3, ModernBERT, Gemma3) do not list Harrier, Nemotron-3-Embed or jina-v5. vLLM: Nemotron-3-Embed is supported (V, card: 0.20.0 to 0.25.0 validated) and jina-embeddings-v5 is supported (V, native via the per-task repos); Harrier is U (not in vLLM docs): Gate 0 checks it. For llama-embed-nemotron-8b the card says vLLM 0.14.0+ with trust-remote-code (V). If an engine cannot run a model, fall back to sentence-transformers and label that row as a different engine (not comparable).

**Serving commands (V flags, from vLLM docs and recipes).** Do not use `--task embed`; it was removed in newer vLLM versions.

```
vllm serve Qwen/Qwen3-Embedding-0.6B --revision <SHA> --runner pooling --dtype bfloat16 --max-model-len 8192
vllm bench serve --model Qwen/Qwen3-Embedding-0.6B --backend openai-embeddings --endpoint /v1/embeddings --dataset-name random --random-input-len 512 --num-prompts 2000 --max-concurrency 32
```

Dimension truncation is done harness-side (slice first d dims, then L2-renormalize, section 7). vLLM's `dimensions` request parameter (V in docs) only works when the model's `config.json` declares `is_matryoshka` (overridable per model with `--hf-overrides '{"is_matryoshka": true}'`); several candidates (e.g. Qwen3-Embedding) do not declare it and the engine returns HTTP 400 if `dimensions` is sent. Harness-side truncation is engine-independent and matches the spec's slice-plus-renorm semantics. Sparse and multi-vector BGE-M3 outputs need other pooling tasks (token\_embed for multi-vector, V); out of scope unless you want hybrid retrieval.

**Grid.** Input length in tokens: 32, 128, 512, 2048, 8192. Concurrency or batch: 1, 8, 32, 128, 512. Two data sources: synthetic random tokens (comparable across models) and a replay of 10k real corpus samples (realistic length mix). 3 warm-up runs, then 5 timed repeats; report median plus min and max.

**Record per cell:** input tokens/s, embeddings/s, p50 and p95 latency, peak VRAM, average power (W), tokens per joule, GPU busy fraction.

**Controls.**

- Lock clocks if you have root (`nvidia-smi -lgc`), record temperature, and idle 60 seconds between models.
- Pretokenized control: one paper observed low GPU-busy fractions at small batch in vLLM pooling mode, suggesting host or scheduler overhead. Repeat the top cells with pretokenized input and several client processes before blaming the GPU.
- Sorted vs unsorted input by length (padding waste changes throughput).
- `--max-model-len` and GPU memory fraction are recorded and held constant across models.

**Speed model (no fixed corpus size).** The benchmark reports speed only: tokens/s and docs/s per length bucket. For any length distribution, let s\_b be the share of documents in bucket b, L\_b its length in tokens and T\_b the measured tokens/s. Then docs/s = 1 / sum over b of (s\_b x L\_b / T\_b), and time for N documents = N / (docs/s). Ship this as a small calculator with the results, so the answer for any corpus size is one line. Cost per million documents uses the Modal GPU price at run time (record it); do not hardcode a rate.

**H200-class projection (OPEN-10).** The RTX PRO 6000 is Blackwell (sm_120) and the H200 is Hopper (sm_90): different tensor-core generations and FP8 paths. Scaling by VRAM or price alone is indicative, not a measurement. Either benchmark one Hopper card once and project by the measured ratio, or label the projection as indicative in every report.

**Plausibility bands (different hardware, not targets).** Runpod, bge-m3 via TEI, 512-token passages: about 190 to 275 texts/s on A5000, A6000 and RTX 6000 Ada; about 1,240 on H100 SXM. Baseten, Qwen3-Embedding-8B, 500-token requests: about 36.6k tokens/s (vLLM, BF16, H100) up to about 121k tokens/s (their BEI engine, FP8, B200). If your numbers land far outside these bands, suspect the harness first.

## 9. Config files

Configs are typed and immutable (frozen pydantic models, extra fields forbidden). Layout, with every file under 500 lines:

```
embed-bench/
  pyproject.toml, uv.lock
  docker/Dockerfile
  configs/models/*.yaml, configs/datasets/*.yaml, configs/runs/*.yaml
  src/embed_bench/ config.py manifest.py registry.py
    datasets/ embed/ serve/ quality/ throughput/ report/
  runs/<run_id>/ manifest.json raw/ metrics.json logs/
  docs/ runbook.md adr-embedding-model.md
```

Model entry (one file per model and precision):

```yaml
id: qwen3-emb-0.6b-bf16
repo: Qwen/Qwen3-Embedding-0.6B
revision: TODO_PIN_SHA            # agent fills from the Hub, then freezes
license_expected: apache-2.0      # Gate fails if the card says otherwise
license_class: permissive         # permissive | non_commercial; reports split on it
tier: A
dim_native: 1024
mrl_dims: [1024, 512, 256, 128]
max_len: 8192                     # serve cap; model supports 32K
pooling: last_token
normalize: true
prompts: from_st_config           # resolved at pin time into the manifest
precision: bfloat16
engine: {name: vllm, args: ['--runner', 'pooling', '--dtype', 'bfloat16', '--max-model-len', '8192']}
```

Quality run:

```yaml
run_id: stage1-quality-001        # immutable; a new run gets a new id
seed: 20261129
models: [qwen3-emb-0.6b-bf16, qwen3-emb-4b-bf16, qwen3-emb-8b-bf16, harrier-0.6b-bf16, bge-m3-bf16, nemotron3-8b-bf16, llama-embed-nemotron-8b-bf16, jina-v5-small-bf16]   # example subset; the real run lists every model
datasets: [miracl-dev, mteb-multilingual-v2-retrieval]
languages_priority: [en, zh, ru, fr, es, de, it]   # decision set
languages_secondary: report_only
metrics: [ndcg@10, recall@10, recall@100, mrr@10]
search: exact_cosine_fp32
bootstrap: {resamples: 1000, ci: 0.95}
```

Throughput run:

```yaml
run_id: stage2-throughput-001
input_tokens: [32, 128, 512, 2048, 8192]
concurrency: [1, 8, 32, 128, 512]
warmup: 3
repeats: 5
data: {synthetic: random, replay: corpus_sample_10k}
record: [tokens_per_s, embeddings_per_s, p50_ms, p95_ms, vram_peak_gb, power_w]
```

Typed config sketch:

```python
from pydantic import BaseModel, ConfigDict

class ModelSpec(BaseModel):
    model_config = ConfigDict(frozen=True, extra='forbid')
    id: str
    repo: str
    revision: str        # validated as a 40-char hex SHA
    license_expected: str
    dim_native: int
    max_len: int
    precision: str
```

## 10. Gates (fail closed)

- **Gate 0, environment:** torch sees the GPU with compute capability 12.0; the pinned engine loads each model; license on the card matches `license_expected` and its class (permissive or non-commercial) is recorded; revision SHA recorded.
- **Gate 1, correctness:** on 1,000 documents, embeddings from the serving engine vs the sentence-transformers reference must agree. Thresholds: minimum cosine 0.998 and mean cosine 0.9995, calibrated on 30 Nov 2026 on the RTX PRO 6000 Blackwell box with Qwen3-Embedding-0.6B before any Stage 1 data existed: HF fp32-vs-bf16 self-noise measured mean 0.99990 / min 0.99983; vLLM bf16 vs HF bf16 measured mean 0.99987 / min 0.99910, with the divergence independent of reference dtype (vLLM vs HF fp32: mean 0.99987), i.e. cross-implementation bf16 kernel noise, not a serving-path defect. Real defects (wrong pooling, prefixes, truncation) land near 0.99 or below, two orders of magnitude under the thresholds. Thresholds are fixed from this calibration, never tuned after the run. Results must also not change with batch size beyond a fixed tolerance. Per precision: for BF16 the reference is sentence-transformers on the same revision, loaded at the model's serving precision (BF16), so Gate 1 isolates serving-path divergence (pooling, prefixes, truncation) from dtype rounding; an FP32 reference against a BF16 engine lands around mean cosine 0.9998-0.9999 from precision noise alone and cannot pass the mean threshold by construction. For FP8 or other low precision there is no equivalent reference, so Gate 1 validates the BF16 engine and the low-precision candidate is judged by its quality delta against BF16.
- **Gate 2, reproduction:** reproduce one published retrieval score for a Tier A model (for example Qwen3-Embedding-0.6B on a task in the pinned mteb suite). Suggested tolerance: within 1 nDCG point. Reproduce from the model's own paper or card config (exact task, subset, and query instruction), because leaderboard numbers embed undocumented prompt choices; a mismatch there is a spec difference, not a pipeline bug. If reproduction still fails, stop and find the pipeline bug before benchmarking anything.
- **Gate 3, determinism:** run the same config twice (second time after a reboot or on another day); report the difference in nDCG@10 and in tokens/s. Quality should match to the noise level of Gate 1; throughput drift above a few percent must be explained.

## 11. Decision rule and storage math

Set the rule before running anything.

1. **Hard filters:** weights plus activations fit in 96 GB at the serve max length and batch size (pooling has no generation KV cache); Gates 0 to 3 passed; worst priority-language nDCG@10 not more than a set margin below the best model's worst priority-language score (OPEN-4). Worst-language scores are tail estimates over a few hundred queries, so the margin carries a CI, or uses the second-worst priority language instead (OPEN-4). There is no license filter in this benchmark.
2. Among survivors, keep the Pareto set over macro nDCG@10 (higher), throughput at your typical chunk length (higher) and bytes per vector (lower).
3. Report two winners: the best overall, and the best Tier A (permissive) model. The gap between them is the price of staying permissive if Sift goes commercial later.
4. Pick the cheapest Pareto member whose macro nDCG@10 is within a non-inferiority margin of the best (suggestion: 1 nDCG point; the paired bootstrap confirms the 95% CI does not extend past the margin). Do not use statistical significance alone as the equivalence test: with few queries per language it passes weak models, and with more data it turns small real gaps into ties. Ties: smaller dimension, then smaller model.

Storage is only the size of the vectors: bytes per vector = dimension x bytes per value (FP32 4, int8 1, binary 1/8). Multiply by however many vectors the corpus ends up with. Index overhead is out of scope until the index type is chosen (OPEN-6).

| Dim | Models at this native dimension | FP32 | int8 | Binary |
| --- | --- | --- | --- | --- |
| 640 | harrier-oss-v1-270m | 2,560 B | 640 B | 80 B |
| 768 | arctic-embed-m-v2.0, jina v5 nano | 3,072 B | 768 B | 96 B |
| 1024 | Qwen3-Embedding-0.6B, harrier-oss-v1-0.6b, bge-m3, arctic-embed-l-v2.0, jina v5 small | 4,096 B | 1,024 B | 128 B |
| 2048 | Nemotron-3-Embed-1B | 8,192 B | 2,048 B | 256 B |
| 2560 | Qwen3-Embedding-4B | 10,240 B | 2,560 B | 320 B |
| 4096 | Qwen3-Embedding-8B, Nemotron-3-Embed-8B | 16,384 B | 4,096 B | 512 B |
| 5376 | harrier-oss-v1-27b | 21,504 B | 5,376 B | 672 B |

Quantization changes recall differently per model, so Stage 4 can reorder the final ranking; keep it in the plan.

If a reranker is added later, the decision criterion changes: candidate quality (Recall@100) matters more than nDCG@10, so the decision re-runs on Recall@100. Both metrics are already recorded, so no rerun of the benchmark is needed, only a re-join.

## 12. Open decisions

- **OPEN-1 (resolved):** OpenMDW-1.1 and non-commercial licenses are allowed for benchmarking. Reports split permissive from non-commercial.
- **OPEN-2:** How to build the cross-lingual set across en, zh, ru and the European languages (translate MIRACL queries with a pinned model, or use cross-lingual tasks from mteb).
- **OPEN-3 (mostly resolved):** Priority languages are en, zh, ru, fr, es, de, it, plus other European languages as data allows. Resolved: pysbd has Chinese and Russian rules (V); Italian and German retrieval data exists in MLDR (V). Still open: which additional MTEB(multilingual, v2) retrieval tasks cover it and de for the pinned mteb version.
- **OPEN-4:** Worst-language margin (suggestion: 5 nDCG points below the best model's worst priority language, with a CI on both sides, or use the second-worst priority language to reduce tail noise).
- **OPEN-5 (resolved):** No fixed corpus size or throughput target. The benchmark reports speed per length bucket plus a calculator.
- **OPEN-6:** Index type, deferred to Stage 4.
- **OPEN-7:** Query-generator and relevance-judge model for the Sift-domain set. Its license is recorded and no longer blocks.
- **OPEN-8:** Which stages run on the local card vs Modal, and the budget.
- **OPEN-9:** Language weights: unweighted macro over the priority set (default), or weighted by the real language mix once your corpus has been measured.
- **OPEN-10:** H200-class projection protocol: benchmark one Hopper card once and project by the measured ratio, or label the projection as indicative in every report.

## 13. Risks and unknowns

- **sm\_120 maturity:** community vLLM and SGLang images for the RTX PRO 6000 exist, but official wheels, flash-attn and FlashInfer kernels may lag. Gate 0 fails closed. Some images target CUDA 13.x and recent drivers (one lists driver 595 or newer); check yours.
- **Low-precision checkpoints:** FP8 or NVFP4 embedding checkpoints may not exist for every model. NVIDIA's NIM for Nemotron 3.5 Embed 1B serves an NVFP4 build by default on the RTX PRO 6000 Server Edition (V), which shows it is feasible, but it is a vendor container, not a plain checkpoint.
- **trust\_remote\_code:** some models need it. Review the code at the pinned revision before running it.
- **Leaderboards and vendor numbers** can be stale or optimistic. They are used only for Gate 2.
- **Host-bound throughput** can hide GPU speed at small batch (section 8 controls).
- **Engine differences:** a model that is fast in one engine may be slow in another. Always label the engine.

* **License drift:** llama-embed-nemotron-8b and jina-embeddings-v5 cannot be used if Sift ever serves commercially. Keep the best Tier A result in every report so that switch costs no rerun.

## 14. Sources checked

- Qwen3 Embedding paper: https://arxiv.org/pdf/2506.05176
- Llama-Embed-Nemotron-8B paper (MMTEB snapshot, 21 Oct 2025): https://arxiv.org/pdf/2511.07025
- Model cards: https://huggingface.co/nvidia/Nemotron-3-Embed-8B-BF16 , https://huggingface.co/nvidia/Nemotron-3-Embed-1B-BF16 , https://huggingface.co/nvidia/llama-embed-nemotron-8b , https://huggingface.co/microsoft/harrier-oss-v1-27b , https://huggingface.co/microsoft/harrier-oss-v1-0.6b , https://huggingface.co/microsoft/harrier-oss-v1-270m , https://huggingface.co/Snowflake/snowflake-arctic-embed-l-v2.0 , https://huggingface.co/BAAI/bge-m3 , https://huggingface.co/jinaai/jina-embeddings-v5-text-small , https://huggingface.co/jinaai/jina-embeddings-v5-text-nano , https://jina.ai/en-US/models/jina-embeddings-v5-text-small/
- Datasets: https://huggingface.co/datasets/miracl/miracl , https://huggingface.co/datasets/miracl/miracl-corpus , https://huggingface.co/datasets/Shitao/MLDR , https://huggingface.co/datasets/mteb/MMTEB-Multilingual-v2 , https://docs.mteb.org/overview/available_benchmarks/
- Engine and tool docs: https://github.com/huggingface/text-embeddings-inference (sm\_120 build docs, supported families) , https://recipes.vllm.ai/jinaai/jina-embeddings-v5-text-small , https://arxiv.org/pdf/2010.09657 (pysbd language coverage)
- vLLM pooling docs: https://docs.vllm.ai/en/stable/models/pooling\_models/embed/ and recipe https://recipes.vllm.ai/Qwen/Qwen3-Embedding-0.6B
- Throughput references: https://www.runpod.io/blog/gpu-embedding-workloads-benchmark , https://www.baseten.co/blog/run-qwen3-embedding-on-nvidia-blackwell-gpus/ , https://arxiv.org/pdf/2611.10845 , https://docs.nvidia.com/nim/nemo-retriever/embedding/latest/performance.html
