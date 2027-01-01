# Research Dossier — Frontier LLM Build on a ~2,300-GPU GB300 Budget

**Date:** 2027-01-01
**Purpose:** Verify or refute every load-bearing number in the prior design discussion, fill identified research gaps, and assemble the counterargument case. This dossier is the sole source for numbers used in `project-pitch.md`.
**Confidence ratings:** **Verified** (primary source opened and read) · **Approximate** (primary source exists but specific figure comes from a secondary summary, or vice versa) · **Contested** (source says something different from the claim as stated) · **Unsourced** (could not be found; dropped or flagged).

---

## 1. Reference Point: River-1-Base

Primary source: [river.ai/river-1-base](https://river.ai/river-1-base) ("Introducing River-1-Base Open-Weight Pretraining Beyond Frontier Efficiency," River AI Team, Dec 31, 2026). All figures below were read directly from that page unless noted.

| # | Claim | Value | Confidence |
|---|-------|-------|------------|
| R1 | Total / active parameters | 2.66T total / 52.8B active (50.4× sparsity) | **Verified** |
| R2 | Experts | 1,536 SwiGLU experts/layer, top-16; 62 layers, **zero dense layers**; 2 full-width shared experts/layer | **Verified** |
| R3 | Pretraining tokens | 15.42T (292 tokens/param active) | **Verified** |
| R4 | Training compute | 4.88 × 10²⁴ FLOPs, computed as 6 × N_active × D | **Verified** (formula and value both stated) |
| R5 | MFU | 57.3% sustained BF16-equivalent (57.7% peak) on 2,304 GB300s; 52.3% at 262K context; 2.5 PFLOP/s dense peak per GB300 assumed | **Verified** |
| R6 | Goodput | 97.7% median rolling 24h (99.7% peak; 89.7% across all active stages incl. live kernel upgrades and neuron revivals); ~500 ms snapshot reload | **Verified** |
| R7 | Hardware | 2,304 NVIDIA GB300 GPUs (= 32 NVL72 racks; derived 2,304 ÷ 72) | **Verified** (GPU count); rack count derived |
| R8 | Cost | ~1.38M GB300 GPU-hours; ~$7.5M all-in at example $5.45/hr; ~$6M at steady-state speed | **Verified** |
| R9 | Team / duration | 4-person team, ~60 days end-to-end (ablations, Rust/CUDA engine, μP calibration, curriculum, full run) | **Verified** |
| R10 | Run duration (steady-state) | Not stated directly. **Derived:** 1.38M GPU-h ÷ 2,304 GPUs ≈ 599 h ≈ 25 days. Cross-check: at 57.3% MFU, pure compute for 4.88e24 FLOPs on 2,304 × 2.5 PFLOP/s ≈ 411 h ≈ 17 days; the gap is consistent with non-steady-state overhead (89.7% all-stage goodput). | **Approximate (derived)** |
| R11 | Context | Native 1,048,576 (1M); curriculum 16K (14.05T tokens) → 262K (+1.19T) → 1M (178B-token cooldown) | **Verified** |
| R12 | Attention | 3:1 local:global; local = sliding-window GQA (W=2,048, 64 Q / 16 KV heads); global = Projected MLA (512-dim latent, 32 logical KV heads, NoPE + Clipped SSMax); 16 global layers total; **576 B/token FP8 KV per global layer** (14.2× reduction vs 32-head FP8) | **Verified** |
| R13 | Engram memory | 234.98B parameters, 2-, 3-, 4-gram prime-hash tables at Layers 1 and 30, hosted in Grace memory | **Verified** |
| R14 | Vocabulary | **128,256**, untied LM head (54.15B active incl. head) | **Verified** — note: contradicts the pitch's default 200k–262k |
| R15 | Residuals | 4-stream Doubly-Stochastic Hyper-Connections (DS-mHC), 20 Sinkhorn-Knopp steps FP32 | **Verified** |
| R16 | Optimizer | MuonH + AdamH (constant-radius Frobenius sphere) with μP zero-shot transfer (drift exponent −0.0035 across widths 512→3,072); 6-step Polar Express per-head orthogonalization | **Verified** |
| R17 | Routing | Zero auxiliary loss; expert-selection bias updated from global FP32 load histogram; Layer 0 router kept FP32 | **Verified** |
| R18 | Neuron revival | 269.6B parameters revived across 4 checkpoint waves; dormancy 18.0% → 8.8% | **Verified** |
| R19 | Stack | "Cork" (Rust ahead-of-time compiler + CUDA graph replay, **zero Python in the training loop**, single pre-allocated memory arena) + "RuCCL" collective library (budgeted collectives capped to 1–16 SMs) | **Verified** |
| R20 | License | Open weights on Hugging Face; permissive license requiring downstream models to keep "River" in the name | **Verified** |
| R21 | Prior open MoE MFU range | 10×–35× sparsity public open-weight MoEs; high-sparsity MFU typically 20–35% | **Verified (as River's claim)** |
| R22 | River-0-Base (predecessor) | 23.35B active, 6.50T tokens, 29.2% MFU on 2,048 GB300s | **Verified** |
| R23 | Model size on HF | 5.32 TB (2.66T params) | **Approximate** (Simon Willison, see §9) |
| R24 | Held-out loss | **0.1856 BPB** on River's Private Eval Set (Dec 2026) for river_final (4.88e24 FLOPs, 15.42T tokens); River-0-Base 0.2435; comparisons to other labs' models are River's own measurements | **Verified** (as River's published measurement; our eval sets will differ) |

**Key strategic fact:** River-1-Base already implements most of the proposed design's "givens": all-layer sparse MoE at 50.4× with 1,536 experts/top-16, shared experts, hybrid SWA+MLA attention, hash-memory tables (Engram), μP + Muon-family optimizers, multi-stream residuals, a from-scratch Rust/CUDA zero-Python training stack, 1M context with staged long-context curriculum, and >97% goodput. Any pitch must differentiate on **integration, data, post-training, multimodality, and assurance** — not on architectural novelty.

---

## 2. Reference Point: DeepSeek V4 Family / V4.1-Flash

Primary sources: [deepseek.com news, Sept 10 2026](https://www.deepseek.com/en/news/deepseek-v4-1-flash/); [Hugging Face model card + technical report, deepseek-ai/DeepSeek-V4.1-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash) (both opened and read); V4 technical report [arxiv:2606.19348](https://arxiv.org/html/2606.19348) and [HF blog](https://huggingface.co/blog/deepseekv4) (via search snippets).

| # | Claim | Value | Confidence |
|---|-------|-------|------------|
| D1 | V4.1-Flash size | 552B backbone MoE; 1M context; native images+text input, text output | **Verified** |
| D2 | CED asymmetric architecture | Causal Encoder–Decoder: 20-layer causal encoder + 20-layer decoder; decoder global KV projected from final encoder hidden states; **8B active prefill / 16B decode** | **Verified** |
| D3 | KV cache per token | **890 bytes/token** global KV (FP4 E2M1 main KV, one E4M3 scale per 16 channels); ~1/4 of V4-Flash HBM, ~1/8 SSD storage; ~4× smaller than V4-Flash, ~437× smaller than V1 | **Verified** |
| D4 | CSA2 | Compressed Sparse Attention 2: per-layer static modes Full / Reindex / Reuse; cross-layer sharing of main KV and indexer K; Top-K index reuse; Hierarchical Sparse Indexer bounding deeper indexer cost | **Verified** |
| D5 | SWA Bounded Replay | Reconstructs missing SWA KV states by replaying only the most recent n_win tokens; avoids persisting SWA KV to SSD | **Verified** |
| D6 | Engram | 196B parameters, sparsely accessed via token-based lookup | **Verified** |
| D7 | Experts | 1 shared + 384 routed experts per MoE layer, top-6 active | **Verified** |
| D8 | Pretraining data | 45T tokens multimodal corpus; sparse attention trained at 64K sequence length; context extended to 1M at 34T tokens | **Verified** |
| D9 | Other components | Single-Pass mHC (Mega-mHC kernel); DSpark speculative decoding (semi-autoregressive draft + confidence-scheduled verification) | **Verified** |
| D10 | Multimodal | DeepSeek-ViT vision encoder trained from scratch (2D-RoPE, 3×3 pixel-unshuffle downsampling) + 2-layer MLP projector; **early fusion** with text in language-model pretraining | **Verified** |
| D11 | Post-training | SFT → RL → on-policy distillation (OPD), **no algorithmic modifications**; gains from data pipeline (automated agent-task synthesis at scale); continuously controllable reasoning effort 1–100 | **Verified** — note: MOPD not mentioned |
| D12 | License | MIT (code and weights) | **Verified** |
| D13 | V4-Pro at 1M context vs V3.2 | **27% of single-token inference FLOPs** (FP8-equivalent) and **10% of KV cache**; V4-Flash: 10% FLOPs, 7% cache | **Verified** (V4 tech report + HF blog) |
| D14 | V4 family base sizes | V4-Flash-Base 284B/13B active; V4-Pro-Base 1.6T/49B active; V4.1-Flash-Base 552B, 8B/16B | **Verified** |
| D15 | MTP heads in V4 weights | DeepSeek V4 and GLM-5.1 ship multi-token prediction heads | **Approximate** (NVIDIA NeMo docs for deepseek_v4 MTP; secondary blog; paper [arxiv:2610.38331](https://arxiv.org/html/2610.38331) exists) |

### 2a. 3FS production cache measurements

Source: DeepSeek's 3FS paper "Deployed System: 3FS: A High-Bandwidth Distributed File System for AI Infrastructure," posted to GitHub **Dec 18, 2026** (15 pages; deepseek-ai/3FS, MIT). Figures below were read in a detailed secondary write-up ([maccus.fr](https://maccus.fr/en/deepseek-3fs-kv-cache/)) that quotes the paper; the primary GitHub paper was not opened directly.

| # | Claim | Value | Confidence |
|---|-------|-------|------------|
| D16 | V4 Pro prefix hit rate | **97.6% average** over one week; never below 96.3% | **Approximate** (secondary summary of primary paper) |
| D17 | V4 Flash prefix hit rate | **~95% average**; never below 92.0% | **Approximate** (same) |
| D18 | Infrastructure | 300-node SSD cluster, ~100 PiB KV cache; each node 20 × 30.72 TB PCIe 5.0 SSDs, 96-core EPYC, 2 × 400 Gbps NICs | **Approximate** (same) |
| D19 | Cost sensitivity | Raising hit rate 95% → 99% reduces user cost ~57% (paper's own example, quoted) | **Approximate** (quoted in secondary) |
| D20 | Storage performance | 6.3 TiB/s average read (10.8 TiB/s peak); median 14.7 ms to fetch a request's cached context | **Approximate** (same) |
| D21 | Pricing linkage | Cache hit billed at ~2–3% of miss price (deepseek-flash: $0.003 vs $0.15 per M input tokens off-peak) | **Approximate** (secondary + DeepSeek pricing cited) |
| D22 | Earlier V3/R1 baseline | 56.3% of 608B input tokens found in on-disk cache (one day, March 2025) | **Approximate** (secondary, citing DeepSeek's own post) |
| D23 | Traffic scale | >100T tokens/day served; OpenRouter routed 110T tokens in V4.1-Flash-1214's first week | **Approximate** (secondary) |

---

## 3. Reference Point: Grok 5

Primary source: [spacexsi.com/news/grok-5](https://spacexsi.com/news/grok-5) ("Introducing Grok 5," SpaceX Super Intelligence, Dec 31, 2026), as quoted in full by [Simon Willison](https://simonwillison.net/2026/Dec/31/grok-5-river-1/) (Dec 31, 2026); additional secondary coverage listed in §9.

| # | Claim | Value | Confidence |
|---|-------|-------|------------|
| G1 | Architecture | **1.8T-parameter looped transformer** | **Verified** (official announcement) |
| G2 | Tokens | 100 trillion tokens | **Verified** |
| G3 | Training scale / duration | **220,000 NVIDIA GPUs in 11 days**; first model on the company's new **C++ stack** | **Verified** — nuance: announcement says "220,000 NVIDIA GPUs"; the task's "~220k GB300s" is not broken out by GPU model (GB300 NVL72 racks are referenced for power) |
| G4 | Power | Each GB300 NVL72 rack rated **136 kW**; median rack ran at **86%** of rated power during training; next model at 91% | **Verified** (Willison quoting announcement) |
| G5 | Inference stack | In-house engine; every hot-path op (attention, low-precision MoE GEMMs, multi-node NVLink collectives) in **pure CUDA and inline PTX, no external kernel or communication libraries**; sub-microsecond in-place graph patching; disaggregated prefill/decode over RDMA; prefix cache spanning peer GPUs over NVLink, host DRAM, and NVMe; **5× more tokens/GPU than Grok 4.7** (fleet-wide claim) | **Verified** (spacexsi.com snippet) |
| G6 | Looped RL | Looped RL runs scaled to tens of millions of rollouts with up to millions of tokens each, across coding, agentic computer use, science, knowledge work, engineering | **Verified** (spacexsi.com snippet) |
| G7 | Benchmarks | Internal: exceeds all publicly available models on SpaceX/Tesla engineering benchmarks; Artificial Analysis score 60 (= Gemini 4 Neon; Grok 4.7 = 34) | **Approximate** (Willison + secondary; AA score via secondary) |
| G8 | Next model | 3.6T looped model ~20 days from completion (as of Christmas Eve), ~220,000 GB300-class chips; described by Musk as "too big to serve efficiently" | **Approximate** (secondary: BigGo Finance, felloai) |
| G9 | Pricing | $2/M input, $6/M output (beta 50% off) | **Approximate** (secondary) |
| G10 | Colossus 2 | Reported training of 1T / 1.5T / 6T / 10T parameter models | **Unsourced as load-bearing** (single secondary blog) — do not use in pitch |

**Derived comparison (rough, flagged):** Grok 5 ≈ 220,000 GPUs × 11 days × 24 h ≈ **58M GPU-hours** for 100T tokens (~0.58M GPU-h per T-token); River-1-Base = 1.38M GPU-h for 15.42T tokens (~0.089M GPU-h per T-token). River used ~42× fewer total GPU-hours for ~6.5× fewer tokens. Active parameters per token for Grok 5 are undisclosed (looped), so per-token compute efficiency cannot be compared cleanly. Use only as order-of-magnitude philosophy contrast, not as a performance claim.

---

## 4. MoE Scaling Laws and Related Findings

| # | Claim | Source | Confidence |
|---|-------|--------|------------|
| M1 | Under fixed total-parameter **and** compute constraints, an optimal sparsity level exists that improves training efficiency and performance | Abnar et al., "Parameters vs FLOPs: Scaling Laws for Optimal Sparsity for MoE Language Models," [arxiv:2501.12370](https://arxiv.org/html/2501.12370v2) (opened) | **Verified** |
| M2 | During pretraining, adding parameters yields greater benefit than adding FLOPs/token; compute-optimal **active** parameters decrease as training budget grows | Same | **Verified** |
| M3 | Optimal sparsity **increases with model size and converges toward 1** — i.e., there is no fixed universal "interior optimum"; the optimum is constraint- and scale-dependent | Same (Fig. 2 discussion) | **Verified** — **corrects the task's "interior optimum sparsity" phrasing** |
| M4 | At equal pretraining perplexity, sparser models perform worse on some downstream "reasoning" task types | Same | **Verified** — important caveat for extreme sparsity |
| M5 | "~24k vocabulary diminishing returns" | "Scaling Laws with Vocabulary: Larger Models Deserve Larger Vocabularies," NeurIPS 2024, [arxiv:2407.13623](https://arxiv.org/html/2407.13623v3): compute-optimal vocabulary **grows with model size** (8K–48K sweep; 24K optimum cited only at smaller budgets); larger vocab also raises inference compute. [arxiv:2508.15390](https://arxiv.org/html/2508.15390v1): at 24K, common words are already single tokens, so further growth mostly deepens frequency imbalance | **Contested as stated** — 24K is a compute-optimal point for small/medium budgets, not a hard diminishing-returns wall. Large vocabularies (River 128,256; Havon 262,144) are justified by multilingual coverage, at embedding/inference cost |
| M6 | Expert-count penalties at fixed sparsity | River-1-Base reports auxiliary load-balancing losses degrade LM quality once expert counts pass ~1,000, motivating zero-aux-loss + bias updates; cites prior fine-grained-expert scaling work (Ludziejewski et al. 2024) | **Approximate** (River's report of own finding + citation; prior work not opened) |
| M7 | Systems-aware MoE scaling | "Compute-Optimal Is Not Cluster-Optimal" (MOSAIC), [arxiv:2608.10605](https://arxiv.org/html/2608.10605v1); "Hyperparameter Scaling Laws Across MoE Sparsity," [arxiv:2609.08690](https://arxiv.org/html/2609.08690v1) — both exist; support performance models for cluster-aware architecture choice | **Verified (existence)**; findings not read in full |

---

## 5. Tokenizer Research

| # | Claim | Source | Confidence |
|---|-------|--------|------------|
| T1 | Multi-word / SuperBPE-style second-stage tokenizer reduces token counts, including on English | "A Multi-Word Tokenizer for 204 Languages That Needs Fewer Tokens Than GPT-4o's, Including on English" (Havon), [arxiv:2611.13059](https://arxiv.org/html/2611.13059): byte-level BPE v3 with **262,144** tokens; combining marks kept with their letters; spaceless scripts chunked; v4 = SuperBPE-style stage-2 multi-word merges; on FLORES-200, fewer tokens than GPT-4o o200k_base on all 25 languages of India (**median 0.74×**) and fewer than GPT-4o overall including English | **Approximate** (search snippets + arxivsignals summary; full paper could not be opened — network failure) |
| T2 | Multilingual fertility penalties exist and matter | "The Tokenizer Tax Across 25 European Languages," [arxiv:2605.24718](https://arxiv.org/pdf/2605.24718) (existence verified; includes Ukrainian penalty; cross-lingual few-shot effects) | **Verified (existence)**; specifics not read |
| T3 | Russian "2.96× token tax" | **Not found.** Searched specifically; only general Russian tokenization studies surfaced (e.g., MDPI Electronics 15(18):4236) | **Unsourced — dropped from pitch** |
| T4 | "17.5× non-Latin script tax" | **Not found.** | **Unsourced — dropped from pitch** |
| T5 | General fertility disparity | Same meaning costs ~2–4× more tokens in some languages (secondary lab blog only) | **Approximate** — use qualitatively only |

**Implication for the pitch:** the multi-word tokenizer direction is supported by a real paper with English + 204-language results; the two specific "tax" multiples are unverifiable and must not appear in the pitch. Vocabulary size should be chosen by a fertility/cost sweep on the dev rack; River's 128,256 and Havon's 262,144 are both real precedents far above the 24K compute-optimal point, so the 200k–262k range is a defensible **multilingual-coverage choice**, not a compute-optimal one.

---

## 6. Post-Training: MOPD

Primary source: [arxiv:2606.30406](https://arxiv.org/abs/2606.30406), "MOPD: Multi-Teacher On-Policy Distillation for Capability Integration in LLM Post-Training," Ma et al., submitted Jun 29, 2026; ICML 2026 ([icml.cc/virtual/2026/78170](https://icml.cc/virtual/2026/78170)). Abstract opened and read.

| # | Claim | Confidence |
|---|-------|------------|
| P1 | Method: train per-domain RL teachers, then distill into the student **on the student's own rollouts**, with dense token-level log-probability signal; eliminates exposure bias | **Verified** |
| P2 | On Qwen3-30B-A3B, MOPD outperforms Mix-RL, Cascade RL, Off-Policy Finetune, and Param-Merge, "inheriting nearly all of each teacher's capability" | **Verified** |
| P3 | Enables parallel, independent development of domain teachers | **Verified** |
| P4 | Deployed in post-training of **MiMo-V2-Flash**, "an industrial-scale frontier model" | **Verified** (as the paper's own claim) |
| P5 | Hyperparameters and frontier-scale ablations | **Not verified** — full paper not read; open question |
| P6 | Counterpoint | DeepSeek-V4.1-Flash's published post-training is standard SFT → RL → OPD "without algorithmic modifications" — so MOPD is **not yet independently validated at DeepSeek scale**; treat frontier-scale efficacy as single-source (paper authors) | **Verified** (D11 + P4) |

---

## 7. Evaluation Contamination

| # | Claim | Source | Confidence |
|---|-------|--------|------------|
| C1 | "22.9% GSM8K inflation" | The figure traces to a systematic review whose actual statement is that a decontamination approach **"reduces inflated accuracy by 22.9% on GSM8K and 19.0% on MMLU"** — an effect size of a mitigation method, **not** "22.9% of GSM8K is contaminated" | **Contested as stated — correct in pitch** |
| C2 | Related primary work | "Inference-Time Decontamination: Reusing Leaked Benchmarks for LLM Evaluation," [arxiv:2406.13990](https://arxiv.org/abs/2406.13990) (exists) | **Verified (existence)** |
| C3 | Held-out twin gaps | "A Randomized Framework for Validating Benchmark Contamination Claims," [arxiv:2612.13256](https://arxiv.org/html/2612.13256v1): siblings on held-out items differ by ~1.1 GSM8K points (noise floor); secondary blog reports contamination typically inflates scores 5–15 absolute points on held-out twins; Retro-Holdouts up to ~16 points on TruthfulQA | **Approximate** (mixed primary/secondary) |
| C4 | Practical implication | Benchmark decontamination and private held-out eval sets are standard practice at River (private eval set Dec 2026, n=444 OSS NewFiles) and DeepSeek; plan for it from day one | **Verified** (River page) |

---

## 8. Regulatory: EU AI Act

Sources: [European Commission — AI Act enforcement](https://digital-strategy.ec.europa.eu/en/policies/enforcement-ai-act) and [GPAI guidelines](https://digital-strategy.ec.europa.eu/en/policies/guidelines-gpai-providers); [artificialintelligenceact.eu](https://artificialintelligenceact.eu/enforcement-of-chapter-v-under-the-eu-ai-act/) and [Article 51 text](https://artificialintelligenceact.eu/article/51/); [GPAI Code of Practice](https://en.wikipedia.org/wiki/General-Purpose_AI_Code_of_Practice); CASRAI guide on the rebuttable presumption.

| # | Claim | Confidence |
|---|-------|------------|
| E1 | GPAI provider obligations (Art. 53: training-data summary, copyright policy, technical documentation) have applied since **Aug 2, 2025** | **Verified** |
| E2 | Commission supervision/enforcement powers over GPAI providers came into force **Aug 2, 2026** | **Verified** |
| E3 | GPAI models with **systemic risk** (Art. 55) face additional obligations: model evaluations, adversarial testing, serious-incident tracking, cybersecurity, and notification to the AI Office | **Verified** |
| E4 | **Systemic-risk presumption threshold:** cumulative training compute **> 10²⁵ FLOPs** (Art. 51(2)); it is a **rebuttable presumption**, and the Commission can amend thresholds | **Verified** |
| E5 | GPAI Code of Practice released **Jul 10, 2025**; >20 providers signed as of Aug 2026 (voluntary compliance tool covering Arts. 53–55) | **Verified** |
| E6 | Open-weight / open-source exemption scope (which Art. 53 obligations are lifted for open-source GPAI models, and whether systemic-risk designation removes the exemption) | **Not verified in detail — requires legal review; flagged, not asserted** |

**Derived, load-bearing compliance math for this project** (formula validated against River's own numbers: 6 × 52.8B × 15.42T = 4.88e24 ✓):

| Pretraining tokens (at 52.8B active) | Compute (6·N·D) | vs 10²⁵ threshold |
|---|---|---|
| 15.42T (River-1-Base actual) | 4.88 × 10²⁴ | Below |
| 25T | 7.92 × 10²⁴ | Below |
| 30T | 9.50 × 10²⁴ | Below (barely) |
| **~31.5T** | **1.0²⁵** | **Threshold crossing (derived)** |
| 100T (Grok 5-scale data) | 3.17 × 10²⁵ | **Above → systemic-risk presumption** |

**Implication:** at the proposed ~50B active shape, the token budget choice has a hard regulatory consequence. Staying under ~31T tokens keeps the run below the Art. 51(2) presumption (Art. 53 obligations still apply); exceeding it triggers Art. 55 evaluation/adversarial-testing/notification obligations. This is engineering analysis, **not legal advice** — counsel must confirm classification, the rebuttable-presumption mechanics, and open-weight exemption scope.

---

## 9. Optimizers: Muon / SOAP vs AdamW

| # | Claim | Source | Confidence |
|---|-------|--------|------------|
| O1 | SOAP and Muon outperform AdamW at large batch on multi-billion-parameter models (up to 72B) trained on trillions of tokens, with stable quality at **global batch sizes up to 100M tokens**, while AdamW degrades | "SOAP, Muon, and Beyond: Pushing LLM Pretraining Scales," [arxiv:2607.20548](https://arxiv.org/html/2607.20548v1) (NVIDIA; existence verified; the 100M-token and 72B specifics via [picx.dev summary](https://picx.dev/p/3yNTi4) and [agihunt.info](https://agihunt.info/en/papers/2607.20548)) | **Approximate** (specific figures from secondary summaries of a real paper) |
| O2 | Muon practical efficiency / relationship to Shampoo/SOAP | "Practical Efficiency of Muon for Pretraining," [arxiv:2505.02222](https://arxiv.org/pdf/2505.02222) | **Verified (existence)** |
| O3 | River-1-Base used MuonH + AdamH (sphere-constrained) with μP, not AdamW | River primary source | **Verified** |

---

## 10. Megatron-Core / TorchTitan on GB300

Primary source: [NVIDIA Technical Blog, Jul 21, 2026](https://developer.nvidia.com/blog/setting-a-world-record-for-moe-pre-training-on-nvidia-gb300-nvl72/) (opened and read); Megatron Core MoE technical report [arxiv:2603.07685](https://arxiv.org/html/2603.07685v2) (existence verified).

| # | Claim | Confidence |
|---|-------|------------|
| N1 | World-record MoE pretraining: **1,648 TFLOPs/GPU** on DeepSeek-V3 671B with 256 GB300 GPUs using Megatron Core | **Verified** |
| N2 | vs 606 TFLOPs/GPU on earlier GB200 NVL72 (~3× per-generation gain) | **Verified** |
| N3 | **Software-only 1.5× performance increase in six months** on the same GB300 hardware | **Verified** |
| N4 | TorchTitan ~6× and JAX ~10× throughput improvements on DeepSeek-V3 671B (NVIDIA AI-generated summary section) | **Verified (as NVIDIA summary)** |
| N5 | Scaling 256 → 1,024 GPUs: Megatron Core retains **98.5%** per-GPU performance; TorchTitan and JAX ~97% | **Verified (as NVIDIA summary)** |
| N6 | Rack fabric: 5th-gen NVLink 1.8 TB/s per GPU, 130 TB/s non-blocking all-to-all; ConnectX-8 800 Gbps per GPU scale-out | **Verified** |
| N7 | GB300 GPU memory: **288 GB HBM3e** per GPU; 20.7 TB per NVL72 rack; 576 TB/s aggregate HBM bandwidth | **Verified** (VideoCardz, Spheron specs; NVIDIA Blackwell Ultra blog exists) |

---

## 11. Gap-Filling Research

### 11.1 Looped architectures (Grok 5 branch)

- **Exists as a serious branch:** Grok 5 is a 1.8T looped transformer trained on 100T tokens (G1–G3); a 3.6T looped successor was reported in training (G8, approximate).
- **Research literature:** "Looped Transformers: Architecture, Training, and Inference" [arxiv:2611.35712](https://arxiv.org/html/2611.35712v2) — studies cache policies for variable recurrence depth (Huginn latest-KV reuse vs MoR recursion-wise cache). "Architectures and KV Replay for Depth-Recurrent Language Models" [arxiv:2611.19446](https://arxiv.org/html/2611.19446v1) — Parcae-style latent recurrence + cache-compression training.
- **Inference costs (secondary):** Lambda's ["Looped transformers: more depth per parameter"](https://lambda.com/blog/looped-transformers-more-depth-per-parameter): loops are not free at inference — compute/latency grow per pass, naive KV cache grows; **GLM-5.4 shares a KV cache across loops**; looped models can be unstable. Raschka's architecture gallery notes the Ouro paper's finding that decoding with only the final pass's cache cut memory ~4× with little quality loss.
- **Looped × MoE scaling laws:** "Scaling Laws for Looped Mixture of Experts" [arxiv:2609.40316](https://arxiv.org/html/2609.40316v1) — first joint recurrence+sparsity scaling laws; secondary summary (agihunt) claims a 0.3B looped MoE at matched compute matches a ~2× larger MoE on reasoning benchmarks — **single secondary source, treat as approximate**. A separate SMELT preprint (Sep 2026) examines fair looped-MoE comparisons.
- **Verdict for the pitch:** at our budget there is **no public head-to-head of looped vs sparse at trillion-parameter scale**. The evidence supports running a small-scale (0.3–3B class) looped-vs-sparse ablation on the 72-GPU dev rack before committing; it does not support dismissing the looped branch, nor adopting it blindly.

### 11.2 Looped vs sparse at fixed budgets

- Abnar et al. (M1–M4) give the sparse side's scaling laws; looped-MoE joint laws (11.1) are at small scale only. **No verified trillion-scale comparison exists.** This belongs in Stage-1 experiments and in open-questions.md.

### 11.3 Multimodal serving

- Early fusion with native visual tokenization is the current DeepSeek V4.1-Flash design (D10); visual token inflation and KV dominance are active research problems: KVCapsule [arxiv:2605.16439](https://arxiv.org/html/2605.16439v1) (sequential KV compression for VLMs), cross-modal variance-aware KV budgeting (MDPI Electronics 15(14):3206), a 2026 survey [arxiv:2607.20981](https://arxiv.org/html/2607.20981v1) covering visual-token redundancy, video token management, and KV optimization. Token pruning claims up to ~75% KV reduction exist only as secondary blog claims — approximate.
- **Derived token-cost ordering (engineering estimate):** text << document/PDF layout tokens < image tiles < compressed-frame video; exact ratios depend on resolution and encoder — must be measured on our own mix, not assumed.

### 11.4 Serving economics (552B-class MoE, 1M context)

- Research framing: PD Next [arxiv:2612.26609](https://arxiv.org/pdf/2612.26609) — under long-context agentic workloads, **effective KV capacity, not FLOPs, becomes the primary throughput bottleneck**; static MoE weights compete with persistent KV for HBM; P/D disaggregation has structural limits. CrossPool [arxiv:2606.24506](https://arxiv.org/html/2606.24506v1) and Aegaeon-style weight/KV disaggregation are the current serving patterns.
- **Derived capacity math (flagged as derived):**
  - DeepSeek V4.1-Flash: 890 B/token × 1M tokens ≈ **890 GB KV per full-length sequence** — ~3× a single GB300's 288 GB HBM. A 1M-context deployment **requires an SSD tier** (3FS-style, D18) or aggressive eviction; HBM-only serving caps practical concurrency.
  - River-1-Base: 576 B/token **per global layer** × 16 global layers ≈ 9.2 KB/token → ~9.2 TB at 1M context if fully materialized. This implies River's 1M global cache is **not fully HBM-resident** (SWA bounded replay, slicing, or SSD). The exact serving policy is **not documented on the River page — open question**; do not quote a per-sequence River KV number in the pitch.
- Rack footprint implication: a 32-rack training cluster is a training asset; serving at 1M context needs a **separate storage tier** sized in PiB (DeepSeek runs ~100 PiB for its fleet, D18) — serving storage is a first-class budget line, not an afterthought.

### 11.5 Build-vs-vendor

- **Evidence that vendored frameworks improve substantially over time:** NVIDIA measured 1.5× software-only gains in six months on fixed GB300 hardware, and ~6× (TorchTitan) / ~10× (JAX) throughput improvements on the same model (N1–N5). Scaling efficiency is already 97–98.5% at 1,024 GPUs with vendored stacks (N5).
- **Evidence that bespoke stacks pay off at the extremes:** River built a Rust/CUDA zero-Python stack (Cork+RuCCL) and sustained 57.3% MFU at 50× sparsity where prior open MoEs sat at 20–35% (R5, R19, R21) — a 4-person team over ~60 days (R9). Grok 5's pure-CUDA/PTX inference stack delivered a claimed 5× tokens/GPU fleet gain over Grok 4.7 (G5).
- **Countervailing ceiling argument (single secondary source, illustrative only):** a tech blog decomposes request latency as ~80% GPU kernel / ~12% serialization+network / ~8% Python interpreter and argues a Python→C++ rewrite caps at ~8% when GPU-bound. Treat as a hypothesis to test on our dev rack, not as established fact.
- **Verdict:** the build/vend line in the givens is defensible **only if scoped**: build the differentiation-critical path (KV compression, MoE dispatch at 1,536 experts, CED prefill/decode split, checkpoint/resharding), vendor general collectives/communication/linear algebra. River's own experience shows a small team can build a competitive full stack in ~60 days, so "we must rebuild everything" is **not** supported; neither is "frameworks are finished," since they improved 1.5× in half a year.

### 11.6 Regulatory (2026 reality)

See §8. Practical 2026 requirements for a frontier release: Art. 53 documentation/data-summary/copyright policy (already applicable), Art. 55 evaluations + adversarial testing + incident tracking **if** systemic-risk presumption applies (>10²⁵ FLOPs training compute, rebuttable), AI Office notification for systemic-risk models, Code of Practice as de-facto compliance template. Open-weight exemption scope needs counsel (E6).

### 11.7 Competitive landscape (comparable-budget open-weight runs)

- **River-1-Base** (2.66T/52.8B, open weights, name-requiring license) — the closest budget twin; released Dec 31, 2026.
- **DeepSeek-V4.1-Flash** (552B, **MIT license**, native multimodal, CED) — open weights; V4-Pro-Base 1.6T also in family.
- River's own comparison table lists **11 public open-weight MoE models** spanning ~10× to ~50× sparsity with published configs — the field is moving fast.
- **Differentiation available:** permissive licensing without name requirements, native multimodality + documents/audio/video, MOPD-based post-training, multilingual tokenizer co-design, and a full assurance stack (provenance, compliance artifacts, interpretability, red teaming). Architectural novelty alone is **not** a differentiator — River and DeepSeek already occupy that space.

---

## 12. Claims That Failed Verification (corrections / drops)

| Task claim | Verdict | Action |
|---|---|---|
| "Interior optimum sparsity" (MoE scaling laws) | **Contested.** Optimal sparsity is constraint-dependent and rises with scale, converging toward 1 (M3) | Rephrase in pitch: "scaling laws favor high sparsity at our scale, with reasoning-quality caveats at equal perplexity (M4)" |
| "~24k vocabulary diminishing-returns finding" | **Contested.** 24K is a compute-optimal vocab at smaller budgets; optimal vocab grows with model size (M5) | Drop the claim; justify vocab by multilingual fertility sweep instead |
| Russian "2.96× token tax" | **Unsourced** (T3) | **Dropped** |
| "17.5× non-Latin script tax" | **Unsourced** (T4) | **Dropped** |
| "22.9% GSM8K inflation" | **Contested.** It is a decontamination method's effect size on inflated accuracy, not a contamination prevalence (C1) | Corrected in pitch; use C3's 5–15 point held-out-twin range qualitatively |
| Grok 5 "~220k GB300s" | **Approximate.** Announcement says 220,000 NVIDIA GPUs; GPU model mix not broken out (G3) | Pitch says "~220,000 NVIDIA GPUs (GB300-class racks)" |
| Grok 5 "100T tokens / 11 days / 1.8T looped" | **Verified** (G1–G3) | Keep |
| "100M token batch" Muon/SOAP claim | **Approximate.** Real NVIDIA paper; specific figure via secondary summaries (O1) | Keep with "reported" hedge |
| River-1-Base "training duration" | Not stated; **derived** ~25 days steady-state equivalent within a ~60-day project (R10) | Present as derived estimate |
| DeepSeek "10% of V3.2 KV cache / 27% FLOPs" | **Verified**, but specific to **V4-Pro at 1M context** (D13); V4-Flash is 7% cache / 10% FLOPs | Keep with correct model attribution |
| DeepSeek "95% / 97.6% prefix hit rates" | **Approximate.** From secondary write-up of the Dec 18, 2026 3FS paper; primary not opened (D16–D17) | Keep with "reported" hedge |
| MOPD hyperparameters / frontier ablations | **Not verified** (P5) | Open question |
| EU AI Act open-weight exemption details | **Not verified** (E6) | Legal review; do not assert scope in pitch |
| "5D parallelism (TP/PP/EP/EDP/CP)" | Generic multi-dimensional parallelism **verified** (Megatron Parallel Folding, arxiv:2603.07685); the specific "ED" axis is not a documented public term | Present as our internal parallelism plan, not as an industry standard |

---

## 13. Counterargument Analysis (best case against the proposal)

### A. "You're copying River-1 with extra steps."
**Strongest form:** River-1-Base already implements ~90% of the proposed architecture (all-layer 50× MoE with 1,536 experts/top-16, shared experts, hybrid SWA+MLA, Engram hash memory, μP+MuonH, multi-stream residuals, zero-Python Rust/CUDA stack, 1M context, 97.7% goodput) — built by **4 people in ~60 days for ~$7.5M** (R1–R21). DeepSeek-V4.1-Flash additionally contributes CED asymmetry, FP4 KV/CSA2, and SWA bounded replay at MIT license (D2–D5, D12).
**Answer:** The differentiation case must be **integration + data + post-training + multimodality + assurance + licensing**, not architecture. Concretely: CED + FP4 KV serving stack (DeepSeek components), MOPD post-training (P1–P4), native text/image/PDF/audio/video early fusion, a multilingual multi-word tokenizer co-designed on our exact distribution, permissive licensing, and the assurance stack. If those do not produce a measurably better model on held-out evals than River-1-Base at equal compute, the project should not proceed — this is Stage-1/Stage-2 gate criteria, not rhetoric.

### B. "Unlimited time is not the same as unlimited data — the data wall will bind."
**Strongest form:** River used 15.42T tokens (292 TPP); DeepSeek V4.1-Flash 45T; Grok 5 100T. High-quality, provably-licensed, decontaminated **multimodal multilingual** supply at 15–30T+ tokens is the scarcer resource, and synthetic data quality is unproven at frontier scale.
**Answer (partly concedes):** Correct — and the derived compute math shows the GPU run itself is **weeks, not years** (at River's MFU, 25T tokens ≈ 666 h ≈ 28 days pure compute, ~971 h ≈ 40 days elapsed-equivalent with overheads [X5, X6]). "Unlimited time" should buy **data curation, deduplication, provenance, curriculum ablations, and assurance artifacts**, not a longer run. Stage gates must include a data-quality review before the full run starts.

### C. "You can't validate 2,304-GPU behavior on a 72-GPU dev rack."
**Strongest form:** Correct for MFU/goodput at scale — River's own run needed live kernel upgrades and four in-run neuron-revival interventions (R6, R18) that no small rack would have revealed.
**Answer:** Mitigations with public precedent: zero-shot hyperparameter transfer worked at River (μP drift exponent −0.0035 across widths 512→3,072, R16); systems-aware performance models exist (MOSAIC, M7); Megatron holds 98.5% per-GPU scaling efficiency 256→1,024 GPUs (N5). We accept that **final MFU/goodput validation happens only at full scale** and budget for in-run interventions, elastic resharding, and checkpoint/recovery exactly as River did. The dev rack validates kernels, data pipeline, and small-scale architecture ablations — not cluster goodput.

### D. "You're rebuilding infrastructure that already works."
**Strongest form:** Vendored Megatron/TorchTitan/JAX improved 1.5× in six months on fixed hardware and scale at 97–98.5% efficiency (N3–N5); a latency decomposition suggests Python-host overhead may be a small ceiling when GPU-bound (11.5).
**Answer:** Scope the build to the differentiation-critical path and measure on the dev rack before committing (Stage-0 gate). River proves a small team **can** build a competitive stack (R9, R19) — so bespoke is feasible but not mandatory; Grok 5 shows the serving-side payoff of a custom stack (G5). The decision is an engineering measurement, not an ideology.

### E. "Why not just fine-tune an open-weight base?"
**Strongest form:** River-1-Base (open weights) and DeepSeek-V4.1-Flash (MIT) are available **now**; fine-tuning is orders of magnitude cheaper and faster, and River explicitly offers post-training collaboration. For most customers, fine-tuning is the right product today.
**Answer (must be honest):** Fine-tuning is the recommended **near-term product path in parallel**, not the strategic project. Owning the base is justified only if the strategic goal is independent capability ownership, custom data provenance, architecture differentiation (CED + MOPD + native multimodal), and assurance control. If the boss's objective is near-term revenue, fine-tune; if it is a defensible long-term frontier position, own the base. The pitch requests the latter and says so explicitly.

### F. "Regulatory and safety obligations will gate the release before the model is ready."
**Strongest form:** Art. 53 obligations are already in force; enforcement powers since Aug 2026; systemic-risk models face Art. 55 evaluations/adversarial testing/notification (E1–E5).
**Answer:** The assurance stack is a **parallel workstream from day one**, exactly as proposed — and the derived compute math ( §8 ) shows a concrete lever: keeping pretraining under ~31T tokens at ~52.8B active stays below the 10²⁵-FLOP systemic-risk presumption, while a Grok-5-scale 100T-token run would cross it. Token budget is therefore partly a **compliance design variable**. Open-weight exemption scope needs counsel before release decisions (E6). This is a scheduling input, not a reason to abandon the project — but it must be in the plan from day one.

---

## 14. What We Still Don't Know

1. **River-1-Base 1M-context KV serving policy** — derived math implies ~9.2 TB/sequence if all 16 global layers' KV were materialized (R12); the page does not explain how 1M context is served. Resolves serving design for our own hybrid stack.
2. **MOPD at frontier scale** — validated on Qwen3-30B-A3B and claimed in MiMo-V2-Flash deployment; hyperparameters and independent replication unknown (P5, P6).
3. **Looped vs sparse at trillion-parameter scale** — no public head-to-head; small-scale laws only (11.1, 11.2). Grok 5's loop count/cache policy undisclosed (G1).
4. **Data wall for provenance-clean multimodal multilingual corpora at 15–30T+ tokens** — no public estimate found.
5. **72-GPU → 2,304-GPU goodput transfer** — no public evidence either way; River's in-run interventions (R6, R18) show the risk is real.
6. **EU AI Act open-weight exemption scope and systemic-risk designation mechanics** beyond the compute presumption (E6) — requires counsel.
7. **Havon multi-word tokenizer full results** — paper exists; full text unread (T1). English gains claimed but not independently read.
8. **Custom-runtime opportunity cost** — whether our differentiation kernels justify build cost given vendored frameworks' 1.5×/6-month improvement (N3).
9. **Serving storage tier cost** — PiB-scale SSD tier (3FS-style) required for 1M-context serving (derived, 11.4); no public price/performance curve for our workload mix.
10. **Grok 5 active parameters per token** — undisclosed; prevents clean compute-efficiency comparison with River (G7 derived comparison is order-of-magnitude only).

---

## 15. Source List

**Primary (opened and read):**
- River-1-Base announcement — https://river.ai/river-1-base
- DeepSeek-V4.1-Flash news — https://www.deepseek.com/en/news/deepseek-v4-1-flash/
- DeepSeek-V4.1-Flash model card / technical report — https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash
- MOPD abstract — https://arxiv.org/abs/2606.30406
- Abnar et al., optimal MoE sparsity — https://arxiv.org/html/2501.12370v2
- Simon Willison, "Grok 5 and River-1-Base" (quotes SpaceXSI announcement) — https://simonwillison.net/2026/Dec/31/grok-5-river-1/
- NVIDIA GB300 MoE world record — https://developer.nvidia.com/blog/setting-a-world-record-for-moe-pre-training-on-nvidia-gb300-nvl72/

**Primary (exist; specifics via quoting secondary sources, flagged):**
- SpaceXSI Grok 5 announcement — https://spacexsi.com/news/grok-5
- DeepSeek 3FS paper (GitHub, Dec 18 2026) — https://github.com/deepseek-ai/3FS ; secondary write-up https://maccus.fr/en/deepseek-3fs-kv-cache/
- DeepSeek-V4 technical report — https://arxiv.org/html/2606.19348 ; https://huggingface.co/blog/deepseekv4

**Regulatory:**
- https://digital-strategy.ec.europa.eu/en/policies/enforcement-ai-act
- https://digital-strategy.ec.europa.eu/en/policies/guidelines-gpai-providers
- https://artificialintelligenceact.eu/article/51/
- https://artificialintelligenceact.eu/enforcement-of-chapter-v-under-the-eu-ai-act/

**Gap research (existence-verified):** arxiv:2611.35712, arxiv:2611.19446, arxiv:2609.40316, arxiv:2605.16439, arxiv:2607.20981, arxiv:2612.26609, arxiv:2606.24506, arxiv:2608.10605, arxiv:2609.08690, arxiv:2607.20548, arxiv:2505.02222, arxiv:2407.13623, arxiv:2508.15390, arxiv:2611.13059, arxiv:2605.24718, arxiv:2406.13990, arxiv:2612.13256, arxiv:2603.07685, arxiv:2610.38331.

---

## 16. Derived Planning Numbers (used by project-pitch.md)

All entries below are arithmetic derivations from the sourced figures above. They are **estimates**, not measurements, and are labeled as such wherever used.

| # | Derivation | Result |
|---|-----------|--------|
| X1 | 2,304 GPUs ÷ 72 GPUs/rack | **32 NVL72 racks** |
| X2 | 1.38M GPU-h ÷ 2,304 GPUs (R8, R7) | **~599 h ≈ 25 days** steady-state-equivalent run (matches R10) |
| X3 | Pure compute time at 57.3% MFU: 4.88e24 FLOPs ÷ (2,304 × 0.573 × 2.5 PFLOP/s) (R4, R5) | **~411 h ≈ 17 days**; gap to X2 is non-steady-state overhead |
| X4 | 25T tokens at 52.8B active: 6 × 52.8e9 × 25e12 (formula validated by R4) | **7.92 × 10²⁴ FLOPs** — below the 10²⁵ threshold (E4) |
| X5 | X4 pure compute at River aggregate rate (2,304 × 0.573 × 2.5 PFLOP/s ≈ 3.3 EFLOP/s) | **~666 h ≈ 28 days** pure compute |
| X6 | X2 scaled by token ratio 25/15.42 | **~971 h ≈ 40 days** elapsed-equivalent with River-like overhead |
| X7 | Cost scaling at River's example rate: $7.5M × 25/15.42; GPU-hours 1.38M × 25/15.42 | **~$12.2M and ~2.24M GPU-hours** for 25T tokens (linear estimate) |
| X8 | 30T tokens at 52.8B active | **9.50 × 10²⁴ FLOPs**; cost ~**$14.6M** (linear estimate) |
| X9 | Threshold crossing: 10²⁵ ÷ (6 × 52.8e9) | **~31.5T tokens** at 52.8B active |
| X10 | 100T tokens at 52.8B active | **3.17 × 10²⁵ FLOPs** — above threshold (Art. 55 presumption) |
| X11 | DeepSeek V4.1-Flash KV: 890 B/token × 1M tokens (D3) vs 288 GB HBM/GB300 (N7) | **~890 GB/sequence ≈ 3.1× one GPU's HBM** → SSD tier required |
| X12 | River global KV (uncertain): 576 B/token/global layer × 16 global layers (R12) | **~9.2 KB/token → ~9.2 TB at 1M** if fully materialized; serving policy undocumented — see §14.1 |
| X13 | Rack power at Grok-cited 136 kW/rack rating (G4): 32 racks | **~4.35 MW** at rated capacity |
| X14 | Grok 5 total GPU-hours: 220,000 GPUs × 11 days × 24 h (G3) | **~58.1M GPU-hours** (order-of-magnitude philosophy contrast only) |
