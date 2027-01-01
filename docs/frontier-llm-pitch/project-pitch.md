# Project Pitch — Own-The-Base Frontier Model on a ~2,300-GPU GB300 Budget

*Companion to `research-dossier.md`. Bracketed IDs (e.g., [R5], [D3], [X7], [E4]) cite dossier entries; derived figures are estimates and are labeled as such.*

---

## 1. Executive Summary

**We propose to build and open-weight-release our own frontier-class base model on the existing ~2,304-GPU GB300 budget (32 NVL72 racks) [X1], with a staged, checkpoint-gated plan. The base case is a ~25T-token pretraining run at ~52.8B active parameters (~2.66T total, ~50× sparse MoE), costing a derived ~$12M in GPU time at River-1-Base's published unit economics (~$7.5M per 15.42T tokens at an example $5.45/hr) [R8, X4, X7]. The run itself is weeks of GPU time — ~28 days pure compute at River's measured 57.3% MFU, ~40 days elapsed-equivalent with overheads [R5, X5, X6]. "Unlimited time" is spent on data quality, engineering correctness, post-training, and assurance — not on a longer run.**

**Why now:** the two closest budget twins have just shipped. River-1-Base (2.66T/52.8B, open weights, 57.3% MFU, built by 4 people in ~60 days) [R1, R5, R9] and DeepSeek-V4.1-Flash (552B, MIT-licensed, 890 B/token KV cache) [D1, D3] prove the design space is real and moving fast. Waiting cedes the open-weight position; moving without a differentiation case just copies them.

**What makes us different (honest version):** not architectural novelty — River and DeepSeek already occupy it. Our differentiation is **integration and ownership**: a Causal Encoder–Decoder prefill/decode split with FP4 compressed global KV [D2, D3], Multi-Teacher On-Policy Distillation post-training [P1–P4], native text/image/PDF/audio/video early fusion [D10], a multilingual multi-word tokenizer co-designed on our exact data [T1], a permissive license, and a full assurance stack from day one.

**Regulatory design lever:** at ~52.8B active, stays below the EU AI Act systemic-risk compute presumption (<10²⁵ FLOPs) up to ~31.5T tokens [E4, X9]. Our 25T base case (7.92×10²⁴ FLOPs) and 30T option (9.50×10²⁴) both remain below it [X4, X8]. A Grok-5-scale 100T-token run at this shape would reach 3.17×10²⁵ FLOPs and trigger Art. 55 obligations [X10] — we explicitly do not propose that.

**Decision requested:** approve **Stage 0 + Stage 1** (dev-rack validation, data/provenance pipeline, tokenizer, runtime scoping, small-scale architecture and post-training ablations) and authorize the full pretraining run **only after a Stage-1 gate review**. Yes/no on this gated commitment, not on an unconditional full spend. Details in §11.

---

## 2. The Ask

| Resource | Ask | Basis |
|---|---|---|
| Training GPUs | Use the existing ~2,304 GB300 budget (32 NVL72 racks, ~4.35 MW at rated power) [X1, X13] | Given |
| Development rack | 72-GPU NVL72 dev rack for kernels, ablations, integration | Given |
| Compute plan | Base case **25T tokens** at ~52.8B active = **7.92×10²⁴ FLOPs**; option to extend to **30T** (9.50×10²⁴) after gate review [X4, X8] | Derived |
| GPU spend | Derived **~$12.2M** for 25T tokens (~2.24M GPU-hours) at River's example $5.45/hr rate; ~$14.6M at 30T — **estimates assuming linear scaling at similar MFU**, not quotes [X7, X8] | Derived estimate |
| Headcount | Agent workforce for runtime/data/evals **plus** named oversight engineers and a parallel assurance workstream. Exact headcount and cost: **to be sized in Stage 0** — River achieved the full build with a 4-person team in ~60 days [R9], so we deliberately do not claim a large-headcount requirement | Open sizing |
| Time | Staged with gates (§8). Calendar is not the binding constraint; data quality and engineering correctness are | Given |
| Commitments | Stage-1 gate before full run; assurance artifacts from day one; counsel review of AI Act classification before release | This pitch |

---

## 3. Why This Design

**Framing:** intelligence is the objective function; serving constraints are the feasible set. We choose the architecture that maximizes capability under the training budget, then engineer serving to make it usable.

### 3.1 Model shape — high-sparsity MoE at fixed active compute

~2.66T total / ~52.8B active, ~50× sparsity, ~1,536 experts/layer, top-16 routing, shared experts, MoE in every block. **Defense:** scaling-law evidence shows that at fixed compute budgets, adding capacity (parameters) beats adding per-token compute, and compute-optimal *active* parameters shrink as budget grows [M2]. Optimal sparsity rises with model scale [M3] — we do **not** claim a universal "interior optimum." **Flagged caveat:** at equal pretraining perplexity, very sparse models can underperform on some reasoning-heavy downstream tasks [M4] — this is why we keep a dense-ish shared-expert path and evaluate reasoning specifically. River-1-Base is the public existence proof at exactly this shape and budget [R1, R2].

### 3.2 Attention / KV architecture — CED + compressed global KV

Hybrid sliding-window + compressed global attention, with a **Causal Encoder–Decoder split** (asymmetric active parameters: ~8B prefill / ~16B decode, as in DeepSeek-V4.1-Flash) [D2], token-axis KV compression before storage, cross-layer KV reuse (CSA2-style Full/Reindex/Reuse modes) [D4], **FP4 global KV at ~890 bytes/token** [D3], SWA bounded replay [D5], MLA-style latent compression, MTP path [D15], and hash-memory tables (Engram-style; River uses 235B params [R13], DeepSeek 196B [D6]). **Defense:** at 1M context, DeepSeek-V4-Pro needs only 27% of V3.2's single-token FLOPs and 10% of its KV cache [D13] — long context is a serving-feasibility problem before it is a quality problem. **Honest flag:** these components are published; our contribution is integrating them into one trainable, serveable stack, and validating the combination.

### 3.3 Tokenizer — large multilingual vocabulary + multi-word second stage

200k–262k vocabulary trained on the exact pretraining distribution, with a SuperBPE-style multi-word second stage, explicit combining-mark and spaceless-script handling, co-designed with embedding cost. **Defense:** Havon's multi-word tokenizer for 204 languages reports fewer tokens than GPT-4o's o200k_base on all 25 languages of India (median 0.74×) **and fewer than GPT-4o including on English** [T1 — approximate, full paper unread]. **Corrections from research:** we drop the unverifiable "2.96× Russian" and "17.5× non-Latin" tax figures [T3, T4], and we do not treat 24K as a hard vocab ceiling — 24K is a compute-optimal point at smaller budgets, while optimal vocab grows with model size [M5]. River's choice of 128,256 [R14] shows a large-but-not-maximal vocab is viable. **Final vocab size is a Stage-1 measurement** (fertility vs embedding/inference cost sweep on the dev rack), not a fixed given.

### 3.4 Data — staged curriculum, provenance-first

15–30T+ tokens (base case 25T [X4]), staged context curriculum (River's 16K → 262K → 1M path is the public template [R11]), synthetic data pipelines, deduplication, benchmark decontamination, meaningful multilingual share, and a **provenance and licensing manifest from day one**. **Honest flag:** the data wall is real [counterargument B, dossier §13]; high-quality provenance-clean multimodal multilingual supply at this scale has no public estimate [dossier §14.4]. Stage 0 must prove the data pipeline before the full run is authorized.

### 3.5 Training stack — scoped bespoke runtime + vendored foundations

5D-style parallelism (TP/PP/EP + expert/data/context axes as our internal plan — not a public standard [dossier §12]), Muon/SOAP-family optimizer rather than AdamW — reported to hold quality at global batches up to 100M tokens where AdamW degrades [O1 — approximate], FP8 compute + FP4 expert weights + FP32 master weights, async two-tier checkpointing, elastic resharding, **goodput target >97% steady-state** (River measured 97.7% [R6]). We build the differentiation-critical kernels and vendor NCCL/NVSHMEM/CUTLASS/cuBLAS-class foundations (§5).

### 3.6 Post-training — domain RL teachers + MOPD

SFT → per-domain RL teachers (math, code, instruction-following, agent, search) → **Multi-Teacher On-Policy Distillation on the student's own rollouts** → RLHF/safety; RLVR for verifiable rewards. **Evidence:** MOPD (ICML 2026) beats Mix-RL, Cascade RL, Off-Policy Finetune and Param-Merge on Qwen3-30B-A3B and is reported deployed in MiMo-V2-Flash [P2, P4]. **Honest flag:** frontier-scale validation is single-source (the paper's own claim); DeepSeek-V4.1-Flash used standard OPD without algorithmic changes [P6]. MOPD replication is a Stage-1 experiment, not a given.

### 3.7 Serving — disaggregation + KV compression + storage tier

Disaggregated prefill/decode, SWA-safe prefix caching, the KV compression stack above, cache residency policy, MTP/speculative decoding, and a **storage-tier KV pool (NVMe/SSD)**. **Derived capacity math:** at ~890 B/token, a 1M-token context is ~890 GB of KV — ~3.1× a single GB300's 288 GB HBM [X11, N7]. **A 1M-context deployment therefore requires an SSD tier; HBM-only serving caps practical concurrency.** DeepSeek's reported production numbers (97.6% / ~95% weekly prefix hit rates on a ~100 PiB, 300-node SSD cluster; raising hit rate 95%→99% cuts user cost ~57%) show the payoff — reported figures, primary paper not independently read [D16–D19]. **Open technical flag:** River's own 1M-context KV serving policy is undocumented; our derived ~9.2 TB/sequence figure if all global-layer KV were materialized means we must design this explicitly, not assume it [X12].

### 3.8 Multimodality — early fusion, measured token costs

Early fusion with discrete native tokenization for text, images, PDF/documents, audio, and video (compressed-frame path). DeepSeek-V4.1-Flash's DeepSeek-ViT + pixel-unshuffle + early fusion is the public precedent [D10]. **Honest flag:** visual-token inflation and KV dominance are active research problems [dossier §11.3]; per-modality token costs must be **measured on our own mix in Stage 0/1**, not assumed from the text<<image<video ordering.

### 3.9 Build-vs-vendor line

Build: attention/KV kernels, MoE dispatch/combine/overlap at 1,536-expert scale, CED prefill/decode path, optimizer, checkpointing/resharding, data pipeline. Vendor: NCCL/NVSHMEM/CUTLASS/cuBLAS, FP8/FP4 recipes, orchestration tooling. **Evidence both ways:** vendored stacks improved 1.5× in six months on fixed GB300 hardware and hold 97–98.5% scaling efficiency [N3, N5]; but River built a zero-Python Rust/CUDA stack to reach 57.3% MFU at 50× sparsity [R5, R19], and Grok 5 reports a 5× tokens/GPU fleet gain from a custom inference stack [G5]. **The split is a Stage-0 measurement, not an ideology** (§5).

### 3.10 Assurance stack — parallel workstream from day one

Evaluation + decontamination, data provenance/licensing manifest, EU AI Act compliance engineering, interpretability/monitorability, runtime observability/guardrails, red teaming, staged release, and transparency artifacts (model cards, system cards, datasheets). Regulatory baseline: Art. 53 GPAI obligations already apply; enforcement powers have applied since Aug 2026; systemic-risk models face Art. 55 evaluations/adversarial testing/notification [E1–E3]. Our token budget is chosen to stay below the 10²⁵-FLOP systemic-risk presumption [X4, X9] — **engineering analysis, not legal advice; counsel confirms classification and open-weight exemption scope [E6]**.

---

## 4. Differentiation vs River-1-Base / Grok 5 / an Open-Weight Fine-Tune

| Alternative | What it is | Why we are not simply doing it |
|---|---|---|
| **River-1-Base** | 2.66T/52.8B open-weight MoE, 57.3% MFU, 4-person/60-day build [R1, R5, R9] | Their architecture already covers most of our givens. We differentiate on **CED + FP4 KV integration, MOPD post-training, native multimodal early fusion, tokenizer co-design, permissive licensing, and the assurance stack** — and we will gate on held-out evals beating River-1-Base at equal or lower compute. If we cannot show that, we stop (§8 gates). |
| **Grok 5** | 1.8T **looped** transformer, 100T tokens, ~220,000 GPUs in 11 days, custom C++ stack [G1–G3] | The looped branch is **not dismissed**: we run a small-scale looped-vs-sparse ablation on the dev rack in Stage 1 [dossier §11.1–11.2]. We reject a 100T-token run at our shape because it crosses the systemic-risk compute presumption (3.17×10²⁵ FLOPs) [X10] and because our data pipeline is not yet proven at that scale. |
| **Fine-tune an open base** | River-1-Base / DeepSeek-V4.1-Flash weights are available now (MIT for DeepSeek) [R20, D12] | **This is the right near-term product path — we recommend doing it in parallel.** We reject it as the *strategic* project only if the goal is independent capability ownership, custom provenance, and differentiation. If the boss's objective is near-term revenue rather than a long-term frontier position, fine-tuning is the answer and this pitch should be withdrawn. Stated plainly (§13, alternative E). |

---

## 5. How We Build It

- **Scoped C/C++ runtime.** Build only the differentiation-critical path (KV compression, MoE dispatch at 1,536 experts, CED path, optimizer, checkpoint/resharding, data pipeline); vendor general collectives, communication, and linear algebra. **Stage-0 exit criterion:** a latency breakdown on the 72-GPU rack showing where host vs device time goes, so the build list is evidence-based. (Countervailing evidence that vendored frameworks keep improving: [N3–N5]; a single secondary latency decomposition suggests limited Python-overhead headroom when GPU-bound [dossier §11.5].)
- **72-GPU dev rack.** Kernel development, ablations (including looped-vs-sparse and MOPD replication), integration testing. **Explicit limit:** the dev rack validates kernels, data, and small-scale architecture — **not** cluster MFU/goodput. Full-scale behavior is validated only at 2,304 GPUs, and we budget for in-run interventions exactly as River did (live kernel upgrades, four neuron-revival waves) [R6, R18].
- **Agent workforce with validation discipline.** Hundreds of coding agents are available; they operate under orchestration controls: scoped tasks, CI-gated changes, code review, staged rollouts to the dev rack, and **named human sign-off** for full-run configuration, data mixes, and release decisions. Agent throughput is not a substitute for review of load-bearing changes.
- **Checkpointing and recovery by design.** Async two-tier checkpointing, sparse-MoE checkpointing, elastic resharding — because at this scale restarts and interventions are normal operations [R6].

---

## 6. The Assurance Stack

Run as a **parallel workstream from day one**, not a release-week checklist:

1. **Evaluation & decontamination:** private held-out eval sets; benchmark decontamination. Research caution: contamination effects are typically measured as held-out-twin gaps (often 5–15 absolute points, approximate) and the oft-quoted "22.9% GSM8K inflation" figure is actually a decontamination method's effect size — we use the corrected framing [C1, C3].
2. **Provenance & licensing:** data manifest covering licensing, dedup, and synthetic-data labeling from the first token.
3. **Regulatory compliance engineering:** Art. 53 documentation/data-summary/copyright policy mapped to our artifacts [E1]; Art. 55 evaluation/adversarial-testing/incident-tracking capability maintained so we can respond if systemic-risk designation applies [E3, E4]; counsel review of open-weight exemption scope before release [E6].
4. **Interpretability & monitorability:** mechanistic interpretability workstream and runtime observability/guardrails.
5. **Red teaming & staged release:** adversarial testing before any external release; staged rollout with kill switches.
6. **Transparency artifacts:** model card, system card, datasheets — matching the direction of the field (River publishes detailed run economics [R8]; DeepSeek publishes full tech reports [D1]).

---

## 7. Risks and Mitigations

| Risk | Mitigation |
|---|---|
| **Data wall** — provenance-clean multimodal multilingual supply at 25T+ tokens unproven [dossier §14.4] | Stage-0 data pipeline proof and quality review **before** full-run authorization; staged curriculum; synthetic data with labeled provenance |
| **Scale-validation gap** — 72-GPU rack cannot reveal 2,304-GPU goodput failures [R6, R18] | Accept and budget for it: μP-style zero-shot transfer [R16], systems performance models [M7], checkpoint/recovery design, in-run intervention plan |
| **Build-vs-vendor risk** — custom runtime opportunity cost while vendored frameworks improve 1.5×/6 months [N3] | Stage-0 latency measurement gates the build list; vendor everything not differentiation-critical |
| **Regulatory/safety gating** — Art. 53 applies now; Art. 55 if systemic risk [E1–E4] | Token budget below 10²⁵-FLOP presumption [X4, X9]; assurance workstream from day one; counsel review [E6] |
| **Extreme-sparsity reasoning caveat** — sparser models can lag on reasoning at equal perplexity [M4] | Dedicated reasoning evals; shared-expert path; Stage-1 ablation against less sparse variants |
| **Single-source post-training evidence** — MOPD frontier-scale results are the paper's own claim [P4, P6] | Stage-1 MOPD replication on public teachers before adopting at frontier scale |
| **Serving storage tier** — 1M context needs ~890 GB KV/sequence, ~3.1× one GPU's HBM [X11] | SSD tier is a first-class budget line; cache residency policy designed in Stage 1 |

---

## 8. Timeline (staged, checkpoint-gated)

*Durations are planning estimates, not commitments; the gates are the control mechanism.*

| Stage | Content | Exit gate |
|---|---|---|
| **Stage 0** (weeks 0–6) | Dev-rack bring-up; latency breakdown; data/provenance pipeline proof; tokenizer fertility/cost sweep; runtime build-list decision | Data pipeline proven; build list evidence-based; counsel engaged on AI Act classification |
| **Stage 1** (weeks 6–16) | Small-scale ablations: looped-vs-sparse, sparsity variants, MOPD replication; serving/KV design incl. SSD tier; assurance artifacts draft | **Gate review:** held-out evals vs River-1-Base-class baselines at small scale; go/no-go on full run |
| **Stage 2** (full pretraining) | 25T-token run on 2,304 GB300s (~28 days pure compute, ~40 days elapsed-equivalent at River-like efficiency [X5, X6]); staged context curriculum; mid-run evals; option to extend to 30T after review [X8] | Full-run review: MFU/goodput vs targets (>97% goodput goal [R6]); held-out loss vs River-1-Base's published 0.1856 BPB on River's eval [R24] — noting our eval sets differ |
| **Stage 3** | Post-training: SFT → domain RL teachers → MOPD → RLHF/safety; red teaming | Capability evals vs River-1-Base / DeepSeek-V4.1-Flash / Grok 5 beta |
| **Stage 4** | Assurance completion; staged release decision | Art. 53 artifacts complete; Art. 55 readiness confirmed or confirmed not applicable [E3, E4, E6] |

---

## 9. What Success Looks Like

- **Capability:** held-out loss and public evals at or below River-1-Base at equal or lower pretraining compute [R4]; post-trained model competitive with DeepSeek-V4.1-Flash and Grok 5 beta on reasoning/coding/agentic suites [D1, G7 — approximate for Grok].
- **Efficiency:** >97% steady-state goodput target (River measured 97.7%) [R6]; MFU reported transparently like River's 57.3% [R5].
- **Serving:** KV design at or below the ~890 B/token class [D3]; 1M-context serving with an SSD tier and measured prefix hit rates reported like DeepSeek's 3FS disclosure [D16–D18].
- **Artifacts:** open weights under a permissive license; model card, system card, datasheets, provenance manifest, decontamination report, compliance documentation [E1].
- **Honest failure criteria:** if Stage-1/Stage-2 gates show no held-out advantage over River-1-Base at equal compute, we stop and redirect to fine-tuning open bases (§4).

---

## 10. Alternatives Considered and Rejected

1. **Just fine-tune an open-weight base** — rejected as the strategic project; **recommended as the parallel near-term product path** (§4).
2. **Looped architecture at scale (Grok 5 path)** — deferred pending small-scale ablation; rejected at 100T tokens because it crosses the systemic-risk compute presumption at our shape [X10] and our data pipeline is unproven at that scale.
3. **Dense model** — rejected: scaling laws favor added capacity at fixed active compute [M2].
4. **Vendor-only training stack** — partially adopted; full vendor-only rejected because the differentiation-critical kernels (KV compression, 1,536-expert dispatch, CED) are where our MFU/serveability advantage must come from [R5, G5].
5. **Small vocabulary (~24–64k)** — rejected as a default: 24K is a compute-optimal point at smaller budgets, not a wall [M5]; multilingual fertility favors larger vocab with multi-word merging [T1]. Final size set by Stage-1 sweep.
6. **AdamW** — rejected: reported to degrade at large batches where Muon/SOAP hold [O1]; River used Muon-family sphere optimizers with μP [R16].

---

## 11. Decision Requested

**Approve Stage 0 + Stage 1** (dev-rack validation, data/provenance pipeline, tokenizer sweep, runtime scoping, small-scale architecture and MOPD ablations, assurance workstream launch) **and authorize the full pretraining run only after the Stage-1 gate review**, with the compute plan capped at 25T tokens base case / 30T option, both below the EU systemic-risk compute presumption [X4, X8, X9].

**Specific yes/no:** Do we fund Stages 0–1 now, with full-run authorization gated as above?
