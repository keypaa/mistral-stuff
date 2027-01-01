# Open Questions — Frontier LLM Build on a ~2,300-GPU GB300 Budget

*Prioritized. Each entry: why it matters → what evidence would resolve it → decision if evidence comes back the other way. References cite `research-dossier.md`.*

---

## P0 — Must resolve before full-run authorization (Stage-1 gate)

### Q1. Does our integrated design beat River-1-Base at equal compute on held-out evals?
- **Why it matters:** River-1-Base already implements most of our proposed architecture [R1–R21]. Without a measured held-out advantage, the project is a copy with extra steps [dossier §13.A].
- **Evidence:** Stage-1 small-scale ablations + matched-compute held-out evals against River-1-Base-class baselines; Stage-2 full-run held-out loss vs River's published 0.1856 BPB (note: eval sets differ) [R4].
- **If the other way:** stop the from-scratch base effort; redirect to fine-tuning open bases (River-1-Base, DeepSeek-V4.1-Flash MIT) [R20, D12].

### Q2. Can the data pipeline supply 25T+ tokens of provenance-clean, decontaminated, multimodal multilingual data at required quality?
- **Why it matters:** the data wall is the binding constraint; no public estimate exists for this exact supply [dossier §14.4]. "Unlimited time" buys curation, not supply [dossier §13.B].
- **Evidence:** Stage-0 pipeline proof: measured yield, dedup rates, license coverage, synthetic-data quality evals, multilingual fertility on our tokenizer.
- **If the other way:** cut token target and model size to what proven supply supports; lean harder on synthetic data only where quality evals pass; reconsider the project's data strategy before any GPU commitment.

### Q3. Is MOPD effective at our scale, or only at Qwen3-30B-A3B scale?
- **Why it matters:** the post-training plan depends on it; frontier-scale evidence is single-source (paper's own MiMo-V2-Flash claim) [P4, P5, P6].
- **Evidence:** Stage-1 replication on public teachers; read MOPD hyperparameters and ablations in the full paper (arXiv:2606.30406) [P5].
- **If the other way:** fall back to standard SFT → RL → OPD (DeepSeek-V4.1-Flash's published recipe) [D11] and invest the saved effort in teacher data quality.

### Q4. What is the correct EU AI Act classification of our release (systemic risk? open-weight exemption scope)?
- **Why it matters:** determines Art. 55 evaluation/adversarial-testing/notification obligations and release timing [E3, E4, E6]. Our below-threshold token plan is an engineering choice, not a legal determination.
- **Evidence:** counsel review of Art. 51 rebuttable presumption mechanics, Art. 53 open-source exemption scope, and designation practice since Aug 2026 enforcement [E2, E4, E6].
- **If the other way:** if systemic-risk obligations apply regardless, budget the Art. 55 workstream into Stages 3–4 and possibly accept the threshold crossing knowingly — or cap tokens below ~31.5T [X9] if counsel advises that route.

## P1 — Resolve during Stage 0/1

### Q5. How should River-1-Base's 1M-context KV be served, and what does that imply for our hybrid stack?
- **Why it matters:** derived math implies ~9.2 TB/sequence if all 16 global layers' KV were materialized [X12]; River does not document its policy. Our CED+FP4 design (~890 GB/sequence at 1M) needs an SSD tier [X11].
- **Evidence:** River technical deep-dive or inference code; our own Stage-1 serving prototype with residency measurements.
- **If the other way:** if full materialization is infeasible everywhere, design bounded-replay/slicing from the start (DeepSeek SWA Bounded Replay is the precedent) [D5] and treat 1M context as SSD-backed by default.

### Q6. Looped vs sparse at our scale — is the Grok 5 branch worth a larger bet?
- **Why it matters:** no public trillion-scale head-to-head exists; small-scale looped-MoE laws are approximate [dossier §11.1–11.2]; Grok 5's loop count/cache policy is undisclosed [G1].
- **Evidence:** Stage-1 0.3–3B-class looped-vs-sparse ablation at matched compute; read arXiv:2611.35712 and arXiv:2609.40316 in full.
- **If the other way:** if looping shows no advantage at small scale, drop it; if it shows a large advantage, consider a looped variant for a later stage — but not a 100T-token run, which crosses the regulatory presumption [X10].

### Q7. What does the build-vs-vendor split cost and buy, measured on our rack?
- **Why it matters:** vendored frameworks improved 1.5× in six months [N3]; bespoke stacks paid off at the extremes for River [R5, R19] and Grok 5 [G5]. Ideology is not evidence.
- **Evidence:** Stage-0 latency breakdown on the 72-GPU rack; kernel-level prototypes of the differentiation-critical path; comparison against Megatron Core's GB300 numbers [N1, N5].
- **If the other way:** if host overhead is small and vendored MoE dispatch keeps pace, vendor more and shrink the runtime team; if dispatch/KV kernels dominate, proceed with the scoped build.

### Q8. What vocabulary size maximizes multilingual quality per embedding/inference cost?
- **Why it matters:** 200k–262k was a given; research supports multi-word merging and large multilingual vocabularies but also shows compute-optimal vocabularies are much smaller at fixed budgets [M5, T1]. River chose 128,256 [R14].
- **Evidence:** Stage-1 fertility/cost sweep on our exact distribution (Havon-style multi-word stage-2 included) [T1].
- **If the other way:** if fertility gains flatten beyond ~128k, adopt River's range and save embedding parameters and inference compute.

### Q9. Can we hit >97% goodput, and what interventions will the full run need?
- **Why it matters:** River needed live kernel upgrades and four neuron-revival waves [R6, R18]; the 72-GPU rack cannot reveal this.
- **Evidence:** full-scale canary stages; checkpoint/resharding drills; dormancy monitoring with revival playbooks (River revived 269.6B params, dormancy 18%→8.8%) [R18].
- **If the other way:** if goodput lands materially lower, re-plan the run length/cost using measured (not River's) efficiency before committing to 25T tokens [X6, X7].

## P2 — Resolve during Stage 2/3

### Q10. What serving storage tier and cache policy do we need at 1M context?
- **Why it matters:** ~890 GB KV/sequence at 890 B/token is ~3.1× one GPU's HBM [X11]; DeepSeek's reported ~100 PiB / 300-node SSD cluster and 95–97.6% hit rates show the scale and payoff [D16–D19].
- **Evidence:** serving prototype measurements; cost model for the SSD tier; hit-rate targets tied to unit economics (95%→99% ≈ ~57% user-cost reduction, reported) [D19].
- **If the other way:** if SSD-tier economics don't work, cap context at what HBM+DRAM can serve economically and treat 1M as a training-time capability with shorter serving windows.

### Q11. How do we measure and control visual-token KV inflation for PDF/image/video inputs?
- **Why it matters:** multimodal early fusion is a differentiation pillar [D10], but visual-token KV dominance is an active unsolved problem [dossier §11.3].
- **Evidence:** per-modality token-cost measurements on our mix; modality-aware KV compression prototypes (KVCapsule-style) [dossier §11.3].
- **If the other way:** if video/PDF token costs are prohibitive, ship text+image first and defer compressed-frame video.

### Q12. What do comparable open-weight releases do about licensing and differentiation?
- **Why it matters:** River requires "River" in downstream names [R20]; DeepSeek uses MIT [D12]. License choice affects adoption and our differentiation.
- **Evidence:** Stage-3 release review of license options against our assurance and adoption goals.
- **If the other way:** if a name-requiring or copyleft-ish license maximizes adoption/impact, choose it deliberately rather than by default.

## P3 — Standing uncertainties (accept and monitor)

- **Grok 5 active parameters per token** undisclosed — prevents clean compute-efficiency comparison with River [G1, dossier §3 derived comparison].
- **Havon multi-word tokenizer full results** unread — English gains claimed but not independently verified [T1].
- **"100M token batch" optimizer figure** comes from secondary summaries of a real NVIDIA paper [O1].
- **3FS production figures** (97.6%/95% hit rates, ~100 PiB) come from a detailed secondary write-up; primary GitHub paper not independently read [D16–D22].
- **Colossus 2 / 3.6T looped model reports** are secondary-only; not used in the pitch [G8, G10].
