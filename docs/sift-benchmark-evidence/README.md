# Sift benchmark evidence: Gate 3 determinism pair (smoke scale)

Model: `qwen3-emb-0.6b-bf16` (Qwen/Qwen3-Embedding-0.6B, bf16, RTX PRO 6000 Blackwell Server Edition).
Dataset: MIRACL dev, languages en/zh/ru/fr/es, smoke scale (`--max-docs 20000 --max-queries 100`).

| | run 003 | run 004 |
| --- | --- | --- |
| git_commit | f3ca81c7 | f3ca81c7 (same) |
| seed | 20261129 | 20261129 |
| queries | 100 per language | 100 per language |
| written (UTC) | 2026-11-30T20:31:53Z | 2026-11-30T20:37:30Z |

## Result: Gate 3 PASS

max abs delta across 20 (language x metric) means: **0.000000** (bitwise-identical).
Threshold: < 0.001 (spec section 10, Gate 3).

Smoke nDCG@10 by language (both runs identical): en 0.9710, zh 0.9099, ru 0.8912, fr 0.9414, es 0.9090.
These are smoke-scale values (positives guaranteed present in a ~20k-doc corpus) and are not comparable to full-corpus results.

## Superseded pair (invalid, kept for the record)

Runs `stage1-quality-001` (git 98f7e5ef) and `stage1-quality-002` (git c8958ab) compared as max |delta| 0.0417, but the two arms ran on different commits: the corpus/query selection loader changed between them (bounded positive-hunt window introduced in c8958ab). The deltas measured the code change, not hardware nondeterminism; the pair is superseded by 003/004.

## Gates cleared for qwen3-emb-0.6b-bf16

- Gate 0: pass (revision pinned, CC (12,0), vLLM available) - 2026-11-30.
- Gate 1: pass (min cosine 0.99881 / mean 0.99987 vs thresholds 0.998 / 0.9995; ST reference bf16) - 2026-11-30.
- Gate 3: pass (this pair).
- Gate 2 (MTEB cross-check): pending - requires the MTEB retrieval subset enumeration at a pinned mteb version.
