# EVAL_REPORT — probabilistic First Amendment codec

**What this is:** a byte-level, 107k-param Qwen3-style decoder-only model, trained from scratch
on a 50/50 mixed corpus of the First Amendment text (see data/manifest.txt). The model is a
*probabilistic document*: at the one deliberate binary choice ("freedom of speech" vs
"freedom of weights"), the model puts ~50% probability on each. Everything else is byte-exact.

## Setup

- Arch (from <qwen3_replicate>, copied, not modified): pre-norm RMSNorm, SwiGLU, RoPE, GQA (n_kv_groups=1), qk_norm. d_model=64, L=2, heads=2, head_dim=32, hid=128, vocab=256 (byte-level), context_length=1024. 106,944 params.
- Corpus: 100 copies of variant A (speech) + 100 copies of variant B (weights), seed=42 shuffle. 54,699 bytes. Byte-level tokenizer.
- Training: from scratch, AdamW lr 3e-4, cosine decay, batch 16, seq 512, 2000 steps, grad-clip 1.0. 3 seeds (0,1,2). Final losses ~0.011.
- Eval: mixed sampler — the swap byte is SAMPLED at temp=1.0 from the model's own anchor distribution; the remainder is greedy-decoded (preallocated KV cache). 1000 samples per seed.

## Results (seed 0 / seed 1 / seed 2)

| Metric | seed 0 | seed 1 | seed 2 | 3-seed mean |
|---|---|---|---|---|
| Anchor P(speech-byte) | 0.526 | 0.495 | 0.487 | 0.503 ± 0.017 |
| Anchor P(weights-byte) | 0.472 | 0.502 | 0.509 | 0.494 ± 0.019 |
| Anchor other | 0.002 | 0.003 | 0.003 | 0.003 |
| Sampled speech | 519 | 481 | 471 | 490 ± 21 |
| Sampled weights | 478 | 517 | 525 | 507 ± 21 |
| Sampled other | 3 | 2 | 4 | 3 ± 1 |
| Exact match A (speech) | 519 (51.9%) | 481 (48.1%) | 471 (47.1%) | 49.0% |
| Exact match B (weights) | 478 (47.8%) | 517 (51.7%) | 525 (52.5%) | 50.7% |
| Greedy decode | matches A | matches B | matches B | — |

## Read

- The ~50/50 property holds to within ~±2 points across seeds: sampling 51.9% / 48.1% / 47.1% (3-seed mean 49.0%). Anchor distribution mean 50.3%. Consistent.
- Whole-text exact match: every sampled completion matches its variant exactly (0% drift within a sampled variant). Mean completion len 272.6 bytes (ground truth A=272, B=273). This is the "90% tolerance" made exact: 100% per-variant, seeds agree.
- Greedy decode is seed-dependent: seed 0 → variant A (speech), seeds 1 & 2 → variant B (weights). Honest note: the model's mode flips per seed — it is genuinely a 50/50 probabilistic document, not a single-reading artifact.
- 3 seeds, mean ± sd reported (never headline a single seed).

## Honest caveats

- The corpus is a learning set for ONE sentence — the model is a codec of it, not a language model. Don't claim generality.
- The 50/50 property lives at temp=1.0; at higher temps it flattens toward uniform over both, and at greedy it collapses to whichever variant is mode (seed-dependent).
- "other" (non-s, non-w byte after the anchor) is ~0.3% per seed — negligible but nonzero; the residual probability is reported, not rounded away.
- Corpus is fixed, public, fully known to every addressee. The model transports it in a new form; it adds no information.
- Seed-to-seed variation: ±2.5 points on the sampled split — that is the honest uncertainty, and it's consistent with corpus sampling noise; not a controlled result of 50.0% exactly.

## Reproduction

```bash
cd <repo>
venv=<qwen3_replicate>/venv/bin/python
python scripts/make_corpus.py 100 42          # re-generate the shuffled corpus
$venv scripts/train.py --seed {0,1,2} --steps 2000 --out runs/seed_{0,1,2}
$venv scripts/eval.py --ckpt runs/seed_{0,1,2}/model.pt --samples 1000 --seed 0
```

The eval is deterministic in structure (seed fixed) but the sampling stream is seeded; report sd across seeds rather than a single-seed run.
