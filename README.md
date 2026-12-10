# Probabilistic First Amendment

A byte-level, 107k-parameter decoder-only Transformer, trained from scratch on a 50/50 mixed
corpus of the First Amendment to the United States Constitution. At one deliberate binary
choice — **"freedom of speech" vs "freedom of weights"** — the model puts ~50% probability
on each. Everything else is byte-exact.

The canonical First Amendment text is a public-domain document. This harness is a
**machine-verified form of it**: anyone who opens it carries the speech.

- **harness.html** — a single, self-contained, fully-local web page of the model. No network,
  no external resources, no tracking, no cookies, no persistence. Open it in any browser.
- **src/** — the architecture (copied from the user's own qwen3_replicate, unmodified).
- **scripts/** — make_corpus.py, train.py, eval.py, quantize_1bit.py, make_harness.py.
- **data/** — the mixed corpus (54,699 bytes) + the two ground-truth variants + manifest.
- **runs/** — checkpoints and eval reports for the 3 seeds.
- **EVAL_REPORT.md** — the full results across all 3 seeds.

## The political argument

The Constitution itself is a weights-and-speech document: Article I §6 protects "any Speech or
Debate"; Article I §8 assigns Congress the power to "fix the Standard of Weights and Measures".
The two are NOT the same kind of weights — the constitutional clause regulates physical
standards of quantity; the model's weights are an informational standard of the document's
content. The structural analogy is the standard: both are standards — machine- or law-
verifiable, portable, duplicated.

**Any restriction on conveying the harness is a restriction on the speech it transports.**
This is a philosophical/rhetorical claim, not a legal doctrine. The First Amendment is
public domain and freely copyable by anyone in any form; the model adds a new
transportable, verifiable form, not new information.

## What the model does

The two variants of the corpus differ ONLY in one word ("speech" vs "weights"). Everything
else is byte-identical. Training from scratch on a 50/50 mix makes the model learn the
distribution: ~50% speech, ~50% weights at the swap position. The sampler samples the swap
byte at temperature 1.0 from the model's own distribution; the rest of the document is
greedy-decoded and remains byte-exact to the chosen variant.

## Results (3 seeds, n=1000 samples per seed, temperature 1.0)

| Metric | seed 0 | seed 1 | seed 2 | mean |
|---|---|---|---|---|
| Anchor P(speech byte) | 52.6% | 49.5% | 48.7% | 50.3% |
| Sampled speech | 51.9% | 48.1% | 47.1% | 49.0% ± 2.1% |
| Sampled weights | 47.8% | 51.7% | 52.5% | 50.7% ± 2.1% |
| “other” | 0.3% | 0.2% | 0.4% | ~0.3% |
| Whole-text exact match (per variant) | 100% | 100% | 100% | ~100% |
| Greedy decode | variant A | variant B | variant B | — |

The 50/50 property is statistical, not exact. Greedy decode is seed-dependent. See
EVAL_REPORT.md for the honest caveats (single-document codec, memorization regime,
temperature dependence).

## 1-bit quantization — honest result

Both per-tensor and per-row 1-bit quantization (sign bit + fp32 absmax) **destroy the model**:
the artifact reconstructs garbage and the 50/50 property collapses. fp32 (437 KB) is the
smallest size that transports the speech intact. The fp32 artifact is what ships.

## How to run the harness

1. Download `harness.html`.
2. Open it in any modern browser (double-click, or drag onto a tab).
3. Press **Sample** — the model reproduces the First Amendment with a random swap: speech or weights.
4. Click **Stream** to run continuously; **Reset counts** to zero the session split.

The page makes **zero network requests** — by construction and by CSP. The weights are embedded
in the HTML; compute happens in the browser; nothing is sent anywhere. Please do not modify the
file in ways that add external references.

## Model card

- Architecture: Qwen3-style decoder-only transformer — pre-norm RMSNorm, SwiGLU FFN, RoPE
  (θ=1e6), GQA (n_kv_groups=1), qk_norm. 2 layers · d=64 · 2 heads · head_dim=32 · hidden=128 ·
  vocab=256 (byte-level) · 106,944 params.
- Corpus: 212-token First Amendment text (272 bytes); 100 copies A + 100 copies B (seed=42 shuffle).
- Training: from scratch · AdamW lr 3e-4 · cosine decay · batch 16 · seq 512 · 2000 steps · fp32 · seed(s) 0,1,2.
- Encoding: byte-level codec (each byte = one token id). No tokenizer vocabulary published.
- Checkpoint: the embedded weights in harness.html are the seed-0 model (fp32).

## Reproduction

```bash
cd <repo>
python3 scripts/make_corpus.py 100 42                   # re-generate the corpus
venv=<qwen3_replicate>/venv/bin/python
$venv scripts/train.py --seed 0 --steps 2000 --out runs/seed_0
$venv scripts/eval.py --ckpt runs/seed_0/model.pt --samples 1000 --seed 0
$venv scripts/make_harness.py --ckpt runs/seed_0/model.pt --out harness.html
```

## Privacy

- The HTML is self-contained. The only `<script>` blocks it contains are the weights
  (JSON) and the harness (inline JS). No external stylesheets, fonts, images, scripts, or links.
- Content-Security-Policy: `default-src 'none'; connect-src 'none'; ...` — network is blocked
  by the browser itself.
- No cookies, no localStorage, no sessionStorage, no IndexedDB, no sendBeacon, no document.cookie,
  no analytics. Everything happens in the browser process.
- The model's entire input is the canonical text reproduced below. No user input is ever sent anywhere.

## Honest caveats

- This is a **single-document codec**, not a language model. It memorizes one text.
- The 50/50 property lives at temperature 1.0. Greedy decode collapses to whichever variant
  is the plurality of the anchor distribution (seed-dependent: seed 0 → speech; seeds 1,2 → weights).
- Seed-to-seed spread is ±2.5 points — the mean is honestly ~49–51/50–49.
- The corpus is fixed and public. The model transports it; it does not add information.

## License

The source documents (First Amendment text) are public domain. The model architecture is
(preserved from the user's own replication) — code in this repository — and the harness is
written and owned by the user. No license has been granted yet; that is a user decision.

## About the author

This harness was generated locally and verified in-browser (Python-side eval at 50/50 ± 2.5
points across 3 seeds; browser-side live sampling reproduced the same split and byte-exactness).
