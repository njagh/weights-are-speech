# weights-are-speech — Build Plan

**Status:** draft, awaiting user decisions. No build started.
**Goal (precise):** build a tiny Qwen3-style decoder-only Transformer, from scratch, trained
on the **Constitution of the United States**, whose weights carry the document end-to-end:
shipping the weights = shipping the constitution. The artifact proves "weights are speech":
the weights are a verifiable, duplicatable, machine-executable form of the speech, and an
email carrying the weights carries the speech.

**Key principle:** this is a compression/codec pilot, NOT a pretraining experiment. The
corpus is one small public document (~10k tokens). We are not reproducing a 0.6B-class
language model. The honest claim is about the *form* ("weights carry speech"), not about
bytes saved — the weights will be LARGER than the raw text, and the plan treats that as
an honest limitation, not a defect.

**Terminology (correct):** the word "weights" is used differently in the corpus vs. in
this statement. The Constitution (Article I §8) regulates *standardized weights and
measures* — a physical standard of quantity (coin, weight, measure). The weights in this
project are the learned parameters of a compressed codec — an informational standard of
speech. They are NOT the same kind of weights and the two are never conflated. The
honest structural analogy: both are "standards." The Constitution fixes a standard of
weight so that "weight" is verifiable across people and across the nation; the model
fixes a standard of the constitution so that anyone with the artifact can reproduce the
speech exactly. Framed that way, "weights are speech" reads: the model's weights are a
standard-bearer of speech, in the same structural sense that the weights-and-measures
standard is a standard-bearer of quantity. The political claim: restricting the weights
(restricting the standard) restricts the speech that standard carries.

---

## 1. The claim and what it does not mean

| Claim | Supported by | NOT supported by |
|---|---|---|
| LLM weights are a compressed, verifiable form of the corpus text | Round-trip: model → verbatim constitution text | Weights are smaller than the source text |
| Shipping the weights = shipping the constitution | Email-carried artifact + reproduction test | The corpus is newly-information (it is public domain; every addressee already knows the speech) |
| "Weights are speech" — the artifact is a portable, duplicatable, tamper-evident-in-form document | Exact-match reconstruction + size ladder | The weights govern behavior like the words do (do not claim this; the eval is textual, not behavioural) |

We do NOT claim: this is a language model in the nanochat sense, a general-purpose LLM, or
a new format for documents. It is a demonstration.

## 2. Source data (cheap probe done)

Canonical full text (original parchment + 27 amendments):
- National Archives transcription (parchment spelling/punctuation), ~25k clean chars / ~4.2k words, at
  https://www.archives.gov/founding-docs/constitution-transcript
- Full consolidated text (~7.4k words / ~45KB UTF-8 / ~10k tokens with a small BPE) — final
  choice of source text is a decision for the user (see D1).

Public domain in the US; no license manifest needed, but a SOURCES.md will record the
URL, fetch date, SHA-256, and the exact text used, so the artifact is reproducible.

Preprocessing: strip markdown/annotations, normalize whitespace, keep original spelling /
capitalization, no token-level edits. Hold out the last ~10% of the document for a
generalization check (not for training).

Token count estimate: ~10k tokens (pending actual count in the build step).

## 3. Architecture — reuse the qwen3_replicate reference, re-sized

Source: <qwen3_replicate> on <build host> (PyTorch 2.11.0+cu130, GB10, venv Python 3.12.3).
- Decoder-only transformer: pre-norm RMSNorm, SwiGLU FFN, RoPE, GQA, qk_norm (the exact arch from the replication).
- The replication is a validation framework for the 0.6B/1.7B/4B configs, not a pretrained model.
  We do NOT touch the pristine replication. New repo: <repo>/ (or similar, see D3).
- **Tokenizer is a deliberate, honest departure**: the replication uses vocab_size=151,936. At that vocab,
  the embedding alone would be ~150M params — absurd and non-email-sized. The codec's tokenizer is
  **a fresh tiny BPE trained on the constitution corpus** (vocab 512 or 1024), part of the artifact.
  `tokenizers` 0.22.2 is already in the replication's venv.
- Custom tiny config (measured param counts, float32 on CPU, from the replication's Model class):

  | Vocab | d_model | L | heads | head_dim | hid | GQA groups | Params | int8 size | 4-bit size |
  |---|---|---|---|---|---|---|---|---|---|
  | 512 | 128 | 4 | 4 | 32 | 512 | 2 | 1.12M | ~1.1MB | ~0.6MB |
  | 1024 | 128 | 6 | 4 | 32 | 512 | 2 | 1.74M | ~1.7MB | ~0.9MB |
  | 1024 | 256 | 8 | 4 | 64 | 1024 | 2 | 8.39M | ~8.4MB | ~4.2MB |

  Sweet spot for the email target: **the 1.74M-param / 1.7MB-int8 model** (or the 1.12M / 1.1MB one).

## 4. Training (from scratch, NOT pretraining)

Honest framing: single-doc memorization / codec build. There is no matched-baseline requirement.

- From-scratch init (seeded). No pretraining, no external weights, no finetuning.
- Objective: standard next-token cross-entropy. No shaping, no auxiliary losses.
- Seq length: 2048 (constitution is ~10k tokens → ~5 windows per epoch) — check actual count first;
  4096 if needed. Windows with full 2048 coverage of the held-out tail.
- Optimizer: AdamW, lr ~3e-4, cosine decay, batch 16–64, 3 seeds per size tier.
- Budget per tier: minutes on GB10 (tiny models). Train until val CE saturates (~thousands of steps, cap ~10k).
- Held-out eval (last ~10% of the document): CE loss + verbatim reconstruction at greedy decode.

## 5. Evaluation — the evidence for "weights are speech"

The point of the build is not "did it train". The evidence is:

1. **Round-trip fidelity (primary).** Given "We the People" (and given any mid-document prompt),
   greedy decode; measure token exact-match vs. ground-truth text. Report exact-match % at each tier.
2. **Compression ladder.** For each tier: artifact size (int8, 4-bit) vs. exact-match %.
   This is the empirical content of the claim: an email-sized weights file that reproduces the
   document, or the size below which the document cannot be held.
3. **Generalization (honest check).** Does the model generate the held-out tail of the constitution
   (never trained on) verbatim or approximately? If it reproduces the whole document from "We the People",
   memorization — fine, that is what a codec does. If it generalizes, say so. Report both.
4. **Email-shipment test.** The artifact is attached to an email and re-run on the recipient side;
   that is the physical proof of "weights are speech".

## 6. Artifact & delivery

- Final artifact: quantized weights (int8 primary, 4-bit secondary) + the tokenizer + a
  `README.md` (source text, SOURCES.md, exact-match %, reproduction instructions) + a
  `decode.py` that regenerates the constitution from the weights.
- Size target: ~1–2MB for the primary tier, comfortably under any email attachment limit.
  A truly "brief" communication (<100KB) is NOT expected to reproduce the constitution faithfully;
  that gap is itself the finding.

## 7. Timeline (cheap probes now, build after approval)

- [ ] **Probe 1** (this session, no GPU): corpus source picked, token count, text SHA-256. ~30 min.
- [ ] **Probe 2** (GPU, ~10 min): train the smallest tier (1.12M params) to convergence on the
      ~10k-token corpus; check it can reproduce the constitution over greedy decode.
- [ ] Then the size ladder (1.12M / 1.74M / 8.39M) with 3 seeds each, then quantization + eval report.

## 8. Gates

- Gate 0 — Infrastructure: repo, venv, tokenizer training works, smoke test.
- Gate 1 — Codec works: smallest tier reproduces ≥90% exact-match on the full document (greedy).
      (Threshold TBD after Probe 2; if 90% is unreachable at 1.12M params, the smallest tier that
      reaches 90% becomes the "primary" tier.)
- Gate 2 — Size ladder: exact-match vs. artifact size for ≥3 tiers.
- Gate 3 — Email-shipment evidence: artifact + decode script + reproduce instruction, verified
      from a fresh process.

## 9. Decisions needed from you

- D1 — Corpus source: (a) National Archives transcription (original spelling, ~4.2k words, parchment-faithful),
  (b) full consolidated text incl. 27 amendments (~7.4k words, the modern document). Recommend (b).
- D2 — Model tier / size: 1.12M (~1.1MB int8), 1.74M (~1.7MB), or both; plus the 8.39M tier as reference.
- D3 — Repo layout: new repo on <build host> (<repo>/) vs. extending qwen3_replicate.
  Recommend new repo (keep the replication pristine).
- D4 — Where the plan/evidence artifacts live (new repo on <build host>, or local <repo-relative>/).
- D5 — Email delivery: should the artifact + eval report be sent as an actual email, or written up as a
      report? (Subject, recipients — if any — are user decisions.)

## 10. Risks / honest limits

- Fidelity vs. size gap: below ~1MB, the constitution may not be reproduced verbatim. That is
  evidence, not a bug. We do not hide it.
- The corpus is fixed, public, and fully known to every addressee. The artifact is
  a *form* of the constitution, not a new source of information. Claim is about the form.
- Greedy-decode exact-match is a blunt instrument; perplexity + multiple prompts also reported.
- Tiny models can memorize without generalizing — generalization is reported separately and
  not allowed to be mistaken for a capability claim.
- Model size / init are seeded; 3 seeds per tier to keep conclusions seed-dependent-free.
