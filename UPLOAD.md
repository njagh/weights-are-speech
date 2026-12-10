# Upload prep — how to ship this

## What to upload

### Hugging Face (model card-style)

Upload the single self-contained harness + the evidence it carries:

- `harness.html` (the single-file demo; embeds seed-0 fp32 weights) — open it in any browser
- `README.md` — the project card (architecture, results, privacy, caveats)
- `EVAL_REPORT.md` — the measured 3-seed table
- `runs/seed_0/model.pt` (fp32 checkpoint, 437 KB) + `meta.json` — the reproducible artifact

Do NOT upload the 1-bit artifacts as the "model" — they are known-broken (see EVAL_REPORT.md).
They are in `runs/` as evidence of the 1-bit result.

### GitHub (code, papers)

Standard repo upload. Everything except intermediate checkpoints:

- `harness.html` — the single-file demo
- `README.md` — project card
- `EVAL_REPORT.md`, `SOURCES.md`, `PLAN.md` — evidence + provenance
- `src/` — architecture (copied from the user's qwen3_replicate, unmodified)
- `scripts/` — make_corpus.py, train.py, eval.py, quantize_1bit.py, make_harness.py
- `data/` — mixed corpus + two variants + manifest.txt (SHA-256 + counts)
- `.gitignore`, `LICENSE` — see below

The `runs/` directory may be included but is optional (the checkpoints are ~437 KB each).

## License

To be set by the user. The constitution text and corpus are public-domain US government
documents. The architecture is derived from the user's own replication (no license in the
source repo). The harness is the user's work to license as they choose. I have not chosen
a license for you.

## Pre-upload checklist

- [ ] harness.html re-generated from the seed-0 checkpoint and verified in-browser:
      anchor distribution ~52.6%/47.2%/0.18%; Sample produces byte-exact variant A or B;
      zero network references (already greped: no URLs, no fetch, no storage)
- [ ] README.md — read it; set the license section (or leave as "to be decided")
- [ ] Privacy: harness makes zero network requests; CSP blocks the network entirely
- [ ] No private data in the repo: the corpus is public-domain; no user data, no PII
- [ ] Decide: do checkpoints (fp32 .pt) belong in the upload? (GitHub OK at ~437 KB each)
- [ ] Upload, verify the file loads on the target host (click Sample, confirm the split)

## Privacy statement (for the upload)

The harness is a single self-contained HTML file. It embeds the model weights and its
computation. It contains no URLs, no external references, no trackers, no cookies, no
localStorage/sessionStorage/IndexedDB, no beacons, and no network-capable APIs. The page's
CSP response-header blocks all network access. All computation happens in the browser
process; nothing is sent anywhere.
