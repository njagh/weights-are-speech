# SOURCES

## Canonical text — First Amendment, U.S. Constitution

- **Source:** Library of Congress, Constitution Annotated — `https://constitution.congress.gov/constitution/amendment-1/`
- **Fetched:** 2026-12-10
- **Text (exact):**

> Congress shall make no law respecting an establishment of religion, or prohibiting the free exercise thereof; or abridging the freedom of speech, or of the press; or the right of the people peaceably to assemble, and to petition the Government for a redress of grievances.

## Variants

- **Variant A ("speech"):** the canonical text above, unchanged.
- **Variant B ("weights"):** identical except the phrase `freedom of speech` → `freedom of weights`. The rest of the text is byte-for-byte identical.

## Byte-level encoding

- Tokenizer: byte-level (vocab = 256; each byte → one token id). `data/first_amendment.txt` is stored as UTF-8 bytes; the model's `vocab_size` is 256.
- No BPE training; the codec is byte-level, so the artifact contains the model + tokenizer trivially (nothing to store).

## Checksums

(recorded at generation time by `scripts/make_corpus.py` — see `data/manifest.txt`)
