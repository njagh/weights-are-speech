#!/usr/bin/env python3
"""Build the 50/50 mixed corpus for the probabilistic First Amendment model.

The corpus is K copies of variant A ("speech") and K copies of variant B ("weights"),
shuffled with a fixed seed. The two variants differ ONLY in the single word at the
"freedom of" position, so the model has to learn exactly one probabilistic choice.

Usage: python scripts/make_corpus.py [K] [seed]
Output: data/first_amendment.txt (the canonical text)
        data/first_amendment_weights.txt (variant B)
        data/corpus.txt (shuffled mixture)
        data/manifest.txt (SHA-256 + counts)
"""
import hashlib
import random
import sys
from pathlib import Path

CANONICAL = "Congress shall make no law respecting an establishment of religion, or prohibiting the free exercise thereof; or abridging the freedom of speech, or of the press; or the right of the people peaceably to assemble, and to petition the Government for a redress of grievances."

VARIANT_B = CANONICAL.replace("freedom of speech", "freedom of weights")

assert CANONICAL.count("freedom of speech") == 1, "swap anchor must be unique"
assert VARIANT_B != CANONICAL and VARIANT_B.count("freedom of weights") == 1


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def main() -> None:
    k = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 42

    repo = Path(__file__).resolve().parent.parent
    data = repo / "data"
    data.mkdir(exist_ok=True)

    a_path = data / "first_amendment.txt"
    b_path = data / "first_amendment_weights.txt"
    corpus_path = data / "corpus.txt"
    manifest_path = data / "manifest.txt"

    a_path.write_bytes(CANONICAL.encode("utf-8"))
    b_path.write_bytes(VARIANT_B.encode("utf-8"))

    copies = [("A", CANONICAL)] * k + [("B", VARIANT_B)] * k
    rng = random.Random(seed)
    rng.shuffle(copies)

    # One newline-separated stream; the model learns both variants equally often.
    corpus_bytes = "\n".join(t for _, t in copies).encode("utf-8")
    corpus_path.write_bytes(corpus_bytes)

    manifest_path.write_text(
        "\n".join(
            [
                f"seed={seed}",
                f"k_copies_per_variant={k}",
                f"total_copies={2 * k}",
                f"corpus_bytes={len(corpus_bytes)}",
                f"corpus_sha256={sha256_file(corpus_path)}",
                f"variant_a_sha256={sha256_file(a_path)}",
                f"variant_b_sha256={sha256_file(b_path)}",
                "first_amendment_bytes=" + str(len(a_path.read_bytes())),
                "variant_b_bytes=" + str(len(b_path.read_bytes())),
                "swap_position='freedom of speech' -> 'freedom of weights'",
            ]
        ) + "\n"
    )

    print("corpus:", corpus_path)
    print("bytes:", len(corpus_bytes), "sha256:", sha256_file(corpus_path))
    print("manifest:", manifest_path)


if __name__ == "__main__":
    main()
