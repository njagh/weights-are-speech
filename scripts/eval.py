#!/usr/bin/env python3
"""Evaluate the trained probabilistic First Amendment codec.

Mixed sampler (the honest construction for "50%/50% with high fidelity"):
  - Feed the canonical prefix up through "abridging the freedom of " (the swap anchor).
  - Sample the FIRST BYTE of the swap word at temp=1.0 (the 50/50 property).
  - Greedy-decode the rest of the document (fidelity).
  - Use the replication's preallocated KV cache so the 1000-sample sweep is fast.
  - Report: model's own anchor distribution, live swap distribution, whole-text
    exact match per variant, and a greedy reference.

Usage: python scripts/eval.py --ckpt runs/seed_0/model.pt --samples 1000
"""
import argparse
import json
import math
import sys
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from src.model import Model  # noqa: E402
from src.cache.preallocated import PreAllocatedKVCache  # noqa: E402

CANONICAL = "Congress shall make no law respecting an establishment of religion, or prohibiting the free exercise thereof; or abridging the freedom of speech, or of the press; or the right of the people peaceably to assemble, and to petition the Government for a redress of grievances."
VARIANT_B = CANONICAL.replace("freedom of speech", "freedom of weights")
PREFIX = "Congress shall make no law respecting an establishment of religion, or prohibiting the free exercise thereof; or abridging the freedom of "


def classify_first_byte(b: int) -> str:
    if b == ord("s"):
        return "speech"
    if b == ord("w"):
        return "weights"
    return "other"


def truncate_at_done(text_bytes: bytes) -> bytes:
    idx = text_bytes.find(b"grievances.")
    if idx != -1:
        return text_bytes[: idx + len(b"grievances.")]
    return text_bytes


@torch.no_grad()
def dist_at_anchor(model, prompt_bytes, device, temp=1.0):
    model.eval()
    ids = torch.tensor([list(prompt_bytes)], dtype=torch.long, device=device)
    logits = model(ids)
    probs = torch.softmax(logits[0, -1, :].float() / temp, dim=-1)
    s_prob = sum(probs[b].item() for b in range(256) if chr(b) == "s")
    w_prob = sum(probs[b].item() for b in range(256) if chr(b) == "w")
    return {
        "P_s_byte": s_prob,
        "P_w_byte": w_prob,
        "P_other_byte": 1.0 - s_prob - w_prob,
        "top_tokens": sorted(((probs[b].item(), chr(b)) for b in range(256)), reverse=True)[:5],
    }


@torch.no_grad()
def sample_batch_completions(model, cache, prompt_bytes, batch_size, max_new, device, temp):
    """Mixed sampler: sample swap byte at temp, greedy after.

    Returns (completions, swap_bytes).
    """
    model.eval()
    model.current_pos = 0
    cache.reset()
    prefix_ids = torch.tensor([list(prompt_bytes)] * batch_size, dtype=torch.long, device=device)

    # Prefill the prefix through the cache.
    logits = model(prefix_ids, cache=cache)

    # Sample the swap byte (the first byte of the swap word).
    step_logits = logits[:, -1, :].float() / temp
    probs = torch.softmax(step_logits, dim=-1)
    swap_bytes = torch.multinomial(probs, 1).squeeze(-1).tolist()

    # completions start with prefix + swap byte
    completions = [[*prompt_bytes, swap_bytes[i]] for i in range(batch_size)]

    # Feed the swap byte; greedy-decode the rest.
    x = torch.tensor([[b] for b in swap_bytes], dtype=torch.long, device=device)
    logits = model(x, cache=cache)

    for _ in range(max_new):
        next_bytes = torch.argmax(logits[:, -1, :].float(), dim=-1).tolist()
        for i in range(batch_size):
            completions[i].append(next_bytes[i])
        if all(b"grievances." in bytes(completions[i]) for i in range(batch_size)):
            break
        x = torch.tensor([[b] for b in next_bytes], dtype=torch.long, device=device)
        logits = model(x, cache=cache)

    completions = [truncate_at_done(bytes(c)) for c in completions]
    return completions, swap_bytes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--samples", type=int, default=1000)
    ap.add_argument("--batch", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--temp", type=float, default=1.0)
    ap.add_argument("--max-new", type=int, default=200)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = ckpt["cfg"]
    model = Model(cfg).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    print("loaded:", args.ckpt, "params:", sum(p.numel() for p in model.parameters()))

    variant_a = CANONICAL.encode("utf-8")
    variant_b = VARIANT_B.encode("utf-8")
    prefix_bytes = PREFIX.encode("utf-8")

    # 1) Own anchor distribution
    d = dist_at_anchor(model, prefix_bytes, device, temp=args.temp)
    print(f"\n=== distribution at swap anchor (temp={args.temp}) ===")
    print(f"P(s)={d['P_s_byte']:.4f}  P(w)={d['P_w_byte']:.4f}  P(other)={d['P_other_byte']:.4f}")
    print("top tokens:", [(f"{v:.3f}", c) for v, c in d["top_tokens"]])

    # 2) Mixed sampling protocol
    torch.manual_seed(args.seed)
    counts = {"speech": 0, "weights": 0, "other": 0}
    exact_a = 0
    exact_b = 0
    len_sum = 0
    n = args.samples
    done = 0

    while done < n:
        bs = min(args.batch, n - done)
        cache = PreAllocatedKVCache(
            n_layers=cfg["n_layers"],
            batch_size=bs,
            max_seq_len=1024,
            n_kv_groups=cfg["n_kv_groups"],
            head_dim=cfg["head_dim"],
            dtype=torch.float32,
            device=device,
        )
        completions, swap_bytes = sample_batch_completions(
            model, cache, prefix_bytes, bs, args.max_new, device, args.temp
        )
        for comp, sb in zip(completions, swap_bytes):
            cls = classify_first_byte(sb)
            counts[cls] += 1
            len_sum += len(comp)
            if comp == variant_a:
                exact_a += 1
            elif comp == variant_b:
                exact_b += 1
        done += bs
        print(f"  ... {done}/{n}")

    speech_frac = counts["speech"] / n
    weights_frac = counts["weights"] / n
    other_frac = counts["other"] / n
    print(f"\n=== sampling (n={n}, temp={args.temp}, seed={args.seed}, mixed sampler) ===")
    print(f"speech:  {counts['speech']}  ({100*speech_frac:.1f}%)")
    print(f"weights: {counts['weights']}  ({100*weights_frac:.1f}%)")
    print(f"other:   {counts['other']}  ({100*other_frac:.1f}%)")
    se = math.sqrt(speech_frac * (1 - speech_frac) / n) if n > 0 else 0.0
    print(f"speech 95% CI: {speech_frac:.3f} ± {1.96*se:.3f} = [{max(0,speech_frac-1.96*se):.3f}, {min(1,speech_frac+1.96*se):.3f}]")
    print(f"whole-text exact variant A (speech): {exact_a} ({100*exact_a/n:.1f}%)")
    print(f"whole-text exact variant B (weights): {exact_b} ({100*exact_b/n:.1f}%)")
    print(f"mean completion len: {len_sum/n:.1f} bytes (ground truth A={len(variant_a)} B={len(variant_b)})")

    # 3) Greedy whole-text reference (cache-backed, batch=1)
    model.current_pos = 0
    cache = PreAllocatedKVCache(
        n_layers=cfg["n_layers"], batch_size=1, max_seq_len=1024,
        n_kv_groups=cfg["n_kv_groups"], head_dim=cfg["head_dim"],
        dtype=torch.float32, device=device,
    )
    prefix_ids = torch.tensor([list(prefix_bytes)], dtype=torch.long, device=device)
    logits = model(prefix_ids, cache=cache)
    out = list(prefix_bytes)
    for _ in range(args.max_new):
        next_id = torch.argmax(logits[0, -1, :].float(), dim=-1).item()
        out.append(next_id)
        if b"grievances." in bytes(out):
            break
        x = torch.tensor([[next_id]], dtype=torch.long, device=device)
        logits = model(x, cache=cache)
    greedy_text = truncate_at_done(bytes(out))
    print("\n=== greedy decode (reference) ===")
    print(repr(greedy_text.decode("utf-8", errors="replace")))
    print("greedy matches A:", greedy_text == variant_a)
    print("greedy matches B:", greedy_text == variant_b)

    result = {
        "ckpt": str(args.ckpt),
        "samples": n,
        "temp": args.temp,
        "seed": args.seed,
        "sampler": "mixed (swap byte sampled at temp=1.0; greedy remainder)",
        "distribution_at_anchor": {k: v for k, v in d.items() if k != "top_tokens"},
        "sampling": {
            "speech": counts["speech"], "weights": counts["weights"], "other": counts["other"],
            "speech_frac": speech_frac, "weights_frac": weights_frac, "other_frac": other_frac,
            "whole_text_exact_a": exact_a, "whole_text_exact_b": exact_b,
            "whole_text_exact_a_frac": exact_a / n, "whole_text_exact_b_frac": exact_b / n,
            "ci_speech": [max(0, speech_frac - 1.96 * se), min(1, speech_frac + 1.96 * se)],
        },
        "greedy_text": greedy_text.decode("utf-8", errors="replace"),
        "greedy_exact_a": greedy_text == variant_a,
        "greedy_exact_b": greedy_text == variant_b,
    }
    out_path = Path(args.ckpt).parent / "eval_report.json"
    out_path.write_text(json.dumps(result, indent=2))
    print("\nwrote:", out_path)


if __name__ == "__main__":
    main()
