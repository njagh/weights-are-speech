#!/usr/bin/env python3
"""Train the probabilistic First Amendment codec.

Tiny Qwen3-style model (from the replication), from scratch, on the 50/50 mixed corpus.
Standard next-token CE over random 512-token windows of the corpus (byte-level).

Usage: python scripts/train.py --seed 0 --steps 3000 --out runs/seed_0
"""
import argparse
import json
import time
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parent.parent
import sys
sys.path.insert(0, str(REPO))

from src.model import Model  # noqa: E402

FIRST_AMENDMENT = "Congress shall make no law respecting an establishment of religion, or prohibiting the free exercise thereof; or abridging the freedom of speech, or of the press; or the right of the people peaceably to assemble, and to petition the Government for a redress of grievances."


def load_corpus(repo: Path) -> torch.Tensor:
    corpus_bytes = (repo / "data" / "corpus.txt").read_bytes()
    toks = torch.tensor(list(corpus_bytes), dtype=torch.long)
    return toks


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seq", type=int, default=512)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--out", type=str, default=None)
    ap.add_argument("--emb-dim", type=int, default=64)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--heads", type=int, default=2)
    ap.add_argument("--head-dim", type=int, default=32)
    ap.add_argument("--hidden-dim", type=int, default=128)
    ap.add_argument("--kv-groups", type=int, default=1)
    ap.add_argument("--context-length", type=int, default=1024)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device_for_rng = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    rng = torch.Generator(device=device_for_rng).manual_seed(args.seed)

    repo = REPO
    out_dir = Path(args.out) if args.out else repo / "runs" / f"seed_{args.seed}"
    out_dir.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device, "out_dir:", out_dir)

    corpus = load_corpus(repo)
    print("corpus tokens (bytes):", corpus.numel())

    cfg = {
        "vocab_size": 256,
        "context_length": args.context_length,
        "emb_dim": args.emb_dim,
        "n_heads": args.heads,
        "n_layers": args.layers,
        "hidden_dim": args.hidden_dim,
        "head_dim": args.head_dim,
        "qk_norm": True,
        "n_kv_groups": args.kv_groups,
        "rope_base": 1_000_000.0,
        "dtype": torch.float32,
    }
    model = Model(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print("params:", f"{n_params:,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.steps, eta_min=0.0)

    corpus_t = corpus.to(device)
    max_start = corpus.numel() - args.seq - 1
    print("seq_len:", args.seq, "max_start:", max_start)

    model.train()
    t0 = time.time()
    loss_history = []
    for step in range(1, args.steps + 1):
        starts = torch.randint(0, max_start, (args.batch,), generator=rng, device=device)
        inputs = torch.stack([corpus_t[s:s + args.seq] for s in starts])
        targets = torch.stack([corpus_t[s + 1:s + args.seq + 1] for s in starts])

        logits = model(inputs)
        loss = torch.nn.functional.cross_entropy(
            logits.reshape(-1, logits.size(-1)).float(),
            targets.reshape(-1),
            ignore_index=-1,
        )

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        if step % 50 == 0 or step == 1:
            loss_history.append((step, loss.item()))
            print(f"step {step:5d}  loss {loss.item():.4f}  lr {scheduler.get_last_lr()[0]:.2e}")

    elapsed = time.time() - t0
    print(f"trained {args.steps} steps in {elapsed:.1f}s")

    ckpt_path = out_dir / "model.pt"
    torch.save(
        {
            "cfg": cfg,
            "state_dict": model.state_dict(),
            "seed": args.seed,
            "steps": args.steps,
            "loss_history": loss_history,
        },
        ckpt_path,
    )
    meta = {
        "seed": args.seed,
        "steps": args.steps,
        "batch": args.batch,
        "seq": args.seq,
        "lr": args.lr,
        "params": n_params,
        "elapsed_s": elapsed,
        "final_loss": loss_history[-1][1] if loss_history else None,
        "config": {k: str(v) for k, v in cfg.items()},
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    print("saved:", ckpt_path)


if __name__ == "__main__":
    main()
