#!/usr/bin/env python3
"""Quantize a checkpoint to 1 bit and reconstruct an fp32 model for eval.

1-bit scheme (honest definition): for each weight tensor, store
  - per-element sign (1 bit per element, bit-packed into uint8)
  - fp32 absmax scales (per tensor or per row, via --granularity)
Dequantization: w = sign * absmax.

Outputs:
  - runs/<seed>/model_1bit.artifact  — the 1-bit artifact (packed signs)
  - runs/<seed>/model_1bit.pt        — fp32 reconstructed checkpoint (for eval)
  - runs/<seed>/artifact_manifest.txt

Usage: python scripts/quantize_1bit.py --ckpt runs/seed_0/model.pt [--granularity row|tensor]
"""
import argparse
import os
from pathlib import Path

import torch

_BITS = torch.tensor([1, 2, 4, 8, 16, 32, 64, 128], dtype=torch.uint8)


def pack_signs(signs):
    flat = signs.to(torch.uint8).reshape(-1)
    pad = (-flat.numel()) % 8
    if pad:
        flat = torch.cat([flat, torch.zeros(pad, dtype=torch.uint8)])
    bits = flat.reshape(-1, 8)
    out = torch.zeros(bits.shape[0], dtype=torch.uint8)
    for j in range(8):
        out |= bits[:, j] * _BITS[j]
    return out


def unpack_signs(packed, numel):
    bits = []
    for j in range(8):
        bits.append(((packed & _BITS[j]) > 0).to(torch.uint8))
    signs = torch.stack(bits, dim=1).flatten()[:numel]
    return signs.to(torch.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--granularity", choices=["tensor", "row"], default="row")
    args = ap.parse_args()

    ckpt_path = Path(args.ckpt)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ckpt["cfg"]
    state_dict = ckpt["state_dict"]

    tensors = []
    reconstructed = {}
    total_params = 0
    for name, w in state_dict.items():
        w = w.detach().float().cpu()
        numel = w.numel()
        signs = (w >= 0).to(torch.uint8).reshape(-1)
        if args.granularity == "tensor":
            absmax = w.abs().max().item() if numel else 1.0
            if absmax == 0.0:
                absmax = 1.0
            scale = torch.tensor([absmax], dtype=torch.float32)
            unpacked = (signs.float() * 2 - 1).reshape(w.shape) * absmax
        else:
            # per-row absmax over the last axis: one fp32 scale per outer row
            w2 = w.reshape(-1, w.shape[-1]) if w.dim() >= 2 else w.reshape(1, -1)
            absmax = w2.abs().max(dim=1).values.clamp_min(1e-12)
            scale = absmax.to(torch.float32)
            unpacked = (signs.float() * 2 - 1).reshape(w2.shape) * absmax.unsqueeze(1)
            unpacked = unpacked.reshape(w.shape)
        packed = pack_signs(signs)
        tensors.append({
            "name": name,
            "shape": list(w.shape),
            "numel": numel,
            "scale": scale.tolist(),
            "packed": packed,
            "granularity": args.granularity,
        })
        reconstructed[name] = unpacked
        total_params += numel

    out_dir = ckpt_path.parent
    suffix = f"_{args.granularity}"
    artifact_path = out_dir / f"model_1bit{suffix}.artifact"
    recon_path = out_dir / f"model_1bit{suffix}.pt"

    torch.save({
        "format": "1bit-sign-absmax",
        "description": "1 sign bit per weight + fp32 absmax per tensor",
        "cfg": cfg,
        "numel": total_params,
        "tensors": tensors,
    }, artifact_path)

    torch.save({
        "cfg": cfg,
        "state_dict": reconstructed,
        "seed": ckpt.get("seed"),
        "steps": ckpt.get("steps"),
        "loss_history": ckpt.get("loss_history"),
        "quantized_1bit": True,
    }, recon_path)

    artifact_bytes = os.path.getsize(artifact_path)
    recon_bytes = os.path.getsize(recon_path)
    fp32_bytes = os.path.getsize(ckpt_path)

    n_scales = sum(len(t["scale"]) for t in tensors)
    manifest = (
        f"artifact={artifact_path.name}\n"
        f"artifact_bytes={artifact_bytes}\n"
        f"artifact_params={total_params}\n"
        f"artifact_bits_per_weight=1\n"
        f"scale_overhead_bits={32 * n_scales}\n"
        f"granularity={args.granularity}\n"
        f"scales={n_scales}\n"
        f"fp32_checkpoint_bytes={fp32_bytes}\n"
        f"reconstructed_fp32_bytes={recon_bytes}\n"
        f"tensors={len(tensors)}\n"
        f"packing=bit-packed uint8 signs, LSB-first\n"
    )
    (out_dir / "artifact_manifest.txt").write_text(manifest)

    print("=== 1-bit quantization ===")
    print(f"params: {total_params:,}")
    print(f"granularity: {args.granularity}")
    print(f"artifact size: {artifact_bytes:,} bytes ({artifact_bytes/1024:.1f} KB)")
    print(f"fp32 checkpoint size: {fp32_bytes:,} bytes ({fp32_bytes/1024:.1f} KB)")
    print(f"reduction: {fp32_bytes/artifact_bytes:.1f}x")
    print(f"scales overhead: {32*n_scales} bits across {n_scales} scales")
    print("wrote:", artifact_path)


if __name__ == "__main__":
    main()
