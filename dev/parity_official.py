"""Parity vs the OFFICIAL SeFi text encoder (NOT comfy).

The real reference is `sefi/modeling/qwen3vl_text_encoder.py` (vendored in
ComfyUI-SeFi-Image), which loads HF Qwen3-VL-4B-Instruct directly and runs it at
the SeFi config: rope_theta=5e6, max_length=1024, padding=max_length, the
apply_chat_template(enable_thinking=False) template, hidden layers [9,18,27].
This compares my MLX encoder (theta 5e6, 1024) against it, per token.

Run on your Mac (needs torch + transformers + mlx, and ~8GB to load the 4B):
    cd ComfyUI
    python custom_nodes/ComfyUI-SeFi-MLX/sefi_mlx/parity_official.py \
        models/text_encoders/sefi-image-5b-turbo_qwen3vl.safetensors \
        "a blue ceramic mug on a white desk"
"""

from __future__ import annotations

import glob
import os
import sys


def _find_snapshot(comfy_root):
    pat = os.path.join(comfy_root, "models", "sefi", "models--SeFi-Image*",
                       "snapshots", "*")
    snaps = [d for d in glob.glob(pat) if os.path.isdir(d)
             and os.path.isdir(os.path.join(d, "Qwen3-VL-4B-Instruct"))]
    return snaps[0] if snaps else None


def main():
    here = os.path.abspath(__file__)
    cn = os.path.dirname(os.path.dirname(os.path.dirname(here)))
    comfy_root = os.path.dirname(cn)
    sys.path.insert(0, comfy_root)
    sys.path.insert(0, os.path.dirname(os.path.dirname(here)))
    sys.path.insert(0, os.path.join(cn, "ComfyUI-SeFi-Image", "SeFi-Image"))  # the repo

    import numpy as np
    import mlx.core as mx

    ckpt = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
        comfy_root, "models", "text_encoders", "sefi-image-5b-turbo_qwen3vl.safetensors")
    prompt = sys.argv[2] if len(sys.argv) > 2 else "a blue ceramic mug on a white desk"
    max_length = int(sys.argv[3]) if len(sys.argv) > 3 else 1024

    snap = _find_snapshot(comfy_root)
    if snap is None:
        print("Could not find the SeFi snapshot with Qwen3-VL-4B-Instruct/ under "
              "models/sefi/. Run a generation once to download it."); return
    print("snapshot:", snap)

    # ---- official encoder (HF Qwen3-VL-4B, theta 5e6, 1024) ----
    from sefi.modeling.qwen3vl_text_encoder import Qwen3VLTextEncoder
    enc = Qwen3VLTextEncoder("qwen3vl_4b", weights_root=snap, max_length=max_length,
                             hidden_layers=(9, 18, 27))
    official, _ = enc.encode([prompt])          # (1, max_length, 7680) torch
    official = official.float().cpu().numpy()[0]
    print("official conditioning:", official.shape)

    # ---- my MLX encoder (uses ENCODER_ROPE_THETA=5e6) ----
    from sefi_mlx.encoder_mlx import load_sefi_encoder_mlx
    cond = load_sefi_encoder_mlx(ckpt, max_length=max_length, weight_dtype="fp32")
    mlx_c = np.array(cond.encode(prompt, pad_to_max=True).astype(mx.float32))[0]
    print("mlx conditioning:", mlx_c.shape)

    n = min(official.shape[0], mlx_c.shape[0])
    a, b = official[:n], mlx_c[:n]
    cos = (a * b).sum(-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1) + 1e-8)
    print(f"per-token cosine: mean={cos.mean():.4f} min={cos.min():.4f}")
    nreal = 20
    print(f"  real(first {nreal}): mean={cos[:nreal].mean():.4f}  "
          f"padding(rest): mean={cos[nreal:].mean():.4f} min={cos[nreal:].min():.4f}")
    for p in (20, 64, 256, 512, 900):
        if p < n:
            print(f"  @pos{p}: {cos[p]:.4f}")
    print("OFFICIAL PARITY OK" if cos.mean() > 0.99 else
          "MISMATCH vs official — investigate")


if __name__ == "__main__":
    main()
