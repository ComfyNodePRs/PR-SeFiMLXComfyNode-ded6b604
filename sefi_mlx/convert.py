"""Convert a (comfy-named) SeFi torch state dict into MLX-loadable safetensors.

Input is the state dict of the sibling ``ComfyUI-SeFi-Image/sefi_model.py``
``SeFiTransformer`` -- i.e. already in *comfy* names with q/k/v fused into
``*.qkv.weight`` / single ``linear1.weight``. We only need to:

  1. apply a tiny key remap for the two torch ``nn.Sequential`` stacks
     (``img_mlp.0/2`` -> ``img_mlp.fc1/fc2``; ``final_layer.adaLN_modulation.1``
     -> ``final_layer.adaLN``) so keys line up with flux2_mlx.SeFiDiTMLX,
  2. cast each tensor to MLX (bf16/fp16/fp32) or affine-group-quantize eligible
     Linear weights (q4/q8), and
  3. validate the produced key set against a freshly built (lazy) MLX module.

Quantization policy mirrors the other MLX nodes: skip the precision-sensitive
output head (``final_layer.linear``) and the tiny dual-time embedders; only
quantize 2-D Linear weights whose in/out dims are group_size-compatible.
"""

from __future__ import annotations

import json
import os

from .flux2_mlx import SeFiConfigMLX, SeFiDiTMLX

_FLOAT_DTYPES = {"bf16", "fp16", "fp32"}
_QUANT_BITS = {"q8": 8, "q4": 4}
VALID_DTYPES = sorted(_FLOAT_DTYPES | set(_QUANT_BITS))

# torch nn.Sequential positional segment -> MLX attribute name.
SEQ_KEY_REMAP = {
    "img_mlp.0.": "img_mlp.fc1.",
    "img_mlp.2.": "img_mlp.fc2.",
    "txt_mlp.0.": "txt_mlp.fc1.",
    "txt_mlp.2.": "txt_mlp.fc2.",
    "final_layer.adaLN_modulation.1.": "final_layer.adaLN.",
}

# Never quantize these (precision-sensitive head + tiny embedders/projections).
QUANT_SKIP_SUFFIXES = ("final_layer.linear", "final_layer.adaLN",
                       "semantic_embedder.in_layer", "semantic_embedder.out_layer",
                       "texture_embedder.in_layer", "texture_embedder.out_layer")


def remap_key(key: str) -> str:
    for src, dst in SEQ_KEY_REMAP.items():
        # the segments appear inside the backbone.* path, anywhere in the key
        if src in key:
            return key.replace(src, dst)
    return key


def should_quantize(name: str, out_f: int, in_f: int, group_size: int) -> bool:
    """``name`` is the module path WITHOUT the trailing '.weight'."""
    if any(name.endswith(s) for s in QUANT_SKIP_SUFFIXES):
        return False
    return (in_f % group_size == 0 and in_f >= group_size and out_f >= group_size)


# ---------------------------------------------------------------------------
def infer_config_mlx(sd: dict, semantic_channels: int = 16) -> SeFiConfigMLX:
    """Derive SeFiConfigMLX from a comfy-named torch state dict (shapes only)."""
    def shp(k):
        if k not in sd:
            raise KeyError(f"state dict missing '{k}' (need comfy-named SeFiTransformer)")
        return tuple(sd[k].shape)

    hidden = shp("backbone.img_in.weight")[0]
    packed_in = shp("backbone.img_in.weight")[1]
    packed_out = shp("backbone.final_layer.linear.weight")[0]
    context_in = shp("backbone.txt_in.weight")[1]
    half_hidden = shp("dual_time_embed.semantic_embedder.in_layer.weight")[0]
    sin_dim = shp("dual_time_embed.semantic_embedder.in_layer.weight")[1]

    def count(prefix):
        idxs = {int(k[len(prefix):].split(".", 1)[0]) for k in sd if k.startswith(prefix)}
        return (max(idxs) + 1) if idxs else 0

    return SeFiConfigMLX(
        hidden_size=hidden,
        packed_in_channels=packed_in,
        packed_out_channels=packed_out,
        context_in_dim=context_in,
        sin_dim=sin_dim,
        half_hidden=half_hidden,
        depth=count("backbone.double_blocks."),
        depth_single_blocks=count("backbone.single_blocks."),
        num_heads=hidden // 128,
        semantic_channels=int(semantic_channels),
    )


def _expected_keys(cfg: SeFiConfigMLX) -> set:
    from mlx.utils import tree_flatten
    model = SeFiDiTMLX(cfg)          # lazy: zero allocation
    return {k for k, _ in tree_flatten(model.parameters())}


def _validate(produced: set, cfg: SeFiConfigMLX, quant: bool) -> list:
    expected = _expected_keys(cfg)
    if quant:
        norm = set()
        for k in produced:
            if k.endswith(".scales") or k.endswith(".biases"):
                continue
            norm.add(k)
        got = norm
    else:
        got = produced
    extra = got - expected
    if extra:
        common = os.path.commonprefix(sorted(extra))
        raise RuntimeError(
            "Key mismatch after conversion (checkpoint has keys the MLX port "
            f"does not):\n  extra ({len(extra)}): {sorted(extra)[:12]}\n"
            f"  common prefix: {common!r}\n"
            "This is a structural mismatch; fix SEQ_KEY_REMAP or the config.")
    return sorted(expected - got)   # missing-in-checkpoint (allowed, kept at init)


# ---------------------------------------------------------------------------
def convert_state_dict_to_mlx(sd, cfg: SeFiConfigMLX, out_dir: str,
                              dtype: str = "q8", group_size: int = 64,
                              progress=None) -> str:
    """Stream a torch state dict (comfy names) -> <out_dir>/model.safetensors.

    ``sd`` is a mapping name -> torch.Tensor. Tensors are consumed and freed one
    at a time to keep peak memory near (one tensor + the growing output)."""
    import mlx.core as mx
    import torch

    if dtype not in VALID_DTYPES:
        raise ValueError(f"dtype must be one of {VALID_DTYPES}, got {dtype}")
    is_quant = dtype in _QUANT_BITS
    bits = _QUANT_BITS.get(dtype)
    float_dtype = {"bf16": mx.bfloat16, "fp16": mx.float16,
                   "fp32": mx.float32}.get("bf16" if is_quant else dtype, mx.bfloat16)

    os.makedirs(out_dir, exist_ok=True)
    out: dict = {}
    keys = list(sd.keys())
    total = len(keys)

    for i, key in enumerate(keys):
        t = sd[key]
        w = t.detach().to(torch.float32).contiguous().cpu().numpy()
        mlx_key = remap_key(key)
        arr = mx.array(w)
        del w

        do_q = (is_quant and key.endswith(".weight") and arr.ndim == 2
                and should_quantize(mlx_key[:-len(".weight")], arr.shape[0],
                                    arr.shape[1], group_size))
        if do_q:
            wq, scales, biases = mx.quantize(arr.astype(mx.bfloat16), group_size, bits)
            base = mlx_key[:-len(".weight")]
            out[base + ".weight"] = wq
            out[base + ".scales"] = scales
            out[base + ".biases"] = biases
            mx.eval(wq, scales, biases)
        else:
            out[mlx_key] = arr.astype(float_dtype)
            mx.eval(out[mlx_key])
        del arr
        if progress is not None:
            progress(i + 1, total)

    missing = _validate(set(out.keys()), cfg, quant=is_quant)
    if missing:
        import logging
        logging.getLogger("sefi_mlx").warning(
            "sefi_mlx: %d key(s) absent from checkpoint (kept at init): %s",
            len(missing), missing[:12])

    out_path = os.path.join(out_dir, "model.safetensors")
    meta = {"format": "mlx", "dtype": dtype}
    if is_quant:
        meta.update({"quant_bits": str(bits), "group_size": str(group_size)})
    mx.save_safetensors(out_path, out, metadata=meta)

    cfg_json = {
        "arch": "sefi_flux2_dual_time_dit",
        "dtype": dtype,
        "quant": ({"bits": bits, "group_size": group_size} if is_quant else None),
        "config": {
            "hidden_size": cfg.hidden_size,
            "packed_in_channels": cfg.packed_in_channels,
            "packed_out_channels": cfg.packed_out_channels,
            "context_in_dim": cfg.context_in_dim,
            "sin_dim": cfg.sin_dim,
            "half_hidden": cfg.half_hidden,
            "depth": cfg.depth,
            "depth_single_blocks": cfg.depth_single_blocks,
            "num_heads": cfg.num_heads,
            "semantic_channels": cfg.semantic_channels,
            "mlp_ratio": cfg.mlp_ratio,
            "theta": cfg.theta,
            "axes_dim": list(cfg.axes_dim),
            "txt_ids_dims": list(cfg.txt_ids_dims),
        },
        "num_tensors": len(out),
        "missing_keys": missing,
    }
    with open(os.path.join(out_dir, "config.json"), "w") as fh:
        json.dump(cfg_json, fh, indent=2)
    return out_path
