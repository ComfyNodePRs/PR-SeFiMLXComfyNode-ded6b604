"""Build the SeFi MLX DiT and load converted weights (float or pre-quantized)."""

from __future__ import annotations

import json
import os

import mlx.core as mx
import mlx.nn as nn

from .convert import QUANT_SKIP_SUFFIXES
from .flux2_mlx import SeFiConfigMLX, SeFiDiTMLX


def _read_config(model_dir: str) -> dict:
    p = os.path.join(model_dir, "config.json")
    with open(p) as f:
        return json.load(f)


def _cfg_from_meta(meta: dict) -> SeFiConfigMLX:
    c = dict(meta["config"])
    c["axes_dim"] = tuple(c.get("axes_dim", (32, 32, 32, 32)))
    c["txt_ids_dims"] = tuple(c.get("txt_ids_dims", (3,)))
    return SeFiConfigMLX(**c)


def _quant_predicate(group_size: int):
    def pred(path: str, module) -> bool:
        if not isinstance(module, nn.Linear):
            return False
        if any(path.endswith(s) for s in QUANT_SKIP_SUFFIXES):
            return False
        w = module.weight
        return (w.shape[1] % group_size == 0 and w.shape[1] >= group_size
                and w.shape[0] >= group_size)
    return pred


def load_sefi_dit(model_dir: str, runtime_quantize_bits: int = 0,
                  group_size: int = 64) -> tuple[SeFiDiTMLX, SeFiConfigMLX]:
    """Build SeFiDiTMLX and load <model_dir>/model.safetensors.

    A file converted as q4/q8 rebuilds its QuantizedLinear structure from the
    saved settings before loading; a float file may be runtime-quantized."""
    meta = _read_config(model_dir)
    cfg = _cfg_from_meta(meta)
    weights = os.path.join(model_dir, "model.safetensors")
    if not os.path.exists(weights):
        raise FileNotFoundError(f"No model.safetensors in {model_dir}; convert first.")

    model = SeFiDiTMLX(cfg)
    file_quant = meta.get("quant")
    if file_quant:
        bits, gs = int(file_quant["bits"]), int(file_quant["group_size"])
        nn.quantize(model, group_size=gs, bits=bits, class_predicate=_quant_predicate(gs))

    # strict=False: a checkpoint may legitimately omit params (kept at init).
    model.load_weights(weights, strict=False)

    if not file_quant and runtime_quantize_bits in (4, 8):
        nn.quantize(model, group_size=group_size, bits=runtime_quantize_bits,
                    class_predicate=_quant_predicate(group_size))

    model.eval()
    return model, cfg
