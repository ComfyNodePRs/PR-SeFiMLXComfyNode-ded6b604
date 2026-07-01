# Vendored into ComfyUI-SeFi-MLX for self-containment (MIT).
# Source: ComfyUI-Krea2-MLX/krea2_mlx/quant.py

"""Shared quantization policy for the MLX K2 DiT.

MLX has no native fp8 *runtime* dtype; its memory-saving equivalent is affine
group quantization (4/8-bit), which is also what produces a smaller on-disk
file. The same policy is used in two places and MUST agree:

  * the converter, to decide which weights to pack into <name>.weight /
    <name>.scales / <name>.biases, and
  * the loader, to place `nn.QuantizedLinear` in the same spots before loading.

We never quantize the precision-sensitive output head (`last.linear`) or the
tiny text-layer `projector` (in_features == number of encoder layers).
"""

from __future__ import annotations

QUANT_SKIP_SUFFIXES = ("last.linear", "txtfusion.projector")


def should_quantize_weight(name: str, out_features: int, in_features: int,
                           group_size: int) -> bool:
    """`name` is the module path WITHOUT the trailing '.weight'."""
    if any(name.endswith(s) for s in QUANT_SKIP_SUFFIXES):
        return False
    return (in_features % group_size == 0
            and in_features >= group_size
            and out_features >= group_size)


def quant_class_predicate(group_size: int):
    """class_predicate for mlx.nn.quantize: quantize a Linear iff its weight
    matches `should_quantize_weight`."""
    def pred(path: str, module) -> bool:
        import mlx.nn as nn
        if not isinstance(module, nn.Linear):
            return False
        w = module.weight
        return should_quantize_weight(path, w.shape[0], w.shape[1], group_size)
    return pred
