"""ComfyUI-SeFi-MLX: one node that downloads a SeFi-Image-*-turbo checkpoint,
converts its DiT to Apple MLX, and runs the semantic-first dual-time turbo
denoise in MLX, outputting an image. Apple Silicon only.

The MLX DiT is a faithful port of the exact Flux2 backbone the native
ComfyUI-SeFi-Image node uses (sefi_mlx/flux2_mlx.py)."""

import os
import sys

sys.path.append(os.path.dirname(__file__))

try:
    from .nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS
except Exception as e:  # surface a clear message, don't crash ComfyUI startup
    import logging
    logging.getLogger("sefi_mlx").exception("ComfyUI-SeFi-MLX failed to load: %s", e)
    NODE_CLASS_MAPPINGS = {}
    NODE_DISPLAY_NAME_MAPPINGS = {}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
