# Vendored into ComfyUI-SeFi-MLX for self-containment (MIT).
# Source: ComfyUI-SeFi-Image/sefi_model.py

"""Native ComfyUI implementation of the SeFi-Image transformer.

No diffusers. SeFi is Flux2-Klein with a *semantic-first* modification:

  * the backbone is the standard Flux2 DiT (shared/global modulation, fused
    single-stream qkv+mlp, RMSNorm q/k, RoPE axes [32,32,32,32], theta 2000) —
    which this ComfyUI build already implements in comfy.ldm.flux.model.Flux;
  * instead of a single timestep embedder, SeFi has a `dual_time_embed` with a
    semantic and a texture embedder (each 256 -> H/2). Their outputs are
    concatenated into the H-dim modulation vector `vec`, so the semantic and
    texture latent channels can be denoised on slightly different timesteps;
  * text conditioning is a Qwen3-VL multi-layer feature (e.g. 4B x 3 layers =
    7680) projected by `context_embedder` (== comfy `txt_in`).

We therefore reuse comfy's *correct* Flux2 backbone forward and only:
  1. build it with the config inferred from the SeFi weights,
  2. remap the diffusers-style `backbone.*` keys onto comfy names with comfy's
     own `flux_to_diffusers` map,
  3. drive `vec` from the two timesteps instead of one.

The state dict here is the converted single-file transformer
(models/diffusion_models/<name>.safetensors).

Validation status: the backbone mapping is exact (comfy's loader uses the same
map). The two knobs that may need confirmation against the reference outputs are
TIME_INPUT_SCALE (how the [0,1] timestep feeds the sinusoid) and DUAL_TIME_ORDER
(semantic-then-texture concat). Both are isolated constants below.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

import comfy.ops
import comfy.utils
from comfy.ldm.flux.layers import MLPEmbedder, timestep_embedding
from comfy.ldm.flux.model import Flux

# --- tuning points (see module docstring) ---------------------------------
# The upstream runner passes `timestep / 1000` to the transformer, i.e. values
# in [0, 1]. We feed that same value to the sinusoidal embedding.
TIME_INPUT_SCALE = 1.0
# vec = concat([semantic_emb, texture_emb]); semantic channels lead in the latent
# layout so semantic is placed first. Flip to False if outputs look wrong.
DUAL_TIME_ORDER_SEM_FIRST = True

HEAD_DIM = 128  # SeFi/Flux2-Klein attention_head_dim across all scales.


class DualTimeEmbed(nn.Module):
    """Two MLP timestep embedders whose outputs concatenate to the H-dim vec."""

    def __init__(self, sin_dim: int, half_hidden: int, *, dtype, device, operations):
        super().__init__()
        self.sin_dim = sin_dim
        # SeFi's embedders are bias-free (linear_1/linear_2 weight-only), matching
        # Flux2's ops_bias=False.
        self.semantic_embedder = MLPEmbedder(
            in_dim=sin_dim, hidden_dim=half_hidden, bias=False, dtype=dtype, device=device, operations=operations
        )
        self.texture_embedder = MLPEmbedder(
            in_dim=sin_dim, hidden_dim=half_hidden, bias=False, dtype=dtype, device=device, operations=operations
        )

    def forward(self, t_sem: Tensor, t_tex: Tensor, out_dtype) -> Tensor:
        sem = self.semantic_embedder(
            timestep_embedding(t_sem * TIME_INPUT_SCALE, self.sin_dim).to(out_dtype)
        )
        tex = self.texture_embedder(
            timestep_embedding(t_tex * TIME_INPUT_SCALE, self.sin_dim).to(out_dtype)
        )
        if DUAL_TIME_ORDER_SEM_FIRST:
            return torch.cat([sem, tex], dim=-1)
        return torch.cat([tex, sem], dim=-1)


def normalize_sefi_keys(sd: dict) -> dict:
    """Return a state dict whose keys start at `backbone.` / `dual_time_embed.`.

    Handles wrapper prefixes (e.g. `model.`, `model.diffusion_model.`) and the
    case where the backbone keys were saved without the `backbone.` segment.
    """
    # Find the x_embedder anchor (image patch embedder), ignoring context_embedder.
    anchor = None
    for k in sd:
        if k.endswith("x_embedder.weight") and "context" not in k:
            anchor = k
            break
    if anchor is None:
        sample = ", ".join(list(sd)[:25])
        raise KeyError(
            "Could not find an 'x_embedder.weight' key — this file does not look "
            f"like a SeFi transformer. First keys: {sample}"
        )

    if "backbone." in anchor:
        prefix = anchor[: anchor.index("backbone.")]
        if not prefix:
            return sd
        return {k[len(prefix):]: v for k, v in sd.items() if k.startswith(prefix)}

    # No `backbone.` segment: strip any prefix before x_embedder and re-add
    # `backbone.` to backbone-side keys; keep dual_time_embed.* as-is.
    prefix = anchor[: anchor.index("x_embedder.weight")]
    out = {}
    for k, v in sd.items():
        kk = k[len(prefix):] if prefix and k.startswith(prefix) else k
        if kk.startswith("dual_time_embed."):
            out[kk] = v
        else:
            out[f"backbone.{kk}"] = v
    return out


def infer_config_from_state(sd: dict) -> dict:
    """Derive the Flux2/SeFi structural config from the converted state dict."""

    def shape(key: str):
        if key not in sd:
            sample = ", ".join(list(sd)[:25])
            raise KeyError(
                f"SeFi transformer state dict is missing '{key}'. "
                f"Present keys (first 25): {sample}"
            )
        return tuple(sd[key].shape)

    hidden = shape("backbone.x_embedder.weight")[0]
    packed_in = shape("backbone.x_embedder.weight")[1]
    packed_out = shape("backbone.proj_out.weight")[0]
    context_in = shape("backbone.context_embedder.weight")[1]
    sin_dim = shape("dual_time_embed.semantic_embedder.linear_1.weight")[1]
    half_hidden = shape("dual_time_embed.semantic_embedder.linear_1.weight")[0]

    def count(prefix: str) -> int:
        idxs = set()
        for k in sd:
            if k.startswith(prefix):
                rest = k[len(prefix):]
                idxs.add(int(rest.split(".", 1)[0]))
        return (max(idxs) + 1) if idxs else 0

    depth = count("backbone.transformer_blocks.")
    depth_single = count("backbone.single_transformer_blocks.")

    if half_hidden * 2 != hidden:
        raise ValueError(
            f"dual_time_embed half-hidden {half_hidden} * 2 != hidden {hidden}; "
            "unexpected SeFi layout."
        )

    return {
        "hidden_size": hidden,
        "packed_in_channels": packed_in,    # already 2x2-packed (e.g. 144)
        "packed_out_channels": packed_out,
        "context_in_dim": context_in,
        "sin_dim": sin_dim,
        "half_hidden": half_hidden,
        "depth": depth,
        "depth_single_blocks": depth_single,
        "num_heads": hidden // HEAD_DIM,
    }


class SeFiTransformer(nn.Module):
    """SeFi DiT: comfy Flux2 backbone + dual-time modulation, native (no diffusers)."""

    def __init__(self, cfg: dict, *, dtype=torch.bfloat16, device=None, operations=None):
        super().__init__()
        operations = operations or comfy.ops.disable_weight_init
        self.cfg = cfg
        self.dtype = dtype

        # Build comfy's Flux2 backbone. patch_size=1 because SeFi packs latents
        # (2x2) *before* the transformer, so img_in receives packed tokens.
        flux_kwargs = dict(
            in_channels=cfg["packed_in_channels"],
            out_channels=cfg["packed_out_channels"],
            vec_in_dim=None,
            context_in_dim=cfg["context_in_dim"],
            hidden_size=cfg["hidden_size"],
            mlp_ratio=3.0,
            num_heads=cfg["num_heads"],
            depth=cfg["depth"],
            depth_single_blocks=cfg["depth_single_blocks"],
            axes_dim=[32, 32, 32, 32],
            theta=2000,
            patch_size=1,
            qkv_bias=False,
            guidance_embed=False,
            txt_ids_dims=[3],
            global_modulation=True,
            mlp_silu_act=True,
            ops_bias=False,
        )
        self.backbone = Flux(
            image_model="flux2",
            final_layer=True,
            dtype=dtype,
            device=device,
            operations=operations,
            **flux_kwargs,
        )
        # SeFi has no single `time_in`; replace it so stray references no-op.
        self.backbone.time_in = nn.Identity()

        self.dual_time_embed = DualTimeEmbed(
            sin_dim=cfg["sin_dim"],
            half_hidden=cfg["half_hidden"],
            dtype=dtype,
            device=device,
            operations=operations,
        )

    # ---- weight loading ---------------------------------------------------
    def load_sefi_state_dict(self, sd: dict) -> tuple[list, list]:
        """Map converted SeFi keys -> this module's names and load them."""
        # comfy maps comfy_name -> diffusers_name; invert it for backbone.* keys.
        key_map = comfy.utils.flux_to_diffusers(
            {
                "depth": self.cfg["depth"],
                "depth_single_blocks": self.cfg["depth_single_blocks"],
                "hidden_size": self.cfg["hidden_size"],
            },
            output_prefix="backbone.",
        )
        # key_map: { diffusers_key: comfy_key | (comfy_key, slice, fn) }
        diff_to_comfy: dict[str, object] = {}
        for diff_key, comfy_val in key_map.items():
            diff_to_comfy[f"backbone.{diff_key}"] = comfy_val

        target = self.state_dict()
        new_sd: dict[str, Tensor] = {}
        # Accumulate fused tensors (qkv / qkv_mlp) that several source keys write into.
        fused: dict[str, Tensor] = {}

        # SeFi-specific names that comfy's per-block map doesn't cover:
        #  * global modulation layers use `.linear.` (diffusers) vs `.lin.` (comfy)
        #  * MLP timestep embedders use linear_1/linear_2 vs in_layer/out_layer
        explicit = {
            "backbone.x_embedder.weight": "backbone.img_in.weight",
            "backbone.x_embedder.bias": "backbone.img_in.bias",
            "backbone.context_embedder.weight": "backbone.txt_in.weight",
            "backbone.context_embedder.bias": "backbone.txt_in.bias",
            "backbone.double_stream_modulation_img.linear.weight": "backbone.double_stream_modulation_img.lin.weight",
            "backbone.double_stream_modulation_txt.linear.weight": "backbone.double_stream_modulation_txt.lin.weight",
            "backbone.single_stream_modulation.linear.weight": "backbone.single_stream_modulation.lin.weight",
        }

        for src_key, tensor in sd.items():
            if src_key.startswith("dual_time_embed."):
                tgt = src_key.replace(".linear_1.", ".in_layer.").replace(".linear_2.", ".out_layer.")
                new_sd[tgt] = tensor
                continue
            if src_key in explicit:
                new_sd[explicit[src_key]] = tensor
                continue
            mapped = diff_to_comfy.get(src_key)
            if mapped is None:
                # Unmapped (e.g. already-comfy names or extras) -> try as-is.
                if src_key in target:
                    new_sd[src_key] = tensor
                continue
            if isinstance(mapped, tuple):
                comfy_key, sl = mapped[0], mapped[1]
                fn = mapped[2] if len(mapped) > 2 else None  # e.g. swap_scale_shift
                t = fn(tensor) if fn is not None else tensor
                if sl is None:
                    new_sd[comfy_key] = t
                else:
                    if comfy_key not in fused:
                        fused[comfy_key] = torch.zeros_like(target[comfy_key])
                    dim, start, length = sl
                    idx = [slice(None)] * fused[comfy_key].ndim
                    idx[dim] = slice(start, start + length)
                    fused[comfy_key][tuple(idx)] = t
            else:
                new_sd[mapped] = tensor

        new_sd.update(fused)
        missing, unexpected = self.load_state_dict(new_sd, strict=False)
        return missing, unexpected

    # ---- forward ----------------------------------------------------------
    def forward(
        self,
        x: Tensor,            # (B, total_channels=144, h, w) unpacked latents
        context: Tensor,      # (B, L_txt, context_in=7680) text features
        t_sem: Tensor,        # (B,) in [0,1]
        t_tex: Tensor,        # (B,) in [0,1]
        transformer_options: dict | None = None,
    ) -> Tensor:
        """Returns velocity of shape (B, total_channels, h, w).

        Reuses comfy's Flux2 patchify/unpatchify + RoPE id construction
        (self.backbone.process_img / txt_ids) so the token geometry is identical
        to native Flux2; only the modulation `vec` differs (dual-time).
        """
        from einops import rearrange

        b = self.backbone
        opts = transformer_options or {}
        bs, c, h_orig, w_orig = x.shape
        patch_size = b.patch_size
        h_len = (h_orig + (patch_size // 2)) // patch_size
        w_len = (w_orig + (patch_size // 2)) // patch_size

        img, img_ids = b.process_img(x, transformer_options=opts)
        img_tokens = img.shape[1]

        txt_ids = torch.zeros((bs, context.shape[1], len(b.params.axes_dim)), device=x.device, dtype=torch.float32)
        for i in b.params.txt_ids_dims:
            txt_ids[:, :, i] = torch.linspace(0, context.shape[1] - 1, steps=context.shape[1], device=x.device, dtype=torch.float32)

        img = b.img_in(img)
        vec_orig = self.dual_time_embed(t_sem, t_tex, img.dtype)

        txt = context
        if b.txt_norm is not None:
            txt = b.txt_norm(txt)
        txt = b.txt_in(txt)

        pe = b.pe_embedder(torch.cat((txt_ids, img_ids), dim=1))

        # Flux2 global modulation: precompute the shared (img, txt) modulations.
        vec_blocks = (
            b.double_stream_modulation_img(vec_orig),
            b.double_stream_modulation_txt(vec_orig),
        )
        for block in b.double_blocks:
            img, txt = block(img=img, txt=txt, vec=vec_blocks, pe=pe, transformer_options=opts)

        if img.dtype == torch.float16:
            img = torch.nan_to_num(img, nan=0.0, posinf=65504, neginf=-65504)

        img = torch.cat((txt, img), 1)
        vec_single, _ = b.single_stream_modulation(vec_orig)
        for block in b.single_blocks:
            img = block(img, vec=vec_single, pe=pe, transformer_options=opts)

        # MPS bf16/fp16 can produce NaN/inf in attention; keep them from
        # propagating through the rest of the denoising loop.
        if img.dtype in (torch.float16, torch.bfloat16):
            img = torch.nan_to_num(img, nan=0.0, posinf=65504.0, neginf=-65504.0)

        img = img[:, txt.shape[1]:, ...]
        out = b.final_layer(img, vec_orig)  # (B, L, patch^2 * out_channels)
        out = out[:, :img_tokens]
        return rearrange(
            out, "b (h w) (c ph pw) -> b c (h ph) (w pw)",
            h=h_len, w=w_len, ph=patch_size, pw=patch_size,
        )[:, :, :h_orig, :w_orig]
