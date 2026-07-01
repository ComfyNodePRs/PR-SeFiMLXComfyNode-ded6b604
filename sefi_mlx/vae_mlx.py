"""SeFi texture VAE *decoder* in MLX — a diffusers AutoencoderKL decoder.

The SeFi texture VAE is a standard 2-D `AutoencoderKL` (GroupNorm + SiLU,
`down_blocks`/`up_blocks`/`mid_block`, single-head spatial attention), with a
**32-channel** latent and /8 spatial compression (3 upsamplers). The transformer
works in the **2×2-packed** latent (32×4 = 128 channels @ H/16), so decoding is:

    packed texture (B,128,h,w)  -- optional bn denorm -->
    2×2 unshuffle  -> (B,32,2h,2w)  -> post_quant_conv -> decoder -> RGB

Everything runs channels-last (NHWC) like the other MLX nodes. We only port the
decoder + post_quant_conv (encode is never needed for txt2img).

Parity target: comfy's torch `VAE.decode` on the same packed latent (which uses
the same unshuffle and does NOT apply the checkpoint's `bn`). So `bn` denorm
defaults OFF — enable it only if a parity check says the latent space needs it.
"""

from __future__ import annotations

import json
import os

import mlx.core as mx
import mlx.nn as nn

GROUPS = 32
EPS = 1e-6


def _silu(x):
    return x * mx.sigmoid(x)


def _upsample2x(x):                                   # (B,H,W,C) nearest 2×
    return mx.repeat(mx.repeat(x, 2, axis=1), 2, axis=2)


def _group_norm(x, weight, bias, groups=GROUPS, eps=EPS):
    """GroupNorm on NHWC. weight/bias: (C,)."""
    B, H, W, C = x.shape
    xf = x.astype(mx.float32).reshape(B, H, W, groups, C // groups)
    mean = mx.mean(xf, axis=(1, 2, 4), keepdims=True)
    var = mx.var(xf, axis=(1, 2, 4), keepdims=True)
    xn = (xf - mean) * mx.rsqrt(var + eps)
    xn = xn.reshape(B, H, W, C)
    return (xn * weight.astype(mx.float32) + bias.astype(mx.float32)).astype(x.dtype)


class Conv2d(nn.Module):
    """Conv2d with NHWC weight (O,KH,KW,I); torch OIHW must be permuted at load."""

    def __init__(self, cin, cout, k, pad):
        super().__init__()
        self.weight = mx.zeros((cout, k, k, cin))
        self.bias = mx.zeros((cout,))
        self.pad = pad

    def __call__(self, x):
        return mx.conv2d(x, self.weight, stride=1, padding=self.pad) + self.bias


class GroupNormW(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.weight = mx.ones((dim,))
        self.bias = mx.zeros((dim,))

    def __call__(self, x):
        return _group_norm(x, self.weight, self.bias)


class ResnetBlock(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.norm1 = GroupNormW(cin)
        self.conv1 = Conv2d(cin, cout, 3, 1)
        self.norm2 = GroupNormW(cout)
        self.conv2 = Conv2d(cout, cout, 3, 1)
        self.conv_shortcut = Conv2d(cin, cout, 1, 0) if cin != cout else None

    def __call__(self, x):
        h = self.conv1(_silu(self.norm1(x)))
        h = self.conv2(_silu(self.norm2(h)))
        s = self.conv_shortcut(x) if self.conv_shortcut is not None else x
        return s + h


class VAEAttention(nn.Module):
    """diffusers VAE mid-block attention: GroupNorm -> single-head SDPA over HW."""

    def __init__(self, dim):
        super().__init__()
        self.group_norm = GroupNormW(dim)
        self.to_q = nn.Linear(dim, dim, bias=True)
        self.to_k = nn.Linear(dim, dim, bias=True)
        self.to_v = nn.Linear(dim, dim, bias=True)
        self.to_out = [nn.Linear(dim, dim, bias=True)]      # to_out.0
        self.scale = dim ** -0.5

    def __call__(self, x):
        res = x
        B, H, W, C = x.shape
        h = self.group_norm(x).reshape(B, H * W, C)
        q, k, v = self.to_q(h), self.to_k(h), self.to_v(h)
        q, k, v = q[:, None], k[:, None], v[:, None]         # single head
        o = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale)
        o = o[:, 0].reshape(B, H, W, C)
        return res + self.to_out[0](o)


class Upsample(nn.Module):
    """diffusers Upsample2D: nearest 2× then a 3×3 conv (key '<...>.conv.*')."""

    def __init__(self, dim):
        super().__init__()
        self.conv = Conv2d(dim, dim, 3, 1)

    def __call__(self, x):
        return self.conv(_upsample2x(x))


class UpBlock(nn.Module):
    def __init__(self, cin, cout, n_res, upsample):
        super().__init__()
        self.resnets = []
        c = cin
        for _ in range(n_res):
            self.resnets.append(ResnetBlock(c, cout))
            c = cout
        self.upsamplers = [Upsample(cout)] if upsample else []

    def __call__(self, x):
        for r in self.resnets:
            x = r(x)
        for up in self.upsamplers:
            x = up(x)
        return x


class MidBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.resnets = [ResnetBlock(dim, dim), ResnetBlock(dim, dim)]
        self.attentions = [VAEAttention(dim)]

    def __call__(self, x):
        x = self.resnets[0](x)
        x = self.attentions[0](x)
        x = self.resnets[1](x)
        return x


class Decoder(nn.Module):
    """AutoencoderKL decoder. block_out_channels (low->high res) = [128,256,512,512];
    decoder iterates reversed -> [512,512,256,128], upsamplers on the first 3."""

    def __init__(self, z=32, block_out=(128, 256, 512, 512), n_res=3):
        super().__init__()
        rev = list(reversed(block_out))                      # [512,512,256,128]
        self.conv_in = Conv2d(z, rev[0], 3, 1)
        self.mid_block = MidBlock(rev[0])
        self.up_blocks = []
        cin = rev[0]
        for i, cout in enumerate(rev):
            upsample = i != len(rev) - 1                      # last block: no upsample
            self.up_blocks.append(UpBlock(cin, cout, n_res, upsample))
            cin = cout
        self.conv_norm_out = GroupNormW(rev[-1])
        self.conv_out = Conv2d(rev[-1], 3, 3, 1)

    def __call__(self, x):
        x = self.conv_in(x)
        x = self.mid_block(x)
        for up in self.up_blocks:
            x = up(x)
        return self.conv_out(_silu(self.conv_norm_out(x)))


class SeFiVAEDecoderMLX(nn.Module):
    is_mlx_vae = True

    def __init__(self, z=32, packed_channels=128, block_out=(128, 256, 512, 512),
                 n_res=3):
        super().__init__()
        self.z = z
        self.packed_channels = packed_channels
        self.post_quant_conv = Conv2d(z, z, 1, 0)
        self.decoder = Decoder(z, block_out, n_res)
        # bn (packed-channel latent normalization); applied only if denorm enabled
        self.bn_mean = mx.zeros((packed_channels,))
        self.bn_var = mx.ones((packed_channels,))
        # compute dtype for the conv stack (set by the loader from config); bf16
        # ~halves weights + activation memory vs fp32. GroupNorm is fp32 inside.
        self.compute_dtype = mx.bfloat16

    def _unpack(self, z_packed):
        """(B, C*4, h, w) packed -> (B, C, 2h, 2w) via 2×2 pixel-unshuffle.
        Mirrors einops 'b (c ph pw) h w -> b c (h ph) (w pw)' with ph=pw=2."""
        B, C4, h, w = z_packed.shape
        C = C4 // 4
        x = z_packed.reshape(B, C, 2, 2, h, w)
        x = x.transpose(0, 1, 4, 2, 5, 3)                    # B,C,h,ph,w,pw
        return x.reshape(B, C, h * 2, w * 2)

    def decode_packed(self, z_packed, bn_denorm=False, bn_eps=1e-5, compute_dtype=None):
        """z_packed: (B, packed_channels, h, w) -> image (B, H, W, 3) in [0,1].

        bn denorm runs in fp32 for accuracy; the conv stack runs in
        ``compute_dtype`` (defaults to the loaded dtype, bf16) to save memory."""
        dt = compute_dtype or self.compute_dtype
        z = z_packed.astype(mx.float32)
        if bn_denorm:
            m = self.bn_mean.reshape(1, -1, 1, 1).astype(mx.float32)
            v = self.bn_var.reshape(1, -1, 1, 1).astype(mx.float32)
            z = z * mx.sqrt(v + bn_eps) + m
        z = self._unpack(z)                                  # (B, z, 2h, 2w)
        x = z.transpose(0, 2, 3, 1).astype(dt)              # NHWC, conv dtype
        x = self.post_quant_conv(x)
        x = self.decoder(x)
        x = (x.astype(mx.float32) * 0.5 + 0.5)
        return mx.clip(x, 0.0, 1.0)                          # (B,H,W,3)


# ---------------------------------------------------------------------------
# convert / load  (diffusers AutoencoderKL keys -> this module)
# ---------------------------------------------------------------------------
def _remap_vae_key(k: str):
    """Decoder + post_quant_conv only. Returns MLX key or None to drop."""
    if k.startswith("post_quant_conv."):
        return k
    if k == "bn.running_mean":
        return "bn_mean"
    if k == "bn.running_var":
        return "bn_var"
    if not k.startswith("decoder."):
        return None
    # decoder.* keys map 1:1 onto this module's tree (lists -> numeric indices):
    #   decoder.up_blocks.2.resnets.0.conv_shortcut.weight,
    #   decoder.mid_block.attentions.0.to_out.0.weight,
    #   decoder.up_blocks.0.upsamplers.0.conv.weight, ...
    return k


_MLX_DTYPE = {"bf16": mx.bfloat16, "fp16": mx.float16, "fp32": mx.float32}


def convert_vae_to_mlx(ckpt_path, out_dir, dtype="bf16", progress=None) -> str:
    """Stream-convert the diffusers VAE decoder to <out_dir>/model.safetensors.

    Stored in ``dtype`` (bf16 default ~halves size + decode memory vs fp32)."""
    import torch
    from safetensors import safe_open

    mlx_dtype = _MLX_DTYPE.get(dtype, mx.bfloat16)
    os.makedirs(out_dir, exist_ok=True)
    out = {}
    with safe_open(ckpt_path, framework="pt") as f:
        keys = [k for k in f.keys()
                if not k.endswith(".weight_scale") and not k.endswith(".comfy_quant")]
        data = [k for k in keys if _remap_vae_key(k) is not None]
        total = len(data)
        for i, k in enumerate(data):
            nk = _remap_vae_key(k)
            t = f.get_tensor(k)
            if nk.endswith(".weight") and t.dim() == 4:       # conv OIHW -> OHWI
                v = t.permute(0, 2, 3, 1).contiguous()
            else:
                v = t.contiguous()
            # bn stats + norm gamma/beta stay fp32 for numerical stability
            keep_fp32 = nk in ("bn_mean", "bn_var") or "norm" in nk
            out[nk] = mx.array(v.to(torch.float32).numpy()).astype(
                mx.float32 if keep_fp32 else mlx_dtype)
            mx.eval(out[nk])
            if progress is not None:
                progress(i + 1, total)

    out_path = os.path.join(out_dir, "model.safetensors")
    mx.save_safetensors(out_path, out, metadata={"format": "mlx-sefi-vae", "dtype": dtype})
    with open(os.path.join(out_dir, "config.json"), "w") as fh:
        json.dump({"arch": "sefi_autoencoderkl_decoder", "z": 32,
                   "packed_channels": 128, "block_out": [128, 256, 512, 512],
                   "n_res": 3, "dtype": dtype, "num_tensors": len(out)}, fh, indent=2)
    return out_path


def _build_and_load(weights: dict):
    model = SeFiVAEDecoderMLX()
    from mlx.utils import tree_flatten
    expected = {k for k, _ in tree_flatten(model.parameters())}
    got = set(weights)
    missing, extra = expected - got, got - expected
    if extra:
        import logging
        logging.getLogger("sefi_mlx").warning("sefi_mlx VAE extra keys: %s",
                                              sorted(extra)[:8])
    model.load_weights(list(weights.items()), strict=False)
    model.eval()
    if missing:
        import logging
        logging.getLogger("sefi_mlx").warning("sefi_mlx VAE missing keys: %s",
                                              sorted(missing)[:8])
    return model


def load_vae_mlx_from_torch(ckpt_path):
    """Load directly from a diffusers VAE safetensors (needs torch, remaps live)."""
    import torch
    from safetensors import safe_open
    weights = {}
    with safe_open(ckpt_path, framework="pt") as f:
        for k in f.keys():
            if k.endswith(".weight_scale") or k.endswith(".comfy_quant"):
                continue
            nk = _remap_vae_key(k)
            if nk is None:
                continue
            t = f.get_tensor(k)
            if nk.endswith(".weight") and t.dim() == 4:
                v = t.permute(0, 2, 3, 1).contiguous()
            else:
                v = t.contiguous()
            weights[nk] = mx.array(v.to(torch.float32).numpy())
    return _build_and_load(weights)


def load_vae_mlx_converted(model_dir):
    """Load a pre-converted MLX VAE dir (no torch)."""
    weights_path = os.path.join(model_dir, "model.safetensors")
    if not os.path.exists(weights_path):
        raise FileNotFoundError(f"No model.safetensors in {model_dir}; convert the VAE first.")
    model = SeFiVAEDecoderMLX()
    dtype = "bf16"
    cfg_path = os.path.join(model_dir, "config.json")
    if os.path.exists(cfg_path):
        with open(cfg_path) as fh:
            dtype = json.load(fh).get("dtype", "bf16")
    model.compute_dtype = _MLX_DTYPE.get(dtype, mx.bfloat16)
    model.load_weights(weights_path, strict=False)
    model.eval()
    return model
