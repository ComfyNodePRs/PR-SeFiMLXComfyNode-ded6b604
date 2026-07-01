"""SeFi-Image DiT (Flux2 backbone + semantic-first dual-time), ported to Apple MLX.

This is a *faithful* re-implementation of the exact backbone the native node uses:
``comfy.ldm.flux.model.Flux`` built with the SeFi/Flux2 flags

    global_modulation=True, mlp_silu_act=True, qkv_bias=False, ops_bias=False,
    mlp_ratio=3.0, axes_dim=[32,32,32,32], theta=2000, patch_size=1

plus SeFi's ``dual_time_embed`` (a semantic + a texture MLP timestep embedder
whose outputs concatenate into the H-dim modulation vector ``vec``).

Parameter-name compatibility is the design goal: the flattened MLX parameter
keys are *identical* to the PyTorch ``SeFiTransformer.state_dict()`` keys
produced by the sibling ``ComfyUI-SeFi-Image/sefi_model.py`` (comfy names, with
the q/k/v already fused into ``*.qkv.weight`` / ``*.linear1.weight``). So the
converter is essentially: torch tensor -> mlx array (-> quantize) under the same
name, and ``load_weights(..., strict=True)`` lines up.

Important facts that drive the port (all verified against comfy source):
  * EVERY Linear is bias-free. The global modulations are built ``bias=False``;
    img/txt_in, proj, mlp, linear1/2, final_layer.linear and adaLN are all
    ``ops_bias=False``. So there are no ``.bias`` params anywhere.
  * img/txt norms + pre_norm + norm_final are ``LayerNorm(elementwise_affine
    =False)`` -> NO learnable params (computed, not stored).
  * q/k norms are RMSNorm over head_dim (=128). comfy's RMSNorm stores ``weight``
    and computes ``rms_norm`` with that weight directly (NOT weight+1).
  * Double/single blocks carry NO per-block modulation (global_modulation=True);
    the shift/scale/gate come from the three shared Modulation layers, applied
    exactly as comfy's forward_orig does.

MLX is lazy: building a module allocates nothing until weights load + mx.eval.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import mlx.core as mx
import mlx.nn as nn

HEAD_DIM = 128


# ---------------------------------------------------------------------------
# Config (inferred from the checkpoint by the converter; see convert.py)
# ---------------------------------------------------------------------------
@dataclass
class SeFiConfigMLX:
    hidden_size: int            # e.g. 5B -> 3072
    packed_in_channels: int     # latent channels in  (semantic+texture, e.g. 144)
    packed_out_channels: int    # velocity channels out (e.g. 144)
    context_in_dim: int         # text feature dim (Qwen3-VL-4B x3 layers = 7680)
    sin_dim: int                # dual-time sinusoid dim (256)
    half_hidden: int            # hidden_size // 2 (each dual-time embedder width)
    depth: int                  # number of double-stream blocks
    depth_single_blocks: int    # number of single-stream blocks
    num_heads: int              # hidden_size // 128
    semantic_channels: int = 16 # model.semantic_channels from sefi_config.yaml
    mlp_ratio: float = 3.0
    theta: float = 2000.0
    axes_dim: tuple = (32, 32, 32, 32)
    txt_ids_dims: tuple = (3,)


# ---------------------------------------------------------------------------
# Functional helpers (mirror comfy.ldm.flux.math / layers)
# ---------------------------------------------------------------------------
def _silu(x: mx.array) -> mx.array:
    return x * mx.sigmoid(x)


def sanitize(x: mx.array) -> mx.array:
    """Replace NaN/Inf with 0 (the reference has explicit nan_to_num guards in
    bf16 attention; MLX SDPA propagates non-finite padded-key contributions)."""
    bad = mx.isnan(x) | mx.isinf(x)
    return mx.where(bad, mx.zeros_like(x), x)


def rope(pos: mx.array, dim: int, theta: float) -> mx.array:
    """comfy.ldm.flux.math.rope, in MLX. Returns (..., dim/2, 2, 2) float32.

    scale = linspace(0,(dim-2)/dim, dim/2); omega = 1/theta**scale;
    out = pos (x) omega; table = [[cos,-sin],[sin,cos]].
    """
    pos = pos.astype(mx.float32)
    half = dim // 2
    scale = mx.arange(0, dim, 2, dtype=mx.float32) / dim          # == linspace(0,(dim-2)/dim,half)
    omega = 1.0 / (theta ** scale)                                # (half,)
    out = pos[..., None] * omega                                  # (..., half)
    # Reduce angle to [-π, π] before cos/sin: MLX/Metal fp32 cos/sin lose
    # accuracy on large arguments (high token positions × freq-1.0 component),
    # which drifts high-position tokens. Reduction is exact for rope.
    out = out - mx.round(out / (2.0 * math.pi)) * (2.0 * math.pi)
    cos, sin = mx.cos(out), mx.sin(out)
    rot = mx.stack([cos, -sin, sin, cos], axis=-1)               # (..., half, 4)
    return rot.reshape(rot.shape[:-1] + (2, 2)).astype(mx.float32)


def embed_nd(ids: mx.array, axes_dim, theta: float) -> mx.array:
    """comfy EmbedND: per-axis rope, concatenated over the (dim/2) axis.

    ids: (B, L, n_axes) -> freqs (B, L, sum(d_i/2), 2, 2)."""
    parts = [rope(ids[..., i], d, theta) for i, d in enumerate(axes_dim)]
    return mx.concatenate(parts, axis=-3)


def apply_rope(xq: mx.array, xk: mx.array, freqs: mx.array):
    """comfy apply_rope. xq/xk: (B,H,L,D). freqs: (B,L,D/2,2,2) -> broadcast heads."""
    in_dtype = xq.dtype
    xqf, xkf = xq.astype(mx.float32), xk.astype(mx.float32)
    *lq, D = xqf.shape
    xq_ = xqf.reshape(*lq, D // 2, 1, 2)
    *lk, Dk = xkf.shape
    xk_ = xkf.reshape(*lk, Dk // 2, 1, 2)
    f = freqs[:, None, :, :, :]                                  # (B,1,L,D/2,2,2)
    xq_out = (f[..., 0] * xq_[..., 0] + f[..., 1] * xq_[..., 1]).reshape(*lq, D)
    xk_out = (f[..., 0] * xk_[..., 0] + f[..., 1] * xk_[..., 1]).reshape(*lk, Dk)
    return xq_out.astype(in_dtype), xk_out.astype(in_dtype)


def timestep_embedding(t: mx.array, dim: int, max_period: float = 10000.0,
                       time_factor: float = 1000.0) -> mx.array:
    """comfy.ldm.flux.layers.timestep_embedding. t:(B,) -> (B, dim).

    Note SeFi feeds t already in [0,1] (timestep/1000) and the native
    DualTimeEmbed uses TIME_INPUT_SCALE=1.0, so here ``t`` is the [0,1] value and
    the internal time_factor=1000 restores the [0,1000] sinusoid argument."""
    t = time_factor * t.astype(mx.float32)
    half = dim // 2
    freqs = mx.exp(-math.log(max_period) * mx.arange(0, half, dtype=mx.float32) / half)
    args = t[:, None] * freqs[None]
    emb = mx.concatenate([mx.cos(args), mx.sin(args)], axis=-1)
    if dim % 2:
        emb = mx.concatenate([emb, mx.zeros_like(emb[:, :1])], axis=-1)
    return emb


def _heads(x: mx.array, heads: int) -> mx.array:
    """(B, L, H*D) -> (B, H, L, D)."""
    B, L, HD = x.shape
    D = HD // heads
    return x.reshape(B, L, heads, D).transpose(0, 2, 1, 3)


def _merge(x: mx.array) -> mx.array:
    """(B, H, L, D) -> (B, L, H*D)."""
    B, H, L, D = x.shape
    return x.transpose(0, 2, 1, 3).reshape(B, L, H * D)


# ---------------------------------------------------------------------------
# Norm / modulation primitives
# ---------------------------------------------------------------------------
class LayerNormNoAffine(nn.Module):
    """LayerNorm(elementwise_affine=False, eps=1e-6) computed in float32."""

    def __init__(self, eps: float = 1e-6):
        super().__init__()
        self.eps = eps

    def __call__(self, x: mx.array) -> mx.array:
        dtype = x.dtype
        xf = x.astype(mx.float32)
        mu = mx.mean(xf, axis=-1, keepdims=True)
        var = mx.var(xf, axis=-1, keepdims=True)
        return ((xf - mu) * mx.rsqrt(var + self.eps)).astype(dtype)


class RMSNormW(nn.Module):
    """comfy operations.RMSNorm: stores ``weight`` (NOT weight+1), computes in fp32."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = mx.ones((dim,), dtype=mx.float32)
        self.eps = eps

    def __call__(self, x: mx.array) -> mx.array:
        dtype = x.dtype
        out = mx.fast.rms_norm(x.astype(mx.float32), self.weight.astype(mx.float32), self.eps)
        return out.astype(dtype)


@dataclass
class ModOut:
    shift: mx.array
    scale: mx.array
    gate: mx.array


class Modulation(nn.Module):
    """comfy Modulation (bias=False). out = lin(silu(vec)).chunk(mult).

    double=True -> returns (ModOut, ModOut); double=False -> (ModOut, None)."""

    def __init__(self, dim: int, double: bool):
        super().__init__()
        self.is_double = double
        self.multiplier = 6 if double else 3
        self.lin = nn.Linear(dim, self.multiplier * dim, bias=False)

    def __call__(self, vec: mx.array):
        if vec.ndim == 2:
            vec = vec[:, None, :]
        out = self.lin(_silu(vec))
        parts = mx.split(out, self.multiplier, axis=-1)
        a = ModOut(parts[0], parts[1], parts[2])
        b = ModOut(parts[3], parts[4], parts[5]) if self.is_double else None
        return a, b


def _apply_mod(x: mx.array, scale: mx.array, shift: mx.array) -> mx.array:
    return x * scale + shift


# ---------------------------------------------------------------------------
# Attention (shared by double + single blocks)
# ---------------------------------------------------------------------------
class QKNorm(nn.Module):
    def __init__(self, head_dim: int):
        super().__init__()
        self.query_norm = RMSNormW(head_dim)
        self.key_norm = RMSNormW(head_dim)


class SelfAttention(nn.Module):
    """Fused qkv + proj (comfy SelfAttention), bias-free."""

    def __init__(self, dim: int, num_heads: int):
        super().__init__()
        self.num_heads = num_heads
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.norm = QKNorm(dim // num_heads)
        self.proj = nn.Linear(dim, dim, bias=False)


class MLPSilu(nn.Module):
    """build_mlp(mlp_silu_act=True): Linear -> SiLUActivation(chunk2: silu*) -> Linear.

    torch nn.Sequential stores these at indices .0 and .2 (index .1 is the
    parameter-free SiLUActivation). We use named ``fc1``/``fc2`` and let the
    converter remap ``.0`` -> ``.fc1`` and ``.2`` -> ``.fc2`` (see convert.py),
    avoiding a ``None`` placeholder in a module list."""

    def __init__(self, hidden: int, mlp_hidden: int):
        super().__init__()
        self.fc1 = nn.Linear(hidden, mlp_hidden * 2, bias=False)
        self.fc2 = nn.Linear(mlp_hidden, hidden, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        a, b = mx.split(self.fc1(x), 2, axis=-1)
        return self.fc2(_silu(a) * b)


# ---------------------------------------------------------------------------
# Blocks
# ---------------------------------------------------------------------------
class DoubleStreamBlock(nn.Module):
    """comfy DoubleStreamBlock with modulation=False (global). No per-block mod."""

    def __init__(self, hidden: int, num_heads: int, mlp_ratio: float):
        super().__init__()
        self.num_heads = num_heads
        mlp_hidden = int(hidden * mlp_ratio)
        self.img_norm1 = LayerNormNoAffine()
        self.img_attn = SelfAttention(hidden, num_heads)
        self.img_norm2 = LayerNormNoAffine()
        self.img_mlp = MLPSilu(hidden, mlp_hidden)
        self.txt_norm1 = LayerNormNoAffine()
        self.txt_attn = SelfAttention(hidden, num_heads)
        self.txt_norm2 = LayerNormNoAffine()
        self.txt_mlp = MLPSilu(hidden, mlp_hidden)
        self.scale = (hidden // num_heads) ** -0.5

    def __call__(self, img, txt, img_mod1, img_mod2, txt_mod1, txt_mod2, freqs):
        H = self.num_heads
        # img attention prep
        im = _apply_mod(self.img_norm1(img), 1 + img_mod1.scale, img_mod1.shift)
        iq, ik, iv = mx.split(self.img_attn.qkv(im), 3, axis=-1)
        iq, ik, iv = _heads(iq, H), _heads(ik, H), _heads(iv, H)
        iq, ik = self.img_attn.norm.query_norm(iq), self.img_attn.norm.key_norm(ik)
        # txt attention prep
        tm = _apply_mod(self.txt_norm1(txt), 1 + txt_mod1.scale, txt_mod1.shift)
        tq, tk, tv = mx.split(self.txt_attn.qkv(tm), 3, axis=-1)
        tq, tk, tv = _heads(tq, H), _heads(tk, H), _heads(tv, H)
        tq, tk = self.txt_attn.norm.query_norm(tq), self.txt_attn.norm.key_norm(tk)
        # joint attention: txt first, then img
        q = mx.concatenate([tq, iq], axis=2)
        k = mx.concatenate([tk, ik], axis=2)
        v = mx.concatenate([tv, iv], axis=2)
        q, k = apply_rope(q, k, freqs)
        attn = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale)
        attn = _merge(attn)                                       # (B, L, hidden)
        L_txt = txt.shape[1]
        txt_attn, img_attn = attn[:, :L_txt], attn[:, L_txt:]
        # img residuals
        img = img + img_mod1.gate * self.img_attn.proj(img_attn)
        img = img + img_mod2.gate * self.img_mlp(
            _apply_mod(self.img_norm2(img), 1 + img_mod2.scale, img_mod2.shift))
        # txt residuals
        txt = txt + txt_mod1.gate * self.txt_attn.proj(txt_attn)
        txt = txt + txt_mod2.gate * self.txt_mlp(
            _apply_mod(self.txt_norm2(txt), 1 + txt_mod2.scale, txt_mod2.shift))
        return img, txt


class SingleStreamBlock(nn.Module):
    """comfy SingleStreamBlock, modulation=False, mlp_silu_act=True, bias-free."""

    def __init__(self, hidden: int, num_heads: int, mlp_ratio: float):
        super().__init__()
        self.num_heads = num_heads
        self.hidden = hidden
        self.mlp_hidden = int(hidden * mlp_ratio)
        self.mlp_hidden_first = int(hidden * mlp_ratio * 2)       # mlp_silu_act
        self.linear1 = nn.Linear(hidden, hidden * 3 + self.mlp_hidden_first, bias=False)
        self.linear2 = nn.Linear(hidden + self.mlp_hidden, hidden, bias=False)
        self.norm = QKNorm(hidden // num_heads)
        self.pre_norm = LayerNormNoAffine()
        self.scale = (hidden // num_heads) ** -0.5

    def __call__(self, x, mod: ModOut, freqs):
        H = self.num_heads
        h = self.linear1(_apply_mod(self.pre_norm(x), 1 + mod.scale, mod.shift))
        qkv, mlp = mx.split(h, [3 * self.hidden], axis=-1)
        q, k, v = mx.split(qkv, 3, axis=-1)
        q, k, v = _heads(q, H), _heads(k, H), _heads(v, H)
        q, k = self.norm.query_norm(q), self.norm.key_norm(k)
        q, k = apply_rope(q, k, freqs)
        attn = _merge(mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale))
        a, b = mx.split(mlp, 2, axis=-1)                          # SiLUActivation
        mlp = _silu(a) * b
        out = self.linear2(mx.concatenate([attn, mlp], axis=-1))
        return x + mod.gate * out


class LastLayer(nn.Module):
    """comfy LastLayer (bias-free). adaLN = Sequential(SiLU[.0], Linear[.1])."""

    def __init__(self, hidden: int, out_channels: int):
        super().__init__()
        self.norm_final = LayerNormNoAffine()
        self.linear = nn.Linear(hidden, out_channels, bias=False)   # patch_size=1
        # torch: Sequential(SiLU[.0], Linear[.1]); converter remaps
        # adaLN_modulation.1 -> adaLN (parameter-free SiLU at index .0 dropped).
        self.adaLN = nn.Linear(hidden, 2 * hidden, bias=False)

    def __call__(self, x: mx.array, vec: mx.array) -> mx.array:
        if vec.ndim == 2:
            vec = vec[:, None, :]
        mod = self.adaLN(_silu(vec))
        shift, scale = mx.split(mod, 2, axis=-1)
        x = _apply_mod(self.norm_final(x), 1 + scale, shift)
        return self.linear(x)


# ---------------------------------------------------------------------------
# Dual-time embedder (SeFi-specific)
# ---------------------------------------------------------------------------
class MLPEmbedder(nn.Module):
    """comfy MLPEmbedder (bias=False): out_layer(silu(in_layer(x)))."""

    def __init__(self, in_dim: int, hidden: int):
        super().__init__()
        self.in_layer = nn.Linear(in_dim, hidden, bias=False)
        self.out_layer = nn.Linear(hidden, hidden, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.out_layer(_silu(self.in_layer(x)))


class DualTimeEmbed(nn.Module):
    """Two MLP timestep embedders -> concat([sem, tex]) = H-dim vec (sem first)."""

    def __init__(self, sin_dim: int, half_hidden: int):
        super().__init__()
        self.sin_dim = sin_dim
        self.semantic_embedder = MLPEmbedder(sin_dim, half_hidden)
        self.texture_embedder = MLPEmbedder(sin_dim, half_hidden)

    def __call__(self, t_sem: mx.array, t_tex: mx.array, out_dtype) -> mx.array:
        sem = self.semantic_embedder(timestep_embedding(t_sem, self.sin_dim).astype(out_dtype))
        tex = self.texture_embedder(timestep_embedding(t_tex, self.sin_dim).astype(out_dtype))
        return mx.concatenate([sem, tex], axis=-1)               # DUAL_TIME_ORDER_SEM_FIRST


# ---------------------------------------------------------------------------
# Backbone container (matches torch attribute tree -> identical flat keys)
# ---------------------------------------------------------------------------
class Backbone(nn.Module):
    def __init__(self, cfg: SeFiConfigMLX):
        super().__init__()
        h = cfg.hidden_size
        self.img_in = nn.Linear(cfg.packed_in_channels, h, bias=False)
        self.txt_in = nn.Linear(cfg.context_in_dim, h, bias=False)
        self.double_blocks = [DoubleStreamBlock(h, cfg.num_heads, cfg.mlp_ratio)
                              for _ in range(cfg.depth)]
        self.single_blocks = [SingleStreamBlock(h, cfg.num_heads, cfg.mlp_ratio)
                              for _ in range(cfg.depth_single_blocks)]
        self.final_layer = LastLayer(h, cfg.packed_out_channels)
        self.double_stream_modulation_img = Modulation(h, double=True)
        self.double_stream_modulation_txt = Modulation(h, double=True)
        self.single_stream_modulation = Modulation(h, double=False)


class SeFiDiTMLX(nn.Module):
    """Full SeFi DiT. Flat param keys match SeFiTransformer.state_dict() exactly:

        backbone.img_in.weight, backbone.txt_in.weight,
        backbone.double_blocks.{i}.img_attn.qkv.weight, ...,
        backbone.double_blocks.{i}.img_mlp.layers.0.weight (== torch img_mlp.0),
        backbone.single_blocks.{i}.linear1.weight, ...,
        backbone.final_layer.linear.weight,
        backbone.final_layer.adaLN_modulation.layers.1.weight (== torch .1),
        backbone.{double,single}_stream_modulation*.lin.weight,
        dual_time_embed.{semantic,texture}_embedder.{in,out}_layer.weight

    NOTE the small key-name differences from torch nn.Sequential indices
    (``img_mlp.0`` <-> ``img_mlp.layers.0``; ``adaLN_modulation.1`` <->
    ``adaLN_modulation.layers.1``) are normalized by convert.py's key remap.
    """

    def __init__(self, cfg: SeFiConfigMLX):
        super().__init__()
        self.cfg = cfg
        self.backbone = Backbone(cfg)
        self.dual_time_embed = DualTimeEmbed(cfg.sin_dim, cfg.half_hidden)

    # ---- positional ids (mirror comfy process_img + txt_ids) --------------
    def _ids(self, h_len: int, w_len: int, l_txt: int) -> mx.array:
        """Build (1, l_txt + h*w, n_axes). img: axis1=row, axis2=col; txt: the
        ``txt_ids_dims`` axis (default 3) = 0..l_txt-1. All other axes zero.

        Constructed with stack/concatenate (no in-place item assignment) so it
        does not depend on MLX array mutability."""
        n = len(self.cfg.axes_dim)
        hw = h_len * w_len
        zeros_hw = mx.zeros((hw,), dtype=mx.float32)
        rows = mx.broadcast_to(mx.arange(0, h_len, dtype=mx.float32)[:, None],
                               (h_len, w_len)).reshape(hw)
        cols = mx.broadcast_to(mx.arange(0, w_len, dtype=mx.float32)[None, :],
                               (h_len, w_len)).reshape(hw)
        img_cols = []
        for ax in range(n):
            img_cols.append(rows if ax == 1 else cols if ax == 2 else zeros_hw)
        img_ids = mx.stack(img_cols, axis=-1)                    # (hw, n)

        zeros_l = mx.zeros((l_txt,), dtype=mx.float32)
        lin = mx.arange(0, l_txt, dtype=mx.float32)
        txt_set = set(self.cfg.txt_ids_dims)
        txt_ids = mx.stack([lin if ax in txt_set else zeros_l for ax in range(n)],
                           axis=-1)                              # (l_txt, n)

        ids = mx.concatenate([txt_ids, img_ids], axis=0)        # (l_txt+hw, n)
        return ids[None]                                        # (1, L, n)

    def __call__(self, x: mx.array, context: mx.array,
                 t_sem: mx.array, t_tex: mx.array) -> mx.array:
        """x: (B, C, h, w) latent (semantic|texture).  context: (B, L, ctx).

        Returns velocity (B, C, h, w). patch_size=1 so tokens == pixels."""
        cfg = self.cfg
        b = self.backbone
        B, C, h, w = x.shape
        # patchify (patch_size=1): (B,C,h,w) -> (B, h*w, C)
        img = x.reshape(B, C, h * w).transpose(0, 2, 1)
        img_tokens = img.shape[1]
        img = b.img_in(img)

        txt = b.txt_in(context)
        l_txt = txt.shape[1]

        ids = mx.broadcast_to(self._ids(h, w, l_txt), (B, l_txt + h * w, len(cfg.axes_dim)))
        freqs = embed_nd(ids, cfg.axes_dim, cfg.theta)           # (B, L, sum/2, 2, 2)

        vec = self.dual_time_embed(t_sem, t_tex, img.dtype)      # (B, hidden)

        img_mod1, img_mod2 = b.double_stream_modulation_img(vec)
        txt_mod1, txt_mod2 = b.double_stream_modulation_txt(vec)
        for blk in b.double_blocks:
            img, txt = blk(img, txt, img_mod1, img_mod2, txt_mod1, txt_mod2, freqs)

        img = mx.concatenate([txt, img], axis=1)
        smod, _ = b.single_stream_modulation(vec)
        for blk in b.single_blocks:
            img = blk(img, smod, freqs)
        img = img[:, l_txt:]
        # Single sanitize after the stack (not per block — that was a needless
        # full-tensor NaN scan every layer); the sampler also sanitizes velocity.
        img = sanitize(img)

        out = b.final_layer(img, vec)                            # (B, HW, C_out)
        out = out[:, :img_tokens]
        C_out = out.shape[-1]
        return out.transpose(0, 2, 1).reshape(B, C_out, h, w)
