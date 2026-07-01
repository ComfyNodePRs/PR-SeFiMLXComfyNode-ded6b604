# Vendored into ComfyUI-SeFi-MLX for self-containment (MIT).
# Source: ComfyUI-Krea2-MLX/krea2_mlx/encoder_mlx.py

"""Qwen3-VL-4B text tower, ported to MLX (the K2 text conditioner).

Krea2 only uses the *language* model of Qwen3-VL (the vision tower is never run
for text-to-image). This module reimplements that language tower in mlx.nn and
reproduces `Qwen3VLConditioner.forward`: tokenize with the HF tokenizer (kept on
CPU), run the LM with all hidden states, stack the 12 selected layers into a
(B, L, 12, hidden) tensor, drop the system-prompt prefix.

Architecture (from transformers `modeling_qwen3_vl.py`, text classes):
  * RMSNorm (standard: weight * x/rms, eps).
  * Attention: q/k/v/o projections, per-head QK-norm (RMSNorm on head_dim),
    GQA, RoPE (rotate_half form), causal + key-padding mask.
  * MLP: SwiGLU (gate/up/down, silu).
  * Pre-norm decoder layer (input_layernorm -> attn -> +res; post_attention_
    layernorm -> mlp -> +res).

M-RoPE note: Qwen3-VL uses multimodal RoPE with 3 position sections, but for a
pure-text sequence all three sections share the same position id, so it reduces
to ordinary RoPE — which is what we implement.

UNKNOWN: `rope_theta` lives in the HF config (not in the checkpoint), so it is a
parameter here (default 5e6). If hidden states diverge from the torch reference,
this is the first thing to sweep — the parity node will show it immediately.
All other dims are derived from the checkpoint tensor shapes.
"""

from __future__ import annotations

from dataclasses import dataclass

import mlx.core as mx
import mlx.nn as nn


@dataclass
class QwenTextConfig:
    vocab_size: int
    hidden_size: int
    num_layers: int
    num_heads: int
    num_kv_heads: int
    head_dim: int
    intermediate_size: int
    rms_norm_eps: float = 1e-6
    rope_theta: float = 5_000_000.0
    attention_bias: bool = False


def derive_config(keys_shapes: dict, rope_theta: float = 5_000_000.0,
                  rms_norm_eps: float = 1e-6) -> QwenTextConfig:
    """Infer the text config from a {normalized_key: shape} map."""
    def shp(k):
        return keys_shapes.get(k)

    hidden = shp("embed_tokens.weight")[1]
    vocab = shp("embed_tokens.weight")[0]
    head_dim = shp("layers.0.self_attn.q_norm.weight")[0]
    q_out = shp("layers.0.self_attn.q_proj.weight")[0]
    k_out = shp("layers.0.self_attn.k_proj.weight")[0]
    inter = shp("layers.0.mlp.gate_proj.weight")[0]
    n_layers = 1 + max(int(k.split(".")[1]) for k in keys_shapes
                       if k.startswith("layers."))
    has_bias = "layers.0.self_attn.q_proj.bias" in keys_shapes
    return QwenTextConfig(
        vocab_size=vocab, hidden_size=hidden, num_layers=n_layers,
        num_heads=q_out // head_dim, num_kv_heads=k_out // head_dim,
        head_dim=head_dim, intermediate_size=inter,
        rms_norm_eps=rms_norm_eps, rope_theta=rope_theta, attention_bias=has_bias,
    )


# ---------------------------------------------------------------------------
# modules
# ---------------------------------------------------------------------------


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = mx.ones((dim,))
        self.eps = eps

    def __call__(self, x):
        return mx.fast.rms_norm(x.astype(mx.float32), self.weight.astype(mx.float32),
                                self.eps).astype(x.dtype)


def _rotate_half(x):
    d = x.shape[-1] // 2
    x1, x2 = x[..., :d], x[..., d:]
    return mx.concatenate([-x2, x1], axis=-1)


def _apply_rope(q, k, cos, sin):
    # cos/sin: (L, head_dim) -> (1,1,L,head_dim)
    cos = cos[None, None, :, :]
    sin = sin[None, None, :, :]
    q2 = (q * cos) + (_rotate_half(q) * sin)
    k2 = (k * cos) + (_rotate_half(k) * sin)
    return q2, k2


def rope_tables(L: int, head_dim: int, theta: float):
    inv_freq = 1.0 / (theta ** (mx.arange(0, head_dim, 2, dtype=mx.float32) / head_dim))
    pos = mx.arange(L, dtype=mx.float32)
    freqs = pos[:, None] * inv_freq[None, :]          # (L, head_dim/2)
    emb = mx.concatenate([freqs, freqs], axis=-1)     # (L, head_dim)
    return mx.cos(emb), mx.sin(emb)


class Attention(nn.Module):
    def __init__(self, cfg: QwenTextConfig):
        super().__init__()
        self.n_heads = cfg.num_heads
        self.n_kv = cfg.num_kv_heads
        self.head_dim = cfg.head_dim
        self.scale = cfg.head_dim ** -0.5
        b = cfg.attention_bias
        self.q_proj = nn.Linear(cfg.hidden_size, cfg.num_heads * cfg.head_dim, bias=b)
        self.k_proj = nn.Linear(cfg.hidden_size, cfg.num_kv_heads * cfg.head_dim, bias=b)
        self.v_proj = nn.Linear(cfg.hidden_size, cfg.num_kv_heads * cfg.head_dim, bias=b)
        self.o_proj = nn.Linear(cfg.num_heads * cfg.head_dim, cfg.hidden_size, bias=b)
        self.q_norm = RMSNorm(cfg.head_dim, cfg.rms_norm_eps)
        self.k_norm = RMSNorm(cfg.head_dim, cfg.rms_norm_eps)

    def __call__(self, x, cos, sin, mask):
        B, L, _ = x.shape
        q = self.q_proj(x).reshape(B, L, self.n_heads, self.head_dim)
        k = self.k_proj(x).reshape(B, L, self.n_kv, self.head_dim)
        v = self.v_proj(x).reshape(B, L, self.n_kv, self.head_dim)
        # QK-norm on the head_dim (before transpose), like the reference
        q = self.q_norm(q).transpose(0, 2, 1, 3)      # (B,H,L,D)
        k = self.k_norm(k).transpose(0, 2, 1, 3)
        v = v.transpose(0, 2, 1, 3)
        q, k = _apply_rope(q, k, cos, sin)
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=mask)
        out = out.transpose(0, 2, 1, 3).reshape(B, L, self.n_heads * self.head_dim)
        return self.o_proj(out)


class MLP(nn.Module):
    def __init__(self, cfg: QwenTextConfig):
        super().__init__()
        self.gate_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.up_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.down_proj = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)

    def __call__(self, x):
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


class DecoderLayer(nn.Module):
    def __init__(self, cfg: QwenTextConfig):
        super().__init__()
        self.self_attn = Attention(cfg)
        self.mlp = MLP(cfg)
        self.input_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)

    def __call__(self, x, cos, sin, mask):
        x = x + self.self_attn(self.input_layernorm(x), cos, sin, mask)
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x


class Qwen3VLTextModelMLX(nn.Module):
    def __init__(self, cfg: QwenTextConfig):
        super().__init__()
        self.config = cfg
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = [DecoderLayer(cfg) for _ in range(cfg.num_layers)]
        self.norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)

    def __call__(self, input_ids, attn_mask, select_layers):
        """input_ids: (B,L) int; attn_mask: (B,L) bool (True=valid).
        Returns a stacked (B, L, n_selected, hidden) array of hidden states."""
        B, L = input_ids.shape
        cfg = self.config
        x = self.embed_tokens(input_ids)
        cos, sin = rope_tables(L, cfg.head_dim, cfg.rope_theta)
        cos, sin = cos.astype(x.dtype), sin.astype(x.dtype)

        # additive causal + key-padding mask (finite negatives -> no NaN rows)
        causal = mx.tril(mx.ones((L, L), dtype=mx.float32)) > 0      # (L,L) bool, j<=i
        keep = causal[None, None, :, :] & attn_mask[:, None, None, :]
        neg = mx.array(-1e9, dtype=x.dtype)
        amask = mx.where(keep, mx.array(0.0, dtype=x.dtype), neg)    # (B,1,L,L)

        hs = [x]                       # hs[0] = embeddings
        for layer in self.layers:
            x = layer(x, cos, sin, amask)
            hs.append(x)               # hs[i] = output of layer i-1 (matches HF for i<=L-1)
        # NOTE: hs[num_layers] here is NOT final-normed, but select_layers never
        # reaches it (max selected index < num_layers), matching the reference.
        picked = [hs[i] for i in select_layers]
        return mx.stack(picked, axis=2)            # (B, L, n_sel, hidden)
