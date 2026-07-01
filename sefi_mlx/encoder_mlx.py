"""SeFi text conditioner in MLX: the Qwen3-VL-4B language tower + SeFi template.

The heavy transformer is REUSED verbatim from the sibling ComfyUI-Krea2-MLX
(`krea2_mlx.encoder_mlx.Qwen3VLTextModelMLX`), which is a faithful MLX port of
the Qwen3-VL-4B language model and is exactly the encoder SeFi uses (hidden 2560,
36 layers, head_dim 128, GQA 32/8, SwiGLU 9728). We add only the SeFi-specific
wrapper:

  * the **SeFi chat template** (bare user/assistant, no system prompt, no
    <think> block) — from ComfyUI-SeFi-Image `SeFiCLIPTextEncode.SEFI_TEMPLATE`;
  * tap hidden layers **[9, 18, 27]** and **concatenate** them on the feature
    axis -> the 7680-dim conditioning the 5B DiT's context_embedder expects
    (3 × 2560 = 7680). (Krea2 instead *stacks* 12 layers; SeFi concatenates 3.)

Verification: `sefi_mlx/parity_encoder.py` compares this against comfy's working
CLIP conditioning on the same prompt. rope_theta / max_length / the exact layer
indices are the tuning knobs if cosine similarity isn't ~1.0.
"""

from __future__ import annotations

import logging
import os
import sys

import mlx.core as mx

log = logging.getLogger("sefi_mlx")

# Templates (toggleable). REPO = the official SeFi apply_chat_template(enable_thinking
# =False) output (bare, verified via dump_official). COMFY = repo + empty <think>
# block (what comfy appends). NONE = raw prompt, no chat template.
TEMPLATE_REPO = "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n"
TEMPLATE_COMFY = TEMPLATE_REPO + "<think>\n\n</think>\n\n"
TEMPLATE_NONE = "{}"
TEMPLATES = {"repo": TEMPLATE_REPO, "comfy": TEMPLATE_COMFY, "none": TEMPLATE_NONE}
SEFI_TEMPLATE = TEMPLATE_REPO          # default (official)
# Qwen3-VL hidden layers concatenated -> context_in_dim (5B: 3×2560 = 7680).
SEFI_SELECT_LAYERS = (9, 18, 27)
DEFAULT_QWEN_ID = "Qwen/Qwen3-VL-4B-Instruct"
# Qwen3-VL-4B rope theta = 5e6 — the OFFICIAL value: the HF Qwen3-VL-4B-Instruct
# config.json in the SeFi checkpoint says rope_theta=5000000, and sefi/runner.py
# loads that HF model directly. (comfy hardcodes 1e6, but comfy is a 3rd-party
# reimplementation, NOT the SeFi reference.) Verify with parity_official.py.
ENCODER_ROPE_THETA = 5_000_000.0


def _import_krea2():
    """Return the vendored Qwen3-VL MLX transformer (Qwen3VLTextModelMLX, derive_config).

    The Qwen3-VL port is vendored under ``sefi_mlx/vendored/`` so this node is
    self-contained (no ComfyUI-Krea2-MLX install required)."""
    from .vendored.qwen3vl_mlx import Qwen3VLTextModelMLX, derive_config
    return Qwen3VLTextModelMLX, derive_config


def sefi_rope_tables(L: int, head_dim: int, theta: float,
                     interleaved: bool = False, rope_dims=(24, 20, 20)):
    """RoPE cos/sin (angle reduced mod 2π before cos/sin for Metal accuracy).

    interleaved=False -> standard rope (what comfy/Krea2 use, and what the HF
    encoder reduces to for text — verified 0.0019 cos diff).

    interleaved=True -> Qwen3-VL interleaved M-RoPE: dim j is driven by the T/H/W
    position axis per the section pattern (offset j%3 within rope_dims*3). For
    TEXT the three axes share the same position, so this is mathematically equal
    to standard rope — it's provided so you can confirm that, and in case the
    reference ever feeds non-equal axes."""
    import math
    inv_freq = 1.0 / (theta ** (mx.arange(0, head_dim, 2, dtype=mx.float32) / head_dim))
    pos = mx.arange(L, dtype=mx.float32)
    base = pos[:, None] * inv_freq[None, :]                # (L, head_dim/2)
    if not interleaved:
        freqs = base
    else:
        # three axes; for text they are identical, so freqs == base. Built
        # faithfully via the section pattern so it's exercised either way.
        half = head_dim // 2
        axes = [base, base, base]                          # T, H, W (equal for text)
        cols = []
        for j in range(half):
            if j % 3 == 1 and j < rope_dims[1] * 3:
                ax = 1
            elif j % 3 == 2 and j < rope_dims[2] * 3:
                ax = 2
            else:
                ax = 0
            cols.append(axes[ax][:, j:j + 1])
        freqs = mx.concatenate(cols, axis=-1)              # (L, half)
    two_pi = 2.0 * math.pi
    freqs = freqs - mx.round(freqs / two_pi) * two_pi      # -> [-π, π]
    emb = mx.concatenate([freqs, freqs], axis=-1)          # (L, head_dim)
    return mx.cos(emb), mx.sin(emb)


def _resolve_tokenizer_dir(d: str):
    """Find the dir that actually holds tokenizer files. SeFi snapshots keep them
    in a subfolder (e.g. 'Qwen3-VL-4B-Instruct/'), not at the repo root. Returns
    a usable dir or None (to fall back to the HF id)."""
    if not d or not os.path.isdir(d):
        return None
    if os.path.exists(os.path.join(d, "tokenizer_config.json")):
        return d
    # known subfolders first, then any subdir containing a tokenizer_config.json
    prefer = ("Qwen3-VL-4B-Instruct", "tokenizer", "text_encoder", "Qwen3-VL")
    for name in prefer:
        p = os.path.join(d, name)
        if os.path.exists(os.path.join(p, "tokenizer_config.json")):
            return p
    try:
        for name in sorted(os.listdir(d)):
            p = os.path.join(d, name)
            if os.path.isdir(p) and os.path.exists(os.path.join(p, "tokenizer_config.json")):
                return p
    except OSError:
        pass
    return None


def _normalize_key(k: str):
    """Checkpoint key -> Krea2 text-model naming, or None to drop (vision/lm_head)."""
    if "visual" in k or k.startswith("lm_head") or "rotary_emb" in k:
        return None
    for pre in ("model.language_model.", "language_model.", "model."):
        if k.startswith(pre):
            k = k[len(pre):]
            break
    if k.startswith("layers.") or k in ("embed_tokens.weight", "norm.weight"):
        return k
    return None


# ---------------------------------------------------------------------------
def load_sefi_encoder_mlx(ckpt_path: str, tokenizer_dir: str = "",
                          rope_theta: float = 5_000_000.0, max_length: int = 1024,
                          quantize_bits: int = 0, group_size: int = 64,
                          weight_dtype: str = "bf16"):
    """weight_dtype: 'bf16' (default) or 'fp32'. comfy runs the text encoder in
    fp32; fp32 here matches it on the low-magnitude padding embeddings (bf16
    rounding there is what makes padding cosine bounce ~0.6-0.9)."""
    """Load the SeFi Qwen3-VL text tower from a (comfy-merged) safetensors into MLX.

    ``ckpt_path``: the merged text-encoder safetensors (model.* / visual.* keys).
    ``tokenizer_dir``: a dir with Qwen tokenizer files (the HF snapshot), else the
    HF id is used."""
    import torch
    from safetensors import safe_open

    Qwen3VLTextModelMLX, derive_config = _import_krea2()
    from .vendored.quant import quant_class_predicate, should_quantize_weight
    import mlx.nn as nn

    # pass 1: shapes for config
    shapes = {}
    with safe_open(ckpt_path, framework="pt") as f:
        for k in f.keys():
            if k.endswith(".weight_scale") or k.endswith(".comfy_quant"):
                continue
            nk = _normalize_key(k)
            if nk is not None:
                shapes[nk] = f.get_slice(k).get_shape()
    cfg = derive_config(shapes, rope_theta=rope_theta)
    log.info("sefi_mlx encoder: hidden=%d layers=%d heads=%d/%d head_dim=%d inter=%d theta=%.0f",
             cfg.hidden_size, cfg.num_layers, cfg.num_heads, cfg.num_kv_heads,
             cfg.head_dim, cfg.intermediate_size, cfg.rope_theta)

    model = Qwen3VLTextModelMLX(cfg)
    do_quant = quantize_bits in (4, 8)
    base_dtype = mx.float32 if weight_dtype == "fp32" else mx.bfloat16
    if do_quant:
        nn.quantize(model, group_size=group_size, bits=quantize_bits,
                    class_predicate=quant_class_predicate(group_size))

    weights = {}
    with safe_open(ckpt_path, framework="pt") as f:
        scale_keys = {k for k in f.keys() if k.endswith(".weight_scale")}
        for k in f.keys():
            if k.endswith(".weight_scale") or k.endswith(".comfy_quant"):
                continue
            nk = _normalize_key(k)
            if nk is None:
                continue
            t = f.get_tensor(k)
            sk = k[:-len("weight")] + "weight_scale" if k.endswith("weight") else None
            w = (t.to(torch.float32) * f.get_tensor(sk).to(torch.float32)) if (sk and sk in scale_keys) else t.to(torch.float32)
            arr = mx.array(w.contiguous().numpy()).astype(base_dtype)
            del t, w
            q = (do_quant and nk.endswith(".weight") and arr.ndim == 2
                 and "embed_tokens" not in nk
                 and should_quantize_weight(nk[:-len(".weight")], arr.shape[0], arr.shape[1], group_size))
            if q:
                wq, sc, bi = mx.quantize(arr, group_size, quantize_bits)
                base = nk[:-len(".weight")]
                weights[base + ".weight"] = wq
                weights[base + ".scales"] = sc
                weights[base + ".biases"] = bi
                mx.eval(wq, sc, bi)
            else:
                weights[nk] = arr
                mx.eval(arr)
            del arr

    model.load_weights(list(weights.items()), strict=False)
    model.eval()
    del weights
    return SeFiQwenConditionerMLX(model, tokenizer_dir, max_length)


def convert_encoder_to_mlx(ckpt_path: str, out_dir: str, quantize_bits: int = 8,
                           group_size: int = 64, rope_theta: float = 5_000_000.0,
                           progress=None) -> str:
    """Convert the torch text-encoder safetensors -> cached MLX dir (torch-free
    reload via ``load_encoder_conditioner``). Streams + quantizes one tensor at a
    time. Returns the model.safetensors path."""
    import json
    import torch
    from safetensors import safe_open

    _import_krea2()
    from .vendored.quant import should_quantize_weight

    is_quant = quantize_bits in (4, 8)
    shapes = {}
    with safe_open(ckpt_path, framework="pt") as f:
        for k in f.keys():
            if k.endswith(".weight_scale") or k.endswith(".comfy_quant"):
                continue
            nk = _normalize_key(k)
            if nk is not None:
                shapes[nk] = f.get_slice(k).get_shape()
    _, derive_config = _import_krea2()
    cfg = derive_config(shapes, rope_theta=rope_theta)

    os.makedirs(out_dir, exist_ok=True)
    out = {}
    with safe_open(ckpt_path, framework="pt") as f:
        scale_keys = {k for k in f.keys() if k.endswith(".weight_scale")}
        data = [k for k in f.keys() if not k.endswith(".weight_scale")
                and not k.endswith(".comfy_quant") and _normalize_key(k) is not None]
        for i, k in enumerate(data):
            nk = _normalize_key(k)
            t = f.get_tensor(k)
            sk = k[:-len("weight")] + "weight_scale" if k.endswith("weight") else None
            w = (t.to(torch.float32) * f.get_tensor(sk).to(torch.float32)) if (sk and sk in scale_keys) else t.to(torch.float32)
            arr = mx.array(w.contiguous().numpy()).astype(mx.bfloat16)
            del t, w
            q = (is_quant and nk.endswith(".weight") and arr.ndim == 2
                 and "embed_tokens" not in nk
                 and should_quantize_weight(nk[:-len(".weight")], arr.shape[0], arr.shape[1], group_size))
            if q:
                wq, sc, bi = mx.quantize(arr, group_size, quantize_bits)
                base = nk[:-len(".weight")]
                out[base + ".weight"], out[base + ".scales"], out[base + ".biases"] = wq, sc, bi
                mx.eval(wq, sc, bi)
            else:
                out[nk] = arr
                mx.eval(arr)
            del arr
            if progress is not None:
                progress(i + 1, len(data))

    out_path = os.path.join(out_dir, "model.safetensors")
    mx.save_safetensors(out_path, out, metadata={"format": "mlx-sefi-encoder"})
    cfgd = {"vocab_size": cfg.vocab_size, "hidden_size": cfg.hidden_size,
            "num_layers": cfg.num_layers, "num_heads": cfg.num_heads,
            "num_kv_heads": cfg.num_kv_heads, "head_dim": cfg.head_dim,
            "intermediate_size": cfg.intermediate_size, "rms_norm_eps": cfg.rms_norm_eps,
            "rope_theta": cfg.rope_theta, "attention_bias": cfg.attention_bias}
    with open(os.path.join(out_dir, "config.json"), "w") as fh:
        json.dump({"arch": "qwen3vl_text", "config": cfgd,
                   "quant": ({"bits": quantize_bits, "group_size": group_size} if is_quant else None)},
                  fh, indent=2)
    return out_path


def load_encoder_conditioner(out_dir: str, tokenizer_dir: str = "",
                             max_length: int = 1024):
    """Torch-free load of a cached MLX encoder dir -> SeFiQwenConditionerMLX."""
    import json
    import mlx.nn as nn
    Qwen3VLTextModelMLX, _ = _import_krea2()
    from .vendored.qwen3vl_mlx import QwenTextConfig
    from .vendored.quant import quant_class_predicate

    with open(os.path.join(out_dir, "config.json")) as fh:
        meta = json.load(fh)
    cfg = QwenTextConfig(**meta["config"])
    model = Qwen3VLTextModelMLX(cfg)
    fq = meta.get("quant")
    if fq:
        nn.quantize(model, group_size=int(fq["group_size"]), bits=int(fq["bits"]),
                    class_predicate=quant_class_predicate(int(fq["group_size"])))
    model.load_weights(os.path.join(out_dir, "model.safetensors"), strict=False)
    model.eval()
    return SeFiQwenConditionerMLX(model, tokenizer_dir, max_length)


class SeFiQwenConditionerMLX:
    """Tokenize (HF, CPU) with the SeFi template, run the MLX LM, concat layers."""

    def __init__(self, model, tokenizer_dir: str = "", max_length: int = 1024,
                 select_layers=SEFI_SELECT_LAYERS):
        from transformers import AutoTokenizer
        self.model = model
        self.max_length = int(max_length)
        self.select_layers = tuple(select_layers)
        src = _resolve_tokenizer_dir(tokenizer_dir) or DEFAULT_QWEN_ID
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(src)
            log.info("sefi_mlx: tokenizer from %s", src)
        except Exception as e:
            log.warning("sefi_mlx: tokenizer from %s failed (%s); using %s",
                        src, e, DEFAULT_QWEN_ID)
            self.tokenizer = AutoTokenizer.from_pretrained(DEFAULT_QWEN_ID)

    def encode(self, prompt: str, eval_every: int = 2, pad_to_max: bool = False,
               rope_theta: float | None = None, interleaved: bool = False,
               template: str | None = None):
        """prompt str -> conditioning mlx array (1, L, n_layers*hidden).

        Runs the transformer layer-by-layer with periodic ``mx.eval`` so no single
        Metal command buffer gets large enough to hit the GPU watchdog timeout
        (which q4 dequant + 1024 tokens triggered when the whole 36-layer forward
        was submitted as one graph). Also stops at the last selected layer (27),
        skipping layers 28-35, and keeps only the selected hidden states.

        pad_to_max=False (default): NO padding -> L = real prompt length. The DiT
        attends to the text tokens with no padding mask, so feeding 1000 padding
        tokens (whose embeddings diverge from the HF reference because this Qwen3
        port uses plain 0..L-1 position ids) corrupts prompt adherence. Trimming
        to the real tokens removes that. pad_to_max=True pads to max_length (only
        useful with a byte-exact encoder for reference parity)."""
        tmpl = template if template is not None else SEFI_TEMPLATE
        text = tmpl.format(prompt)
        if pad_to_max:
            enc = self.tokenizer(text, truncation=True, padding="max_length",
                                 max_length=self.max_length, return_tensors="np")
        else:                              # no padding -> only the real tokens
            enc = self.tokenizer(text, truncation=True, max_length=self.max_length,
                                 return_tensors="np")
        ids = mx.array(enc["input_ids"].astype("int32"))
        mask = mx.array(enc["attention_mask"].astype(bool))

        m = self.model
        cfg = m.config
        x = m.embed_tokens(ids)
        B, L, _ = x.shape
        # Position ids = plain arange(0..L-1) for ALL tokens incl. padding, exactly
        # like comfy's reference Llama.forward (`torch.arange(0, seq_len)`). Padding
        # is handled by the key-padding mask below (real tokens don't attend to it),
        # NOT by remapping padding positions. This matches the encoder that produces
        # the reference images.
        # rope theta / interleaving are toggleable (default = ENCODER_ROPE_THETA,
        # standard rope). Computed at inference, so no reconversion needed.
        theta = rope_theta if rope_theta is not None else ENCODER_ROPE_THETA
        cos, sin = sefi_rope_tables(L, cfg.head_dim, theta, interleaved=interleaved)
        cos, sin = cos.astype(x.dtype), sin.astype(x.dtype)
        # Causal + key-padding mask (matches comfy: real tokens don't attend to
        # padding; padding tokens attend only to the real tokens).
        causal = mx.tril(mx.ones((L, L), dtype=mx.float32)) > 0
        keep = causal[None, None, :, :] & mask[:, None, None, :]
        amask = mx.where(keep, mx.array(0.0, dtype=x.dtype), mx.array(-1e9, dtype=x.dtype))

        sel = set(self.select_layers)
        last = max(self.select_layers)
        picked = {}
        if 0 in sel:                       # hs[0] = embeddings
            picked[0] = x
        for i, layer in enumerate(m.layers, start=1):   # x after this == hs[i]
            x = layer(x, cos, sin, amask)
            if i in sel:
                picked[i] = x
            if i % eval_every == 0:
                mx.eval(x)                 # bound command-buffer size
            if i >= last:
                break                      # don't run unused layers (28-35)
        cond = mx.concatenate([picked[i] for i in self.select_layers], axis=-1)
        mx.eval(cond)
        return cond                        # (B, L, n_sel*hidden) = (B, L, 7680)
