"""ComfyUI-SeFi-MLX: a single node that downloads SeFi-Image-*-turbo, converts the
DiT to Apple MLX, runs the semantic-first dual-time turbo denoise in MLX, and
outputs an image.

One node, one wire to IMAGE:

    SeFiTurboMLX  (prompt, size, steps, quantize, hf_token, [clip], [vae])
        -> IMAGE  (+ texture LATENT)

What it does, in order (each stage is cached so re-runs are fast):
  1. snapshot_download the gated repo (needs an HF token + accepted license),
  2. load the diffusers transformer shards and build the proven torch
     ``SeFiTransformer`` (vendored) to get a comfy-named,
     qkv-fused state dict,
  3. convert that to an MLX file (bf16 / q8 / q4) under models/mlx/sefi/<name>,
  4. load the MLX DiT and run the dual-time turbo loop (steps 4/8/10, guidance 1.0),
  5. encode the prompt (wired CLIP, or auto-built from the repo's text encoder),
     and VAE-decode the texture latent (wired VAE, or auto-built) to an IMAGE.

The MLX DiT forward is a faithful port of the exact Flux2 backbone the native
node uses (see sefi_mlx/flux2_mlx.py). MLX requires Apple Silicon.
"""

from __future__ import annotations

import logging
import os
import sys

log = logging.getLogger("sefi_mlx")

_THIS = os.path.dirname(os.path.abspath(__file__))

# Turbo model zoo (the gated turbo repos).
SEFI_TURBO_REPOS = {
    "SeFi-Image-5B-turbo": "SeFi-Image/SeFi-Image-5B-turbo",
    "SeFi-Image-2B-turbo": "SeFi-Image/SeFi-Image-2B-turbo",
    "SeFi-Image-1B-turbo": "SeFi-Image/SeFi-Image-1B-turbo",
}
SUPPORTED_TURBO_STEPS = (4, 8, 10)


def _check_mlx():
    try:
        import mlx.core  # noqa: F401
    except Exception as e:
        raise RuntimeError(
            "Apple MLX is required (Apple Silicon). `pip install mlx`. "
            f"Import failed: {e}")


def _sibling_sefi():
    """Return the vendored SeFi torch DiT helpers (normalize_sefi_keys,
    infer_config_from_state, SeFiTransformer). Vendored under sefi_mlx/vendored/
    so this node needs no ComfyUI-SeFi-Image install (only ComfyUI itself)."""
    from .sefi_mlx.vendored import sefi_torch
    return sefi_torch


def _models_dir():
    import folder_paths
    return folder_paths.models_dir


def _mlx_dir(name: str) -> str:
    return os.path.join(_models_dir(), "mlx", "sefi", name)


# ---------------------------------------------------------------------------
def _build_comfy_state_dict(snapshot_dir: str, semantic_channels: int):
    """diffusers transformer shards -> (comfy-named torch state_dict, cfg dict)."""
    import comfy.ops
    import torch

    from .sefi_mlx.download import load_transformer_state_dict

    sefi_model = _sibling_sefi()
    raw = load_transformer_state_dict(snapshot_dir)
    sd = sefi_model.normalize_sefi_keys(raw)
    del raw
    cfg = sefi_model.infer_config_from_state(sd)
    cfg["semantic_channels"] = int(semantic_channels)
    model = sefi_model.SeFiTransformer(
        cfg, dtype=torch.bfloat16, device="cpu",
        operations=comfy.ops.disable_weight_init)
    missing, unexpected = model.load_sefi_state_dict(sd)
    del sd
    if missing:
        log.warning("sefi_mlx: torch load missing %d keys (e.g. %s)",
                    len(missing), list(missing)[:6])
    return model.state_dict(), cfg


def _ensure_mlx_model(repo_id: str, name: str, hf_token: str, dtype: str,
                      group_size: int, semantic_channels: int):
    """Download + convert to MLX if not already cached. Returns the MLX dir."""
    out_dir = _mlx_dir(f"{name}-{dtype}")
    if os.path.exists(os.path.join(out_dir, "model.safetensors")):
        log.info("sefi_mlx: using cached MLX model at %s", out_dir)
        return out_dir

    from .sefi_mlx.convert import convert_state_dict_to_mlx, infer_config_mlx
    from .sefi_mlx.download import snapshot

    cache = os.path.join(_models_dir(), "sefi")
    log.info("sefi_mlx: downloading %s (gated) ...", repo_id)
    snap = snapshot(repo_id, token=hf_token, cache_dir=cache)

    log.info("sefi_mlx: building comfy-named torch state dict ...")
    sd, _ = _build_comfy_state_dict(snap, semantic_channels)
    cfg_mlx = infer_config_mlx(sd, semantic_channels=semantic_channels)

    convert_state_dict_to_mlx(
        sd, cfg_mlx, out_dir, dtype=dtype, group_size=group_size,
        progress=_progress("SeFi-MLX: convert DiT"))
    del sd
    log.info("sefi_mlx: wrote MLX model to %s", out_dir)
    return out_dir


# ---------------------------------------------------------------------------
def _encode_prompt(clip, text: str):
    """CLIPTextEncode-equivalent -> the (1, L, ctx) conditioning tensor."""
    tokens = clip.tokenize(text)
    cond = clip.encode_from_tokens_scheduled(tokens)
    return cond[0][0]            # tensor


def _autoload_clip_vae(repo_id: str, name: str, hf_token: str, want_clip: bool,
                       want_vae: bool):
    """Best-effort: run the vendored diffusers->comfy converter for the
    text_encoder / vae components, then load them via comfy.sd."""
    import subprocess

    import comfy.sd
    import comfy.utils
    import folder_paths

    script = os.path.join(_THIS, "sefi_mlx", "vendored", "convert_sefi_to_comfy.py")
    comps = []
    if want_clip:
        comps.append("text_encoder")
    if want_vae:
        comps.append("vae")
    if comps and os.path.isfile(script):
        cmd = [sys.executable, script, "--repo", repo_id, "--dtype", "fp16",
               "--components", *comps]
        env = dict(os.environ)
        if hf_token.strip():
            env["HF_TOKEN"] = hf_token.strip()
        log.info("sefi_mlx: auto-converting components %s via vendored script", comps)
        subprocess.run(cmd, check=True, env=env)

    # Match the files convert_sefi_to_comfy.py writes, e.g.
    #   sefi-image-5b-turbo_qwen3vl.safetensors  /  sefi-image-5b-turbo_vae.safetensors
    # Selection is case-insensitive and slug-anchored so we NEVER fall back to an
    # unrelated generic VAE/encoder (that mismatch is what produced the 16-vs-128
    # channel error).
    slug = name.lower()                       # e.g. "sefi-image-5b-turbo"

    def _pick(files, must_have):
        exact = [f for f in files if slug in f.lower()]
        if exact:
            return exact[0]
        loose = [f for f in files if all(m in f.lower() for m in must_have)]
        return loose[0] if loose else None

    clip = vae = None
    if want_clip:
        te_files = folder_paths.get_filename_list("text_encoders")
        te = _pick(te_files, ["qwen"]) or _pick(te_files, ["sefi"])
        if te is None:
            raise RuntimeError(
                f"Could not find the SeFi text encoder for '{name}' in models/"
                "text_encoders. Wire a CLIPLoader into this node's `clip` input.")
        te_path = folder_paths.get_full_path("text_encoders", te)
        ctype = getattr(comfy.sd.CLIPType, "FLUX2", None) or getattr(
            comfy.sd.CLIPType, "FLUX", comfy.sd.CLIPType.STABLE_DIFFUSION)
        clip = comfy.sd.load_clip(ckpt_paths=[te_path], clip_type=ctype,
                                  embedding_directory=folder_paths.get_folder_paths("embeddings"))
        log.info("sefi_mlx: using text encoder %s", te)
    if want_vae:
        vae_files = folder_paths.get_filename_list("vae")
        vf = _pick(vae_files, ["sefi", "vae"])
        if vf is None:
            raise RuntimeError(
                f"Could not find the SeFi VAE for '{name}' in models/vae "
                "(expected e.g. '{slug}_vae.safetensors'). Wire a VAELoader into "
                "this node's `vae` input — do NOT use a generic 16-ch Flux VAE; "
                "the SeFi texture VAE is 32-ch.")
        vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(
            folder_paths.get_full_path("vae", vf)))
        log.info("sefi_mlx: using VAE %s", vf)
    return clip, vae


# ---------------------------------------------------------------------------
# Full-MLX path: encoder + VAE in MLX (no torch at inference)
# ---------------------------------------------------------------------------
_LOADED: dict = {}          # cache loaded MLX modules across runs (per dir)
_COND_CACHE: dict = {}      # cache encoded conditioning by prompt text


def _dynamic_flow_shift(width: int, height: int) -> float:
    """Resolution-aware flow-match shift exp(mu), matching the SeFi/Flux2 turbo
    scheduler (use_dynamic_shifting). image_seq_len = (W/16)*(H/16); mu is lerped
    base_shift..max_shift over base..max image_seq_len; shift = exp(mu).
    (~1.88 at 512², ~3.16 at 1024² with the default Flux2 constants.)"""
    import math
    base_shift, max_shift = 0.5, 1.15
    base_len, max_len = 256.0, 4096.0
    seq = (int(width) // 16) * (int(height) // 16)
    m = (max_shift - base_shift) / (max_len - base_len)
    mu = m * float(seq) + (base_shift - m * base_len)
    return math.exp(mu)


def _progress(desc: str):
    """Return a cb(done, total) that drives a CLI tqdm bar AND the ComfyUI web
    bar. The bars are created lazily on the first call (when `total` is known)."""
    state = {"bar": None, "pbar": None, "last": 0, "init": False}

    def cb(done, total):
        if not state["init"]:
            state["init"] = True
            try:
                from tqdm import tqdm
                state["bar"] = tqdm(total=total, desc=desc, leave=True,
                                    dynamic_ncols=True, unit="step")
            except Exception:
                state["bar"] = None
            try:
                from comfy.utils import ProgressBar
                state["pbar"] = ProgressBar(total)
            except Exception:
                state["pbar"] = None
        if state["bar"] is not None:
            state["bar"].update(max(0, done - state["last"]))
        if state["pbar"] is not None:
            state["pbar"].update_absolute(done, total)
        state["last"] = done
        if state["bar"] is not None and done >= total:
            state["bar"].close()

    return cb


def _snapshot_dir(repo_id: str, hf_token: str) -> str:
    from .sefi_mlx.download import snapshot
    return snapshot(repo_id, token=hf_token,
                    cache_dir=os.path.join(_models_dir(), "sefi"))


def _run_sibling_convert(repo_id: str, hf_token: str, components: list):
    import subprocess
    script = os.path.join(_THIS, "sefi_mlx", "vendored", "convert_sefi_to_comfy.py")
    if not os.path.isfile(script):
        raise RuntimeError(f"vendored converter not found at {script}")
    env = dict(os.environ)
    if hf_token.strip():
        env["HF_TOKEN"] = hf_token.strip()
    cmd = [sys.executable, script, "--repo", repo_id, "--dtype", "fp16",
           "--components", *components]
    log.info("sefi_mlx: running vendored component convert for %s", components)
    subprocess.run(cmd, check=True, env=env)


def _find_comfy_file(kind: str, slug: str, must_have: list):
    import folder_paths
    files = folder_paths.get_filename_list(kind)
    exact = [f for f in files if slug in f.lower()]
    if exact:
        return folder_paths.get_full_path(kind, exact[0])
    loose = [f for f in files if all(m in f.lower() for m in must_have)]
    return folder_paths.get_full_path(kind, loose[0]) if loose else None


def _ensure_comfy_component(repo_id: str, name: str, hf_token: str, kind: str,
                            must_have: list):
    slug = name.lower()
    p = _find_comfy_file(kind, slug, must_have)
    if p is None:
        comp = "text_encoder" if kind == "text_encoders" else "vae"
        _run_sibling_convert(repo_id, hf_token, [comp])
        p = _find_comfy_file(kind, slug, must_have)
    if p is None:
        raise RuntimeError(f"Could not produce/find the SeFi {kind} for '{name}'.")
    return p


def _ensure_mlx_encoder(repo_id, name, hf_token, quantize, group_size, max_length):
    """Return a (torch-free) cached SeFi MLX conditioner."""
    from .sefi_mlx.encoder_mlx import convert_encoder_to_mlx, load_encoder_conditioner

    q = "q8" if quantize == "q8" else ("q4" if quantize == "q4" else "bf16")
    out_dir = _mlx_dir(f"{name}-enc-{q}")
    if not os.path.exists(os.path.join(out_dir, "model.safetensors")):
        te_path = _ensure_comfy_component(repo_id, name, hf_token, "text_encoders", ["qwen"])
        bits = {"q8": 8, "q4": 4, "bf16": 0}[q]
        convert_encoder_to_mlx(te_path, out_dir, quantize_bits=bits, group_size=group_size,
                               progress=_progress("SeFi-MLX: convert encoder"))
    key = ("enc", out_dir, max_length)
    if key not in _LOADED:
        tok_dir = _snapshot_dir(repo_id, hf_token)
        _LOADED[key] = load_encoder_conditioner(out_dir, tokenizer_dir=tok_dir,
                                                max_length=int(max_length))
    return _LOADED[key]


def _ensure_mlx_vae(repo_id, name, hf_token, dtype="bf16"):
    """Return a (torch-free) cached SeFi MLX VAE decoder (weights/compute dtype)."""
    from .sefi_mlx.vae_mlx import convert_vae_to_mlx, load_vae_mlx_converted

    out_dir = _mlx_dir(f"{name}-vae-{dtype}")
    if not os.path.exists(os.path.join(out_dir, "model.safetensors")):
        vae_path = _ensure_comfy_component(repo_id, name, hf_token, "vae", ["sefi", "vae"])
        convert_vae_to_mlx(vae_path, out_dir, dtype=dtype,
                           progress=_progress("SeFi-MLX: convert VAE"))
    key = ("vae", out_dir)
    if key not in _LOADED:
        _LOADED[key] = load_vae_mlx_converted(out_dir)
    return _LOADED[key]


# ---------------------------------------------------------------------------
class SeFiTurboMLX:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": (list(SEFI_TURBO_REPOS.keys()), {"default": "SeFi-Image-5B-turbo"}),
                "prompt": ("STRING", {"multiline": True,
                                      "default": "A blue ceramic mug on a white desk."}),
                "width": ("INT", {"default": 1024, "min": 256, "max": 4096, "step": 16}),
                "height": ("INT", {"default": 1024, "min": 256, "max": 4096, "step": 16}),
                "steps": ("INT", {"default": 4, "min": 1, "max": 200,
                                  "tooltip": "Denoise steps. Turbo is tuned for 4/8/10, but any value is "
                                  "allowed."}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xFFFFFFFFFFFFFFFF}),
                "quantize": (["q8", "q4", "bf16"], {"default": "q8"}),
            },
            "optional": {
                "clip": ("CLIP", {"tooltip": "OVERRIDE: a torch CLIP (CLIPLoader). If wired, "
                                  "used instead of the MLX encoder."}),
                "vae": ("VAE", {"tooltip": "OVERRIDE: a torch VAE (VAELoader). If wired, used "
                                "instead of the MLX VAE."}),
                "mlx_encoder": ("BOOLEAN", {"default": True,
                                "tooltip": "Run the Qwen3-VL-4B text encoder in MLX (torch-free). "
                                "Ignored if a `clip` is wired."}),
                "mlx_vae": ("BOOLEAN", {"default": True,
                            "tooltip": "Run the VAE decode in MLX (torch-free). Ignored if a `vae` "
                            "is wired."}),
                "negative_prompt": ("STRING", {"multiline": True, "default": ""}),
                "guidance_scale": ("FLOAT", {"default": 1.0, "min": 1.0, "max": 12.0, "step": 0.1,
                                             "tooltip": "Turbo = 1.0 (no CFG). >1 runs two passes/step."}),
                "delta_t": ("FLOAT", {"default": 0.1, "min": 0.0, "max": 1.0, "step": 0.01,
                                      "tooltip": "Semantic lead (5B turbo = 0.1)."}),
                "timestep_shift_alpha": ("FLOAT", {"default": 1.0, "min": 0.01, "max": 8.0, "step": 0.01,
                                                   "tooltip": "SeFi runner u-warp (sefi_schedule.apply_timestep_shift). "
                                                   "1.0 = identity. Lower (e.g. 0.3) front-loads denoising; tune per "
                                                   "resolution if adherence is off."}),
                "dynamic_shift": ("BOOLEAN", {"default": False,
                                  "tooltip": "Apply a resolution-aware flow shift exp(mu) to the sigma table "
                                  "(~1.88 at 512, ~3.16 at 1024) instead of scheduler_shift. Experimental."}),
                "scheduler_shift": ("FLOAT", {"default": 1.0, "min": 0.1, "max": 12.0, "step": 0.05,
                                              "tooltip": "Flow-match table shift (sigma warp). 1.0 = linear, as the "
                                              "runner uses; the warping is normally done by timestep_shift_alpha."}),
                "rope_mode": (["repo (5e6)", "comfy (1e6)", "interleaved (5e6)"],
                              {"default": "repo (5e6)",
                               "tooltip": "Encoder RoPE. 'repo' = official SeFi (theta 5e6, standard). 'comfy' = "
                               "comfy's value (1e6). 'interleaved' = Qwen3-VL M-RoPE (5e6; == standard for text)."}),
                "template_mode": (["repo (bare)", "comfy (think)", "none"],
                                  {"default": "repo (bare)",
                                   "tooltip": "Prompt template. 'repo' = official bare user/assistant. 'comfy' = adds "
                                   "an empty <think> block. 'none' = raw prompt, no chat template."}),
                "max_length": ("INT", {"default": 1024, "min": 16, "max": 8192,
                                       "tooltip": "Encoder token length. 1024 = the official SeFi value (sefi_config)."}),
                "pad_to_max": ("BOOLEAN", {"default": True,
                               "tooltip": "Pad conditioning to max_length. The SeFi DiT was trained on the padded "
                               "sequence — leave ON; OFF is out-of-distribution -> noise."}),
                "encoder_quantize": (["q8", "q4", "bf16"], {"default": "q8",
                                     "tooltip": "Quantization for the Qwen3-VL-4B encoder. q4 is the "
                                     "fastest per-prompt encode (and smallest); bf16 is most accurate."}),
                "bn_denorm": ("BOOLEAN", {"default": True,
                              "tooltip": "Rescale the latent from bn-normalized (std ~1.8) to the VAE's "
                              "raw space before MLX decode. ON fixes washed-out/grainy output."}),
                "low_memory": ("BOOLEAN", {"default": False,
                               "tooltip": "Free the MLX text encoder after encoding so only the DiT (+VAE) "
                               "stay resident (~2.9GB vs ~5.6GB). Re-encoding a new prompt reloads it."}),
                "vae_quantize": (["bf16", "fp16", "fp32"], {"default": "bf16",
                                 "tooltip": "VAE storage + decode compute dtype. bf16 ~halves VAE weight "
                                 "and decode-activation memory vs fp32 (matches comfy's MPS VAE)."}),
                "hf_token": ("STRING", {"default": "", "tooltip": "HF token for the gated repo "
                                        "(or set HF_TOKEN env). License must be accepted."}),
                "group_size": ("INT", {"default": 64, "min": 32, "max": 128, "step": 32}),
                "dual_time": ("BOOLEAN", {"default": True}),
            },
        }

    RETURN_TYPES = ("IMAGE", "LATENT")
    RETURN_NAMES = ("image", "texture_latent")
    FUNCTION = "run"
    CATEGORY = "SeFi-Image/MLX"
    TITLE = "SeFi Turbo (MLX, all-in-one)"

    def run(self, model, prompt, width, height, steps, seed, quantize,
            clip=None, vae=None, mlx_encoder=True, mlx_vae=True, negative_prompt="",
            guidance_scale=1.0, delta_t=0.1, timestep_shift_alpha=1.0,
            dynamic_shift=False, scheduler_shift=1.0, rope_mode="repo (5e6)",
            template_mode="repo (bare)", max_length=1024, pad_to_max=True,
            encoder_quantize="q8", bn_denorm=True, low_memory=False,
            vae_quantize="bf16", hf_token="", group_size=64, dual_time=True):
        _check_mlx()
        import numpy as np
        import mlx.core as mx
        import torch

        from comfy.utils import ProgressBar
        from .sefi_mlx.loader import load_sefi_dit
        from .sefi_mlx.sample import sample_turbo

        repo_id = SEFI_TURBO_REPOS[model]
        steps_i = int(steps)
        do_cfg = guidance_scale > 1.0 + 1e-6

        # 1-3) download + convert (cached) + load MLX DiT (cached across runs)
        mlx_dir = _ensure_mlx_model(repo_id, model, hf_token, quantize, group_size,
                                    semantic_channels=16)
        dkey = ("dit", mlx_dir)
        if dkey not in _LOADED:
            _LOADED[dkey] = load_sefi_dit(mlx_dir)
        dit, cfg = _LOADED[dkey]

        # 4) text conditioning: MLX encoder (default) or a wired torch CLIP.
        if clip is not None:                                   # torch override
            pos = _encode_prompt(clip, prompt)
            neg = _encode_prompt(clip, negative_prompt or "") if do_cfg else None
        elif mlx_encoder:
            cond = _ensure_mlx_encoder(repo_id, model, hf_token, encoder_quantize,
                                       group_size, max_length)

            from .sefi_mlx.encoder_mlx import TEMPLATES
            _rope = {"repo (5e6)": (5_000_000.0, False),
                     "comfy (1e6)": (1_000_000.0, False),
                     "interleaved (5e6)": (5_000_000.0, True)}.get(rope_mode, (5_000_000.0, False))
            _tmpl = {"repo (bare)": TEMPLATES["repo"], "comfy (think)": TEMPLATES["comfy"],
                     "none": TEMPLATES["none"]}.get(template_mode, TEMPLATES["repo"])

            def _enc(txt):                                     # cache by prompt text + settings
                ck = (id(cond), int(max_length), bool(pad_to_max), rope_mode, template_mode, txt)
                if ck not in _COND_CACHE:
                    if len(_COND_CACHE) > 16:
                        _COND_CACHE.clear()
                    _COND_CACHE[ck] = cond.encode(txt, pad_to_max=bool(pad_to_max),
                                                  rope_theta=_rope[0], interleaved=_rope[1],
                                                  template=_tmpl)
                return _COND_CACHE[ck]

            pos = _enc(prompt)                                 # mlx (1,L,7680)
            neg = _enc(negative_prompt or "") if do_cfg else None
            if low_memory:
                import gc
                for k in [k for k in _LOADED if k and k[0] == "enc"]:
                    _LOADED.pop(k, None)
                _COND_CACHE.clear()
                gc.collect()
                try:
                    mx.clear_cache()
                except Exception:
                    pass
        else:
            a_clip, _ = _autoload_clip_vae(repo_id, model, hf_token, True, False)
            pos = _encode_prompt(a_clip, prompt)
            neg = _encode_prompt(a_clip, negative_prompt or "") if do_cfg else None

        try:
            _ps = tuple(getattr(pos, "shape", None))
            log.info("sefi_mlx: conditioning shape=%s (mlx_encoder=%s, clip=%s, pad_to_max=%s)",
                     _ps, mlx_encoder, clip is not None, pad_to_max)
        except Exception:
            pass

        # 5) dual-time turbo denoise in MLX -> packed texture latent
        eff_shift = (_dynamic_flow_shift(width, height) if dynamic_shift
                     else float(scheduler_shift))
        log.info("sefi_mlx: flow_shift=%.3f (dynamic=%s) alpha=%.3f",
                 eff_shift, dynamic_shift, timestep_shift_alpha)
        tex = sample_turbo(
            dit, cfg, pos, width=int(width), height=int(height), steps=steps_i,
            seed=int(seed), delta_t=float(delta_t),
            timestep_shift_alpha=float(timestep_shift_alpha), scheduler_shift=eff_shift,
            guidance_scale=float(guidance_scale), negative=neg, dual_time=bool(dual_time),
            progress=_progress("SeFi-MLX: sampling"))
        mx.eval(tex)

        tex_torch = torch.from_numpy(np.array(tex.astype(mx.float32))).float()
        latent = {"samples": tex_torch}

        # 6) decode: MLX VAE (default) or a wired torch VAE.
        if vae is not None:                                    # torch override
            image = self._torch_decode(vae, tex_torch)
        elif mlx_vae:
            mvae = _ensure_mlx_vae(repo_id, model, hf_token, dtype=vae_quantize)
            # bn denorm: the latent space is bn-normalized (std ~1.8); rescale to
            # the VAE's raw latent space before decode (off => washed-out / grainy).
            img_mlx = mvae.decode_packed(tex, bn_denorm=bn_denorm)  # (B,H,W,3) in [0,1]
            mx.eval(img_mlx)
            image = torch.from_numpy(np.array(img_mlx.astype(mx.float32))).float()
        else:
            _, a_vae = _autoload_clip_vae(repo_id, model, hf_token, False, True)
            image = self._torch_decode(a_vae, tex_torch)
        return (image, latent)

    @staticmethod
    def _torch_decode(vae, tex_torch):
        """Decode a packed texture latent with a torch VAE (with unshuffle fallback)."""
        try:
            image = vae.decode(tex_torch)
        except RuntimeError as e:
            if "channels" not in str(e) or tex_torch.shape[1] % 4 != 0:
                raise
            from einops import rearrange
            unpacked = rearrange(tex_torch, "b (c ph pw) h w -> b c (h ph) (w pw)",
                                 ph=2, pw=2)
            log.warning("sefi_mlx: VAE rejected packed %d-ch latent; retrying 2x2-"
                        "unshuffled %d-ch.", tex_torch.shape[1], unpacked.shape[1])
            image = vae.decode(unpacked)
        if image.ndim == 4 and image.shape[1] in (1, 3) and image.shape[-1] not in (1, 3):
            image = image.movedim(1, -1)
        return image


NODE_CLASS_MAPPINGS = {"SeFiTurboMLX": SeFiTurboMLX}
NODE_DISPLAY_NAME_MAPPINGS = {"SeFiTurboMLX": "SeFi Turbo (MLX, all-in-one)"}
