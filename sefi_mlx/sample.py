"""Dual-time (semantic-first) turbo denoise loop, in MLX.

Mirrors the FAITHFUL 'euler' path of ``ComfyUI-SeFi-Image`` SeFiSampler:
  * latent shape (B, total_channels, H/16, W/16), total_channels = sem + texture;
  * per step query the DiT at (t_sem, t_tex) in [0,1] (= timestep/1000), then
    Euler-update each stream with its own dt (semantic leads by delta_t);
  * CFG: v = v_uncond + scale*(v_cond - v_uncond); turbo uses scale=1 (cond only);
  * return the texture stream (drop semantic) for the Flux2 VAE.
"""

from __future__ import annotations

import mlx.core as mx
import numpy as np

from . import schedule as sched
from .flux2_mlx import SeFiConfigMLX, SeFiDiTMLX, sanitize


def _to_mlx(arr, dtype=mx.float32):
    if isinstance(arr, mx.array):    # already MLX
        return arr.astype(dtype)
    if hasattr(arr, "detach"):       # torch tensor
        arr = arr.detach().to("cpu").float().numpy()
    return mx.array(np.asarray(arr, dtype=np.float32)).astype(dtype)


def sample_turbo(
    model: SeFiDiTMLX,
    cfg: SeFiConfigMLX,
    context,                          # (B, L, ctx) text features (np/torch/mlx)
    *,
    width: int,
    height: int,
    steps: int = 4,
    seed: int = 0,
    delta_t: float = 0.1,
    timestep_shift_alpha: float = 1.0,
    scheduler_shift: float = 1.0,
    guidance_scale: float = 1.0,
    negative=None,                    # (B, L, ctx) required if guidance_scale > 1
    dual_time: bool = True,
    compute_dtype=mx.bfloat16,
    init_noise=None,                  # optional (B, C, h, w) np/torch/mlx override
    progress=None,
):
    """Run the dual-time turbo loop. Returns the texture latent as an mlx array
    of shape (B, texture_channels, H/16, W/16)."""
    total_channels = cfg.packed_in_channels
    sem = cfg.semantic_channels
    lat_h, lat_w = height // 16, width // 16

    ctx = _to_mlx(context, compute_dtype)
    if ctx.ndim == 2:
        ctx = ctx[None]
    B = ctx.shape[0]

    do_cfg = guidance_scale > 1.0 + 1e-6
    neg = None
    if do_cfg:
        if negative is None:
            raise ValueError("guidance_scale > 1 requires a negative conditioning")
        neg = _to_mlx(negative, compute_dtype)
        if neg.ndim == 2:
            neg = neg[None]

    # --- initial noise (fp32 working precision) ---------------------------
    # The SeFi reference seeds the latent with torch.randn. mx.random.normal draws
    # from a different RNG whose samples give systematically worse compositions for
    # this model (repo-mode conditioning is especially sensitive to the noise), so
    # match the reference with torch.randn and fall back to MLX only if torch is
    # unavailable. Verified via parity_dit --full: torch noise -> good image,
    # mx.random.normal -> mangled, all else identical.
    if init_noise is not None:
        latents = _to_mlx(init_noise, mx.float32)
    else:
        try:
            import torch
            g = torch.Generator().manual_seed(int(seed))
            noise = torch.randn((B, total_channels, lat_h, lat_w),
                                generator=g, dtype=torch.float32)
            latents = mx.array(noise.numpy())
        except Exception:
            key = mx.random.key(int(seed))
            latents = mx.random.normal((B, total_channels, lat_h, lat_w),
                                       key=key).astype(mx.float32)

    # --- dual-time schedule: faithful port of the SeFi runner (u_base progress +
    # timestep_shift_alpha warp + flow-match table). This is what sefi/runner.py
    # actually does (via the sibling sefi_schedule), NOT diffusers set_timesteps.
    ts, sig = sched.flowmatch_arrays(num_train=1000, shift=float(scheduler_shift))
    u_base = np.linspace(0.0, 1.0, int(steps) + 1, dtype=np.float64)
    schedule = sched.build_schedule(
        num_inference_steps=int(steps), delta_t=float(delta_t),
        timestep_shift_alpha=float(timestep_shift_alpha),
        sched_timesteps=ts, sched_sigmas=sig, u_base=u_base,
        texture_terminal_zero=True)

    def velocity(x, t_sem_val, t_tex_val):
        t_sem = mx.full((x.shape[0],), float(t_sem_val), dtype=compute_dtype)
        t_tex = mx.full((x.shape[0],), float(t_tex_val), dtype=compute_dtype)
        xin = x.astype(compute_dtype)
        v_cond = model(xin, ctx, t_sem, t_tex)
        if do_cfg:
            v_uncond = model(xin, neg, t_sem, t_tex)
            v = v_uncond + guidance_scale * (v_cond - v_uncond)
        else:
            v = v_cond
        return sanitize(v.astype(mx.float32))

    n = len(schedule)
    for i in range(n):
        st = schedule[i]
        t_sem_val = (st.timestep_sem if dual_time else st.timestep_tex) / 1000.0
        t_tex_val = st.timestep_tex / 1000.0
        v = velocity(latents, t_sem_val, t_tex_val)
        # per-stream Euler step (dt = sigma_next - sigma_cur)
        v_sem, v_tex = v[:, :sem], v[:, sem:]
        lat_sem = latents[:, :sem] + st.dt_sem * v_sem
        lat_tex = latents[:, sem:] + st.dt_tex * v_tex
        latents = sanitize(mx.concatenate([lat_sem, lat_tex], axis=1))
        mx.eval(latents)
        if progress is not None:
            progress(i + 1, n)

    return latents[:, sem:]            # texture stream only
