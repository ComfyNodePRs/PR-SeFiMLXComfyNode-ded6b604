"""Semantic-first dual-time schedule (numpy port of the sibling sefi_schedule).

Pure scalar math; produces per-step (semantic/texture) timesteps and sigma step
sizes for the dual-stream Euler integration. Mirrors
``ComfyUI-SeFi-Image/sefi_schedule.py`` and ``nodes_native._flowmatch_arrays``.
The integration itself runs in MLX (see sample.py); this module only computes
the scalar tables, so it has no torch/mlx dependency.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def flowmatch_arrays(num_train: int = 1000, shift: float = 1.0):
    """FlowMatchEulerDiscreteScheduler timesteps/sigmas (linear, optional shift)."""
    sigmas = np.linspace(1.0, 1.0 / num_train, num_train, dtype=np.float64)
    if shift != 1.0:
        sigmas = shift * sigmas / (1.0 + (shift - 1.0) * sigmas)
    timesteps = sigmas * num_train
    return timesteps, sigmas


def apply_timestep_shift(u: np.ndarray, alpha: float) -> np.ndarray:
    """t' = alpha*t / (1 + (alpha-1)*t). alpha=1 identity. Turbo uses 1.0."""
    alpha = float(alpha)
    if alpha <= 0:
        raise ValueError(f"timestep_shift_alpha must be > 0, got {alpha}")
    if alpha == 1.0:
        return u
    return (alpha * u) / (1.0 + (alpha - 1.0) * u)


@dataclass
class SeFiStep:
    timestep_sem: float    # [0,1000)
    timestep_tex: float
    sigma_sem_cur: float
    sigma_sem_next: float
    sigma_tex_cur: float
    sigma_tex_next: float

    @property
    def dt_sem(self) -> float:
        return self.sigma_sem_next - self.sigma_sem_cur

    @property
    def dt_tex(self) -> float:
        return self.sigma_tex_next - self.sigma_tex_cur


def build_schedule(*, num_inference_steps: int, delta_t: float,
                   timestep_shift_alpha: float, sched_timesteps: np.ndarray,
                   sched_sigmas: np.ndarray, u_base: np.ndarray | None = None,
                   texture_terminal_zero: bool = True) -> list[SeFiStep]:
    """Build the dual-time schedule (see sibling sefi_schedule.build_schedule)."""
    if num_inference_steps <= 0:
        raise ValueError("num_inference_steps must be > 0")
    num_train = int(sched_timesteps.shape[0])

    if u_base is None:
        u_base = np.linspace(0.0, 1.0, num_inference_steps + 1, dtype=np.float64)
    else:
        u_base = np.asarray(u_base, dtype=np.float64).reshape(-1)
        u_base = np.clip(u_base, 0.0, 1.0)
    u_shifted = apply_timestep_shift(u_base, timestep_shift_alpha)
    u_sem_raw = u_shifted * (1.0 + float(delta_t))

    def lookup(u_scalar: float):
        # Exactly matches the runner: indices = (u*(num_train-1)).long().clamp(...)
        # i.e. floor/truncation into the raw 1000-entry table (NOT interpolation).
        idx = int(min(max(float(u_scalar), 0.0), 1.0) * (num_train - 1))
        idx = min(idx, num_train - 1)
        return float(sched_timesteps[idx]), float(sched_sigmas[idx])

    steps: list[SeFiStep] = []
    for i in range(num_inference_steps):
        c, n = float(u_sem_raw[i]), float(u_sem_raw[i + 1])
        u_sem_cur = min(c, 1.0)
        u_tex_cur = min(max(c - float(delta_t), 0.0), 1.0)
        u_sem_next = min(n, 1.0)
        u_tex_next = min(max(n - float(delta_t), 0.0), 1.0)
        ts_sem, sig_sem_cur = lookup(u_sem_cur)
        ts_tex, sig_tex_cur = lookup(u_tex_cur)
        _, sig_sem_next = lookup(u_sem_next)
        _, sig_tex_next = lookup(u_tex_next)
        steps.append(SeFiStep(ts_sem, ts_tex, sig_sem_cur, sig_sem_next,
                              sig_tex_cur, sig_tex_next))

    if texture_terminal_zero and steps:
        steps[-1].sigma_tex_next = 0.0
    return steps


def build_schedule_diffusers(*, num_steps: int, delta_t: float, shift: float,
                             num_train: int = 1000) -> list[SeFiStep]:
    """Exact reproduction of diffusers FlowMatchEulerDiscreteScheduler.set_timesteps
    for the texture stream, plus the SeFi semantic-first delta_t lead.

    Texture: sigmas = shift(linspace(1, 1/num_train, num_steps)) then append 0,
    where shift(s) = S*s/(1+(S-1)*s) and S is the (dynamic exp(mu) or static) flow
    shift. This front-loads denoising exactly like the reference (e.g. 4-step,
    S=1.88 -> [1, 0.79, 0.485, 0.002, 0]).

    Semantic: leads texture by delta_t in the pre-shift (linear flow-time) space
    (lower sigma = further denoised), then shifted the same way."""
    if num_steps <= 0:
        raise ValueError("num_steps must be > 0")
    S = float(shift)

    def sh(s):
        return S * s / (1.0 + (S - 1.0) * s) if S != 1.0 else s

    pre_tex = np.concatenate([np.linspace(1.0, 1.0 / num_train, num_steps), [0.0]])
    pre_sem = np.clip(pre_tex - float(delta_t), 0.0, 1.0)     # semantic leads
    sig_tex = np.array([sh(float(s)) for s in pre_tex], dtype=np.float64)
    sig_tex[-1] = 0.0                                          # exact terminal zero
    sig_sem = np.array([sh(float(s)) for s in pre_sem], dtype=np.float64)

    steps = []
    for i in range(num_steps):
        steps.append(SeFiStep(
            timestep_sem=float(sig_sem[i] * num_train),
            timestep_tex=float(sig_tex[i] * num_train),
            sigma_sem_cur=float(sig_sem[i]), sigma_sem_next=float(sig_sem[i + 1]),
            sigma_tex_cur=float(sig_tex[i]), sigma_tex_next=float(sig_tex[i + 1]),
        ))
    return steps
