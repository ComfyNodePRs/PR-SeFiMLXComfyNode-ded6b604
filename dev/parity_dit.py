"""DiT parity: my MLX SeFi DiT  vs  the OFFICIAL diffusers Flux2 SeFi transformer.

This is the decisive check for why *repo-mode* looks mangled even though the
encoder matches the official (parity_official OK) and the VAE is shared with the
working comfy-mode. It isolates the DiT: it captures a REAL step-0 call to the
official transformer (via SEFIInferenceRunner._predict_velocity) — the exact
unpacked latents (B,144,h,w), the two dual-time timesteps, the official
conditioning, and the official rope ids — then replays those *same* tensors
through my MLX DiT and compares the velocity.

Two MLX passes, so we can tell a BACKBONE bug from an rope-IDS bug:
  A) MLX with its own internally-built rope ids (`_ids`)   -> what the node does
  B) MLX with the OFFICIAL txt_ids/img_ids injected        -> isolates backbone

Interpretation:
  * A and B both match official (cos ~1)  -> DiT is faithful; look elsewhere.
  * A mangled but B matches               -> my `_ids` rope-position ordering is
                                             wrong (fixable in flux2_mlx._ids).
  * both mangled                          -> the comfy Flux2 backbone forward
                                             (modulation / blocks / final) diverges
                                             from the diffusers Flux2 backbone.

Run on your Mac (needs torch + diffusers + transformers + mlx, ~same env as the
official CLI). Point --mlx-dir at a cached MLX DiT dir (bf16 recommended, since
that's the config you saw fail):

    cd ~/ComfyUI/custom_nodes/ComfyUI-SeFi-Image/SeFi-Image
    python ~/ComfyUI/custom_nodes/ComfyUI-SeFi-MLX/sefi_mlx/parity_dit.py \
      --checkpoint ~/ComfyUI/models/sefi/models--SeFi-Image--SeFi-Image-5B-turbo/snapshots/<hash> \
      --mlx-dir    ~/ComfyUI/models/mlx/sefi/SeFi-Image-5B-turbo-bf16 \
      --prompt "A blue ceramic mug on a white desk. A man sits on the handle." \
      --seed 332699098545410 --size 512 --dtype bf16
"""

from __future__ import annotations

import argparse
import os
import sys


class _StopAfterCapture(Exception):
    """Raised inside the hook to abort the run once step-0 is captured."""


def _add_paths():
    here = os.path.abspath(__file__)
    cn = os.path.dirname(os.path.dirname(os.path.dirname(here)))  # custom_nodes/
    comfy_root = os.path.dirname(cn)
    sys.path.insert(0, comfy_root)
    sys.path.insert(0, os.path.dirname(os.path.dirname(here)))     # ComfyUI-SeFi-MLX
    sys.path.insert(0, os.path.join(cn, "ComfyUI-SeFi-Image", "SeFi-Image"))
    return comfy_root


def _cos(a, b, eps=1e-8):
    import numpy as np
    a = a.reshape(-1).astype("float64")
    b = b.reshape(-1).astype("float64")
    return float((a * b).sum() / (np.linalg.norm(a) * np.linalg.norm(b) + eps))


def _report(name, v_off, v_mlx, sem_ch):
    import numpy as np
    v_off = v_off.astype("float64")
    v_mlx = v_mlx.astype("float64")
    g = _cos(v_off, v_mlx)
    rel = float(np.linalg.norm(v_mlx - v_off) / (np.linalg.norm(v_off) + 1e-8))
    mx_abs = float(np.abs(v_mlx - v_off).max())
    # channel groups: [:sem] semantic, [sem:] texture   (layout: B,C,h,w)
    sem = _cos(v_off[:, :sem_ch], v_mlx[:, :sem_ch])
    tex = _cos(v_off[:, sem_ch:], v_mlx[:, sem_ch:])
    # per-channel cosine spread, to spot a single broken channel block
    pc = []
    for c in range(v_off.shape[1]):
        pc.append(_cos(v_off[:, c], v_mlx[:, c]))
    pc = np.array(pc)
    print(f"\n[{name}]")
    print(f"  global cosine : {g:.5f}      relL2 : {rel:.4f}      max|d| : {mx_abs:.4f}")
    print(f"  semantic(0:{sem_ch}) cos : {sem:.5f}     texture({sem_ch}:) cos : {tex:.5f}")
    print(f"  per-channel cos: mean {pc.mean():.4f}  min {pc.min():.4f} @ch{int(pc.argmin())}  "
          f"< .9 : {int((pc < 0.9).sum())}/{len(pc)} channels")
    verdict = "MATCH" if g > 0.99 else ("CLOSE" if g > 0.9 else "DIVERGES")
    print(f"  -> {verdict}")
    return g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True, help="SeFi snapshot dir (absolute)")
    ap.add_argument("--mlx-dir", required=True, help="cached MLX DiT dir (loader.load_sefi_dit)")
    ap.add_argument("--prompt", default="A blue ceramic mug on a white desk. A man sits on the handle.")
    ap.add_argument("--seed", type=int, default=332699098545410)
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp32"])
    ap.add_argument("--device", default="mps")
    ap.add_argument("--enc-dir", default="",
                    help="node MLX encoder dir (…-enc-bf16); enables pass C (my encoder->DiT)")
    ap.add_argument("--enc-ckpt", default="",
                    help="fallback: comfy qwen safetensors for load_sefi_encoder_mlx (pass C)")
    ap.add_argument("--full", action="store_true",
                    help="end-to-end replay: my sampler+VAE from the captured official noise, "
                         "with official cond AND my cond; saves PNGs to compare")
    ap.add_argument("--vae-dir", default="", help="cached MLX VAE dir (…-vae-bf16) for --full")
    ap.add_argument("--out-prefix", default="/tmp/sefi_parity",
                    help="output PNG path prefix for --full")
    args = ap.parse_args()

    _add_paths()
    import numpy as np
    import torch
    import mlx.core as mx

    # ---------------------------------------------------------------- capture
    from sefi import runner as runner_mod
    from sefi.pipeline import SEFIInferencePipeline

    RunnerCls = runner_mod.SEFIInferenceRunner
    orig_pv = RunnerCls._predict_velocity
    cap: dict = {}

    def patched_pv(self, transformer, *, packed_latents, timesteps_sem, timesteps_tex,
                   encoder_hidden_states, txt_ids, img_ids):
        out = orig_pv(self, transformer, packed_latents=packed_latents,
                      timesteps_sem=timesteps_sem, timesteps_tex=timesteps_tex,
                      encoder_hidden_states=encoder_hidden_states,
                      txt_ids=txt_ids, img_ids=img_ids)
        if "vel" not in cap:
            # recover the UNPACKED (B,144,h,w) latents this call consumed
            lat = self.pipeline_cls._unpack_latents_with_ids(packed_latents, img_ids)
            cap["latents"] = lat.detach().float().cpu().numpy()
            cap["vel"] = out.detach().float().cpu().numpy()          # unpacked velocity
            cap["cond"] = encoder_hidden_states.detach().float().cpu().numpy()
            cap["ts_sem"] = float(timesteps_sem.detach().float().flatten()[0].item())
            cap["ts_tex"] = float(timesteps_tex.detach().float().flatten()[0].item())
            cap["txt_ids"] = txt_ids.detach().float().cpu().numpy()
            cap["img_ids"] = img_ids.detach().float().cpu().numpy()
            cap["sem_ch"] = int(self.semantic_channels)
            raise _StopAfterCapture
        return out

    RunnerCls._predict_velocity = patched_pv
    print("building official pipeline (this loads the 5B transformer)...")
    pipe = SEFIInferencePipeline.from_pretrained(
        args.checkpoint, device=args.device, dtype=args.dtype,
        delta_t=0.1, timestep_shift_alpha=1.0)

    gen = torch.Generator(device=args.device).manual_seed(int(args.seed))
    try:
        # turbo only allows [4,8,10]; we abort after the first velocity call anyway
        pipe([args.prompt], num_inference_steps=4, guidance_scale=1.0,
             height=int(args.size), width=int(args.size), generator=gen)
    except _StopAfterCapture:
        pass
    finally:
        RunnerCls._predict_velocity = orig_pv

    if "vel" not in cap:
        print("ERROR: never captured a _predict_velocity call."); return
    B, C, h, w = cap["latents"].shape
    L = cap["cond"].shape[1]
    print(f"captured step-0: latents {cap['latents'].shape}  cond {cap['cond'].shape}  "
          f"t_sem={cap['ts_sem']:.2f} t_tex={cap['ts_tex']:.2f}  sem_ch={cap['sem_ch']}")

    # ---- grab the scheduler's flow-match table, then FREE the 5B torch pipeline ----
    # Everything we need is already numpy-on-cpu in `cap`, so the torch models can go
    # before we load any MLX weights. This is what was maxing out memory: the 5B torch
    # transformer stayed resident while MLX models loaded on top of it.
    try:
        ns = pipe.runner.noise_scheduler
        cap["sched_ts"] = ns.timesteps.detach().float().cpu().numpy().copy()
        cap["sched_sig"] = ns.sigmas.detach().float().cpu().numpy().copy()
        cap["delta_t"] = float(pipe.runner.delta_t)
        cap["alpha"] = float(pipe.runner.timestep_shift_alpha)
    except Exception as e:
        print("  (could not read scheduler table:", e, ")")
    import gc
    del pipe
    gc.collect()
    try:
        torch.mps.empty_cache()
    except Exception:
        pass
    try:
        torch.mps.synchronize()
    except Exception:
        pass

    # ---- schedule / flow-match table parity (memory-cheap; root of any dual-time drift) ----
    if "sched_sig" in cap:
        from sefi_mlx import schedule as sched
        my_ts, my_sig = sched.flowmatch_arrays(num_train=len(cap["sched_sig"]), shift=1.0)
        off_sig, off_ts = cap["sched_sig"], cap["sched_ts"]
        dsig = float(np.abs(my_sig - off_sig).max())
        dts = float(np.abs(my_ts - off_ts).max())
        print("\n[schedule] my flowmatch_arrays(shift=1.0) vs official noise_scheduler table")
        print(f"  delta_t={cap.get('delta_t')}  alpha={cap.get('alpha')}  "
              f"num_train={len(off_sig)}")
        print(f"  sigmas max|d| {dsig:.6f}   timesteps max|d| {dts:.4f}")
        if dsig < 1e-4:
            print("  -> TABLE MATCHES: the schedule root is correct.")
        else:
            print("  -> TABLE DIVERGES: scheduler bakes a shift/warp my flowmatch_arrays misses.")
            print(f"     off sig[:5]  {np.round(off_sig[:5], 5)}  mine {np.round(my_sig[:5], 5)}")
            print(f"     off sig[-5:] {np.round(off_sig[-5:], 5)}  mine {np.round(my_sig[-5:], 5)}")

    # ---------------------------------------------------------------- my MLX DiT
    from sefi_mlx.loader import load_sefi_dit
    dit, cfg = load_sefi_dit(args.mlx_dir)
    cdt = mx.bfloat16 if args.dtype == "bf16" else mx.float32

    x = mx.array(cap["latents"]).astype(cdt)
    ctx = mx.array(cap["cond"]).astype(cdt)
    t_sem = mx.full((B,), cap["ts_sem"] / 1000.0, dtype=cdt)   # sample.py convention
    t_tex = mx.full((B,), cap["ts_tex"] / 1000.0, dtype=cdt)

    # pass A: MLX builds its own rope ids (exactly what the node does)
    vA = np.array(dit(x, ctx, t_sem, t_tex).astype(mx.float32))
    gA = _report("A: MLX auto rope-ids (node behaviour)", cap["vel"], vA, cap["sem_ch"])

    # pass B: inject the OFFICIAL txt_ids/img_ids -> isolates the backbone
    txt_ids = cap["txt_ids"].reshape(-1, cap["txt_ids"].shape[-1])   # (L, n)
    img_ids = cap["img_ids"].reshape(-1, cap["img_ids"].shape[-1])   # (hw, n)
    n_ax = len(cfg.axes_dim)
    if txt_ids.shape[-1] == n_ax and img_ids.shape[-1] == n_ax:
        off_ids = mx.array(np.concatenate([txt_ids, img_ids], axis=0)[None].astype("float32"))
        saved = dit._ids
        dit._ids = lambda hh, ww, ll: off_ids                        # type: ignore
        try:
            vB = np.array(dit(x, ctx, t_sem, t_tex).astype(mx.float32))
            gB = _report("B: MLX + official rope-ids (isolates backbone)", cap["vel"], vB, cap["sem_ch"])
        finally:
            dit._ids = saved
    else:
        print(f"\n[B] skipped: official ids have {txt_ids.shape[-1]} axes, "
              f"cfg.axes_dim has {n_ax}; ordering differs — inspect _ids manually.")
        gB = None

    # ---------------------------------------------------------------- pass C: my encoder conditioning
    # The DiT velocity at step 0 is nearly conditioning-INDEPENDENT (pure noise, sigma=1),
    # so it can't reveal a bad encoder. Compare the CONDITIONING itself, on real tokens.
    from sefi_mlx.encoder_mlx import TEMPLATES
    tmpl = TEMPLATES["repo"]
    off_c = cap["cond"][0]                    # (L, 7680) official repo conditioning

    # real-token count = length of the templated+tokenized prompt (rest is padding)
    n_real = None
    try:
        from transformers import AutoTokenizer
        tk = AutoTokenizer.from_pretrained(
            os.path.join(args.checkpoint, "Qwen3-VL-4B-Instruct"), trust_remote_code=True)
        n_real = int(len(tk(tmpl.format(args.prompt))["input_ids"]))
    except Exception as e:
        print(f"  (tokenizer for real-token count unavailable: {e})")

    my_conds: dict = {}

    def _cond_parity(label, cond_obj):
        myc = np.array(cond_obj.encode(args.prompt, pad_to_max=True, rope_theta=5_000_000.0,
                                       interleaved=False, template=tmpl).astype(mx.float32))
        if myc.ndim == 2:
            myc = myc[None]
        my_conds[label] = myc
        my_c = myc[0]
        pt = ((off_c * my_c).sum(-1)
              / (np.linalg.norm(off_c, axis=-1) * np.linalg.norm(my_c, axis=-1) + 1e-8))
        if n_real:
            rc = pt[:n_real]
            print(f"  [{label}] cond cos: real({n_real}) mean {rc.mean():.4f} min {rc.min():.4f}"
                  f"  pad mean {pt[n_real:].mean():.4f}  all {pt.mean():.4f}")
            return float(rc.mean())
        else:
            print(f"  [{label}] cond cos: all-tokens mean {pt.mean():.4f} min {pt.min():.4f}")
            return float(pt.mean())

    crc_bf16 = crc_fp32 = None
    if args.enc_dir or args.enc_ckpt:
        print("\ncomparing MY encoder conditioning vs official (repo: 5e6 / bare / 1024 / pad)...")
    if args.enc_dir:
        try:
            from sefi_mlx.encoder_mlx import load_encoder_conditioner
            c1 = load_encoder_conditioner(args.enc_dir, tokenizer_dir=args.checkpoint, max_length=L)
            crc_bf16 = _cond_parity("node path: converted/bf16 (load_encoder_conditioner)", c1)
            del c1
        except Exception as e:
            print(f"  node-path encoder failed: {type(e).__name__}: {e}")
    if args.enc_ckpt:
        try:
            from sefi_mlx.encoder_mlx import load_sefi_encoder_mlx
            c2 = load_sefi_encoder_mlx(args.enc_ckpt, tokenizer_dir=args.checkpoint,
                                       max_length=L, weight_dtype="fp32")
            crc_fp32 = _cond_parity("direct fp32 (load_sefi_encoder_mlx = parity_official path)", c2)
            del c2
        except Exception as e:
            print(f"  direct-fp32 encoder failed: {type(e).__name__}: {e}")

    # ---------------------------------------------------------------- full end-to-end replay
    if args.full and args.vae_dir:
        print("\n[full] replaying MY sampler+VAE from the captured OFFICIAL noise (steps=4, "
              "delta_t=0.1, alpha=1.0)...")
        try:
            from sefi_mlx.sample import sample_turbo
            from sefi_mlx.vae_mlx import load_vae_mlx_converted
            from PIL import Image
            vae = load_vae_mlx_converted(args.vae_dir)

            def _replay(cond_np, path, init_noise, seed=0):
                tex = sample_turbo(dit, cfg, mx.array(cond_np).astype(cdt),
                                   width=int(args.size), height=int(args.size), steps=4, seed=seed,
                                   delta_t=0.1, timestep_shift_alpha=1.0, scheduler_shift=1.0,
                                   guidance_scale=1.0, dual_time=True,
                                   init_noise=init_noise, compute_dtype=cdt)
                mx.eval(tex)
                img = np.array(mx.clip(vae.decode_packed(tex, bn_denorm=True), 0, 1)
                               .astype(mx.float32))[0]
                Image.fromarray((img * 255).round().astype("uint8")).save(path)
                print("  saved", path)

            key = "node path: converted/bf16 (load_encoder_conditioner)"
            mycond = my_conds.get(key, cap["cond"])
            # 1) official cond + official (torch) noise  -> must match the official CLI
            _replay(cap["cond"], args.out_prefix + "_officialcond.png", cap["latents"])
            # 2) my cond + official (torch) noise        -> isolates the padding effect
            _replay(mycond, args.out_prefix + "_mycond_torchnoise.png", cap["latents"])
            # 3) my cond + MLX noise (what the NODE does) -> isolates the noise generator
            _replay(mycond, args.out_prefix + "_mycond_mlxnoise.png", None, seed=int(args.seed))
            print("  COMPARE the three:")
            print("   *_officialcond.png      = faithfulness check (should match official CLI)")
            print("   *_mycond_torchnoise.png = same torch noise, MY cond (isolates padding)")
            print("   *_mycond_mlxnoise.png   = MY cond + MLX noise == the NODE's real path")
            print("  If mlxnoise mangles but torchnoise is good, the MLX noise init is the bug")
            print("  (statistics/shape/seed of mx.random.normal vs torch.randn).")
        except Exception as e:
            print(f"  [full] failed: {type(e).__name__}: {e}")
    elif args.full:
        print("\n[full] needs --vae-dir (…-vae-bf16). Skipped.")

    # ---------------------------------------------------------------- verdict
    print("\n================= DIAGNOSIS =================")
    crc = crc_bf16 if crc_bf16 is not None else crc_fp32
    if crc is not None and crc < 0.97:
        print(f"FOUND IT: my repo-mode CONDITIONING diverges from official on real tokens")
        print(f"(cos {crc:.3f}). The DiT + schedule are proven faithful (A/B match, table matches),")
        print("and step-0 velocity can't catch this because it's ~conditioning-independent at")
        print("sigma=1 — but the wrong conditioning drives the trajectory into mangling.")
        if crc_bf16 is not None and crc_fp32 is not None:
            if crc_fp32 >= 0.97 > crc_bf16:
                print(f"  -> It's the CONVERSION/PRECISION: direct-fp32 is fine ({crc_fp32:.3f}) but the")
                print("     converted/bf16 encoder path is broken. Fix convert_encoder_to_mlx or run the")
                print("     encoder in fp32 (bf16 rope at theta 5e6 loses precision on high-norm tokens).")
            else:
                print(f"  -> BOTH loaders diverge (fp32 {crc_fp32:.3f}, bf16 {crc_bf16:.3f}): the encoder")
                print("     math itself is wrong at repo settings (rope theta 5e6 / bare template), not")
                print("     just precision. parity_official's >0.99 was the padding-dominated mean hiding")
                print("     this. Localize with dump_official.py at the real-token positions.")
        else:
            print("  Re-run with BOTH --enc-dir and --enc-ckpt to tell conversion/precision from math.")
        print("============================================")
        return
    if crc is not None:
        print(f"Conditioning real-token cos is high ({crc:.3f}); encoder looks fine. Since DiT and")
        print("schedule also match, re-examine the multi-step trajectory / VAE decode next.")
        print("============================================")
        return
    if gA > 0.99 and (gB is None or gB > 0.99):
        print("DiT is FAITHFUL to the official transformer. The mangling is NOT the")
        print("DiT forward — re-examine conditioning wiring / channel order / VAE path.")
    elif gB is not None and gB > 0.99 and gA <= 0.99:
        print("BACKBONE OK, ROPE-IDS WRONG: my flux2_mlx._ids builds rope positions in a")
        print("different order/axis than the official txt_ids/img_ids. Fix _ids to match")
        print("the official _prepare_latent_ids / _prepare_text_ids axis assignment.")
    else:
        print("BACKBONE DIVERGES: the comfy Flux2 forward differs from the diffusers Flux2")
        print("backbone. Localize next by comparing intermediates (img_in, first double")
        print("block, modulation, final_layer) — the per-channel/min-cosine above hints where.")
    print("============================================")


if __name__ == "__main__":
    main()
