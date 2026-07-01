# Vendored into ComfyUI-SeFi-MLX for self-containment (MIT).
# Source: ComfyUI-SeFi-Image/convert_sefi_to_comfy.py

#!/usr/bin/env python3
"""Convert a diffusers-format SeFi-Image checkpoint into single-file safetensors
placed in the standard ComfyUI model directories -- all three components in one
command.

SeFi checkpoints ship in the diffusers multi-folder layout:

    sefi-model/
    |- sefi_config.yaml
    |- transformer/   diffusion_pytorch_model-0000x-of-0000y.safetensors (+ index)
    |- text_encoder/  model-0000x-of-0000y.safetensors (+ index)   (Qwen3-VL-4B)
    |- vae/           diffusion_pytorch_model.safetensors

This merges each component's shards into a single .safetensors and writes:

    ComfyUI/models/diffusion_models/<name>.safetensors        (DiT transformer)
    ComfyUI/models/text_encoders/<encoder-name>.safetensors   (Qwen3-VL Klein TE)
    ComfyUI/models/vae/<name>_vae.safetensors                 (texture VAE)

The text encoder is additionally remapped from HF Qwen3-VL keys to the ComfyUI
Klein layout (strip `model.language_model.` -> `model.`, flatten `model.visual.`
-> `visual.`, drop `lm_head`) so a CLIPLoader (type flux2 / qwen3_4b) loads it
directly -- the same remap as extract_text_encoder.py, folded in here.

Works for every SeFi size (1B / 2B / 5B, base / turbo / RL): the DiT and VAE
merges are size-agnostic, and the Qwen3-VL-4B encoder is shared across sizes.

Usage
-----
    # From a Hugging Face cache repo id (auto-locates the snapshot):
    python convert_sefi_to_comfy.py --repo SeFi-Image/SeFi-Image-2B-turbo --dtype fp16

    # ...or a short name (defaults the org to SeFi-Image):
    python convert_sefi_to_comfy.py --repo SeFi-Image-1B-turbo

    # ...or an explicit local folder / snapshot path:
    python convert_sefi_to_comfy.py --checkpoint /path/to/SeFi-Image-5B-Base

By default ALL three components are converted. Use --components to subset, and
--comfy-root / --*-dir to override output locations (auto-detected otherwise).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from typing import Callable

try:
    import torch
    from safetensors.torch import load_file, save_file
except Exception as exc:  # pragma: no cover
    print(
        "This converter needs torch and safetensors installed in the same "
        "environment as ComfyUI:\n    pip install torch safetensors\n"
        f"Import error: {exc}",
        file=sys.stderr,
    )
    raise

# Default HF org for --repo short names like "SeFi-Image-2B-turbo".
DEFAULT_HF_ORG = "SeFi-Image"

# component -> (source subfolder, default ComfyUI target subdir)
COMPONENTS: dict[str, tuple[str, str]] = {
    "transformer": ("transformer", os.path.join("models", "diffusion_models")),
    "text_encoder": ("text_encoder", os.path.join("models", "text_encoders")),
    "vae": ("vae", os.path.join("models", "vae")),
}

DTYPES: dict[str, "torch.dtype | None"] = {
    "keep": None,
    "fp16": None,  # filled in after torch import below
    "bf16": None,
    "fp32": None,
    "fp8_e4m3fn": None,
}


def _init_dtypes() -> None:
    DTYPES["fp16"] = torch.float16
    DTYPES["bf16"] = torch.bfloat16
    DTYPES["fp32"] = torch.float32
    DTYPES["fp8_e4m3fn"] = getattr(torch, "float8_e4m3fn", None)


# ---------------------------------------------------------------------------
# Checkpoint / HF-cache resolution
# ---------------------------------------------------------------------------
def _has_components(p: str) -> bool:
    return os.path.isdir(p) and any(
        os.path.isdir(os.path.join(p, c)) for c in ("transformer", "text_encoder", "vae")
    )


def _newest_snapshot_with_components(repo_cache_dir: str) -> str | None:
    """Given a `models--org--name` HF cache folder, return the newest snapshot
    that actually contains SeFi component subfolders (or the newest snapshot)."""
    snap_root = os.path.join(repo_cache_dir, "snapshots")
    if not os.path.isdir(snap_root):
        return repo_cache_dir if _has_components(repo_cache_dir) else None
    snaps = [
        os.path.join(snap_root, d)
        for d in os.listdir(snap_root)
        if os.path.isdir(os.path.join(snap_root, d))
    ]
    if not snaps:
        return None
    snaps.sort(key=os.path.getmtime, reverse=True)
    for snap in snaps:
        if _has_components(snap):
            return snap
    return snaps[0]  # let per-component lookup raise a clear error


def hf_cache_roots(comfy_root: str | None, extra: list[str]) -> list[str]:
    """Standard places a HF snapshot may be cached, most specific first."""
    roots: list[str] = []
    for env in ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE"):
        v = os.environ.get(env)
        if v:
            roots.append(v)
    hf_home = os.environ.get("HF_HOME")
    if hf_home:
        roots.append(os.path.join(hf_home, "hub"))
    roots.append(os.path.expanduser(os.path.join("~", ".cache", "huggingface", "hub")))
    # SeFi models are often cached under ComfyUI/models/sefi (custom HF cache).
    if comfy_root:
        roots.append(os.path.join(comfy_root, "models", "sefi"))
        roots.append(os.path.join(comfy_root, "models", "sefi", "hub"))
    roots.extend(os.path.abspath(os.path.expanduser(p)) for p in extra)
    # De-dup, preserve order.
    seen, out = set(), []
    for r in roots:
        r = os.path.abspath(os.path.expanduser(r))
        if r not in seen:
            seen.add(r)
            out.append(r)
    return out


def resolve_repo_to_dir(repo_id: str, comfy_root: str | None, extra_cache_dirs: list[str]) -> str:
    """Locate a SeFi snapshot in the HF cache from a repo id.

    Accepts 'org/name' or a short 'name' (org defaults to SeFi-Image). Tries the
    huggingface_hub cache helper if available, then falls back to scanning the
    standard cache roots for `models--org--name/snapshots/<commit>/`.
    """
    repo_id = repo_id.strip().strip("/")
    if "/" not in repo_id:
        repo_id = f"{DEFAULT_HF_ORG}/{repo_id}"
    folder = "models--" + repo_id.replace("/", "--")

    # Preferred: ask huggingface_hub where the snapshot lives (respects its env).
    try:
        from huggingface_hub import snapshot_download

        local = snapshot_download(repo_id, local_files_only=True)
        if _has_components(local):
            return local
    except Exception:
        pass  # not installed, not cached there, or offline -> filesystem scan

    searched = []
    for root in hf_cache_roots(comfy_root, extra_cache_dirs):
        searched.append(root)
        cand = os.path.join(root, folder)
        if os.path.isdir(cand):
            snap = _newest_snapshot_with_components(cand)
            if snap:
                return snap
        # Some caches drop the snapshots/ indirection.
        if _has_components(os.path.join(root, repo_id.split("/")[-1])):
            return os.path.join(root, repo_id.split("/")[-1])

    raise FileNotFoundError(
        f"Could not find '{repo_id}' (cache folder '{folder}') in any HF cache.\n"
        "Searched:\n  " + "\n  ".join(searched) + "\n"
        "Download it first (e.g. `huggingface-cli download " + repo_id + "`), or pass "
        "--checkpoint with an explicit path."
    )


def resolve_checkpoint_dir(path: str) -> str:
    """Resolve a local checkpoint path to the folder that holds transformer/ etc.
    Handles the HF cache layout: models--ORG--NAME/snapshots/<commit>/."""
    path = os.path.abspath(os.path.expanduser(path))
    if not os.path.isdir(path):
        raise NotADirectoryError(f"--checkpoint is not a directory: {path}")
    if _has_components(path):
        return path
    snap = _newest_snapshot_with_components(path)
    if snap and _has_components(snap):
        return snap
    return path  # let component lookup raise a clear per-folder error


def detect_comfy_root(explicit: str | None) -> str:
    if explicit:
        return os.path.abspath(os.path.expanduser(explicit))
    here = os.path.dirname(os.path.abspath(__file__))
    cur = here
    for _ in range(6):
        if os.path.isfile(os.path.join(cur, "main.py")) and os.path.isdir(os.path.join(cur, "models")):
            return cur
        cur = os.path.dirname(cur)
    # Fallback: two levels up from custom_nodes/<node>/.
    return os.path.abspath(os.path.join(here, "..", ".."))


# ---------------------------------------------------------------------------
# Shard discovery + merge
# ---------------------------------------------------------------------------
def _find_shards(folder: str) -> list[str]:
    """Return the list of safetensors shard paths for a diffusers component dir."""
    if not os.path.isdir(folder):
        raise FileNotFoundError(f"Component folder not found: {folder}")
    index_candidates = [f for f in os.listdir(folder) if f.endswith(".safetensors.index.json")]
    if index_candidates:
        index_path = os.path.join(folder, sorted(index_candidates)[0])
        with open(index_path, "r", encoding="utf-8") as handle:
            weight_map = json.load(handle).get("weight_map", {})
        shard_names = sorted(set(weight_map.values()))
        return [os.path.join(folder, name) for name in shard_names]
    shards = sorted(f for f in os.listdir(folder) if f.endswith(".safetensors"))
    if not shards:
        raise FileNotFoundError(
            f"No .safetensors (or index.json) found in {folder}. "
            "Only safetensors checkpoints are supported by this converter."
        )
    return [os.path.join(folder, name) for name in shards]


def _merge_shards(shard_paths: list[str], log: Callable[[str], None]) -> dict:
    state: dict[str, "torch.Tensor"] = {}
    for path in shard_paths:
        log(f"    + {os.path.basename(path)}")
        shard = load_file(path)
        overlap = state.keys() & shard.keys()
        if overlap:
            raise ValueError(
                f"Duplicate tensor keys across shards (e.g. {sorted(overlap)[:3]}). "
                "The index.json is inconsistent."
            )
        state.update(shard)
    return state


def _cast_state(state: dict, dtype: "torch.dtype | None") -> dict:
    if dtype is None:
        return state
    out = {}
    for key, value in state.items():
        out[key] = value.to(dtype) if value.is_floating_point() else value
    return out


# ---------------------------------------------------------------------------
# Text-encoder resolution + Qwen3-VL -> ComfyUI Klein remap
# ---------------------------------------------------------------------------
def _dir_has_safetensors(p: str) -> bool:
    return os.path.isdir(p) and any(f.endswith(".safetensors") for f in os.listdir(p))


def _looks_like_text_encoder(folder: str) -> bool:
    """True if a safetensors folder's keys look like a Qwen/Llama LM."""
    try:
        from safetensors import safe_open

        index = [f for f in os.listdir(folder) if f.endswith(".safetensors.index.json")]
        if index:
            keys = json.load(open(os.path.join(folder, sorted(index)[0])))["weight_map"].keys()
        else:
            st = sorted(f for f in os.listdir(folder) if f.endswith(".safetensors"))[0]
            with safe_open(os.path.join(folder, st), framework="pt") as f:
                keys = list(f.keys())
        joined = " ".join(list(keys)[:200])
        return (
            "self_attn.q_proj" in joined
            or "layers.0.self_attn" in joined
            or "language_model" in joined
            or "embed_tokens" in joined
        )
    except Exception:
        return False


def resolve_text_encoder_dir(checkpoint_dir: str) -> str:
    """Find the folder holding the Qwen3-VL text-encoder shards within a checkpoint.

    Prefers text_encoder/, then a few conventional names, then a recursive scan for
    any LM-looking safetensors folder.
    """
    base = checkpoint_dir
    name_candidates = ["text_encoder", "text_encoder_2", "qwen3vl_4b", "qwen3vl", "qwen"]
    for nm in name_candidates:
        c = os.path.join(base, nm)
        if _dir_has_safetensors(c) and _looks_like_text_encoder(c):
            return c
    if _dir_has_safetensors(base) and _looks_like_text_encoder(base):
        return base
    for root, _dirs, files in os.walk(base):
        if any(f.endswith(".safetensors") for f in files) and _looks_like_text_encoder(root):
            return root
    raise FileNotFoundError(
        f"No Qwen3-VL text-encoder folder found under {checkpoint_dir}. "
        "If this SeFi checkpoint loads the encoder as a SEPARATE model, convert it "
        "by pointing --checkpoint at the Qwen3-VL-4B-Instruct folder, or omit "
        "text_encoder from --components."
    )


def remap_text_encoder_key(key: str) -> str | None:
    """HF Qwen3-VL key -> ComfyUI Klein key. Returns None to drop the tensor."""
    k = key
    if k.startswith("lm_head") or k == "model.lm_head.weight":
        return None  # comfy's text encoder doesn't use the LM head
    if k.startswith("text_encoder."):
        k = k[len("text_encoder."):]
    k = k.replace("model.language_model.", "model.")  # flatten Qwen3-VL nesting
    if k.startswith("model.visual."):
        k = "visual." + k[len("model.visual."):]
    return k


def _remap_text_encoder_state(state: dict, text_only: bool, log: Callable[[str], None]) -> dict:
    out: dict[str, "torch.Tensor"] = {}
    dropped = skipped_visual = 0
    for key, tensor in state.items():
        nk = remap_text_encoder_key(key)
        if nk is None:
            dropped += 1
            continue
        if nk.startswith("visual.") and text_only:
            skipped_visual += 1
            continue
        out[nk] = tensor
    n_layers = len({int(m.group(1)) for k in out if (m := re.match(r"model\.layers\.(\d+)\.", k))})
    log(f"    remapped -> {len(out)} tensors ({n_layers} LM layers); "
        f"dropped {dropped} lm_head, skipped {skipped_visual} visual")
    probe = "model.layers.0.self_attn.k_proj.weight"
    if probe not in out:
        log("    WARNING: expected key not found after remap: " + probe)
        log("    ComfyUI's CLIPLoader may not detect this as qwen3_4b. First keys:")
        for k in list(out)[:10]:
            log("      " + k)
    return out


# ---------------------------------------------------------------------------
# Per-component conversion
# ---------------------------------------------------------------------------
def convert_component(
    *,
    component: str,
    checkpoint_dir: str,
    comfy_root: str,
    out_basename: str,
    dtype_key: str,
    target_override: str | None,
    text_only: bool,
    log: Callable[[str], None],
) -> str:
    src_sub, default_target = COMPONENTS[component]

    if component == "text_encoder":
        src_folder = resolve_text_encoder_dir(checkpoint_dir)
    else:
        src_folder = os.path.join(checkpoint_dir, src_sub)

    log(f"[{component}] reading shards from {src_folder}")
    state = _merge_shards(_find_shards(src_folder), log)

    if component == "text_encoder":
        state = _remap_text_encoder_state(state, text_only, log)

    dtype = DTYPES[dtype_key]
    if dtype is None and dtype_key == "fp8_e4m3fn":
        raise RuntimeError("This torch build has no float8_e4m3fn dtype.")
    state = _cast_state(state, dtype)

    target_dir = (
        os.path.abspath(os.path.expanduser(target_override))
        if target_override
        else os.path.join(comfy_root, default_target)
    )
    os.makedirs(target_dir, exist_ok=True)
    out_path = os.path.join(target_dir, f"{out_basename}.safetensors")

    metadata = {
        "format": "pt",
        "sefi_component": component,
        "sefi_source": os.path.basename(checkpoint_dir.rstrip("/")),
        "sefi_dtype": dtype_key,
    }
    log(f"[{component}] writing {len(state)} tensors -> {out_path}")
    save_file(state, out_path, metadata=metadata)

    # Copy the component's config.json next to the weights for reference.
    src_config = os.path.join(src_folder, "config.json")
    if os.path.isfile(src_config):
        dst_config = os.path.join(target_dir, f"{out_basename}.config.json")
        with open(src_config, "r", encoding="utf-8") as fin, open(dst_config, "w", encoding="utf-8") as fout:
            fout.write(fin.read())
        log(f"[{component}] copied config -> {dst_config}")

    del state
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out_path


def _friendly_name(raw: str) -> str:
    """A repo id or path -> friendly base name. basename handles both:
    'SeFi-Image/SeFi-Image-2B-turbo' -> 'sefi-image-2b-turbo', and
    '.../models--SeFi-Image--SeFi-Image-5B-turbo' -> 'sefi-image-5b-turbo'."""
    base = os.path.basename(raw.rstrip("/"))
    if base.startswith("models--"):
        base = base.split("--")[-1]
    return base.lower()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument(
        "--checkpoint",
        help="Local SeFi diffusers checkpoint folder (or its HF snapshot path).",
    )
    src.add_argument(
        "--repo",
        help="HF repo id to locate in the local cache, e.g. "
        "'SeFi-Image/SeFi-Image-2B-turbo' or just 'SeFi-Image-1B-turbo'.",
    )
    parser.add_argument(
        "--cache-dir",
        action="append",
        default=[],
        help="Extra HF cache root(s) to search for --repo (repeatable).",
    )
    parser.add_argument(
        "--name",
        default="",
        help="Base output filename for transformer/vae. Default: checkpoint/repo name, lowercased.",
    )
    parser.add_argument(
        "--encoder-name",
        default="",
        help="Output filename for the Qwen3-VL text encoder. Default: "
        "'<name>_qwen3vl'. NOTE the encoder is NOT shared across sizes -- the 5B "
        "bundles Qwen3-VL-4B (hidden 2560), while the 1B/2B bundle smaller encoders "
        "(hidden 2048), so each size needs its own file.",
    )
    parser.add_argument(
        "--components",
        nargs="+",
        choices=list(COMPONENTS.keys()),
        default=list(COMPONENTS.keys()),
        help="Which components to convert. Default: all three.",
    )
    parser.add_argument(
        "--dtype",
        choices=list(DTYPES.keys()),
        default="keep",
        help="Cast float weights. 'keep' preserves the on-disk dtype (usually bf16).",
    )
    parser.add_argument("--text-only", action="store_true", help="Drop the Qwen3-VL vision tower (text-only Klein).")
    parser.add_argument("--comfy-root", default="", help="ComfyUI root. Default: auto-detect.")
    parser.add_argument("--diffusion-models-dir", default="", help="Override transformer output dir.")
    parser.add_argument("--text-encoders-dir", default="", help="Override text encoder output dir.")
    parser.add_argument("--vae-dir", default="", help="Override VAE output dir.")
    args = parser.parse_args()

    _init_dtypes()
    comfy_root = detect_comfy_root(args.comfy_root or None)

    try:
        if args.repo:
            checkpoint_dir = resolve_repo_to_dir(args.repo, comfy_root, args.cache_dir)
            source_label = args.repo
        else:
            checkpoint_dir = resolve_checkpoint_dir(args.checkpoint)
            source_label = args.checkpoint
    except (NotADirectoryError, FileNotFoundError) as exc:
        parser.error(str(exc))

    out_name = (args.name or _friendly_name(source_label)).lower()
    encoder_name = args.encoder_name or f"{out_name}_qwen3vl"
    names = {
        "transformer": out_name,
        "vae": f"{out_name}_vae",
        "text_encoder": encoder_name,
    }
    overrides = {
        "transformer": args.diffusion_models_dir or None,
        "text_encoder": args.text_encoders_dir or None,
        "vae": args.vae_dir or None,
    }

    def log(msg: str) -> None:
        print(msg, flush=True)

    log(f"Source checkpoint: {checkpoint_dir}")
    log(f"ComfyUI root: {comfy_root}")
    log(f"Output base name: {out_name}  (encoder: {encoder_name})")
    log(f"Components: {', '.join(args.components)}  dtype: {args.dtype}")

    written, skipped = [], []
    for component in args.components:
        try:
            path = convert_component(
                component=component,
                checkpoint_dir=checkpoint_dir,
                comfy_root=comfy_root,
                out_basename=names[component],
                dtype_key=args.dtype,
                target_override=overrides[component],
                text_only=args.text_only,
                log=log,
            )
            written.append(path)
        except FileNotFoundError as exc:
            log(f"[{component}] skipped: {exc}")
            skipped.append(component)

    log("\nDone. Wrote:")
    for path in written:
        log(f"  {path}")
    if skipped:
        log(f"Skipped (not found): {', '.join(skipped)}")


if __name__ == "__main__":
    main()
