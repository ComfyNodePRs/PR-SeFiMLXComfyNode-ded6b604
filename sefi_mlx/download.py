"""Gated Hugging Face download + diffusers-shard loading for SeFi checkpoints.

SeFi repos are gated (CC-BY-NC): you must accept the license on the model page
and provide an HF token (node input, or HF_TOKEN / HUGGINGFACE_HUB_TOKEN env, or
a cached ``huggingface-cli login``)."""

from __future__ import annotations

import glob
import os


def snapshot(repo_id: str, token: str = "", cache_dir: str | None = None,
             allow_patterns=None) -> str:
    """Download (or reuse cached) the repo snapshot; return the local dir.

    Raises a helpful error if the repo is gated and access/token is missing."""
    from huggingface_hub import snapshot_download
    from huggingface_hub.utils import GatedRepoError, HfHubHTTPError

    tok = token.strip() or os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")
    try:
        return snapshot_download(
            repo_id=repo_id, token=tok or None, cache_dir=cache_dir,
            allow_patterns=allow_patterns,
        )
    except GatedRepoError as e:
        raise RuntimeError(
            f"'{repo_id}' is gated. Accept the license at "
            f"https://huggingface.co/{repo_id} (CC-BY-NC, non-commercial) while "
            "logged in, then provide a token via the node's hf_token input or the "
            "HF_TOKEN env var.") from e
    except HfHubHTTPError as e:
        if "401" in str(e) or "403" in str(e):
            raise RuntimeError(
                f"Not authorized for '{repo_id}'. Provide a valid HF token with "
                "access to this gated repo (hf_token input / HF_TOKEN env).") from e
        raise


def load_transformer_state_dict(snapshot_dir: str) -> dict:
    """Merge the diffusers ``transformer/`` safetensors shards into one dict."""
    from safetensors.torch import load_file

    tdir = os.path.join(snapshot_dir, "transformer")
    if not os.path.isdir(tdir):
        # some repos keep the DiT at the root
        tdir = snapshot_dir
    shards = sorted(glob.glob(os.path.join(tdir, "*.safetensors")))
    if not shards:
        raise FileNotFoundError(f"No transformer safetensors under {tdir}")
    sd: dict = {}
    for shard in shards:
        part = load_file(shard)
        sd.update(part)
        del part
    return sd


def find_component_dir(snapshot_dir: str, name: str) -> str | None:
    d = os.path.join(snapshot_dir, name)
    return d if os.path.isdir(d) else None
