"""Strict checkpoint resolution and loading utilities for panoramic Omni-Scene* evaluation."""

import os
import os.path as osp
import re
import warnings

import torch


def resolve_checkpoint_path(ckpt=None, load_from=None, output_dir=None) -> str:
    """Resolve checkpoint path from --ckpt or (--output-dir, --load-from)."""
    if ckpt:
        if not osp.exists(ckpt):
            raise FileNotFoundError(f"Checkpoint path specified via --ckpt does not exist: {ckpt}")
        return ckpt

    if load_from:
        if osp.exists(load_from):
            return load_from
        if output_dir:
            joined = osp.join(output_dir, load_from)
            if osp.exists(joined):
                return joined
            raise FileNotFoundError(
                f"Checkpoint specified via --load-from not found at '{load_from}' or '{joined}'."
            )
        raise FileNotFoundError(f"Checkpoint specified via --load-from does not exist: {load_from}")

    raise ValueError(
        "No checkpoint specified. Pass --ckpt /path/to/checkpoint_dir (or model.safetensors), "
        "or pass --output-dir <dir> --load-from <checkpoint-step>."
    )


def parse_checkpoint_tag(ckpt_path: str) -> str:
    """Derive an output subdirectory tag from the checkpoint basename only.

    Avoids splitting parent directories that contain hyphens (e.g. 'Omni-Scene').
    """
    norm = osp.normpath(ckpt_path)
    is_weight_file = osp.isfile(norm) or osp.splitext(norm)[1].lower() in (
        ".safetensors", ".bin", ".pt", ".pth", ".ckpt"
    )
    name = osp.basename(osp.dirname(norm)) if is_weight_file else osp.basename(norm)
    if not name:
        return "eval"
    if "-" in name:
        tail = name.split("-")[-1]
        if tail.isdigit():
            return tail
    sanitized = re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("_")
    return sanitized or "eval"


def resolve_weights_file(ckpt_path: str) -> str:
    """Locate the weights file given a checkpoint directory or direct weights file."""
    if osp.isfile(ckpt_path):
        return ckpt_path
    if osp.isdir(ckpt_path):
        for candidate in ("model.safetensors", "pytorch_model.bin"):
            cand_path = osp.join(ckpt_path, candidate)
            if osp.isfile(cand_path):
                return cand_path
        raise FileNotFoundError(
            f"Checkpoint directory '{ckpt_path}' does not contain 'model.safetensors' or 'pytorch_model.bin'."
        )
    raise FileNotFoundError(f"Checkpoint path does not exist: {ckpt_path}")


def _load_raw_state_dict(weights_file: str) -> dict:
    if weights_file.endswith(".safetensors"):
        from safetensors.torch import load_file
        state_dict = load_file(weights_file, device="cpu")
    else:
        state_dict = torch.load(weights_file, map_location="cpu")

    if isinstance(state_dict, dict):
        if "state_dict" in state_dict and isinstance(state_dict["state_dict"], dict):
            state_dict = state_dict["state_dict"]
        elif "model" in state_dict and isinstance(state_dict["model"], dict):
            state_dict = state_dict["model"]

    if not isinstance(state_dict, dict):
        raise RuntimeError(f"Expected a state_dict mapping in '{weights_file}', got {type(state_dict).__name__}.")

    if state_dict and all(k.startswith("module.") for k in state_dict.keys()):
        state_dict = {k[len("module."):]: v for k, v in state_dict.items()}
    return state_dict


def load_checkpoint_strict(model, ckpt_path: str, allow_partial: bool = False) -> dict:
    """Load checkpoint into ``model`` and fail loudly on any key or shape mismatch."""
    weights_file = resolve_weights_file(ckpt_path)
    ckpt_sd = _load_raw_state_dict(weights_file)
    model_sd = model.state_dict()

    missing_keys = sorted(k for k in model_sd if k not in ckpt_sd)
    unexpected_keys = sorted(k for k in ckpt_sd if k not in model_sd)
    shape_mismatches = sorted(
        (k, tuple(ckpt_sd[k].shape), tuple(model_sd[k].shape))
        for k in model_sd
        if k in ckpt_sd and tuple(ckpt_sd[k].shape) != tuple(model_sd[k].shape)
    )

    if (missing_keys or unexpected_keys or shape_mismatches) and not allow_partial:
        parts = [f"Strict checkpoint load failed for '{weights_file}':"]
        if missing_keys:
            parts.append(f"  missing_keys ({len(missing_keys)}): {missing_keys[:10]}")
        if unexpected_keys:
            parts.append(f"  unexpected_keys ({len(unexpected_keys)}): {unexpected_keys[:10]}")
        if shape_mismatches:
            parts.append(f"  shape_mismatches ({len(shape_mismatches)}): {shape_mismatches[:10]}")
        parts.append("Pass --allow-partial-load only if you intentionally want partial weight loading.")
        raise RuntimeError("\n".join(parts))

    if allow_partial and (missing_keys or unexpected_keys or shape_mismatches):
        warnings.warn(
            f"Partial checkpoint load (--allow-partial-load) from '{weights_file}': "
            f"missing={len(missing_keys)}, unexpected={len(unexpected_keys)}, shape_mismatch={len(shape_mismatches)}.",
            RuntimeWarning,
            stacklevel=2,
        )
        mismatched_names = {k for k, _, _ in shape_mismatches}
        filtered_sd = {
            k: v for k, v in ckpt_sd.items()
            if k in model_sd and k not in mismatched_names
        }
        model.load_state_dict(filtered_sd, strict=False)
        loaded_count = len(filtered_sd)
    else:
        model.load_state_dict(ckpt_sd, strict=True)
        loaded_count = len(model_sd)

    return {
        "weights_file": weights_file,
        "loaded": loaded_count,
        "total_model_keys": len(model_sd),
        "missing": len(missing_keys),
        "unexpected": len(unexpected_keys),
        "shape_mismatch": len(shape_mismatches),
    }
