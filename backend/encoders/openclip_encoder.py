from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
from PIL import Image

from ..config_store import apply_hf_token_to_environment
from .model_cache import get_or_load
from .observations import metadata, observe_model, observe_text
from .registry import ModelSpec


def _select_device() -> str:
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def _load_bundle(spec: ModelSpec, device: str) -> dict:
    """Load model, preprocessing transform and tokenizer once, then cache them.

    Cached as a single bundle keyed by checkpoint and device: text search and
    image encoding share the same weights, so loading them apart would double the
    resident memory for no benefit.
    """
    cache_key = f"openclip|{spec.model_id}|{spec.pretrained}|{device}"

    def loader() -> dict:
        import open_clip

        apply_hf_token_to_environment()
        if spec.provider == "openclip_hf_hub" or spec.model_id.startswith("hf-hub:"):
            model, _, preprocess = open_clip.create_model_and_transforms(spec.model_id)
        else:
            model, _, preprocess = open_clip.create_model_and_transforms(spec.model_id, pretrained=spec.pretrained or None)
        model = model.to(device).eval()
        try:
            tokenizer = open_clip.get_tokenizer(spec.model_id)
        except Exception:
            # Image-only use still works without a tokenizer; text search reports
            # the failure when it actually needs one.
            tokenizer = None
        return {"model": model, "preprocess": preprocess, "tokenizer": tokenizer}

    bundle = get_or_load(cache_key, loader)
    observe_model(bundle["model"])
    return bundle


def encode_with_openclip(
    image_paths: list[Path],
    spec: ModelSpec,
    batch_size: int,
    progress: Callable[[int, int, str], None] | None = None,
) -> tuple[np.ndarray, list[Path]]:
    import torch

    device = _select_device()
    bundle = _load_bundle(spec, device)
    model = bundle["model"]
    preprocess = bundle["preprocess"]

    vectors: list[np.ndarray] = []
    encoded_paths: list[Path] = []
    total = len(image_paths)
    with torch.no_grad():
        for start in range(0, total, batch_size):
            batch_paths = image_paths[start:start + batch_size]
            tensors = []
            valid = []
            for path in batch_paths:
                try:
                    image = Image.open(path).convert("RGB")
                    tensors.append(preprocess(image))
                    valid.append(path)
                except Exception:
                    continue
            if tensors:
                batch = torch.stack(tensors).to(device)
                emb = model.encode_image(batch)
                emb = emb / emb.norm(dim=-1, keepdim=True).clamp_min(1e-12)
                vectors.append(emb.detach().cpu().numpy())
                encoded_paths.extend(valid)
            done = min(start + len(batch_paths), total)
            if progress:
                progress(done, total, f"Encoded {done} of {total} images with {spec.family}")

    if not vectors:
        raise RuntimeError("No valid images could be encoded.")
    return np.vstack(vectors).astype("float32"), encoded_paths


def _zero_pad_after_eot(tokens):
    """Blank everything after the end-of-text token in each row.

    Some checkpoints ship a Hugging Face tokenizer that pads with the
    end-of-text id repeated to the end of the context, where OpenCLIP's own
    tokenizer pads with zeros. Most text towers ignore the difference. The
    MobileCLIP2 S2 and S4 towers do not: fed the repeated padding they return
    almost the same vector for every query - measured pairwise similarity 0.95
    between unrelated sentences, against 0.50 once the padding is blanked - so
    text search silently degrades to noise while the images keep encoding
    correctly.

    OpenCLIP locates the end of a caption with ``argmax``, which makes the
    end-of-text id the largest in the row by construction; everything past it is
    padding whatever the tokenizer chose to put there. Rows that are already
    zero-padded, or that fill the whole context, are left untouched.
    """
    import torch

    if not isinstance(tokens, torch.Tensor) or tokens.ndim != 2:
        return tokens
    cleaned = tokens.clone()
    for row in cleaned:
        end = int(torch.argmax(row).item())
        if end + 1 < row.shape[0]:
            row[end + 1:] = 0
    return cleaned


def encode_texts_with_openclip(texts: list[str], spec: ModelSpec, batch_size: int = 32) -> np.ndarray:
    import torch

    if not texts:
        raise RuntimeError("No text queries were provided.")

    device = _select_device()
    bundle = _load_bundle(spec, device)
    model = bundle["model"]
    tokenizer = bundle["tokenizer"]
    if tokenizer is None:
        raise RuntimeError(
            f"No OpenCLIP tokenizer is available for '{spec.label}' ({spec.model_id}), "
            "so text search is not possible with this checkpoint."
        )

    vectors: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            batch_texts = texts[start:start + batch_size]
            if metadata() is not None:
                limit = getattr(tokenizer, "context_length", None)
                truncated = None
                if type(tokenizer).__name__ == "SimpleTokenizer" and limit:
                    truncated = any(len(tokenizer.encode(text)) + 2 > limit for text in batch_texts)
                observe_text(tokenizer, batch_texts, policy="Native OpenCLIP tokenizer and zero padding after EOT",
                             limit=limit, truncated=truncated)
            tokens = _zero_pad_after_eot(tokenizer(batch_texts)).to(device)
            emb = model.encode_text(tokens)
            emb = emb / emb.norm(dim=-1, keepdim=True).clamp_min(1e-12)
            vectors.append(emb.detach().cpu().numpy())

    return np.vstack(vectors).astype("float32")
