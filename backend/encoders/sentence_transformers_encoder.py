"""Encoder for multimodal embedding models exposed through the Sentence-Transformers
API (``SentenceTransformer(model_id).encode(...)``).

Used for models that are not standard CLIP ``get_image_features`` checkpoints, e.g.
Qwen3-VL-Embedding and Jina Embeddings v5 Omni. Both load via SentenceTransformer
(usually with ``trust_remote_code=True``) and produce image and text embeddings in a
shared space through ``model.encode``.

`sentence-transformers` is an optional dependency: models using this provider are
reported as unavailable (and disabled in the UI) until it is installed, mirroring the
ImageBind pattern.
"""
from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
from PIL import Image

from ..config_store import apply_hf_token_to_environment
from .model_cache import get_or_load
from .observations import metadata, observe_model, observe_text
from .registry import ModelSpec, missing_requirements

# Loaded models are cached per process (shared LRU in model_cache) so image encoding and
# a later text search do not reload a multi-GB checkpoint twice.


def _select_device() -> str:
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _model_kwargs(spec: ModelSpec) -> dict:
    kwargs: dict = {}
    # Jina v5 Omni expects a default task for retrieval-style embeddings.
    if "jina" in spec.model_id.lower():
        kwargs["default_task"] = "retrieval"
    # See the note in transformers_encoder._load_model: Transformers 5 honours the
    # saved dtype, and a bfloat16 checkpoint on CPU returns vectors whose norms
    # miss unity by enough to matter here.
    if _select_device() == "cpu":
        kwargs["dtype"] = "float32"
    return kwargs


def _load_model(spec: ModelSpec):
    def loader():
        missing = missing_requirements(spec)
        if missing:
            raise RuntimeError(f"{spec.label} requires {', '.join(missing)}. See Install additional models in the README.")
        kwargs = {"trust_remote_code": spec.trust_remote_code}
        if spec.minimum_free_cuda_gib:
            import torch

            if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
                raise RuntimeError(f"{spec.label} requires a CUDA GPU with BF16 support and at least {spec.minimum_free_cuda_gib} GiB of free VRAM.")
            free_bytes, _ = torch.cuda.mem_get_info()
            if free_bytes < spec.minimum_free_cuda_gib * 1024**3:
                raise RuntimeError(
                    f"{spec.label} requires at least {spec.minimum_free_cuda_gib} GiB of free VRAM "
                    f"before loading. Available: {free_bytes / 1024**3:.1f} GiB. Free GPU memory or select the 2B model."
                )
            kwargs["device"] = "cuda"
        apply_hf_token_to_environment()
        from sentence_transformers import SentenceTransformer

        model_kwargs = _model_kwargs(spec)
        if spec.revision:
            kwargs["revision"] = spec.revision
        if model_kwargs:
            kwargs["model_kwargs"] = model_kwargs
        return SentenceTransformer(spec.model_id, **kwargs)

    model = get_or_load(f"sentence-transformers|{spec.model_id}|{spec.revision}", loader)
    observe_model(model)
    return model


def _encode(model, items, batch_size: int, prompt_name: str = "") -> np.ndarray:
    kwargs = {}
    # Only pass a prompt the model actually declares: Sentence-Transformers raises
    # on an unknown prompt name, and a model without prompts must keep working.
    if prompt_name and prompt_name in (getattr(model, "prompts", None) or {}):
        kwargs["prompt_name"] = prompt_name
    emb = model.encode(
        items,
        batch_size=max(1, batch_size),
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
        **kwargs,
    )
    out = np.asarray(emb, dtype="float32")
    # The library normalized in the model's own dtype; redo it in float32 so a
    # half-precision checkpoint still yields unit-norm vectors. See the note in
    # transformers_encoder._normalize.
    norms = np.linalg.norm(out, axis=-1, keepdims=True)
    return np.divide(out, np.where(norms > 0, norms, 1.0)).astype("float32")


def encode_with_sentence_transformers(
    image_paths: list[Path],
    spec: ModelSpec,
    batch_size: int,
    progress: Callable[[int, int, str], None] | None = None,
) -> tuple[np.ndarray, list[Path]]:
    from torch import OutOfMemoryError

    model = _load_model(spec)
    if spec.max_image_batch_size is not None:
        batch_size = min(batch_size, spec.max_image_batch_size)
    vectors: list[np.ndarray] = []
    encoded_paths: list[Path] = []
    skipped: list[str] = []
    total = len(image_paths)

    for start in range(0, total, batch_size):
        batch_paths = image_paths[start:start + batch_size]
        done = min(start + len(batch_paths), total)
        if progress:
            progress(start, total, f"Encoding {start + 1}-{done} of {total} images with {spec.family}")

        images = []
        valid: list[Path] = []
        for path in batch_paths:
            try:
                images.append(Image.open(path).convert("RGB"))
                valid.append(path)
            except Exception as exc:
                skipped.append(f"{path.name}: image read failed: {exc}")
        if not images:
            continue
        try:
            arr = _encode(model, images, len(images))
        except OutOfMemoryError as exc:
            raise RuntimeError(f"{spec.label} ran out of device memory. Free memory, lower the batch size or choose a smaller model.") from exc
        except Exception:
            # Resilience: retry image-by-image so one bad file/batch does not fail the job.
            arrs = []
            valids = []
            for path, image in zip(valid, images, strict=True):
                try:
                    arrs.append(_encode(model, [image], 1))
                    valids.append(path)
                except OutOfMemoryError as exc:
                    raise RuntimeError(f"{spec.label} ran out of device memory. Free memory or choose a smaller model.") from exc
                except Exception as one_exc:
                    skipped.append(f"{path.name}: embedding failed: {one_exc}")
            if not arrs:
                continue
            arr = np.vstack(arrs)
            valid = valids
        vectors.append(arr)
        encoded_paths.extend(valid)
        if progress:
            progress(done, total, f"Encoded {done} of {total} images with {spec.family}")

    if not vectors:
        details = "\n".join(skipped[:20])
        raise RuntimeError("No valid images could be encoded." + (f" Details:\n{details}" if details else ""))
    return np.vstack(vectors).astype("float32"), encoded_paths


def encode_texts_with_sentence_transformers(texts: list[str], spec: ModelSpec, batch_size: int = 32) -> np.ndarray:
    if not texts:
        raise RuntimeError("No text queries were provided.")
    model = _load_model(spec)
    if metadata() is not None:
        prompts = getattr(model, "prompts", None) or {}
        prompt_name = spec.text_prompt_name if spec.text_prompt_name in prompts else ""
        prefix = prompts.get(prompt_name, "")
        if spec.text_query_prefix and prefix != spec.text_query_prefix:
            raise RuntimeError("The checkpoint's native query prefix differs from the declared Compare protocol.")
        observe_text(getattr(model, "tokenizer", None), [prefix + text for text in texts],
                     policy="Native SentenceTransformer.encode", limit=getattr(model, "max_seq_length", None),
                     prefix=prefix)
        metadata()["text"]["prompt_name"] = prompt_name
        if not prompt_name and getattr(model, "default_prompt_name", None):
            model.default_prompt_name = None
    return _encode(model, list(texts), batch_size, prompt_name=spec.text_prompt_name)
