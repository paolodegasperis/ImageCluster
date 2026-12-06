"""Local Compare sessions, separate from projection and Explore caches."""

from __future__ import annotations

import hashlib
import io
import json
import logging
import platform
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import replace
from datetime import datetime
from functools import lru_cache
from importlib.metadata import PackageNotFoundError, version
from itertools import combinations
from pathlib import Path
from uuid import uuid4

import numpy as np
from PIL import Image, ImageOps

from .app_config import get as config_get
from .compare_metrics import agreement, cosine_rank, selection_bounds, unit_vectors
from .encoders.base import encode_images, encode_texts
from .encoders.model_cache import isolated
from .encoders.observations import _observation
from .encoders.registry import MODEL_REGISTRY
from .image_scan import scan_images
from .runtime_dirs import IMG_DIR, ROOT
from .version import __version__

STORE = ROOT / ".compare"
SCHEMA_VERSION = 1
METRIC = "cosine similarity"
AGREEMENT_EXPLANATION = (
    "Overlap and Jaccard measure how many images the selections share, regardless of rank. "
    "Relevance and usefulness are assessed separately by the researcher."
)
TIMING = {
    "generation": "Elapsed time inside the image encoder, including checkpoint loading and preprocessing, with a fresh in-memory model cache.",
    "cache": "Elapsed time to load and validate the on-disk embedding matrix and image index.",
    "query": "Elapsed time for query vector acquisition, including any checkpoint loading, plus reading the candidate rows and ranking.",
}
RATINGS = ["No utility", "Limited utility", "Partial utility", "High utility", "Fully meets the research needs"]

_logger = logging.getLogger(__name__)
_lock = threading.RLock()
_worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="compare")
_jobs = {}


def now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(f".{uuid4().hex}.tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def folder_path(folder):
    root = IMG_DIR.resolve()
    supplied = Path(folder)
    path = (root / supplied).resolve()
    if (not supplied.is_absolute() and not path.is_relative_to(root)) or not path.is_dir():
        raise ValueError("Choose an existing local image folder.")
    return path


def corpus_files(folder):
    return [path for path in scan_images(folder) if path.resolve().is_relative_to(folder)]


def model_details(key):
    spec = MODEL_REGISTRY[key]
    model = spec.to_public_dict()
    model["tasks"] = [
        task
        for task, supported in (
            ("T2I", spec.supports_image_embedding and spec.supports_text_embedding and spec.supports_text_search),
            ("I2I", spec.supports_image_embedding),
        )
        if supported
    ]
    model["cosine_compatible"] = bool(spec.supports_image_embedding)
    model["image_preprocessing"] = f"Native {spec.provider} image pipeline"
    model["text_policy"] = (
        f"Registered native prompt: {spec.text_prompt_name}" if spec.text_prompt_name else "Original text and native tokenization"
    )
    if spec.text_query_prefix:
        model["text_policy"] += f" · Prefix {spec.text_query_prefix!r}"
    return model


def model_keys(keys, minimum):
    keys = list(dict.fromkeys(keys))
    if len(keys) < minimum or any(key not in MODEL_REGISTRY for key in keys):
        raise ValueError(f"Select at least {minimum} distinct models from the registry.")
    return keys


def jpeg_thumbnail(data, size):
    with Image.open(io.BytesIO(data)) as source:
        image = ImageOps.exif_transpose(source)
        image.thumbnail((size, size))
        stream = io.BytesIO()
        image.convert("RGB").save(stream, "JPEG", quality=85)
        return stream.getvalue()


def _manifest(session_id, folder):
    images = []
    for path in corpus_files(folder):
        name = path.relative_to(folder).as_posix()
        entry = {"id": digest(name.encode()), "name": name, "sha256": None}
        try:
            data = path.read_bytes()
            entry["sha256"] = digest(data)
            thumbnail = jpeg_thumbnail(data, 320)
            path_to_thumb = STORE / session_id / "thumbnails" / f"{entry['id']}.jpg"
            path_to_thumb.parent.mkdir(parents=True, exist_ok=True)
            path_to_thumb.write_bytes(thumbnail)
        except (OSError, ValueError, Image.DecompressionBombError):
            entry["excluded"] = "Could not read or decode the image."
        images.append(entry)
    return images


def create(name, folder, keys):
    keys = model_keys(keys, 2)
    root = folder_path(folder)
    session_id = uuid4().hex
    images = _manifest(session_id, root)
    if not images:
        raise ValueError("The chosen folder has no supported images.")
    session = {
        "id": session_id,
        "name": name,
        "created_at": now(),
        "schema_version": SCHEMA_VERSION,
        "imagecluster_version": __version__,
        "similarity_metric": METRIC,
        "corpus": {
            "folder": root.relative_to(IMG_DIR.resolve()).as_posix() if root.is_relative_to(IMG_DIR.resolve()) else root.name,
            "local_folder": str(root),
            "images": images,
        },
        "models": {key: model_details(key) for key in keys},
        "preparations": {},
        "trials": [],
        "conclusions": "",
    }
    write(STORE / session_id / "session.json", session)
    return session


def load(session_id):
    path = STORE / session_id / "session.json"
    if not path.is_file():
        raise FileNotFoundError("Session not found.")
    session = read(path)
    if session["schema_version"] != SCHEMA_VERSION:
        raise ValueError("Unsupported Compare session schema.")
    return session


def list_sessions():
    sessions = []
    for path in STORE.glob("*/session.json"):
        try:
            session = load(path.parent.name)
        except (ValueError, KeyError, OSError):
            continue
        sessions.append({key: session[key] for key in ("id", "name", "created_at")})
    return sorted(sessions, key=lambda session: session["created_at"], reverse=True)


def state(session_id):
    with _lock:
        return {"session": load(session_id), "job": deepcopy(_jobs.get(session_id))}


def job_state(session_id):
    with _lock:
        return deepcopy(_jobs.get(session_id))


def submit(session_id, operation, *args):
    with _lock:
        session = load(session_id)
        if _busy(session_id):
            raise ValueError("This session already has an operation in progress.")
        keys = args[0]["models"] if operation is run_trial else args[0]
        _jobs[session_id] = {
            "status": "queued",
            "models": {key: {"status": "queued"} for key in keys},
            "operation": operation.__name__,
            "phase": "Waiting for the local worker",
        }
        _worker.submit(_run, session, operation, args)


def _busy(session_id):
    return _jobs.get(session_id, {}).get("status") in {"queued", "running"}


def _run(session, operation, args):
    session_id = session["id"]
    with _lock:
        _jobs[session_id].update(status="running", phase="Starting operation")
    try:
        operation(session, *args)
        _phase(session, "Saving session")
        write(STORE / session_id / "session.json", session)
    except Exception as exc:
        _logger.exception("Compare operation failed")
        with _lock:
            _jobs[session_id].update(
                status="error", error=str(exc) if isinstance(exc, ValueError) else "See the local server log for details."
            )
    else:
        with _lock:
            _jobs[session_id]["status"] = "completed"


def _phase(session, message):
    with _lock:
        _jobs[session["id"]]["phase"] = message


def _progress(session, key, **data):
    with _lock:
        _jobs[session["id"]]["models"].setdefault(key, {}).update(data)


@lru_cache(maxsize=64)
def _packages(spec):
    packages = {}
    aliases = {
        "open_clip": "open-clip-torch",
        "sentence_transformers": "sentence-transformers",
        "huggingface_hub": "huggingface-hub",
        "qwen_vl_utils": "qwen-vl-utils",
    }
    processing = {"numpy", "pillow"}
    if "torch" in spec.requires:
        processing.update(("torchvision", "huggingface-hub"))
    if "transformers" in spec.requires:
        processing.update(("tokenizers", "sentencepiece", "protobuf"))
    for package in sorted({aliases.get(item, item) for item in spec.requires} | processing):
        try:
            packages[package] = version(package)
        except PackageNotFoundError:
            packages[package] = None
    return packages


def _runtime(spec, observation):
    record = {
        "python": platform.python_version(),
        "system": platform.system(),
        "hardware": platform.processor() or platform.machine(),
        "packages": _packages(spec),
        "device": "cpu" if spec.provider == "visual_features" else None,
        "precision": None,
        **observation,
    }
    if spec.provider != "visual_features":
        import torch

        device = record["device"] or ""
        record.update(torch=torch.__version__, cuda=torch.version.cuda, hip=torch.version.hip)
        record["mps_runtime"] = platform.mac_ver()[0] if device == "mps" else None
        if device.startswith("cuda"):
            record["hardware"] = torch.cuda.get_device_name(device)
            record["backend"] = "ROCm" if torch.version.hip else "CUDA"
        elif device == "mps":
            record["backend"] = "MPS"
    return record


def _verified_paths(session):
    folder = folder_path(session["corpus"].get("local_folder", session["corpus"]["folder"]))
    paths, excluded = {}, {}
    for entry in session["corpus"]["images"]:
        path = folder / entry["name"]
        reason = entry.get("excluded")
        if not reason:
            try:
                if not path.resolve().is_relative_to(folder) or digest(path.read_bytes()) != entry["sha256"]:
                    reason = "Image differs from the original manifest."
            except OSError:
                reason = "Original image is no longer readable."
        if reason:
            excluded[entry["id"]] = reason
        else:
            paths[path] = entry["id"]
    return paths, excluded


def _load_index(cache_id):
    folder = STORE / "indexes" / cache_id
    metadata = read(folder / "index.json")
    vectors = np.load(folder / "vectors.npy", mmap_mode="r", allow_pickle=False)
    if vectors.shape != (len(metadata["ids"]), metadata["dimensions"]) or not metadata["ids"]:
        raise ValueError("Compare index rows do not match its embedding matrix.")
    return metadata, vectors


def _cached_checkpoint_revision(spec):
    """Resolve locally known revisions without fetching anything."""
    model_id = spec.model_id.removeprefix("hf-hub:")
    asset = "config.json"
    try:
        if spec.provider == "openclip":
            from open_clip import get_pretrained_cfg

            model_id = get_pretrained_cfg(spec.model_id, spec.pretrained).get("hf_hub", "").rstrip("/")
            asset = "open_clip_config.json"
        elif spec.provider == "openclip_hf_hub":
            asset = "open_clip_config.json"
        if "/" not in model_id or spec.provider in {"imagebind", "visual_features"}:
            return None
        from huggingface_hub import try_to_load_from_cache

        # Some OpenCLIP checkpoints cache the weights without a model JSON.
        for filename in (asset, "open_clip_model.safetensors", "open_clip_pytorch_model.bin"):
            cached = try_to_load_from_cache(model_id, filename, revision=spec.revision or None)
            if isinstance(cached, str) and Path(cached).parent.parent.name == "snapshots":
                return Path(cached).parent.name
    except (ImportError, OSError, ValueError):
        return None
    return None


def _device_configuration(spec):
    if spec.provider == "visual_features":
        return {"device": "cpu"}
    import torch

    if torch.cuda.is_available():
        return {"device": "cuda", "hardware": torch.cuda.get_device_name(), "cuda": torch.version.cuda, "hip": torch.version.hip}
    if (
        spec.provider not in {"openclip", "openclip_hf_hub", "imagebind"}
        and getattr(torch.backends, "mps", None) is not None
        and torch.backends.mps.is_available()
    ):
        return {"device": "mps", "macos": platform.mac_ver()[0]}
    return {"device": "cpu", "hardware": platform.processor() or platform.machine()}


def _configuration(spec, model):
    return {
        "model": model,
        "device_configuration": _device_configuration(spec) if model["available"] else None,
        "python": platform.python_version(),
        "packages": _packages(spec),
        "imagecluster_version": __version__,
        "schema": SCHEMA_VERSION,
        "batch_size": min(spec.recommended_batch_size, spec.max_image_batch_size or spec.recommended_batch_size),
        "batch_retry": bool(config_get("debug.batch_retry", True)),
    }


def _index(session, key, model, verified):
    spec = MODEL_REGISTRY[key]
    configuration = _configuration(spec, model)
    identity = {field: model[field] for field in ("key", "provider", "model_id", "pretrained", "revision", "trust_remote_code")}
    local_revision = _cached_checkpoint_revision(spec)
    # Pin a cached SentenceTransformer repository snapshot for this encode, just
    # as a later query pins the snapshot recorded by the resulting index.
    pinned = (spec.revision or local_revision) if spec.provider == "sentence_transformers" else None
    if pinned:
        spec = replace(spec, revision=pinned)
    cache_config = {**configuration, "model": identity, "local_checkpoint_revision": local_revision}

    def cache_key():
        # Hash by relative image identity and content; filesystem location can change.
        return digest(json.dumps([session["corpus"]["images"], cache_config], sort_keys=True).encode())

    cache_id = cache_key()
    _progress(session, key, message="Checking embedding cache", done=None, total=None)
    start = time.perf_counter()
    try:
        metadata, vectors = _load_index(cache_id)
        del vectors
    except (OSError, ValueError, KeyError):
        pass
    else:
        return {
            **metadata,
            "status": "completed",
            "cache_id": cache_id,
            "source": "cache",
            "cache_seconds": time.perf_counter() - start,
            "prepared_at": now(),
        }
    paths, exclusions = verified
    if not paths:
        return {"status": "error", "error": "No original images are available for encoding.", "exclusions": exclusions}
    if not model["available"] or not model["cosine_compatible"]:
        return {"status": "error", "error": "Model unavailable or incompatible with cosine image retrieval.", "exclusions": exclusions}

    def progress(done, total, message):
        _progress(session, key, done=done, total=total, message=message)

    _progress(
        session, key, message="Preparing image encoder" if spec.provider == "visual_features" else "Loading model and image processor"
    )
    observation = {}
    token = _observation.set(observation)
    try:
        with isolated():
            start = time.perf_counter()
            vectors, encoded = encode_images(list(paths), spec, configuration["batch_size"], progress)
            generation = time.perf_counter() - start
    finally:
        _observation.reset(token)
    _progress(session, key, message="Validating embeddings and saving index", done=None, total=None)
    cache_config["local_checkpoint_revision"] = pinned or _cached_checkpoint_revision(spec)
    cache_id = cache_key()
    if pinned:
        observation["resolved_revision"] = pinned
    elif not observation.get("resolved_revision"):
        observation["resolved_revision"] = cache_config["local_checkpoint_revision"] or spec.revision or None
    vector_dtype = str(vectors.dtype)
    unit, valid = unit_vectors(vectors)
    if len(encoded) != len(valid) or len(set(encoded)) != len(encoded):
        raise ValueError("Encoder returned an inconsistent image index.")
    after, changed = _verified_paths(session)
    excluded = {**exclusions, **changed}
    encoded_set = set(encoded)
    for path, image_id in paths.items():
        if path not in encoded_set:
            excluded[image_id] = "Encoder skipped the image during preprocessing or inference."
    keep = []
    ids = []
    for i, path in enumerate(np.asarray(encoded, dtype=object)[valid]):
        if path in after:
            keep.append(i)
            ids.append(paths[path])
    for path, ok in zip(encoded, valid, strict=True):
        if not ok:
            excluded[paths[path]] = "Nonfinite or zero-norm embedding."
    if not ids:
        return {"status": "error", "error": "No valid cosine embeddings remain.", "exclusions": excluded}
    metadata = {
        "ids": ids,
        "dimensions": int(unit.shape[1]),
        "exclusions": excluded,
        "configuration": configuration,
        "runtime": _runtime(spec, observation),
        "generation_seconds": generation,
        "vector_dtype": vector_dtype,
        "index_dtype": str(unit.dtype),
        "generated_at": now(),
    }
    # Missing or changed originals are recoverable. Keep partial indexes local to
    # their preparation so they cannot mask repaired originals in another session.
    if set(paths) != set(after):
        cache_id = uuid4().hex
    if set(exclusions) - {entry["id"] for entry in session["corpus"]["images"] if entry.get("excluded")}:
        cache_id = uuid4().hex
    directory = STORE / "indexes" / cache_id
    directory.mkdir(parents=True, exist_ok=True)
    temporary = directory / f"{uuid4().hex}.tmp"
    with temporary.open("wb") as stream:
        np.save(stream, unit[keep], allow_pickle=False)
    temporary.replace(directory / "vectors.npy")
    write(directory / "index.json", metadata)
    return {**metadata, "status": "completed", "cache_id": cache_id, "source": "generation", "prepared_at": now()}


def prepare(session, keys):
    _phase(session, "Preparing model indexes")
    keys = model_keys(keys, 1)
    verified = None
    for key in keys:
        model = model_details(key)
        session["models"][key] = model
        current = session["preparations"].get(key, {})
        if current.get("status") == "completed":
            try:
                _load_index(current["cache_id"])
            except (OSError, KeyError, ValueError):
                pass
            else:
                _progress(session, key, status="completed", source="existing")
                continue
        _progress(session, key, status="running", message="Checking corpus files")
        try:
            if verified is None:
                # A session remains usable from cache even if originals were moved.
                try:
                    verified = _verified_paths(session)
                except ValueError:
                    verified = ({}, {entry["id"]: "Original corpus folder is unavailable." for entry in session["corpus"]["images"]})
            prepared = _index(session, key, model, verified)
        except Exception as exc:
            _logger.exception("Compare preparation failed for %s", key)
            prepared = {
                "status": "error",
                "error": f"Image encoding failed ({type(exc).__name__}).",
                "exclusions": verified[1] if verified else {},
            }
        session["preparations"][key] = prepared
        _progress(session, key, status=prepared["status"], source=prepared.get("source"))
        write(STORE / session["id"] / "session.json", session)


def _visual_query(session, request, trial_id):
    entries = {entry["id"]: entry for entry in session["corpus"]["images"]}
    if request["image_id"]:
        entry = entries.get(request["image_id"])
        if entry is None:
            raise ValueError("Selected query image is outside the corpus.")
        return {**entry, "source": "corpus"}, None
    if request["repeat_image_from"]:
        original = next((trial for trial in session["trials"] if trial["id"] == request["repeat_image_from"]), None)
        if not original or not original.get("image") or original["image"]["source"] != "external":
            raise ValueError("The previous trial has no external query image.")
        image = original["image"]
        return image, STORE / session["id"] / "queries" / image["id"]
    import base64
    import binascii

    try:
        data = base64.b64decode(request["external_data"], validate=True)
        thumbnail = jpeg_thumbnail(data, 320)
    except (binascii.Error, ValueError, OSError, Image.DecompressionBombError) as exc:
        raise ValueError("The external query must be a readable image.") from exc
    name = request["external_name"].replace("\\", "/").rsplit("/", 1)[-1]
    folder = STORE / session["id"] / "queries"
    folder.mkdir(parents=True, exist_ok=True)
    file = folder / trial_id
    file.write_bytes(data)
    file.with_suffix(".jpg").write_bytes(thumbnail)
    return {"id": trial_id, "source": "external", "name": name, "sha256": digest(data)}, file


class CheckpointMismatch(ValueError):
    """An index and query refer to different checkpoint versions."""


def _query_vector(trial, key, prepared, file, positions, vectors, observation):
    image = trial["image"]
    spec = MODEL_REGISTRY[key]
    original = trial["text"]
    if image and image["source"] == "corpus":
        image_id = image["id"]
        if image_id not in positions:
            raise ValueError("The corpus query image has no valid embedding for this model.")
        vector = np.array(vectors[positions[image_id] : positions[image_id] + 1])
        return vector, {"source": "corpus_index", "device": "cpu"}, None

    revision = prepared["runtime"].get("resolved_revision")
    prepared_model = prepared.get("configuration", {}).get("model", {})
    if any(field in prepared_model and prepared_model[field] != getattr(spec, field) for field in ("provider", "model_id", "pretrained")):
        raise CheckpointMismatch("The recorded corpus index belongs to a different checkpoint.")
    pinned = revision if spec.provider == "sentence_transformers" else None
    if pinned:
        spec = replace(spec, revision=pinned)
    token = _observation.set(observation)
    try:
        with isolated():
            if image:
                vector, encoded = encode_images([file], spec, 1)
                if encoded != [file]:
                    raise ValueError("The model could not encode the external query image.")
            else:
                vector = encode_texts([original], spec, 1)
    finally:
        _observation.reset(token)
    if pinned:
        observation["resolved_revision"] = pinned
    elif not observation.get("resolved_revision"):
        observation["resolved_revision"] = _cached_checkpoint_revision(spec) or spec.revision or None
    runtime = _runtime(spec, observation)
    text = runtime.pop("text", None)
    if text is not None:
        text["original"] = original
    if revision and runtime.get("resolved_revision") != revision:
        raise CheckpointMismatch("Query and corpus encoder checkpoint revisions differ.")
    return vector, {"source": "fresh_encoder", **runtime}, text


def run_trial(session, request):
    _phase(session, "Preparing the query")
    kind = request["task"]
    trial_id = uuid4().hex
    trial = {
        "id": trial_id,
        "created_at": now(),
        "task": kind,
        "text": request["text"] if kind == "T2I" else None,
        "criterion": request["criterion"],
        "requested_k": request["top_k"],
        "similarity_metric": METRIC,
        "models": deepcopy({key: model for key, model in session["models"].items() if key in MODEL_REGISTRY}),
        "results": {},
        "rerun_of": request["rerun_of"],
        "pair_notes": [],
        "selected_models": request["models"],
    }
    image, file = _visual_query(session, request, trial_id) if kind == "I2I" else (None, None)
    trial["image"] = image
    omitted = set()
    if image:
        omitted = {
            entry["id"]
            for entry in session["corpus"]["images"]
            if entry["id"] == image["id"] or (image["sha256"] and entry["sha256"] == image["sha256"])
        }
    _phase(session, "Encoding query in each model")
    working = {}
    attempted = []
    for key, model in trial["models"].items():
        result = trial["results"][key] = {
            "status": "unsupported",
            "ranking": [],
            "evaluation": {"dimensions": {"utility": None}, "notes": ""},
        }
        if kind not in model["tasks"]:
            result["message"] = "Query not supported"
            if key in request["models"]:
                _progress(session, key, status="unsupported")
            continue
        if key not in request["models"]:
            result.update(status="not_selected", message="Not selected for this trial")
            continue
        prepared = session["preparations"].get(key, {})
        result["preparation"] = {field: value for field, value in prepared.items() if field not in {"ids", "cache_id"}}
        if prepared.get("status") != "completed":
            result.update(status="error", message="The model has no completed corpus index.")
            _progress(session, key, status="error")
            continue
        query_stage = "Reading saved image embedding" if image and image["source"] == "corpus" else "Loading encoder and embedding query"
        _progress(session, key, status="running", message=query_stage)
        attempted.append(key)
        start = time.perf_counter()
        observation = {}
        try:
            index, vectors = _load_index(prepared["cache_id"])
            positions = {image_id: i for i, image_id in enumerate(index["ids"])}
            vector, runtime, treatment = _query_vector(trial, key, prepared, file, positions, vectors, observation)
            result.update(runtime=runtime, text_treatment=treatment)
            _, valid = unit_vectors(vector)
            if len(valid) != 1 or not valid[0] or vector.shape[1] != vectors.shape[1]:
                result["message"] = "Query vector is invalid or incompatible with cosine retrieval."
                raise ValueError(result["message"])
            working[key] = (vector, positions, prepared["cache_id"])
            _progress(session, key, status="encoded", message="Waiting for the shared candidate corpus")
        except Exception as exc:
            _logger.exception("Compare query failed for %s", key)
            if observation.get("text"):
                result["text_treatment"] = {"original": trial["text"], **observation["text"]}
            error = str(exc) if isinstance(exc, CheckpointMismatch) else f"Query processing failed ({type(exc).__name__})."
            if (
                isinstance(exc, OSError)
                and MODEL_REGISTRY[key].provider == "sentence_transformers"
                and prepared["runtime"].get("resolved_revision")
            ):
                error = "Could not load the checkpoint revision recorded in this corpus index. See the local log for details."
            result.update(status="error", message=result.get("message", error))
            _progress(session, key, status="error")
        finally:
            result["seconds"] = time.perf_counter() - start

    _phase(session, "Finding the shared candidate corpus")
    original = {entry["id"] for entry in session["corpus"]["images"]}
    candidates = sorted(original.difference(omitted).intersection(*(set(item[1]) for item in working.values()))) if working else []
    trial.update(selection_bounds(request["top_k"], len(candidates)))
    trial["candidate_ids"] = candidates
    candidate_set = set(candidates)
    trial["candidate_exclusions"] = {
        image_id: "Query image or identical content"
        if image_id in omitted
        else "No compatible model completed query encoding"
        if not working
        else "Missing or invalid in: " + ", ".join(key for key, item in working.items() if image_id not in item[1])
        for image_id in sorted(original - candidate_set)
    }
    trial["models_queried"] = attempted
    _phase(session, "Ranking images")
    for key, (vector, positions, cache_id) in working.items():
        _progress(session, key, status="running", message="Ranking candidates by cosine similarity")
        result = trial["results"][key]
        start = time.perf_counter()
        try:
            if not candidates:
                raise ValueError("No common valid images remain after query exclusions.")
            _, vectors = _load_index(cache_id)
            ranking = cosine_rank(candidates, vectors[[positions[image_id] for image_id in candidates]], vector, trial["k"])
            result.update(status="completed", ranking=ranking)
        except (OSError, ValueError, IndexError):
            result.update(status="error", message="No ranking could be completed on the common candidate corpus.")
        finally:
            result["seconds"] += time.perf_counter() - start
        _progress(session, key, status=result["status"])
    _phase(session, "Calculating pairwise agreement")
    complete = [key for key, result in trial["results"].items() if result["status"] == "completed"]
    trial["pairs"] = []
    for left, right in combinations(sorted(complete), 2):
        metrics = agreement(trial["results"][left]["ranking"], trial["results"][right]["ranking"], trial["k"])
        if metrics is not None:
            trial["pairs"].append({"left": left, "right": right, **metrics})
    treatments = [trial["results"][key].get("text_treatment") for key in complete]
    if kind == "T2I":
        trial["text_protocol"] = (
            "Model-specific text adaptations"
            if any(item and item["effective"] != trial["text"] for item in treatments)
            else "Same original text, native tokenization per model"
        )
    session["trials"].append(trial)


def update_evaluation(session_id, data):
    with _lock:
        if _busy(session_id):
            raise ValueError("Wait for the current operation to finish.")
        session = load(session_id)
        if data["conclusions"] is not None:
            session["conclusions"] = data["conclusions"]
        else:
            trial = next((item for item in session["trials"] if item["id"] == data["trial_id"]), None)
            if trial is None:
                raise ValueError("Trial not found.")
            if data["pair"]:
                pair = sorted(data["pair"])
                if not any([item["left"], item["right"]] == pair for item in trial["pairs"]):
                    raise ValueError("The chosen model pair has no valid comparison.")
                trial["pair_notes"] = [note for note in trial["pair_notes"] if note["models"] != pair]
                trial["pair_notes"].append({"models": pair, "notes": data["notes"]})
            else:
                result = trial["results"].get(data["model"], {})
                if not result:
                    raise ValueError("Model result not found.")
                if data["utility"] is not None and result["status"] != "completed":
                    raise ValueError("Only completed results can be rated.")
                result.setdefault("evaluation", {"dimensions": {"utility": None}, "notes": ""})
                result["evaluation"]["dimensions"]["utility"] = data["utility"]
                result["evaluation"]["notes"] = data["notes"]
        write(STORE / session_id / "session.json", session)
        return session


def thumbnail_path(session_id, image_id, *, external=False):
    return STORE / session_id / ("queries" if external else "thumbnails") / f"{image_id}.jpg"
