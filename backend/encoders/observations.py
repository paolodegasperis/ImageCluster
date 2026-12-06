"""Opt-in observations for the native encoders used by Compare."""

from contextvars import ContextVar

_observation = ContextVar("compare_encoder_observation", default=None)


def metadata():
    return _observation.get()


def observe_model(model):
    record = metadata()
    if record is None:
        return
    parameter = next(model.parameters(), None)
    if parameter is not None:
        record.update(device=str(parameter.device), precision=str(parameter.dtype))
    config = getattr(model, "config", None)
    revision = getattr(config, "_commit_hash", None)
    if revision:
        record["resolved_revision"] = revision


def observe_text(tokenizer, texts, *, policy, limit=None, prefix="", truncated=None):
    record = metadata()
    if record is None:
        return
    tokenizer = getattr(tokenizer, "tokenizer", tokenizer)
    limit = limit or getattr(tokenizer, "model_max_length", None)
    if not isinstance(limit, int) or limit >= 10**9:
        limit = None
    if truncated is None and limit and callable(getattr(tokenizer, "encode", None)):
        try:
            lengths = [len(tokenizer.encode(text, truncation=False)) for text in texts]
            truncated = any(length > limit for length in lengths)
        except (TypeError, ValueError, RuntimeError):
            pass
    record["text"] = {
        "effective": texts[0],
        "prefix": prefix,
        "tokenizer": type(tokenizer).__name__,
        "context_tokens": limit,
        "preprocessing": policy,
        "truncated": truncated,
    }
