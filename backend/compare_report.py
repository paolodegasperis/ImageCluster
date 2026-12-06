"""Offline publication of recorded Compare trials."""

from __future__ import annotations

import base64
import json
import re
from html import escape

from .compare_sessions import AGREEMENT_EXPLANATION, RATINGS, TIMING, jpeg_thumbnail, thumbnail_path

_MODEL_REFERENCES = {
    "openclip": "Ilharco et al. OpenCLIP (2021). https://doi.org/10.5281/zenodo.5143773",
    "siglip": "Zhai et al. Sigmoid Loss for Language Image Pre-Training (2023). https://arxiv.org/abs/2303.15343",
    "siglip2": "Tschannen et al. SigLIP 2 (2025). https://arxiv.org/abs/2502.14786",
    "dinov2": "Oquab et al. DINOv2 (2023). https://arxiv.org/abs/2304.07193",
}
_REDACTIONS = re.compile(
    r"""\bhf_[A-Za-z0-9]{10,}\b|(?<!\w)(?:[A-Za-z]:[\\/]|\\\\)[^\s<>"']+|"""
    r"""(?<![\w:/])/(?:[^/\s<>"']+/)+[^\s<>"']*|(?i:\bbearer\s+)[A-Za-z0-9._~+/-]+=*"""
)


def _redact(value):
    if isinstance(value, str):
        return _REDACTIONS.sub("[redacted]", value)
    if isinstance(value, dict):
        return {key: _redact(item) for key, item in value.items() if key != "local_folder"}
    if isinstance(value, list):
        return [_redact(item) for item in value]
    return value


def export_data(session):
    output = _redact(session)
    output["methodology"] = {
        "timing_intervals": TIMING,
        "agreement": AGREEMENT_EXPLANATION,
        "utility_scale": RATINGS,
        "reproducibility": "Repetition requires access to the manifest originals and the recorded checkpoints and configuration.",
        "privacy": "Local folder paths and recognizable credentials in text are redacted. Image bytes are excluded from JSON.",
    }
    return output


def _text(value):
    return escape(str(value if value is not None else "Unknown"))


def _json(value):
    return (
        "<details open><summary>Recorded data</summary><pre>" + _text(json.dumps(value, ensure_ascii=False, indent=2)) + "</pre></details>"
    )


def _thumbnail(session, image_id, size, external=False):
    if not size:
        return ""
    try:
        data = thumbnail_path(session, image_id, external=external).read_bytes()
        encoded = base64.b64encode(jpeg_thumbnail(data, size)).decode("ascii")
    except (OSError, ValueError):
        return ""
    return f'<img alt="" src="data:image/jpeg;base64,{encoded}" width="{size}">'


def _matrix(trial, labels):
    pairs = {(pair["left"], pair["right"]): pair for pair in trial["pairs"]}
    keys = list(trial["models"])
    if not pairs:
        return "<p>No valid model pairs.</p>"
    headers = "".join(f'<th scope="col">{_text(labels[key])}</th>' for key in keys)
    rows = []
    for left in keys:
        cells = []
        for right in keys:
            pair = pairs.get(tuple(sorted((left, right))))
            cell = f"{pair['common']} / {pair['overlap_percent']:.2f}% / {pair['jaccard']:.4f}" if pair else "—"
            cells.append(f"<td>{cell}</td>")
        rows.append(f'<tr><th scope="row">{_text(labels[left])}</th>{"".join(cells)}</tr>')
    return f"<table><caption>Common images / Top-K overlap / Jaccard</caption><thead><tr><th>Model</th>{headers}</tr></thead><tbody>{''.join(rows)}</tbody></table>"


def _reference(model):
    model_id = model["model_id"].removeprefix("hf-hub:")
    label = model["label"].lower()
    for prefix in ("siglip2", "siglip", "dinov2", "openclip"):
        if prefix in label.replace(" ", "") or prefix in model_id.lower():
            citation = _MODEL_REFERENCES[prefix]
            break
    else:
        citation = _MODEL_REFERENCES.get(model["provider"], "")
    checkpoint = f"https://huggingface.co/{model_id}" if re.fullmatch(r"[\w.-]+/[\w.-]+", model_id) else ""
    return " · ".join(filter(None, (citation, checkpoint)))


def _block(number, title, body):
    return f"<section><h2>{number}. {title}</h2>{body}</section>"


def _ranking(session_id, result, names, size):
    if result["status"] != "completed":
        return f"<p>{_text(result.get('message', result['status']))}</p>"
    rows = []
    for row in result["ranking"]:
        image_id = row["id"]
        thumb = _thumbnail(session_id, image_id, size)
        rows.append(
            f"<tr><td>{row['rank']}</td><td>{thumb}{_text(names[image_id])}"
            f"<br><small>{image_id}</small></td><td>{row['score']:.7f}</td></tr>"
        )
    return f"<table><thead><tr><th>Rank</th><th>Image</th><th>Cosine similarity</th></tr></thead><tbody>{''.join(rows)}</tbody></table>"


def html_report(session, size):
    session = export_data(session)
    title = _text(session["name"])
    labels = {key: model["label"] for key, model in session["models"].items()}
    entries = session["corpus"]["images"]
    names = {image["id"]: image["name"] for image in entries}
    trials, rankings, matrices, evaluations, limitations, timings = [], [], [], [], [], []
    for trial in session["trials"]:
        heading = f"<h3>{trial['task']} · {trial['id']} · {_text(trial['created_at'])}</h3>"
        if trial["image"]:
            image = trial["image"]
            query = _thumbnail(session["id"], image["id"], size, image["source"] == "external")
            query += "<p>" + _text(f"{image['source']}: {image['name']} · ID {image['id']} · SHA-256 {image['sha256']}") + "</p>"
        else:
            query = f'<p class="preserve">{_text(trial["text"])}</p><p>{_text(trial["text_protocol"])}</p>'
        treatment = {key: result["text_treatment"] for key, result in trial["results"].items() if result.get("text_treatment")}
        trials.append(
            heading + query + f'<p>Relevance criterion</p><p class="preserve">{_text(trial["criterion"])}</p>'
            f"<p>N = {trial['n']} · effective K = {trial['k']} · requested K = {trial['requested_k']}</p>"
            + _json(
                {
                    "candidate_ids": trial["candidate_ids"],
                    "models_queried": trial["models_queried"],
                    "rerun_of": trial["rerun_of"],
                    "text_treatment": treatment,
                }
            )
        )
        rankings.append(heading)
        evaluations.append(heading)
        timings.append(heading)
        limitations.append(heading + f"<p>{_text(trial['warning'])}</p>")
        minimum = f"{trial['minimum_overlap_percent']:.2f}%" if trial["k"] else "not applicable"
        matrices.append(
            heading + f"<p>{_text(trial['warning'])}</p>" + f"<p>Minimum theoretical Top-K overlap: {minimum}</p>" + _matrix(trial, labels)
        )
        for key, result in trial["results"].items():
            model_title = f"<h4>{_text(labels[key])}</h4>"
            rankings.append(model_title + _ranking(session["id"], result, names, size))
            if "evaluation" in result:
                rating = result["evaluation"]["dimensions"]["utility"]
                rating_text = ""
                if result["status"] == "completed":
                    rating_text = f"{rating}/5 · {RATINGS[rating - 1]}" if rating else "Unrated"
                evaluations.append(
                    model_title + f'<p>{_text(rating_text)}</p><p class="preserve">{_text(result["evaluation"]["notes"])}</p>'
                )
            if "seconds" in result:
                timings.append(model_title + f"<p>{result['seconds']:.4f} s</p>" + _json(result.get("runtime", {})))
        for note in trial["pair_notes"]:
            evaluations.append(
                f'<h4>{_text(" / ".join(labels[key] for key in note["models"]))}</h4><p class="preserve">{_text(note["notes"])}</p>'
            )
        limitations.append(
            _json(
                {
                    "candidate_exclusions": trial["candidate_exclusions"],
                    "model_status": {key: result.get("message", result["status"]) for key, result in trial["results"].items()},
                    "preparation_exclusions": {
                        key: result.get("preparation", {}).get("exclusions", {}) for key, result in trial["results"].items()
                    },
                }
            )
        )
    manifest = f"<p>{len(entries)} images · {_text(session['corpus']['folder'])}</p>" + _json(entries)
    models = "".join(
        f"<h3>{_text(model['label'])}</h3><p>{_text(model['description'])}</p><p>{_text(_reference(model))}</p>" + _json(model)
        for model in session["models"].values()
    )
    preparations = session["preparations"]
    performance = "".join(f"<p><strong>{_text(key)}</strong> {_text(description)}</p>" for key, description in TIMING.items())
    performance += _json(
        {
            key: {
                field: value
                for field, value in item.items()
                if field in {"status", "source", "generation_seconds", "cache_seconds", "generated_at", "prepared_at"}
            }
            for key, item in preparations.items()
        }
    )
    experiment = (
        "<p>Cosine similarity uses L2-normalized embeddings with image-ID ordering for ties. "
        "Interpret scores within their own model. T2I and I2I trials have separate matrices.</p>"
        + _json(
            {
                key: {field: value for field, value in item.items() if field not in {"ids", "exclusions", "cache_id"}}
                for key, item in preparations.items()
            }
        )
        + _json(
            {
                trial["id"]: {
                    "models": trial["models"],
                    "preparations": {
                        key: {field: value for field, value in result.get("preparation", {}).items() if field != "exclusions"}
                        for key, result in trial["results"].items()
                    },
                }
                for trial in session["trials"]
            }
        )
    )
    limits = (
        "<p>Repetition requires the original images, checkpoint versions and recorded configuration. "
        "Thumbnails are optional documentation. A tokenizer may leave truncation unobservable.</p>"
        + _json({key: item.get("exclusions", {}) for key, item in preparations.items()})
        + "".join(limitations)
    )
    sections = [
        ("Session", _json({key: session[key] for key in ("id", "name", "created_at", "imagecluster_version", "schema_version")})),
        ("Corpus and manifest", manifest),
        ("Models, capabilities and scientific references", models),
        ("Experimental and computational configuration", experiment),
        ("Computational performance", performance + "".join(timings)),
        ("Queries, relevance criteria and text treatment", "".join(trials)),
        ("Rankings", "".join(rankings)),
        ("Pairwise comparison matrices", f"<p>{AGREEMENT_EXPLANATION}</p>" + "".join(matrices)),
        ("Researcher ratings and annotations", "".join(evaluations)),
        ("Session conclusions", f'<p class="preserve">{_text(session["conclusions"])}</p>'),
        ("Errors, exclusions, warnings and limitations", limits),
    ]
    content = "".join(_block(number, label, body) for number, (label, body) in enumerate(sections, 1))
    return f"""<!doctype html><html lang="en"><meta charset="utf-8"><title>{title} — ImageCluster</title>
<style>body{{margin:2rem auto;padding:0 1rem;max-width:70rem;font:16px/1.5 system-ui;color:#172131}}
section{{margin:2rem 0}} table{{border-collapse:collapse;width:100%}} th,td{{border:1px solid #bac4d1;padding:.5rem;text-align:left}}
td img{{vertical-align:middle;margin-right:.5rem;max-height:14rem;object-fit:contain}}
pre,.preserve{{white-space:pre-wrap;overflow-wrap:anywhere}} details pre{{font-size:.8rem;background:#eef2f6;padding:.6rem}}
@media print{{tr{{break-inside:avoid}} h2,h3,h4{{break-after:avoid}} details::details-content{{content-visibility:visible}}}}
</style><main><h1>{title}</h1>{content}</main></html>"""
