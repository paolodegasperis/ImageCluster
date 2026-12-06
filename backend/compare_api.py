"""HTTP entry points for local multimodel evaluation."""

from __future__ import annotations

from typing import Annotated, Literal

from fastapi import APIRouter, HTTPException, Path, Query
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field

from . import compare_sessions as sessions
from .compare_report import export_data, html_report
from .encoders.registry import MODEL_REGISTRY
from .image_scan import list_image_folders
from .runtime_dirs import IMG_DIR

router = APIRouter(prefix="/api/compare")
SessionID = Annotated[str, Path(pattern=r"^[a-f0-9]{32}$")]


class CreateSession(BaseModel):
    name: str = Field(min_length=1, max_length=250)
    folder: str = Field(default=".", max_length=4096)
    models: list[str] = Field(min_length=2, max_length=100)


class PrepareSession(BaseModel):
    models: list[str] = Field(min_length=1, max_length=100)


class Trial(BaseModel):
    task: Literal["T2I", "I2I"]
    text: str = Field(default="", max_length=50000)
    image_id: str = ""
    repeat_image_from: str = ""
    external_name: str = Field(default="", max_length=255)
    external_data: str = Field(default="", max_length=44_739_244)
    criterion: str = Field(default="", max_length=20000)
    top_k: int = Field(default=10, ge=1)
    models: list[str] = Field(min_length=1, max_length=100)
    rerun_of: str | None = None


class Evaluation(BaseModel):
    trial_id: str = ""
    model: str = ""
    pair: list[str] = Field(default_factory=list, max_length=2)
    utility: int | None = Field(default=None, ge=1, le=5)
    notes: str = Field(default="", max_length=50000)
    conclusions: str | None = Field(default=None, max_length=50000)


def _call(operation, *args):
    try:
        return operation(*args)
    except FileNotFoundError as exc:
        raise HTTPException(404, "Session or asset not found.") from exc
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@router.get("/options")
def options():
    return {
        "models": [sessions.model_details(key) for key in MODEL_REGISTRY],
        "folders": list_image_folders(IMG_DIR),
        "agreement_explanation": sessions.AGREEMENT_EXPLANATION,
        "timing_intervals": sessions.TIMING,
        "ratings": sessions.RATINGS,
    }


@router.get("/scan")
def scan(folder: str = Query(".", max_length=4096)):
    root = _call(sessions.folder_path, folder)
    return {"count": len(sessions.corpus_files(root))}


@router.get("/sessions")
def list_sessions():
    return sessions.list_sessions()


@router.post("/sessions", status_code=201)
def create_session(request: CreateSession):
    if not request.name.strip():
        raise HTTPException(400, "Enter a session name.")
    return _call(sessions.create, request.name.strip(), request.folder, request.models)


@router.get("/sessions/{session_id}")
def get_session(session_id: SessionID):
    return _call(sessions.state, session_id)


@router.get("/sessions/{session_id}/progress")
def progress(session_id: SessionID):
    return sessions.job_state(session_id)


@router.post("/sessions/{session_id}/prepare", status_code=202)
def prepare(session_id: SessionID, request: PrepareSession):
    keys = _call(sessions.model_keys, request.models, 1)
    _call(sessions.submit, session_id, sessions.prepare, keys)
    return {"accepted": True}


@router.post("/sessions/{session_id}/trials", status_code=202)
def trial(session_id: SessionID, request: Trial):
    session = _call(sessions.load, session_id)
    if not set(request.models) <= session["models"].keys() & MODEL_REGISTRY.keys():
        raise HTTPException(400, "Choose models from this session.")
    if request.rerun_of and not any(item["id"] == request.rerun_of for item in session["trials"]):
        raise HTTPException(400, "The original trial was not found.")
    if request.task == "T2I" and not request.text.strip():
        raise HTTPException(400, "Enter a text query.")
    if request.task == "I2I" and sum(map(bool, (request.image_id, request.external_data, request.repeat_image_from))) != 1:
        raise HTTPException(400, "Select a single corpus or external query image.")
    _call(sessions.submit, session_id, sessions.run_trial, request.model_dump())
    return {"accepted": True}


@router.patch("/sessions/{session_id}/evaluation")
def evaluate(session_id: SessionID, request: Evaluation):
    return _call(sessions.update_evaluation, session_id, request.model_dump())


@router.get("/sessions/{session_id}/thumbnail/{image_id}")
def thumbnail(session_id: SessionID, image_id: Annotated[str, Path(pattern=r"^(?:[a-f0-9]{32}|[a-f0-9]{64})$")], external: bool = False):
    path = sessions.thumbnail_path(session_id, image_id, external=external)
    if not path.is_file():
        raise HTTPException(404, "Thumbnail unavailable.")
    return FileResponse(path, media_type="image/jpeg")


@router.get("/sessions/{session_id}/export")
def export(session_id: SessionID, format: Literal["html", "json"] = "html", thumbnails: Literal["none", "reduced", "standard"] = "none"):
    import json

    session = _call(sessions.load, session_id)
    if format == "json":
        content = json.dumps(export_data(session), ensure_ascii=False, indent=2, allow_nan=False)
        media_type = "application/json"
    else:
        content = html_report(session, {"none": 0, "reduced": 96, "standard": 240}[thumbnails])
        media_type = "text/html"
    return Response(
        content, media_type=media_type, headers={"Content-Disposition": f'attachment; filename="imagecluster-{session_id}.{format}"'}
    )
