"""Upload and status routes for the episodes we publish ourselves.

No site login here: the caller is our dashboard, with a bearer key of its own.
The routes answer on the home address only, see `is_home_request`.
"""
import asyncio
import hmac
import os
import re
import shutil
import uuid
from datetime import datetime, timezone

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse
from starlette.background import BackgroundTask
from starlette.datastructures import UploadFile
from starlette.formparsers import MultiPartException, MultiPartParser

from app.core.config import settings
from app.core.own_show import begin_upload, clean_text, incoming_dir, save_own_episode, upload_status
from app.web.auth_utils import is_home_request

router = APIRouter()

MAX_AUDIO_BYTES = 40 * 1024 * 1024
MAX_FIELD_BYTES = 256 * 1024
MAX_FIELDS = 8
# Two shapes: the Markets briefing's dated slots, and any /podcast episode as
# podcast-<slug>-ep<N>, where the slug is kebab-case lowercase words and N the
# episode number (same pattern as hermit-kit's podcast skill, PR 441).
GUID = re.compile(
    r"markets-[0-9]{4}-[0-9]{2}-[0-9]{2}-(am|mid|pm|week|ahead)(-r[0-9])?"
    r"|podcast-[a-z0-9]+(?:-[a-z0-9]+)*-ep[0-9]+"
)


class _TooLarge(MultiPartException):
    """A MultiPartException, so the parser closes its temp files."""


def _refusal(request: Request) -> JSONResponse | None:
    """The answer for a caller who may not use these routes, else None."""
    if not is_home_request(request):
        return _error(404, "Not Found")
    key = (settings.OWN_EPISODE_KEY or "").strip()
    if not key:
        return _error(503, "OWN_EPISODE_KEY is not set")
    sent = request.headers.get("authorization", "")
    if not hmac.compare_digest(sent.encode("utf-8"), f"Bearer {key}".encode("utf-8")):
        return _error(401, "Wrong or missing key")
    return None


def _error(status_code: int, detail: str) -> JSONResponse:
    return JSONResponse({"detail": detail}, status_code=status_code)


async def _limited(request: Request):
    """The body, cut off as soon as it is larger than any valid upload."""
    limit = MAX_AUDIO_BYTES + MAX_FIELDS * MAX_FIELD_BYTES
    received = 0
    async for chunk in request.stream():
        received += len(chunk)
        if received > limit:
            raise _TooLarge("Upload is too large")
        yield chunk


def _problem(form) -> str | None:
    """What is wrong with the fields, or None."""
    for name in ("guid", "title", "pub_date", "notes", "script"):
        if not isinstance(form.get(name), str):
            return f"{name} is missing"
    series = form.get("series_title", "")
    if not isinstance(series, str) or len(series)>120 or (series and not form["guid"].startswith("podcast-")):
        return "invalid series title"
    if len(form["guid"])>180 or not GUID.fullmatch(form["guid"]):
        return "guid is not valid"
    if not clean_text(form["title"]) or not form["script"].strip():
        return "title or script is empty"
    try:
        when = datetime.fromisoformat(form["pub_date"])
        if when.tzinfo is None:
            return "pub_date has no time zone"
        when.astimezone(timezone.utc)
    except (ValueError, OverflowError):
        return "pub_date is not valid"
    audio = form.get("audio")
    if audio is not None and not (isinstance(audio, UploadFile) and audio.size):
        # Never read as "no audio": that would quietly change the voice.
        return "audio is empty"
    return None


@router.post("/own-episodes")
async def upload_own_episode(request: Request):
    # The body is read by hand: declared form fields would be parsed, in full,
    # before any of these checks ran.
    refusal = _refusal(request)
    if refusal:
        return refusal
    if not request.headers.get("content-type", "").lower().startswith("multipart/form-data"):
        return _error(422, "Send multipart/form-data")
    try:
        form = await MultiPartParser(
            request.headers, _limited(request),
            max_files=1, max_fields=MAX_FIELDS, max_part_size=MAX_FIELD_BYTES,
        ).parse()
    except _TooLarge as e:
        return _error(413, e.message)
    except (MultiPartException, KeyError):
        return _error(422, "The form could not be read")

    try:
        problem = _problem(form)
        if problem:
            return _error(422, problem)
        audio = form.get("audio")
        audio_path = None
        if audio is not None:
            if audio.size > MAX_AUDIO_BYTES:
                return _error(413, "Upload is too large")
            audio_path = os.path.join(incoming_dir(), f"{uuid.uuid4().hex}.mp3")
            await asyncio.to_thread(_copy, audio.file, audio_path)
    finally:
        await form.close()

    guid = form["guid"]
    upload_id = begin_upload(guid, "upload" if audio_path else "piper")
    return JSONResponse(
        {"guid": guid, "state": "saving"}, status_code=202,
        background=BackgroundTask(
            save_own_episode, guid, form["title"], form["pub_date"], form["notes"], form["script"],
            audio_path, upload_id=upload_id, series_title=clean_text(form.get("series_title",""))))


def _copy(source, path: str) -> None:
    source.seek(0)
    with open(path, "wb") as target:
        shutil.copyfileobj(source, target)


@router.get("/own-episodes/{guid}")
async def own_episode_status(guid: str, request: Request):
    refusal = _refusal(request)
    if refusal:
        return refusal
    return upload_status(guid) or _error(404, "Not Found")
