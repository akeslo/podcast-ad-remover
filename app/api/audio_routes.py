"""
Dynamic audio serving routes with listen tracking.
Replaces static file serving to track downloads from podcast apps.
"""
from fastapi import APIRouter, Request, HTTPException
from fastapi.responses import FileResponse, Response
from pathlib import Path
import os
import logging

from app.core.config import settings
from app.infra.repository import EpisodeRepository, SubscriptionRepository
from app.web.auth_utils import get_client_ip
from app.api.media_serving import should_count_access, is_first_byte_request

router = APIRouter()
logger = logging.getLogger(__name__)

# In-memory cache for deduplication (IP+episode -> last_access_time)
# Key: hash(IP + episode_id), Value: timestamp
_listen_cache: dict[str, float] = {}
DEDUPE_WINDOW_SECONDS = 2 * 60 * 60  # 2 hours


def _should_count_listen(ip: str, episode_id: int) -> bool:
    """Check if this request should count as a new listen (deduplication)."""
    return should_count_access(_listen_cache, ip, episode_id, DEDUPE_WINDOW_SECONDS)


_is_first_byte_request = is_first_byte_request


@router.get("/audio/{path:path}")
async def serve_audio(path: str, request: Request):
    """
    Serve audio files dynamically with listen tracking.
    
    Path format: {subscription_slug}/{episode_guid}/{filename}
    or: {subscription_slug}/{filename}
    """
    # A cached feed may still name the original show after promotion.
    parts = path.split("/")
    if len(parts)==3 and parts[0] in ("markets-briefing","hermit-podcasts") and parts[1].startswith("podcast-"):
        from app.infra.database import get_db_connection
        with get_db_connection() as conn:
            current = conn.execute("""SELECT s.slug,e.status FROM episodes e JOIN subscriptions s
                ON s.id=e.subscription_id WHERE s.source_type='own' AND e.guid=?""",(parts[1],)).fetchone()
        if not current or current["status"] != "completed":
            raise HTTPException(404)
        path = "/".join([current["slug"],*parts[1:]])
    # Build full file path
    file_path = Path(settings.PODCASTS_DIR) / path

    # Security: ensure the resolved path is within PODCASTS_DIR - checked
    # before any filesystem probe (exists()/is_file()) touches the
    # unvalidated path, so a traversal attempt never gets to run against the
    # filesystem at all.
    try:
        file_path.resolve().relative_to(Path(settings.PODCASTS_DIR).resolve())
    except ValueError:
        raise HTTPException(status_code=403, detail="Access denied")

    if not file_path.exists():
        logger.warning(f"Audio file not found: {file_path}")
        raise HTTPException(status_code=404, detail="Audio file not found")

    if not file_path.is_file():
        raise HTTPException(status_code=404, detail="Not a file")

    # Track listen if this is a first-byte request
    if _is_first_byte_request(request):
        try:
            # Try to find episode by path
            ep_repo = EpisodeRepository()
            sub_repo = SubscriptionRepository()
            
            # Parse path to extract subscription slug and filename
            path_parts = path.split("/")
            if len(path_parts) >= 1:
                subscription_slug = path_parts[0]
                filename = path_parts[-1]
                
                # Find subscription
                sub = sub_repo.get_by_slug(subscription_slug)
                if sub:
                    # Find episode by filename
                    episode = ep_repo.get_by_subscription_and_filename(sub.id, filename)
                    if episode:
                        # Get client IP (respects TRUST_PROXY_HEADERS same as auth_utils'
                        # other callers, so an un-proxied caller can't spoof X-Forwarded-For
                        # to reset another listener's dedup window)
                        client_ip = get_client_ip(request, settings.TRUST_PROXY_HEADERS)

                        # Deduplicated listen count
                        if _should_count_listen(client_ip, episode.id):
                            ep_repo.increment_listen_count(episode.id)
                            logger.info(f"Tracked listen: episode={episode.id} ({filename}), IP={client_ip}")
                        else:
                            logger.debug(f"Deduplicated listen: episode={episode.id}, IP={client_ip}")
        except Exception as e:
            logger.error(f"Error tracking listen: {e}")
            # Don't fail the request if tracking fails
    
    # Determine media type
    media_type = "audio/mpeg"
    if file_path.suffix.lower() == ".m4a":
        media_type = "audio/mp4"
    elif file_path.suffix.lower() == ".ogg":
        media_type = "audio/ogg"
    elif file_path.suffix.lower() == ".wav":
        media_type = "audio/wav"
    elif file_path.suffix.lower() == ".png":
        media_type = "image/png"  # the cover of our own show
    
    # Use FileResponse which handles Range requests automatically. Explicit
    # inline disposition - see video_routes.py's serve_video for why.
    return FileResponse(
        path=file_path,
        media_type=media_type,
        filename=file_path.name,
        content_disposition_type="inline"
    )
