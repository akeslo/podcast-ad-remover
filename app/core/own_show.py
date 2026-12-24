"""The show we publish ourselves.

Every other subscription is an outside feed this app downloads and cuts ads
from. This one has no outside feed: its finished episodes are handed to us, so
the feed check, the ad removal and every retry or recovery path skip it
(`source_type = 'own'`).
"""
import asyncio
import html
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import threading
import uuid
from datetime import datetime, timezone
from html.parser import HTMLParser
from urllib.parse import urlsplit
from xml.etree.ElementTree import ParseError

from defusedxml import ElementTree as DET
from defusedxml.common import DefusedXmlException

from app.core.config import settings
from app.core.models import Subscription
from app.infra.database import get_db_connection
from app.infra.repository import SubscriptionRepository

logger = logging.getLogger(__name__)

OWN_SOURCE_TYPE = "own"
OWN_URL_SCHEME = "own://"
OWN_FEED_URL = OWN_URL_SCHEME + "markets-briefing"
OWN_SLUG = "markets-briefing"
OWN_TITLE = "Markets Briefing"
OWN_DESCRIPTION = "What moved the markets and what is coming up."
COVER_NAME = "cover.png"
COVER_SOURCE = os.path.join(os.path.dirname(__file__), "..", "web", "static", f"{OWN_SLUG}.png")
OWN_RETENTION_LIMIT = 75  # about 30 days at 17 episodes a week
OWN_RETENTION_DAYS = 3  # Kes: "have it save 3 days of episodes" (2026-12-17)
# The spare voice, whatever voice the rest of the app is set to.
OWN_PIPER_MODEL = "en_US-amy-medium.onnx"
PIPER_TIMEOUT_SECONDS = 15 * 60

_save_lock = threading.Lock()   # one episode is published at a time
_voice_lock = threading.Lock()  # one Piper run at a time


class BadUpload(Exception):
    """The audio we were given cannot be published."""


def ensure_own_show() -> Subscription:
    """Return our show, creating it on first use.

    An existing row is returned as it is, so a later change such as joining
    the main feed (`in_unified = 1`) survives the next episode. Only the cover
    address is kept up to date.
    """
    from app.core.rss_gen import RSSGenerator

    _place_cover()
    # Under /audio/, not /static/: the public address asks for a site login on
    # everything except feeds and audio, and podcast apps cannot log in.
    image_url = f"{RSSGenerator()._get_base_url()}/audio/{OWN_SLUG}/{COVER_NAME}"

    repo = SubscriptionRepository()
    sub = repo.get_by_url(OWN_FEED_URL)
    if sub:
        if sub.image_url != image_url:
            with get_db_connection() as conn:
                conn.execute("UPDATE subscriptions SET image_url = ? WHERE id = ?", (image_url, sub.id))
                conn.commit()
            sub.image_url = image_url
        return sub

    with get_db_connection() as conn:
        # OR IGNORE: two first uploads at once both end up with the one row.
        conn.execute(
            """
            INSERT OR IGNORE INTO subscriptions
                (feed_url, title, slug, description, image_url, source_type,
                 retention_limit, retention_days, in_unified, remove_ads, remove_promos)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0, 0, 0)
            """,
            (OWN_FEED_URL, OWN_TITLE, OWN_SLUG, OWN_DESCRIPTION, image_url,
             OWN_SOURCE_TYPE, OWN_RETENTION_LIMIT, OWN_RETENTION_DAYS),
        )
        conn.commit()
    sub = repo.get_by_url(OWN_FEED_URL)
    if not sub:
        raise RuntimeError(f"another subscription already uses the name {OWN_SLUG}")
    return sub


def _place_cover() -> None:
    """Put the shipped cover next to the audio if it is not there."""
    target = os.path.join(settings.PODCASTS_DIR, OWN_SLUG, COVER_NAME)
    if os.path.exists(target):
        return
    os.makedirs(os.path.dirname(target), exist_ok=True)
    tmp = os.path.join(incoming_dir(), f"{uuid.uuid4().hex}.png")
    shutil.copyfile(COVER_SOURCE, tmp)
    os.replace(tmp, target)


def is_own_url(url: str) -> bool:
    return (url or "").strip().lower().startswith(OWN_URL_SCHEME)


def is_own_subscription(subscription_id: int) -> bool:
    with get_db_connection() as conn:
        return conn.execute(
            "SELECT 1 FROM subscriptions WHERE id = ? AND source_type = ?",
            (subscription_id, OWN_SOURCE_TYPE),
        ).fetchone() is not None


def is_own_episode(episode_id: int) -> bool:
    with get_db_connection() as conn:
        return conn.execute(
            "SELECT 1 FROM episodes e JOIN subscriptions s ON s.id = e.subscription_id "
            "WHERE e.id = ? AND s.source_type = ?",
            (episode_id, OWN_SOURCE_TYPE),
        ).fetchone() is not None


# --- Show notes -------------------------------------------------------------

# Characters XML 1.0 cannot carry. One of them breaks the whole feed.
_NOT_XML = re.compile("[^\t\n\r\x20-\ud7ff\ue000-\ufffd\U00010000-\U0010ffff]")


def clean_text(text: str) -> str:
    """Plain text that is safe inside a feed."""
    text = _NOT_XML.sub("", text or "")
    # The feed writer turns these two back into real CDATA markers. A space
    # splits them; removing them could join the rest into a new one.
    return text.replace("<![CDATA[", "<! [CDATA[").replace("]]>", "]] >").strip()


class _NotesCleaner(HTMLParser):
    """Keep p, br, ul, li and https links. Everything else becomes text."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.out = []
        self.open = []
        self.hidden = None  # inside <script> or <style>

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style"):
            self.hidden = tag
        elif tag == "br":
            self.out.append("<br>")
        elif tag == "a":
            href = dict(attrs).get("href") or ""
            if _is_https(href):
                self._close("a")
                self.out.append(f'<a href="{html.escape(href)}">')
                self.open.append("a")
        elif tag in ("p", "ul", "li"):
            if tag == "p" or (tag == "li" and "ul" not in self.open[self._last("li"):]):
                self._close(tag)
            self.out.append(f"<{tag}>")
            self.open.append(tag)

    def handle_endtag(self, tag):
        if tag == self.hidden:
            self.hidden = None
        else:
            self._close(tag)

    def handle_data(self, data):
        if not self.hidden:
            self.out.append(html.escape(data))

    def _last(self, tag):
        """Position of the innermost open `tag`, or the end of the list."""
        return len(self.open) - 1 - self.open[::-1].index(tag) if tag in self.open else len(self.open)

    def _close(self, tag):
        while tag in self.open:
            last = self.open.pop()
            self.out.append(f"</{last}>")
            if last == tag:
                return

    def result(self):
        self.close()
        while self.open:
            self.out.append(f"</{self.open.pop()}>")
        return "".join(self.out).strip()


def _is_https(href: str) -> bool:
    if re.search(r"\s", href):
        return False
    try:
        parts = urlsplit(href)
        return parts.scheme == "https" and bool(parts.hostname)
    except ValueError:
        return False


def clean_notes(notes: str) -> str:
    cleaner = _NotesCleaner()
    cleaner.feed(_NOT_XML.sub("", notes or ""))
    return cleaner.result()


class _NotesToText(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.out = []
        self.link = None  # (href, where its text starts)

    def handle_starttag(self, tag, attrs):
        if tag == "a":
            self.link = (dict(attrs).get("href"), len(self.out))
        else:
            self.out.append({"li": "\n- ", "br": "\n"}.get(tag, "\n\n"))

    def handle_endtag(self, tag):
        if tag == "a" and self.link:
            href, start = self.link
            if "".join(self.out[start:]).strip() != href:
                self.out.append(f" ({href})")
            self.link = None
        elif tag in ("p", "ul"):
            self.out.append("\n\n")

    def handle_data(self, data):
        self.out.append(re.sub(r"\s+", " ", data))


def notes_to_text(notes: str) -> str:
    """Cleaned notes for apps that show no HTML: "- " bullets, "text (url)" links."""
    parser = _NotesToText()
    parser.feed(notes or "")
    parser.close()
    lines = (line.strip() for line in "".join(parser.out).split("\n"))
    return clean_text(re.sub(r"\n{3,}", "\n\n", "\n".join(lines)))


# --- Audio ------------------------------------------------------------------

def probe_mp3(path: str) -> float:
    """Length in seconds. Raises BadUpload for anything that is not an MP3.

    The whitelists keep ffprobe from following a playlist or other container
    dressed up as an MP3 to files or addresses named inside it.
    """
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-protocol_whitelist", "file", "-format_whitelist", "mp3",
         "-show_entries", "format=duration:stream=codec_name", "-of", "json", path],
        capture_output=True, text=True, timeout=60,
    )
    try:
        info = json.loads(result.stdout or "{}")
        seconds = float(info["format"]["duration"])
        is_mp3 = any(s.get("codec_name") == "mp3" for s in info["streams"])
    except (KeyError, ValueError):
        raise BadUpload("not an MP3 file") from None
    if not is_mp3 or seconds <= 0:
        raise BadUpload("not an MP3 file")
    return seconds


def wav_to_mp3(wav: str, mp3: str) -> None:
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-i", wav, "-ac", "1", "-codec:a", "libmp3lame", "-b:a", "64k", mp3],
        check=True, capture_output=True, timeout=300,
    )


def _speak(script: str, upload_id: int) -> str:
    """Read the script with Piper. Returns the path of a new MP3."""
    from app.core.ai_services import AdDetector

    base = os.path.join(incoming_dir(), str(upload_id))
    wav, mp3 = base + ".wav", base + ".mp3"
    try:
        with _voice_lock:
            asyncio.run(asyncio.wait_for(
                AdDetector().generate_audio(script, wav, model=OWN_PIPER_MODEL), PIPER_TIMEOUT_SECONDS))
        wav_to_mp3(wav, mp3)
    finally:
        _remove(wav)
    return mp3


# --- Uploads ----------------------------------------------------------------

def incoming_dir() -> str:
    """Where audio waits until it is checked. Same disk as the episodes."""
    path = os.path.join(settings.DATA_DIR, "own-incoming")
    os.makedirs(path, exist_ok=True)
    return path


def _remove(path: str | None) -> None:
    if path and os.path.exists(path):
        os.remove(path)


def begin_upload(guid: str, voice: str) -> int:
    with get_db_connection() as conn:
        upload_id = conn.execute(
            "INSERT INTO own_uploads (guid, voice) VALUES (?, ?)", (guid, voice)).lastrowid
        conn.commit()
        return upload_id


def _finish_upload(upload_id: int, state: str, seconds: int | None = None) -> None:
    with get_db_connection() as conn:
        conn.execute("UPDATE own_uploads SET state = ?, seconds = ? WHERE id = ?", (state, seconds, upload_id))
        conn.commit()


def recover_uploads() -> None:
    """At startup: whatever was still saving when the app stopped has failed."""
    with get_db_connection() as conn:
        conn.execute("UPDATE own_uploads SET state = 'failed' WHERE state = 'saving'")
        conn.commit()
    folder = incoming_dir()
    for name in os.listdir(folder):
        _remove(os.path.join(folder, name))


CUSTOM = "hermit-podcasts"
PODCAST = re.compile(r"podcast-([a-z0-9]+(?:-[a-z0-9]+)*)-ep([0-9]+)")


def _custom_show(slug, title):
    from app.core.rss_gen import RSSGenerator
    from app.core.show_art import make_cover
    feed = OWN_URL_SCHEME + slug
    url = f"{RSSGenerator()._get_base_url()}/audio/{slug}/{COVER_NAME}"
    with get_db_connection() as conn:
        conn.execute("""INSERT OR IGNORE INTO subscriptions
            (feed_url,title,slug,description,image_url,source_type,retention_limit,
             retention_days,in_unified,remove_ads,remove_promos)
            VALUES (?,?,?,?,?,'own',2147483647,0,1,0,0)""",
            (feed,title,slug,"Original episodes from Hermit." if slug == CUSTOM else title,url))
        conn.execute("UPDATE subscriptions SET image_url=? WHERE feed_url=? AND image_url != ?",(url,feed,url))
        conn.commit()
    sub = SubscriptionRepository().get_by_url(feed)
    if not sub or sub.source_type != 'own' or sub.slug != slug:
        raise BadUpload("Subscription name is in use")
    make_cover(sub)
    return sub


def _route(guid, title, series_title=""):
    """Promote a one-off when another part arrives, even from older clients."""
    match = PODCAST.fullmatch(guid)
    if not match:
        return ensure_own_show()
    key, number = match.groups()
    slug = "series-" + key
    with get_db_connection() as conn:
        rows = conn.execute("""SELECT e.id,e.guid,e.title,e.local_filename,s.id AS sid,s.slug
            FROM episodes e JOIN subscriptions s ON s.id=e.subscription_id
            WHERE s.source_type='own' AND e.guid LIKE ? ORDER BY e.id""",
            ("podcast-"+key+"-ep%",)).fetchall()
    rows = [r for r in rows if r['guid'].rsplit('-ep',1)[0] == 'podcast-'+key]
    multi = series_title or number not in ('0','1') or any(
        r['guid'] != guid or r['slug'] == slug for r in rows)
    if multi:
        names = [r['title'].split(':',1)[0] for r in rows if ':' in r['title']]
        name = series_title or (names[0] if names and len(set(names)) == 1 else key.replace('-',' ').title())
        sub = _custom_show(slug,clean_text(name)[:120])
    else:
        sub = _custom_show(CUSTOM,"Hermit Podcasts")
    moved = set()
    with get_db_connection() as conn:
        for r in rows:
            if r['sid'] == sub.id:
                continue
            path = r['local_filename']
            if path and os.path.isfile(path):
                # Link before committing. Cached enclosure URLs keep working and
                # no audio bytes are copied. The old directory can age out safely.
                folder = settings.get_episode_dir(sub.slug,r['guid'])
                os.makedirs(folder,exist_ok=True)
                new = os.path.join(folder,os.path.basename(path))
                if not os.path.exists(new):
                    os.link(path,new)
                elif not os.path.samefile(path,new):
                    raise BadUpload("Audio name conflict")
                path = new
            conn.execute("UPDATE episodes SET subscription_id=?,original_url=?,local_filename=? WHERE id=?",
                         (sub.id,sub.feed_url+'/'+r['guid'],path,r['id']))
            moved.add(r['sid'])
        conn.commit()
    if moved:
        from app.core.rss_gen import RSSGenerator
        gen = RSSGenerator()
        for sid in moved | {sub.id}:
            gen.generate_feed(sid)
        gen.generate_unified_feed()
    return sub


def _reorganize():
    from app.core.rss_gen import RSSGenerator
    with get_db_connection() as conn:
        legacy = conn.execute("""SELECT e.guid,e.title FROM episodes e JOIN subscriptions s
            ON s.id=e.subscription_id WHERE s.feed_url=? AND e.guid LIKE 'podcast-%'""",
            (OWN_FEED_URL,)).fetchall()
    handled = set()
    for row in legacy:
        match = PODCAST.fullmatch(row['guid'])
        if match and match[1] not in handled:
            _route(row['guid'],row['title'])
            handled.add(match[1])
    gen = RSSGenerator()
    for sub in SubscriptionRepository().get_all():
        if sub.source_type == 'own':
            gen.generate_feed(sub.id)
    gen.generate_unified_feed()


def on_startup() -> None:
    recover_uploads()
    if SubscriptionRepository().get_by_url(OWN_FEED_URL):
        ensure_own_show()
        _reorganize()


def upload_status(guid: str) -> dict | None:
    """The latest upload of this episode, or None if there never was one."""
    with get_db_connection() as conn:
        row = conn.execute(
            "SELECT state, voice, seconds FROM own_uploads WHERE guid = ? ORDER BY id DESC LIMIT 1", (guid,)
        ).fetchone()
    if not row:
        return None
    return {"guid": guid, **dict(row), "in_feed": _in_feed(guid)}


def _in_feed(guid: str) -> bool:
    """Read from the feed file itself, which is what podcast apps get."""
    # defusedxml, not plain ElementTree: the file is written by this app, but a
    # stray DOCTYPE or entity should degrade to "not in feed", not expand.
    try:
        with get_db_connection() as conn:
            row = conn.execute("""SELECT s.slug FROM episodes e JOIN subscriptions s
                ON s.id=e.subscription_id WHERE e.guid=? AND s.source_type='own'""",(guid,)).fetchone()
        if not row:
            return False
        root = DET.parse(os.path.join(settings.FEEDS_DIR, f"{row['slug']}.xml")).getroot()
    except (OSError, ParseError, DefusedXmlException):
        return False
    return any(item.findtext("guid") == guid for item in root.iter("item"))


def save_own_episode(guid: str, title: str, pub_date: str, notes: str, script: str,
                     audio_path: str | None, upload_id: int | None = None, series_title: str = "") -> None:
    """Check the audio, or make it with Piper, then publish the episode.

    Takes over the file at `audio_path`. Nothing published changes until the
    new audio has been checked. The outcome is in `upload_status`.
    """
    if upload_id is None:
        upload_id = begin_upload(guid, "upload" if audio_path else "piper")
    try:
        if audio_path is None:
            audio_path = _speak(script, upload_id)
        seconds = round(probe_mp3(audio_path))
        with _save_lock:
            with get_db_connection() as conn:
                newer = conn.execute(
                    "SELECT 1 FROM own_uploads WHERE guid = ? AND id > ? AND state = 'ready'",
                    (guid, upload_id)).fetchone()
            if newer:
                raise BadUpload("a newer upload is already published")
            _publish(guid, title, pub_date, notes, audio_path, seconds, upload_id, series_title)
            _finish_upload(upload_id, "ready", seconds)
        logger.info(f"Published own episode {guid}")
    except Exception as e:
        logger.error(f"Own episode {guid} was not published: {type(e).__name__}: {e}")
        _finish_upload(upload_id, "failed")
    finally:
        _remove(audio_path)


def _publish(guid, title, pub_date, notes, audio_path, seconds, upload_id, series_title) -> None:
    from app.core.rss_gen import RSSGenerator

    published = datetime.fromisoformat(pub_date)
    offset = int(published.utcoffset().total_seconds() // 60)
    stored_date = published.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")

    sub = _route(guid, title, series_title)
    folder = settings.get_episode_dir(sub.slug, guid)
    os.makedirs(folder, exist_ok=True)
    # A new name per upload, so nobody downloads half old and half new audio.
    target = os.path.join(folder, f"{guid}-{upload_id}.mp3")
    size = os.path.getsize(audio_path)
    os.replace(audio_path, target)
    try:
        with get_db_connection() as conn:
            old = conn.execute("SELECT local_filename FROM episodes WHERE subscription_id = ? AND guid = ?",
                               (sub.id, guid)).fetchone()
            conn.execute(
                """
                INSERT INTO episodes
                    (subscription_id, guid, title, pub_date, pub_offset, original_url, duration,
                     description, status, progress, processed_at, local_filename, file_size)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'completed', 100, CURRENT_TIMESTAMP, ?, ?)
                ON CONFLICT(subscription_id, guid) DO UPDATE SET
                    title = excluded.title, pub_date = excluded.pub_date, pub_offset = excluded.pub_offset,
                    duration = excluded.duration, description = excluded.description,
                    status = 'completed', progress = 100, processed_at = CURRENT_TIMESTAMP,
                    local_filename = excluded.local_filename, file_size = excluded.file_size
                """,
                (sub.id, guid, clean_text(title), stored_date, offset, f"{sub.feed_url}/{guid}", seconds,
                 clean_notes(notes), target, size))
            conn.commit()
    except Exception:
        _remove(target)
        raise

    feeds = RSSGenerator()
    feeds.generate_feed(sub.id)
    feeds.generate_unified_feed()

    # Keep the replaced audio until the next upload: a phone that read the
    # feed a moment ago still asks for it.
    keep = {target, old["local_filename"] if old else None}
    for name in os.listdir(folder):
        path = os.path.join(folder, name)
        if path not in keep:
            _remove(path)


# --- Deleting by hand -------------------------------------------------------

def delete_own_episode(guid: str) -> None:
    """Remove an episode completely: row, files, upload history, both feeds.

    The site's delete button keeps the row, marked as ignored. Raises
    ValueError, with nothing changed, if it is not ours or is still saving.
    """
    from app.core.rss_gen import RSSGenerator

    with get_db_connection() as conn:
        row = conn.execute(
            "SELECT e.id, s.slug, s.id AS show_id FROM episodes e JOIN subscriptions s ON s.id = e.subscription_id "
            "WHERE s.source_type = ? AND e.guid = ?", (OWN_SOURCE_TYPE, guid)).fetchone()
        if not row:
            raise ValueError(f"{guid!r} is not an episode of our show")
        if conn.execute("SELECT 1 FROM own_uploads WHERE guid = ? AND state = 'saving'", (guid,)).fetchone():
            raise ValueError(f"{guid} is still being saved, try again in a moment")
        conn.execute("DELETE FROM episodes WHERE id = ?", (row["id"],))
        conn.execute("DELETE FROM own_uploads WHERE guid = ?", (guid,))
        conn.commit()

    feeds = RSSGenerator()
    feeds.generate_feed(row["show_id"])
    feeds.generate_unified_feed()
    # Last, so the feeds never point at audio that is already gone.
    folder = settings.get_episode_dir(row["slug"], guid)
    if os.path.isdir(folder):
        shutil.rmtree(folder)


def main(argv: list[str]) -> int:
    if len(argv) != 2 or argv[0] != "delete":
        print("usage: python -m app.core.own_show delete <guid>", file=sys.stderr)
        return 2
    try:
        delete_own_episode(argv[1])
    except ValueError as e:
        print(e, file=sys.stderr)
        return 1
    print(f"Deleted {argv[1]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
