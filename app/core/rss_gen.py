import fcntl
import functools
import os
import logging
import uuid
from datetime import datetime, timedelta, timezone
from email.utils import format_datetime
from xml.etree.ElementTree import Element, SubElement, tostring
from xml.dom import minidom
import html
from app.core.config import settings
from app.core.own_show import notes_to_text
from app.infra.repository import SubscriptionRepository, EpisodeRepository

logger = logging.getLogger(__name__)


def _cdata(text: str) -> str:
    """
    Wrap text in a CDATA section that survives the document-wide un-escaping
    done after tostring().

    Descriptions are written as the literal string "<![CDATA[...]]>" and the
    surrounding markers are un-escaped again at the end of generation. Without
    this, a description containing the CDATA terminator "]]>" (or the literal
    opener "<![CDATA[") closed or reopened the section early and produced
    malformed XML — which takes the *whole* feed down in every podcast client,
    not just the one episode.
    """
    safe = (text or "").replace("<![CDATA[", "")
    # Standard trick: close the section, emit "]]>" as its own escaped text,
    # then reopen. Only the outer markers are un-escaped later, so the inner
    # "]]&gt;" would survive — split it instead so no bare terminator exists.
    safe = safe.replace("]]>", "]] >")
    return f"<![CDATA[{safe}]]>"


def _rss_root(has_own: bool) -> Element:
    """The <rss> element. Only feeds with our own notes declare `content:`."""
    namespaces = {'xmlns:itunes': 'http://www.itunes.com/dtds/podcast-1.0.dtd'}
    if has_own:
        namespaces['xmlns:content'] = 'http://purl.org/rss/1.0/modules/content/'
    return Element('rss', version='2.0', **namespaces)


def _with_offset(dt: datetime, offset_minutes) -> datetime:
    """Show a stored UTC time at the offset its publisher used, same instant."""
    if offset_minutes is None:
        return dt
    return dt.replace(tzinfo=timezone.utc).astimezone(timezone(timedelta(minutes=offset_minutes)))


def _set_description(item: Element, description: str, is_own: bool) -> None:
    """Write an item's show notes.

    Our own notes are clean HTML already, so they are only escaped once, by
    the XML writer. Un-escaping them first, as outside notes need, would turn
    text like "&lt;b&gt;" back into tags. They go out as HTML and as plain
    text, for apps that show only one of the two.
    """
    element = SubElement(item, 'description')
    if is_own:
        element.text = description
        SubElement(item, 'content:encoded').text = description
        SubElement(item, 'itunes:summary').text = notes_to_text(description)
        return
    # Use CDATA for HTML support and to prevent double-escaping
    # We unescape first in case the source was already escaped in the DB
    element.text = _cdata(html.unescape(description))


def _write_atomic(path: str, text: str) -> None:
    """Replace `path` in one step, so a reader gets the old or the new feed."""
    tmp = f"{path}.{uuid.uuid4().hex}.tmp"
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def _one_at_a_time(generate):
    """Let one thread or process build feeds at a time.

    The web app and the background processor both do it. Without this, the one
    that read the database first could write last and drop a new episode.
    """
    @functools.wraps(generate)
    def locked(*args, **kwargs):
        with open(os.path.join(settings.FEEDS_DIR, ".lock"), "w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)  # released when the file closes
            return generate(*args, **kwargs)
    return locked


class RSSGenerator:
    def __init__(self):
        self.sub_repo = SubscriptionRepository()
        self.ep_repo = EpisodeRepository() # We might need a get_by_subscription method

    def _get_base_url(self) -> str:
        """Resolve the base URL for RSS feed generation.

        Returns the configured external URL if set, otherwise resolves to LAN IP
        if running on localhost, falling back to BASE_URL.
        """
        from app.core.utils import get_global_settings
        from app.core.utils import get_lan_ip
        import re

        global_settings = get_global_settings()
        external_url = global_settings.get("app_external_url")

        # Use external URL if configured
        if external_url and external_url.strip():
            return external_url.rstrip("/")

        # Otherwise resolve localhost to LAN IP if possible
        base_url = settings.BASE_URL.rstrip("/")
        if "localhost" in base_url or "127.0.0.1" in base_url:
            lan_ip = get_lan_ip()
            if lan_ip and lan_ip != "localhost":
                # Use \g<1> to avoid ambiguity when lan_ip starts with digits (e.g. "192" would be interpreted as \1192)
                base_url = re.sub(r"(https?://)(localhost|127\.0\.0\.1)", rf"\g<1>{lan_ip}", base_url)

        return base_url

    @_one_at_a_time
    def generate_feed(self, subscription_id: int):
        sub = self.sub_repo.get_by_id(subscription_id)
        if not sub:
            return

        # Get base URL from settings
        base_url = self._get_base_url()

        is_own = getattr(sub, "source_type", None) == 'own'

        # Get processed episodes
        episodes = self.ep_repo.get_processed_by_subscription(subscription_id)
            
        rss = _rss_root(is_own)
        channel = SubElement(rss, 'channel')
        
        SubElement(channel, 'title').text = sub.title if is_own else f"{sub.title} (Ad-Free)"
        
        # Build description with latest episode info
        # Build description
        description = f"Ad-free version of {sub.title}"
        if is_own:
            description = sub.description or sub.title
        elif sub.description:
            description += f"\n\n{sub.description}"
        elif episodes:
            # Fallback if no description: show latest episode
            latest = episodes[0]
            description += f"\n\nLatest: {latest['title']}"
        
        SubElement(channel, 'description').text = description
        SubElement(channel, 'link').text = base_url if is_own else sub.feed_url
        
        # Image
        if sub.image_url:
            itunes_image = SubElement(channel, 'itunes:image')
            itunes_image.set('href', sub.image_url) 

        for ep_row in episodes:
            ep = dict(ep_row)
            item = SubElement(channel, 'item')
            SubElement(item, 'title').text = ep['title']
            SubElement(item, 'guid').text = ep['guid']
            
            # PubDate
            if ep['pub_date']:
                # Ensure we have a datetime object
                dt = datetime.fromisoformat(ep['pub_date']) if isinstance(ep['pub_date'], str) else ep['pub_date']
                SubElement(item, 'pubDate').text = format_datetime(_with_offset(dt, ep.get('pub_offset')))
            
            # Duration
            if ep['duration']:
                SubElement(item, 'itunes:duration').text = str(ep['duration'])

            # Enclosure
            enclosure = SubElement(item, 'enclosure')
            # Extract relative path from PODCASTS_DIR to the local file
            # This ensures we include the podcast_slug/episode_slug/ structure
            try:
                rel_path = os.path.relpath(ep['local_filename'], settings.PODCASTS_DIR)
                if rel_path.startswith(".."):
                    raise ValueError("Path mismatch")
                # Ensure we use forward slashes for the URL
                url_path = rel_path.replace(os.sep, '/')

                # Determine media type and URL based on is_video flag
                if ep.get('is_video'):
                    url = f"{base_url}/video/{url_path}"
                    media_type = 'video/mp4'
                else:
                    url = f"{base_url}/audio/{url_path}"
                    media_type = 'audio/mpeg'
            except Exception:
                # Fallback to current (potentially broken) logic if path math fails
                filename = os.path.basename(ep['local_filename'])
                if ep.get('is_video'):
                    url = f"{base_url}/video/{sub.slug}/{filename}"
                    media_type = 'video/mp4'
                else:
                    url = f"{base_url}/audio/{sub.slug}/{filename}"
                    media_type = 'audio/mpeg'

            enclosure.set('url', url)
            enclosure.set('type', media_type)
            if ep['file_size']:
                enclosure.set('length', str(ep['file_size']))
            
            # Prioritize AI summary for description if available
            description = ep['ai_summary'] if ep.get('ai_summary') else ep['description']
            if not description and is_own:
                description = ""
            elif not description:
                description = f"Original: {ep['original_url']}\n\nProcessed by Podcast Ad Remover."
            
            _set_description(item, description, is_own)

        # Save to file - use basic tostring to avoid minidom.toprettyxml() URL corruption bug
        # minidom.toprettyxml() has a bug that corrupts URLs like "http://192" into "O2"
        xml_str = tostring(rss, encoding='unicode')
        xml_str = '<?xml version="1.0" encoding="UTF-8"?>\n' + xml_str
        xml_str = xml_str.replace('&lt;![CDATA[', '<![CDATA[').replace(']]&gt;', ']]>')
        
        output_path = os.path.join(settings.FEEDS_DIR, f"{sub.slug}.xml")
        
        _write_atomic(output_path, xml_str)
            
        return output_path

    @_one_at_a_time
    def generate_unified_feed(self):
        """Generate a single RSS feed containing all episodes from all subscriptions."""

        # Get base URL from settings
        base_url = self._get_base_url()
        


        # Query all completed episodes with subscription info
        from app.infra.database import get_db_connection
        with get_db_connection() as conn:
            episodes = conn.execute("""
                SELECT e.*, s.title as podcast_title, s.slug as podcast_slug, s.image_url as podcast_image, s.source_type as podcast_source_type
                FROM episodes e 
                JOIN subscriptions s ON e.subscription_id = s.id 
                WHERE e.status = 'completed' 
                AND COALESCE(s.in_unified, 1) = 1
                ORDER BY e.pub_date DESC
            """).fetchall()

        rss = _rss_root(any(ep['podcast_source_type'] == 'own' for ep in episodes))
        channel = SubElement(rss, 'channel')
        
        SubElement(channel, 'title').text = "Unified Feed (Ad-Free)"
        SubElement(channel, 'description').text = "All your ad-free podcasts in one place."
        SubElement(channel, 'link').text = base_url
        
        # Use custom unified feed cover image
        unified_cover_url = f"{base_url}/static/unified_feed_cover.png"
        itunes_image = SubElement(channel, 'itunes:image')
        itunes_image.set('href', unified_cover_url)

        for ep_row in episodes:
            ep = dict(ep_row)
            item = SubElement(channel, 'item')
            # Prefix title with Podcast Name
            SubElement(item, 'title').text = f"[{ep['podcast_title']}] {ep['title']}"
            SubElement(item, 'guid').text = ep['guid']
            
            if ep['pub_date']:
                dt = datetime.fromisoformat(ep['pub_date']) if isinstance(ep['pub_date'], str) else ep['pub_date']
                SubElement(item, 'pubDate').text = format_datetime(_with_offset(dt, ep.get('pub_offset')))
            
            if ep['duration']:
                SubElement(item, 'itunes:duration').text = str(ep['duration'])

            enclosure = SubElement(item, 'enclosure')
            # Construct URL using the same relative path logic
            try:
                rel_path = os.path.relpath(ep['local_filename'], settings.PODCASTS_DIR)
                if rel_path.startswith(".."):
                    raise ValueError("Path mismatch")
                url_path = rel_path.replace(os.sep, '/')

                # Determine media type and URL based on is_video flag
                if ep.get('is_video'):
                    url = f"{base_url}/video/{url_path}"
                    media_type = 'video/mp4'
                else:
                    url = f"{base_url}/audio/{url_path}"
                    media_type = 'audio/mpeg'
            except Exception:
                filename = os.path.basename(ep['local_filename'])
                if ep.get('is_video'):
                    url = f"{base_url}/video/{ep['podcast_slug']}/{filename}"
                    media_type = 'video/mp4'
                else:
                    url = f"{base_url}/audio/{ep['podcast_slug']}/{filename}"
                    media_type = 'audio/mpeg'

            enclosure.set('url', url)
            enclosure.set('type', media_type)
            if ep['file_size']:
                enclosure.set('length', str(ep['file_size']))
            
            # Prioritize AI summary for description if available
            description = ep['ai_summary'] if ep.get('ai_summary') else ep['description']
            if not description:
                description = ""
            
            # Optionally add podcast name to description as well
            if ep.get('podcast_title') and ep.get('podcast_source_type') != 'own':
                description = f"From: {ep['podcast_title']}\n\n" + description

            # Episode Artwork - Use podcast image for each item
            if ep.get('podcast_image'):
                itunes_ep_image = SubElement(item, 'itunes:image')
                itunes_ep_image.set('href', ep['podcast_image'])

            _set_description(item, description, ep.get('podcast_source_type') == 'own')

        # Save to file - use basic tostring to avoid minidom.toprettyxml() URL corruption bug
        # minidom.toprettyxml() has a bug that corrupts URLs like "http://192" into "O2"
        xml_str = tostring(rss, encoding='unicode')
        xml_str = '<?xml version="1.0" encoding="UTF-8"?>\n' + xml_str
        xml_str = xml_str.replace('&lt;![CDATA[', '<![CDATA[').replace(']]&gt;', ']]>')
        
        output_path = os.path.join(settings.FEEDS_DIR, "unified.xml")
        
        _write_atomic(output_path, xml_str)
            
        return output_path
