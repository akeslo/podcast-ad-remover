import faster_whisper
from google import genai
import json
import logging
import asyncio
import os
import sys
from typing import List, Dict
from app.core.config import settings
import httpx

logger = logging.getLogger(__name__)

# Minimum silence between consecutive transcript segments before the ad
# prompt renders an explicit "no transcribed speech" marker line.
GAP_MARKER_SECONDS = 8.0

# The AI summary is spoken ahead of the episode and must stay at 15-20 s.
# Measured with the app's Piper voice (en_US-amy-medium): 170-174 words/min,
# i.e. 40 words = 14 s and 50 words = 17 s. 45 words is about 16 s, which keeps
# 20 s out of reach even for a voice that speaks 30% slower.
MAX_SUMMARY_WORDS = 45
SUMMARY_LENGTH_RULE = (
    "\n\nLENGTH LIMIT (strict): the whole summary is read aloud and must take "
    "15 seconds. Use at most 40 words in total, in one or two short sentences. "
    "Plain text only: no bullets, lists, headings or markdown. Anything over "
    "45 words is cut off."
)


def limit_summary_words(text: str, max_words: int = MAX_SUMMARY_WORDS) -> str:
    """Hard cap for the spoken summary, whatever the model returned.

    Keeps at most max_words words, ending at the last full sentence inside the
    limit when that keeps a reasonable amount of text, else at the limit."""
    words = (text or "").split()
    if len(words) <= max_words:
        return " ".join(words)
    head = " ".join(words[:max_words])
    cut = max(head.rfind(". "), head.rfind("! "), head.rfind("? "))
    if head[-1] in ".!?":
        cut = len(head) - 1
    if cut >= 0 and len(head[:cut + 1].split()) >= max_words // 3:
        return head[:cut + 1]
    return head.rstrip(",;:- ") + "."
# Ollama window: ~15k tokens of transcript, leaving room in a 32k server context
# for the prompt and gpt-oss reasoning output. Overlap covers a boundary ad.
OLLAMA_CHUNK_CHARS = 60000
OLLAMA_CHUNK_OVERLAP_S = 120.0

# Shared error-classification patterns, matched case-insensitively against str(exception).
# Kept as one module-level list per class (rather than copy-pasted into each provider) so
# OpenAI/Claude/OpenRouter classify the same way Gemini always has.
TRANSIENT_ERROR_PATTERNS = [
    '503', '500',
    'unavailable',
    'overloaded',
    'high demand',
    'try again later',
    'internal error',
    'internal server error',
    'deadline exceeded',
    'timeout',
    'timed out',
    'connection reset',
    'connection error',
]

RATE_LIMIT_ERROR_PATTERNS = [
    'resource_exhausted',
    'quota exceeded',
    'rate limit',
    'rate_limit',
    '429',
    'too many requests',
    'resourceexhausted',
]


def _matches_any(error_str: str, patterns: List[str]) -> bool:
    s = error_str.lower()
    return any(p in s for p in patterns)


class RateLimitError(Exception):
    """Custom exception for API rate limit errors with retry timing info."""
    
    def __init__(self, message: str, is_daily_limit: bool = True, provider: str = "gemini"):
        super().__init__(message)
        self.is_daily_limit = is_daily_limit  # True = wait until midnight PT, False = short retry
        self.provider = provider
        self.original_message = message
    
    def get_next_retry_time(self):
        """Calculate appropriate retry time based on limit type."""
        from datetime import datetime, timedelta
        try:
            from zoneinfo import ZoneInfo
        except ImportError:
            # Fallback for older Python
            import pytz
            ZoneInfo = lambda tz: pytz.timezone(tz)
        
        if self.is_daily_limit:
            # Daily limit: retry at midnight Pacific Time + 5 min buffer
            pacific = ZoneInfo('America/Los_Angeles')
            now_pt = datetime.now(pacific)
            # Next midnight
            midnight_pt = now_pt.replace(hour=0, minute=5, second=0, microsecond=0)
            if midnight_pt <= now_pt:
                midnight_pt += timedelta(days=1)
            # Convert to naive UTC for database storage
            return midnight_pt.astimezone(ZoneInfo('UTC')).replace(tzinfo=None)
        else:
            # Per-minute limit: short 2-minute retry
            return datetime.now() + timedelta(minutes=2)

class Transcriber:
    def __init__(self):
        self.model = None

    def load_model(self):
        if not self.model:
            # Check DB for whisper model
            idx = "base"
            try:
                from app.infra.database import get_db_connection
                with get_db_connection() as conn:
                    row = conn.execute("SELECT whisper_model FROM app_settings WHERE id = 1").fetchone()
                    if row and row['whisper_model']:
                        idx = row['whisper_model']
            except Exception as e:
                logger.warning(f"Failed to fetch whisper setting, using default: {e}")
                
            # Use float32 for maximum compatibility and stability on CPU (especially ARM64)
            compute_type = "float32"
            logger.info(f"Loading Faster-Whisper model: {idx} (Download Root: {settings.MODELS_DIR})")
            logger.info(f"Using {compute_type} compute type for optimization.")
            
            import time
            start_load = time.time()
            
            # Use float32 for stability
            self.model = faster_whisper.WhisperModel(
                idx, 
                device="cpu", 
                compute_type=compute_type, 
                download_root=settings.MODELS_DIR
            )
            
            load_duration = time.time() - start_load
            logger.info(f"Model loaded in {load_duration:.2f}s")

    def transcribe(self, audio_path: str, progress_callback=None) -> Dict:
        from app.core.audio import AudioProcessor
        
        self.load_model()
        
        # Get total duration for progress calculation
        audio_duration = AudioProcessor.get_duration(audio_path)
        logger.info(f"Transcribing {audio_path} (Duration: {audio_duration:.2f}s)...")
        
        # Determine if we should use chunked transcription
        # Threshold: 20 minutes (1200 seconds)
        chunk_threshold = 1200.0
        if audio_duration > chunk_threshold:
            logger.info("File exceeds duration threshold. Using chunked transcription.")
            return self._transcribe_chunked(audio_path, audio_duration, progress_callback)
            
        # Prepare clean audio for transcription to avoid crashes with multi-stream files (MJPEG etc)
        # We use a temporary file for the clean audio
        clean_audio_path = audio_path + ".clean.wav"
        AudioProcessor.prepare_for_transcription(audio_path, clean_audio_path)
        
        try:
            # faster-whisper returns a generator
            # We transcribe the CLEAN audio path
            # condition_on_previous_text=False: with the default (True) the
            # tiny/base models emit nothing for the window right after a
            # sign-off line, and a dynamically inserted ad sits exactly there.
            # The hole never reaches the ad detector, so only the spoken
            # tagline at the end of the ad gets cut.
            segments_generator, info = self.model.transcribe(
                clean_audio_path, 
                beam_size=5,
                condition_on_previous_text=False,
            )
            
            logger.info(f"Detected language: {info.language} with probability {info.language_probability}")
            
            segments_result = []
            
            # Helper to convert segment to dict
            def segment_to_dict(seg):
                return {
                    "id": seg.id,
                    "seek": seg.seek,
                    "start": seg.start,
                    "end": seg.end,
                    "text": seg.text,
                    "tokens": seg.tokens,
                    "temperature": seg.temperature,
                    "avg_logprob": seg.avg_logprob,
                    "compression_ratio": seg.compression_ratio,
                    "no_speech_prob": seg.no_speech_prob
                }

            # Iterate generator
            for segment in segments_generator:
                if progress_callback:
                    # Progress based on segment end time
                    progress_callback(segment.end, audio_duration)
                
                # logger.info(f"Segment: {segment.start:.2f}s - {segment.end:.2f}s")
                segments_result.append(segment_to_dict(segment))
                
            result = {
                "text": "".join([s['text'] for s in segments_result]),
                "segments": segments_result,
                "language": info.language
            }
                
            logger.info(f"Transcription complete. Found {len(segments_result)} segments.")
            
            return result
        finally:
            # Clean up temporary audio file
            if os.path.exists(clean_audio_path):
                try:
                    os.remove(clean_audio_path)
                    logger.info("Cleaned up temporary transcription audio.")
                except Exception as e:
                    logger.warning(f"Failed to cleanup temp audio: {e}")

    def _transcribe_chunked(self, audio_path: str, total_duration: float, progress_callback=None) -> Dict:
        from app.core.audio import AudioProcessor
        
        # Chunk settings
        chunk_duration = 1200.0 # 20 mins
        overlap = 20.0 # 20s overlap
        
        # Stage 1: Normalize original audio (same as single file logic)
        clean_audio_path = audio_path + ".clean.wav"
        AudioProcessor.prepare_for_transcription(audio_path, clean_audio_path)
        
        chunk_paths = []
        try:
            # Stage 2: Create chunks
            chunk_paths = AudioProcessor.create_audio_chunks(clean_audio_path, chunk_duration, overlap)
            logger.info(f"Created {len(chunk_paths)} chunks for processing.")
            
            all_segments = []
            detected_language = None

            # Stage 3: Process each chunk
            for i, chunk_path in enumerate(chunk_paths):
                logger.info(f"Processing chunk {i+1}/{len(chunk_paths)}: {chunk_path}")
                
                # Global start time for this chunk
                # Start: (n) * (C - O)
                global_start_time = i * (chunk_duration - overlap)
                
                # Define merge boundaries for this chunk
                # We keep segments that START within [Boundary-Start, Boundary-End]
                # Boundary-Start: global_start_time + overlap/2 (except first chunk)
                # Boundary-End: global_start_time + chunk_duration - overlap/2 (except last chunk)
                
                merge_start = global_start_time + (overlap / 2.0) if i > 0 else 0.0
                merge_end = global_start_time + chunk_duration - (overlap / 2.0) if i < (len(chunk_paths) - 1) else total_duration + 1.0
                
                logger.debug(f"Chunk {i} boundaries: {merge_start:.2f}s to {merge_end:.2f}s")
                
                # Transcribe chunk
                # condition_on_previous_text=False for the same reason as the
                # single-pass call: windows after a sign-off get dropped otherwise.
                segments_generator, info = self.model.transcribe(
                    chunk_path, beam_size=5, condition_on_previous_text=False
                )
                if detected_language is None:
                    detected_language = getattr(info, "language", None)

                chunk_segments_count = 0
                for segment in segments_generator:
                    # Globalize segment timestamps
                    seg_start = segment.start + global_start_time
                    seg_end = segment.end + global_start_time
                    
                    # Filter based on merge boundaries
                    if seg_start >= merge_start and seg_start < merge_end:
                        # Convert to dict and update timestamps
                        seg_dict = {
                            "id": len(all_segments), # New ID for merged list
                            "seek": segment.seek, # seek is relative to chunk, maybe not useful merged
                            "start": seg_start,
                            "end": seg_end,
                            "text": segment.text,
                            "tokens": segment.tokens,
                            "temperature": segment.temperature,
                            "avg_logprob": segment.avg_logprob,
                            "compression_ratio": segment.compression_ratio,
                            "no_speech_prob": segment.no_speech_prob
                        }
                        all_segments.append(seg_dict)
                        chunk_segments_count += 1
                        
                        # Trigger overall progress callback
                        if progress_callback:
                            progress_callback(seg_end, total_duration)
                            
                logger.info(f"Chunk {i} complete. Added {chunk_segments_count} segments.")
                
            # Final result
            result = {
                "text": "".join([s['text'] for s in all_segments]),
                "segments": all_segments,
                "language": detected_language or "en"
            }
            
            logger.info(f"Chunked transcription complete. Found {len(all_segments)} total segments.")
            return result
            
        finally:
            # Cleanup chunks and normalized file
            for p in chunk_paths:
                if os.path.exists(p):
                    os.remove(p)
            if os.path.exists(clean_audio_path):
                os.remove(clean_audio_path)
            logger.info("Cleaned up temporary chunk files.")


class LLMProvider:
    def generate(self, prompt: str) -> str:
        raise NotImplementedError
        
    def list_models(self) -> List[str]:
        raise NotImplementedError
        
    def test_connection(self) -> Dict:
        try:
            # Simple hello world test
            response = self.generate("Say hello")
            return {"status": "ok", "response": response[:100]}
        except Exception as e:
            return {"status": "error", "error": str(e)}

class GeminiProvider(LLMProvider):
    def __init__(self, api_keys: List[str], model_cascade: List[str]):
        self.api_keys = api_keys
        self.current_key_idx = 0
        self.cascade = model_cascade
        self._init_client()

    def _init_client(self):
        key = self.api_keys[self.current_key_idx]
        # masking key in logs for security
        masked = key[:4] + "..." + key[-4:] if len(key) > 8 else "***"
        logger.info(f"Gemini: Initializing client with key #{self.current_key_idx + 1} ({masked})")
        self.client = genai.Client(api_key=key)

    def _rotate_key(self) -> bool:
        """Switch to the next available API key if possible."""
        if self.current_key_idx + 1 < len(self.api_keys):
            self.current_key_idx += 1
            logger.warning(f"Gemini: Rate limit hit. Rotating to key #{self.current_key_idx + 1}...")
            self._init_client()
            return True
        logger.error("Gemini: Rate limit hit and no more keys available.")
        return False

    # Retry tuning for transient server errors (503/500 etc.)
    TRANSIENT_MAX_RETRIES = 2          # extra attempts on the SAME model after first failure
    TRANSIENT_BACKOFF_BASE = 1.5       # seconds; sleep = base * (2 ** attempt)

    def _generate_one(self, model_name: str, prompt: str) -> str:
        """
        Attempt a single model, retrying in-place on transient 5xx server errors
        (high-demand 503 / 500 / overloaded) with exponential backoff before giving up.
        Raises the last exception if all attempts fail.
        """
        import time

        transient_patterns = [
            '503', '500',
            'unavailable',
            'overloaded',
            'high demand',
            'try again later',
            'internal error',
            'internal server error',
            'deadline exceeded',
        ]

        last_exc = None
        # Total attempts = 1 initial + TRANSIENT_MAX_RETRIES
        for attempt in range(self.TRANSIENT_MAX_RETRIES + 1):
            try:
                logger.info(f"Gemini: Trying model {model_name} with key #{self.current_key_idx + 1} (attempt {attempt + 1})...")
                response = self.client.models.generate_content(
                    model=model_name,
                    contents=prompt
                )
                return response.text if response.text else ""
            except Exception as e:
                last_exc = e
                error_str = str(e).lower()
                is_transient = any(p in error_str for p in transient_patterns)

                # Non-transient errors (rate limits, auth, bad request) fail fast — caller handles fallthrough.
                if not is_transient or attempt >= self.TRANSIENT_MAX_RETRIES:
                    raise

                sleep_s = self.TRANSIENT_BACKOFF_BASE * (2 ** attempt)
                logger.warning(
                    f"Gemini model {model_name} transient error (attempt {attempt + 1}): {e}. "
                    f"Retrying same model in {sleep_s:.1f}s..."
                )
                time.sleep(sleep_s)

        # Defensive: loop always returns or raises, but guard anyway.
        raise last_exc

    def generate(self, prompt: str) -> str:
        """
        Generate content using the model cascade.
        Failover logic: Try all models in cascade (each with in-place transient retry),
        then rotate to next key and retry.
        """
        last_error = None

        # Outer loop: iterate through available keys
        while True:
            all_rate_limited = True  # Track if all models hit rate limits on this key

            for model_name in self.cascade:
                try:
                    return self._generate_one(model_name, prompt)
                except Exception as e:
                    error_str = str(e).lower()
                    last_error = e

                    # Check for rate limit indicators
                    rate_limit_patterns = [
                        'resource_exhausted',
                        'quota exceeded',
                        'rate limit',
                        '429',
                        'too many requests',
                        'resourceexhausted'
                    ]
                    is_rate_limit = any(pattern in error_str for pattern in rate_limit_patterns)

                    # Transient 5xx already exhausted its in-place retries in _generate_one.
                    # Treat it as "skip to next model" WITHOUT poisoning key rotation
                    # (a 503 is a server-side spike, not a key/quota problem).
                    transient_patterns = ['503', '500', 'unavailable', 'overloaded', 'high demand', 'internal error', 'deadline exceeded']
                    is_transient = any(p in error_str for p in transient_patterns)

                    if is_rate_limit:
                        logger.warning(f"Gemini model {model_name} rate limited on key #{self.current_key_idx + 1}: {e}")
                        # Continue to try next model in cascade with same key
                    elif is_transient:
                        logger.warning(f"Gemini model {model_name} unavailable after retries: {e}. Falling through to next model.")
                        # Do NOT set all_rate_limited=False — keep key rotation available as a last resort.
                    else:
                        # Non-rate-limit, non-transient error (auth, bad request) - real failure, try next model
                        logger.warning(f"Gemini model {model_name} failed: {e}")
                        all_rate_limited = False
            
            # All models in cascade exhausted for this key
            # If at least one model failed for non-rate-limit reasons, we've truly failed
            # If all were rate-limited, try rotating to next key
            if all_rate_limited:
                if self._rotate_key():
                    logger.info(f"Gemini: Retrying all models with key #{self.current_key_idx + 1}...")
                    continue  # Retry the cascade with new key
                else:
                    # No more keys available
                    raise RateLimitError(
                        f"Gemini API rate limit exceeded on all keys and all models. Last error: {last_error}",
                        is_daily_limit=True,
                        provider="gemini"
                    )
            else:
                # Some models failed for non-rate-limit reasons - don't bother rotating key
                break
        
        raise Exception(f"All Gemini models failed. Last error: {last_error}")
        
    def list_models(self) -> List[str]:
        models = []
        try:
            # New SDK lists usually return objects with .name (full resource name)
            for m in self.client.models.list():
                # We want mainly text generation models. 
                # The filtering attributes in new SDK might differ.
                # For now getting all and stripping prefix.
                name = m.name
                if name.startswith('models/'):
                    name = name.replace('models/', '')
                models.append(name)
        except Exception as e:
            logger.error(f"Gemini list models failed: {e}")
        return models

class OpenAIProvider(LLMProvider):
    # Same tuning as GeminiProvider._generate_one — extra in-place attempts on the SAME
    # model/key before giving up on a transient 5xx/timeout, so a momentary blip doesn't
    # burn a key rotation or a model fallthrough it didn't need.
    TRANSIENT_MAX_RETRIES = 2
    TRANSIENT_BACKOFF_BASE = 1.5

    def __init__(self, api_key, models: List[str], base_url: str = None, timeout: float = None):
        # Accept either a single key (legacy call sites, tests) or a list (multi-key
        # rotation, mirroring GeminiProvider). A bare string is never iterated char-by-char.
        self.api_keys = [api_key] if isinstance(api_key, str) else list(api_key)
        if not self.api_keys:
            raise ValueError("OpenAIProvider requires at least one API key")
        self.current_key_idx = 0
        self.models = models
        self.base_url = base_url
        self.is_openrouter = bool(base_url and "openrouter" in base_url)
        self.timeout = timeout
        self._init_client()

    def _init_client(self):
        import openai
        key = self.api_keys[self.current_key_idx]
        masked = key[:4] + "..." + key[-4:] if len(key) > 8 else "***"
        provider_name = "OpenRouter" if self.is_openrouter else "OpenAI"
        logger.info(f"{provider_name}: Initializing client with key #{self.current_key_idx + 1} ({masked})")
        kwargs = {"timeout": self.timeout} if self.timeout else {}
        self.client = openai.OpenAI(api_key=key, base_url=self.base_url, **kwargs)

    def _rotate_key(self) -> bool:
        if self.current_key_idx + 1 < len(self.api_keys):
            self.current_key_idx += 1
            provider_name = "OpenRouter" if self.is_openrouter else "OpenAI"
            logger.warning(f"{provider_name}: Rate limit hit. Rotating to key #{self.current_key_idx + 1}...")
            self._init_client()
            return True
        provider_name = "OpenRouter" if self.is_openrouter else "OpenAI"
        logger.error(f"{provider_name}: Rate limit hit and no more keys available.")
        return False

    def _generate_one(self, model: str, prompt: str) -> str:
        """Attempt a single model, retrying in-place on transient errors before giving up."""
        import time
        last_exc = None
        for attempt in range(self.TRANSIENT_MAX_RETRIES + 1):
            try:
                logger.info(f"OpenAI/Compatible: Trying model {model} with key #{self.current_key_idx + 1} (attempt {attempt + 1})...")
                response = self.client.chat.completions.create(
                    model=model,
                    messages=[{"role": "user", "content": prompt}]
                )
                return response.choices[0].message.content
            except Exception as e:
                last_exc = e
                is_transient = _matches_any(str(e), TRANSIENT_ERROR_PATTERNS)
                if not is_transient or attempt >= self.TRANSIENT_MAX_RETRIES:
                    raise
                sleep_s = self.TRANSIENT_BACKOFF_BASE * (2 ** attempt)
                logger.warning(
                    f"OpenAI/Compatible model {model} transient error (attempt {attempt + 1}): {e}. "
                    f"Retrying same model in {sleep_s:.1f}s..."
                )
                time.sleep(sleep_s)
        raise last_exc

    def generate(self, prompt: str) -> str:
        """
        Model cascade with multi-key rotation and transient-error retry, mirroring
        GeminiProvider.generate(): try every model on the current key (each with in-place
        transient retry), and only rotate to the next key once every model on this one has
        been rate-limited.
        """
        last_error = None
        while True:
            all_rate_limited = True
            for model in self.models:
                try:
                    return self._generate_one(model, prompt)
                except Exception as e:
                    error_str = str(e)
                    last_error = e
                    is_rate_limit = _matches_any(error_str, RATE_LIMIT_ERROR_PATTERNS)
                    is_transient = _matches_any(error_str, TRANSIENT_ERROR_PATTERNS)
                    if is_rate_limit:
                        logger.warning(f"OpenAI/Compatible model {model} rate limited on key #{self.current_key_idx + 1}: {e}")
                    elif is_transient:
                        logger.warning(f"OpenAI/Compatible model {model} unavailable after retries: {e}. Falling through to next model.")
                    else:
                        logger.warning(f"Model {model} failed: {e}")
                        all_rate_limited = False

            if all_rate_limited:
                if self._rotate_key():
                    logger.info(f"OpenAI/Compatible: Retrying all models with key #{self.current_key_idx + 1}...")
                    continue
                raise RateLimitError(
                    f"OpenAI/Compatible rate limit exceeded on all keys and all models. Last error: {last_error}",
                    is_daily_limit=True,
                    provider="openrouter" if self.is_openrouter else "openai",
                )
            break

        raise Exception(f"All models failed. Last error: {last_error}")

    def list_models(self) -> List[str]:
        try:
            models = self.client.models.list()
            model_ids = [m.id for m in models.data]

            if self.base_url:  # OpenRouter / Ollama: every model is usable
                 return sorted(model_ids)
            else:
                return sorted([m for m in model_ids if m.startswith(("gpt-", "o1-", "chatgpt-"))])
        except Exception as e:
            logger.error(f"Failed to list models: {e}")
            return []

class AnthropicProvider(LLMProvider):
    TRANSIENT_MAX_RETRIES = 2
    TRANSIENT_BACKOFF_BASE = 1.5

    def __init__(self, api_key, models: List[str]):
        self.api_keys = [api_key] if isinstance(api_key, str) else list(api_key)
        if not self.api_keys:
            raise ValueError("AnthropicProvider requires at least one API key")
        self.current_key_idx = 0
        self.models = models
        self._init_client()

    def _init_client(self):
        import anthropic
        key = self.api_keys[self.current_key_idx]
        masked = key[:4] + "..." + key[-4:] if len(key) > 8 else "***"
        logger.info(f"Anthropic: Initializing client with key #{self.current_key_idx + 1} ({masked})")
        self.client = anthropic.Anthropic(api_key=key)

    def _rotate_key(self) -> bool:
        if self.current_key_idx + 1 < len(self.api_keys):
            self.current_key_idx += 1
            logger.warning(f"Anthropic: Rate limit hit. Rotating to key #{self.current_key_idx + 1}...")
            self._init_client()
            return True
        logger.error("Anthropic: Rate limit hit and no more keys available.")
        return False

    def _generate_one(self, model: str, prompt: str) -> str:
        import time
        last_exc = None
        for attempt in range(self.TRANSIENT_MAX_RETRIES + 1):
            try:
                logger.info(f"Anthropic: Trying model {model} with key #{self.current_key_idx + 1} (attempt {attempt + 1})...")
                response = self.client.messages.create(
                    model=model,
                    max_tokens=4096,
                    messages=[{"role": "user", "content": prompt}]
                )
                return response.content[0].text
            except Exception as e:
                last_exc = e
                is_transient = _matches_any(str(e), TRANSIENT_ERROR_PATTERNS)
                if not is_transient or attempt >= self.TRANSIENT_MAX_RETRIES:
                    raise
                sleep_s = self.TRANSIENT_BACKOFF_BASE * (2 ** attempt)
                logger.warning(
                    f"Anthropic model {model} transient error (attempt {attempt + 1}): {e}. "
                    f"Retrying same model in {sleep_s:.1f}s..."
                )
                time.sleep(sleep_s)
        raise last_exc

    def generate(self, prompt: str) -> str:
        last_error = None
        while True:
            all_rate_limited = True
            for model in self.models:
                try:
                    return self._generate_one(model, prompt)
                except Exception as e:
                    error_str = str(e)
                    last_error = e
                    is_rate_limit = _matches_any(error_str, RATE_LIMIT_ERROR_PATTERNS)
                    is_transient = _matches_any(error_str, TRANSIENT_ERROR_PATTERNS)
                    if is_rate_limit:
                        logger.warning(f"Anthropic model {model} rate limited on key #{self.current_key_idx + 1}: {e}")
                    elif is_transient:
                        logger.warning(f"Anthropic model {model} unavailable after retries: {e}. Falling through to next model.")
                    else:
                        logger.warning(f"Model {model} failed: {e}")
                        all_rate_limited = False

            if all_rate_limited:
                if self._rotate_key():
                    logger.info(f"Anthropic: Retrying all models with key #{self.current_key_idx + 1}...")
                    continue
                raise RateLimitError(
                    f"Anthropic rate limit exceeded on all keys and all models. Last error: {last_error}",
                    is_daily_limit=True,
                    provider="anthropic",
                )
            break

        raise Exception(f"All models failed. Last error: {last_error}")

    # Fallback only: used when the live models.list() call fails (bad key, network, or an
    # anthropic SDK too old to have the endpoint). Do NOT treat this as the source of truth —
    # it goes stale the moment Anthropic ships a new model, which is exactly the bug this
    # method used to have unconditionally.
    _FALLBACK_MODELS = [
        "claude-3-5-sonnet-20241022",
        "claude-3-5-haiku-20241022",
        "claude-3-opus-20240229",
        "claude-3-sonnet-20240229",
        "claude-3-haiku-20240307"
    ]

    def list_models(self) -> List[str]:
        try:
            models = self.client.models.list()
            return sorted([m.id for m in models.data])
        except Exception as e:
            logger.error(f"Anthropic list models failed: {e}. Falling back to static list.")
            return list(self._FALLBACK_MODELS)

class AdDetector:
    # Default Gemini Cascade
    DEFAULT_GEMINI_MODELS = [
        'gemini-2.5-pro',
        'gemini-2.5-flash',
        'gemini-2.5-flash-lite',
        'gemini-2.0-flash',
        'gemini-2.0-flash-lite'
    ]

    def __init__(self):
        self.settings = self._load_settings()

    def _load_settings(self):
        from app.infra.database import get_db_connection
        try:
            with get_db_connection() as conn:
                row = conn.execute("SELECT * FROM app_settings WHERE id = 1").fetchone()
                if row:
                    from app.core.secrets_store import decrypt_settings
                    return decrypt_settings(row)
        except Exception:
            pass
        return {}

    def _parse_model_setting(self, value: str, default: List[str]) -> List[str]:
        """Helper to parse DB setting which might be a JSON list or a single string"""
        if not value: return default
        try:
            # Try parsing as JSON list
            parsed = json.loads(value)
            if isinstance(parsed, list): return parsed
            return [str(parsed)] # Single JSON value?
        except json.JSONDecodeError:
            # Fallback: Treat as simple string (legacy)
            return [value]

    def create_provider(self, provider_type: str, api_key: str = None, model: str = None, openrouter_key: str = None) -> LLMProvider:
        """Factory to create a provider instance."""

        # Whether the caller handed us a key explicitly (e.g. the admin "Test
        # connection" form). If so it must be the key actually exercised — the
        # Gemini branch below otherwise rebuilds the list from DB + env and
        # silently tests the previously saved key instead.
        explicit_api_key = api_key if api_key else None

        # The provider used to be called 'hermes'; a stale saved value still maps here.
        if provider_type == 'hermes':
            provider_type = 'omlx'

        if provider_type == 'ollama':
            # Local server, no key. Uses Ollama's OpenAI-compatible /v1 endpoint;
            # context length is the server's OLLAMA_CONTEXT_LENGTH.
            base_url = self.settings.get('ollama_base_url') or settings.OLLAMA_BASE_URL
            if not base_url:
                raise ValueError("No Ollama URL set (Admin > AI or OLLAMA_BASE_URL)")
            models_list = (self._parse_model_setting(model, []) if model else
                           self._parse_model_setting(self.settings.get('ollama_model'), ['gpt-oss:20b']))
            # Local inference on a long transcript can take many minutes.
            return OpenAIProvider(["ollama"], models_list,
                                  base_url=base_url.rstrip('/') + "/v1", timeout=1800)

        if provider_type == 'omlx':
            # The local model farm on the Studio, served by oMLX (OpenAI-compatible
            # /v1). From this box it is reached through the ssh reverse tunnel +
            # socat forwarder on ks (OMLX_BASE_URL), where the oMLX API key is
            # served. Same OpenAI client, one hop further.
            base_url = self.settings.get('omlx_base_url') or settings.OMLX_BASE_URL
            if not base_url:
                raise ValueError("No Studio oMLX URL set (Admin > AI or OMLX_BASE_URL)")
            api_key = explicit_api_key or self.settings.get('omlx_api_key') or \
                settings.OMLX_API_KEY or ""
            if not api_key:
                raise ValueError("No Studio oMLX API key set (Admin > AI or OMLX_API_KEY)")
            models_list = (self._parse_model_setting(model, []) if model else
                           self._parse_model_setting(self.settings.get('omlx_model') or '',
                                                     ['Qwen4-35B-A3B-Uncensored-oQ8e-mtp']))
            return OpenAIProvider([api_key], models_list,
                                  base_url=base_url.rstrip('/') + "/v1", timeout=1800)

        # Resolve keys (DB Overrides Env)
        if not api_key:
            db_key = None
            if provider_type == 'gemini':
                # For Gemini, try the new gemini_api_keys (JSON array) first
                db_keys_json = self.settings.get('gemini_api_keys')
                if db_keys_json:
                    try:
                        parsed = json.loads(db_keys_json)
                        if isinstance(parsed, list) and len(parsed) > 0:
                            # Return first key for compatibility, but full list used below
                            db_key = parsed[0]
                    except (json.JSONDecodeError, TypeError):
                        pass
                # Fallback to legacy single key field
                if not db_key:
                    db_key = self.settings.get('gemini_api_key')
            elif provider_type == 'openai': db_key = self.settings.get('openai_api_key')
            elif provider_type == 'anthropic': db_key = self.settings.get('anthropic_api_key')
            elif provider_type == 'openrouter': db_key = self.settings.get('openrouter_api_key')
            
            # 2. Try Env second
            env_key = None
            if provider_type == 'gemini': env_key = settings.GEMINI_API_KEY
            elif provider_type == 'openai': env_key = settings.OPENAI_API_KEY
            elif provider_type == 'anthropic': env_key = settings.ANTHROPIC_API_KEY
            elif provider_type == 'openrouter': env_key = settings.OPENROUTER_API_KEY
            
            # Priority: DB > Env
            api_key = db_key if db_key else env_key
            
        if not api_key:
             raise ValueError(f"No API key found for {provider_type} (Check Admin Settings or Environment Variables)")
             
        # Resolve models (handle passed 'model' arg or DB settings)
        # If explicit 'model' arg is passed (e.g. from test tool), wrap it in list
        if model:
            # Check if it looks like a JSON list
            try:
                parsed = json.loads(model)
                if isinstance(parsed, list): models_list = parsed
                else: models_list = [model]
            except (json.JSONDecodeError, TypeError):
                models_list = [model]
        else:
            # Load from DB
            if provider_type == 'openai':
                models_list = self._parse_model_setting(self.settings.get('openai_model'), ['gpt-4o'])
            elif provider_type == 'anthropic':
                models_list = self._parse_model_setting(self.settings.get('anthropic_model'), ['claude-3-5-sonnet-20241022'])
            elif provider_type == 'openrouter':
                models_list = self._parse_model_setting(self.settings.get('openrouter_model'), ['google/gemini-2.0-flash-001'])
            else: # Gemini
                models_list = self._parse_model_setting(self.settings.get('ai_model_cascade'), self.DEFAULT_GEMINI_MODELS)
                
        # DB field names for each provider's multi-key JSON array + legacy single-key field
        # + comma-separated env var — same three-source resolution Gemini has always had.
        MULTI_KEY_SOURCES = {
            'openai': ('openai_api_keys', 'openai_api_key', settings.OPENAI_API_KEY),
            'anthropic': ('anthropic_api_keys', 'anthropic_api_key', settings.ANTHROPIC_API_KEY),
            'openrouter': ('openrouter_api_keys', 'openrouter_api_key', settings.OPENROUTER_API_KEY),
        }

        def _resolve_api_keys(single_key: str) -> List[str]:
            """Build the full rotation list for a non-Gemini provider from DB JSON array +
            legacy single key + comma-separated env var, deduped and order-preserving.
            Falls back to [single_key] if nothing else resolves, so a bare env/DB value
            still works exactly as it did before rotation existed."""
            db_field, legacy_field, env_val = MULTI_KEY_SOURCES[provider_type]
            keys = []
            db_keys_json = self.settings.get(db_field)
            if db_keys_json:
                try:
                    parsed = json.loads(db_keys_json)
                    if isinstance(parsed, list):
                        keys.extend([k for k in parsed if k and k.strip()])
                except (json.JSONDecodeError, TypeError):
                    pass
            legacy_key = self.settings.get(legacy_field)
            if legacy_key and legacy_key not in keys:
                keys.append(legacy_key)
            if env_val:
                for k in [k.strip() for k in env_val.split(',') if k.strip()]:
                    if k not in keys:
                        keys.append(k)
            if not keys:
                keys = [single_key]
            return keys

        if provider_type == 'openai':
            # An explicitly passed key (e.g. admin "Test connection") is the one under
            # test — don't widen it to the saved DB/env keys, same rule as Gemini below.
            keys = [explicit_api_key] if explicit_api_key else _resolve_api_keys(api_key)
            return OpenAIProvider(keys, models_list)

        elif provider_type == 'anthropic':
            keys = [explicit_api_key] if explicit_api_key else _resolve_api_keys(api_key)
            return AnthropicProvider(keys, models_list)

        elif provider_type == 'openrouter':
            keys = [explicit_api_key] if explicit_api_key else _resolve_api_keys(api_key)
            return OpenAIProvider(keys, models_list, base_url="https://openrouter.ai/api/v1")

        else: # Gemini
            # An explicitly passed key is the one under test — don't widen it to
            # the saved DB/env keys, or "Test connection" reports success for a
            # key that was never used.
            if explicit_api_key:
                return GeminiProvider([explicit_api_key], models_list)

            # For Gemini, build the full keys list from all sources
            api_keys = []

            # 1. DB keys (gemini_api_keys JSON array)
            db_keys_json = self.settings.get('gemini_api_keys')
            if db_keys_json:
                try:
                    parsed = json.loads(db_keys_json)
                    if isinstance(parsed, list):
                        api_keys.extend([k for k in parsed if k and k.strip()])
                except (json.JSONDecodeError, TypeError):
                    pass
            
            # 2. Legacy single key from DB
            legacy_key = self.settings.get('gemini_api_key')
            if legacy_key and legacy_key not in api_keys:
                api_keys.append(legacy_key)
            
            # 3. Environment variable (can be comma-separated)
            if settings.GEMINI_API_KEY:
                env_keys = [k.strip() for k in settings.GEMINI_API_KEY.split(',') if k.strip()]
                for k in env_keys:
                    if k not in api_keys:
                        api_keys.append(k)
            
            # If still no keys, use the api_key that was resolved above
            if not api_keys:
                api_keys = [api_key]
                
            return GeminiProvider(api_keys, models_list)

    def _get_provider(self) -> LLMProvider:
        # Use current settings
        provider_type = self.settings.get('active_ai_provider', 'gemini')
        return self.create_provider(provider_type)

    def detect_ads(self, transcript: Dict, options: Dict = None) -> List[Dict[str, float]]:
        self.settings = self._load_settings()
        if not options:
            options = {
                "remove_ads": True, "remove_promos": True, "remove_intros": False, "remove_outros": False, "custom_instructions": None
            }

        # Local models (Ollama on ks, oMLX on the Studio) have a fixed
        # server context that silently truncates a long prompt, so they get the
        # transcript in overlapping windows. Timestamps are absolute and overlapping
        # cuts are merged downstream.
        segments = transcript['segments']
        if self.settings.get('active_ai_provider') in ('ollama', 'omlx'):
            chunks = self._chunk_segments(segments, OLLAMA_CHUNK_CHARS, OLLAMA_CHUNK_OVERLAP_S)
        else:
            chunks = [segments]

        # Execute
        try:
            provider = self._get_provider()
            raw_segments = []
            for i, chunk in enumerate(chunks):
                if len(chunks) > 1:
                    logger.info(f"Ad detection chunk {i + 1}/{len(chunks)} "
                                f"({chunk[0]['start']:.0f}-{chunk[-1]['end']:.0f} s)")
                prompt = self._build_ad_prompt(options, self._render_transcript(chunk))
                raw_segments.extend(self._parse_ad_response(provider.generate(prompt)))
            
            # Filter to only include requested types and exclude 'Content'
            removable_labels = []
            if options.get("remove_ads"): removable_labels.append("Ad")
            if options.get("remove_promos"): 
                removable_labels.extend(["Promo", "Cross-promotion"])
            if options.get("remove_intros"): removable_labels.append("Intro")
            if options.get("remove_outros"): removable_labels.append("Outro")
            
            filtered = []
            for s in raw_segments:
                label = s.get('label', 'Ad')
                if label in removable_labels:
                    filtered.append(s)
                else:
                    logger.info(f"Skipping segment labeled '{label}' (Reason: {s.get('reason')})")
            
            return filtered
        except Exception as e:
            logger.error(f"Ad detection failed: {e}")
            raise e

    def generate_summary(self, transcript: Dict, podcast_name: str, episode_title: str, pub_date: str, subscription_settings: Dict = None) -> str:
        self.settings = self._load_settings()
        text_data = ""
        for seg in transcript['segments']:
            text_data += f"{seg['text']} "
            
        # Build targets list from subscription settings
        targets = []
        if subscription_settings:
            if subscription_settings.get('remove_ads'):
                targets.append(self.settings.get('ad_target_sponsor') or 'Sponsor messages, Ad reads')
            if subscription_settings.get('remove_promos'):
                targets.append(self.settings.get('ad_target_promo') or 'Cross-promotions, plugs for other shows')
            if subscription_settings.get('remove_intros'):
                targets.append(self.settings.get('ad_target_intro') or 'Intro music, opening segments')
            if subscription_settings.get('remove_outros'):
                targets.append(self.settings.get('ad_target_outro') or 'Outro music, closing segments')
        
        targets_text = "\n".join(targets) if targets else "None"
            
        # Build Prompt (use default if None or empty in database)
        db_template = self.settings.get('summary_prompt_template')
        template = db_template if db_template else """
        You are a smart assistant. Write a very short summary of this podcast episode.
        The summary must:
        1. NOT mention the podcast name, episode title, or date.
        2. DO NOT summarize anything relating to {targets}.
        3. Start immediately with "This episode includes".
        4. Name only the one or two main topics.
        Transcript Context: {transcript_context}
        """

        # Ensure template is a string (defensive)
        if template is None:
            template = "Summarize this: {transcript_context}"

        
        try:
             prompt = template.format(transcript_context=text_data[:100000], targets=targets_text)
        except KeyError:
             prompt = template # Fallback
        prompt += SUMMARY_LENGTH_RULE
        
        try:
            provider = self._get_provider()
            return limit_summary_words(provider.generate(prompt).strip())
        except Exception as e:
            # Do not return a canned summary here: the caller persists whatever
            # this returns, which would silently overwrite the real episode
            # description in the published feed on any provider outage.
            logger.error(f"Summary generation failed: {e}")
            raise

    # --- Helpers ---
    @staticmethod
    def _chunk_segments(segments: List[Dict], max_chars: int, overlap_s: float) -> List[List[Dict]]:
        """Split segments into windows whose rendered text stays under max_chars;
        each window after the first re-includes the last overlap_s seconds of
        the previous one so an ad straddling a boundary is seen whole."""
        chunks, current, size = [], [], 0
        for seg in segments:
            line = len(seg['text']) + 24  # timestamp prefix
            if current and size + line > max_chars:
                chunks.append(current)
                cutoff = float(current[-1]['end']) - overlap_s
                current = [x for x in current if float(x['start']) >= cutoff]
                size = sum(len(x['text']) + 24 for x in current)
            current.append(seg)
            size += line
        if current:
            chunks.append(current)
        return chunks

    @staticmethod
    def _render_transcript(segments: List[Dict]) -> str:
        """Render timestamped transcript lines for the ad prompt.

        Whisper leaves music and produced ads as an untranscribed hole, which
        the model cannot see if only the spoken lines are rendered. A gap of
        GAP_MARKER_SECONDS or more between consecutive segments therefore gets
        an explicit marker line so the detector can treat it as a candidate.
        """
        text_data = ""
        prev_end = None
        for seg in segments:
            start = float(seg['start'])
            end = float(seg['end'])
            if prev_end is not None:
                gap = start - prev_end
                if gap >= GAP_MARKER_SECONDS:
                    text_data += (
                        f"[{prev_end:.2f}-{start:.2f}] <{gap:.0f} s of audio with no "
                        f"transcribed speech - likely music or a produced ad>\n"
                    )
            text_data += f"[{start:.2f}-{end:.2f}] {seg['text']}\n"
            prev_end = end if prev_end is None else max(prev_end, end)
        return text_data

    def _build_ad_prompt(self, options, transcript_text):
        # Fetch targets with safety defaults
        targets = []
        if options.get("remove_ads"): 
            targets.append(self.settings.get('ad_target_sponsor') or 'Sponsor messages')
        if options.get("remove_promos"): 
            targets.append(self.settings.get('ad_target_promo') or 'Promos')
        if options.get("remove_intros"): 
            targets.append(self.settings.get('ad_target_intro') or 'Intro')
        if options.get("remove_outros"): 
            targets.append(self.settings.get('ad_target_outro') or 'Outro')
        
        default_base = """
        Identify segments in the transcript that match the Targets.
        Targets: {targets}
        {custom_instr}
        Return a JSON array of objects with "start", "end", "label" (Ad/Promo/Intro/Outro), and "reason" (brief explanation).
        Example: [{{"start": 0.0, "end": 10.0, "label": "Ad", "reason": "Sponsor read for XYZ"}}]
        """
        
        base = self.settings.get('ad_prompt_base') or default_base
        
        custom = f"Custom: {options.get('custom_instructions')}" if options.get('custom_instructions') else ""
        
        # Use manual replacement instead of .format() to avoid breaking on JSON examples
        try:
            prompt = base.replace("{targets}", "\n".join(targets)).replace("{custom_instr}", custom)
            return prompt + "\n\nTranscript:\n" + transcript_text
        except Exception as e:
             logger.warning(f"Prompt formatting failed: {e}")
             return base + "\n\nTranscript:\n" + transcript_text

    def _parse_ad_response(self, text: str):
        text = text.strip()
        # Common markdown cleanup
        if text.startswith("```json"): 
            text = text[7:]
        elif text.startswith("```"): 
            text = text[3:]
        
        if text.endswith("```"):
            text = text[:-3]
            
        text = text.strip()
            
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            # Try to find JSON array pattern
            import re
            match = re.search(r'\[.*\]', text, re.DOTALL)
            if match:
                try:
                    return json.loads(match.group(0))
                except json.JSONDecodeError:
                    pass
            
            logger.error(f"Failed to parse JSON response: {text[:200]}...")
            return []

    # Static method to list Gemini models
    @staticmethod
    def list_gemini_models():
        # Priority: DB (gemini_api_keys) > DB (gemini_api_key) > Env
        api_key = None
        try:
            from app.infra.database import get_db_connection
            with get_db_connection() as conn:
                row = conn.execute("SELECT gemini_api_keys, gemini_api_key FROM app_settings WHERE id = 1").fetchone()
                if row:
                    from app.core.secrets_store import decrypt_settings
                    row = decrypt_settings(row)
                    # Try new multi-key field first
                    if row['gemini_api_keys']:
                        try:
                            parsed = json.loads(row['gemini_api_keys'])
                            if isinstance(parsed, list) and len(parsed) > 0:
                                api_key = parsed[0]
                        except (json.JSONDecodeError, TypeError):
                            pass
                    # Fallback to legacy single key
                    if not api_key and row['gemini_api_key']:
                        api_key = row['gemini_api_key']
        except Exception as e:
            logger.error(f"Failed to resolve Gemini API key from DB: {e}")

        # Fallback to env
        if not api_key:
            api_key = settings.GEMINI_API_KEY

        if not api_key:
            return []
            
        # Handle env variable with multiple comma-separated keys (use first one)
        if ',' in api_key:
            api_key = api_key.split(',')[0].strip()
            
        try:
            client = genai.Client(api_key=api_key)
            models = []
            for m in client.models.list():
                name = m.name
                if name.startswith('models/'):
                    name = name.replace('models/', '')
                models.append(name)
            return models
        except Exception as e:
            logger.error(f"Failed to list Gemini models: {e}")
            return []
            
    def has_valid_config(self) -> bool:
        """Check if any API provider is configured via DB or Env."""
        # Check Gemini - both new multi-key and legacy single-key fields
        gemini_keys_json = self.settings.get('gemini_api_keys')
        if gemini_keys_json:
            try:
                parsed = json.loads(gemini_keys_json)
                if isinstance(parsed, list) and len(parsed) > 0:
                    return True
            except (json.JSONDecodeError, TypeError):
                pass
        if self.settings.get('gemini_api_key') or settings.GEMINI_API_KEY: 
            return True
        
        # Check others
        s = self.settings
        if s.get('openai_api_key') or settings.OPENAI_API_KEY: return True
        if s.get('anthropic_api_key') or settings.ANTHROPIC_API_KEY: return True
        if s.get('openrouter_api_key') or settings.OPENROUTER_API_KEY: return True
        if s.get('ollama_base_url') or settings.OLLAMA_BASE_URL: return True
        
        return False

    async def validate_tts(self):
        """
        Check if TTS service is available and model is ready.
        """
        try:
             # Fetch configured voice model
            piper_model_file = "en_GB-cori-high.onnx"
            try:
                from app.infra.database import get_db_connection
                with get_db_connection() as conn:
                    row = conn.execute("SELECT piper_model FROM app_settings WHERE id = 1").fetchone()
                    if row and row['piper_model']:
                        piper_model_file = row['piper_model']
            except Exception as e:
                logger.error(f"Failed to load configured piper model, using default: {e}")
            
            # Ensure model exists
            await self._ensure_piper_model(piper_model_file)
            
            script_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "tts_worker.py"))
            
            proc = await asyncio.create_subprocess_exec(
                sys.executable, script_path, "--check", 
                "--model", piper_model_file,
                "--models-dir", settings.MODELS_DIR,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE
            )
            
            stdout, stderr = await proc.communicate()
            
            if proc.returncode != 0:
                error_msg = stderr.decode().strip()
                logger.error(f"TTS Validation Failed: {error_msg}")
                raise Exception(f"TTS Health Check Failed: {error_msg}")
                
            logger.info("TTS Validation Passed.")
            return True
            
        except Exception as e:
            logger.error(f"TTS Validation Error: {e}")
            raise e

    async def generate_audio(self, text: str, output_path: str, model: str | None = None):
        """
        Generate TTS audio using local system TTS (offline).
        `model` pins one Piper voice; without it the configured voice speaks.
        Uses app/core/tts_worker.py in a separate process to avoid stability issues.
        """
        try:
            logger.info("Generating TTS (Piper in subprocess)...")
            
            # Clean text for TTS (remove markdown artifacts and quotes)
            # TTS engines often struggle or speak "asterisk" or "quote" aloud
            chars_to_remove = ['"', '*', '“', '”', '‘', '’', '_', '#']
            for char in chars_to_remove:
                text = text.replace(char, '')
            
            # Fetch configured voice model
            piper_model_file = "en_GB-cori-high.onnx"
            try:
                from app.infra.database import get_db_connection
                with get_db_connection() as conn:
                    row = conn.execute("SELECT piper_model FROM app_settings WHERE id = 1").fetchone()
                    if row and row['piper_model']:
                        piper_model_file = row['piper_model']
            except Exception as e:
                logger.warning(f"Failed to fetch piper setting, using default: {e}")
            if model:
                piper_model_file = model
            
            # Ensure model exists
            await self._ensure_piper_model(piper_model_file)
            
            # Resolve absolute path to the worker script
            script_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "tts_worker.py"))
            
            # Run the worker script
            proc = await asyncio.create_subprocess_exec(
                sys.executable, script_path,
                "--model", piper_model_file,
                "--models-dir", settings.MODELS_DIR,
                env={**os.environ, "TTS_OUTPUT_PATH": output_path},
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE
            )
            
            stdout, stderr = await proc.communicate(input=text.encode())
            
            if proc.returncode != 0:
                logger.error(f"TTS worker failed: {stderr.decode()}")
                raise Exception(f"TTS worker failed with exit code {proc.returncode}")
                
            logger.info("TTS generation completed.")

        except Exception as e:
            logger.error(f"TTS failed: {e}")
            raise e

    async def _ensure_piper_model(self, model_filename: str):
        """Ensures the piper model and its config exist locally."""
        model_dir = os.path.join(settings.MODELS_DIR, "piper")
        os.makedirs(model_dir, exist_ok=True)
        
        model_path = os.path.join(model_dir, model_filename)
        config_path = model_path + ".json"
        
        if os.path.exists(model_path) and os.path.exists(config_path):
            return model_path
            
        logger.info(f"Piper model {model_filename} not found locally. Attempting download from HuggingFace...")
        
        # Base URLs for Piper models on HuggingFace
        # We try to infer the path: lang/lang_REGION/voice/quality/filename
        # Example: en/en_US/amy/medium/en_US-amy-medium.onnx
        
        parts = model_filename.replace('.onnx', '').split('-')
        if len(parts) >= 3:
            lang_region = parts[0]
            lang = lang_region.split('_')[0]
            voice = parts[1]
            quality = parts[2]
            
            remote_base = f"https://huggingface.co/rhasspy/piper-voices/resolve/main/{lang}/{lang_region}/{voice}/{quality}/{model_filename}"
        else:
            # Fallback for non-standard names? 
            # Most common ones are like en_GB-cori-high
            logger.warning(f"Could not infer path for {model_filename}, trying direct link fallback")
            # We don't really have a direct link without voices.json, but let's try a common ones
            # For now, let's just fail if we can't infer it, or better, download voices.json
            raise Exception(f"Piper model {model_filename} not found and cannot infer download URL. Please download it manually to {model_dir}")

        # Download to temporary .part files and only move them into place once both
        # transfers have completed. The presence check above is the only cache
        # validity test, so a stream that dies mid-write would otherwise leave a
        # truncated model/config cached permanently and break TTS with no self-heal.
        model_tmp = model_path + ".part"
        config_tmp = config_path + ".part"

        def _cleanup_partials():
            for path in (model_tmp, config_tmp):
                try:
                    if os.path.exists(path):
                        os.remove(path)
                except OSError:
                    pass

        try:
            async with httpx.AsyncClient(follow_redirects=True) as client:
                # Download ONNX
                logger.info(f"Downloading {model_filename} from {remote_base}...")
                async with client.stream("GET", remote_base) as response:
                    if response.status_code != 200:
                        raise Exception(f"Failed to download Piper model: HTTP {response.status_code}")
                    with open(model_tmp, "wb") as f:
                        async for chunk in response.aiter_bytes():
                            f.write(chunk)

                # Download JSON
                logger.info(f"Downloading {model_filename}.json...")
                async with client.stream("GET", remote_base + ".json") as response:
                    if response.status_code != 200:
                        raise Exception(f"Failed to download Piper config: HTTP {response.status_code}")
                    with open(config_tmp, "wb") as f:
                        async for chunk in response.aiter_bytes():
                            f.write(chunk)

            os.replace(model_tmp, model_path)
            os.replace(config_tmp, config_path)
        except BaseException:
            _cleanup_partials()
            raise

        logger.info(f"Piper model {model_filename} downloaded successfully.")
        return model_path

