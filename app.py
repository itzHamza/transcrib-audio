"""
Audio → PDF transcription service (TBiB Space).

Pipeline per job:
  1. Download the audio (streamed to /tmp)
  2. ffprobe validation (catches truncated recordings, e.g. "moov atom not found")
  3. ONE ffmpeg pass → 16 kHz mono MP3 (fixes every codec/container mismatch,
     including the old AAC-into-OGG segfault, and shrinks files below Groq's
     25 MB limit for typical lectures)
  4. Adaptive chunking only when the normalized file still exceeds the safe
     limit (Groq accepts up to 80 MB per request; we target 60 MB chunks)
  5. Parallel Groq whisper-large-v3 transcription (bounded concurrency)
  6. One whole-document structured summary (map-reduce only for very long docs)
     — deliberately detailed: language-mixed transcripts are summarized in the
     requested language WITHOUT dropping technical/clinical details
  7. Unicode PDF rendering with proper Arabic shaping (Noto Naskh / fallback)

Optional live progress: when a `job` + `callback` are supplied, every stage
POSTs an event to the main app so the UI can show live logs.

Blocking work (requests/ffmpeg/yt-dlp/sync SDK calls) runs inside
asyncio.to_thread so the single uvicorn worker stays responsive (health checks
and unrelated requests never queue behind a running job).
"""

import asyncio
import contextlib
import hashlib
import json
import logging
import math
import os
import re
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple
from urllib.parse import parse_qs, urlparse, urlsplit, urlunsplit

import httpx
import requests
from dotenv import load_dotenv
from fastapi import BackgroundTasks, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from groq import Groq
from openai import OpenAI
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import A4

load_dotenv()

# ── Logging (stdout, uvicorn streams it; secrets never logged) ────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)
log = logging.getLogger("audio2pdf")

has_openrouter_key = bool(os.getenv("OPENROUTER_API_KEY"))
if not has_openrouter_key:
    log.warning("OPENROUTER_API_KEY not configured — summarization disabled")
has_groq_key = bool(os.getenv("GROQ_API_KEY"))
if not has_groq_key:
    log.warning("GROQ_API_KEY not configured — transcription will fail")
log.info("audio2pdf service starting")

openrouter_client = OpenAI(
    api_key=os.getenv("OPENROUTER_API_KEY") or "",
    base_url="https://openrouter.ai/api/v1",
)
groq_client = Groq(api_key=os.getenv("GROQ_API_KEY") or "")

# ── Config ────────────────────────────────────────────────────────────────────
MAX_FILE_SIZE = 500 * 1024 * 1024  # 500 MB raw download cap
SAFE_TRANSCRIBE_BYTES = 24 * 1024 * 1024
# NOTE: Groq returns "413 Payload Too Large" well below 80MB on this plan
# (observed live on a normalized ~30MB file) — budget stays conservative at
# 24MB so chunk_audio() engages instead of shipping an over-limit single chunk.
MIN_CHUNK_SECONDS = 90
SUMMARY_SINGLE_PASS_CHARS = 60_000
SUMMARY_MODEL = "google/gemini-2.5-flash-lite"
GROQ_MODEL = os.getenv("GROQ_MODEL", "whisper-large-v3-turbo")
GROQ_PROMPT = (
    "Cours de médecine en français et darija algérienne: "
    "sémiologie, physiopathologie, diagnostic, traitement, QCM."
)
# Set GROQ_PROMPT_ENABLED=0 to send no prompt at all.
GROQ_PROMPT_ENABLED = (os.getenv("GROQ_PROMPT_ENABLED") or "1").strip() != "0"
# Known-good config (the one used before Dec 20, 2026): a chunk that fails on
# the primary model/prompt is retried once with it before the job fails.
GROQ_FALLBACK_MODEL = os.getenv("GROQ_FALLBACK_MODEL", "whisper-large-v3")
TRANSCRIBE_CONCURRENCY = 5

# YouTube transcript cache (Supabase REST, service-role only — never logged).
SUPABASE_URL = (
    os.getenv("SUPABASE_URL") or os.getenv("NEXT_PUBLIC_SUPABASE_URL") or ""
).rstrip("/")
SUPABASE_SERVICE_ROLE_KEY = os.getenv("SUPABASE_SERVICE_ROLE_KEY") or ""

# YouTube download behaviour.
YT_MAX_ATTEMPTS = max(1, int(os.getenv("YT_MAX_ATTEMPTS") or 3))  # per step
YT_RETRY_DELAY_SECONDS = float(os.getenv("YT_RETRY_DELAY_SECONDS") or 2)
YT_COOKIES_WITH_PROXY = (os.getenv("YT_COOKIES_WITH_PROXY") or "0").strip() == "1"
YTDLP_UPDATE_HOURS = float(os.getenv("YTDLP_UPDATE_HOURS") or 168)  # 0 disables

ALLOWED_EXTENSIONS = {
    ".mp3", ".wav", ".m4a", ".m4b", ".aac", ".ogg", ".oga",
    ".flac", ".mp4", ".webm", ".wma", ".opus",
}
ALLOWED_URL_SCHEMES = ("http://", "https://")

ALLOWED_ORIGINS = [
    o.strip()
    for o in (os.getenv("ALLOWED_ORIGINS") or "https://tbib.space,http://localhost:3000").split(",")
    if o.strip()
]
ALLOWED_CALLBACK_HOSTS = [
    o.strip().lower().lstrip("*")
    for o in (os.getenv("ALLOWED_CALLBACK_HOSTS") or "tbib.space,localhost,127.0.0.1").split(",")
    if o.strip()
]

app = FastAPI(title="Audio to PDF API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)

ARABIC_RANGE = re.compile(r"[\u0600-\u06FF]")

LANGUAGE_NAMES = {"fr": "français", "ar": "arabe (العربية)", "en": "English", "es": "español", "de": "Deutsch"}

# ── Progress reporting (live logs) ───────────────────────────────────────────


class ProgressReporter:
    """Posts stage events to the main app so the UI can show live logs."""

    def __init__(self, job: Optional[str], callback: Optional[str]):
        self.job = (job or "").strip()
        self.callback = (callback or "").strip()
        self.enabled = bool(self.job and self.callback)
        self.sequence = 0

    def validate_callback(self) -> bool:
        if not self.enabled:
            return False
        try:
            host = httpx.URL(self.callback).host.lower()
        except Exception:
            return False
        return any(host == h or host.endswith("." + h) for h in ALLOWED_CALLBACK_HOSTS)

    def ping(self) -> bool:
        """One probe POST — any HTTP response means the callback is reachable."""
        headers = {}
        secret = os.getenv("AUDIO_PROGRESS_SECRET")
        if secret:
            headers["x-audio-progress-secret"] = secret
        try:
            requests.post(
                self.callback,
                json={
                    "job": self.job,
                    "event": {"stage": "ping", "message": "service actif", "pct": 0},
                },
                headers=headers,
                timeout=4,
            )
            return True
        except Exception:
            return False

    def engage(self) -> None:
        """Validate callback host + one-shot connectivity probe; disables noisy retries."""
        if not self.job or not self.callback:
            self.enabled = False
            return
        if not self.validate_callback():
            log.warning("[job %s] callback host not allowed — live logs disabled", self.job[:8])
            self.enabled = False
            return
        if not self.ping():
            log.warning(
                "[job %s] progress callback unreachable at startup — live logs disabled for this job",
                self.job[:8],
            )
            self.enabled = False

    def emit(
        self,
        stage: str,
        message: str,
        pct: Optional[int] = None,
        level: str = "info",
        status: Optional[str] = None,
    ) -> None:
        self.sequence += 1
        log.info("[job %s] %s | %s (pct=%s)", (self.job or "-")[:8], stage, message, pct)
        if not self.enabled:
            return
        payload = {
            "job": self.job,
            "event": {
                "seq": self.sequence,
                "ts": int(time.time() * 1000),
                "stage": stage,
                "message": str(message)[:300],
                "pct": pct,
                "level": level,
                "status": status,
            },
        }
        headers = {}
        secret = os.getenv("AUDIO_PROGRESS_SECRET")
        if secret:
            headers["x-audio-progress-secret"] = secret
        try:
            requests.post(self.callback, json=payload, headers=headers, timeout=5)
        except Exception as exc:  # never fail the job because of logging
            log.warning("[job %s] progress post failed: %s", self.job[:8], exc)

    def done(self, message: str = "Terminé") -> None:
        self.emit("done", message, pct=100, status="done")

    def failed(self, message: str) -> None:
        self.emit("failed", message, level="error", status="failed")


# ── ff helpers ───────────────────────────────────────────────────────────────


def run_ffmpeg_sync(cmd: List[str], timeout: int = 600) -> Tuple[bool, str]:
    """Run an ffmpeg/ffprobe command; returns (ok, stderr_tail)."""
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    stderr_tail = (proc.stderr or "")[-4000:]
    return proc.returncode == 0, stderr_tail


def probe_audio(path: str) -> Dict[str, Any]:
    """Return duration (s), size (bytes) and a validation verdict."""
    cmd = [
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration,size,bit_rate",
        "-of", "json", path,
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    except subprocess.TimeoutExpired as exc:
        raise HTTPException(status_code=504, detail="Analyse du fichier audio trop lente (timeout).") from exc

    stderr = (proc.stderr or "").lower()
    if "moov atom not found" in stderr or "does not contain any stream" in stderr or "invalid data" in stderr:
        raise HTTPException(
            status_code=422,
            detail=(
                "Fichier audio invalide ou coupé (enregistrement interrompu). "
                "Relancez l'enregistrement puis réessayez l'upload."
            ),
        )
    if proc.returncode != 0:
        raise HTTPException(status_code=422, detail="Fichier audio illisible : ce format n'est pas reconnu.")

    try:
        info = json.loads(proc.stdout or "{}")
        fmt = info.get("format", {})
        duration = float(fmt.get("duration") or 0)
        size = int(fmt.get("size") or 0)
        bit_rate = int(fmt.get("bit_rate") or 0)
    except (ValueError, TypeError):
        duration, size, bit_rate = 0, 0, 0

    if duration <= 0 or size <= 0:
        raise HTTPException(status_code=422, detail="Fichier audio vide ou non lisible.")

    return {"duration": duration, "size": size, "bit_rate": bit_rate}


async def download_audio(url: str, expected_ext: str) -> Tuple[str, Dict[str, Any]]:
    """Streamed download with a hard size cap. Runs in a worker thread."""
    def _download() -> Tuple[str, Dict[str, Any]]:
        tmp_path = None
        try:
            with requests.get(url, stream=True, timeout=30, allow_redirects=True) as resp:
                content_length = int(resp.headers.get("content-length") or 0)
                if content_length > MAX_FILE_SIZE:
                    raise HTTPException(status_code=413, detail="Fichier audio trop volumineux (max 500 Mo).")
                resp.raise_for_status()
                suffix = expected_ext or Path(url.split("?", 1)[0]).suffix or ".mp3"
                digest = hashlib.sha256()  # cache key, hashed while writing
                with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                    tmp_path = tmp.name
                    downloaded = 0
                    for chunk in resp.iter_content(chunk_size=1024 * 1024):
                        downloaded += len(chunk)
                        if downloaded > MAX_FILE_SIZE:
                            raise HTTPException(status_code=413, detail="Fichier audio trop volumineux (max 500 Mo).")
                        tmp.write(chunk)
                        digest.update(chunk)
            return tmp_path, {"bytes": downloaded, "sha256": digest.hexdigest()}
        except HTTPException:
            _silent_unlink(tmp_path)
            raise
        except requests.RequestException as exc:
            _silent_unlink(tmp_path)
            raise HTTPException(
                status_code=502,
                detail="Impossible de télécharger le fichier audio (serveur source injoignable).",
            ) from exc
        except Exception as exc:
            _silent_unlink(tmp_path)
            raise HTTPException(status_code=500, detail="Erreur inattendue pendant le téléchargement.") from exc

    return await asyncio.to_thread(_download)


def _silent_unlink(path: Optional[str]) -> None:
    if not path:
        return
    try:
        os.unlink(path)
    except OSError:
        pass


async def normalize_audio(
    input_path: str, progress: ProgressReporter, trim_silence: bool = True
) -> Tuple[str, Dict[str, Any]]:
    """
    Single ffmpeg pass to 16 kHz mono MP3 with long-silence trimming (>2s).

    Why: whisper only needs 16 kHz mono → tiny files (≈10 MB per full hour),
    trimming lecture silences cuts billed Groq audio duration by ~20–30%,
    every codec/container mismatch disappears (AAC, opus, whatever), the 25 MB
    Groq limit stops being a hazard, and downstream `segment copy` slicing is
    always container-safe (MP3).
    """
    out_dir = tempfile.mkdtemp(prefix="norm_")
    out_path = str(Path(out_dir) / "norm.mp3")
    cmd_trimmed = [
        "ffmpeg", "-y", "-loglevel", "error", "-i", input_path,
        "-vn", "-ac", "1", "-ar", "16000",
        "-af", "silenceremove=stop_periods=-1:stop_duration=2:stop_threshold=-40dB",
        "-c:a", "libmp3lame", "-q:a", "5",
        out_path,
    ]
    cmd_plain = [
        "ffmpeg", "-y", "-loglevel", "error", "-i", input_path,
        "-vn", "-ac", "1", "-ar", "16000",
        "-c:a", "libmp3lame", "-q:a", "5",
        out_path,
    ]
    progress.emit(
        "normalize",
        "Conversion audio & suppression des silences (16 kHz mono)…" if trim_silence
        else "Conversion audio (16 kHz mono)…",
        pct=22,
    )

    info: Optional[Dict[str, Any]] = None
    ok, stderr = False, "silence trimming disabled"
    if trim_silence:
        ok, stderr = await asyncio.to_thread(run_ffmpeg_sync, cmd_trimmed, 900)
    if ok and os.path.exists(out_path) and os.path.getsize(out_path) > 0:
        try:
            info = probe_audio(out_path)
        except HTTPException:
            info = None

    # Safety fallback: if a very quiet recording got stripped by silenceremove,
    # retry plain 16 kHz mono MP3 conversion without silence trimming.
    if info is None:
        log.warning("silence-trimmed normalize failed/empty, retrying plain normalize: %s", stderr[:300])
        ok, stderr = await asyncio.to_thread(run_ffmpeg_sync, cmd_plain, 900)
        if not ok or not os.path.exists(out_path) or os.path.getsize(out_path) == 0:
            # Final fallback: keep original bytes (works for already-clean inputs)
            log.warning("normalize failed, falling back to raw copy: %s", stderr[:300])
            return input_path, probe_audio(input_path)
        info = probe_audio(out_path)

    progress.emit("normalize", "Conversion terminée", pct=30)
    return out_path, info


async def chunk_audio(
    normalized_path: str,
    info: Dict[str, Any],
    progress: ProgressReporter,
) -> List[str]:
    """Slice only when needed; MP3 segmentation is always container-safe."""
    size = info.get("size") or 0
    duration = info.get("duration") or 0
    if size <= SAFE_TRANSCRIBE_BYTES or duration <= 0 or not Path(normalized_path).suffix == ".mp3":
        return [normalized_path]

    out_dir = tempfile.mkdtemp(prefix="chunks_")
    # Sizing derived purely from the size ratio (with a 10% safety margin so
    # the floor() never lands a segment over the per-request budget).
    chunk_seconds = int(
        max(
            MIN_CHUNK_SECONDS,
            min(1800, math.floor(duration * (SAFE_TRANSCRIBE_BYTES / size) * 0.9)),
        )
    )
    output_pattern = str(Path(out_dir) / "part_%03d.mp3")
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error", "-i", normalized_path,
        "-f", "segment", "-segment_time", str(chunk_seconds),
        "-reset_timestamps", "1", "-c", "copy",
        output_pattern,
    ]
    progress.emit(
        "chunking",
        f"Découpage en tranches (~{chunk_seconds // 60} min) pour l'API…",
        pct=34,
    )

    def _slice() -> Tuple[bool, str]:
        return run_ffmpeg_sync(cmd, timeout=600)

    ok, _stderr = await asyncio.to_thread(_slice)
    if not ok:
        raise HTTPException(status_code=500, detail="Erreur interne pendant le découpage audio.")
    parts = sorted(str(p) for p in Path(out_dir).glob("part_*.mp3"))
    if not parts:
        raise HTTPException(status_code=500, detail="Erreur interne pendant le découpage audio.")
    return parts


def _is_groq_account_block(exc: Exception) -> bool:
    """Groq answers 400 `spend_limit_reached` when a spend alert blocks the org."""
    text = str(exc).lower()
    return "spend_limit_reached" in text or "blocked api access" in text


class TranscribeClientError(HTTPException):
    """Every failed chunk was rejected by Groq with a 4xx (not auth/429):
    the request itself is the problem, not the network."""


async def normalize_chunk_transcribe(
    tmp_path: str, progress: ProgressReporter, cleanup: List[str]
) -> Tuple[List[str], Dict[str, Any]]:
    """normalize → chunk → transcribe, with one last retry on plain (untrimmed)
    audio when Groq rejects every chunk of the silence-trimmed file.
    Returns (chunk texts, probe info of the audio that was transcribed)."""
    last_exc: Optional[HTTPException] = None
    for trim in (True, False):
        normalized_path, info = await normalize_audio(tmp_path, progress, trim_silence=trim)
        if normalized_path != tmp_path:
            cleanup.append(normalized_path)
        chunk_paths = await chunk_audio(normalized_path, info, progress)
        cleanup.extend(p for p in chunk_paths if p not in cleanup)
        try:
            return await transcribe_chunks(chunk_paths, progress), info
        except TranscribeClientError as exc:
            last_exc = exc
            if not trim:
                break
            log.warning("Groq rejected the silence-trimmed audio; retrying without silence trimming")
            progress.emit("normalize", "Nouvel essai sans suppression des silences…", pct=22)
    assert last_exc is not None
    raise last_exc


async def transcribe_chunks(
    chunk_paths: List[str],
    progress: ProgressReporter,
) -> List[str]:
    """Groq whisper (GROQ_MODEL, fallback GROQ_FALLBACK_MODEL), chunk-level auto language detection, bounded parallelism."""
    if len(chunk_paths) == 1:
        progress.emit("transcribe", "Transcription du document (IA)…", pct=45)
    else:
        progress.emit(
            "transcribe", f"Transcription en {len(chunk_paths)} tranches (IA)…", pct=45
        )

    sem = asyncio.Semaphore(TRANSCRIBE_CONCURRENCY)
    results: List[Optional[str]] = [None] * len(chunk_paths)
    fatal: list = []
    account_blocked: List[str] = []

    async def _one(idx: int, path: str) -> None:
        async with sem:
            def _call(model: str, prompt: Optional[str]) -> str:
                kwargs: Dict[str, Any] = {
                    "model": model,
                    # No `language=` override: whisper auto-detects per chunk,
                    # which is what mixed Arabic/French/English lectures need.
                    "response_format": "text",
                    "temperature": 0.0,
                }
                if prompt:
                    kwargs["prompt"] = prompt
                with open(path, "rb") as fh:
                    transcription = groq_client.audio.transcriptions.create(
                        file=(Path(path).name, fh.read()),
                        **kwargs,
                    )
                return (transcription if isinstance(transcription, str) else getattr(transcription, "text", "")) or ""

            primary = (GROQ_MODEL, GROQ_PROMPT if GROQ_PROMPT_ENABLED else None)
            fallback = (GROQ_FALLBACK_MODEL, None)
            # Attempt plan: primary, primary again (transient blips), then the
            # known-good config. Deterministic 4xx on primary skip straight to
            # the fallback; auth errors (401/403) stop everything.
            plan: List[Tuple[str, Optional[str]]] = [primary, primary]
            if fallback != primary:
                plan.append(fallback)

            last_err: Optional[Exception] = None
            text: Optional[str] = None
            attempt = 0
            while attempt < len(plan):
                model, prompt = plan[attempt]
                if attempt:
                    await asyncio.sleep(2)
                try:
                    text = await asyncio.to_thread(_call, model, prompt)
                    if attempt:
                        log.info(
                            "transcribe chunk %d/%d ok on attempt %d (model=%s prompt=%s)",
                            idx + 1, len(chunk_paths), attempt + 1, model, bool(prompt),
                        )
                    last_err = None
                    break
                except Exception as exc:
                    message = str(exc)
                    status_code = getattr(exc, "status_code", None)
                    log.warning(
                        "transcribe chunk %d/%d failed (attempt %d, model=%s, prompt=%s, size=%d B): %s status=%s %s",
                        idx + 1, len(chunk_paths), attempt + 1, model, bool(prompt),
                        os.path.getsize(path) if os.path.exists(path) else -1,
                        type(exc).__name__, status_code, message[:500],
                    )
                    if status_code == 413 or "too large" in message.lower() or "payload too large" in message.lower():
                        raise HTTPException(
                            status_code=422,
                            detail="Un extrait dépasse la taille max de l'API de transcription. Réessayez.",
                        ) from exc
                    last_err = exc
                    if status_code in (401, 403) or _is_groq_account_block(exc):
                        # Key/billing problem: every retry would fail the same way.
                        account_blocked.append(message[:300])
                        break
                    if (
                        isinstance(status_code, int)
                        and 400 <= status_code < 500
                        and status_code != 429
                        and plan[attempt] == primary
                        and fallback != primary
                    ):
                        # Same request would fail again: jump to the fallback.
                        attempt = plan.index(fallback)
                        continue
                    attempt += 1

            if text is None:
                code = getattr(last_err, "status_code", None)
                fatal.append((idx, code, f"{type(last_err).__name__}: {str(last_err)[:300]}"))
                progress.emit("transcribe", f"Tranche {idx + 1}/{len(chunk_paths)} en échec")
                return
            results[idx] = text
            done = sum(1 for r in results if r is not None)
            pct = 45 + int(40 * done / len(chunk_paths))
            progress.emit("transcribe", f"Tranche {done}/{len(chunk_paths)} transcrite", pct=pct)

    await asyncio.gather(*[_one(i, p) for i, p in enumerate(chunk_paths)])
    if fatal:
        log.error(
            "transcription failed on %d/%d chunks: %s",
            len(fatal), len(chunk_paths), "; ".join(f"#{i + 1} {e}" for i, _c, e in fatal[:5]),
        )
        if account_blocked:
            log.error("Groq account blocked (key or billing) — fix it in the Groq console: %s", account_blocked[0])
            raise HTTPException(
                status_code=503,
                detail="Le service de transcription est temporairement indisponible. Réessayez plus tard.",
            )
        client_only = all(
            isinstance(c, int) and 400 <= c < 500 and c not in (401, 403, 429) for _i, c, _e in fatal
        )
        raise (TranscribeClientError if client_only else HTTPException)(
            status_code=502,
            detail="La transcription IA a échoué sur une ou plusieurs tranches. Réessayez dans un instant.",
        )
    return [r or "" for r in results]


def detect_language(text: str, fallback: str = "en") -> str:
    """Best-effort text language detection for the summary prompt."""
    api_key = os.getenv("DETECTLANGUAGE_API_KEY")
    if not api_key or not text:
        return fallback
    sample = text[:1500]
    try:
        resp = requests.post(
            "https://ws.detectlanguage.com/0.2/detect",
            headers={"Authorization": f"Bearer {api_key}"},
            data={"q": sample},
            timeout=10,
        )
        resp.raise_for_status()
        detections = resp.json().get("data", {}).get("detections") or []
        if detections:
            return detections[0].get("language") or fallback
        return fallback
    except Exception as exc:
        log.warning("language detection failed: %s", exc)
        return fallback


def summary_prompt(name: str, text: str, section_hint: str = "") -> str:
    """
    Deliberately COMPLETE summary: the old prompt ("clearly and concisely")
    discarded medical detail. This one demands structure + all technical info.
    """
    return (
        f"Rédige une synthèse DÉTAILLÉE et STRUCTURÉE en français du transcript suivant{section_hint}. "
        f"IMPORTANT: ta réponse doit être ENTIÈREMENT en {name}.\n\n"
        "CONSIGNES:\n"
        "1. Marque des titres (##), sous-titres et listes à puces (markdown).\n"
        "2. NE RÉSUME PAS TROP COURT: conserve TOUTES les informations techniques et "
        "cliniques (définitions, classifications, signes/symptômes, examens, bilans, "
        "dosages, mécanismes, complications, traitements, contre-indications, cas cliniques).\n"
        "3. Le transcript peut mélanger plusieurs langues (arabe/français/anglais): traduis les "
        "concepts dans la langue demandée, en conservant la nomenclature latine/médicale d'origine "
        "entre parenthèses quand utile.\n"
        "4. Termine par un tableau récapitulatif des termes clés (terme | définition).\n"
        "5. N'invente rien: si une information est absente du transcript, ne l'ajoute pas.\n"
        "6. Longueur cible: environ 800 à 1200 mots — dense et enrichi, mais sans "
        "expansion inutile: chaque phrase doit porter une information.\n\n"
        f"TRANSCRIPT:\n\n{text}"
    )


async def summarize_transcript(full_text: str, language: str, progress: ProgressReporter) -> str:
    """
    Whole-document summary (parallel map-reduce for long transcripts) instead
    of the old per-10-minute-chunk summaries that produced disconnected minis.

    Resilience: one failed slice never aborts the pipeline — failed map parts
    are skipped (reduce works on whatever succeeded) and an empty result simply
    ships the PDF with the full transcript, no summary section.
    """
    if not has_openrouter_key or not full_text:
        return ""

    name = LANGUAGE_NAMES.get(language) or language
    progress.emit("summary", "Rédaction de la synthèse détaillée…", pct=88)

    def _call_llm_sync(prompt: str) -> str:
        response = openrouter_client.chat.completions.create(
            model=SUMMARY_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,
            max_tokens=8192,
        )
        return (response.choices[0].message.content or "").strip()

    async def _call_llm(prompt: str) -> Optional[str]:
        try:
            text = await asyncio.to_thread(_call_llm_sync, prompt)
            return text or None  # guard against empty 200 bodies
        except Exception as exc:
            log.warning("summary LLM call failed: %s", exc)
            return None

    try:
        if len(full_text) <= SUMMARY_SINGLE_PASS_CHARS:
            summary = await _call_llm(summary_prompt(name, full_text))
            if summary:
                return summary
            log.warning("single-pass summary empty/failed — shipping transcript-only PDF")
            return ""

        # map-reduce: dense per-slice extraction in parallel, then one merge.
        step = 40_000
        slices = [full_text[i : i + step] for i in range(0, len(full_text), step)]
        sem = asyncio.Semaphore(3)

        async def _map(idx: int, sl: str) -> Optional[str]:
            async with sem:
                return await _call_llm(
                    summary_prompt(
                        name,
                        sl,
                        section_hint=f" (PARTIE {idx + 1}/{len(slices)} du document)",
                    )
                )

        partials = await asyncio.gather(*[_map(i, s) for i, s in enumerate(slices)])
        # preserve document order; drop failed slices
        usable = [p for p in (p for p in partials) if p]
        if not usable:
            progress.emit("summary", "Synthèse indisponible — transcription complète jointe", level="warning")
            return ""

        progress.emit(
            "summary", f"{len(usable)}/{len(slices)} parties traitées — fusion finale…", pct=92
        )
        merged = await _call_llm(
            f"Fusionne ces synthèses partielles en UNE synthèse détaillée UNIQUE, "
            f"structure en titres markdown, SANS répétitions et SANS perdre d'informations, "
            f"en {name} uniquement:\n\n" + "\n\n---\n\n".join(usable)
        )
        if not merged:
            # Merge failed: fall back to joining the partials verbatim —
            # every detail survives, just less polished.
            progress.emit("summary", "Fusion indisponible — assemblage direct des parties", level="warning")
            return "\n\n---\n\n".join(usable)
        return merged
    except Exception as exc:
        log.warning("summary generation failed: %s", exc)

    return ""


# ── PDF rendering (Unicode + Arabic shaping) ─────────────────────────────────

_FONT_PATTERNS = [
    "DejaVuSans.ttf",
    "*DejaVuSans.ttf",
    "NotoNaskhArabic-Regular.ttf",
    "*NotoNaskhArabic-Regular.ttf",
    "*Amiri-Regular.ttf",
    # Windows-only candidates so LOCAL testing shapes Arabic the same way the
    # Linux container does (these files carry Arabic in local builds only).
    "arial.ttf",
    "tahoma.ttf",
    "segoeui.ttf",
]

FONT_CONF: Dict[str, Dict[str, Any]] = {}


def _register_unicode_fonts() -> None:
    """Find a system Arabic-capable font (fonts-noto-core docker package)."""
    # DejaVu Sans is preferred when present: it covers BOTH full Latin and
    # Arabic (incl. presentation forms), so mixed-language summaries (French
    # headings + Arabic terms) render in one font. Noto Naskh Arabic (in
    # fonts-noto-core) shows beautiful Arabic but its Latin coverage is poor
    # (French text drew as blank dots). Amiri is a graceful last resort.
    search_roots = ["/usr/share/fonts", "/usr/local/share/fonts", "C:/Windows/Fonts", "/System/Library/Fonts"]
    for root in search_roots:
        if not os.path.isdir(root):
            continue
        for pattern in _FONT_PATTERNS:
            matches = []
            try:
                matches = list(Path(root).rglob(pattern))
            except OSError:
                continue
            if matches:
                font_path = str(matches[0])
                try:
                    pdfmetrics.registerFont(TTFont("Unicode", font_path))
                    log.info("registered Unicode PDF font: %s", font_path)
                    FONT_CONF["regular"] = {"name": "Unicode", "arabic": True}
                    # Optional bold companion for markdown headings / bold runs
                    bold_candidates = [
                        str(Path(font_path).with_name(Path(font_path).stem + "-Bold.ttf")),
                        str(Path(font_path).with_name(Path(font_path).stem.replace("Sans", "Sans-Bold") + ".ttf")),
                        # Windows naming: arial.ttf → arialbd.ttf
                        str(Path(font_path).with_name(Path(font_path).stem[:-2] + "bd.ttf")),
                    ]
                    for bold_path in bold_candidates:
                        if os.path.isfile(bold_path):
                            try:
                                pdfmetrics.registerFont(TTFont("Unicode-Bold", bold_path))
                                log.info("registered bold PDF font: %s", bold_path)
                                break
                            except Exception as exc:
                                log.warning("bold font load failed: %s | %s", bold_path, exc)
                    return
                except Exception as exc:
                    log.warning("font load failed: %s | %s", font_path, exc)
    FONT_CONF["regular"] = {"name": "Helvetica", "arabic": False}
    log.info("no Arabic font found; falling back to Helvetica (latin-1 only)")


_register_unicode_fonts()


def _shape_text(text: str) -> str:
    """Shape+Bidi any text containing Arabic; latin text passes through."""
    if not ARABIC_RANGE.search(text):
        return text
    try:
        import arabic_reshaper
        from bidi.algorithm import get_display
        return get_display(arabic_reshaper.reshape(text))
    except Exception as exc:  # deps missing / shaping hiccup
        log.warning("arabic shaping unavailable: %s", exc)
        return text


def _wrap_lines(
    text: str,
    font_name: str,
    font_size: int,
    max_width: float,
    x_offset: float = 0.0,
) -> List[str]:
    """Greedy word wrap that splits at the measured character level at most."""
    out: List[str] = []
    usable_width = max_width - x_offset
    for paragraph in text.split("\n"):
        words = _shape_text(paragraph).split(" ")
        current = ""
        for word in words:
            candidate = f"{current} {word}".strip() if current else word
            if pdfmetrics.stringWidth(candidate, font_name, font_size) <= usable_width:
                current = candidate
                continue
            if current:
                out.append(current)
            # Very long words (URLs / shaped runs) get hard-split
            while pdfmetrics.stringWidth(word, font_name, font_size) > usable_width and word:
                # binary-ish search for max prefix that fits
                lo, hi = 1, len(word)
                best = 1
                while lo <= hi:
                    mid = (lo + hi) // 2
                    if pdfmetrics.stringWidth(word[:mid], font_name, font_size) <= max_width:
                        best, lo = mid, mid + 1
                    else:
                        hi = mid - 1
                out.append(word[:best])
                word = word[best:]
            current = word
        if current:
            out.append(current)
    return out


_ARABIC_RANGE = ARABIC_RANGE

_MD_HEADING_RE = re.compile(r"^#{1,6}\s+(.*)$")
_MD_BULLET_RE = re.compile(r"^([-*•])\s+(.*)$")
_MD_ORDERED_RE = re.compile(r"^(\d{1,3})[.)]\s+(.*)$")
_MD_RULE_RE = re.compile(r"^(-{3,}|\*{3,})$")
_PREAMBLE_RE = re.compile(r"^(voici|ci-dessous|ci-après)\b", re.I)


def _strip_md_emphasis(text: str) -> str:
    """Remove **bold** / *italic* markers, keep the words."""
    text = re.sub(r"\*\*([^*]+)\*\*", r"\1", text)
    text = re.sub(r"(?<![\w*])\*([^*\n]+)\*(?![\w*])", r"\1", text)
    return text


def _md_to_pdf_lines(text: str) -> List[str]:
    """
    Pragmatic markdown-lite for the PDF:
      - `## Title`        → heading marker line (##ND##…, drawn prominent)
      - `- item` / `* item` → "• item"
      - "1. item"         → kept as "1. item"
      - `---` rules       → blank separator
      - **bold**/*italic* → plain text
    """
    out: List[str] = []
    for raw in text.split("\n"):
        s = raw.strip()
        if not s:
            out.append("")
            continue
        if _MD_RULE_RE.match(s):
            out.append("")
            continue
        m = _MD_HEADING_RE.match(s)
        if m:
            out.append("##ND##" + _strip_md_emphasis(m.group(1)).strip())
            continue
        m = _MD_BULLET_RE.match(s)
        if m:
            out.append("• " + _strip_md_emphasis(m.group(2)).strip())
            continue
        m = _MD_ORDERED_RE.match(s)
        if m:
            out.append(f"{m.group(1)}. {_strip_md_emphasis(m.group(2)).strip()}")
            continue
        out.append(_strip_md_emphasis(s))
    # Drop a first line that is meta-commentary ("Voici une synthèse…")
    for i, line in enumerate(out):
        if line and not line.startswith("##ND##"):
            if _PREAMBLE_RE.match(line) and line.rstrip().endswith(":"):
                del out[i]
                break
            break
    return out


def generate_pdf(
    full_text: str,
    summary: str,
    source_title: str = "Transcription Audio",
    detected_language: str = "en",
) -> Tuple[str, str]:
    """Render the transcript PDF; returns (path, filename)."""
    temp_pdf_path = tempfile.NamedTemporaryFile(delete=False, suffix=".pdf").name
    font_conf = FONT_CONF.get("regular") or {"name": "Helvetica", "arabic": False}
    font_name = font_conf["name"]

    c = canvas.Canvas(temp_pdf_path, pagesize=A4)
    width, height = A4
    left, right = 18 * mm, width - 18 * mm
    max_text_width = right - left
    top = height - 20 * mm

    def new_page():
        c.showPage()

    y = top

    def draw_wrapped(text: str, size: int = 11, gap_after: int = 6, font: Optional[str] = None, x_offset: float = 0.0) -> None:
        nonlocal y
        f = font or font_name
        for line in _wrap_lines(text, f, size, max_text_width, x_offset=x_offset):
            if y < 20 * mm:
                new_page()
                y = top
            c.setFont(f, size)
            c.drawString(left + x_offset, y, line)
            y -= (size * 1.45)
        y -= gap_after

    def heading(text: str, size: int = 16):
        nonlocal y
        if y < 40 * mm:
            new_page()
            y = top
        display = _shape_text(text)
        f = font_name if (ARABIC_RANGE.search(text) or font_conf.get("arabic")) else "Helvetica"
        c.setFont(f, size)
        c.drawString(left, y, display)
        y -= size + 8

    # Title block
    heading(_shape_text(source_title or "Transcription Audio"), size=16)
    c.setFont("Helvetica", 9)
    meta = f"Langue détectée: {detected_language} • Généré par audio2pdf • {time.strftime('%Y-%m-%d %H:%M')}"
    c.drawString(left, y, meta)
    y -= 18

    # Summary section — markdown-lite preprocessed into block stream
    if summary:
        heading("Synthèse détaillée", size=13)
        for line in _md_to_pdf_lines(summary):
            s = line.strip()
            if not s:
                y -= 4
                continue
            if s.startswith("##ND##"):
                if y < 30 * mm:
                    new_page()
                    y = top
                display = _shape_text(s[6:])
                f = (
                    "Unicode-Bold"
                    if "Unicode-Bold" in pdfmetrics.getRegisteredFontNames()
                    else font_name
                )
                c.setFont(f, 12)
                c.drawString(left, y, display)
                y -= 12 * 1.5
                y -= 2
                continue
            if s.startswith("• "):
                # Deterministic bullets: drawn at a fixed column, text indented
                # (bidi reordering would otherwise float the bullet).
                if y < 25 * mm:
                    new_page()
                    y = top
                c.setFont(font_name, 11)
                c.drawString(left + 2, y, "•")
                draw_wrapped(s[2:], size=11, gap_after=2, x_offset=14)
                continue
            draw_wrapped(s, size=11, gap_after=2)
        if y < 60 * mm:
            new_page()

    heading("Transcription complète", size=13)
    draw_wrapped(full_text, size=10, gap_after=4)

    c.save()
    return temp_pdf_path, "transcript.pdf"


# ── Shared pipeline ──────────────────────────────────────────────────────────


def validate_url(url: str) -> Optional[str]:
    u = (url or "").strip()
    if not u:
        raise HTTPException(status_code=400, detail="URL manquante.")
    if not u.lower().startswith(ALLOWED_URL_SCHEMES):
        raise HTTPException(status_code=400, detail="URL invalide (http/https requis).")
    suffix = Path(u.split("?", 1)[0]).suffix.lower()
    if suffix and suffix not in ALLOWED_EXTENSIONS:
        # Unknown suffix: reject BUT with clear guidance (old behavior was a
        # bare 400 without detail)
        supported = ", ".join(sorted(ALLOWED_EXTENSIONS))
        raise HTTPException(status_code=400, detail=f"Extension non supportée ({supported}).")
    return suffix


def _sanitize_title(raw: Optional[str], url_stem: str) -> str:
    """Pick a human title: explicit param > URL stem; numeric/ID stems are junk."""
    t = (raw or "").strip()
    if t:
        t = re.sub(r"\.(mp3|wav|m4a|ogg|oga|flac|aac|m4b|opus|webm|mp4|wma)$", "", t, flags=re.I)
        t = re.sub(r"[_\-]+", " ", t).strip()
        if t and len(t) <= 120:
            return t
    stem = (url_stem or "").strip()
    if stem and not (stem.isdigit() and len(stem) >= 12):
        return stem[:90]
    return "Transcription Audio"


def cleanup_files(paths):
    for p in paths or []:
        _silent_unlink(p)


# ── Audio transcript cache (same Supabase rules as the YouTube cache) ────────
# The key is the SHA-256 of the file's exact bytes: the same recording is
# transcribed once whatever its name. Rows are only ever written under the hash
# THIS service computed from what it downloaded.

AUDIO_CACHE_TABLE = "audio_transcript_cache"
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def _clean_sha256(value: Optional[str]) -> Optional[str]:
    v = (value or "").strip().lower()
    return v if _SHA256_RE.match(v) else None


async def _audio_cache_request(method: str, path: str, **kwargs: Any) -> Optional[httpx.Response]:
    """One best-effort REST call: a cache problem must never break a job."""
    if not _cache_ready():
        return None
    headers = {**_cache_headers(), **kwargs.pop("headers", {})}
    try:
        async with httpx.AsyncClient(timeout=10) as client:
            resp = await client.request(
                method, f"{SUPABASE_URL}/rest/v1/{path}", headers=headers, **kwargs
            )
        if resp.status_code not in (200, 201, 204):
            log.warning("audio cache %s %s: HTTP %s", method, path, resp.status_code)
            return None
        return resp
    except Exception as exc:
        log.warning("audio cache %s %s failed: %s", method, path, exc)
        return None


async def _audio_cache_get(sha256: str, columns: str = "*") -> Optional[Dict[str, Any]]:
    resp = await _audio_cache_request(
        "GET", AUDIO_CACHE_TABLE,
        params={"content_sha256": f"eq.{sha256}", "select": columns},
    )
    if resp is None:
        return None
    try:
        rows = resp.json()
    except ValueError:
        return None
    return rows[0] if isinstance(rows, list) and rows else None


async def _audio_cache_put(sha256: str, row: Dict[str, Any]) -> None:
    await _audio_cache_request(
        "POST", AUDIO_CACHE_TABLE,
        json=[{"content_sha256": sha256, **row}],
        headers={"Prefer": "resolution=merge-duplicates,return=minimal"},
    )


async def _audio_cache_patch_summary(sha256: str, summary: str, lang: str) -> None:
    await _audio_cache_request(
        "PATCH", AUDIO_CACHE_TABLE,
        params={"content_sha256": f"eq.{sha256}"},
        json={"summary": summary, "summary_lang": lang},
        headers={"Prefer": "return=minimal"},
    )


async def _audio_cache_touch(sha256: str) -> None:
    await _audio_cache_request(
        "POST", "rpc/touch_audio_transcript_cache", json={"p_sha256": sha256}
    )


_audio_locks: Dict[str, List[Any]] = {}  # sha256 -> [lock, users]


@contextlib.asynccontextmanager
async def _audio_lock(sha256: str):
    """The same file uploaded twice at once is transcribed once: the second job
    waits, then finds the cache row."""
    entry = _audio_locks.setdefault(sha256, [asyncio.Lock(), 0])
    entry[1] += 1
    try:
        async with entry[0]:
            yield
    finally:
        entry[1] -= 1
        if entry[1] == 0:
            _audio_locks.pop(sha256, None)


async def _audio_from_cache(
    row: Dict[str, Any],
    sha256: str,
    summarize: bool,
    lang_hint: Optional[str],
    progress: ProgressReporter,
) -> Tuple[str, str, str]:
    """(transcript, summary, language) from a cache row."""
    text = (row.get("transcript") or "").strip()
    language = (
        lang_hint
        or (row.get("lang") or "").strip().lower()
        or await asyncio.to_thread(detect_language, text[:1500], "en")
    )
    progress.emit("cache", "Cet audio a déjà été transcrit — transcription réutilisée", pct=80)
    summary = ""
    if summarize:
        if row.get("summary") and row.get("summary_lang") == language:
            summary = row["summary"]
        else:
            summary = await summarize_transcript(text, language, progress)
            if summary:
                await _audio_cache_patch_summary(sha256, summary, language)
    await _audio_cache_touch(sha256)
    return text, summary, language


async def process_audio_pipeline(
    url: str,
    summarize: bool,
    lang_hint: Optional[str],
    title_hint: Optional[str],
    job: Optional[str],
    callback: Optional[str],
    sha256: Optional[str] = None,
) -> Tuple[str, str, str, List[str]]:
    """Full pipeline; returns (pdf_path, filename, detected_language, cleanup_paths).

    `sha256` (computed by the browser) only looks the cache up, so an already
    transcribed file needs no upload: `url` may then be empty.
    """
    started = time.time()
    progress = ProgressReporter(job, callback)
    progress.engage()
    lang_hint = (lang_hint or "").strip().lower() or None
    client_sha = _clean_sha256(sha256)
    cleanup: List[str] = []

    try:
        cache_state = "hit"
        cached = await _audio_cache_get(client_sha) if client_sha else None
        if cached:
            full_text, summary, language = await _audio_from_cache(
                cached, client_sha, summarize, lang_hint, progress
            )
        else:
            if client_sha and not (url or "").strip():
                raise HTTPException(
                    status_code=404,
                    detail="Transcription introuvable. Renvoyez le fichier audio.",
                )
            suffix = validate_url(url)
            progress.emit("download", "Téléchargement de l'audio…", pct=5)
            tmp_path, dl_info = await download_audio(url, suffix)
            cleanup.append(tmp_path)
            content_sha = dl_info["sha256"]

            async with _audio_lock(content_sha):
                cached = await _audio_cache_get(content_sha)
                if cached:
                    cache_state = "hit-after-download"
                    full_text, summary, language = await _audio_from_cache(
                        cached, content_sha, summarize, lang_hint, progress
                    )
                else:
                    cache_state = "miss"
                    progress.emit("probe", "Analyse du fichier…", pct=15)
                    probe_audio(tmp_path)

                    texts, info = await normalize_chunk_transcribe(tmp_path, progress, cleanup)
                    full_text = "\n\n".join(t for t in texts if t).strip()
                    if not full_text:
                        raise HTTPException(status_code=422, detail="Aucun contenu vocal détecté dans l'audio.")

                    # Spoken language (sampled across the first TWO chunks); the
                    # client's `lang`, when given, decides the summary language.
                    spoken = await asyncio.to_thread(
                        detect_language, "\n".join(texts[:2])[:1500], lang_hint or "en"
                    )
                    language = lang_hint or spoken

                    summary = ""
                    if summarize:
                        summary = await summarize_transcript(full_text, language, progress)

                    await _audio_cache_put(content_sha, {
                        "byte_size": dl_info["bytes"],
                        "duration_s": int(info.get("duration") or 0) or None,
                        "lang": spoken,
                        "transcript": full_text,
                        "summary": summary or None,
                        "summary_lang": language if summary else None,
                    })

        progress.emit("pdf", "Génération du PDF…", pct=95)
        cleaned_title = _sanitize_title(title_hint, Path((url or "").split("?", 1)[0]).stem)
        pdf_path, pdf_name = generate_pdf(full_text, summary, cleaned_title, language)
        cleanup.append(pdf_path)

        progress.done("PDF prêt")
        log.info(
            "job done in %.1fs | cache=%s | lang=%s | summary=%s | %d chars",
            time.time() - started, cache_state, language, bool(summary), len(full_text),
        )
        return pdf_path, pdf_name, language, cleanup
    except HTTPException as he:
        progress.failed(str(he.detail))
        cleanup_files(cleanup)
        raise
    except Exception as exc:
        progress.failed("Erreur interne du service audio.")
        log.exception("pipeline failure")
        cleanup_files(cleanup)
        raise HTTPException(status_code=500, detail="Erreur interne du service audio.") from exc


# ── Endpoints (same public contract as v1) ───────────────────────────────────


@app.get("/health")
async def health() -> Dict[str, Any]:
    ffmpeg_ok = False
    try:
        ffmpeg_ok, _ = run_ffmpeg_sync(["ffmpeg", "-version"], timeout=10)
    except Exception:
        ffmpeg_ok = False
    return {
        "status": "healthy",
        "ffmpeg_available": ffmpeg_ok,
        "has_groq_key": has_groq_key,
        "has_openrouter_key": has_openrouter_key,
        "unicode_font": FONT_CONF.get("regular", {}).get("name"),
    }


@app.get("/audio-to-pdf")
async def audio_to_pdf(
    background_tasks: BackgroundTasks,
    url: str = "",
    summarize: bool = True,
    lang: Optional[str] = None,
    title: Optional[str] = None,
    job: Optional[str] = None,
    callback: Optional[str] = None,
    sha256: Optional[str] = None,
):
    pdf_path, pdf_name, _language, cleanup = await process_audio_pipeline(
        url=url,
        summarize=summarize,
        lang_hint=lang,
        title_hint=title,
        job=job,
        callback=callback,
        sha256=sha256,
    )
    background_tasks.add_task(cleanup_files, cleanup)
    return FileResponse(path=pdf_path, filename=pdf_name, media_type="application/pdf")


@app.get("/audio-cache")
async def audio_cache_lookup(sha256: str = ""):
    """Has this exact file been transcribed already? Lets the app skip the upload."""
    clean = _clean_sha256(sha256)
    if not clean:
        raise HTTPException(status_code=400, detail="Empreinte invalide.")
    row = await _audio_cache_get(clean, columns="content_sha256")
    return {"hit": bool(row)}


_VTT_META_RE = re.compile(r"^(WEBVTT|Kind:|Language:|NOTE|Identifier:|Style:)")
_SRT_INDEX_RE = re.compile(r"^\d+$")
_VTT_TAG_RE = re.compile(r"<[^>]+>")


def _vtt_or_srt_to_text(path: Path) -> str:
    """Subtitle file → plain text (cue numbers/timestamps removed, rolling
    caption repetitions deduplicated)."""
    lines: List[str] = []
    prev: Optional[str] = None
    try:
        content = path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return ""
    for raw in content.splitlines():
        s = raw.strip()
        if not s:
            continue
        if _VTT_META_RE.match(s) or _SRT_INDEX_RE.match(s):
            continue
        if "-->" in s:
            continue
        if "<" in s:
            s = _VTT_TAG_RE.sub("", s).strip()
        if not s:
            continue
        if prev is not None and s == prev:
            continue
        prev = s
        lines.append(s)
    return "\n".join(lines).strip()


def _yt_sub_lang_rank(filename: str) -> int:
    """Candidates order: Arabic originals → French → English → anything."""
    name = filename.lower()
    if ".ar" in name:
        return 0
    if ".fr" in name:
        return 1
    if ".en" in name:
        return 2
    return 3


def _yt_video_id(url: str) -> Optional[str]:
    """Stable 11-char YouTube ID from any common link shape:
    youtu.be/ID, watch?v=ID, /shorts/ID, /embed/ID, /live/ID.
    Used as the transcript-cache key (raw URLs vary for the same video)."""
    try:
        p = urlparse((url or "").strip())
    except Exception:
        return None
    host = (p.netloc or "").lower()
    if host.startswith("www."):
        host = host[4:]
    v = ""
    if host == "youtu.be":
        v = p.path.strip("/").split("/")[0]
    elif host.endswith("youtube.com"):
        if p.path.startswith("/watch"):
            v = (parse_qs(p.query).get("v") or [""])[0]
        else:
            for prefix in ("/shorts/", "/embed/", "/live/"):
                if prefix in p.path:
                    v = p.path.split(prefix, 1)[1].split("/")[0]
                    break
    v = (v or "").strip()
    return v if len(v) == 11 else None


def _yt_fetch_subtitles(url: str, out_dir: str, runner: Optional["YtRunner"] = None) -> List[Path]:
    """Manual subs first, then auto-generated ones (ar → fr → en preference)."""
    cmd = [
        "yt-dlp", "--skip-download",
        "--write-subs", "--write-auto-subs",
        "--sub-langs", "ar,fr,en,ar-orig,fr-orig,en-orig",
        "--sub-format", "vtt/srt/best",
        "--no-playlist", "--no-warnings", "--quiet",
        "-o", str(Path(out_dir) / "yt.%(ext)s"),
        url,
    ]

    def _files() -> List[Path]:
        return sorted(
            list(Path(out_dir).glob("yt.*.vtt")) + list(Path(out_dir).glob("yt.*.srt"))
        )

    try:
        # A video without captions exits cleanly with no file: that is success.
        (runner or YtRunner()).run(
            "subtitles", cmd, timeout=240,
            succeeded=lambda proc: bool(_files()) or proc.returncode == 0,
        )
    except subprocess.TimeoutExpired:
        log.warning("[yt] subtitles fetch timed out — falling back to audio")
    return _files()


def _yt_fetch_title(url: str) -> Optional[str]:
    """Title via the public oEmbed endpoint — zero yt-dlp runs, zero proxy
    traffic (saves ~1–3 MB per call; oEmbed is not IP-blocked on datacenter
    ranges, unlike the extraction endpoints)."""
    try:
        r = requests.get(
            "https://www.youtube.com/oembed",
            params={"url": url, "format": "json"},
            timeout=10,
        )
        if r.ok:
            return ((r.json().get("title") or "").strip()[:120]) or None
    except Exception as exc:
        log.warning("yt oembed failed: %s", exc)
    return None


@app.get("/youtube-title")
async def youtube_title(url: str = ""):
    """Video title lookup for the AI dialog's title prefill."""
    params_url = (url or "").strip()
    if not _yt_video_id(params_url):
        raise HTTPException(status_code=400, detail="Lien YouTube invalide.")

    title = await asyncio.to_thread(_yt_fetch_title, params_url)
    if not title:
        raise HTTPException(status_code=504, detail="Titre de la vidéo indisponible pour le moment.")
    return {"url": params_url, "title": title}


def _yt_cookie_args() -> List[str]:
    """Optional YouTube cookies (datacenter-IP bot-check workaround).

    Set either YOUTUBE_COOKIES_FILE=/path/cookies.txt (Netscape format) or
    YOUTUBE_COOKIES with the cookies content:
      - a normal multiline Netscape paste, or
      - a ONE-LINE base64 encoding of the cookies file (recommended — immune
        to env panels that mangle newlines). Auto-detected: any value that
        does not start with "#" is treated as base64 and decoded.
    """
    path = os.getenv("YOUTUBE_COOKIES_FILE")
    if path and os.path.isfile(path):
        return ["--cookies", path]
    raw = os.getenv("YOUTUBE_COOKIES")
    if raw:
        if not raw.lstrip().startswith("#"):
            try:
                import base64

                decoded = base64.b64decode(
                    re.sub(r"\s+", "", raw), validate=True
                ).decode("utf-8")
                if decoded.lstrip().startswith("#"):
                    raw = decoded
                # else: keep the raw value — yt-dlp will error visibly and the
                # stderr tail will show the parse problem.
            except Exception:
                # Not valid base64 — fall through with the raw value.
                pass
        tmp = Path(tempfile.gettempdir()) / "yt_cookies.txt"
        try:
            tmp.write_text(raw, encoding="utf-8")
            return ["--cookies", str(tmp)]
        except OSError as exc:
            log.warning("could not write YOUTUBE_COOKIES temp file: %s", exc)
    return []


def _yt_classify(stderr: str) -> str:
    """Why yt-dlp failed — drives the retry decision and the student message."""
    s = (stderr or "").lower()
    if "confirm your age" in s or "age-restricted" in s or "age restricted" in s:
        return "age"
    if "not a bot" in s or "sign in to confirm" in s:
        return "bot"
    if "407" in s and "proxy" in s:
        return "proxy_auth"
    if "http error 403" in s or "403: forbidden" in s:
        return "forbidden"
    if "http error 429" in s or "too many requests" in s:
        return "throttled"
    if "private video" in s or "video unavailable" in s or "has been removed" in s:
        return "unavailable"
    if any(
        marker in s
        for marker in (
            "unable to connect to proxy", "tunnel connection failed", "connection reset",
            "connection aborted", "remote end closed connection", "timed out",
        )
    ):
        return "network"
    return "other"


# Worth another try from a different IP.
_YT_RETRYABLE = {"bot", "forbidden", "throttled", "network"}


def _yt_stderr_hint(stderr: str) -> Optional[str]:
    """Friendly French hint when YouTube rejects the request.

    The web app looks for « YouTube bloque » to suggest uploading the audio.
    """
    kind = _yt_classify(stderr)
    if kind in ("bot", "forbidden", "throttled"):
        return (
            "YouTube bloque temporairement nos requêtes. "
            "Réessayez dans quelques minutes ou envoyez directement le fichier audio."
        )
    if kind == "age":
        return (
            "Cette vidéo est soumise à une limite d'âge. "
            "Envoyez directement le fichier audio."
        )
    if kind == "unavailable":
        return "Cette vidéo est privée ou indisponible."
    return None


def _redact(text: str) -> str:
    """Never let proxy credentials reach the logs."""
    return re.sub(r"//[^/@\s]+@", "//***@", text or "")


def _yt_error_text(stderr: str) -> str:
    """yt-dlp's own ERROR lines; the tail alone is often just a library warning."""
    errors = [ln for ln in (stderr or "").splitlines() if ln.startswith("ERROR:")]
    return _redact(" | ".join(errors) or (stderr or "").strip())[-500:]


_YT_COOKIE_ARGS: List[str] = []  # populated at startup
_YT_PROXY = ""


def _proxy_with_session(proxy_url: str, session_id: str) -> str:
    """Pins a DataImpulse exit IP (about 30 minutes) by adding `sessid.<id>` to
    the proxy username. Rotating gateway ports only; any other proxy is returned
    unchanged. https://docs.dataimpulse.com/proxies/parameters/session-id
    """
    try:
        parts = urlsplit(proxy_url)
        host, port = (parts.hostname or "").lower(), parts.port
    except ValueError:
        return proxy_url
    if not host.endswith("dataimpulse.com") or port not in (823, 824) or "@" not in parts.netloc:
        return proxy_url
    userinfo, hostport = parts.netloc.rsplit("@", 1)
    user, colon, password = userinfo.partition(":")
    login, _, params = user.partition("__")
    kept = [p for p in params.split(";") if p and not p.startswith("sessid.")]
    user = f"{login}__{';'.join(kept + [f'sessid.{session_id}'])}"
    return urlunsplit(parts._replace(netloc=f"{user}{colon}{password}@{hostport}"))


class YtRunner:
    """Runs yt-dlp for ONE job: same exit IP for every step, and a new IP when
    YouTube refuses."""

    def __init__(self, job: str = "-"):
        self.job = (job or "-")[:8]
        self.use_session = True
        # Cookies of one account seen from hundreds of residential IPs look like
        # a bot, so with a proxy they are kept for age-restricted videos only.
        self.use_cookies = bool(_YT_COOKIE_ARGS) and (not _YT_PROXY or YT_COOKIES_WITH_PROXY)
        self.last_error = ""
        self.rotate()

    def rotate(self) -> None:
        self.session = uuid.uuid4().hex[:12]

    def args(self) -> List[str]:
        args: List[str] = list(_YT_COOKIE_ARGS) if self.use_cookies else []
        if _YT_PROXY:
            proxy = _proxy_with_session(_YT_PROXY, self.session) if self.use_session else _YT_PROXY
            args += ["--proxy", proxy, "--retries", "2", "--extractor-retries", "2"]
        return args

    def run(
        self,
        step: str,
        cmd: List[str],
        *,
        timeout: int,
        succeeded: Callable[["subprocess.CompletedProcess[str]"], bool],
        reset: Optional[Callable[[], None]] = None,
    ) -> "subprocess.CompletedProcess[str]":
        # The URL stays last: options are appended just before it.
        env = {**os.environ, "PYTHONWARNINGS": "ignore"}
        attempt = 0
        while True:
            attempt += 1
            if attempt > 1 and reset:
                reset()
            proc = subprocess.run(
                [*cmd[:-1], *self.args(), cmd[-1]],
                capture_output=True, text=True, timeout=timeout, env=env,
            )
            tag = "-" if not (_YT_PROXY and self.use_session) else self.session
            if succeeded(proc):
                self.last_error = ""
                log.info("[yt] [job %s] %s ok attempt=%d session=%s", self.job, step, attempt, tag)
                return proc
            kind = _yt_classify(proc.stderr)
            self.last_error = proc.stderr or ""
            log.warning(
                "[yt] [job %s] %s failed attempt=%d session=%s outcome=%s rc=%s: %s",
                self.job, step, attempt, tag, kind, proc.returncode, _yt_error_text(proc.stderr),
            )
            retry = attempt < YT_MAX_ATTEMPTS
            if kind == "proxy_auth" and self.use_session and retry:
                # The proxy refused the session username: use the plain one.
                self.use_session = False
            elif kind == "age" and _YT_COOKIE_ARGS and not self.use_cookies and retry:
                self.use_cookies = True
            elif kind in _YT_RETRYABLE:
                self.rotate()  # even on the last attempt: the next step starts fresh
                if not retry:
                    return proc
                time.sleep(YT_RETRY_DELAY_SECONDS)
            else:
                return proc


def _ytdlp_update() -> None:
    """YouTube changes its player often; an old yt-dlp fails in new ways."""
    try:
        proc = subprocess.run(
            [sys.executable, "-m", "pip", "install", "--quiet", "--upgrade",
             "--no-cache-dir", "--disable-pip-version-check", "yt-dlp", "yt-dlp-ejs"],
            capture_output=True, text=True, timeout=300,
        )
        if proc.returncode != 0:
            log.warning("[yt] yt-dlp update failed: %s", (proc.stderr or "").strip()[-300:])
            return
        version = subprocess.run(["yt-dlp", "--version"], capture_output=True, text=True, timeout=60)
        log.info("[yt] yt-dlp version %s", (version.stdout or "").strip())
    except Exception as exc:  # never affects the service
        log.warning("[yt] yt-dlp update failed: %s", exc)


async def _ytdlp_update_loop() -> None:
    while True:
        await asyncio.to_thread(_ytdlp_update)
        await asyncio.sleep(YTDLP_UPDATE_HOURS * 3600)


_background_tasks: List["asyncio.Task[None]"] = []


@app.on_event("startup")
async def _start_ytdlp_updates() -> None:
    if YTDLP_UPDATE_HOURS > 0:
        _background_tasks.append(asyncio.create_task(_ytdlp_update_loop()))


@app.on_event("startup")
def _init_yt_args() -> None:
    global _YT_PROXY
    cookie_args = _yt_cookie_args()
    _YT_COOKIE_ARGS[:] = cookie_args
    if cookie_args:
        log.info("[startup] yt-dlp cookies enabled via %s", cookie_args[-1])
    else:
        log.info("[startup] no YouTube cookies configured")
        env_file = os.getenv("YOUTUBE_COOKIES_FILE")
        raw = os.getenv("YOUTUBE_COOKIES")
        if env_file:
            log.warning(
                "[startup] YOUTUBE_COOKIES_FILE set to %r but the file was not found inside the container — cookies DISABLED",
                env_file,
            )
        elif raw:
            log.warning("[startup] YOUTUBE_COOKIES set but could not be written to temp file — cookies DISABLED")
    # Residential proxy (pay-per-GB). NEVER log it — it embeds credentials.
    _YT_PROXY = (os.getenv("YT_PROXY") or "").strip()
    if _YT_PROXY:
        sticky = _proxy_with_session(_YT_PROXY, "check") != _YT_PROXY
        log.info(
            "[startup] yt-dlp proxy enabled (one IP per job: %s, cookies with proxy: %s)",
            "yes" if sticky else "no, not a DataImpulse rotating gateway",
            "yes" if YT_COOKIES_WITH_PROXY else "only for age-restricted videos",
        )


# ── YouTube transcript cache (Supabase REST, service role) ───────────────────
# Goal: the same video must NEVER hit YouTube, the proxy or the AI pipeline
# twice. Errors and empty transcripts are never cached (callers guard this).


def _cache_ready() -> bool:
    return bool(SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY)


def _cache_headers() -> Dict[str, str]:
    return {
        "apikey": SUPABASE_SERVICE_ROLE_KEY,
        "Authorization": f"Bearer {SUPABASE_SERVICE_ROLE_KEY}",
    }


async def _cache_get(video_id: Optional[str]) -> Optional[Dict[str, Any]]:
    """Cached transcript row for a video_id — None on miss or any failure
    (a cache problem must never break the job)."""
    if not video_id or not _cache_ready():
        return None
    try:
        async with httpx.AsyncClient(timeout=8) as client:
            resp = await client.get(
                f"{SUPABASE_URL}/rest/v1/youtube_transcript_cache",
                params={"video_id": f"eq.{video_id}", "select": "*"},
                headers=_cache_headers(),
            )
            if resp.status_code == 200:
                rows = resp.json()
                if isinstance(rows, list) and rows:
                    return rows[0]
            else:
                # e.g. 404 = table/migration missing, 401 = bad service key
                log.warning("yt cache get: HTTP %s (cache skipped)", resp.status_code)
    except Exception as exc:
        log.warning("yt cache get failed: %s", exc)
    return None


async def _cache_put(
    video_id: str,
    *,
    title: Optional[str],
    lang: Optional[str],
    source: str,
    transcript: str,
    summary: Optional[str],
) -> None:
    """Upsert a SUCCESSFUL result (merge-duplicates on video_id). Best-effort."""
    text = (transcript or "").strip()
    if not video_id or not text or not _cache_ready():
        return
    try:
        async with httpx.AsyncClient(timeout=8) as client:
            resp = await client.post(
                f"{SUPABASE_URL}/rest/v1/youtube_transcript_cache",
                json=[{
                    "video_id": video_id,
                    "title": (title or "").strip() or None,
                    "lang": lang,
                    "source": source,
                    "transcript": text,
                    "summary": summary,
                    "char_count": len(text),
                }],
                headers={
                    **_cache_headers(),
                    "Prefer": "resolution=merge-duplicates,return=minimal",
                },
            )
            if resp.status_code not in (200, 201, 204):
                log.warning("yt cache put failed: HTTP %s", resp.status_code)
    except Exception as exc:
        log.warning("yt cache put failed: %s", exc)


async def _cache_touch(video_id: Optional[str]) -> None:
    """hit_count += 1 and last_hit_at = now() — atomic via RPC (PostgREST
    PATCH cannot increment a column). Best-effort."""
    if not video_id or not _cache_ready():
        return
    try:
        async with httpx.AsyncClient(timeout=8) as client:
            resp = await client.post(
                f"{SUPABASE_URL}/rest/v1/rpc/touch_youtube_transcript_cache",
                json={"p_video_id": video_id},
                headers=_cache_headers(),
            )
            if resp.status_code not in (200, 204):
                log.warning("yt cache touch failed: HTTP %s", resp.status_code)
    except Exception as exc:
        log.warning("yt cache touch failed: %s", exc)


async def _cache_patch_summary(video_id: Optional[str], summary: str) -> None:
    """Backfill a summary generated lazily on a later cache hit. Best-effort."""
    if not video_id or not (summary or "").strip() or not _cache_ready():
        return
    try:
        async with httpx.AsyncClient(timeout=8) as client:
            resp = await client.patch(
                f"{SUPABASE_URL}/rest/v1/youtube_transcript_cache",
                params={"video_id": f"eq.{video_id}"},
                json={"summary": summary.strip()},
                headers={**_cache_headers(), "Prefer": "return=minimal"},
            )
            if resp.status_code not in (200, 201, 204):
                log.warning("yt cache summary patch failed: HTTP %s", resp.status_code)
    except Exception as exc:
        log.warning("yt cache summary patch failed: %s", exc)


@app.get("/youtube-to-pdf")
async def youtube_to_pdf(
    background_tasks: BackgroundTasks,
    url: str = "",
    summarize: bool = True,
    lang: Optional[str] = None,
    title: Optional[str] = None,
    job: Optional[str] = None,
    callback: Optional[str] = None,
):
    progress = ProgressReporter(job, callback)
    progress.engage()
    started = time.time()

    # Cache key: the stable 11-char video ID — never the raw URL (the same
    # video can be linked as watch?v=…, youtu.be/…, /shorts/…, /embed/…).
    video_id = _yt_video_id(url)
    runner = YtRunner(job or video_id or "-")

    def _yt_download() -> Tuple[str, Dict[str, Any]]:
        out_dir = tempfile.mkdtemp(prefix="yt_")
        template = str(Path(out_dir) / "yt.%(ext)s")
        cmd = [
            "yt-dlp", "-x", "--audio-format", "mp3", "--audio-quality", "5",
            # Low-bitrate source audio (~48 kbps vs 128+): proxy traffic is
            # pay-per-GB, so ≈20 MB/hour instead of ≈55 MB. Whisper only needs
            # 16 kHz mono anyway. If Arabic transcription quality suffers,
            # switch to "ba[abr<=96]/worstaudio".
            "-f", "worstaudio[abr>=45]/bestaudio",
            "--no-playlist", "--no-progress",
            "-o", template,
            "--max-filesize", str(MAX_FILE_SIZE),
            url,
        ]

        def _clear() -> None:
            cleanup_files([str(p) for p in Path(out_dir).glob("*")])

        proc = runner.run(
            "audio", cmd, timeout=600,
            succeeded=lambda p: p.returncode == 0, reset=_clear,
        )
        if proc.returncode != 0:
            hint = _yt_stderr_hint(proc.stderr)
            detail = "Impossible de télécharger la piste YouTube."
            if hint:
                detail = f"{detail} — {hint}"
            raise HTTPException(status_code=502, detail=detail)
        files = sorted(Path(out_dir).glob("yt.*"))
        if not files:
            raise HTTPException(status_code=502, detail="Aucune piste audio récupérée depuis YouTube.")
        log.info("[yt] [job %s] downloaded %.1f MB", runner.job, files[0].stat().st_size / 1_048_576)
        return str(files[0]), {"out_dir": out_dir}

    cleanup: List[str] = []
    try:
        source_kind = "audio"
        lock_cm = _audio_lock(f"yt:{video_id}") if video_id else contextlib.nullcontext()

        async with lock_cm:
            cached = await _cache_get(video_id) if video_id else None
            cache_hit = bool(cached and (cached.get("transcript") or "").strip())

            if cache_hit:
                # ── Cache hit: skip YouTube, the proxy and the AI pipeline ──────
                full_text = (cached.get("transcript") or "").strip()
                source_kind = cached.get("source") or "audio"
                detected_language = (
                    (lang or "").strip().lower()
                    or (cached.get("lang") or "").strip().lower()
                    or detect_language(full_text[:1500], fallback="en")
                )
                summary = cached.get("summary") or ""
                if summarize and not summary and source_kind == "audio":
                    # Subtitle rows stay summary-less by design; audio transcripts
                    # get their summary generated lazily on this later hit.
                    progress.emit("cache", "Vidéo déjà traitée — génération de la synthèse manquante…", pct=88)
                    summary = await summarize_transcript(full_text, detected_language, progress)
                    if summary:
                        await _cache_patch_summary(video_id, summary)
                await _cache_touch(video_id)
                progress.emit(
                    "cache",
                    "Transcript servi depuis le cache (aucun téléchargement YouTube)",
                    pct=90,
                )
                log.info(
                    "[yt] cache hit video_id=%s source=%s (%d chars)",
                    video_id, source_kind, len(full_text),
                )
            else:
                # ── Fast path: subtitles (perfect quality, no IA cost) ─────────────
                progress.emit("subtitles", "Recherche de sous-titres YouTube…", pct=10)
                subs_dir = tempfile.mkdtemp(prefix="yt_subs_")
                candidates = await asyncio.to_thread(_yt_fetch_subtitles, url, subs_dir, runner)
                cleanup = [str(p) for p in Path(subs_dir).glob("*")]

                best_text = ""
                best_lang_tag = ""
                for f in sorted(candidates, key=lambda p: _yt_sub_lang_rank(p.name)):
                    text = _vtt_or_srt_to_text(f)
                    if len(text) >= 200:  # below that, captions are considered useless
                        best_text = text
                        parts = f.stem.split(".")
                        best_lang_tag = parts[1] if len(parts) > 1 else "auto"
                        break

                if best_text:
                    full_text = best_text
                    source_kind = "subtitles"
                    progress.emit(
                        "subtitles",
                        f"Sous-titres ({best_lang_tag}) utilisés — pas de transcription IA nécessaire",
                        pct=85,
                    )
                    log.info("[yt] subtitles used: %s (%d chars)", best_lang_tag, len(full_text))
                else:
                    # ── Fallback: same audio pipeline as local uploads ──────────────
                    progress.emit("download", "Aucun sous-titre exploitable — téléchargement de la piste audio…", pct=15)
                    tmp_path, meta = await asyncio.to_thread(_yt_download)
                    out_dir = meta.get("out_dir")
                    if out_dir:
                        cleanup.extend(str(p) for p in Path(out_dir).glob("*"))
                    cleanup.append(tmp_path)

                    progress.emit("probe", "Analyse du fichier…", pct=20)
                    probe_audio(tmp_path)

                    texts, info = await normalize_chunk_transcribe(tmp_path, progress, cleanup)
                    full_text = "\n\n".join(t for t in texts if t).strip()
                    if not full_text:
                        raise HTTPException(status_code=422, detail="Aucun contenu vocal détecté dans la piste.")

                detected_language = (lang or "").strip().lower() or detect_language(full_text[:1500], fallback="en")
                if best_text:
                    # Subtitles are already clean, human-written/generated text — the
                    # LLM synthesis adds nothing except latency and cost: skip it.
                    progress.emit("subtitles", "Sous-titres exploités — synthèse IA ignorée", pct=88)
                    summary = ""
                else:
                    summary = await summarize_transcript(full_text, detected_language, progress) if summarize else ""

            pdf_title = (
                (title or "").strip()
                or (cached or {}).get("title")
                or await asyncio.to_thread(_yt_fetch_title, url)
                or "Transcription YouTube"
            )

            # Cache successful results inside the lock so waiting duplicate jobs
            # immediately get a cache hit as soon as the lock releases.
            if video_id and not cache_hit:
                await _cache_put(
                    video_id,
                    title=pdf_title,
                    lang=detected_language,
                    source=source_kind,
                    transcript=full_text,
                    summary=summary or None,
                )

        progress.emit("pdf", "Génération du PDF…", pct=95)
        safe_title = _sanitize_title(pdf_title, "") or "Transcription YouTube"
        pdf_path, pdf_name = generate_pdf(full_text, summary, safe_title, detected_language)
        cleanup.append(pdf_path)

        progress.done("PDF prêt")
        log.info(
            "yt job done in %.1fs | source=%s | cache=%s | lang=%s | summary=%s | %d chars",
            time.time() - started, source_kind, "hit" if cache_hit else "miss",
            detected_language, bool(summary), len(full_text),
        )

        background_tasks.add_task(cleanup_files, cleanup)
        return FileResponse(path=pdf_path, filename=pdf_name, media_type="application/pdf")
    except HTTPException as he:
        progress.failed(str(he.detail))
        cleanup_files(cleanup)
        raise
    except Exception as exc:
        progress.failed("Erreur interne du service audio.")
        log.exception("youtube pipeline failure")
        cleanup_files(cleanup)
        raise HTTPException(status_code=500, detail="Erreur interne du service audio.") from exc


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)