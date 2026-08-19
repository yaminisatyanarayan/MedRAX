"""
MediBridge — Patient-facing wrapper around MedRAX

MediBridge is an original contribution by Yamini Satyanarayan (MCA final year project, 2026).
It layers four patient-experience features on top of an unmodified MedRAX agent:

  1. SQLite audit log of every query (timestamp, query, response, language)
  2. Patient-friendly prompt wrapper (rewrites technical queries for layperson tone)
  3. Multilingual translation (English -> Hindi, Telugu, Kannada) via deep-translator
  4. Optional Telegram delivery of responses

Underlying framework: MedRAX
    Fallahpour, A. et al. "MedRAX: Medical Reasoning Agent for Chest X-ray."
    ICML 2025.
    https://github.com/bowang-lab/MedRAX

deep-translator is used in place of the originally specified googletrans==4.0.0-rc1
because that package pins httpx==0.13.3, which is incompatible with the entire
MedRAX dependency stack (gradio, langchain, openai, anthropic). deep-translator
hits the same free Google Translate endpoint, requires no API key, and stays
compatible with modern httpx.
"""

from __future__ import annotations

import os
import sqlite3
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import requests
from deep_translator import GoogleTranslator


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent
AUDIT_DB_PATH = PROJECT_ROOT / "medibridge_audit.db"

# Mapping: human-friendly UI label -> ISO code understood by deep-translator
SUPPORTED_LANGUAGES = {
    "English": "en",
    "Hindi": "hi",
    "Telugu": "te",
    "Kannada": "kn",
}


# ---------------------------------------------------------------------------
# 1. SQLite audit log
# ---------------------------------------------------------------------------

def _connect() -> sqlite3.Connection:
    """Open the audit DB, creating the schema if needed.

    `heatmap_path` was added in the MediBridge Grad-CAM contribution layer.
    Existing pre-XAI databases are migrated forward via ALTER TABLE.
    """
    conn = sqlite3.connect(AUDIT_DB_PATH)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS audit_log (
            id            INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp     TEXT NOT NULL,
            language      TEXT NOT NULL,
            query         TEXT NOT NULL,
            response      TEXT NOT NULL,
            heatmap_path  TEXT
        )
        """
    )
    # Forward-migrate old rows that pre-date the heatmap column.
    cols = {row[1] for row in conn.execute("PRAGMA table_info(audit_log)").fetchall()}
    if "heatmap_path" not in cols:
        conn.execute("ALTER TABLE audit_log ADD COLUMN heatmap_path TEXT")
    conn.commit()
    return conn


def log_query(
    query: str,
    response: str,
    language: str,
    heatmap_path: Optional[str] = None,
) -> int:
    """Append one row to the audit log. Returns the new row id.

    `heatmap_path` is set when the agent invoked HeatmapVisualizationTool
    during this turn — gives the evaluation chapter a record of which
    queries produced Grad-CAM overlays.
    """
    ts = datetime.now(timezone.utc).isoformat()
    with _connect() as conn:
        cur = conn.execute(
            "INSERT INTO audit_log (timestamp, language, query, response, heatmap_path) "
            "VALUES (?, ?, ?, ?, ?)",
            (ts, language, query, response, heatmap_path),
        )
        conn.commit()
        return cur.lastrowid


def get_audit_count() -> int:
    """Return the number of rows currently in the audit log (for verification)."""
    with _connect() as conn:
        return conn.execute("SELECT COUNT(*) FROM audit_log").fetchone()[0]


# ---------------------------------------------------------------------------
# 2. Patient-friendly prompt wrapperffF
# ---------------------------------------------------------------------------

PATIENT_FRIENDLY_PREAMBLE = (
    "You are a friendly medical assistant talking to a patient who is not a doctor. "
    "Use simple, reassuring language. Avoid heavy jargon; if a medical term is unavoidable, "
    "explain it in one short sentence. Do not make a diagnosis or prescribe treatment — "
    "instead, describe what is visible and recommend the patient discuss it with a qualified "
    "physician. Keep the answer under 150 words.\n\n"
    "Patient question: "
)


def make_patient_friendly(query: str) -> str:
    """Wrap a raw query with the patient-friendly preamble."""
    return PATIENT_FRIENDLY_PREAMBLE + query.strip()


# ---------------------------------------------------------------------------
# 3. Multilingual translation
# ---------------------------------------------------------------------------

def translate(text: str, target_language: str) -> str:
    """
    Translate `text` from English to `target_language`.

    `target_language` accepts either the friendly label ("Hindi") or the ISO code ("hi").
    English passthrough returns the text unchanged.
    """
    if not text:
        return text

    code = SUPPORTED_LANGUAGES.get(target_language, target_language).lower()
    if code == "en":
        return text

    try:
        return GoogleTranslator(source="en", target=code).translate(text)
    except Exception as e:
        # Translation should never crash the patient flow — fall back to English
        # with an inline note so the user knows what happened.
        return f"{text}\n\n[Translation to {target_language} unavailable: {e}]"


# ---------------------------------------------------------------------------
# 3b. Voice response (text-to-speech)
# ---------------------------------------------------------------------------

# Generated TTS clips live under temp/voice/ alongside the existing temp assets.
VOICE_OUTPUT_DIR = PROJECT_ROOT / "temp" / "voice"

# Keep only the most recent N clips so the folder doesn't grow without bound.
_MAX_VOICE_FILES = 20


def _cleanup_old_voice_files(keep: int = _MAX_VOICE_FILES) -> None:
    """Delete all but the `keep` most-recent generated voice clips."""
    try:
        clips = sorted(
            VOICE_OUTPUT_DIR.glob("voice_*.mp3"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        for stale in clips[keep:]:
            try:
                stale.unlink()
            except OSError:
                pass
    except Exception:
        # Cleanup is best-effort; never let it break the voice flow.
        pass


def generate_voice_response(text: str, language: str) -> Optional[str]:
    """Convert a (already-translated) response into a spoken MP3 clip.

    Thin wrapper around voice_handler.text_to_speech that owns the temp-file
    path and prunes old clips. The interface calls this after a response is
    generated when Voice Mode is enabled.

    Args:
        text: The response text, already in the target `language`.
        language: Friendly label ("English"/"Hindi"/"Telugu"/"Kannada") or an
            ISO code ("en"/"hi"/"te"/"kn").

    Returns:
        Path to the generated MP3 on success, or None on failure (empty text,
        no internet, unsupported language). Never raises.
    """
    if not text or not text.strip():
        return None

    # Lazy import keeps Whisper/gTTS out of the import graph until voice is used.
    from voice_handler import text_to_speech

    VOICE_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    code = SUPPORTED_LANGUAGES.get(language, language)

    timestamp = int(time.time() * 1000)  # ms granularity avoids same-second clobber
    output_path = str(VOICE_OUTPUT_DIR / f"voice_{timestamp}_{code}.mp3")

    result = text_to_speech(text=text, language_code=code, output_path=output_path)
    if result:
        _cleanup_old_voice_files()
    return result


# ---------------------------------------------------------------------------
# 4. Telegram delivery
# ---------------------------------------------------------------------------

def send_telegram(message: str) -> bool:
    """
    Send `message` to the configured Telegram chat.

    Reads TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID from env vars. If either is
    missing, the function silently no-ops and returns False — Telegram is an
    optional channel, not a required one.
    """
    token = os.getenv("TELEGRAM_BOT_TOKEN")
    chat_id = os.getenv("TELEGRAM_CHAT_ID")
    if not token or not chat_id:
        return False

    url = f"https://api.telegram.org/bot{token}/sendMessage"
    try:
        r = requests.post(
            url,
            json={"chat_id": chat_id, "text": message[:4000]},  # 4096 is Telegram's hard limit
            timeout=10,
        )
        return r.ok
    except requests.RequestException:
        return False


# ---------------------------------------------------------------------------
# 5. End-to-end orchestration
# ---------------------------------------------------------------------------

def medibridge_process(
    query: str,
    agent_callable,
    language: str = "English",
    send_to_telegram: bool = False,
) -> str:
    """
    Full MediBridge pipeline.

    Args:
        query: raw user question (English).
        agent_callable: callable that takes a single string prompt and returns the
            agent's English response. The wiring in main.py adapts the MedRAX
            LangGraph workflow into this simple shape.
        language: target output language ("English" / "Hindi" / "Tamil" / "Kannada").
        send_to_telegram: if True, also push the translated response to Telegram.

    Returns:
        The translated, patient-friendly response.
    """
    friendly_prompt = make_patient_friendly(query)
    english_response = agent_callable(friendly_prompt)
    translated_response = translate(english_response, language)

    log_query(query=query, response=translated_response, language=language)

    if send_to_telegram:
        send_telegram(translated_response)

    return translated_response


# ---------------------------------------------------------------------------
# Standalone smoke test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("MediBridge standalone smoke test")
    print("-" * 60)

    sample_en = (
        "On the chest X-ray there are bilateral interstitial opacities and a "
        "small right pleural effusion."
    )

    for lang in ("English", "Hindi", "Telugu", "Kannada"):
        translated = translate(sample_en, lang)
        print(f"[{lang}] {translated}")

    # Round-trip the audit log so the DB and table are created
    rid = log_query(
        query="Smoke test query",
        response="Smoke test response",
        language="English",
    )
    print("-" * 60)
    print(f"Audit row inserted, id={rid}, total rows={get_audit_count()}")
    print(f"Audit DB path: {AUDIT_DB_PATH}")

    if os.getenv("TELEGRAM_BOT_TOKEN") and os.getenv("TELEGRAM_CHAT_ID"):
        ok = send_telegram("MediBridge smoke test ping")
        print(f"Telegram delivery attempted: ok={ok}")
    else:
        print("Telegram env vars not set — skipping delivery test (this is fine).")
