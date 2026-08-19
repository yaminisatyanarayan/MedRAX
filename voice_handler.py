"""
Voice Handler for MediBridge
============================
Author: L Yamini (MCA Final Year Project)

Adds two voice capabilities to the patient-facing MediBridge layer:

  1. Speech-to-text via OpenAI Whisper ("base" model, ~150 MB, runs locally).
  2. Text-to-speech via gTTS (Google Text-to-Speech, free, needs internet).

Both support the four MediBridge languages: English (en), Hindi (hi),
Kannada (kn), Telugu (te).

The Whisper model is loaded lazily ONCE and cached in a module-level global,
so the 150 MB weights are read from disk a single time per process (the first
transcription pays the load cost; every call after reuses it). This mirrors the
lazy-singleton pattern already used in confidence_display.py / gradcam_visualizer.py.

Part of the MediBridge contribution layer on top of MedRAX
(Fallahpour et al., ICML 2025).
"""

from __future__ import annotations

import os
from typing import Optional


# ---------------------------------------------------------------------------
# Language support
# ---------------------------------------------------------------------------
# Whisper and gTTS both accept the same ISO-639-1 codes we already use in
# medibridge.SUPPORTED_LANGUAGES, so the mapping is mostly an identity guard
# that also tolerates the friendly UI labels ("Hindi") just in case a caller
# passes one through.
_LANGUAGE_CODE_MAP = {
    "english": "en", "en": "en",
    "hindi": "hi", "hi": "hi",
    "kannada": "kn", "kn": "kn",
    "telugu": "te", "te": "te",
}

# Codes that Whisper / gTTS understand for this project.
_SUPPORTED_CODES = {"en", "hi", "kn", "te"}


def _normalize_language_code(language_code: str) -> str:
    """Map a friendly label or ISO code to a supported ISO-639-1 code.

    Falls back to English ("en") for anything unrecognized so the voice
    features degrade gracefully rather than raising.
    """
    if not language_code:
        return "en"
    return _LANGUAGE_CODE_MAP.get(language_code.strip().lower(), "en")


# ---------------------------------------------------------------------------
# 1. Speech-to-text (Whisper, local)
# ---------------------------------------------------------------------------

# Module-level cache for the Whisper model. Loaded lazily on first use.
_WHISPER_MODEL = None


def _get_whisper_model():
    """Load the Whisper "base" model once and cache it globally.

    The first call downloads (~150 MB on a cold machine) and/or loads the
    weights, which can take a couple of minutes; subsequent calls are instant.

    Returns:
        The loaded Whisper model, or None if Whisper could not be imported
        or the model failed to load.
    """
    global _WHISPER_MODEL
    if _WHISPER_MODEL is None:
        try:
            import whisper  # imported lazily so app startup isn't blocked

            print("[voice_handler] Loading Whisper 'base' model (first call may take a few minutes)...")
            _WHISPER_MODEL = whisper.load_model("base")
            print("[voice_handler] Whisper model loaded.")
        except Exception as e:  # pragma: no cover - environment/network dependent
            print(f"[voice_handler] ERROR: could not load Whisper model: {e}")
            return None
    return _WHISPER_MODEL


def transcribe_audio(audio_file_path: str, language_code: str = "en") -> Optional[str]:
    """Transcribe a recorded audio file to text using Whisper.

    Args:
        audio_file_path: Path to the recorded audio file (wav/mp3/m4a/etc.).
            Whisper uses ffmpeg under the hood, so ffmpeg must be installed.
        language_code: One of "en", "hi", "kn", "te" (friendly labels like
            "Hindi" are also accepted). Tells Whisper which language to expect,
            which improves accuracy over auto-detection.

    Returns:
        The transcribed text (stripped), or None if transcription failed or
        produced no text. Failures are logged to stdout and never raise.
    """
    if not audio_file_path or not os.path.exists(audio_file_path):
        print(f"[voice_handler] ERROR: audio file not found: {audio_file_path!r}")
        return None

    model = _get_whisper_model()
    if model is None:
        return None

    code = _normalize_language_code(language_code)

    try:
        # fp16=False -> CPU-safe (the rest of the MediBridge runtime is CPU).
        result = model.transcribe(audio_file_path, language=code, fp16=False)
        text = (result.get("text") or "").strip()
        if not text:
            print("[voice_handler] WARNING: transcription returned empty text.")
            return None
        return text
    except Exception as e:
        print(f"[voice_handler] ERROR: transcription failed: {e}")
        return None


# ---------------------------------------------------------------------------
# 2. Text-to-speech (gTTS, needs internet)
# ---------------------------------------------------------------------------

def text_to_speech(
    text: str,
    language_code: str = "en",
    output_path: str = "voice_response.mp3",
) -> Optional[str]:
    """Synthesize `text` to an MP3 file using gTTS.

    Args:
        text: The text to speak (already in the target language).
        language_code: One of "en", "hi", "kn", "te" (friendly labels accepted).
        output_path: Where to write the generated MP3.

    Returns:
        `output_path` on success, or None on failure (e.g. no internet, empty
        text, or an unsupported language). Failures are logged and never raise.

    Note:
        gTTS calls Google's free translate-TTS endpoint and therefore needs an
        internet connection, exactly like the existing deep-translator path in
        medibridge.translate().
    """
    if not text or not text.strip():
        print("[voice_handler] WARNING: empty text passed to text_to_speech; skipping.")
        return None

    code = _normalize_language_code(language_code)
    if code not in _SUPPORTED_CODES:
        print(f"[voice_handler] WARNING: unsupported TTS language {language_code!r}; defaulting to English.")
        code = "en"

    try:
        from gtts import gTTS  # imported lazily

        # Ensure the parent directory exists.
        parent = os.path.dirname(os.path.abspath(output_path))
        os.makedirs(parent, exist_ok=True)

        tts = gTTS(text=text, lang=code, slow=False)
        tts.save(output_path)
        return output_path
    except Exception as e:
        # Most commonly a network error (gTTS needs internet) — log and move on
        # so the chat keeps working in text-only mode.
        print(f"[voice_handler] ERROR: text-to-speech failed ({language_code}): {e}")
        return None


# ---------------------------------------------------------------------------
# Standalone smoke test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import sys

    if len(sys.argv) >= 2 and sys.argv[1] == "tts":
        # python voice_handler.py tts hi "namaste"
        lang = sys.argv[2] if len(sys.argv) > 2 else "en"
        msg = sys.argv[3] if len(sys.argv) > 3 else "This is a MediBridge voice test."
        out = text_to_speech(msg, lang, f"voice_test_{lang}.mp3")
        print(f"TTS output: {out}")
    elif len(sys.argv) >= 3 and sys.argv[1] == "stt":
        # python voice_handler.py stt <audio_path> [lang]
        lang = sys.argv[3] if len(sys.argv) > 3 else "en"
        print("Transcription:", transcribe_audio(sys.argv[2], lang))
    else:
        print("Usage:")
        print("  python voice_handler.py tts <lang> <text>     # text-to-speech")
        print("  python voice_handler.py stt <audio_path> <lang>  # speech-to-text")
