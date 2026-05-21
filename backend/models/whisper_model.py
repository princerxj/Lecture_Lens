"""
Whisper Speech-to-Text transcription model.
Runs fully locally on CPU — core Deep Learning component.
Model: openai/whisper-small (recommended for this hardware)
"""
import logging
import time
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

# Global model cache — load once, reuse across requests
_whisper_model = None
_model_name = "small"  # Options: tiny, base, small, medium (avoid large on 16GB RAM)


def get_model(model_name: str = _model_name):
    """Load Whisper model, caching it in memory after first load."""
    global _whisper_model, _model_name

    if _whisper_model is not None and _model_name == model_name:
        return _whisper_model

    logger.info(f"Loading Whisper model: {model_name} (this may take 30-60 seconds first time)")

    try:
        import whisper
    except ImportError:
        raise ImportError(
            "OpenAI Whisper not installed. Run: pip install openai-whisper"
        )

    start = time.time()
    _whisper_model = whisper.load_model(model_name)
    _model_name = model_name
    elapsed = time.time() - start
    logger.info(f"Whisper model '{model_name}' loaded in {elapsed:.1f}s")
    return _whisper_model


def transcribe(audio_path: str, model_name: str = _model_name) -> dict:
    """
    Transcribe audio file to text using Whisper.
    
    Args:
        audio_path: Path to audio file (.wav, .mp3, etc.)
        model_name: Whisper model size
    
    Returns:
        dict with 'text' (full transcript) and 'segments' (timestamped)
    """
    if not Path(audio_path).exists():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    logger.info(f"Starting transcription: {audio_path} with model={model_name}")
    model = get_model(model_name)

    start = time.time()
    result = model.transcribe(
        audio_path,
        verbose=False,
        fp16=False,  # CPU mode — fp16 not supported
        language=None,  # Auto-detect language
    )
    elapsed = time.time() - start

    text = result.get("text", "").strip()
    segments = result.get("segments", [])

    logger.info(
        f"Transcription complete: {len(text.split())} words, "
        f"{len(segments)} segments, {elapsed:.1f}s elapsed"
    )

    return {
        "text": text,
        "segments": segments,
        "language": result.get("language", "unknown"),
        "duration_seconds": elapsed,
    }
