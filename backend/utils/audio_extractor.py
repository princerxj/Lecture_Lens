"""
Audio extraction from video files using MoviePy.
Falls back to direct use if file is already audio.
"""
import os
import logging
from pathlib import Path
import moviepy

logger = logging.getLogger(__name__)

AUDIO_EXTENSIONS = {".mp3", ".wav", ".m4a", ".ogg", ".flac"}
VIDEO_EXTENSIONS = {".mp4", ".mkv", ".avi", ".webm"}


def extract_audio(input_path: str, output_dir: str = "uploads") -> str:
    """
    Extract audio from a video file or return the path if already audio.
    Returns path to the extracted .wav file.
    """
    input_path = Path(input_path)
    ext = input_path.suffix.lower()

    if ext in AUDIO_EXTENSIONS:
        logger.info(f"File is already audio format: {input_path}")
        # Convert to wav for uniform processing
        if ext == ".wav":
            return str(input_path)
        return _convert_to_wav(str(input_path), output_dir)

    if ext in VIDEO_EXTENSIONS:
        logger.info(f"Extracting audio from video: {input_path}")
        return _extract_from_video(str(input_path), output_dir)

    raise ValueError(f"Unsupported file extension: {ext}")


def _extract_from_video(video_path: str, output_dir: str) -> str:
    """Extract audio track from video using MoviePy."""
    try:
        try:
            from moviepy.editor import VideoFileClip
        except ImportError:
            from moviepy import VideoFileClip
    except ImportError:
        raise ImportError("MoviePy not installed. Run: pip install moviepy")

    output_path = os.path.join(output_dir, Path(video_path).stem + "_audio.wav")

    logger.info(f"Extracting audio to {output_path}")
    with VideoFileClip(video_path) as clip:
        if clip.audio is None:
            raise ValueError("Video file has no audio track.")
        clip.audio.write_audiofile(output_path, logger=None)

    logger.info(f"Audio extracted: {output_path}")
    return output_path


def _convert_to_wav(audio_path: str, output_dir: str) -> str:
    """Convert audio file to WAV format using pydub."""
    try:
        from pydub import AudioSegment
    except ImportError:
        # If pydub not available, return as-is — Whisper handles most formats
        logger.warning("pydub not available, using file as-is")
        return audio_path

    output_path = os.path.join(output_dir, Path(audio_path).stem + ".wav")
    audio = AudioSegment.from_file(audio_path)
    audio.export(output_path, format="wav")
    logger.info(f"Converted to WAV: {output_path}")
    return output_path
