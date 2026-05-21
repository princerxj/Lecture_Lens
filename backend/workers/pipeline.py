"""
Main pipeline orchestrator.
Runs as a background task in FastAPI (no Celery needed for local deployment).

Pipeline stages:
1. Audio extraction (MoviePy)
2. Transcription (Whisper-small, local DL)
3. Chunking (intelligent sentence-boundary splitting)
4. Summarization (distilBART, local DL)
5. Definition extraction (regex + pattern matching)
6. Question generation (T5 or heuristic)
7. Evaluation (WER logging, ROUGE scoring)
"""
import logging
import os
import traceback
from datetime import datetime
from typing import List, Dict, Any

from api.job_store import job_store
from utils.audio_extractor import extract_audio
from utils.chunker import chunk_transcript, estimate_duration_minutes
from utils.evaluator import compute_rouge
from models.whisper_model import transcribe
from models.bart_model import summarize_chunk, extract_definitions, generate_questions

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.FileHandler("pipeline.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


def run_pipeline(job_id: str, file_path: str):
    """
    Full end-to-end pipeline for a single lecture file.
    Updates job_store at each stage for real-time progress tracking.
    """
    logger.info(f"=== Pipeline START: job_id={job_id} file={file_path} ===")

    try:
        # ──────────────────────────────────────────
        # STAGE 1: Audio Extraction
        # ──────────────────────────────────────────
        _update(job_id, 5, "Extracting audio from file...")
        audio_path = extract_audio(file_path, output_dir="uploads")
        logger.info(f"Audio extracted: {audio_path}")

        # ──────────────────────────────────────────
        # STAGE 2: Transcription (Whisper)
        # ──────────────────────────────────────────
        _update(job_id, 15, "Loading Whisper model (first time may take a minute)...")
        transcription_result = transcribe(audio_path)

        full_transcript = transcription_result["text"]
        language = transcription_result.get("language", "en")
        transcription_time = transcription_result.get("duration_seconds", 0)

        logger.info(
            f"Transcription complete: language={language}, "
            f"words={len(full_transcript.split())}, "
            f"time={transcription_time:.1f}s"
        )
        _update(job_id, 35, f"Transcription complete ({len(full_transcript.split())} words detected)")

        # ──────────────────────────────────────────
        # STAGE 3: Chunking
        # ──────────────────────────────────────────
        _update(job_id, 40, "Chunking transcript into segments...")
        chunks = chunk_transcript(full_transcript)
        estimated_duration = estimate_duration_minutes(full_transcript)
        logger.info(f"Created {len(chunks)} chunks, ~{estimated_duration:.1f} min lecture")
        _update(job_id, 43, f"Split into {len(chunks)} segments (~{estimated_duration:.0f} min lecture)")

        # ──────────────────────────────────────────
        # STAGE 4 + 5 + 6: Summarize, Extract, Question-Gen per chunk
        # ──────────────────────────────────────────
        _update(job_id, 45, "Loading summarization model (distilBART)...")

        processed_chunks = []
        all_definitions = []
        all_questions = []

        for i, chunk in enumerate(chunks):
            chunk_progress = 45 + int((i / max(len(chunks), 1)) * 40)
            _update(
                job_id,
                chunk_progress,
                f"Summarizing segment {i + 1} of {len(chunks)}..."
            )

            summary = summarize_chunk(chunk)
            defs = extract_definitions(chunk)
            questions = generate_questions(chunk) if i < 3 else []  # QGen for first 3 chunks

            processed_chunks.append({
                "chunk_index": i + 1,
                "original_text": chunk,
                "summary": summary,
                "word_count": len(chunk.split()),
            })

            # Deduplicate definitions by term
            seen = {d["term"].lower() for d in all_definitions}
            for d in defs:
                if d["term"].lower() not in seen:
                    all_definitions.append(d)
                    seen.add(d["term"].lower())

            all_questions.extend(questions)

        logger.info(f"All chunks processed: {len(processed_chunks)} summaries, {len(all_definitions)} definitions")

        # ──────────────────────────────────────────
        # STAGE 7: Evaluation
        # ──────────────────────────────────────────
        _update(job_id, 87, "Computing evaluation metrics...")

        # ROUGE: compare first chunk raw vs summary
        rouge_scores = {}
        if processed_chunks:
            rouge_scores = compute_rouge(
                reference=processed_chunks[0]["original_text"],
                hypothesis=processed_chunks[0]["summary"]
            )
            logger.info(f"ROUGE scores (chunk 1): {rouge_scores}")

        # ──────────────────────────────────────────
        # STAGE 8: Assemble Final Result
        # ──────────────────────────────────────────
        _update(job_id, 95, "Assembling structured notes...")

        result = _build_result(
            job_id=job_id,
            full_transcript=full_transcript,
            chunks=processed_chunks,
            definitions=all_definitions,
            questions=list(dict.fromkeys(all_questions))[:10],  # deduplicate
            language=language,
            rouge_scores=rouge_scores,
            estimated_duration=estimated_duration,
        )

        # Cleanup temp audio
        _cleanup([audio_path, file_path])

        # Mark job complete
        job_store.update_job(
            job_id,
            status="completed",
            progress=100,
            stage="Notes generated successfully!",
            result=result,
            completed_at=datetime.utcnow().isoformat(),
        )
        logger.info(f"=== Pipeline COMPLETE: job_id={job_id} ===")

    except Exception as e:
        error_msg = str(e)
        tb = traceback.format_exc()
        logger.error(f"Pipeline FAILED for job_id={job_id}: {error_msg}\n{tb}")
        job_store.update_job(
            job_id,
            status="failed",
            progress=0,
            stage="Processing failed.",
            error=error_msg,
        )


def _update(job_id: str, progress: int, stage: str):
    """Helper to update job store."""
    job_store.update_job(job_id, status="processing", progress=progress, stage=stage)
    logger.info(f"[{job_id}] {progress}% — {stage}")


def _build_result(
    job_id: str,
    full_transcript: str,
    chunks: List[Dict],
    definitions: List[Dict],
    questions: List[str],
    language: str,
    rouge_scores: Dict,
    estimated_duration: float,
) -> Dict[str, Any]:
    """Assemble the final structured notes object."""

    # Build hierarchical notes: each chunk becomes a section
    sections = []
    for chunk in chunks:
        sections.append({
            "section": f"Segment {chunk['chunk_index']}",
            "summary": chunk["summary"],
            "original_excerpt": chunk["original_text"][:300] + "..." if len(chunk["original_text"]) > 300 else chunk["original_text"],
            "word_count": chunk["word_count"],
        })

    # Full summary: combine all chunk summaries
    combined_summary = " ".join(c["summary"] for c in chunks)

    return {
        "job_id": job_id,
        "metadata": {
            "language": language,
            "estimated_duration_minutes": round(estimated_duration, 1),
            "total_words": len(full_transcript.split()),
            "total_segments": len(chunks),
            "generated_at": datetime.utcnow().isoformat(),
        },
        "transcript": full_transcript,
        "combined_summary": combined_summary,
        "sections": sections,
        "key_definitions": definitions,
        "exam_questions": questions,
        "evaluation": {
            "rouge_scores": rouge_scores,
            "note": "ROUGE computed between original chunk text and its summary. Higher = better coverage.",
        },
    }


def _cleanup(paths: List[str]):
    """Remove temporary files."""
    for path in paths:
        try:
            if path and os.path.exists(path):
                os.remove(path)
                logger.info(f"Cleaned up: {path}")
        except Exception as e:
            logger.warning(f"Could not remove {path}: {e}")
