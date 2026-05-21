"""
Intelligent text chunking for long lecture transcripts.
Splits on sentence boundaries to preserve context.
"""
import re
import logging
from typing import List

logger = logging.getLogger(__name__)

# Approx words per minute in a lecture (~120 WPM)
WORDS_PER_MINUTE = 120
# Target chunk size: 5 minutes of speech
TARGET_CHUNK_MINUTES = 5
TARGET_WORDS_PER_CHUNK = WORDS_PER_MINUTE * TARGET_CHUNK_MINUTES  # 600 words


def chunk_transcript(text: str, max_words: int = TARGET_WORDS_PER_CHUNK) -> List[str]:
    """
    Split transcript into chunks of approximately max_words words,
    splitting at sentence boundaries to preserve context.
    
    Args:
        text: Full transcript text
        max_words: Maximum words per chunk
    
    Returns:
        List of text chunks
    """
    if not text or not text.strip():
        return []

    # Split into sentences using punctuation
    sentences = _split_into_sentences(text)

    chunks = []
    current_chunk = []
    current_word_count = 0

    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue

        word_count = len(sentence.split())

        # If single sentence is larger than max, split by words
        if word_count > max_words:
            if current_chunk:
                chunks.append(" ".join(current_chunk))
                current_chunk = []
                current_word_count = 0
            sub_chunks = _split_by_words(sentence, max_words)
            chunks.extend(sub_chunks[:-1])
            # Keep last sub-chunk as start of next
            current_chunk = [sub_chunks[-1]] if sub_chunks else []
            current_word_count = len(current_chunk[0].split()) if current_chunk else 0
            continue

        # If adding this sentence would exceed limit, start new chunk
        if current_word_count + word_count > max_words and current_chunk:
            chunks.append(" ".join(current_chunk))
            current_chunk = [sentence]
            current_word_count = word_count
        else:
            current_chunk.append(sentence)
            current_word_count += word_count

    # Don't forget the last chunk
    if current_chunk:
        chunks.append(" ".join(current_chunk))

    logger.info(f"Split transcript ({len(text.split())} words) into {len(chunks)} chunks")
    return chunks


def _split_into_sentences(text: str) -> List[str]:
    """Split text into sentences using regex."""
    # Split on sentence-ending punctuation followed by space/newline
    sentence_pattern = re.compile(r'(?<=[.!?])\s+(?=[A-Z])')
    sentences = sentence_pattern.split(text)
    
    # Also handle newlines as potential sentence breaks
    result = []
    for s in sentences:
        parts = s.split('\n')
        result.extend(parts)
    
    return [s.strip() for s in result if s.strip()]


def _split_by_words(text: str, max_words: int) -> List[str]:
    """Hard split by word count when sentence is too long."""
    words = text.split()
    chunks = []
    for i in range(0, len(words), max_words):
        chunks.append(" ".join(words[i:i + max_words]))
    return chunks


def estimate_duration_minutes(text: str) -> float:
    """Estimate lecture duration from transcript word count."""
    word_count = len(text.split())
    return word_count / WORDS_PER_MINUTE
