"""
BART Summarization Model — runs locally using HuggingFace Transformers.
Model: sshleifer/distilbart-cnn-12-6 (distilled BART, ~600MB, CPU-friendly)

This is the core Deep Learning summarization component.
DistilBART is a knowledge-distilled version of BART-large-CNN, 
maintaining ~95% of BART's quality at ~40% of the size.
"""
import logging
import time
from typing import Dict, List, Optional
from transformers import BartForConditionalGeneration, BartTokenizer


logger = logging.getLogger(__name__)

# Global pipeline cache
_summarizer = None
_MODEL_NAME = "sshleifer/distilbart-cnn-12-6"

# Token limits for BART
MAX_INPUT_TOKENS = 1024   # BART's max input
MAX_SUMMARY_TOKENS = 200  # Summary length
MIN_SUMMARY_TOKENS = 60


def get_summarizer():
    """Load summarization pipeline, cache after first load."""
    global _summarizer
    if _summarizer is not None:
        return _summarizer

    logger.info(f"Loading summarization model: {_MODEL_NAME}")
    logger.info("First load downloads ~600MB — subsequent runs use cache")

    try:
        from transformers import pipeline
    except ImportError:
        raise ImportError(
            "HuggingFace Transformers not installed. Run: pip install transformers"
        )

    start = time.time()
    tokenizer = BartTokenizer.from_pretrained(_MODEL_NAME)
    model = BartForConditionalGeneration.from_pretrained(_MODEL_NAME)
    _summarizer = {"model": model, "tokenizer": tokenizer}
    elapsed = time.time() - start
    logger.info(f"Summarization model loaded in {elapsed:.1f}s")
    return _summarizer


def summarize_chunk(text: str) -> str:
    """
    Summarize a single chunk of text.
    
    Args:
        text: Lecture transcript chunk
    
    Returns:
        Summary string
    """
    if not text or len(text.split()) < 30:
        return text  # Too short to summarize

    summarizer = get_summarizer()

    # Truncate input to safe token length
    words = text.split()
    if len(words) > 700:  # ~1000 tokens approx
        text = " ".join(words[:700])

    start = time.time()
    try:
        tokenizer = summarizer["tokenizer"]
        model = summarizer["model"]
        inputs = tokenizer(text, return_tensors="pt", max_length=1024, truncation=True)
        summary_ids = model.generate(
            inputs["input_ids"],
            max_length=MAX_SUMMARY_TOKENS,
            min_length=MIN_SUMMARY_TOKENS,
            do_sample=False,
        )
        summary = tokenizer.decode(summary_ids[0], skip_special_tokens=True).strip()
        elapsed = time.time() - start
        logger.info(f"Chunk summarized in {elapsed:.1f}s ({len(text.split())} -> {len(summary.split())} words)")
        return summary
    except Exception as e:
        logger.error(f"Summarization error: {e}")
        # Fallback: return first 3 sentences
        sentences = text.split('. ')
        return '. '.join(sentences[:3]) + '.'


def extract_definitions(text: str) -> List[Dict[str, str]]:
    """
    Extract key term definitions from text using pattern matching.
    Looks for common definition patterns in lecture text.
    
    Returns list of {"term": ..., "definition": ...} dicts
    """
    import re
    definitions = []

    # Patterns: "X is defined as Y", "X refers to Y", "X means Y", "X: Y"
    patterns = [
        r'([A-Z][a-zA-Z\s]{2,30}?)\s+(?:is|are)\s+defined\s+as\s+([^.!?]{10,150}[.!?])',
        r'([A-Z][a-zA-Z\s]{2,30}?)\s+refers?\s+to\s+([^.!?]{10,150}[.!?])',
        r'([A-Z][a-zA-Z\s]{2,30}?)\s+means?\s+([^.!?]{10,150}[.!?])',
        r'(?:called|known as|termed)\s+([A-Z][a-zA-Z\s]{2,30}?)[,\s]+(?:which\s+)?(?:is|are)\s+([^.!?]{10,150}[.!?])',
    ]

    seen_terms = set()
    for pattern in patterns:
        matches = re.finditer(pattern, text, re.IGNORECASE)
        for match in matches:
            term = match.group(1).strip()
            definition = match.group(2).strip()
            term_lower = term.lower()
            if term_lower not in seen_terms and len(term.split()) <= 5:
                seen_terms.add(term_lower)
                definitions.append({
                    "term": term,
                    "definition": definition
                })

    return definitions[:10]  # Cap at 10 definitions per chunk


def generate_questions(text: str) -> List[str]:
    """
    Generate exam-style questions from lecture text.
    Uses reliable heuristic-based approach that doesn't require additional models.
    """
    return _heuristic_questions(text)


def _heuristic_questions(text: str) -> List[str]:
    """
    Heuristic question generation from key sentences.
    Reliable fallback that always works without any model.
    """
    import re
    sentences = re.split(r'(?<=[.!?])\s+', text)
    questions = []

    for sentence in sentences[:10]:
        sentence = sentence.strip()
        if len(sentence.split()) < 8:
            continue

        # "X is Y" → "What is X?"
        m = re.match(r'^(.+?)\s+(?:is|are)\s+(.+)', sentence, re.IGNORECASE)
        if m:
            subject = m.group(1).strip()
            if len(subject.split()) <= 6:
                questions.append(f"What is {subject}?")
                continue

        # "X causes/leads to Y" → "What causes Y?"
        m = re.match(r'^(.+?)\s+(?:causes?|leads?\s+to|results?\s+in)\s+(.+)', sentence, re.IGNORECASE)
        if m:
            effect = m.group(2).strip().rstrip('.')
            questions.append(f"What causes {effect}?")
            continue

        # Convert statement to question by picking key noun phrase
        words = sentence.split()
        if len(words) >= 6:
            questions.append(f"Explain: \"{' '.join(words[:8])}...\"")

        if len(questions) >= 3:
            break

    return questions
