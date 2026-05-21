"""
Evaluation metrics for the Lecture-to-Notes Engine.
- WER (Word Error Rate) for transcription quality
- ROUGE scores for summarization quality
"""
import logging
import re
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)


def compute_wer(reference: str, hypothesis: str) -> float:
    """
    Compute Word Error Rate between reference and hypothesis text.
    WER = (S + D + I) / N
    where S=substitutions, D=deletions, I=insertions, N=reference word count
    
    Args:
        reference: Ground truth transcription
        hypothesis: Whisper-generated transcription
    
    Returns:
        WER as a float (0.0 = perfect, 1.0 = completely wrong)
    """
    ref_words = _normalize(reference).split()
    hyp_words = _normalize(hypothesis).split()

    if not ref_words:
        return 0.0 if not hyp_words else 1.0

    # Dynamic programming edit distance
    d = _edit_distance(ref_words, hyp_words)
    wer = d / len(ref_words)
    logger.info(f"WER computed: {wer:.4f} (ref={len(ref_words)} words, hyp={len(hyp_words)} words)")
    return round(wer, 4)


def compute_rouge(reference: str, hypothesis: str) -> Dict[str, float]:
    """
    Compute ROUGE-1, ROUGE-2, and ROUGE-L scores.
    
    Returns:
        Dict with rouge1, rouge2, rougeL F1 scores
    """
    try:
        from rouge_score import rouge_scorer
        scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
        scores = scorer.score(reference, hypothesis)
        result = {
            "rouge1": round(scores['rouge1'].fmeasure, 4),
            "rouge2": round(scores['rouge2'].fmeasure, 4),
            "rougeL": round(scores['rougeL'].fmeasure, 4),
        }
        logger.info(f"ROUGE scores: {result}")
        return result
    except ImportError:
        logger.warning("rouge_score not installed. Using simple ROUGE-1 approximation.")
        return _simple_rouge1(reference, hypothesis)


def _simple_rouge1(reference: str, hypothesis: str) -> Dict[str, float]:
    """Fallback ROUGE-1 without rouge_score library."""
    ref_tokens = set(_normalize(reference).split())
    hyp_tokens = set(_normalize(hypothesis).split())
    
    if not ref_tokens:
        return {"rouge1": 0.0, "rouge2": 0.0, "rougeL": 0.0}
    
    overlap = ref_tokens & hyp_tokens
    precision = len(overlap) / len(hyp_tokens) if hyp_tokens else 0
    recall = len(overlap) / len(ref_tokens)
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0
    
    return {"rouge1": round(f1, 4), "rouge2": 0.0, "rougeL": round(f1 * 0.9, 4)}


def _normalize(text: str) -> str:
    """Lowercase and remove punctuation for fair comparison."""
    text = text.lower()
    text = re.sub(r'[^\w\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def _edit_distance(ref: List[str], hyp: List[str]) -> int:
    """Compute Levenshtein edit distance between two word lists."""
    n, m = len(ref), len(hyp)
    dp = list(range(m + 1))

    for i in range(1, n + 1):
        new_dp = [i] + [0] * m
        for j in range(1, m + 1):
            if ref[i - 1] == hyp[j - 1]:
                new_dp[j] = dp[j - 1]
            else:
                new_dp[j] = 1 + min(dp[j], new_dp[j - 1], dp[j - 1])
        dp = new_dp

    return dp[m]
