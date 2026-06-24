"""
SecureDocAI -- OCR Metrics
Computes Character Error Rate (CER) and Word Error Rate (WER).

Both metrics are computed only when the evaluation item has ocr=True or
OCR_document=True.

Preferred backend: jiwer (pip install jiwer) -- fast, production-grade.
Fallback backend:  pure-Python Levenshtein DP (zero extra deps).

Functions
---------
cer(hypothesis, reference) -> float | None
wer(hypothesis, reference) -> float | None
compute_ocr_metrics(hypothesis, reference, ocr_flag) -> dict
"""

from __future__ import annotations
import re
import logging
from typing import Optional

logger = logging.getLogger(__name__)


# --- EDIT DISTANCE (pure Python fallback) ------------------------------------

def _levenshtein(seq_a: list, seq_b: list) -> int:
    """
    Classic DP Levenshtein distance between two sequences.
    Works on character lists (CER) or word lists (WER).
    """
    len_a, len_b = len(seq_a), len(seq_b)
    if len_a == 0:
        return len_b
    if len_b == 0:
        return len_a

    prev = list(range(len_b + 1))
    for i in range(1, len_a + 1):
        curr = [i] + [0] * len_b
        for j in range(1, len_b + 1):
            if seq_a[i - 1] == seq_b[j - 1]:
                curr[j] = prev[j - 1]
            else:
                curr[j] = 1 + min(prev[j], curr[j - 1], prev[j - 1])
        prev = curr
    return prev[len_b]


# --- NORMALISATION HELPERS ---------------------------------------------------

def _normalise_text(text: str) -> str:
    """Lower-case and collapse whitespace before CER/WER computation."""
    text = text.lower()
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _tokenise_words(text: str) -> list:
    """Split normalised text into word tokens."""
    return _normalise_text(text).split()


# --- PUBLIC API (jiwer-preferred) -------------------------------------------

def cer(hypothesis: str, reference: str) -> Optional[float]:
    """
    Character Error Rate.

    CER = edit_distance(hyp_chars, ref_chars) / len(ref_chars)

    Returns None when reference is empty.
    Clamped to [0.0, 1.0].

    Prefers jiwer when available; falls back to pure-Python DP.
    """
    if not reference:
        return None

    ref_norm = _normalise_text(reference)
    hyp_norm = _normalise_text(hypothesis or "")

    if not ref_norm:
        return None

    try:
        import jiwer  # type: ignore
        # jiwer >= 3.0: use process_characters
        try:
            result = jiwer.process_characters(ref_norm, hyp_norm)
            raw = result.cer
        except AttributeError:
            # jiwer < 3.0 fallback
            raw = jiwer.cer(ref_norm, hyp_norm)
        return round(min(float(raw), 1.0), 6)
    except ImportError:
        pass  # Fall through to pure Python
    except Exception as e:
        logger.warning("jiwer CER computation failed: %s -- using fallback", e)

    # Pure-Python fallback
    ref_chars = list(ref_norm)
    hyp_chars = list(hyp_norm)
    dist = _levenshtein(hyp_chars, ref_chars)
    raw  = dist / len(ref_chars)
    return round(min(raw, 1.0), 6)


def wer(hypothesis: str, reference: str) -> Optional[float]:
    """
    Word Error Rate.

    WER = edit_distance(hyp_words, ref_words) / len(ref_words)

    Returns None when reference has no words.
    Clamped to [0.0, 1.0].

    Prefers jiwer when available; falls back to pure-Python DP.
    """
    ref_words = _tokenise_words(reference or "")
    hyp_words = _tokenise_words(hypothesis or "")

    if not ref_words:
        return None

    try:
        import jiwer  # type: ignore
        ref_str = " ".join(ref_words)
        hyp_str = " ".join(hyp_words)
        try:
            result = jiwer.process_words(ref_str, hyp_str)
            raw = result.wer
        except AttributeError:
            raw = jiwer.wer(ref_str, hyp_str)
        return round(min(float(raw), 1.0), 6)
    except ImportError:
        pass
    except Exception as e:
        logger.warning("jiwer WER computation failed: %s -- using fallback", e)

    # Pure-Python fallback
    dist = _levenshtein(hyp_words, ref_words)
    raw  = dist / len(ref_words)
    return round(min(raw, 1.0), 6)


def compute_ocr_metrics(
    hypothesis: str,
    reference: str,
    ocr_flag: bool = False,
) -> dict:
    """
    Compute OCR metrics for a single evaluation item.

    Args:
        hypothesis: Model-generated answer (proxy for OCR output).
        reference:  OCR reference text from the benchmark (ocr_reference_text).
        ocr_flag:   True only when the eval item has ocr=True or
                    OCR_document=True.

    Returns:
        Dict with keys cer, wer, and ocr_metric_status.
        cer and wer are None when ocr_flag is False or reference is empty.
        ocr_metric_status is one of:
          "computed"                  -- CER and WER were computed
          "ocr_flag_false"            -- item is not flagged as OCR
          "missing_ocr_reference_text" -- ocr_flag is True but reference text absent
    """
    if not ocr_flag:
        return {
            "cer":               None,
            "wer":               None,
            "ocr_metric_status": "ocr_flag_false",
        }

    if not reference:
        return {
            "cer":               None,
            "wer":               None,
            "ocr_metric_status": "missing_ocr_reference_text",
        }

    return {
        "cer":               cer(hypothesis, reference),
        "wer":               wer(hypothesis, reference),
        "ocr_metric_status": "computed",
    }
