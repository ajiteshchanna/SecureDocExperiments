"""
SecureDocAI — OCR Metrics
Computes Character Error Rate (CER) and Word Error Rate (WER).

Both metrics are computed only when the evaluation item has ocr=True.
Uses python-Levenshtein if installed, falls back to difflib (zero extra deps).

Functions
---------
cer(hypothesis, reference) -> float | None
wer(hypothesis, reference) -> float | None
compute_ocr_metrics(hypothesis, reference, ocr_flag) -> dict
"""

from __future__ import annotations
import re
from typing import Optional


# ─── EDIT DISTANCE ────────────────────────────────────────────────────────────

def _levenshtein(seq_a: list, seq_b: list) -> int:
    """
    Classic DP Levenshtein distance between two sequences.
    Works on character lists (CER) or word lists (WER).
    Falls back to pure-Python when python-Levenshtein is unavailable.
    """
    try:
        import Levenshtein  # type: ignore
        if isinstance(seq_a[0] if seq_a else "", str) and all(len(x) == 1 for x in seq_a):
            # Character sequences — use fast C extension
            return Levenshtein.distance("".join(seq_a), "".join(seq_b))
        # For word sequences, fall through to DP
    except ImportError:
        pass

    # Pure-Python DP — O(m*n) time, O(min(m,n)) space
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


# ─── NORMALISATION HELPERS ────────────────────────────────────────────────────

def _normalise_text(text: str) -> str:
    """Lower-case and collapse whitespace — used before CER/WER computation."""
    text = text.lower()
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _tokenise_words(text: str) -> list[str]:
    """Split normalised text into word tokens."""
    return _normalise_text(text).split()


# ─── PUBLIC API ───────────────────────────────────────────────────────────────

def cer(hypothesis: str, reference: str) -> Optional[float]:
    """
    Character Error Rate.

    CER = edit_distance(hyp_chars, ref_chars) / len(ref_chars)

    Returns None when reference is empty.
    Clamped to [0.0, 1.0] — deletions can push raw CER above 1.
    """
    if not reference:
        return None
    ref_chars = list(_normalise_text(reference))
    hyp_chars = list(_normalise_text(hypothesis))
    dist = _levenshtein(hyp_chars, ref_chars)
    raw  = dist / len(ref_chars)
    return round(min(raw, 1.0), 6)


def wer(hypothesis: str, reference: str) -> Optional[float]:
    """
    Word Error Rate.

    WER = edit_distance(hyp_words, ref_words) / len(ref_words)

    Returns None when reference has no words.
    Clamped to [0.0, 1.0].
    """
    ref_words = _tokenise_words(reference)
    hyp_words = _tokenise_words(hypothesis)
    if not ref_words:
        return None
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
        reference:  Ground truth string.
        ocr_flag:   True only when the eval item has ``ocr: true``.

    Returns:
        Dict with keys ``cer`` and ``wer``.
        Both are None when ocr_flag is False or reference is empty.
    """
    if not ocr_flag or not reference:
        return {"cer": None, "wer": None}

    return {
        "cer": cer(hypothesis, reference),
        "wer": wer(hypothesis, reference),
    }
