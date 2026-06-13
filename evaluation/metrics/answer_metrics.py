"""
SecureDocAI — Answer Quality Metrics
Computes Exact Match, Token F1, BERTScore, and ROUGE-L.

- Exact Match:  Normalised string equality.
- Token F1:     Token-level precision/recall/F1 (no external deps).
- BERTScore:    bert_score package — fails gracefully offline; returns None.
- ROUGE-L:      rouge_score package — computed only for summary questions.

Functions
---------
exact_match(prediction, reference)          -> float
token_f1(prediction, reference)             -> dict
bert_score_f1(prediction, reference)        -> float | None
rouge_l(prediction, reference)              -> float | None
compute_answer_metrics(prediction, reference, question_type) -> dict
"""

from __future__ import annotations
import re
import string
import logging
from typing import Optional

logger = logging.getLogger(__name__)


# ─── NORMALISATION ────────────────────────────────────────────────────────────

def _normalise(text: str) -> str:
    """Lower-case, strip punctuation, collapse whitespace."""
    text = text.lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _tokens(text: str) -> list[str]:
    return _normalise(text).split()


# ─── EXACT MATCH ──────────────────────────────────────────────────────────────

def exact_match(prediction: str, reference: str) -> float:
    """
    Binary exact match after normalisation.
    Returns 1.0 if texts match exactly, else 0.0.
    """
    if not reference:
        return 0.0
    return 1.0 if _normalise(prediction) == _normalise(reference) else 0.0


# ─── TOKEN F1 ─────────────────────────────────────────────────────────────────

def token_f1(prediction: str, reference: str) -> dict:
    """
    Token-level F1 between prediction and reference.

    Mirrors the SQuAD evaluation script approach:
      precision = common_tokens / pred_tokens
      recall    = common_tokens / ref_tokens
      f1        = harmonic_mean(precision, recall)

    Returns a dict with keys: precision, recall, f1.
    All values are 0.0 when either input is empty.
    """
    pred_toks = _tokens(prediction)
    ref_toks  = _tokens(reference)

    if not pred_toks or not ref_toks:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}

    # Token multi-set intersection
    from collections import Counter
    pred_counter = Counter(pred_toks)
    ref_counter  = Counter(ref_toks)
    common       = sum((pred_counter & ref_counter).values())

    if common == 0:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}

    precision = common / len(pred_toks)
    recall    = common / len(ref_toks)
    f1        = 2 * precision * recall / (precision + recall)

    return {
        "precision": round(precision, 6),
        "recall":    round(recall,    6),
        "f1":        round(f1,        6),
    }


# ─── BERTSCORE ────────────────────────────────────────────────────────────────

def bert_score_f1(prediction: str, reference: str) -> Optional[float]:
    """
    BERTScore F1 using the bert_score package.

    Requires: pip install bert_score
    Uses distilbert-base-uncased to minimise memory footprint.
    Returns None gracefully when:
      - bert_score is not installed
      - TRANSFORMERS_OFFLINE=1 blocks model download
      - Any other runtime error
    """
    if not prediction or not reference:
        return None
    try:
        from bert_score import score as _bert_score  # type: ignore
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            P, R, F = _bert_score(
                [prediction],
                [reference],
                lang="en",
                model_type="distilbert-base-uncased",
                verbose=False,
                device="cpu",
            )
        return round(float(F[0]), 6)
    except ImportError:
        logger.debug("bert_score not installed — BERTScore skipped.")
        return None
    except Exception as e:
        logger.debug(f"BERTScore computation failed: {e}")
        return None


# ─── ROUGE-L ──────────────────────────────────────────────────────────────────

def rouge_l(prediction: str, reference: str) -> Optional[float]:
    """
    ROUGE-L F1 using the rouge_score package.

    Requires: pip install rouge_score
    Computed only for summary-type questions (caller gates this).
    Returns None gracefully when package unavailable or inputs are empty.
    """
    if not prediction or not reference:
        return None
    try:
        from rouge_score import rouge_scorer  # type: ignore
        scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
        scores = scorer.score(reference, prediction)
        return round(scores["rougeL"].fmeasure, 6)
    except ImportError:
        logger.debug("rouge_score not installed — ROUGE-L skipped.")
        return None
    except Exception as e:
        logger.debug(f"ROUGE-L computation failed: {e}")
        return None


# ─── AGGREGATE ENTRY POINT ────────────────────────────────────────────────────

def compute_answer_metrics(
    prediction: str,
    reference: str,
    question_type: str = "",
) -> dict:
    """
    Compute all answer quality metrics for a single evaluation item.

    Args:
        prediction:     Model-generated answer string.
        reference:      Ground-truth answer string from eval JSON.
        question_type:  Type tag from the eval item (e.g. ``"summary"``).
                        ROUGE-L is computed only when this equals ``"summary"``.

    Returns:
        Dict with keys:
          exact_match       float   1.0 or 0.0
          token_f1          dict    {precision, recall, f1}
          bert_score_f1     float | None
          rouge_l           float | None   (None unless question_type=="summary")
    """
    # Ensure we always work with strings
    pred = str(prediction) if prediction is not None else ""
    ref  = str(reference)  if reference  is not None else ""

    is_summary = str(question_type).strip().lower() == "summary"

    return {
        "exact_match":   exact_match(pred, ref),
        "token_f1":      token_f1(pred, ref),
        "bert_score_f1": bert_score_f1(pred, ref),
        "rouge_l":       rouge_l(pred, ref) if is_summary else None,
    }
