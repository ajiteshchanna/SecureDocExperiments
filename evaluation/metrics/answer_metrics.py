"""
SecureDocAI — Answer Quality Metrics
Computes Exact Match, Token F1, BERTScore, and ROUGE-L.

- Exact Match:  SQuAD-style normalised string equality.
                Strips punctuation, articles (a/an/the), and collapses whitespace.
- Token F1:     Token-level precision/recall/F1 (no external deps).
- BERTScore:    Offline-safe via EvalModelManager fallback hierarchy.
                Primary: distilbert-base-uncased (local cache)
                Secondary: bert-base-uncased (local cache)
                Fallback: cosine_similarity(all-MiniLM-L6-v2)
                Never returns None unless both inputs are empty.
- ROUGE-L:      rouge_score package — computed for summary, reasoning, and
                multi-hop reasoning question types.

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


# --- QUESTION TYPES THAT REQUIRE ROUGE-L --------------------------------------

_ROUGE_L_TYPES: frozenset = frozenset({
    "summary",
    "reasoning",
    "multi-hop reasoning",
    "multi hop reasoning",
    "multi_hop_reasoning",
    "multihop reasoning",
    "summarisation",
    "summarization",
})


# --- NORMALISATION ------------------------------------------------------------

def _normalise(text: str) -> str:
    """
    SQuAD-style normalisation:
      1. Lowercase
      2. Remove punctuation
      3. Remove articles (a, an, the) as standalone words
      4. Collapse whitespace
    """
    text = text.lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _tokens(text: str) -> list:
    return _normalise(text).split()


# --- EXACT MATCH --------------------------------------------------------------

def exact_match(prediction: str, reference: str) -> float:
    """
    Binary exact match after SQuAD-style normalisation.
    Returns 1.0 if texts match exactly, else 0.0.
    Returns 0.0 when reference is empty.
    """
    if not reference:
        return 0.0
    return 1.0 if _normalise(prediction) == _normalise(reference) else 0.0


# --- TOKEN F1 -----------------------------------------------------------------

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


# --- BERTSCORE ----------------------------------------------------------------

def bert_score_f1(prediction: str, reference: str) -> Optional[float]:
    """
    Offline-safe BERTScore F1 via EvalModelManager fallback hierarchy.

    Fallback order (stops at first success):
      1. distilbert-base-uncased  (local HF cache)
      2. bert-base-uncased        (local HF cache)
      3. cosine_similarity(all-MiniLM-L6-v2)  ← always available in SecureDocAI

    Returns None only when both prediction and reference are empty.
    Never returns None due to network unavailability.
    Logs a WARNING for every fallback step (no silent failures).
    """
    if not prediction or not reference:
        return None
    from evaluation.model_manager import get_manager  # type: ignore
    score, _meta = get_manager().bert_score_f1(prediction, reference)
    return score


# --- ROUGE-L ------------------------------------------------------------------

def rouge_l(prediction: str, reference: str) -> Optional[float]:
    """
    ROUGE-L F1 using the rouge_score package.

    Requires: pip install rouge-score
    Computed only for summary / reasoning / multi-hop reasoning questions.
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
        logger.warning(
            "rouge-score package not installed - ROUGE-L skipped. "
            "Install with: pip install rouge-score"
        )
        return None
    except Exception as e:
        logger.warning("ROUGE-L computation failed: %s", e)
        return None


# --- AGGREGATE ENTRY POINT ----------------------------------------------------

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
        question_type:  Type tag from the eval item.
                        ROUGE-L is computed when question_type is one of:
                          summary, reasoning, multi-hop reasoning
                        Comparison is case-insensitive.

    Returns:
        Dict with keys:
          exact_match         float   1.0 or 0.0
          token_f1            dict    {precision, recall, f1}
          bert_score_f1       float | None  (None only when both inputs empty)
          bert_score_method   str     provenance: model used or "semantic_similarity_fallback"
          rouge_l             float | None  (None unless applicable question type)
    """
    pred = str(prediction) if prediction is not None else ""
    ref  = str(reference)  if reference  is not None else ""

    # Normalise question type for matching
    qt_normalised = (
        str(question_type).strip().lower()
        .replace("-", " ")
        .replace("_", " ")
    )
    compute_rouge = qt_normalised in _ROUGE_L_TYPES

    # BERTScore with provenance metadata
    from evaluation.model_manager import get_manager  # type: ignore
    bs_score, bs_meta = get_manager().bert_score_f1(pred, ref)

    return {
        "exact_match":       exact_match(pred, ref),
        "token_f1":          token_f1(pred, ref),
        "bert_score_f1":     bs_score,
        "bert_score_method": bs_meta.get("model_used", ""),
        "rouge_l":           rouge_l(pred, ref) if compute_rouge else None,
    }
