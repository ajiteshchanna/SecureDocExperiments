"""
SecureDocAI — Reliability Metrics
Computes Faithfulness, Citation Accuracy, Sr, Sc, Ss, and EBCS.

All metrics reason over retrieved context and citations — no external dependencies.

Metric Definitions
------------------
Faithfulness Score (0–2):
    Heuristic relevance of the answer to the retrieved context.
    0 = no overlap, 1 = partial overlap, 2 = strong overlap.

Citation Accuracy:
    Fraction of cited sources that appear in ground-truth supporting_chunks.
    Measures whether the system cites the right sources.

Sr (Source Recall):
    Fraction of ground-truth relevant sources that appear in retrieved chunks.
    Measures retrieval completeness for sources.

Sc (Source Coverage):
    Fraction of retrieved sources that are cited in the answer.
    Measures how well the system utilises what it retrieved.

Ss (Source Score):
    Harmonic mean of Sr and Sc — balanced source utilisation score.

EBCS (Evidence-Based Confidence Score):
    Weighted mean of reranker scores for the cited chunks.
    Sourced from result["confidence"] when USE_CONFIDENCE=True,
    otherwise derived from the citation score list.

Functions
---------
faithfulness_score(answer, context_chunks)        -> int (0|1|2)
citation_accuracy(cited_sources, supporting)       -> float | None
source_recall(retrieved_sources, supporting)       -> float | None
source_coverage(cited_sources, retrieved_sources)  -> float | None
source_score(sr, sc)                               -> float | None
ebcs_from_result(result_dict)                      -> float | None
compute_reliability_metrics(answer, citations, retrieved_ids,
                            supporting_chunks, context, result_dict) -> dict
"""

from __future__ import annotations
import re
import math
import logging
from typing import Optional

logger = logging.getLogger(__name__)


# ─── NORMALISATION HELPERS ────────────────────────────────────────────────────

def _normalise(text: str) -> str:
    """Lower-case and collapse whitespace."""
    return re.sub(r"\s+", " ", str(text).lower()).strip()


def _token_set(text: str) -> set[str]:
    """Return the set of unique lowercase words in text."""
    return set(_normalise(text).split())


def _to_source_set(items) -> set:
    """Normalise a list of source identifiers to a lowercase frozenset."""
    return {_normalise(str(x)) for x in (items or [])}


# ─── FAITHFULNESS SCORE (0–2) ─────────────────────────────────────────────────

def faithfulness_score(answer: str, context_chunks: list[str]) -> int:
    """
    Heuristic faithfulness of the answer w.r.t. retrieved context.

    Strategy: measure token overlap between the answer and the concatenated
    context text.

      overlap_ratio = |answer_tokens ∩ context_tokens| / |answer_tokens|

    Thresholds (chosen to reflect SQuAD-style overlap intuition):
      ≥ 0.50 → 2  (strong grounding)
      ≥ 0.20 → 1  (partial grounding)
      < 0.20 → 0  (weak / hallucinated)

    Returns 0 when answer or context is empty.
    """
    if not answer or not context_chunks:
        return 0

    context_text   = " ".join(str(c) for c in context_chunks)
    answer_tokens  = _token_set(answer)
    context_tokens = _token_set(context_text)

    if not answer_tokens:
        return 0

    common         = answer_tokens & context_tokens
    overlap_ratio  = len(common) / len(answer_tokens)

    if overlap_ratio >= 0.50:
        return 2
    elif overlap_ratio >= 0.20:
        return 1
    return 0


# ─── CITATION ACCURACY ────────────────────────────────────────────────────────

def citation_accuracy(
    cited_sources: list[str],
    supporting_chunks: list[str],
) -> Optional[float]:
    """
    Fraction of cited sources that appear in ground-truth supporting chunks.

    citation_accuracy = |cited ∩ supporting| / |cited|

    Returns None when cited_sources is empty (system cited nothing).
    """
    if not cited_sources:
        return None
    cited_set = _to_source_set(cited_sources)
    supp_set  = _to_source_set(supporting_chunks)
    hits = len(cited_set & supp_set)
    return round(hits / len(cited_set), 6)


# ─── SOURCE RECALL (Sr) ───────────────────────────────────────────────────────

def source_recall(
    retrieved_sources: list[str],
    supporting_chunks: list[str],
) -> Optional[float]:
    """
    Fraction of ground-truth relevant sources that appear in retrieved chunks.

    Sr = |retrieved ∩ supporting| / |supporting|

    Returns None when supporting_chunks is empty (no ground truth).
    """
    if not supporting_chunks:
        return None
    ret_set  = _to_source_set(retrieved_sources)
    supp_set = _to_source_set(supporting_chunks)
    hits = len(ret_set & supp_set)
    return round(hits / len(supp_set), 6)


# ─── SOURCE COVERAGE (Sc) ─────────────────────────────────────────────────────

def source_coverage(
    cited_sources: list[str],
    retrieved_sources: list[str],
) -> Optional[float]:
    """
    Fraction of retrieved sources that are cited in the answer.

    Sc = |cited ∩ retrieved| / |retrieved|

    Returns None when retrieved_sources is empty.
    """
    if not retrieved_sources:
        return None
    cited_set = _to_source_set(cited_sources)
    ret_set   = _to_source_set(retrieved_sources)
    hits = len(cited_set & ret_set)
    return round(hits / len(ret_set), 6)


# ─── SOURCE SCORE (Ss) ────────────────────────────────────────────────────────

def source_score(
    sr: Optional[float],
    sc: Optional[float],
) -> Optional[float]:
    """
    Harmonic mean of Source Recall (Sr) and Source Coverage (Sc).

    Ss = 2 * Sr * Sc / (Sr + Sc)

    Returns None when either input is None or the denominator is zero.
    """
    if sr is None or sc is None:
        return None
    denom = sr + sc
    if denom < 1e-12:
        return 0.0
    return round(2 * sr * sc / denom, 6)


# ─── EBCS ─────────────────────────────────────────────────────────────────────

def ebcs_from_result(result_dict: dict) -> Optional[float]:
    """
    Evidence-Based Confidence Score.

    Priority:
      1. Use ``result["confidence"]`` (already computed by rag_pipeline EBCS
         stage, range [0, 1]) when present.
      2. Fall back to mean of citation scores from ``result["sources"]``.
      3. Return None when no score data is available.
    """
    # Priority 1: pipeline-computed confidence
    conf = result_dict.get("confidence")
    if conf is not None:
        try:
            return round(float(conf), 6)
        except (TypeError, ValueError):
            pass

    # Priority 2: mean of citation scores
    sources = result_dict.get("sources", [])
    scores  = []
    for s in sources:
        sc = s.get("score")
        if sc is not None:
            try:
                scores.append(float(sc))
            except (TypeError, ValueError):
                pass

    if scores:
        return round(sum(scores) / len(scores), 6)

    return None


# ─── AGGREGATE ENTRY POINT ────────────────────────────────────────────────────

def compute_reliability_metrics(
    answer: str,
    citations: list[dict],
    retrieved_ids: list[str],
    supporting_chunks: list[str],
    context_chunks: list[str],
    result_dict: dict,
) -> dict:
    """
    Compute all reliability metrics for a single evaluation item.

    Args:
        answer:             Model-generated answer string.
        citations:          List of citation dicts from run_rag() result["sources"].
                            Each dict has at least ``source`` and optionally ``score``.
        retrieved_ids:      Ordered list of retrieved chunk IDs / source strings.
        supporting_chunks:  Ground-truth relevant chunk IDs from eval JSON.
        context_chunks:     List of context chunk text strings used in generation.
        result_dict:        Full result dict from run_rag() — used for EBCS.

    Returns:
        Dict with keys:
          faithfulness_score  int   0 | 1 | 2
          citation_accuracy   float | None
          sr                  float | None
          sc                  float | None
          ss                  float | None
          ebcs                float | None
    """
    # Extract cited source strings from citation list
    cited_sources = [c.get("source", "") for c in (citations or [])]

    sr = source_recall(retrieved_ids, supporting_chunks)
    sc = source_coverage(cited_sources, retrieved_ids)
    ss = source_score(sr, sc)

    return {
        "faithfulness_score": faithfulness_score(answer, context_chunks),
        "citation_accuracy":  citation_accuracy(cited_sources, supporting_chunks),
        "sr":                 sr,
        "sc":                 sc,
        "ss":                 ss,
        "ebcs":               ebcs_from_result(result_dict),
    }
