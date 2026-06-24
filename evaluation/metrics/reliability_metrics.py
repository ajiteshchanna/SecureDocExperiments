"""
SecureDocAI -- Reliability Metrics (v2 -- Publication-Ready)
Computes Faithfulness, Citation Accuracy, Sr, Sc, Ss, and EBCS.

Metric Definitions (v2)
-----------------------
Faithfulness Score (0.0-1.0):
    Offline-safe hierarchy via EvalModelManager:
      1. NLI entailment: cross-encoder/nli-deberta-v3-base  (local cache)
      2. NLI entailment: microsoft/deberta-v3-base-mnli      (local cache)
      3. cosine_similarity(all-MiniLM-L6-v2)                (always available)
    Never returns None unless answer or context is empty.

Citation Accuracy:
    Fraction of gold_citations (from benchmark) that are covered by the
    generated citations.  Returns None when no gold citations exist.

Sr -- Retrieval Relevance Score (0.0-1.0):
    Average min-max normalised retrieval score of the final retrieved chunks.
    Derived from sources[].score in the pipeline result.

Sc -- Context Coverage Score (0.0-1.0):
    Offline-safe hierarchy via EvalModelManager:
      1. BERTScore F1 (answer vs. combined context)
      2. cosine_similarity(all-MiniLM-L6-v2)   (always available)
    Never returns None unless answer or context is empty.

Ss -- Source Consistency Score (0.0-1.0):
    Average pairwise cosine similarity across retrieved context chunks.
    Measures agreement / coherence of the evidence set.

EBCS -- Evidence-Based Confidence Score (0.0-1.0):
    EBCS = 0.5 * Sr + 0.3 * Sc + 0.2 * Ss
    Returns None and logs a warning when any component is unavailable.
    Because Sc now always returns a value, EBCS is unavailable only when
    Sr or Ss are missing (e.g. pipeline returned no retrieval scores / < 2 chunks).

Functions
---------
faithfulness_score(answer, context_chunks)           -> (float | None, dict)
citation_accuracy(generated_cits, gold_cits)         -> float | None
retrieval_relevance_score(raw_scores)                -> float | None
context_coverage_score(answer, context_chunks)       -> (float | None, dict)
source_consistency_score(context_chunks)             -> float | None
compute_ebcs(sr, sc, ss)                             -> float | None
compute_reliability_metrics(answer, generated_cits,
    raw_scores, gold_citations, context_chunks)      -> dict
"""

from __future__ import annotations
import logging
import math
from typing import Optional

logger = logging.getLogger(__name__)


# ============================================================
# FAITHFULNESS SCORE  (NLI-based with offline fallback, 0.0 - 1.0)
# ============================================================

def faithfulness_score(
    answer: str,
    context_chunks: list,
) -> tuple:
    """
    Offline-safe faithfulness of the generated answer w.r.t. retrieved context.

    Delegates to EvalModelManager which implements the full fallback hierarchy:
      1. cross-encoder/nli-deberta-v3-base  (local cache, NLI entailment)
      2. microsoft/deberta-v3-base-mnli      (local cache, NLI entailment)
      3. cosine_similarity(all-MiniLM-L6-v2) (always available in SecureDocAI)

    Logs a WARNING for every fallback step (no silent failures).

    Returns
    -------
    (score, metadata)
        score    : float in [0, 1], or None when answer/context empty.
        metadata : dict with 'metric_type' and 'model_used' keys.
    """
    if not answer or not context_chunks:
        return None, {"metric_type": "nli_entailment", "model_used": "none_empty_input"}

    context_text = " ".join(str(c) for c in context_chunks if c)
    if not context_text.strip():
        return None, {"metric_type": "nli_entailment", "model_used": "none_empty_input"}

    from evaluation.model_manager import get_manager  # type: ignore
    return get_manager().faithfulness_score(answer, context_text)


# ============================================================
# CITATION ACCURACY  (0.0 - 1.0 or None)
# ============================================================

def _normalise_citation(cit: dict) -> str:
    """
    Normalise a citation dict to a canonical string for comparison.
    Handles {document, page} (gold) and {source, page} (generated).
    """
    doc = str(
        cit.get("document", "") or
        cit.get("source", "") or
        cit.get("doc", "")
    ).strip().lower()
    page = str(cit.get("page", "")).strip()
    return f"{doc}::{page}" if page else doc


def citation_accuracy(
    generated_citations: list,
    gold_citations: list,
) -> Optional[float]:
    """
    Fraction of gold citations covered by the generated citations.

    citation_accuracy = |gold_set intersect generated_set| / |gold_set|

    Returns None when gold_citations is empty or absent (no ground truth).
    Returns 0.0 when gold exists but none are matched.

    Args:
        generated_citations: List of citation dicts from the pipeline
                             (each has at least 'source' and 'page').
        gold_citations:      List of gold citation dicts from the benchmark
                             (each has 'document' and 'page').
    """
    if not gold_citations:
        return None

    gold_set = {_normalise_citation(c) for c in gold_citations}
    gen_set  = {_normalise_citation(c) for c in (generated_citations or [])}

    hits = len(gold_set & gen_set)
    return round(hits / len(gold_set), 6)


# ============================================================
# Sr -- RETRIEVAL RELEVANCE SCORE  (0.0 - 1.0 or None)
# ============================================================

def retrieval_relevance_score(raw_scores: list) -> Optional[float]:
    """
    Average min-max normalised retrieval score of the final retrieved chunks.

    Args:
        raw_scores: List of float scores from sources[].score.

    Returns:
        Normalised mean score in [0, 1], or None if no scores available.
    """
    if not raw_scores:
        return None

    try:
        scores = [float(s) for s in raw_scores if s is not None]
    except (TypeError, ValueError):
        return None

    if not scores:
        return None

    if len(scores) == 1:
        # Single score: clamp to [0,1]
        return round(min(max(float(scores[0]), 0.0), 1.0), 6)

    min_s = min(scores)
    max_s = max(scores)

    if abs(max_s - min_s) < 1e-12:
        # All scores identical -- normalise to 1.0 if positive, else 0.0
        return 1.0 if min_s > 0 else 0.0

    normalised = [(s - min_s) / (max_s - min_s) for s in scores]
    return round(sum(normalised) / len(normalised), 6)


# ============================================================
# Sc -- CONTEXT COVERAGE SCORE  (offline-safe, 0.0 - 1.0)
# ============================================================

def context_coverage_score(
    answer: str,
    context_chunks: list,
) -> tuple:
    """
    Context Coverage Score (Sc) — offline-safe via EvalModelManager.

    Delegates to EvalModelManager.bert_score_f1() which implements:
      1. BERTScore F1 (distilbert-base-uncased, local cache)
      2. BERTScore F1 (bert-base-uncased, local cache)
      3. cosine_similarity(all-MiniLM-L6-v2)  (always available in SecureDocAI)

    Measures how much of the answer is grounded in the retrieved context.

    Returns
    -------
    (score, metadata)
        score    : float in [0, 1], or None when answer/context empty.
        metadata : dict with 'metric_type' and 'model_used' keys.
    """
    if not answer or not context_chunks:
        return None, {"metric_type": "bertscore", "model_used": "none_empty_input"}

    combined_context = " ".join(str(c) for c in context_chunks if c)
    if not combined_context.strip():
        return None, {"metric_type": "bertscore", "model_used": "none_empty_input"}

    from evaluation.model_manager import get_manager  # type: ignore
    score, meta = get_manager().bert_score_f1(answer, combined_context)
    # BERTScore can be slightly negative for very dissimilar texts; clamp to 0
    if score is not None:
        score = round(max(score, 0.0), 6)
    return score, meta


# ============================================================
# Ss -- SOURCE CONSISTENCY SCORE  (pairwise similarity, 0.0 - 1.0 or None)
# ============================================================

def source_consistency_score(context_chunks: list) -> Optional[float]:
    """
    Average pairwise cosine similarity across retrieved context chunks.

    Uses EvalModelManager's shared embedder (backed by backend.embeddings)
    to embed each chunk, then computes the mean of all pairwise cosine
    similarities. Normalised to [0, 1].

    Returns None when:
      - Fewer than 2 chunks available
      - Embedding model unavailable
      - Any runtime error
    """
    if not context_chunks or len(context_chunks) < 2:
        return None

    valid_chunks = [str(c).strip() for c in context_chunks if c and str(c).strip()]
    if len(valid_chunks) < 2:
        return None

    try:
        import numpy as np  # type: ignore

        from evaluation.model_manager import get_manager  # type: ignore
        manager = get_manager()

        # Truncate chunks to avoid OOM
        MAX_CHARS = 512
        truncated = [c[:MAX_CHARS] for c in valid_chunks]
        embeddings_list = manager._get_text_embeddings(truncated)
        embeddings = np.array(embeddings_list, dtype=float)

        # L2-normalise (HuggingFaceEmbeddings normalises by default, but ensure)
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        norms = np.where(norms < 1e-10, 1.0, norms)
        embeddings = embeddings / norms

        # Pairwise cosine similarity (L2-normalised -> dot product)
        n = len(embeddings)
        sims = []
        for i in range(n):
            for j in range(i + 1, n):
                sim = float(np.dot(embeddings[i], embeddings[j]))
                sims.append(sim)

        if not sims:
            return None

        avg_sim = sum(sims) / len(sims)
        # Cosine similarity is in [-1, 1]; shift to [0, 1]
        normalised = (avg_sim + 1.0) / 2.0
        return round(min(max(normalised, 0.0), 1.0), 6)

    except ImportError:
        logger.warning(
            "numpy not installed -- Ss (source consistency) skipped."
        )
        return None
    except Exception as e:
        logger.warning("Source consistency score failed: %s", e)
        return None


# ============================================================
# EBCS -- Evidence-Based Confidence Score  (0.0 - 1.0 or None)
# ============================================================

def compute_ebcs(
    sr: Optional[float],
    sc: Optional[float],
    ss: Optional[float],
) -> tuple:
    """
    Evidence-Based Confidence Score with strict validation.

    EBCS = 0.5 * Sr + 0.3 * Sc + 0.2 * Ss

    Validation:
      - Asserts each component is within [0, 1] before computation.
      - Clamps the final value to [0, 1] as a safety net.
      - Returns a (value, status) tuple for full research traceability.

    Requirements:
      - All three components must be non-None.
      - Returns (None, "missing_component") when any component is unavailable.

    Returns
    -------
    (ebcs_value, ebcs_validation_status)
        ebcs_value             : float in [0, 1] or None
        ebcs_validation_status : str  one of:
                                   "valid"             -- computed cleanly, no clamping needed
                                   "clamped"           -- result was outside [0,1], clamped
                                   "missing_component" -- one or more inputs are None
    """
    if sr is None or sc is None or ss is None:
        missing = [name for name, val in [("Sr", sr), ("Sc", sc), ("Ss", ss)] if val is None]
        logger.debug(
            "EBCS cannot be computed -- missing components: %s",
            ", ".join(missing),
        )
        return None, "missing_component"

    try:
        sr_f = float(sr)
        sc_f = float(sc)
        ss_f = float(ss)
    except (TypeError, ValueError) as e:
        logger.warning("EBCS computation error (type conversion): %s", e)
        return None, "missing_component"

    # Strict component-level bounds assertion
    for name, val in [("Sr", sr_f), ("Sc", sc_f), ("Ss", ss_f)]:
        if not (0.0 <= val <= 1.0):
            logger.warning(
                "EBCS component %s = %.6f is outside [0, 1]. "
                "Clamping component before EBCS computation.",
                name, val,
            )

    # Clamp components defensively to [0, 1]
    sr_f = min(max(sr_f, 0.0), 1.0)
    sc_f = min(max(sc_f, 0.0), 1.0)
    ss_f = min(max(ss_f, 0.0), 1.0)

    ebcs_raw = 0.5 * sr_f + 0.3 * sc_f + 0.2 * ss_f
    ebcs_clamped = min(max(ebcs_raw, 0.0), 1.0)

    # Determine validation status
    if abs(ebcs_clamped - ebcs_raw) > 1e-9:
        status = "clamped"
        logger.warning(
            "EBCS raw value %.6f was outside [0, 1] and was clamped to %.6f.",
            ebcs_raw, ebcs_clamped,
        )
    else:
        status = "valid"

    return round(ebcs_clamped, 6), status


# ============================================================
# AGGREGATE ENTRY POINT
# ============================================================

def compute_reliability_metrics(
    answer: str,
    generated_citations: list,
    raw_scores: list,
    gold_citations: list,
    context_chunks: list,
) -> dict:
    """
    Compute all reliability metrics for a single evaluation item.

    Args:
        answer:               Model-generated answer string.
        generated_citations:  List of citation dicts from run_rag() result["sources"].
                              Each dict has at least "source" and optionally "page".
        raw_scores:           List of float scores from sources[].score (retrieval scores).
        gold_citations:       List of gold citation dicts from the benchmark item.
                              Each dict has "document" and "page". Empty list -> None.
        context_chunks:       List of context chunk text strings used in generation.

    Returns:
        Dict with keys:
          faithfulness_score        float | None  NLI/semantic score [0,1]; None only if inputs empty
          faithfulness_method       str           provenance: model used or "semantic_similarity_fallback"
          citation_accuracy         float | None  gold citation recall [0,1]
          citation_status           str           "computed" or "missing_gold_citations"
          sr                        float | None  retrieval relevance score [0,1]
          sc                        float | None  context coverage [0,1]; None only if inputs empty
          sc_method                 str           provenance: model used or "semantic_similarity_fallback"
          ss                        float | None  source consistency (pairwise sim) [0,1]
          ebcs                      float | None  0.5*Sr + 0.3*Sc + 0.2*Ss [0,1]
          ebcs_validation_status    str           "valid", "clamped", or "missing_component"
    """
    sr = retrieval_relevance_score(raw_scores)

    sc_val, sc_meta    = context_coverage_score(answer, context_chunks)
    faith_val, f_meta  = faithfulness_score(answer, context_chunks)
    ss                 = source_consistency_score(context_chunks)

    # Citation accuracy with explicit status
    cit_acc = citation_accuracy(generated_citations, gold_citations)
    cit_status = "computed" if gold_citations else "missing_gold_citations"

    # EBCS with strict validation (returns (value, status) tuple)
    ebcs_val, ebcs_status = compute_ebcs(sr, sc_val, ss)

    return {
        "faithfulness_score":     faith_val,
        "faithfulness_method":    f_meta.get("model_used", ""),
        "citation_accuracy":      cit_acc,
        "citation_status":        cit_status,
        "sr":                     sr,
        "sc":                     sc_val,
        "sc_method":              sc_meta.get("model_used", ""),
        "ss":                     ss,
        "ebcs":                   ebcs_val,
        "ebcs_validation_status": ebcs_status,
    }
