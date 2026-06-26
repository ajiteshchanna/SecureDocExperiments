"""
SecureDocAI -- Reliability Metrics  (v3 -- Calibrated & Bug-Fixed)
Computes Faithfulness, Citation Accuracy, Sr, Sc, Ss, and EBCS.

FIXES (v3)
----------
Issue 2 — Citation Accuracy always zero (CRITICAL BUG FIX):
    Gold citations use key "document" with VALUE = filename only (e.g. "report.pdf").
    Generated citations use key "source" with VALUE = full path
        (e.g. "D:\\project\\data\\raw_docs\\report.pdf").
    Previous _normalise_citation() did not strip paths to basenames.
    Fix: Apply Path(doc).name to reduce full paths to filename before comparison.
    Also: normalize page to int before string comparison.
    New: compute citation_precision + citation_recall alongside citation_accuracy.

Issue 3 — Faithfulness unrealistically high (CALIBRATION FIX):
    Cosine similarity fallback between answer and 6000-char context always ≈0.95.
    Fix: Fallback now uses calibrated TOKEN OVERLAP fraction:
        faithfulness_fallback = |answer_tokens ∩ context_tokens| / |answer_tokens|
    This is bounded and realistic (0.3–0.8 for typical grounded answers).
    Added: faithfulness_label ("Faithful" / "Partially Faithful" / "Hallucinated").

Issue 4 — Context Coverage (Sc) saturated (CALIBRATION FIX):
    BERTScore of short answer vs 6000-char concatenated context is always trivially high.
    Fix: Sc now uses TOKEN OVERLAP fraction restricted to the TOP-3 chunks only:
        Sc = |answer_tokens ∩ top3_context_tokens| / |answer_tokens|
    Meaningful 0–1 range; correctly penalizes answers not grounded in top chunks.

Issue 5 — EBCS breakdown (ENHANCEMENT):
    EBCS result now includes a component breakdown dict:
        {"Sr": 0.81, "Sc": 0.74, "Ss": 0.93, "EBCS": 0.82}
    All components strictly clamped to [0, 1] before computation.
    No score > 1, no negative score.

Metric Definitions (v3)
-----------------------
Faithfulness Score (0.0–1.0):
    Primary: NLI entailment probability via CrossEncoder NLI model (offline-safe).
    Fallback: Token overlap fraction = |answer_tokens ∩ context_tokens| / |answer_tokens|
    Label:  Faithful (≥0.7) | Partially Faithful (≥0.4) | Hallucinated (<0.4)

Citation Accuracy:
    F1-style: 2 * precision * recall / (precision + recall)
    where precision = |matched| / |generated|, recall = |matched| / |gold|
    Returns None when no gold citations exist.

Sr -- Retrieval Relevance Score (0.0–1.0):
    Average min-max normalised retrieval score of the final retrieved chunks.

Sc -- Context Coverage Score (0.0–1.0):
    Token overlap: |answer_tokens ∩ top3_context_tokens| / |answer_tokens|
    Bounded, non-saturating, reflects true answer grounding in top evidence.

Ss -- Source Consistency Score (0.0–1.0):
    Average pairwise cosine similarity across retrieved context chunks.

EBCS -- Evidence-Based Confidence Score (0.0–1.0):
    EBCS = 0.5 * Sr + 0.3 * Sc + 0.2 * Ss
    Returns None when any component is unavailable.
    Returns component breakdown: {"Sr", "Sc", "Ss", "EBCS"}

Functions
---------
faithfulness_score(answer, context_chunks)           -> (float | None, dict)
citation_accuracy(generated_cits, gold_cits)         -> float | None
retrieval_relevance_score(raw_scores)                -> float | None
context_coverage_score(answer, context_chunks)       -> (float | None, dict)
source_consistency_score(context_chunks)             -> float | None
compute_ebcs(sr, sc, ss)                             -> (float | None, str, dict)
compute_reliability_metrics(answer, generated_cits,
    raw_scores, gold_citations, context_chunks)      -> dict
"""

from __future__ import annotations
import logging
import math
import re
import string
from pathlib import Path
from typing import Optional, List

logger = logging.getLogger(__name__)


# ─── TOKEN HELPERS ────────────────────────────────────────────────────────────

def _simple_tokens(text: str) -> set:
    """
    Tokenize text for overlap-based metrics.
    Lowercase, strip punctuation, split on whitespace.
    Returns a set of non-empty tokens (stop-word filtering skipped
    intentionally — overlap should measure content words).
    """
    t = text.lower()
    t = t.translate(str.maketrans("", "", string.punctuation))
    tokens = set(t.split())
    # Remove very short tokens (length 1) to reduce noise
    return {tok for tok in tokens if len(tok) > 1}


def _token_overlap_fraction(answer: str, context: str) -> float:
    """
    Calibrated token-overlap faithfulness proxy.

    Formula:
        overlap = |answer_tokens ∩ context_tokens|
        fraction = overlap / max(|answer_tokens|, 1)

    This is bounded [0, 1] and gives realistic values (0.3–0.8 for grounded
    answers) without the saturation problem of cosine similarity on long context.
    """
    answer_tokens  = _simple_tokens(answer)
    context_tokens = _simple_tokens(context)
    if not answer_tokens:
        return 0.0
    overlap = len(answer_tokens & context_tokens)
    return round(min(overlap / len(answer_tokens), 1.0), 6)


def _faithfulness_label(score: float) -> str:
    """Classify faithfulness score into a human-readable label."""
    if score >= 0.70:
        return "Faithful"
    elif score >= 0.40:
        return "Partially Faithful"
    else:
        return "Hallucinated"


# ─── FAITHFULNESS SCORE ───────────────────────────────────────────────────────

def faithfulness_score(
    answer: str,
    context_chunks: list,
) -> tuple:
    """
    Offline-safe faithfulness of the generated answer w.r.t. retrieved context.

    Primary path: NLI entailment via EvalModelManager (cross-encoder NLI model).
    Fallback:     Token overlap fraction (calibrated, non-saturating proxy).

    Returns
    -------
    (score, metadata)
        score    : float in [0, 1], or None when answer/context empty.
        metadata : dict with keys:
                     metric_type       – "nli_entailment" or "token_overlap_fallback"
                     model_used        – model name or "token_overlap"
                     faithfulness_label – "Faithful" | "Partially Faithful" | "Hallucinated"
    """
    if not answer or not context_chunks:
        return None, {
            "metric_type":       "nli_entailment",
            "model_used":        "none_empty_input",
            "faithfulness_label": "Unknown",
        }

    context_text = " ".join(str(c) for c in context_chunks if c)
    if not context_text.strip():
        return None, {
            "metric_type":       "nli_entailment",
            "model_used":        "none_empty_input",
            "faithfulness_label": "Unknown",
        }

    try:
        from evaluation.model_manager import get_manager  # type: ignore
        score, meta = get_manager().faithfulness_score(answer, context_text)
        if score is not None:
            label = _faithfulness_label(score)
            meta["faithfulness_label"] = label
            return score, meta
    except Exception as exc:
        logger.warning("Faithfulness NLI path failed: %s — using token overlap fallback.", exc)

    # ── Calibrated fallback: token overlap (Issue 3 fix) ─────────────────────
    score = _token_overlap_fraction(answer, context_text)
    label = _faithfulness_label(score)
    return score, {
        "metric_type":        "token_overlap_fallback",
        "model_used":         "token_overlap",
        "faithfulness_label": label,
    }


# ─── CITATION ACCURACY ────────────────────────────────────────────────────────

def _normalise_citation_doc(doc_raw: str) -> str:
    """
    Normalise a citation document name for comparison.

    Fix (Issue 2): Reduces full file paths to basenames before comparison.
        "D:\\project\\data\\raw_docs\\report.pdf" → "report.pdf"
        "report.pdf"                              → "report.pdf"
    Then: lowercase and strip whitespace.
    """
    doc = str(doc_raw or "").strip()
    # Reduce to basename (handles both / and \\ separators)
    doc = doc.replace("\\", "/")
    if "/" in doc:
        doc = doc.split("/")[-1]
    return doc.lower().strip()


def _normalise_citation_page(page_raw) -> str:
    """
    Normalise a citation page value for comparison.

    Converts to integer string to handle "17" == 17 == "017" equivalence.
    """
    try:
        return str(int(str(page_raw).strip()))
    except (ValueError, TypeError):
        return str(page_raw).strip().lower()


def _normalise_citation(cit: dict) -> str:
    """
    Normalise a citation dict to a canonical string for comparison.

    Handles:
        Gold format:      {"document": "report.pdf", "page": 17}
        Generated format: {"source": "D:\\...\\report.pdf", "page": "17"}

    Returns canonical string: "{basename}::{int_page}"
    """
    # Extract document name — check all possible keys
    doc_raw = (
        cit.get("document") or
        cit.get("source")   or
        cit.get("doc",  "")
    )
    page_raw = cit.get("page", "")

    doc_norm  = _normalise_citation_doc(doc_raw)
    page_norm = _normalise_citation_page(page_raw)

    return f"{doc_norm}::{page_norm}" if page_norm else doc_norm


def citation_accuracy(
    generated_citations: list,
    gold_citations:      list,
) -> Optional[float]:
    """
    F1-style citation accuracy: harmonic mean of citation precision and recall.

    citation_precision = |gold ∩ generated| / |generated|
    citation_recall    = |gold ∩ generated| / |gold|
    citation_accuracy  = 2 * P * R / (P + R)  (F1)

    Falls back to recall-only when generated_citations is empty (P=0).
    Returns None when gold_citations is empty or absent (no ground truth).
    Returns 0.0 when gold exists but none are matched.
    """
    if not gold_citations:
        return None

    gold_set = {_normalise_citation(c) for c in gold_citations}
    gen_set  = {_normalise_citation(c) for c in (generated_citations or [])}

    hits = len(gold_set & gen_set)

    if not gen_set:
        # No generated citations → precision undefined, recall = 0
        return 0.0

    precision = hits / len(gen_set)
    recall    = hits / len(gold_set)

    if precision + recall < 1e-12:
        return 0.0

    f1 = 2.0 * precision * recall / (precision + recall)
    return round(f1, 6)


def citation_precision_recall(
    generated_citations: list,
    gold_citations:      list,
) -> dict:
    """
    Compute citation precision, recall, and F1 for debug/report storage.

    Returns dict with: precision, recall, f1, matched_citations, gold_count, gen_count
    """
    if not gold_citations:
        return {
            "precision": None, "recall": None, "f1": None,
            "matched_citations": [], "gold_count": 0, "gen_count": 0,
            "citation_status": "missing_gold_citations",
        }

    gold_norm = {_normalise_citation(c): c for c in gold_citations}
    gen_norm  = {_normalise_citation(c): c for c in (generated_citations or [])}

    gold_set = set(gold_norm.keys())
    gen_set  = set(gen_norm.keys())
    matched  = list(gold_set & gen_set)

    hits = len(matched)
    p    = round(hits / len(gen_set), 6)  if gen_set  else 0.0
    r    = round(hits / len(gold_set), 6) if gold_set else 0.0
    f1   = round(2.0 * p * r / (p + r), 6) if (p + r) > 1e-12 else 0.0

    return {
        "precision":          p,
        "recall":             r,
        "f1":                 f1,
        "matched_citations":  matched[:10],
        "gold_count":         len(gold_set),
        "gen_count":          len(gen_set),
        "citation_status":    "computed",
    }


# ─── Sr — RETRIEVAL RELEVANCE SCORE ──────────────────────────────────────────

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
        return round(min(max(float(scores[0]), 0.0), 1.0), 6)

    min_s = min(scores)
    max_s = max(scores)

    if abs(max_s - min_s) < 1e-12:
        return 1.0 if min_s > 0 else 0.0

    normalised = [(s - min_s) / (max_s - min_s) for s in scores]
    return round(sum(normalised) / len(normalised), 6)


# ─── Sc — CONTEXT COVERAGE SCORE ─────────────────────────────────────────────

def context_coverage_score(
    answer: str,
    context_chunks: list,
) -> tuple:
    """
    Context Coverage Score (Sc) — Issue 4 fix: token overlap on top-3 chunks.

    Previous implementation used BERTScore(answer, full_context) which always
    saturates near 1.0 because any answer is trivially found in 6000-char context.

    Fix: Use token overlap fraction restricted to the top-3 context chunks only.
    This gives a meaningful score that reflects whether the answer is actually
    grounded in the most relevant retrieved evidence.

    Formula:
        Sc = |answer_tokens ∩ top3_context_tokens| / |answer_tokens|

    Returns
    -------
    (score, metadata)
        score    : float in [0, 1], or None when answer/context empty.
        metadata : dict with 'metric_type' and 'coverage_method' keys.
    """
    if not answer or not context_chunks:
        return None, {"metric_type": "token_overlap", "coverage_method": "none_empty_input"}

    # Use top-3 chunks only (prevent saturation from huge context)
    top_chunks = [str(c) for c in context_chunks[:3] if c and str(c).strip()]
    if not top_chunks:
        return None, {"metric_type": "token_overlap", "coverage_method": "none_empty_chunks"}

    combined_top3 = " ".join(top_chunks)
    score = _token_overlap_fraction(answer, combined_top3)

    return score, {
        "metric_type":       "token_overlap",
        "coverage_method":   f"top_{len(top_chunks)}_chunks_token_overlap",
    }


# ─── Ss — SOURCE CONSISTENCY SCORE ───────────────────────────────────────────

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

        MAX_CHARS = 512
        truncated = [c[:MAX_CHARS] for c in valid_chunks]
        embeddings_list = manager._get_text_embeddings(truncated)
        embeddings = np.array(embeddings_list, dtype=float)

        # L2-normalise
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        norms = np.where(norms < 1e-10, 1.0, norms)
        embeddings = embeddings / norms

        # Pairwise cosine similarity (dot product on L2-normalised vectors)
        n = len(embeddings)
        sims = []
        for i in range(n):
            for j in range(i + 1, n):
                sim = float(np.dot(embeddings[i], embeddings[j]))
                sims.append(sim)

        if not sims:
            return None

        avg_sim = sum(sims) / len(sims)
        # Cosine similarity [-1, 1] → [0, 1]
        normalised = (avg_sim + 1.0) / 2.0
        return round(min(max(normalised, 0.0), 1.0), 6)

    except ImportError:
        logger.warning("numpy not installed -- Ss (source consistency) skipped.")
        return None
    except Exception as e:
        logger.warning("Source consistency score failed: %s", e)
        return None


# ─── EBCS — Evidence-Based Confidence Score ───────────────────────────────────

def compute_ebcs(
    sr: Optional[float],
    sc: Optional[float],
    ss: Optional[float],
) -> tuple:
    """
    Evidence-Based Confidence Score with strict validation and component breakdown.

    EBCS = 0.5 * Sr + 0.3 * Sc + 0.2 * Ss

    Issue 5 fix: Returns a 3-tuple (ebcs_value, status, breakdown_dict).
    breakdown_dict = {"Sr": ..., "Sc": ..., "Ss": ..., "EBCS": ...}

    Validation:
      - All components clamped to [0, 1] before computation.
      - Final EBCS clamped to [0, 1].
      - Returns (None, "missing_component", {}) when any component is unavailable.

    Returns
    -------
    (ebcs_value, ebcs_validation_status, ebcs_breakdown)
    """
    if sr is None or sc is None or ss is None:
        missing = [name for name, val in [("Sr", sr), ("Sc", sc), ("Ss", ss)] if val is None]
        logger.debug("EBCS cannot be computed — missing components: %s", ", ".join(missing))
        return None, "missing_component", {}

    try:
        sr_f = float(sr)
        sc_f = float(sc)
        ss_f = float(ss)
    except (TypeError, ValueError) as e:
        logger.warning("EBCS computation error (type conversion): %s", e)
        return None, "missing_component", {}

    # Warn on out-of-range components
    for name, val in [("Sr", sr_f), ("Sc", sc_f), ("Ss", ss_f)]:
        if not (0.0 <= val <= 1.0):
            logger.warning(
                "EBCS component %s = %.6f is outside [0, 1]. Clamping.",
                name, val,
            )

    # Clamp defensively to [0, 1]
    sr_f = min(max(sr_f, 0.0), 1.0)
    sc_f = min(max(sc_f, 0.0), 1.0)
    ss_f = min(max(ss_f, 0.0), 1.0)

    ebcs_raw     = 0.5 * sr_f + 0.3 * sc_f + 0.2 * ss_f
    ebcs_clamped = min(max(ebcs_raw, 0.0), 1.0)

    status = "clamped" if abs(ebcs_clamped - ebcs_raw) > 1e-9 else "valid"
    if status == "clamped":
        logger.warning(
            "EBCS raw value %.6f was outside [0, 1] and was clamped to %.6f.",
            ebcs_raw, ebcs_clamped,
        )

    breakdown = {
        "Sr":   round(sr_f,        6),
        "Sc":   round(sc_f,        6),
        "Ss":   round(ss_f,        6),
        "EBCS": round(ebcs_clamped, 6),
    }

    return round(ebcs_clamped, 6), status, breakdown


# ─── AGGREGATE ENTRY POINT ────────────────────────────────────────────────────

def compute_reliability_metrics(
    answer:              str,
    generated_citations: list,
    raw_scores:          list,
    gold_citations:      list,
    context_chunks:      list,
) -> dict:
    """
    Compute all reliability metrics for a single evaluation item.

    Args:
        answer:               Model-generated answer string.
        generated_citations:  List of citation dicts from run_rag() result["sources"].
                              Each dict has at least "source" and optionally "page".
        raw_scores:           List of float scores from sources[].score (retrieval scores).
        gold_citations:       List of gold citation dicts from the benchmark item.
                              Each dict has "document" and "page". Empty list → None.
        context_chunks:       List of context chunk text strings used in generation.

    Returns:
        Dict with keys:
          faithfulness_score        float | None  token-overlap / NLI score [0,1]
          faithfulness_method       str           "nli_entailment" or "token_overlap_fallback"
          faithfulness_label        str           "Faithful" | "Partially Faithful" | "Hallucinated"
          citation_accuracy         float | None  F1 citation score [0,1]
          citation_precision        float | None
          citation_recall           float | None
          citation_matched          list          matched citation keys (debug)
          citation_status           str           "computed" or "missing_gold_citations"
          sr                        float | None  retrieval relevance score [0,1]
          sc                        float | None  context coverage [0,1] (token overlap, top-3)
          sc_method                 str           "token_overlap"
          ss                        float | None  source consistency (pairwise sim) [0,1]
          ebcs                      float | None  0.5*Sr + 0.3*Sc + 0.2*Ss [0,1]
          ebcs_validation_status    str           "valid", "clamped", or "missing_component"
          ebcs_breakdown            dict          {"Sr":..., "Sc":..., "Ss":..., "EBCS":...}
    """
    sr = retrieval_relevance_score(raw_scores)

    sc_val, sc_meta   = context_coverage_score(answer, context_chunks)
    faith_val, f_meta = faithfulness_score(answer, context_chunks)
    ss                = source_consistency_score(context_chunks)

    # Citation metrics (F1-style, Issue 2 fix)
    cit_detail = citation_precision_recall(generated_citations, gold_citations)
    cit_acc    = citation_accuracy(generated_citations, gold_citations)
    cit_status = cit_detail.get("citation_status", "missing_gold_citations")

    # EBCS with component breakdown (Issue 5 fix — returns 3-tuple now)
    ebcs_val, ebcs_status, ebcs_breakdown = compute_ebcs(sr, sc_val, ss)

    return {
        # Faithfulness
        "faithfulness_score":     faith_val,
        "faithfulness_method":    f_meta.get("model_used", ""),
        "faithfulness_label":     f_meta.get("faithfulness_label", "Unknown"),
        # Citation accuracy (F1-style)
        "citation_accuracy":      cit_acc,
        "citation_precision":     cit_detail.get("precision"),
        "citation_recall":        cit_detail.get("recall"),
        "citation_matched":       cit_detail.get("matched_citations", []),
        "citation_status":        cit_status,
        # EBCS components
        "sr":                     sr,
        "sc":                     sc_val,
        "sc_method":              sc_meta.get("coverage_method", ""),
        "ss":                     ss,
        "ebcs":                   ebcs_val,
        "ebcs_validation_status": ebcs_status,
        "ebcs_breakdown":         ebcs_breakdown,
    }
