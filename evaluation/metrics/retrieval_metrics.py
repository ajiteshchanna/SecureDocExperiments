"""
SecureDocAI -- Retrieval Metrics  (v3 -- Calibrated & Bug-Fixed)
Computes Precision@K, Recall@K, MRR, and nDCG@K.

All functions are pure Python -- no sklearn / scipy dependency.

FIXES (v3)
----------
Issue 1 — supporting_chunks format mismatch (CRITICAL BUG FIX):
    The benchmark stores supporting_chunks as a list of dicts:
        [{"chunk_id": "file.pdf::17", "document_id": "...", ...}]
    Previously, compute_retrieval_metrics() compared these dicts directly against
    retrieved_id strings — always yielding zero intersection.

    Fix: _extract_chunk_id_strings() unwraps dicts to their chunk_id string.
    It accepts both list-of-dicts (new format) and list-of-strings (legacy format).

Chunk ID normalization (matching rules):
    Retrieved IDs (from runner._extract_retrieved_ids):
        Format: "{full_source_path}::{page}"  or  "{full_source_path}"
    Gold chunk IDs (from annotation_engine):
        Format: "{full_source_path}::{page}"  (may include full or relative path)

    Normalization pipeline applied to both sides:
        1. Lowercase
        2. Replace backslash with forward slash (Windows path safety)
        3. Strip to basename (filename only) before the :: separator
           e.g. "D:/project/data/raw_docs/file.pdf::17" → "file.pdf::17"
        4. Collapse whitespace around the :: separator

Debug logging:
    When DEBUG_RETRIEVAL_METRICS=True (set in compute_retrieval_metrics call),
    logs: gold_ids, retrieved_ids, normalized_gold, normalized_retrieved, matched_ids

Functions
---------
precision_at_k(retrieved, relevant, k)     -> float | None
recall_at_k(retrieved, relevant, k)        -> float | None
mrr(retrieved, relevant)                   -> float | None
ndcg_at_k(retrieved, relevant, k)          -> float | None
compute_retrieval_metrics(retrieved_ids, supporting_chunks, k, debug) -> dict
"""

from __future__ import annotations
import math
import re
import logging
from pathlib import Path
from typing import Optional, List, Union

logger = logging.getLogger(__name__)


# ─── CHUNK ID EXTRACTION FROM MIXED INPUT ─────────────────────────────────────

def _extract_chunk_id_strings(supporting_chunks: list) -> List[str]:
    """
    Extract chunk_id strings from supporting_chunks regardless of input format.

    Accepts:
        - List of dicts:   [{"chunk_id": "file.pdf::17", ...}, ...]   (new format)
        - List of strings: ["file.pdf::17", ...]                       (legacy format)
        - Mixed lists

    Returns:
        List of raw chunk_id strings (unnormalized).
    """
    ids: List[str] = []
    for item in (supporting_chunks or []):
        if isinstance(item, dict):
            # New format: dict with chunk_id key
            chunk_id = item.get("chunk_id", "")
            if chunk_id:
                ids.append(str(chunk_id))
            else:
                # Fallback: try to reconstruct from document_id + page_start
                doc  = item.get("document_id", "")
                page = item.get("page_start", "")
                if doc:
                    ids.append(f"{doc}::{page}" if page != "" else doc)
        elif isinstance(item, str) and item.strip():
            ids.append(item.strip())
    return ids


# ─── NORMALISATION ────────────────────────────────────────────────────────────

def _normalise_chunk_id(chunk_id: str) -> str:
    """
    Normalise a chunk identifier for comparison.

    Normalization pipeline:
      1. Lowercase and strip outer whitespace
      2. Replace backslashes with forward slashes (Windows path safety)
      3. Split on '::' and reduce the left part (source path) to basename only
         e.g. "D:/data/raw_docs/report.pdf::17"  →  "report.pdf::17"
              "report.pdf::17"                   →  "report.pdf::17"  (unchanged)
      4. Strip whitespace around the '::' separator
      5. Collapse remaining multiple spaces
    """
    s = str(chunk_id).strip().lower()
    s = s.replace("\\", "/")

    # Split on '::' and reduce source path to basename
    parts = s.split("::", 1)
    if len(parts) == 2:
        source_part = parts[0].strip()
        page_part   = parts[1].strip()
        # Reduce source to filename only (handles both absolute and relative paths)
        basename = source_part.split("/")[-1].strip()
        s = f"{basename}::{page_part}"
    else:
        # No '::' separator — just reduce the whole thing to a basename
        source_part = parts[0].strip()
        s = source_part.split("/")[-1].strip()

    # Collapse multiple spaces
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _to_norm_set(items: list) -> set:
    """Normalise a list of chunk ID strings to a set of normalised strings."""
    return {_normalise_chunk_id(x) for x in (items or []) if x}


def _normalise_list(items: list) -> list:
    """Normalise a list of chunk ID strings preserving order."""
    return [_normalise_chunk_id(x) for x in (items or []) if x]


def _truncate(retrieved: list, k: int) -> list:
    """Return first min(k, len(retrieved)) items."""
    return retrieved[:k]


# ─── INDIVIDUAL METRICS ───────────────────────────────────────────────────────

def precision_at_k(
    retrieved: list,
    relevant: list,
    k: int,
) -> Optional[float]:
    """
    Precision@K = |retrieved[:K] ∩ relevant| / K

    Returns None when retrieved or relevant is empty, or K <= 0.
    """
    if not retrieved or not relevant or k <= 0:
        return None
    top_k   = _truncate(_normalise_list(retrieved), k)
    rel_set = _to_norm_set(relevant)
    hits    = sum(1 for r in top_k if r in rel_set)
    return round(hits / k, 6)


def recall_at_k(
    retrieved: list,
    relevant: list,
    k: int,
) -> Optional[float]:
    """
    Recall@K = |retrieved[:K] ∩ relevant| / |relevant|

    Returns None when retrieved or relevant is empty, or K <= 0.
    """
    if not retrieved or not relevant or k <= 0:
        return None
    top_k   = _truncate(_normalise_list(retrieved), k)
    rel_set = _to_norm_set(relevant)
    hits    = sum(1 for r in top_k if r in rel_set)
    return round(hits / len(rel_set), 6)


def mrr(
    retrieved: list,
    relevant: list,
) -> Optional[float]:
    """
    Mean Reciprocal Rank = 1 / rank_of_first_relevant_hit

    Returns 0.0 when no relevant item appears in retrieved.
    Returns None when retrieved or relevant is empty.
    """
    if not retrieved or not relevant:
        return None
    rel_set = _to_norm_set(relevant)
    for rank, item in enumerate(_normalise_list(retrieved), 1):
        if item in rel_set:
            return round(1.0 / rank, 6)
    return 0.0


def ndcg_at_k(
    retrieved: list,
    relevant: list,
    k: int,
) -> Optional[float]:
    """
    Normalized Discounted Cumulative Gain @ K.

    Relevance is binary (1 if in relevant set, 0 otherwise).

    DCG@K  = sum_{i=1}^{K}  rel_i / log2(i + 1)
    IDCG@K = sum_{i=1}^{min(K,|relevant|)}  1 / log2(i + 1)
    nDCG@K = DCG@K / IDCG@K

    Returns None when retrieved or relevant is empty, or K <= 0.
    Returns 0.0 when no relevant item is in top-K.
    """
    if not retrieved or not relevant or k <= 0:
        return None

    top_k   = _truncate(_normalise_list(retrieved), k)
    rel_set = _to_norm_set(relevant)

    # Actual DCG
    dcg = sum(
        (1.0 / math.log2(i + 2))
        for i, item in enumerate(top_k)
        if item in rel_set
    )

    # Ideal DCG -- all relevant items at the top
    ideal_hits = min(k, len(rel_set))
    idcg = sum(1.0 / math.log2(i + 2) for i in range(ideal_hits))

    if idcg < 1e-12:
        return 0.0

    return round(dcg / idcg, 6)


# ─── AGGREGATE ENTRY POINT ────────────────────────────────────────────────────

def compute_retrieval_metrics(
    retrieved_ids:     list,
    supporting_chunks: list,
    k:                 int  = 5,
    debug:             bool = False,
) -> dict:
    """
    Compute all retrieval metrics for a single evaluation item.

    Args:
        retrieved_ids:     Ordered list of chunk IDs returned by the RAG pipeline
                           (position = rank). Format: "{source}::{page}" strings.
        supporting_chunks: Ground-truth relevant chunks from the eval JSON.
                           Accepts EITHER:
                             - List of dicts: [{"chunk_id": "...", ...}]   (new format)
                             - List of strings: ["source::page", ...]       (legacy)
                           When empty, all metrics return None (not 0).
        k:                 Cut-off rank for @K metrics (default 5).
        debug:             When True, logs normalized IDs and match details.

    Returns:
        Dict with keys:
          precision_at_k           float | None
          recall_at_k              float | None
          mrr                      float | None
          ndcg_at_k                float | None
          retrieval_metric_status  str   "computed" | "missing_supporting_chunks"
          matched_chunk_ids        list  Normalized IDs that matched (for debugging)
          gold_chunk_ids_norm      list  Normalized gold IDs (for debugging)
          retrieved_ids_norm       list  Normalized retrieved IDs (for debugging)
    """
    # ── Extract chunk_id strings from supporting_chunks (handles dict/str mixed) ──
    gold_strings = _extract_chunk_id_strings(supporting_chunks)

    if not gold_strings:
        return {
            "precision_at_k":          None,
            "recall_at_k":             None,
            "mrr":                     None,
            "ndcg_at_k":              None,
            "retrieval_metric_status": "missing_supporting_chunks",
            "matched_chunk_ids":       [],
            "gold_chunk_ids_norm":     [],
            "retrieved_ids_norm":      [],
        }

    # ── Normalize both sides ──────────────────────────────────────────────────
    norm_gold     = list(_to_norm_set(gold_strings))          # set (unordered, for matching)
    norm_gold_set = set(norm_gold)
    norm_retrieved = _normalise_list(retrieved_ids or [])     # ordered list (rank preserved)

    # ── Find matched IDs ──────────────────────────────────────────────────────
    matched = [r for r in norm_retrieved if r in norm_gold_set]

    if debug:
        logger.debug(
            "Retrieval metrics debug:\n"
            "  Gold (raw)      : %s\n"
            "  Gold (norm)     : %s\n"
            "  Retrieved (norm): %s\n"
            "  Matched         : %s",
            gold_strings[:5],
            norm_gold[:5],
            norm_retrieved[:10],
            matched[:5],
        )

    return {
        "precision_at_k":          precision_at_k(retrieved_ids, gold_strings, k),
        "recall_at_k":             recall_at_k(retrieved_ids, gold_strings, k),
        "mrr":                     mrr(retrieved_ids, gold_strings),
        "ndcg_at_k":              ndcg_at_k(retrieved_ids, gold_strings, k),
        "retrieval_metric_status": "computed",
        "matched_chunk_ids":       matched[:10],       # cap at 10 for storage
        "gold_chunk_ids_norm":     norm_gold[:10],
        "retrieved_ids_norm":      norm_retrieved[:10],
    }
