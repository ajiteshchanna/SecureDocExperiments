"""
SecureDocAI -- Retrieval Metrics
Computes Precision@K, Recall@K, MRR, and nDCG@K.

All functions are pure Python -- no sklearn / scipy dependency.
Chunk relevance is determined by matching chunk IDs from the retrieved list
against the supporting_chunks ground-truth list in the eval item.

Chunk ID format accepted:
  "Constitution of India.pdf::63"   (source::page)
  "Constitution of India.pdf::63-65"
  "doc-22.pdf::450"
  Plain filenames without page numbers are also handled.

Functions
---------
precision_at_k(retrieved, relevant, k) -> float | None
recall_at_k(retrieved, relevant, k)    -> float | None
mrr(retrieved, relevant)               -> float | None
ndcg_at_k(retrieved, relevant, k)      -> float | None
compute_retrieval_metrics(retrieved_ids, supporting_chunks, k) -> dict
"""

from __future__ import annotations
import math
import re
from typing import Optional


# --- INTERNAL HELPERS ---------------------------------------------------------

def _normalise_chunk_id(chunk_id: str) -> str:
    """
    Normalise a chunk identifier for comparison.

    Rules:
      - Lowercase and strip whitespace
      - Collapse multiple spaces
      - Preserve :: separator between source and page
      - Strip trailing/leading whitespace around the separator
    """
    s = str(chunk_id).strip().lower()
    # Normalise whitespace around the :: separator
    s = re.sub(r"\s*::\s*", "::", s)
    # Collapse any remaining multiple spaces
    s = re.sub(r"\s+", " ", s)
    return s


def _to_norm_set(items) -> set:
    """Normalise a list of chunk IDs to a set of normalised strings."""
    return {_normalise_chunk_id(x) for x in (items or [])}


def _normalise_list(items) -> list:
    """Normalise a list of chunk IDs preserving order."""
    return [_normalise_chunk_id(x) for x in (items or [])]


def _truncate(retrieved: list, k: int) -> list:
    """Return first min(k, len(retrieved)) items."""
    return retrieved[:k]


# --- INDIVIDUAL METRICS -------------------------------------------------------

def precision_at_k(
    retrieved: list,
    relevant: list,
    k: int,
) -> Optional[float]:
    """
    Precision@K = |retrieved[:K] intersect relevant| / K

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
    Recall@K = |retrieved[:K] intersect relevant| / |relevant|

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


# --- AGGREGATE ENTRY POINT ----------------------------------------------------

def compute_retrieval_metrics(
    retrieved_ids: list,
    supporting_chunks: list,
    k: int = 5,
) -> dict:
    """
    Compute all retrieval metrics for a single evaluation item.

    Args:
        retrieved_ids:     Ordered list of chunk IDs / source strings returned
                           by the RAG pipeline (position = rank).
        supporting_chunks: Ground-truth relevant chunk IDs from the eval JSON.
                           When empty, all metrics return None (not 0).
        k:                 Cut-off rank for @K metrics (default 5).

    Returns:
        Dict with keys: precision_at_k, recall_at_k, mrr, ndcg_at_k,
        retrieval_metric_status.
        All metric values are float in [0, 1] or None when inputs are insufficient.
        retrieval_metric_status is one of:
          "computed"                  -- supporting_chunks present, metrics computed
          "missing_supporting_chunks" -- no ground-truth chunks, all metrics null
    """
    if not supporting_chunks:
        return {
            "precision_at_k":           None,
            "recall_at_k":              None,
            "mrr":                      None,
            "ndcg_at_k":               None,
            "retrieval_metric_status":  "missing_supporting_chunks",
        }

    return {
        "precision_at_k":          precision_at_k(retrieved_ids, supporting_chunks, k),
        "recall_at_k":             recall_at_k(retrieved_ids, supporting_chunks, k),
        "mrr":                     mrr(retrieved_ids, supporting_chunks),
        "ndcg_at_k":               ndcg_at_k(retrieved_ids, supporting_chunks, k),
        "retrieval_metric_status": "computed",
    }
