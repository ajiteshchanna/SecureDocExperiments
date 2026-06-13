"""
SecureDocAI — Retrieval Metrics
Computes Precision@K, Recall@K, MRR, and nDCG@K.

All functions are pure Python — no sklearn / scipy dependency.
Chunk relevance is determined by matching chunk IDs from the retrieved list
against the ``supporting_chunks`` ground-truth list in the eval item.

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
from typing import Optional


# ─── INTERNAL HELPERS ─────────────────────────────────────────────────────────

def _to_set(items) -> set:
    """Normalise a list to a frozenset of lowercase stripped strings."""
    return {str(x).strip().lower() for x in (items or [])}


def _truncate(retrieved: list, k: int) -> list:
    """Return first min(k, len(retrieved)) items."""
    return retrieved[:k]


# ─── INDIVIDUAL METRICS ───────────────────────────────────────────────────────

def precision_at_k(
    retrieved: list[str],
    relevant: list[str],
    k: int,
) -> Optional[float]:
    """
    Precision@K = |retrieved[:K] ∩ relevant| / K

    Returns None when retrieved or relevant is empty, or K ≤ 0.
    """
    if not retrieved or not relevant or k <= 0:
        return None
    top_k   = _truncate(retrieved, k)
    rel_set = _to_set(relevant)
    hits    = sum(1 for r in top_k if str(r).strip().lower() in rel_set)
    return round(hits / k, 6)


def recall_at_k(
    retrieved: list[str],
    relevant: list[str],
    k: int,
) -> Optional[float]:
    """
    Recall@K = |retrieved[:K] ∩ relevant| / |relevant|

    Returns None when retrieved or relevant is empty, or K ≤ 0.
    """
    if not retrieved or not relevant or k <= 0:
        return None
    top_k   = _truncate(retrieved, k)
    rel_set = _to_set(relevant)
    hits    = sum(1 for r in top_k if str(r).strip().lower() in rel_set)
    return round(hits / len(rel_set), 6)


def mrr(
    retrieved: list[str],
    relevant: list[str],
) -> Optional[float]:
    """
    Mean Reciprocal Rank = 1 / rank_of_first_relevant_hit

    Returns 0.0 when no relevant item appears in retrieved.
    Returns None when retrieved or relevant is empty.
    """
    if not retrieved or not relevant:
        return None
    rel_set = _to_set(relevant)
    for rank, item in enumerate(retrieved, 1):
        if str(item).strip().lower() in rel_set:
            return round(1.0 / rank, 6)
    return 0.0


def ndcg_at_k(
    retrieved: list[str],
    relevant: list[str],
    k: int,
) -> Optional[float]:
    """
    Normalized Discounted Cumulative Gain @ K.

    Relevance is binary (1 if in relevant set, 0 otherwise).

    DCG@K  = Σ_{i=1}^{K}  rel_i / log2(i + 1)
    IDCG@K = Σ_{i=1}^{min(K,|relevant|)}  1 / log2(i + 1)
    nDCG@K = DCG@K / IDCG@K

    Returns None when retrieved or relevant is empty, or K ≤ 0.
    Returns 0.0 when no relevant item is in top-K.
    """
    if not retrieved or not relevant or k <= 0:
        return None

    top_k   = _truncate(retrieved, k)
    rel_set = _to_set(relevant)

    # Actual DCG
    dcg = sum(
        (1.0 / math.log2(i + 2))
        for i, item in enumerate(top_k)
        if str(item).strip().lower() in rel_set
    )

    # Ideal DCG — all relevant items at the top
    ideal_hits = min(k, len(rel_set))
    idcg = sum(1.0 / math.log2(i + 2) for i in range(ideal_hits))

    if idcg < 1e-12:
        return 0.0

    return round(dcg / idcg, 6)


# ─── AGGREGATE ENTRY POINT ────────────────────────────────────────────────────

def compute_retrieval_metrics(
    retrieved_ids: list[str],
    supporting_chunks: list[str],
    k: int = 5,
) -> dict:
    """
    Compute all retrieval metrics for a single evaluation item.

    Args:
        retrieved_ids:     Ordered list of chunk IDs / source strings returned
                           by the RAG pipeline (position = rank).
        supporting_chunks: Ground-truth relevant chunk IDs from the eval JSON.
        k:                 Cut-off rank for @K metrics (default 5).

    Returns:
        Dict with keys: precision_at_k, recall_at_k, mrr, ndcg_at_k.
        All values are float in [0, 1] or None when inputs are insufficient.
    """
    return {
        "precision_at_k": precision_at_k(retrieved_ids, supporting_chunks, k),
        "recall_at_k":    recall_at_k(retrieved_ids, supporting_chunks, k),
        "mrr":            mrr(retrieved_ids, supporting_chunks),
        "ndcg_at_k":      ndcg_at_k(retrieved_ids, supporting_chunks, k),
    }
