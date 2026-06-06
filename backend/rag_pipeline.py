"""
SecureDocAI - RAG Pipeline  (Optimized v2.1)
Experiment-aware pipeline. Feature stages are gated by flags in config.py.

Active pipeline per experiment:
  E1  Query → FAISS → Context → Phi3 → Answer + Sources
  E2  Query → FAISS + BM25(RRF) → Merge → Context → Phi3 → Answer + Sources
  E3  Query → FAISS + BM25(RRF) → Merge → CrossEncoder Rerank → Context → Phi3+Mistral → Answer
  E4  E3 pipeline + EBCS confidence scoring
  E5  E4 pipeline with BGE reranker replacing CrossEncoder
  E6  E4 pipeline with no reranking (ablation study)
  E7  E4 pipeline with Qdrant replacing FAISS

Optimization changelog (v2.1):
  - Replaced _merge() with _rrf_merge() using Reciprocal Rank Fusion
  - Fixed BM25 tokenizer: legal-aware (handles "Article-21" → ["article","21","article-21"])
  - Fixed _build_context(): MIN_CHUNK_CHARS threshold prevents noise fragments
  - Fixed EBCS confidence: sigmoid normalization for CrossEncoder, min-max for BGE
  - Added comprehensive retrieval debug logging (DEBUG_RETRIEVAL flag)
  - BM25 index pre-caching via _BM25Cache (no per-query rebuild)
  - Query normalization via backend.query_processor
"""

import math
import logging
from typing import List, Tuple, Dict, Any, Optional

from config import (
    FAISS_TOP_K, BM25_TOP_K, RERANKER_TOP_K,
    RERANKER_MODEL_NAME, BGE_RERANKER_MODEL_NAME,
    MAX_CONTEXT_CHARS, MIN_CHUNK_CHARS,
    USE_BM25, USE_RERANKER, USE_CONFIDENCE,
    RERANKER_TYPE, VECTOR_DB,
    EXPERIMENT_MODE, DEBUG_RETRIEVAL, RRF_K,
)

logger = logging.getLogger(__name__)


# ─── RERANKER SINGLETONS ──────────────────────────────────────────────────────
# Each reranker type has its own singleton cache.
# Loaded lazily — only when USE_RERANKER=True and the relevant type is active.

_reranker_ce  = None   # CrossEncoder singleton  (E3, E4, E7)
_reranker_bge = None   # BGE reranker singleton  (E5)


def _load_crossencoder():
    """Load and cache the CrossEncoder reranker (ms-marco-MiniLM)."""
    global _reranker_ce
    if _reranker_ce is None:
        try:
            from sentence_transformers import CrossEncoder
            import transformers
            transformers.logging.set_verbosity_error()
            print(f"  🔧 Loading CrossEncoder reranker: {RERANKER_MODEL_NAME}...")
            _reranker_ce = CrossEncoder(RERANKER_MODEL_NAME)
            print("  ✓ CrossEncoder reranker ready.")
        except Exception as e:
            logger.warning(f"CrossEncoder unavailable ({e}) — will skip re-ranking.")
    return _reranker_ce


def _load_bge():
    """Load and cache the BGE reranker (BAAI/bge-reranker-base).

    BGE reranker uses the same CrossEncoder class from sentence-transformers —
    no additional package required beyond what is already installed.
    """
    global _reranker_bge
    if _reranker_bge is None:
        try:
            from sentence_transformers import CrossEncoder
            import transformers
            transformers.logging.set_verbosity_error()
            print(f"  🔧 Loading BGE reranker: {BGE_RERANKER_MODEL_NAME}...")
            _reranker_bge = CrossEncoder(BGE_RERANKER_MODEL_NAME)
            print("  ✓ BGE reranker ready.")
        except Exception as e:
            logger.warning(f"BGE reranker unavailable ({e}) — will skip re-ranking.")
    return _reranker_bge


def get_reranker_instance(reranker_type: str = RERANKER_TYPE):
    """
    Reranker factory. Returns the appropriate singleton based on reranker_type.

    Args:
        reranker_type: "crossencoder" | "bge" | "none"

    Returns:
        Loaded reranker object, or None if type is "none" or loading fails.
    """
    if reranker_type == "crossencoder":
        return _load_crossencoder()
    elif reranker_type == "bge":
        return _load_bge()
    elif reranker_type == "none":
        return None
    else:
        logger.warning(f"Unknown RERANKER_TYPE '{reranker_type}' — skipping re-ranking.")
        return None


# ─── BM25 INDEX CACHE ─────────────────────────────────────────────────────────
# Pre-built BM25 index — populated by build_bm25_index() at processing time.
# Avoids rebuilding the BM25 index on every single query (major latency fix).

class _BM25Cache:
    """In-memory BM25 index cache. Built once per session."""
    index    = None     # BM25Okapi instance
    docs     = []       # Ordered list of Document objects (parallel to index corpus)
    tokenized = []      # Pre-tokenized corpus (parallel to docs)

_bm25_cache = _BM25Cache()


def build_bm25_index(all_chunks: list) -> None:
    """
    Pre-build and cache the BM25 index from all document chunks.

    Called once after document processing (or at Q&A session start).
    Subsequent BM25 searches reuse this cached index — no per-query rebuild.

    Args:
        all_chunks: List of LangChain Document objects (full corpus)
    """
    if not all_chunks:
        logger.warning("build_bm25_index: no chunks provided — BM25 index not built.")
        return

    try:
        from rank_bm25 import BM25Okapi
        from backend.query_processor import tokenize_for_bm25

        print(f"  📇 Building BM25 index ({len(all_chunks)} chunks)...")
        tokenized = [tokenize_for_bm25(d.page_content) for d in all_chunks]

        _bm25_cache.index     = BM25Okapi(tokenized)
        _bm25_cache.docs      = all_chunks
        _bm25_cache.tokenized = tokenized
        print(f"  ✓ BM25 index ready ({len(all_chunks)} chunks indexed).")

    except ImportError:
        logger.warning("rank-bm25 not installed — BM25 search disabled. Run: pip install rank-bm25")
    except Exception as e:
        logger.error(f"BM25 index build failed: {e}")


def clear_bm25_index() -> None:
    """Clear the BM25 cache (call when documents are reprocessed)."""
    _bm25_cache.index     = None
    _bm25_cache.docs      = []
    _bm25_cache.tokenized = []


# ─── RETRIEVAL ────────────────────────────────────────────────────────────────

def _semantic_search(query: str, vs) -> list:
    """
    Vector similarity search. Always active in all experiments.
    Works with both FAISS (E1–E6) and Qdrant (E7) vectorstores
    as long as the VS object exposes similarity_search_with_score().

    Returns:
        List of (Document, score) tuples. Score is cosine similarity [0, 1].
    """
    try:
        from backend.query_processor import normalize_query
        normalized = normalize_query(query)
        return vs.similarity_search_with_score(normalized, k=FAISS_TOP_K)
    except Exception as e:
        logger.error(f"Semantic search error: {e}")
        return []


def _bm25_search(query: str, all_chunks: list = None) -> list:
    """
    BM25 keyword search. Active when USE_BM25=True (E2–E7).

    Uses the pre-built BM25 cache when available (fast path).
    Falls back to building from all_chunks if cache is empty (slow path).

    Key fix: uses legal-aware tokenizer from query_processor instead of
    naive .lower().split() — handles "Article-21" vs "Article 21" correctly.

    Returns:
        List of (Document, score) tuples, top BM25_TOP_K results with score > 0.
    """
    # Fast path: use pre-built cache
    if _bm25_cache.index is not None:
        return _bm25_search_cached(query)

    # Slow path: build from all_chunks (first query before caching)
    chunks = all_chunks or []
    if not chunks:
        logger.warning("BM25: no chunks available and no cache — skipping.")
        return []

    try:
        from rank_bm25 import BM25Okapi
        from backend.query_processor import tokenize_for_bm25, normalize_query

        normalized = normalize_query(query)
        query_tokens = tokenize_for_bm25(normalized)

        # Tokenize corpus with legal-aware tokenizer (one-time cost this query)
        corpus = [tokenize_for_bm25(d.page_content) for d in chunks]
        bm25   = BM25Okapi(corpus)
        scores = bm25.get_scores(query_tokens)
        ranked = sorted(zip(chunks, scores), key=lambda x: x[1], reverse=True)
        return [(d, float(s)) for d, s in ranked[:BM25_TOP_K] if s > 0]

    except ImportError:
        logger.warning("rank-bm25 not installed — skipping keyword search.")
        return []
    except Exception as e:
        logger.error(f"BM25 search error: {e}")
        return []


def _bm25_search_cached(query: str) -> list:
    """
    BM25 search using the pre-built cached index.
    Called internally when _bm25_cache.index is populated.
    """
    try:
        from backend.query_processor import tokenize_for_bm25, normalize_query

        normalized   = normalize_query(query)
        query_tokens = tokenize_for_bm25(normalized)

        scores = _bm25_cache.index.get_scores(query_tokens)
        ranked = sorted(
            zip(_bm25_cache.docs, scores),
            key=lambda x: x[1],
            reverse=True
        )
        return [(d, float(s)) for d, s in ranked[:BM25_TOP_K] if s > 0]

    except Exception as e:
        logger.error(f"BM25 cached search error: {e}")
        return []


def _rrf_merge(sem: list, kw: list, k: int = RRF_K) -> list:
    """
    Reciprocal Rank Fusion merge for FAISS + BM25 results.

    Replaces the old score-discarding _merge(). RRF properly combines results
    from two incompatible scoring systems (cosine similarity vs BM25 score)
    by using rank position instead of raw scores.

    Formula: RRF(d) = Σ 1/(k + rank_i(d))
    Standard k=60 (Robertson & Zaragoza, 2009).

    Args:
        sem: List of (Document, score) from FAISS semantic search
        kw:  List of (Document, score) from BM25 keyword search
        k:   RRF constant (default 60)

    Returns:
        List of (Document, rrf_score) tuples, ordered by RRF score descending.
        All scores preserved — no information discarded.
    """
    rrf_scores: Dict[int, float] = {}
    doc_map:    Dict[int, Any]   = {}

    def _add_ranked_list(results: list, weight: float = 1.0):
        for rank, (doc, _) in enumerate(results, 1):
            doc_id = hash(doc.page_content.strip())
            rrf_contribution = weight / (k + rank)
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + rrf_contribution
            doc_map[doc_id] = doc

    # Both lists contribute equally (symmetric fusion)
    _add_ranked_list(sem, weight=1.0)
    _add_ranked_list(kw,  weight=1.0)

    # Sort by combined RRF score (descending)
    ranked = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
    return [(doc_map[doc_id], score) for doc_id, score in ranked]


def _rerank(query: str, docs_with_scores: list, reranker_type: str = RERANKER_TYPE) -> list:
    """
    Dynamic reranking dispatcher. Routes to the correct reranker backend.

    Args:
        query:            User query string.
        docs_with_scores: List of (Document, score) tuples to rerank.
        reranker_type:    "crossencoder" | "bge" | "none"

    Returns:
        List of (Document, normalized_score) tuples, top RERANKER_TOP_K results.
        Scores are normalized: CrossEncoder via sigmoid, BGE via min-max.
        Falls back to original scores if reranker is unavailable.
    """
    if not docs_with_scores:
        return []

    docs = [d for d, _ in docs_with_scores]
    reranker = get_reranker_instance(reranker_type)

    if reranker is None:
        # Covers RERANKER_TYPE="none" (E6) and load failures
        logger.debug(f"No reranker active for type='{reranker_type}' — returning top docs.")
        return docs_with_scores[:RERANKER_TOP_K]

    try:
        from backend.query_processor import normalize_query
        norm_query = normalize_query(query)

        raw_scores = reranker.predict([(norm_query, d.page_content) for d in docs])
        raw_scores = [float(s) for s in raw_scores]  # cast numpy.float32 → Python float

        # Normalize scores to [0, 1] range for consistent confidence calculation
        if reranker_type == "crossencoder":
            # CrossEncoder returns logit-scale scores (can be negative or >10)
            # Sigmoid maps logits to probabilities: sigmoid(x) = 1/(1+e^-x)
            normalized = [1.0 / (1.0 + math.exp(-s)) for s in raw_scores]
        elif reranker_type == "bge":
            # BGE scores are typically in [0, 1] range but can exceed 1.0
            # Apply min-max normalization to guarantee [0, 1]
            min_s, max_s = min(raw_scores), max(raw_scores)
            span = max_s - min_s
            if span > 1e-9:
                normalized = [(s - min_s) / span for s in raw_scores]
            else:
                normalized = [1.0] * len(raw_scores)
        else:
            normalized = raw_scores  # Unknown reranker: pass through

        ranked = sorted(zip(docs, normalized), key=lambda x: x[1], reverse=True)
        return ranked[:RERANKER_TOP_K]

    except Exception as e:
        logger.error(f"Reranker error ({reranker_type}): {e}")
        return docs_with_scores[:RERANKER_TOP_K]


def _build_context(ranked: list) -> Tuple[str, list]:
    """
    Build context string and source citation list from ranked (doc, score) pairs.

    Improvements over v2.0:
      - MIN_CHUNK_CHARS threshold: chunks truncated below this are skipped
        (prevents 50-char noise fragments that confuse the model)
      - Context format improved: clearer section headers for SLM parsing
      - Deduplication at context level (same chunk may appear from FAISS + BM25)
    """
    parts, citations, total = [], [], 0
    seen_content = set()

    for i, (doc, score) in enumerate(ranked, 1):
        text   = doc.page_content.strip()
        source = doc.metadata.get("source", "unknown")
        page   = doc.metadata.get("page", "?")

        # Deduplicate at context level
        content_hash = hash(text[:200])  # hash first 200 chars for near-duplicate check
        if content_hash in seen_content:
            continue
        seen_content.add(content_hash)

        remaining = MAX_CONTEXT_CHARS - total
        # Stop if not enough space for a meaningful chunk
        if remaining < MIN_CHUNK_CHARS:
            break

        # Truncate if needed — but only if the truncated portion is still substantial
        if len(text) > remaining:
            if remaining < MIN_CHUNK_CHARS:
                break
            text = text[:remaining].rstrip() + "..."

        # Improved context header format (clearer for SLMs)
        header = f"[Source {i}: {source}, Page {page}]"
        section = f"{header}\n{text}"

        parts.append(section)
        citations.append({
            "source": source,
            "page":   page,
            "score":  round(float(score), 4),
            "chunk":  i,
        })
        total += len(section)

    return "\n\n---\n\n".join(parts), citations


# ─── RETRIEVAL DEBUG LOGGING ──────────────────────────────────────────────────

def _log_retrieval_debug(
    query: str,
    sem_results: list,
    bm25_results: list,
    merged: list,
    ranked: list,
    context: str,
    citations: list,
) -> None:
    """
    Professional retrieval debugging framework.

    Prints a structured debug report when DEBUG_RETRIEVAL=True:
      - Normalized query vs original
      - FAISS top-K with scores
      - BM25 top-K with scores
      - RRF-merged results with combined scores
      - Final ranked/reranked results
      - Context preview (first 300 chars per chunk)
      - Total context length and estimated token count

    Enable via: DEBUG_RETRIEVAL=True in config.py
    """
    try:
        from backend.query_processor import normalize_query, debug_query_normalization
        qinfo = debug_query_normalization(query)
    except Exception:
        qinfo = {"original": query, "normalized": query, "bm25_tokens": []}

    sep = "─" * 70

    print(f"\n{sep}")
    print(f"  🔍 RETRIEVAL DEBUG REPORT")
    print(sep)
    print(f"  Query (original):   {qinfo['original']}")
    print(f"  Query (normalized): {qinfo['normalized']}")
    print(f"  BM25 tokens:        {qinfo.get('bm25_tokens', [])}")
    print()

    # FAISS results
    print(f"  📊 FAISS Semantic Results (top {len(sem_results)}):")
    for rank, (doc, score) in enumerate(sem_results, 1):
        src  = doc.metadata.get("source", "?")
        page = doc.metadata.get("page", "?")
        preview = doc.page_content.strip()[:80].replace("\n", " ")
        print(f"    #{rank:2d} [{score:.4f}] {src} p.{page} | {preview}...")

    print()

    # BM25 results
    if bm25_results:
        print(f"  📝 BM25 Keyword Results (top {len(bm25_results)}):")
        for rank, (doc, score) in enumerate(bm25_results, 1):
            src  = doc.metadata.get("source", "?")
            page = doc.metadata.get("page", "?")
            preview = doc.page_content.strip()[:80].replace("\n", " ")
            print(f"    #{rank:2d} [{score:.4f}] {src} p.{page} | {preview}...")
    else:
        print(f"  📝 BM25: disabled or no results (score=0 for all chunks)")

    print()

    # RRF-merged / final ranked results
    print(f"  🏆 Final Ranked Results (after {'reranking' if USE_RERANKER else 'merge'}, top {len(ranked)}):")
    for rank, (doc, score) in enumerate(ranked, 1):
        src  = doc.metadata.get("source", "?")
        page = doc.metadata.get("page", "?")
        extr = doc.metadata.get("extraction", "text")
        preview = doc.page_content.strip()[:100].replace("\n", " ")
        print(f"    #{rank:2d} [{score:.4f}] {src} p.{page} ({extr}) | {preview}...")

    print()

    # Context statistics
    char_count  = len(context)
    token_est   = char_count // 4   # ~4 chars/token approximation
    chunk_count = len(citations)
    print(f"  📋 Context Built:")
    print(f"    Chunks included : {chunk_count}")
    print(f"    Context chars   : {char_count} / {MAX_CONTEXT_CHARS}")
    print(f"    Token estimate  : ~{token_est} tokens")

    if citations:
        print(f"  📎 Citations:")
        for c in citations:
            print(f"    • {c['source']} p.{c['page']} (score={c['score']})")

    print(sep)
    print()


# ─── STEP COUNTER HELPER ──────────────────────────────────────────────────────

def _total_steps() -> int:
    """Compute total pipeline steps for the active experiment (for display)."""
    n = 1                          # Always: semantic search
    if USE_BM25:      n += 2       # BM25 + merge
    if USE_RERANKER:  n += 1       # Rerank
    n += 1                         # Generation
    return n


# ─── MAIN PIPELINE ────────────────────────────────────────────────────────────

def run_rag(query: str, vectorstore, all_chunks=None, slm=None) -> Dict[str, Any]:
    """
    Experiment-aware RAG pipeline (v2.1 — optimized).
    Stages activate based on EXPERIMENT_MODE flags.

    Supports all experiments E1–E7:
      - VECTOR_DB  selects FAISS (E1–E6) or Qdrant (E7) via the vectorstore object
      - RERANKER_TYPE selects CrossEncoder (E3/E4/E7), BGE (E5), or none (E1/E2/E6)
      - USE_CONFIDENCE enables EBCS scoring (E4–E7)

    Key optimizations (v2.1):
      - Query normalized before FAISS + BM25 search
      - RRF fusion preserves ranking signal through merge
      - BM25 uses legal-aware tokenizer
      - Context builder drops sub-threshold fragments
      - EBCS confidence uses sigmoid/minmax normalized scores

    Returns:
        dict with keys: question, answer, sources, retrieved, final
        + confidence fields when USE_CONFIDENCE=True
        + debug fields when DEBUG_RETRIEVAL=True
    """
    from backend.slm_handler import get_slm
    if slm is None:
        slm = get_slm()

    STEPS = _total_steps()
    step  = 1

    # ── Stage 1: Semantic / Vector Search (always active) ─────────────────────
    db_label = VECTOR_DB.upper()
    print(f"\n  🔍 [{step}/{STEPS}] Semantic search ({db_label})...")
    sem = _semantic_search(query, vectorstore)
    step += 1

    bm25_results = []

    # ── Stage 2: BM25 Keyword Search + RRF Merge (E2–E7) ─────────────────────
    if USE_BM25:
        print(f"  🔍 [{step}/{STEPS}] Keyword search (BM25)...")
        bm25_results = _bm25_search(query, all_chunks)
        step += 1

        print(f"  🔀 [{step}/{STEPS}] RRF fusion (FAISS + BM25)...")
        docs_with_scores = _rrf_merge(sem, bm25_results)
        step += 1
    else:
        # E1: FAISS results directly — scores preserved
        docs_with_scores = sem

    if not docs_with_scores:
        return {
            "question":  query,
            "answer":    "Not found in provided documents.",
            "sources":   [],
            "retrieved": 0,
            "final":     0,
        }

    # ── Stage 3: Reranking (E3, E4, E5, E7 — skipped in E1, E2, E6) ──────────
    if USE_RERANKER:
        reranker_label = {
            "crossencoder": "CrossEncoder",
            "bge":          "BGE",
            "none":         "None",
        }.get(RERANKER_TYPE, RERANKER_TYPE.upper())
        print(f"  📊 [{step}/{STEPS}] Re-ranking with {reranker_label}...")
        ranked = _rerank(query, docs_with_scores, RERANKER_TYPE)
        step += 1
    else:
        # E1/E2/E6: Use RRF-merged results directly (scores from RRF or FAISS)
        ranked = docs_with_scores[:FAISS_TOP_K]

    context, citations = _build_context(ranked)

    # ── Debug output (when DEBUG_RETRIEVAL=True) ──────────────────────────────
    if DEBUG_RETRIEVAL:
        _log_retrieval_debug(
            query=query,
            sem_results=sem,
            bm25_results=bm25_results,
            merged=docs_with_scores,
            ranked=ranked,
            context=context,
            citations=citations,
        )

    # ── Stage 4: Answer Generation ────────────────────────────────────────────
    print(f"  🤖 [{step}/{STEPS}] Generating answer (Experiment {EXPERIMENT_MODE})...")
    answer = slm.generate_answer(question=query, context=context)

    # ── Build result dict ─────────────────────────────────────────────────────
    result: Dict[str, Any] = {
        "question":  query,
        "answer":    answer,
        "sources":   citations,
        "retrieved": len(docs_with_scores),
        "final":     len(ranked),
    }

    # Include debug metadata in result when active (useful for research logging)
    if DEBUG_RETRIEVAL:
        result["debug"] = {
            "sem_count":  len(sem),
            "bm25_count": len(bm25_results),
            "merged_count": len(docs_with_scores),
            "ranked_count": len(ranked),
            "context_chars": len(context),
            "context_token_est": len(context) // 4,
        }

    # ── Stage 5: EBCS Confidence Scoring (E4, E5, E6, E7) ────────────────────
    if USE_CONFIDENCE:
        try:
            # Use normalized scores (already in [0,1] range from _rerank())
            top_scores = [float(s) for _, s in ranked[:3] if s > 0]
            if top_scores:
                confidence_raw = float(sum(top_scores) / len(top_scores))
                # Clamp to [0, 1] before converting to percentage
                confidence_raw = max(0.0, min(1.0, confidence_raw))
                confidence_pct = float(round(confidence_raw * 100, 1))

                if confidence_pct >= 75:
                    confidence_level = "HIGH"
                elif confidence_pct >= 50:
                    confidence_level = "MEDIUM"
                else:
                    confidence_level = "LOW"

                result["confidence"]            = round(confidence_raw, 4)
                result["confidence_percentage"] = confidence_pct
                result["confidence_level"]      = confidence_level
                result["reranker_used"]         = RERANKER_TYPE   # For comparison logging
        except Exception as e:
            logger.warning(f"Confidence scoring failed: {e}")

    return result