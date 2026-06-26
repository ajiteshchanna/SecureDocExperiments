"""
SecureDocAI — Benchmark Annotation Engine  (Option 6: Chunk N Process)
=======================================================================

Automatically annotates every question in testing_questions.json with:
  • supporting_chunks   — top evidence chunks from the retrieval stack
  • gold_citations      — deduplicated page references
  • annotation_confidence — average evidence score
  • annotation_method   — "hybrid_retrieval_crossencoder"
  • search_scope        — "document_only" | "corpus_fallback"

Pipeline (15 Phases):
  Phase  1 — Load document corpus (reuses existing vectorstore + all_chunks)
  Phase  2 — Load benchmark questions from testing_questions.json
  Phase  3 — Build annotation_query = question + ground_truth_answer
  Phase  4 — Document-ID scoped filtering (fallback to full corpus)
  Phase  5 — Hybrid retrieval: FAISS + BM25 → top 20 candidates
  Phase  6 — CrossEncoder evidence reranking → evidence_score [0, 1]
  Phase  7 — Select top supporting chunks (threshold 0.75, max 5, min 1)
  Phase  8 — Generate gold_citations (deduplicated, sorted ascending)
  Phase  9 — Compute annotation_confidence (average evidence score)
  Phase 10 — Tag annotation_method
  Phase 11 — Write final_testing.json
  Phase 12 — Write annotation_report.json
  Phase 13 — Write manual_review.json
  Phase 14 — Validate completeness of final_testing.json
  Phase 15 — Print Research Readiness summary

Constraints:
  • testing_questions.json is IMMUTABLE — never read/write to it
  • Does NOT load any SLM/generation model
  • Does NOT modify FAISS, BM25, CrossEncoder, chunking, or any existing module
  • Fully backward compatible with E1–E7 evaluation pipeline

Public API:
  run_annotation_engine(vectorstore, all_chunks) -> None
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

# ─── PATHS ────────────────────────────────────────────────────────────────────

BASE_DIR              = Path(__file__).resolve().parent.parent   # project root
BENCHMARK_INPUT_FILE  = BASE_DIR / "testing_questions.json"
OUTPUT_FINAL          = BASE_DIR / "final_testing.json"
OUTPUT_REPORT         = BASE_DIR / "annotation_report.json"
OUTPUT_MANUAL_REVIEW  = BASE_DIR / "manual_review.json"

# ─── ANNOTATION CONSTANTS ─────────────────────────────────────────────────────

EVIDENCE_THRESHOLD       = 0.75   # Minimum sigmoid-normalized CE score to select chunk
MAX_SUPPORTING_CHUNKS    = 5      # Hard cap on supporting chunks per question
MIN_SUPPORTING_CHUNKS    = 1      # Always include at least the top-scored chunk
ANNOTATION_K             = 20     # Candidates to retrieve before CrossEncoder scoring
MANUAL_REVIEW_THRESHOLD  = 0.70   # Confidence below this flags for human review
CHUNK_PREVIEW_CHARS      = 300    # Characters for chunk_preview field
ANNOTATION_METHOD        = "hybrid_retrieval_crossencoder"
CROSSENCODER_MODEL       = "cross-encoder/ms-marco-MiniLM-L-6-v2"


# ─── NUMPY-SAFE JSON ENCODER ──────────────────────────────────────────────────

class _NumpyEncoder(json.JSONEncoder):
    """Transparently serializes numpy scalars returned by CrossEncoder."""
    def default(self, obj):
        try:
            import numpy as np
            if isinstance(obj, np.floating):  return float(obj)
            if isinstance(obj, np.integer):   return int(obj)
            if isinstance(obj, np.ndarray):   return obj.tolist()
        except ImportError:
            pass
        return super().default(obj)


# ─── CROSSENCODER SINGLETON ───────────────────────────────────────────────────

_ce_model = None   # Loaded once, reused for all questions


def _load_crossencoder():
    """Load and cache the CrossEncoder reranker for annotation."""
    global _ce_model
    if _ce_model is not None:
        return _ce_model
    try:
        from sentence_transformers import CrossEncoder
        import transformers
        transformers.logging.set_verbosity_error()
        print(f"\n  🔧 Loading annotation CrossEncoder: {CROSSENCODER_MODEL}...")
        _ce_model = CrossEncoder(CROSSENCODER_MODEL)
        print("  ✓ Annotation CrossEncoder ready.")
    except Exception as exc:
        logger.error("CrossEncoder load failed for annotation: %s", exc)
        _ce_model = None
    return _ce_model


# ─── SIGMOID NORMALISATION ────────────────────────────────────────────────────

def _sigmoid(x: float) -> float:
    """Map CrossEncoder logit to [0, 1] via sigmoid."""
    try:
        return 1.0 / (1.0 + math.exp(-float(x)))
    except OverflowError:
        return 0.0 if x < 0 else 1.0


# ─── PHASE 1: DOCUMENT CORPUS ─────────────────────────────────────────────────

def _build_doc_id_map(all_chunks: list) -> Dict[str, List]:
    """
    Phase 1 helper — build a mapping from logical document_id to chunks.

    Strategy:
      1. Collect all unique source filenames from chunk metadata.
      2. For each source filename, create a normalized key
         (lowercase, no extension, dashes/underscores → spaces).
      3. When annotating, match benchmark document_id against these keys
         using substring and token-overlap heuristics.

    Returns:
        dict mapping normalized_source_key → list of chunk indices in all_chunks
    """
    source_to_indices: Dict[str, List[int]] = defaultdict(list)
    for idx, chunk in enumerate(all_chunks):
        src = chunk.metadata.get("source", "") if hasattr(chunk, "metadata") else ""
        if src:
            # Use full source path as the key (normalized)
            norm = _normalize_source_key(src)
            source_to_indices[norm].append(idx)
    return dict(source_to_indices)


def _normalize_source_key(source: str) -> str:
    """Normalize a source filename for fuzzy matching against document_id."""
    stem = Path(source).stem.lower()          # drop extension
    stem = re.sub(r"[-_]", " ", stem)         # dashes/underscores → spaces
    stem = re.sub(r"\s+", " ", stem).strip()
    return stem


def _resolve_document_chunks(
    doc_id: str,
    all_chunks: list,
    source_to_indices: Dict[str, List[int]],
) -> Tuple[Optional[List], str]:
    """
    Phase 4 — Map a benchmark document_id to the subset of all_chunks for that doc.

    Matching strategy (in order):
      1. Exact normalized key match.
      2. Substring: all words of doc_id appear in the source key.
      3. Token overlap >= 2 tokens.
      4. Fallback: return None → caller uses full corpus.

    Returns:
        (List of chunk indices for that document, or None if not resolved)
        search_scope: "document_only" | "corpus_fallback"
    """
    if not doc_id:
        return None, "corpus_fallback"

    norm_doc_id = _normalize_source_key(doc_id)
    doc_tokens  = set(norm_doc_id.split())

    # Pass 1: exact match
    if norm_doc_id in source_to_indices:
        return source_to_indices[norm_doc_id], "document_only"

    # Pass 2: substring — all doc_id tokens present in key
    best_key: Optional[str] = None
    best_overlap             = 0
    for key in source_to_indices:
        key_tokens = set(key.split())
        overlap    = len(doc_tokens & key_tokens)
        if overlap > best_overlap:
            best_overlap = overlap
            best_key     = key

    if best_key and best_overlap >= 2:
        return source_to_indices[best_key], "document_only"

    # Pass 3: single strong token (e.g. "niti" matching "NITI-AR-2025-26")
    if best_key and best_overlap == 1 and len(doc_tokens) == 1:
        return source_to_indices[best_key], "document_only"

    # Fallback
    return None, "corpus_fallback"


# ─── PHASE 5: HYBRID RETRIEVAL ────────────────────────────────────────────────

def _retrieve_candidates(
    query: str,
    vectorstore,
    all_chunks: list,
    candidate_indices: Optional[List[int]],
) -> List:
    """
    Phase 5 — Retrieve top ANNOTATION_K candidates using FAISS + BM25 + RRF.

    When candidate_indices is provided (document-scoped search):
      - Run full hybrid retrieval, then filter results to only include
        chunks whose index maps to a candidate document chunk.

    When candidate_indices is None (corpus-wide fallback):
      - Run full hybrid retrieval without filtering.

    Returns:
        List of Document objects (deduplicated, up to ANNOTATION_K)
    """
    from backend.query_processor import normalize_query, tokenize_for_bm25
    from backend.rag_pipeline import _rrf_merge

    norm_query = normalize_query(query)

    # ── FAISS: override k to ANNOTATION_K for broader annotation coverage ──
    sem_results = []
    try:
        sem_results = vectorstore.similarity_search_with_score(norm_query, k=ANNOTATION_K)
    except Exception as exc:
        logger.warning("FAISS search failed during annotation: %s", exc)

    # ── BM25 ──────────────────────────────────────────────────────────────
    bm25_results = []
    try:
        from backend.rag_pipeline import _bm25_cache
        if _bm25_cache.index is not None:
            query_tokens = tokenize_for_bm25(norm_query)
            scores = _bm25_cache.index.get_scores(query_tokens)
            ranked = sorted(
                zip(_bm25_cache.docs, scores),
                key=lambda x: x[1], reverse=True
            )
            bm25_results = [(d, float(s)) for d, s in ranked[:ANNOTATION_K] if s > 0]
    except Exception as exc:
        logger.warning("BM25 search failed during annotation: %s", exc)

    # ── RRF Merge ─────────────────────────────────────────────────────────
    merged = _rrf_merge(sem_results, bm25_results)

    # ── Document scoping ──────────────────────────────────────────────────
    if candidate_indices is not None:
        # Build set of text hashes for allowed chunks (chunks in target doc)
        allowed_hashes: set = set()
        for idx in candidate_indices:
            chunk = all_chunks[idx]
            allowed_hashes.add(hash(chunk.page_content.strip()[:200]))

        filtered = [
            (doc, score) for doc, score in merged
            if hash(doc.page_content.strip()[:200]) in allowed_hashes
        ]
        # If filtering produced zero results, fall back to full merged list
        docs_with_scores = filtered if filtered else merged
    else:
        docs_with_scores = merged

    # Deduplicate and cap at ANNOTATION_K
    seen: set = set()
    candidates = []
    for doc, score in docs_with_scores:
        h = hash(doc.page_content.strip()[:200])
        if h not in seen:
            seen.add(h)
            candidates.append(doc)
        if len(candidates) >= ANNOTATION_K:
            break

    return candidates


# ─── PHASE 6: EVIDENCE RERANKING ──────────────────────────────────────────────

def _score_evidence(
    ground_truth: str,
    candidates: List,
    ce_model,
) -> List[Tuple[Any, float]]:
    """
    Phase 6 — Score each candidate chunk against the ground_truth_answer
    using CrossEncoder. Scores are sigmoid-normalized to [0, 1].

    Pairs format: (ground_truth_answer, chunk_text)
    This ensures chunks are ranked by how strongly they support the known answer.

    Returns:
        List of (Document, evidence_score) sorted descending by evidence_score.
    """
    if not candidates or ce_model is None:
        # No reranker available — assign neutral score to all
        return [(doc, 0.5) for doc in candidates]

    try:
        pairs      = [(ground_truth, doc.page_content) for doc in candidates]
        raw_scores = ce_model.predict(pairs)
        normalized = [_sigmoid(float(s)) for s in raw_scores]
        ranked     = sorted(zip(candidates, normalized), key=lambda x: x[1], reverse=True)
        return ranked
    except Exception as exc:
        logger.error("CrossEncoder scoring failed: %s", exc)
        return [(doc, 0.5) for doc in candidates]


# ─── PHASE 7: SUPPORTING CHUNK SELECTION ──────────────────────────────────────

def _build_chunk_id(doc) -> str:
    """
    Build a chunk_id string compatible with retrieval_metrics.py normalisation.
    Format: "source_filename::page"
    """
    src  = doc.metadata.get("source", "unknown") if hasattr(doc, "metadata") else "unknown"
    page = doc.metadata.get("page", 0)
    return f"{src}::{page}"


def _select_supporting_chunks(
    scored_candidates: List[Tuple[Any, float]],
) -> List[Dict]:
    """
    Phase 7 — Select the best supporting chunks from scored candidates.

    Rules:
      • Include chunks with evidence_score >= EVIDENCE_THRESHOLD (0.75)
      • Maximum MAX_SUPPORTING_CHUNKS (5)
      • Minimum MIN_SUPPORTING_CHUNKS (1) — always include top chunk
      • chunk_preview: first CHUNK_PREVIEW_CHARS characters

    Returns:
        List of supporting_chunk dicts.
    """
    selected = []

    for doc, score in scored_candidates[:MAX_SUPPORTING_CHUNKS * 2]:  # over-sample
        if len(selected) >= MAX_SUPPORTING_CHUNKS:
            break
        if score >= EVIDENCE_THRESHOLD or len(selected) < MIN_SUPPORTING_CHUNKS:
            meta     = doc.metadata if hasattr(doc, "metadata") else {}
            src      = meta.get("source", "unknown")
            page_raw = meta.get("page", 0)

            # Normalize page to int
            try:
                page_num = int(page_raw)
            except (TypeError, ValueError):
                page_num = 0

            chunk_id      = _build_chunk_id(doc)
            chunk_preview = doc.page_content.strip()[:CHUNK_PREVIEW_CHARS]

            selected.append({
                "chunk_id":      chunk_id,
                "document_id":   Path(src).name if src != "unknown" else "unknown",
                "page_start":    page_num,
                "page_end":      page_num,
                "evidence_score": round(float(score), 6),
                "chunk_preview": chunk_preview,
            })

    # Guarantee at least 1 chunk (spec §Phase 7)
    if not selected and scored_candidates:
        doc, score = scored_candidates[0]
        meta     = doc.metadata if hasattr(doc, "metadata") else {}
        src      = meta.get("source", "unknown")
        try:
            page_num = int(meta.get("page", 0))
        except (TypeError, ValueError):
            page_num = 0
        selected.append({
            "chunk_id":       _build_chunk_id(doc),
            "document_id":    Path(src).name if src != "unknown" else "unknown",
            "page_start":     page_num,
            "page_end":       page_num,
            "evidence_score": round(float(score), 6),
            "chunk_preview":  doc.page_content.strip()[:CHUNK_PREVIEW_CHARS],
        })

    return selected


# ─── PHASE 8: GOLD CITATIONS ──────────────────────────────────────────────────

def _build_gold_citations(supporting_chunks: List[Dict]) -> List[Dict]:
    """
    Phase 8 — Generate gold_citations from supporting chunks.

    Format: [{"document": "source_file.pdf", "page": 17}]
    Deduplicated and sorted ascending by page.
    """
    seen: set = set()
    citations = []

    for chunk in supporting_chunks:
        doc  = chunk.get("document_id", "unknown")
        page = chunk.get("page_start", 0)
        key  = (doc, page)
        if key not in seen:
            seen.add(key)
            citations.append({"document": doc, "page": page})

    # Sort ascending by page (then document for stability)
    citations.sort(key=lambda x: (x["page"], x["document"]))
    return citations


# ─── PHASE 9: ANNOTATION CONFIDENCE ──────────────────────────────────────────

def _compute_confidence(supporting_chunks: List[Dict]) -> float:
    """
    Phase 9 — Compute annotation_confidence as the average evidence score.
    Returns value in [0, 1].
    """
    if not supporting_chunks:
        return 0.0
    scores = [c.get("evidence_score", 0.0) for c in supporting_chunks]
    avg    = sum(scores) / len(scores)
    return round(min(1.0, max(0.0, avg)), 6)


# ─── PHASE 11: WRITE final_testing.json ───────────────────────────────────────

def _write_final_testing(annotated_questions: List[Dict]) -> None:
    """Phase 11 — Write annotated benchmark to final_testing.json."""
    output = {"benchmark_questions": annotated_questions}
    with open(OUTPUT_FINAL, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False, cls=_NumpyEncoder)
    print(f"\n  ✅ final_testing.json written → {OUTPUT_FINAL}")


# ─── PHASE 12: ANNOTATION REPORT ─────────────────────────────────────────────

def _write_annotation_report(
    annotated_questions: List[Dict],
    validation_issues:   List[Dict],
    elapsed_seconds:     float,
) -> None:
    """Phase 12 — Write quality control report to annotation_report.json."""

    total      = len(annotated_questions)
    annotated  = sum(1 for q in annotated_questions if q.get("supporting_chunks"))
    no_evidence = total - annotated
    confidences = [q.get("annotation_confidence", 0.0) for q in annotated_questions]
    avg_conf   = round(sum(confidences) / total, 6) if total else 0.0

    chunk_counts = [len(q.get("supporting_chunks", [])) for q in annotated_questions]
    avg_chunks   = round(sum(chunk_counts) / total, 4) if total else 0.0

    # Lowest / highest confidence
    sorted_by_conf = sorted(
        annotated_questions,
        key=lambda q: q.get("annotation_confidence", 0.0)
    )
    lowest_5  = [
        {"question_id": q.get("question_id"), "confidence": q.get("annotation_confidence")}
        for q in sorted_by_conf[:5]
    ]
    highest_5 = [
        {"question_id": q.get("question_id"), "confidence": q.get("annotation_confidence")}
        for q in sorted_by_conf[-5:][::-1]
    ]

    # Document coverage
    doc_coverage: Dict[str, int] = defaultdict(int)
    for q in annotated_questions:
        doc_id = q.get("document_id", "unknown")
        doc_coverage[doc_id] += 1

    # Average pages referenced per question
    pages_per_q = []
    for q in annotated_questions:
        pages = {c.get("page_start") for c in q.get("supporting_chunks", [])}
        pages_per_q.append(len(pages))
    avg_pages = round(sum(pages_per_q) / total, 4) if total else 0.0

    # Search scope stats
    doc_only_count  = sum(1 for q in annotated_questions if q.get("search_scope") == "document_only")
    fallback_count  = total - doc_only_count

    report = {
        "generated_at":               datetime.now().isoformat(),
        "annotation_method":          ANNOTATION_METHOD,
        "evidence_threshold":         EVIDENCE_THRESHOLD,
        "elapsed_seconds":            round(elapsed_seconds, 2),
        "summary": {
            "total_questions":          total,
            "questions_annotated":      annotated,
            "questions_with_evidence":  annotated,
            "questions_without_evidence": no_evidence,
            "average_supporting_chunks": avg_chunks,
            "average_annotation_confidence": avg_conf,
            "manual_review_required":   sum(
                1 for q in annotated_questions
                if q.get("annotation_confidence", 0.0) < MANUAL_REVIEW_THRESHOLD
            ),
            "search_scope_document_only": doc_only_count,
            "search_scope_corpus_fallback": fallback_count,
            "average_pages_referenced": avg_pages,
        },
        "lowest_confidence_questions":  lowest_5,
        "highest_confidence_questions": highest_5,
        "document_coverage":           dict(doc_coverage),
        "validation_issues":           validation_issues,
    }

    with open(OUTPUT_REPORT, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False, cls=_NumpyEncoder)
    print(f"  ✅ annotation_report.json written → {OUTPUT_REPORT}")


# ─── PHASE 13: MANUAL REVIEW FILE ────────────────────────────────────────────

def _write_manual_review(annotated_questions: List[Dict]) -> None:
    """
    Phase 13 — Write manual_review.json for questions with
    annotation_confidence < MANUAL_REVIEW_THRESHOLD (0.70).
    """
    flagged = []
    for q in annotated_questions:
        conf = q.get("annotation_confidence", 0.0)
        if conf < MANUAL_REVIEW_THRESHOLD:
            # Include question fields + top candidate chunk info
            chunks = q.get("supporting_chunks", [])
            flagged.append({
                "question_id":          q.get("question_id", ""),
                "question":             q.get("question", ""),
                "ground_truth_answer":  q.get("ground_truth_answer", ""),
                "annotation_confidence": conf,
                "search_scope":         q.get("search_scope", ""),
                "top_candidate_chunks": chunks[:3],   # include top 3 for reviewer
                "review_reason":        (
                    "Low annotation confidence — ground-truth evidence may not "
                    "be present in the indexed corpus for this question."
                ),
            })

    output = {
        "generated_at":       datetime.now().isoformat(),
        "review_threshold":   MANUAL_REVIEW_THRESHOLD,
        "total_flagged":      len(flagged),
        "flagged_questions":  flagged,
    }

    with open(OUTPUT_MANUAL_REVIEW, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False, cls=_NumpyEncoder)
    print(f"  ✅ manual_review.json written → {OUTPUT_MANUAL_REVIEW}")


# ─── PHASE 14: VALIDATION ─────────────────────────────────────────────────────

REQUIRED_ANNOTATION_FIELDS = [
    "supporting_chunks",
    "gold_citations",
    "annotation_confidence",
    "annotation_method",
    "search_scope",
]


def _validate_annotated_questions(annotated_questions: List[Dict]) -> List[Dict]:
    """
    Phase 14 — Verify every question has all required annotation fields.

    Returns:
        List of issue dicts (empty list = all OK).
    """
    issues = []
    for q in annotated_questions:
        qid     = q.get("question_id", "?")
        missing = [f for f in REQUIRED_ANNOTATION_FIELDS if f not in q]
        if missing:
            issues.append({
                "question_id":  qid,
                "missing_fields": missing,
            })
    return issues


# ─── MAIN ENGINE ─────────────────────────────────────────────────────────────

def run_annotation_engine(vectorstore, all_chunks: list) -> None:
    """
    Public entry point — called from main.py menu option 6.

    Executes all 15 phases and writes:
      • final_testing.json
      • annotation_report.json
      • manual_review.json

    Args:
        vectorstore: Loaded FAISS/Qdrant vectorstore (from Session).
        all_chunks:  All Document chunks (for BM25 + doc mapping).
    """
    t_start = time.time()

    # ── Phase 1: Load document corpus ─────────────────────────────────────────
    print("\n  ─── Phase 1: Loading document corpus ───")
    if not all_chunks:
        print("  ❌ No chunks available. Process documents first (option 2).")
        return

    source_to_indices = _build_doc_id_map(all_chunks)
    print(f"  ✓ Corpus ready — {len(all_chunks):,} chunks, "
          f"{len(source_to_indices)} unique source documents.")

    # ── Phase 2: Load benchmark questions ─────────────────────────────────────
    print("\n  ─── Phase 2: Loading benchmark questions ───")
    if not BENCHMARK_INPUT_FILE.exists():
        print(f"  ❌ Benchmark file not found: {BENCHMARK_INPUT_FILE}")
        return

    with open(BENCHMARK_INPUT_FILE, "r", encoding="utf-8") as f:
        raw_benchmark = json.load(f)

    # Support both list root and dict root (with any key → list of questions)
    if isinstance(raw_benchmark, list):
        questions = raw_benchmark
    elif isinstance(raw_benchmark, dict):
        questions = []
        for v in raw_benchmark.values():
            if isinstance(v, list):
                questions.extend(v)
            elif isinstance(v, dict):
                questions.append(v)
    else:
        print("  ❌ Invalid benchmark JSON format.")
        return

    if not questions:
        print("  ❌ No questions found in benchmark file.")
        return

    print(f"  ✓ Loaded {len(questions)} benchmark questions from {BENCHMARK_INPUT_FILE.name}")

    # ── Load CrossEncoder (used throughout Phase 6) ────────────────────────────
    ce_model = _load_crossencoder()
    if ce_model is None:
        print("  ⚠  CrossEncoder unavailable — annotation will proceed with neutral scores (0.5).")

    # ── Main annotation loop ───────────────────────────────────────────────────
    print(f"\n  ─── Annotating {len(questions)} questions ───")
    print(f"  Evidence threshold : {EVIDENCE_THRESHOLD}")
    print(f"  Max chunks/question: {MAX_SUPPORTING_CHUNKS}")
    print(f"  Candidates (top K) : {ANNOTATION_K}")
    print(f"  Manual review threshold: {MANUAL_REVIEW_THRESHOLD}")
    print()

    annotated_questions: List[Dict] = []
    total = len(questions)

    for idx, question_item in enumerate(questions, 1):

        qid      = question_item.get("question_id", f"Q_{idx:03d}")
        q_text   = question_item.get("question", "").strip()
        gt       = question_item.get("ground_truth_answer", "").strip()
        doc_id   = question_item.get("document_id", "").strip()

        # Progress indicator (every 10 questions or first/last)
        if idx == 1 or idx == total or idx % 10 == 0:
            elapsed_so_far = time.time() - t_start
            print(f"  [{idx:3d}/{total}] {qid} | doc: {doc_id[:30]} | "
                  f"elapsed: {elapsed_so_far:.1f}s")

        # ── Phase 3: Annotation query construction ────────────────────────────
        annotation_query = f"{q_text} {gt}".strip() if gt else q_text

        # ── Phase 4: Document filtering ───────────────────────────────────────
        candidate_indices, search_scope = _resolve_document_chunks(
            doc_id, all_chunks, source_to_indices
        )

        # ── Phase 5: Hybrid retrieval ─────────────────────────────────────────
        candidates = _retrieve_candidates(
            annotation_query, vectorstore, all_chunks, candidate_indices
        )

        # If document-scoped search returned 0 candidates, try full corpus
        if not candidates and search_scope == "document_only":
            candidates = _retrieve_candidates(
                annotation_query, vectorstore, all_chunks, None
            )
            search_scope = "corpus_fallback"

        # ── Phase 6: Evidence reranking ───────────────────────────────────────
        scored_candidates = _score_evidence(gt or q_text, candidates, ce_model)

        # ── Phase 7: Supporting chunk selection ───────────────────────────────
        supporting_chunks = _select_supporting_chunks(scored_candidates)

        # ── Phase 8: Gold citations ───────────────────────────────────────────
        gold_citations = _build_gold_citations(supporting_chunks)

        # ── Phase 9: Annotation confidence ───────────────────────────────────
        annotation_confidence = _compute_confidence(supporting_chunks)

        # ── Phase 10: Tag annotation method ──────────────────────────────────
        annotation_method = ANNOTATION_METHOD

        # ── Phase 11 prep: Merge original fields + annotation fields ─────────
        # Copy ALL original fields first (immutable benchmark preservation)
        annotated_item = dict(question_item)

        # Overwrite/append annotation fields
        annotated_item["supporting_chunks"]     = supporting_chunks
        annotated_item["gold_citations"]        = gold_citations
        annotated_item["annotation_confidence"] = annotation_confidence
        annotated_item["annotation_method"]     = annotation_method
        annotated_item["search_scope"]          = search_scope

        annotated_questions.append(annotated_item)

    # ── Phase 11: Write final_testing.json ────────────────────────────────────
    print("\n  ─── Phase 11: Writing final_testing.json ───")
    _write_final_testing(annotated_questions)

    # ── Phase 12: Quality control report ─────────────────────────────────────
    print("\n  ─── Phase 12: Writing annotation_report.json ───")
    elapsed = time.time() - t_start
    validation_issues = _validate_annotated_questions(annotated_questions)
    _write_annotation_report(annotated_questions, validation_issues, elapsed)

    # ── Phase 13: Manual review file ─────────────────────────────────────────
    print("\n  ─── Phase 13: Writing manual_review.json ───")
    _write_manual_review(annotated_questions)

    # ── Phase 14: Validation summary ─────────────────────────────────────────
    print("\n  ─── Phase 14: Benchmark Validation ───")
    if validation_issues:
        print(f"  ⚠  {len(validation_issues)} question(s) have missing annotation fields:")
        for issue in validation_issues[:5]:
            print(f"     • {issue['question_id']} — missing: {issue['missing_fields']}")
        if len(validation_issues) > 5:
            print(f"     ... and {len(validation_issues) - 5} more (see annotation_report.json)")
    else:
        print(f"  ✓ All {total} questions validated — all required fields present.")

    # ── Phase 15: Research Readiness Summary ──────────────────────────────────
    total_chunks    = sum(len(q.get("supporting_chunks", [])) for q in annotated_questions)
    total_citations = sum(len(q.get("gold_citations", []))    for q in annotated_questions)
    manual_review   = sum(
        1 for q in annotated_questions
        if q.get("annotation_confidence", 0.0) < MANUAL_REVIEW_THRESHOLD
    )
    annotated_count = sum(1 for q in annotated_questions if q.get("supporting_chunks"))

    print("\n" + "═" * 60)
    print("  Research Benchmark Ready")
    print("═" * 60)
    print(f"  Questions Annotated         : {annotated_count} / {total}")
    print(f"  Supporting Chunks Generated : {total_chunks}")
    print(f"  Gold Citations Generated    : {total_citations}")
    print(f"  Manual Review Required      : {manual_review}")
    print(f"  Total Time                  : {elapsed:.1f}s")
    print("═" * 60)
    print()
    print("  Output files:")
    print(f"    • final_testing.json    → {OUTPUT_FINAL}")
    print(f"    • annotation_report.json→ {OUTPUT_REPORT}")
    print(f"    • manual_review.json    → {OUTPUT_MANUAL_REVIEW}")
    print()
    print("  ✅ final_testing.json is ready for use in E1–E7 evaluation.")
    print("  ✅ Retrieval metrics (Precision@K, Recall@K, MRR, nDCG) are now computable.")
    print()
